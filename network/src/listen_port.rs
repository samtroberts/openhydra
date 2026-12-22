// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The home bootstrap's connection from the listening port (hole-punch reliability plan, work item D,
//! phase 2, 20 Dec 2026; P2 D.2.1, narrowed to IPv4).
//!
//! Every TCP v4 address this node offers in a hole punch names its router's mapping of the TCP
//! listening port, and that mapping is kept, and observed by a bootstrap, by a connection from the
//! listening port to the home bootstrap. A reconnect inside an address-pair lock (a wake within 30 s of
//! the idle close on macOS, 120 s on Windows; a restart; an idle pull's close) leaves from a new port
//! instead (the event loop's in-use redial on macOS and Windows, libp2p-tcp's silent move on Linux
//! without TCP timestamps), so the node would offer no right TCP address until it restarts. Here: when
//! the lock ends (the TCP guard's ledger says when), one dial from the listening port to the home, and
//! once identify has answered on it, the new-port duplicate closed (only while no relayed connection
//! runs through the home: the relay client sends every circuit over its first connection to a relay).
//!
//! The owner's follow-ups of 20 Dec: the restore comes 0-10 s after the lock's end + 1 s (additive
//! jitter, never earlier), so restores that line up don't all reach the bootstrap at once; a restore the
//! system refuses as still locked (`AddrInUse` on macOS and Windows, `AddrNotAvailable` on Linux: a host
//! whose lock is longer than this system's figure) is tried again 5, 10, 20, 40 s … later, the last one
//! (flagged final) at exactly 310 s after the original close; if that one is refused too, the restore
//! gives up (the home connection stays on its new port, as before D) until the next network change or
//! 30 min. Any other failure keeps the plain back-off below and never enters that loop.
//!
//! The owner's restore fixes of 22 Dec (after the M5c load run):
//! - Fix 2: no restore dial while a relayed connection runs through the home (or a relayed dial waits)
//!   AND a TCP connection to the home is open on a new port: the restore waits, re-checked every heal
//!   tick, so a restore never makes the node hold two home connections because of it. With no TCP
//!   connection to the home at all (the home live over QUIC only, as after a bootstrap restart:
//!   RESTART-RESTORE-1222) the dial is the node's only TCP reconnect and is never held back. A relayed connection that starts after the dial went out (between the
//!   decision and the restored connection's answer) still makes the duplicate wait; the pair then ends
//!   with ONE connection: the duplicate is closed as soon as no relayed connection runs through the
//!   home; the node's idle close ends both; and if relayed connections run on for 10 min
//!   ([`CLOSE_WAIT_MAX_MS`]: a sharer never goes idle), the RESTORED connection is closed instead (no
//!   circuit runs over it) and the restore is tried again later, under the same rules. Nothing falls back
//!   to "nothing to do" with both still open.
//! - Fix 3: the jitter is 0-60 s ([`JITTER_MAX_MS`]), still added after the lock's end + 1 s, and never
//!   past the short retry's last attempt (close + 310 s). A restore with no lock (above all that
//!   reconnect) gets 0-60 s from when it is first due.
//! - Fix 4: a restore (or that reconnect) the home bootstrap refused or shed (the dial failed at the
//!   bootstrap's end, or the restored connection was closed by it before it settled) is not retried on
//!   the back-off: it waits for the next network change, wake (the idle close ends the wait) or 30 min
//!   ([`HOME_REFUSED_WAIT_MS`]).
//!   A refusal by this device's own system as still locked keeps the short retry above.
//!
//! The owner's decision of 22 Dec (after the M5d load re-run, options 1 + 2):
//! - **One home connection.** When this node's TCP connection from the listening port to the home is
//!   up and a QUIC connection to the same home is open beside it (a QUIC-first return after a
//!   bootstrap restart, then D's reconnect), the relay client is told to use the TCP connection for
//!   what it sends from now on; a node holding a reservation on the home asks it again there, under
//!   the reservation-move rule (at most once per relay in 10 min, 3 an hour), and only once the
//!   bootstrap ACCEPTED it on TCP does the QUIC connection go (refused: both kept, asked again under the
//!   rule). The QUIC connection waits while relayed connections run through the home, as `settle`
//!   holds a duplicate, at most [`CLOSE_WAIT_MAX_MS`]; then it is closed anyway (the reservation is on
//!   TCP by then, so the node stays reachable). Closing it makes no QUIC redial: every redial path
//!   needs the home disconnected or "not direct" (the TCP connection is both), and B's observation dial
//!   is the short punch-time dial it always was (PHASE2-D-BUILD-LOG, 22 Dec).
//! - **A shed reconnect gets one later retry.** A reconnect (no TCP connection to the home at all) the
//!   bootstrap refused or shed is tried once more at a random time [`SHED_RETRY_MIN_MS`]–
//!   [`SHED_RETRY_MAX_MS`] later; only if that one is refused or shed too does it rest for 30 min. A
//!   restore (a TCP connection to the home exists on a new port) keeps the rest at once.
//!
//! IPv6 is left out: there is no NAT mapping to keep, and a firewall's pinhole is per destination.
//! Pure: facts and time (ms, punch clock) passed in; the event loop turns [`Act`]s into swarm calls.

use libp2p::swarm::ConnectionId;
use libp2p::PeerId;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::net::SocketAddr;

use crate::punch_retry::Jitter;
use crate::tcp_guard::{GuardCounters, LockWhy};

/// The first wait after a failed restore, doubled up to [`BACKOFF_MAX_MS`].
pub const BACKOFF_MS: u64 = 30_000;
pub const BACKOFF_MAX_MS: u64 = 300_000;
/// A restore dial with no answer after this long is taken as failed.
pub const DIAL_SAFETY_MS: u64 = 30_000;
/// The duplicate is closed this long after identify answered on the restored connection (or after
/// [`IDENTIFY_WAIT_MS`] without it).
pub const CLOSE_AFTER_IDENTIFY_MS: u64 = 2_000;
pub const IDENTIFY_WAIT_MS: u64 = 30_000;
/// How long the duplicate's close waits for relayed connections through the home to end; after it the
/// restored connection is closed instead (fix 2 of 22 Dec: never two home connections for good).
pub const CLOSE_WAIT_MAX_MS: u64 = 600_000;
/// A sharing node's reservation is moved off a duplicate at most once per relay in this long, and at
/// most [`RESERVATION_MOVES_PER_HOUR`] times an hour (the lead's answer 4: it must not loop).
pub const RESERVATION_MOVE_EVERY_MS: u64 = 600_000;
pub const RESERVATION_MOVES_PER_HOUR: usize = 3;
const HOUR_MS: u64 = 3_600_000;
/// The restore's jitter on top of the lock's end + 1 s: 0 to this, never earlier (owner, 20 Dec: 10 s;
/// 22 Dec: 60 s, so restores after a correlated event spread over a minute).
pub const JITTER_MAX_MS: u64 = 60_000;
/// After a restore the system refused as still locked: the first wait, doubled each time, and the last
/// attempt at exactly this long after the original close (owner, 20 Dec).
pub const LOCK_RETRY_FIRST_MS: u64 = 5_000;
pub const LOCK_RETRY_CAP_MS: u64 = 310_000;
/// After the final attempt was refused: tried again after this long (or the next network change).
pub const GIVE_UP_FOR_MS: u64 = 1_800_000;
/// After the home bootstrap refused or shed a restore: tried again after this long, or at the next
/// network change or wake, whichever is first (owner, 22 Dec, fix 4).
pub const HOME_REFUSED_WAIT_MS: u64 = 1_800_000;
/// A restored connection the home closes within this long of coming up was shed (fix 4), even once
/// settled (with no duplicate, a reconnect settles ~2 s after identify; a bootstrap over its soft limit
/// sheds an unused connection after 5 s).
pub const SHED_WINDOW_MS: u64 = 60_000;
/// A reconnect the home refused or shed is tried once more at a random time in this window after it
/// (owner, 22 Dec: one jittered retry 60-180 s later, then the 30-minute rest).
pub const SHED_RETRY_MIN_MS: u64 = 60_000;
pub const SHED_RETRY_MAX_MS: u64 = 180_000;

/// Why a restore dial failed (the event loop classifies the dial error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoreFailure {
    /// This device's own system refused it as an address pair still in use (`AddrInUse`;
    /// `AddrNotAvailable` on Linux): the short retry.
    Locked,
    /// It reached for the home bootstrap and got no working connection (refused, reset, closed during
    /// the handshake, no answer in time): wait for the next network change, wake or 30 min.
    ByHome,
    /// Something on this device before the bootstrap was involved (a local limit, the dial aborted):
    /// the plain back-off.
    Here,
}

/// Q3a (22 Dec 2026): how long a bootstrap dial's "in flight" mark can last at most, whatever happens
/// to its end event: the swarm's whole outbound set-up limit ([`crate::transport::OUTBOUND_SETUP_TIMEOUT`],
/// 30 s; the TCP connect alone is 8 s) plus 5 s. A stalled or lost dial never keeps a bootstrap skipped
/// longer.
pub const BOOTSTRAP_DIAL_MARK_MAX_MS: u64 = 35_000;

/// Q3a (RESTART-RESTORE-1222; under work item D's switch): the bootstrap dials of this node's in flight,
/// so the 15 s bootstrap retry does not dial a bootstrap a second time while one runs (on a wake the
/// wake's redial and the retry went out within 2 ms, the second from a new port, both kept). A mark
/// ends on every way its dial can end: connected ([`BootstrapDialMarks::connected`]), failed, timed out
/// or cancelled ([`BootstrapDialMarks::ended`]), the node going idle, a network change
/// ([`BootstrapDialMarks::clear`]), and at the latest [`BOOTSTRAP_DIAL_MARK_MAX_MS`] after the dial.
/// Pure; time in ms on D's clock.
///
/// 22 Dec (the `ss-k3-k0` regression): a mark no longer ends when Phase 3's home moves or changes.
/// That is not a way a dial ends, and it is exactly when Phase 3 redials: after a lost home it dials
/// the bootstraps from the listening port, and the retry, its marks cleared by "moving", dialled the
/// same bootstraps again from new ports while those dials were still under way. Whichever connected
/// first won: when the retry's did, the listening-port connection was closed as the second one
/// (`bootstrap_dial_ids`), so the node came back off its listening port (RIG-GAPS cell `ss-k3-k0`:
/// E's two-server TCP measurement then never formed). The age limit still ends a lost mark.
#[derive(Debug, Default)]
pub struct BootstrapDialMarks {
    marks: Vec<(PeerId, ConnectionId, u64)>,
}

impl BootstrapDialMarks {
    /// A dial of this node's to bootstrap `peer` went out as `conn`.
    pub fn dialled(&mut self, peer: PeerId, conn: ConnectionId, now: u64) {
        if self.marks.len() >= 64 {
            self.marks.remove(0);
        }
        self.marks.push((peer, conn, now));
    }

    /// A connection to `peer` came up (`conn`: its id): its dial, and any other to that peer, ended.
    pub fn connected(&mut self, peer: PeerId, conn: ConnectionId) {
        self.marks.retain(|(p, c, _)| *p != peer && *c != conn);
    }

    /// The dial `conn` ended without a connection (an error, a timeout, cancelled).
    pub fn ended(&mut self, conn: ConnectionId) {
        self.marks.retain(|(_, c, _)| *c != conn);
    }

    /// Every mark ends (the node went idle, a network change).
    pub fn clear(&mut self) {
        self.marks.clear();
    }

    /// Whether a dial to `peer` is in flight now (marks older than the age limit are dropped).
    pub fn in_flight(&mut self, peer: &PeerId, now: u64) -> bool {
        self.marks.retain(|(_, _, at)| now.saturating_sub(*at) < BOOTSTRAP_DIAL_MARK_MAX_MS);
        self.marks.iter().any(|(p, _, _)| p == peer)
    }
}

/// What the event loop knows now (one tick).
#[derive(Debug, Clone, Default)]
pub struct Facts {
    /// On-demand idle.
    pub idle: bool,
    /// Phase 3 is moving to another home.
    pub moving: bool,
    /// The home bootstrap (Phase 3's, or the only bootstrap connected).
    pub home: Option<PeerId>,
    /// The home's configured IPv4 TCP address.
    pub home_addr: Option<SocketAddr>,
    /// The home is connected by a connection that is not being closed.
    pub home_live: bool,
    /// The TCP guard's view of (listening port, home address).
    pub listen_port: Option<u16>,
    pub listening_open: bool,
    pub lock: Option<(u64, LockWhy)>,
    /// When what locks the pair happened ("the original close"; the guard's `PairView::lock_since`).
    pub lock_since: Option<u64>,
    /// A relayed connection runs through the home, or a relayed dial is waiting.
    pub relayed_through_home: bool,
    /// This node holds a reservation on the home (it shares).
    pub reserved_on_home: bool,
    /// The home's TCP connections other than the restored one, open and not being closed.
    pub duplicates: Vec<ConnectionId>,
    /// The home's direct QUIC connections, open and not being closed (B's observation dials, E's
    /// companions and P1's IPv6 dials, which close themselves, are not among them).
    pub quic_home: Vec<ConnectionId>,
}

/// What the event loop is to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Act {
    /// Dial the home from the listening port (port reuse; mark the remote reuse-only in the guard).
    Dial { peer: PeerId, addr: SocketAddr },
    /// Close these new-port connections to the home (this node's own close). `reservation`: this node's
    /// reservation on the home goes with them: ask it again on the same relay at once.
    CloseDuplicates { peer: PeerId, conns: Vec<ConnectionId>, reservation: bool },
    /// Close the restored connection (this node's own close): relayed connections through the home
    /// held the duplicate for [`CLOSE_WAIT_MAX_MS`]; they ride the duplicate, none rides this one.
    CloseRestored { peer: PeerId, conn: ConnectionId },
    /// One home connection (22 Dec): the relay client uses the TCP connection `conn` to the home for
    /// what it sends from now on (new circuits, a reservation). `reserve`: ask this node's reservation
    /// on the home again, over it; the answer comes back by [`HomeRepair::reservation_moved`].
    PreferTcp { peer: PeerId, conn: ConnectionId, reserve: bool },
    /// Close these QUIC connections to the home (this node's own close; the reservation, if any, is on
    /// the TCP connection by now). `at_bound`: relayed connections still ran after [`CLOSE_WAIT_MAX_MS`].
    /// `release`: the old reservation listener rode one of them: let it go as this node's own.
    CloseQuic { peer: PeerId, conns: Vec<ConnectionId>, at_bound: bool, release: bool },
}

/// The reservation's move onto the TCP connection (one home connection, 22 Dec).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Move {
    /// Not asked yet (or not needed: the node holds no reservation on the home).
    Start,
    /// Asked at this time; the bootstrap's answer comes back by [`HomeRepair::reservation_moved`].
    Asked { at: u64 },
    /// Refused (or not allowed by the move rule now): both connections kept, asked again then.
    Wait { until: u64 },
    /// On TCP (or none to move).
    Done { moved: bool },
}

/// The short retry after a restore refused as still locked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Retry {
    /// The original close (or first refusal, or move) the cap is counted from.
    origin: u64,
    /// Waits made so far (the next is `LOCK_RETRY_FIRST_MS << step`).
    step: u32,
    /// This attempt is the clamped last one at `origin + LOCK_RETRY_CAP_MS`: if it is refused, the loop
    /// ends (no next step, nothing clamped again).
    final_attempt: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Nothing to do (the home connection is from the listening port, or there is none).
    Ok,
    /// Waiting for the pair's lock to end (or the back-off).
    Waiting { at: u64, why: Option<LockWhy> },
    /// The dial is out (`conn` once the event loop says); `origin`: the lock's original close;
    /// `retry`: the short retry it belongs to, if it is one.
    /// `reconnect`: there was no TCP connection to the home at the dial (no duplicate to make).
    Dialling { conn: Option<ConnectionId>, since: u64, origin: u64, retry: Option<Retry>, reconnect: bool },
    /// The system refused the restore as still locked: the next attempt then.
    Retrying { next: u64, retry: Retry },
    /// The final attempt was refused too: nothing until then (or a network change).
    GaveUp { until: u64 },
    /// The restored connection is up; the duplicate goes once identify answered (and, `wait_since`,
    /// waits while relayed connections run through the home).
    Up { conn: ConnectionId, since: u64, identified: Option<u64>, wait_since: Option<u64>, reconnect: bool },
    /// The duplicate is kept because its reservation was moved lately; looked at again then (never
    /// left with both open: at `until` the duplicate is closed or kept again by the same rule).
    Kept { conn: ConnectionId, until: u64 },
    /// One home connection (22 Dec): the TCP connection `conn` from the listening port is up and a
    /// QUIC connection to the home is open beside it: the reservation moves to `conn` ([`Move`]),
    /// then the QUIC connection goes once no relayed connection runs through the home (`hold_since`:
    /// since when they hold it), at most [`CLOSE_WAIT_MAX_MS`].
    Single { conn: ConnectionId, step: Move, hold_since: Option<u64> },
    /// The home bootstrap refused or shed the restore: nothing until then, a network change or a wake.
    Rest { until: u64, why: &'static str },
    /// Not now.
    Suspended(&'static str),
}

/// Counters, in the status.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HomeCounters {
    pub restores_started: u64,
    pub restores_ok: u64,
    pub restores_failed: u64,
    pub duplicates_closed: u64,
    pub duplicates_kept: u64,
    pub reservations_moved: u64,
    /// Restores the system refused as still locked (the short retry), and restores given up.
    #[serde(default)]
    pub lock_refusals: u64,
    #[serde(default)]
    pub gave_up: u64,
    /// Restores the home bootstrap refused or shed (fix 4), and restored connections closed because
    /// relayed connections held the duplicate for 10 min (fix 2).
    #[serde(default)]
    pub refused_by_home: u64,
    #[serde(default)]
    pub restored_closed: u64,
    /// One home connection (22 Dec): QUIC connections to the home closed beside the TCP one (of them,
    /// closed at the 10-minute bound with relayed connections still running), and reservation moves
    /// onto the TCP connection the bootstrap refused (both kept, asked again under the move rule).
    #[serde(default)]
    pub quic_closed: u64,
    #[serde(default)]
    pub quic_closed_at_bound: u64,
    #[serde(default)]
    pub quic_moves_refused: u64,
    /// Reconnects the home refused or shed that got their one later retry (22 Dec).
    #[serde(default)]
    pub shed_retries: u64,
}

/// The home part of the status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HomeStatus {
    pub peer_id: String,
    /// A TCP connection from the listening port to the home is open.
    pub listening: bool,
    /// `ok`, `waiting_lock`, `waiting_relayed` (the time has come, but relayed connections run through
    /// the home), `dialling`, `up`, `retrying` (refused as still locked; `why` `lock_refused`, or
    /// `final_attempt` for the last one), `gave_up` (until `restore_in_s` or a network change),
    /// `waiting_trigger` (the home refused or shed it; `why` `refused_by_home` or `closed_by_home`; until
    /// `restore_in_s`, a network change or a wake), `kept_duplicate` (`why` `relayed_through_home`, then
    /// `restore_in_s` until the restored connection is closed instead; or `reservation_moved_lately`),
    /// `suspended`. `waiting_reconnect` (no TCP connection to the home: the reconnect's jitter; `why`
    /// `shed_retry` for the one retry after the home refused or shed it). `ok` with a `why` starting
    /// `quic_home_` while a QUIC connection to the home is still open beside the TCP one (22 Dec):
    /// `quic_home_moving_reservation`, `quic_home_move_waits` (`restore_in_s` until the move is asked
    /// again), `quic_home_relayed` (`restore_in_s` until it is closed anyway).
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restore_in_s: Option<u64>,
}

/// The `punch.tcp_repair` status block. No peer addresses (owner's decision 13).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TcpRepairStatus {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub listen_port_v4: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home: Option<HomeStatus>,
    /// Work item A's count of open TCP v4 connections from the listening port that keep the router's
    /// mapping (with the address book on).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub book_listening_tcp_v4: Option<usize>,
    pub counters: HomeCounters,
    pub guard: GuardCounters,
    /// The pairs the ledger follows now.
    pub pairs: usize,
    /// The last reservation moved off a duplicate: ms from its close to the reservation back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_reservation_gap_ms: Option<u64>,
    /// This node's own QUIC connections to its home open now (one home connection, 22 Dec: 0 once the
    /// TCP connection from the listening port is its only one; a connection the bootstrap opened, its
    /// address test's dial-back, is not counted).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub quic_home: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// The state machine.
#[derive(Debug)]
pub struct HomeRepair {
    phase: Phase,
    home: Option<PeerId>,
    backoff_ms: u64,
    next_at: u64,
    moves: VecDeque<(PeerId, u64)>,
    jitter: Jitter,
    /// The jittered restore time drawn for a lock end (drawn once per lock end).
    jittered: Option<(u64, u64)>,
    /// The wait for relayed connections was logged (once per wait).
    relayed_logged: bool,
    /// The jitter's top ([`JITTER_MAX_MS`]; the tests that are not about the jitter set 0).
    jitter_max: u64,
    /// The last restored connection, until [`SHED_WINDOW_MS`] after it came up, and whether it was a
    /// reconnect.
    recent: Option<(ConnectionId, u64, bool)>,
    /// A reconnect the home refused or shed got its one later retry (22 Dec); cleared once a
    /// reconnect outlives [`SHED_WINDOW_MS`], and by a network change, a wake or a new home.
    shed_retry_used: bool,
    /// When that retry is due (for the status).
    shed_retry_at: Option<u64>,
    pub counters: HomeCounters,
    pub last_reservation_gap_ms: Option<u64>,
}

impl Default for HomeRepair {
    fn default() -> Self {
        HomeRepair::new()
    }
}

impl HomeRepair {
    pub fn new() -> HomeRepair {
        HomeRepair::with_seed(0x5eed)
    }

    /// `seed`: the jitter's (tests fix it).
    pub fn with_seed(seed: u64) -> HomeRepair {
        HomeRepair {
            phase: Phase::Ok,
            home: None,
            backoff_ms: BACKOFF_MS,
            next_at: 0,
            moves: VecDeque::new(),
            jitter: Jitter::new(seed),
            jittered: None,
            relayed_logged: false,
            jitter_max: JITTER_MAX_MS,
            recent: None,
            shed_retry_used: false,
            shed_retry_at: None,
            counters: HomeCounters::default(),
            last_reservation_gap_ms: None,
        }
    }

    fn reset(&mut self, home: Option<PeerId>) {
        self.home = home;
        self.phase = Phase::Ok;
        self.backoff_ms = BACKOFF_MS;
        self.next_at = 0;
        self.jittered = None;
        self.relayed_logged = false;
        self.recent = None;
        self.shed_retry_used = false;
        self.shed_retry_at = None;
    }

    /// When to restore for a lock ending at `until` (`origin`: what locks the pair happened then, the
    /// short retry's "original close"): its end + 1 s + 0-60 s, drawn once per lock end. The draw never
    /// moves it past `origin` + 310 s, the short retry's final attempt (it stays at or after the lock's
    /// end + 1 s, even if that came later). With today's figures (lock ≤ origin + 125 s) the draw ends by
    /// origin + 186 s, so the clamp never bites; it is there so a longer figure cannot put the first
    /// attempt after the final one.
    fn restore_at(&mut self, until: u64, origin: Option<u64>) -> u64 {
        match self.jittered {
            Some((u, at)) if u == until => at,
            _ => {
                let earliest = until + 1_000;
                let mut at = self.jitter_from(earliest);
                if let Some(o) = origin {
                    at = at.min((o + LOCK_RETRY_CAP_MS).max(earliest));
                }
                self.jittered = Some((until, at));
                at
            }
        }
    }

    /// `from` + 0 to the jitter's top (drawn now).
    fn jitter_from(&mut self, from: u64) -> u64 {
        let at = from + (self.jitter.unit() * (self.jitter_max + 1) as f64) as u64;
        at.min(from + self.jitter_max)
    }

    /// A local network change: a short retry, a give-up, a wait after the home refused, and the back-off
    /// end; the next tick looks afresh.
    pub fn network_changed(&mut self) {
        if matches!(self.phase, Phase::Retrying { .. } | Phase::GaveUp { .. } | Phase::Waiting { .. } | Phase::Rest { .. }) {
            self.phase = Phase::Ok;
        }
        self.backoff_ms = BACKOFF_MS;
        self.next_at = 0;
        self.jittered = None;
        self.shed_retry_used = false;
        self.shed_retry_at = None;
    }

    /// The home refused or shed `reconnect`'s dial (22 Dec): a reconnect (no TCP connection to the home
    /// at all) gets ONE retry at a random time [`SHED_RETRY_MIN_MS`]-[`SHED_RETRY_MAX_MS`] later; after
    /// that one, and for every restore (a TCP connection to the home on a new port), the rest of fix 4.
    fn refused_or_shed(&mut self, why: &'static str, reconnect: bool, now: u64) {
        if !reconnect || self.shed_retry_used {
            self.shed_retry_at = None;
            self.rest(why, now);
            return;
        }
        self.shed_retry_used = true;
        self.counters.shed_retries += 1;
        self.next_at = 0;
        self.backoff_ms = BACKOFF_MS;
        self.jittered = None;
        let span = SHED_RETRY_MAX_MS - SHED_RETRY_MIN_MS;
        let at = now + SHED_RETRY_MIN_MS + ((self.jitter.unit() * (span + 1) as f64) as u64).min(span);
        self.shed_retry_at = Some(at);
        self.phase = Phase::Waiting { at, why: None };
        tracing::info!(home = ?self.home, why, in_s = (at - now) / 1000, "tcp repair: the home bootstrap did not take the reconnect; one more try later");
    }

    /// The home refused or shed the restore (fix 4): no back-off retries; the next network change, wake
    /// or [`HOME_REFUSED_WAIT_MS`].
    fn rest(&mut self, why: &'static str, now: u64) {
        self.counters.refused_by_home += 1;
        self.next_at = 0;
        self.backoff_ms = BACKOFF_MS;
        self.jittered = None;
        self.phase = Phase::Rest { until: now + HOME_REFUSED_WAIT_MS, why };
        tracing::info!(home = ?self.home, why, "tcp repair: the home bootstrap did not take the restore; tried again after a network change, a wake or 30 min");
    }

    /// The relayed-connection check before a restore dial (fix 2): `true` = wait, re-checked next tick.
    /// Only when a TCP connection to the home is open on a new port (`duplicates`), so the restore would
    /// make a second one. With none (the home live over QUIC only, e.g. after a bootstrap restart) the
    /// dial is the node's TCP reconnect, its only one (RESTART-RESTORE-1222: `bootstrap_retry` counts
    /// QUIC as connected): never held back for relayed traffic (the owner, 22 Dec).
    fn held_by_relayed(&mut self, f: &Facts, peer: PeerId) -> bool {
        if !f.relayed_through_home || f.duplicates.is_empty() {
            self.relayed_logged = false;
            return false;
        }
        if !self.relayed_logged {
            self.relayed_logged = true;
            tracing::info!(%peer, "tcp repair: relayed connections run through the home; the restore waits until they end");
        }
        true
    }

    /// The restore dial, if one is out.
    pub fn dial(&self) -> Option<ConnectionId> {
        match self.phase {
            Phase::Dialling { conn, .. } => conn,
            _ => None,
        }
    }

    /// The restored connection, while the duplicate is still to be closed or kept.
    pub fn restored(&self) -> Option<ConnectionId> {
        match self.phase {
            Phase::Up { conn, .. } | Phase::Kept { conn, .. } | Phase::Single { conn, .. } => Some(conn),
            _ => None,
        }
    }

    /// Whether `conn` is this machine's (its dial or the connection it made).
    pub fn is_ours(&self, conn: &ConnectionId) -> bool {
        self.dial().as_ref() == Some(conn) || self.restored().as_ref() == Some(conn)
    }

    fn reservation_move_allowed(&mut self, peer: PeerId, now: u64) -> bool {
        while self.moves.front().is_some_and(|(_, t)| now.saturating_sub(*t) >= HOUR_MS) {
            self.moves.pop_front();
        }
        self.moves.len() < RESERVATION_MOVES_PER_HOUR && !self.moves.iter().any(|(p, t)| *p == peer && now.saturating_sub(*t) < RESERVATION_MOVE_EVERY_MS)
    }

    /// Every heal tick.
    pub fn tick(&mut self, f: &Facts, now: u64) -> Vec<Act> {
        if f.home != self.home {
            self.reset(f.home);
        }
        let why = if f.idle {
            Some("idle")
        } else if f.moving {
            Some("home_moving")
        } else if f.home.is_none() {
            Some("no_home")
        } else if f.listen_port.is_none() {
            Some("no_tcp_v4_listener")
        } else if f.home_addr.is_none() {
            Some("no_home_tcp_v4_address")
        } else {
            None
        };
        if let Some(why) = why {
            // A give-up keeps its 30 minutes through a suspension; a wait after the home refused keeps
            // its own through every suspension but idleness (a wake ends it: fix 4). A restored pair
            // waiting to settle keeps that through all but idleness (the idle close ends both) and a
            // home move.
            // The one retry of a shed reconnect (22 Dec) keeps its time as the rest does. One home
            // connection's step keeps through all but idleness and a home move, as `Up`.
            let shed_retry = matches!(self.phase, Phase::Waiting { at, .. } if self.shed_retry_at == Some(at));
            let keep = match self.phase {
                Phase::GaveUp { .. } => true,
                Phase::Rest { .. } => !f.idle,
                Phase::Waiting { .. } if shed_retry => !f.idle,
                Phase::Up { .. } | Phase::Kept { .. } | Phase::Dialling { .. } | Phase::Single { .. } => !(f.idle || f.moving),
                _ => false,
            };
            if !keep {
                self.phase = Phase::Suspended(why);
                self.relayed_logged = false;
            }
            if f.idle {
                // A wake ends the rest (fix 4) and gives a later reconnect its one retry again.
                self.shed_retry_used = false;
                self.shed_retry_at = None;
            }
            return Vec::new();
        }
        // A reconnect that outlived the shed window was taken: a later one gets its retry again.
        if self.recent.is_some_and(|(_, until, _)| now >= until) {
            self.recent = None;
            self.shed_retry_used = false;
        }
        let (peer, addr) = (f.home.expect("checked"), f.home_addr.expect("checked"));
        match self.phase {
            Phase::Dialling { since, .. } => {
                if now.saturating_sub(since) >= DIAL_SAFETY_MS {
                    self.failed(f.lock, now);
                }
                Vec::new()
            }
            Phase::Up { conn, since, identified, wait_since, reconnect } => {
                // With no TCP duplicate there is nothing to close, so nothing to wait 2 s for: settled
                // as soon as identify answered (22 Dec: a reservation riding a QUIC connection beside
                // it moves before a bootstrap over its soft limit sheds the unused TCP one, 5 s).
                let ready = identified.map_or(now.saturating_sub(since) >= IDENTIFY_WAIT_MS, |t| f.duplicates.is_empty() || now >= t + CLOSE_AFTER_IDENTIFY_MS);
                if !ready {
                    return Vec::new();
                }
                self.settle(f, peer, conn, since, identified, wait_since, reconnect, now)
            }
            Phase::Kept { conn, until } => {
                if f.duplicates.is_empty() {
                    // One TCP connection left: done, but for a QUIC one beside it (22 Dec).
                    return self.enter_single(f, peer, conn, now);
                }
                if now < until {
                    return Vec::new();
                }
                // The reservation's limit is over: decide again (close it, or keep it once more).
                self.settle(f, peer, conn, until, Some(until), None, false, now)
            }
            Phase::Single { conn, step, hold_since } => self.single(f, peer, conn, step, hold_since, now),
            Phase::GaveUp { until } if now < until => Vec::new(),
            // (A home connection lost and made again meanwhile is not a trigger: the wait goes on.)
            Phase::Rest { until, .. } if now < until && !f.listening_open => Vec::new(),
            Phase::Retrying { next, retry } => {
                if !f.home_live || f.listening_open {
                    self.phase = Phase::Ok;
                    return Vec::new();
                }
                if now < next || self.held_by_relayed(f, peer) {
                    return Vec::new();
                }
                self.counters.restores_started += 1;
                self.phase = Phase::Dialling { conn: None, since: now, origin: retry.origin, retry: Some(retry), reconnect: f.duplicates.is_empty() };
                vec![Act::Dial { peer, addr }]
            }
            _ => {
                if !f.home_live || f.listening_open {
                    if f.listening_open {
                        self.backoff_ms = BACKOFF_MS;
                        self.next_at = 0;
                        self.shed_retry_at = None;
                    }
                    self.phase = Phase::Ok;
                    self.relayed_logged = false;
                    // One home connection (22 Dec): the listening-port connection (the home's only TCP
                    // one) came by another dial than this machine's, with a QUIC one beside it.
                    if let [tcp] = f.duplicates[..] {
                        if f.home_live && f.listening_open {
                            return self.enter_single(f, peer, tcp, now);
                        }
                    }
                    return Vec::new();
                }
                let lock_end = f.lock.map(|(t, _)| self.restore_at(t, f.lock_since)).unwrap_or(0);
                // A restore time already set stays when the ledger's lock has run out meanwhile (its end
                // + 1 s + the jitter comes after the lock's end itself).
                let waiting = match self.phase {
                    Phase::Waiting { at, .. } => at,
                    _ => 0,
                };
                let mut at = lock_end.max(self.next_at).max(waiting);
                // Fix 3 (22 Dec, as the owner extended it after the restart investigation): a restore
                // with no lock gets the same 0-60 s from now (drawn once: the wait keeps it). Above all
                // the reconnect of a node whose home came back over QUIC only: after a bootstrap restart
                // every such node dialled at the next 5 s tick.
                if f.lock.is_none() && !matches!(self.phase, Phase::Waiting { .. }) && at <= now {
                    at = self.jitter_from(now);
                }
                let why = match self.phase {
                    Phase::Waiting { why, .. } => f.lock.map(|(_, w)| w).or(why),
                    _ => f.lock.map(|(_, w)| w),
                };
                if now < at {
                    if !matches!(self.phase, Phase::Waiting { .. }) {
                        tracing::info!(%peer, in_s = (at - now).div_ceil(1000), lock = ?f.lock.map(|(_, w)| w.as_str()), "tcp repair: the home connection is not from the listening port; restoring it when the lock ends");
                    }
                    self.phase = Phase::Waiting { at, why };
                    return Vec::new();
                }
                // Fix 2 (22 Dec): never dial the restore while relayed connections run through the home
                // and a TCP connection to it is open on a new port (the relay client keeps them on its
                // first connection, that duplicate, so the restore would make the node hold both). Wait;
                // looked at again every heal tick. (No TCP connection at all: the reconnect, never held.)
                if self.held_by_relayed(f, peer) {
                    self.phase = Phase::Waiting { at, why };
                    return Vec::new();
                }
                self.counters.restores_started += 1;
                let origin = f.lock_since.unwrap_or(now);
                self.phase = Phase::Dialling { conn: None, since: now, origin, retry: None, reconnect: f.duplicates.is_empty() };
                vec![Act::Dial { peer, addr }]
            }
        }
    }

    /// The restored connection is up and has answered: close the new-port duplicate when nothing rides
    /// it. While relayed connections run through the home it waits (looked at every tick); after
    /// [`CLOSE_WAIT_MAX_MS`] of that the restored connection goes instead (fix 2: never two for good).
    #[allow(clippy::too_many_arguments)]
    fn settle(&mut self, f: &Facts, peer: PeerId, conn: ConnectionId, since: u64, identified: Option<u64>, wait_since: Option<u64>, reconnect: bool, now: u64) -> Vec<Act> {
        if f.duplicates.is_empty() {
            // No TCP duplicate; a QUIC connection to the home beside it goes next (22 Dec).
            return self.enter_single(f, peer, conn, now);
        }
        if f.relayed_through_home {
            let since_wait = wait_since.unwrap_or(now);
            if wait_since.is_none() {
                self.counters.duplicates_kept += 1;
                tracing::info!(%peer, "tcp repair: the duplicate waits for the relayed connections through the home to end");
            }
            if now.saturating_sub(since_wait) >= CLOSE_WAIT_MAX_MS {
                self.counters.restored_closed += 1;
                tracing::info!(%peer, "tcp repair: relayed connections ran through the home for 10 min; closing the restored connection instead (tried again later)");
                self.next_at = now + self.backoff_ms;
                self.backoff_ms = (self.backoff_ms * 2).min(BACKOFF_MAX_MS);
                self.jittered = None;
                self.relayed_logged = false;
                self.phase = Phase::Waiting { at: self.next_at, why: None };
                return vec![Act::CloseRestored { peer, conn }];
            }
            self.phase = Phase::Up { conn, since, identified, wait_since: Some(since_wait), reconnect };
            return Vec::new();
        }
        if f.reserved_on_home {
            if !self.reservation_move_allowed(peer, now) {
                self.counters.duplicates_kept += 1;
                tracing::info!(%peer, "tcp repair: duplicate kept (its reservation was moved lately)");
                self.phase = Phase::Kept { conn, until: now + RESERVATION_MOVE_EVERY_MS };
                return Vec::new();
            }
            self.moves.push_back((peer, now));
            self.counters.reservations_moved += 1;
        }
        self.counters.duplicates_closed += f.duplicates.len() as u64;
        self.phase = Phase::Ok;
        vec![Act::CloseDuplicates { peer, conns: f.duplicates.clone(), reservation: f.reserved_on_home }]
    }

    /// One home connection (owner, 22 Dec): the TCP connection `conn` from the listening port is the
    /// home's; if a QUIC connection to the home is open beside it, the reservation moves to `conn` and
    /// the QUIC one goes ([`HomeRepair::single`]); otherwise nothing to do.
    fn enter_single(&mut self, f: &Facts, peer: PeerId, conn: ConnectionId, now: u64) -> Vec<Act> {
        if f.quic_home.is_empty() {
            self.phase = Phase::Ok;
            return Vec::new();
        }
        tracing::info!(%peer, quic = f.quic_home.len(), reservation = f.reserved_on_home, "tcp repair: a QUIC connection to the home is open beside the listening-port one; moving to one connection");
        self.single(f, peer, conn, Move::Start, None, now)
    }

    /// One home connection, every tick: first the reservation onto the TCP connection (under the
    /// reservation-move rule; refused: both kept, asked again under the rule), then the QUIC
    /// connection's close once no relayed connection runs through the home, at most
    /// [`CLOSE_WAIT_MAX_MS`] after they began holding it (then closed anyway: the reservation is on
    /// TCP, so the node stays reachable; a circuit still on QUIC has had the whole bound).
    fn single(&mut self, f: &Facts, peer: PeerId, conn: ConnectionId, step: Move, hold_since: Option<u64>, now: u64) -> Vec<Act> {
        if !f.listening_open || f.quic_home.is_empty() {
            // The TCP connection went (the plain rules again), or the QUIC one did: one connection.
            self.phase = Phase::Ok;
            return Vec::new();
        }
        let mut acts = Vec::new();
        let step = match step {
            Move::Wait { until } if now < until => step,
            Move::Start | Move::Wait { .. } => {
                if !f.reserved_on_home {
                    // Nothing to move; what the relay client sends from now on goes over TCP.
                    acts.push(Act::PreferTcp { peer, conn, reserve: false });
                    Move::Done { moved: false }
                } else if self.reservation_move_allowed(peer, now) {
                    self.moves.push_back((peer, now));
                    self.counters.reservations_moved += 1;
                    self.phase = Phase::Single { conn, step: Move::Asked { at: now }, hold_since };
                    return vec![Act::PreferTcp { peer, conn, reserve: true }];
                } else {
                    let until = self.next_move_allowed(peer, now);
                    if !matches!(step, Move::Wait { .. }) {
                        tracing::info!(%peer, in_s = (until - now).div_ceil(1000), "tcp repair: the reservation was moved lately; the QUIC connection to the home stays until it may move again");
                    }
                    Move::Wait { until }
                }
            }
            Move::Asked { at } if now.saturating_sub(at) >= DIAL_SAFETY_MS => {
                // No answer: as a refusal.
                self.move_refused(peer, now)
            }
            s @ (Move::Asked { .. } | Move::Done { .. }) => s,
        };
        if !matches!(step, Move::Done { .. }) {
            self.phase = Phase::Single { conn, step, hold_since };
            return acts;
        }
        if f.relayed_through_home {
            let since = hold_since.unwrap_or(now);
            if hold_since.is_none() {
                tracing::info!(%peer, "tcp repair: the QUIC connection to the home waits for the relayed connections through the home to end");
            }
            if now.saturating_sub(since) < CLOSE_WAIT_MAX_MS {
                self.phase = Phase::Single { conn, step, hold_since: Some(since) };
                return acts;
            }
            self.counters.quic_closed_at_bound += 1;
            tracing::info!(%peer, "tcp repair: relayed connections ran through the home for 10 min; closing the QUIC connection to it anyway (the reservation is on the listening-port one)");
        }
        self.counters.quic_closed += f.quic_home.len() as u64;
        self.phase = Phase::Ok;
        let at_bound = f.relayed_through_home;
        acts.push(Act::CloseQuic { peer, conns: f.quic_home.clone(), at_bound, release: matches!(step, Move::Done { moved: true }) });
        acts
    }

    /// When the move rule next allows a move for `peer` (at most once per relay in 10 min, 3 an hour).
    fn next_move_allowed(&mut self, peer: PeerId, now: u64) -> u64 {
        let per_relay = self.moves.iter().filter(|(p, _)| *p == peer).map(|(_, t)| t + RESERVATION_MOVE_EVERY_MS).max().unwrap_or(0);
        let per_hour = if self.moves.len() >= RESERVATION_MOVES_PER_HOUR {
            self.moves.iter().rev().nth(RESERVATION_MOVES_PER_HOUR - 1).map(|(_, t)| t + HOUR_MS).unwrap_or(0)
        } else {
            0
        };
        per_relay.max(per_hour).max(now + 1)
    }

    fn move_refused(&mut self, peer: PeerId, now: u64) -> Move {
        self.counters.quic_moves_refused += 1;
        let until = self.next_move_allowed(peer, now);
        tracing::info!(%peer, in_s = (until - now).div_ceil(1000), "tcp repair: the bootstrap did not take the reservation on the listening-port connection; both connections stay, asked again then");
        Move::Wait { until }
    }

    /// The bootstrap's answer to the reservation asked over the TCP connection ([`Act::PreferTcp`]
    /// with `reserve`): `ok` → the QUIC connection may go; refused → both kept, asked again under the
    /// move rule.
    pub fn reservation_moved(&mut self, ok: bool, now: u64) {
        let Phase::Single { conn, step: Move::Asked { .. }, hold_since } = self.phase else { return };
        let step = if ok {
            tracing::info!(home = ?self.home, "tcp repair: the reservation is on the listening-port connection");
            Move::Done { moved: true }
        } else {
            let peer = self.home.expect("a home in this phase");
            self.move_refused(peer, now)
        };
        self.phase = Phase::Single { conn, step, hold_since };
    }

    /// The restore dial went out as `conn` (`None`: the swarm refused it).
    pub fn dialled(&mut self, conn: Option<ConnectionId>, lock: Option<(u64, LockWhy)>, now: u64) {
        match conn {
            Some(c) => {
                if let Phase::Dialling { since, origin, retry, reconnect, .. } = self.phase {
                    self.phase = Phase::Dialling { conn: Some(c), since, origin, retry, reconnect };
                }
            }
            None => self.failed(lock, now),
        }
    }

    fn failed(&mut self, lock: Option<(u64, LockWhy)>, now: u64) {
        self.counters.restores_failed += 1;
        self.next_at = (now + self.backoff_ms).max(lock.map(|(t, _)| t + 1_000).unwrap_or(0));
        self.backoff_ms = (self.backoff_ms * 2).min(BACKOFF_MAX_MS);
        self.phase = Phase::Waiting { at: self.next_at, why: lock.map(|(_, w)| w) };
    }

    /// The restore dial failed (`lock`: the guard's view after it). `lock_refused`: the system refused
    /// it as still locked (the short retry); otherwise the dial reached for the home and failed there
    /// (fix 4: wait for a trigger). The event loop uses [`HomeRepair::dial_failed_as`], which also knows
    /// failures on this device (the back-off).
    pub fn dial_failed(&mut self, conn: ConnectionId, lock_refused: bool, lock: Option<(u64, LockWhy)>, now: u64) -> bool {
        self.dial_failed_as(conn, if lock_refused { RestoreFailure::Locked } else { RestoreFailure::ByHome }, lock, now)
    }

    /// The restore dial failed, for `why`: [`RestoreFailure::Locked`] → the short retry (5, 10, 20 s …,
    /// the last at close + 310 s); [`RestoreFailure::ByHome`] → nothing until the next network change,
    /// wake or 30 min (also inside the short retry: it ends it); [`RestoreFailure::Here`] → the back-off.
    pub fn dial_failed_as(&mut self, conn: ConnectionId, why: RestoreFailure, lock: Option<(u64, LockWhy)>, now: u64) -> bool {
        if self.dial() != Some(conn) {
            return false;
        }
        let Phase::Dialling { origin, retry, reconnect, .. } = self.phase else { return false };
        match why {
            RestoreFailure::Here => {
                self.failed(lock, now);
                return true;
            }
            RestoreFailure::ByHome => {
                self.counters.restores_failed += 1;
                // A reconnect's first refusal outside the short retry: its one later retry (22 Dec).
                self.refused_or_shed("refused_by_home", reconnect && retry.is_none(), now);
                return true;
            }
            RestoreFailure::Locked => {}
        }
        self.counters.lock_refusals += 1;
        let r = retry.unwrap_or(Retry { origin, step: 0, final_attempt: false });
        if r.final_attempt {
            // The clamped last attempt: the loop ends here, and nothing is clamped again.
            self.counters.gave_up += 1;
            self.phase = Phase::GaveUp { until: now + GIVE_UP_FOR_MS };
            tracing::info!(home = ?self.home, "tcp repair: the pair is still locked 310 s after the close; the home connection stays on its new port (tried again after a network change or 30 min)");
            return true;
        }
        let cap = r.origin + LOCK_RETRY_CAP_MS;
        let next = now.saturating_add(LOCK_RETRY_FIRST_MS.saturating_mul(1u64 << r.step.min(20)));
        self.phase = if next >= cap {
            Phase::Retrying { next: cap.max(now), retry: Retry { final_attempt: true, ..r } }
        } else {
            Phase::Retrying { next, retry: Retry { step: r.step + 1, ..r } }
        };
        true
    }

    /// The restore dial connected; `from_listening_port`: the guard says the pair is open. `false`:
    /// close it (it is not what was asked for), and try again later.
    pub fn established(&mut self, conn: ConnectionId, from_listening_port: bool, now: u64) -> bool {
        if self.dial() != Some(conn) {
            return true;
        }
        if !from_listening_port {
            self.failed(None, now);
            return false;
        }
        let reconnect = matches!(self.phase, Phase::Dialling { reconnect: true, .. });
        self.counters.restores_ok += 1;
        self.recent = Some((conn, now + SHED_WINDOW_MS, reconnect));
        self.backoff_ms = BACKOFF_MS;
        self.next_at = 0;
        self.shed_retry_at = None;
        self.phase = Phase::Up { conn, since: now, identified: None, wait_since: None, reconnect };
        true
    }

    /// Identify answered on `conn`.
    pub fn identified(&mut self, conn: ConnectionId, now: u64) {
        if let Phase::Up { conn: c, since, identified: None, wait_since, reconnect } = self.phase {
            if c == conn {
                self.phase = Phase::Up { conn, since, identified: Some(now), wait_since, reconnect };
            }
        }
    }

    /// A connection closed by this node (or by its own idle timeout).
    pub fn closed(&mut self, conn: ConnectionId) {
        if self.restored() == Some(conn) {
            self.phase = Phase::Ok;
        }
    }

    /// A connection closed by the other end (or lost). The restored connection closed so before it
    /// settled, or within [`SHED_WINDOW_MS`] of coming up, is a restore the home shed (fix 4): no
    /// back-off retries.
    pub fn closed_by_home(&mut self, conn: ConnectionId, now: u64) {
        let recent = self.recent.filter(|(c, until, _)| *c == conn && now < *until);
        if self.restored() == Some(conn) || recent.is_some() {
            let reconnect = match self.phase {
                Phase::Up { reconnect, .. } => reconnect,
                _ => recent.is_some_and(|(_, _, r)| r),
            };
            self.recent = None;
            self.refused_or_shed("closed_by_home", reconnect, now);
        }
    }

    /// The home part of the status.
    pub fn status(&self, f: &Facts, now: u64) -> Option<HomeStatus> {
        let peer = f.home?;
        let secs = |t: u64| Some(t.saturating_sub(now).div_ceil(1000));
        let s = |w: &str| Some(w.to_string());
        let (state, why, restore_in) = match self.phase {
            Phase::Ok => ("ok", None, None),
            Phase::Waiting { at, .. } if now >= at && f.relayed_through_home && !f.duplicates.is_empty() => ("waiting_relayed", None, None),
            Phase::Waiting { at, why: None } if f.duplicates.is_empty() => ("waiting_reconnect", (self.shed_retry_at == Some(at)).then(|| "shed_retry".to_string()), secs(at)),
            Phase::Waiting { at, why } => ("waiting_lock", why.map(|w| w.as_str().to_string()), secs(at)),
            Phase::Dialling { .. } => ("dialling", None, None),
            Phase::Retrying { next, .. } if now >= next && f.relayed_through_home && !f.duplicates.is_empty() => ("waiting_relayed", None, None),
            Phase::Retrying { next, retry } => ("retrying", s(if retry.final_attempt { "final_attempt" } else { "lock_refused" }), secs(next)),
            Phase::GaveUp { until } => ("gave_up", s("locked_310s_after_the_close"), secs(until)),
            Phase::Rest { until, why } => ("waiting_trigger", s(why), secs(until)),
            Phase::Up { wait_since: Some(w), .. } => ("kept_duplicate", s("relayed_through_home"), secs(w + CLOSE_WAIT_MAX_MS)),
            Phase::Up { .. } => ("up", None, None),
            Phase::Kept { until, .. } => ("kept_duplicate", s("reservation_moved_lately"), secs(until)),
            // One home connection (22 Dec): the TCP connection is ready ("ok"); the QUIC one beside it
            // is on its way out.
            Phase::Single { step: Move::Wait { until }, .. } => ("ok", s("quic_home_move_waits"), secs(until)),
            Phase::Single { step: Move::Start | Move::Asked { .. }, .. } => ("ok", s("quic_home_moving_reservation"), None),
            Phase::Single { hold_since: Some(h), .. } => ("ok", s("quic_home_relayed"), secs(h + CLOSE_WAIT_MAX_MS)),
            Phase::Single { .. } => ("ok", s("quic_home_closing"), None),
            Phase::Suspended(w) => ("suspended", s(w), None),
        };
        Some(HomeStatus { peer_id: peer.to_base58(), listening: f.listening_open, state: state.into(), why, restore_in_s: restore_in })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A restore machine without the jitter (for the tests that are not about it: no-lock restores dial
    /// at once, as before 22 Dec).
    fn quiet(seed: u64) -> HomeRepair {
        let mut r = HomeRepair::with_seed(seed);
        r.jitter_max = 0;
        r
    }

    fn conn() -> ConnectionId {
        libp2p::swarm::dial_opts::DialOpts::peer_id(PeerId::random()).build().connection_id()
    }

    fn facts(home: PeerId, lock: Option<(u64, LockWhy)>, dup: Vec<ConnectionId>) -> Facts {
        Facts {
            home: Some(home),
            home_addr: Some("203.0.113.7:4001".parse().unwrap()),
            home_live: true,
            listen_port: Some(4112),
            listening_open: false,
            lock,
            duplicates: dup,
            ..Facts::default()
        }
    }

    #[test]
    fn a_home_off_the_listening_port_is_dialled_again_when_the_lock_ends_and_not_before() {
        // The figures per system come from the ledger (tcp_guard's tests: macOS 33 s, Windows 125 s,
        // Linux 66 s after a refusal or move); here: the lock's end + 1 s + 0-10 s of jitter.
        for (lock_ms, why) in [(33_000, LockWhy::ClosedHere), (125_000, LockWhy::ClosedHere), (66_000, LockWhy::MovedPort), (1_100, LockWhy::ClosedByPeer)] {
            let home = PeerId::random();
            let dup = conn();
            let mut r = HomeRepair::new();
            let f = facts(home, Some((lock_ms, why)), vec![dup]);
            assert!(r.tick(&f, 0).is_empty());
            assert_eq!(r.status(&f, 0).unwrap().state, "waiting_lock");
            assert_eq!(r.status(&f, 0).unwrap().why.as_deref(), Some(why.as_str()));
            let Phase::Waiting { at, .. } = r.phase else { panic!() };
            assert!(at >= lock_ms + 1_000 && at <= lock_ms + 1_000 + JITTER_MAX_MS, "{at}");
            assert!(r.tick(&f, at - 1).is_empty(), "not before the restore's time");
            let a = r.tick(&f, at);
            assert_eq!(a, vec![Act::Dial { peer: home, addr: "203.0.113.7:4001".parse().unwrap() }]);
            // Up from the listening port; identify; 2 s later the duplicate goes.
            let c = conn();
            r.dialled(Some(c), None, at);
            assert!(r.is_ours(&c));
            assert!(r.established(c, true, at + 100));
            r.identified(c, at + 200);
            let mut f2 = facts(home, None, vec![dup]);
            f2.listening_open = true;
            assert!(r.tick(&f2, at + 2_199).is_empty());
            assert_eq!(r.tick(&f2, at + 2_200), vec![Act::CloseDuplicates { peer: home, conns: vec![dup], reservation: false }]);
            assert_eq!((r.counters.restores_ok, r.counters.duplicates_closed), (1, 1));
        }
    }

    #[test]
    fn nothing_happens_while_the_home_is_on_the_listening_port() {
        let home = PeerId::random();
        let mut r = quiet(0);
        let mut f = facts(home, None, vec![]);
        f.listening_open = true;
        assert!(r.tick(&f, 0).is_empty());
        assert_eq!(r.status(&f, 0).unwrap().state, "ok");
        assert!(r.status(&f, 0).unwrap().listening);
        // No home connection at all: Phase 3's business.
        let mut f = facts(home, None, vec![]);
        f.home_live = false;
        assert!(r.tick(&f, 0).is_empty());
    }

    #[test]
    fn a_failed_restore_backs_off_to_five_minutes_and_never_before_the_lock() {
        let home = PeerId::random();
        let mut r = quiet(0);
        let f = facts(home, None, vec![conn()]);
        let mut now = 0;
        let mut waits = Vec::new();
        for _ in 0..6 {
            let a = r.tick(&f, now);
            assert!(matches!(a[..], [Act::Dial { .. }]), "{a:?} at {now}");
            let c = conn();
            r.dialled(Some(c), None, now);
            // A failure on this device (not the home's, not a lock): the back-off.
            assert!(r.dial_failed_as(c, RestoreFailure::Here, None, now));
            let Phase::Waiting { at, .. } = r.phase else { panic!() };
            waits.push(at - now);
            now = at;
        }
        assert_eq!(waits, vec![30_000, 60_000, 120_000, 240_000, 300_000, 300_000]);
        // A refusal with a lock: not before it ends.
        let mut r = quiet(0);
        r.tick(&f, 0);
        let c = conn();
        r.dialled(Some(c), None, 0);
        r.dial_failed_as(c, RestoreFailure::Here, Some((100_000, LockWhy::Refused)), 0);
        assert!(r.tick(&f, 100_999).is_empty());
        // (the ledger's lock is in the facts as well, by then ended)
        assert!(matches!(r.tick(&facts(home, None, vec![]), 101_000)[..], [Act::Dial { .. }]));
        // A dial with no answer for 30 s is a failure too.
        let mut r = quiet(0);
        r.tick(&f, 0);
        r.dialled(Some(conn()), None, 0);
        r.tick(&f, DIAL_SAFETY_MS);
        assert_eq!(r.counters.restores_failed, 1);
        // The swarm refused the dial: the same.
        let mut r = quiet(0);
        r.tick(&f, 0);
        r.dialled(None, None, 0);
        assert_eq!(r.counters.restores_failed, 1);
    }

    #[test]
    fn a_restore_that_did_not_leave_from_the_listening_port_is_closed_and_tried_again() {
        let home = PeerId::random();
        let mut r = quiet(0);
        let f = facts(home, None, vec![conn()]);
        r.tick(&f, 0);
        let c = conn();
        r.dialled(Some(c), None, 0);
        assert!(!r.established(c, false, 10));
        assert_eq!(r.counters.restores_failed, 1);
        assert!(r.tick(&f, 29_999).is_empty());
        assert!(matches!(r.tick(&f, 30_010)[..], [Act::Dial { .. }]));
    }

    #[test]
    fn suspended_while_idle_moving_or_without_a_listener_and_reset_on_a_new_home() {
        let home = PeerId::random();
        let mut r = quiet(0);
        for (set, why) in [
            (Box::new(|f: &mut Facts| f.idle = true) as Box<dyn Fn(&mut Facts)>, "idle"),
            (Box::new(|f: &mut Facts| f.moving = true), "home_moving"),
            (Box::new(|f: &mut Facts| f.listen_port = None), "no_tcp_v4_listener"),
            (Box::new(|f: &mut Facts| f.home_addr = None), "no_home_tcp_v4_address"),
            (Box::new(|f: &mut Facts| f.home = None), "no_home"),
        ] {
            let mut f = facts(home, None, vec![conn()]);
            set(&mut f);
            assert!(r.tick(&f, 0).is_empty());
            if f.home.is_some() {
                assert_eq!(r.status(&f, 0).unwrap(), HomeStatus { peer_id: home.to_base58(), listening: false, state: "suspended".into(), why: Some(why.into()), restore_in_s: None });
            }
        }
        // A home change drops a pending restore.
        let mut r = quiet(0);
        let f = facts(home, Some((50_000, LockWhy::ClosedHere)), vec![conn()]);
        r.tick(&f, 0);
        let other = PeerId::random();
        let a = r.tick(&facts(other, None, vec![conn()]), 1_000);
        assert!(matches!(&a[..], [Act::Dial { peer, .. }] if *peer == other));
    }

    /// A restored pair driven to "up and answered" at `t` (identify at `t`; ready 2 s later).
    fn up_at(r: &mut HomeRepair, home: PeerId, dup: ConnectionId, t: u64) -> ConnectionId {
        let f = facts(home, None, vec![dup]);
        assert!(matches!(r.tick(&f, t)[..], [Act::Dial { .. }]), "{:?}", r.phase);
        let c = conn();
        r.dialled(Some(c), None, t);
        assert!(r.established(c, true, t));
        r.identified(c, t);
        c
    }

    #[test]
    fn no_restore_dial_while_relayed_connections_run_through_the_home() {
        // Fix 2 (22 Dec): the check comes before the dial; it waits, looked at every heal tick.
        for (lock_ms, why) in [(33_000u64, LockWhy::ClosedHere), (66_000, LockWhy::MovedPort), (125_000, LockWhy::ClosedHere)] {
            let home = PeerId::random();
            let mut r = quiet(4);
            let mut f = facts(home, Some((lock_ms, why)), vec![conn()]);
            f.lock_since = Some(0);
            f.relayed_through_home = true;
            assert!(r.tick(&f, 0).is_empty());
            let Phase::Waiting { at, .. } = r.phase else { panic!("{:?}", r.phase) };
            assert_eq!(r.status(&f, 0).unwrap().state, "waiting_lock", "the lock first");
            // The time has come, relayed still running: no dial, every 5 s tick, for 20 min.
            let mut t = at;
            while t < at + 1_200_000 {
                assert!(r.tick(&f, t).is_empty(), "no dial while relayed, at {t}");
                t += 5_000;
            }
            let st = r.status(&f, t).unwrap();
            assert_eq!((st.state.as_str(), st.restore_in_s), ("waiting_relayed", None));
            assert_eq!(r.counters.restores_started, 0);
            // The relayed connection ended: the next tick dials.
            f.relayed_through_home = false;
            f.lock = None;
            assert!(matches!(r.tick(&f, t)[..], [Act::Dial { .. }]));
        }
        // Also in the short retry: a lock refusal, then relayed: the retry waits too.
        let home = PeerId::random();
        let mut r = quiet(4);
        let mut f = facts(home, None, vec![conn()]);
        f.lock_since = Some(0);
        assert!(matches!(r.tick(&f, 40_000)[..], [Act::Dial { .. }]));
        let c = conn();
        r.dialled(Some(c), None, 40_000);
        r.dial_failed_as(c, RestoreFailure::Locked, None, 40_000);
        f.relayed_through_home = true;
        assert!(r.tick(&f, 45_000).is_empty());
        assert!(r.tick(&f, 200_000).is_empty());
        assert_eq!(r.status(&f, 200_000).unwrap().state, "waiting_relayed");
        f.relayed_through_home = false;
        assert!(matches!(r.tick(&f, 205_000)[..], [Act::Dial { .. }]));
        // Without relayed connections nothing waits (the old behaviour).
        let mut r = quiet(4);
        assert!(matches!(r.tick(&facts(home, None, vec![conn()]), 0)[..], [Act::Dial { .. }]));
    }

    #[test]
    fn a_relayed_connection_that_starts_after_the_dial_holds_the_duplicate_until_it_ends() {
        // The race: no relayed connection at the decision, one starts before the restored connection
        // answers. The duplicate waits; once the relayed connection ends, it goes: one connection.
        let home = PeerId::random();
        let dup = conn();
        let mut r = quiet(5);
        let mut f = facts(home, None, vec![dup]);
        assert!(matches!(r.tick(&f, 0)[..], [Act::Dial { .. }]), "relayed false at the decision");
        f.relayed_through_home = true; // starts now, before the next tick
        let c = conn();
        r.dialled(Some(c), None, 100);
        assert!(r.established(c, true, 300));
        r.identified(c, 400);
        f.listening_open = true;
        let mut t = 5_000;
        while t < 300_000 {
            assert!(r.tick(&f, t).is_empty(), "the duplicate waits at {t}");
            t += 5_000;
        }
        let st = r.status(&f, t).unwrap();
        assert_eq!((st.state.as_str(), st.why.as_deref()), ("kept_duplicate", Some("relayed_through_home")));
        assert_eq!(st.restore_in_s, Some((5_000 + CLOSE_WAIT_MAX_MS - t) / 1000));
        assert_eq!(r.counters.duplicates_kept, 1, "counted once");
        f.relayed_through_home = false;
        assert_eq!(r.tick(&f, t), vec![Act::CloseDuplicates { peer: home, conns: vec![dup], reservation: false }]);
        assert_eq!(r.status(&facts(home, None, vec![]), t).unwrap().state, "ok");
        assert_eq!(r.counters.restored_closed, 0);
        // The node goes idle while the duplicate waits: suspended (the idle close ends both).
        let mut r = quiet(5);
        let c = up_at(&mut r, home, dup, 0);
        f.relayed_through_home = true;
        assert!(r.tick(&f, 5_000).is_empty());
        assert!(r.is_ours(&c));
        f.idle = true;
        assert!(r.tick(&f, 10_000).is_empty());
        assert_eq!(r.status(&f, 10_000).unwrap().state, "suspended");
        assert!(!r.is_ours(&c));
    }

    #[test]
    fn after_ten_minutes_of_relayed_connections_the_restored_connection_goes_not_both_kept() {
        // The fallback M5c found: Kept fell back to Ok with both open. Now: at exactly 10 min of waiting
        // the restored connection is closed (no circuit rides it), and the restore waits again.
        let home = PeerId::random();
        let dup = conn();
        let mut r = quiet(6);
        let c = up_at(&mut r, home, dup, 0);
        let mut f = facts(home, None, vec![dup]);
        f.listening_open = true;
        f.relayed_through_home = true;
        assert!(r.tick(&f, 5_000).is_empty()); // the wait starts here
        assert!(r.tick(&f, 5_000 + CLOSE_WAIT_MAX_MS - 1).is_empty());
        assert_eq!(r.tick(&f, 5_000 + CLOSE_WAIT_MAX_MS), vec![Act::CloseRestored { peer: home, conn: c }]);
        assert_eq!(r.counters.restored_closed, 1);
        assert!(!r.is_ours(&c), "the restore no longer counts it as its own");
        // Its close (this node's own): nothing more; the pair is now locked by that close.
        r.closed(c);
        let mut g = facts(home, Some((5_000 + CLOSE_WAIT_MAX_MS + 33_000, LockWhy::ClosedHere)), vec![dup]);
        g.relayed_through_home = true;
        // Never two again while relayed runs: no dial for the next hour of ticks.
        let start = 5_000 + CLOSE_WAIT_MAX_MS;
        for t in (start..start + 3_600_000).step_by(5_000) {
            assert!(r.tick(&g, t).is_empty(), "no dial at {t}");
        }
        // Relayed ended, lock long over: restored again.
        g.relayed_through_home = false;
        g.lock = None;
        assert!(matches!(r.tick(&g, start + 3_600_000)[..], [Act::Dial { .. }]));
        // The reservation's Kept: at its end the duplicate is closed (not left with both).
        let mut r = quiet(6);
        r.moves.push_back((home, 0));
        let _c = up_at(&mut r, home, dup, 60_000);
        let mut f = facts(home, None, vec![dup]);
        f.listening_open = true;
        f.reserved_on_home = true;
        assert!(r.tick(&f, 62_000).is_empty());
        assert_eq!(r.status(&f, 62_000).unwrap().why.as_deref(), Some("reservation_moved_lately"));
        let until = 62_000 + RESERVATION_MOVE_EVERY_MS;
        assert!(r.tick(&f, until - 1).is_empty());
        assert_eq!(r.tick(&f, until), vec![Act::CloseDuplicates { peer: home, conns: vec![dup], reservation: true }]);
        // And a Kept whose duplicate went meanwhile ends as Ok.
        let mut r = quiet(6);
        r.moves.push_back((home, 0));
        up_at(&mut r, home, dup, 60_000);
        r.tick(&f, 62_000);
        assert!(r.tick(&facts(home, None, vec![]), 70_000).is_empty());
        assert_eq!(r.status(&facts(home, None, vec![]), 70_000).unwrap().state, "ok");
    }

    #[test]
    fn a_reservation_on_the_duplicate_is_moved_at_most_once_per_relay_in_ten_minutes_and_three_an_hour() {
        let home = PeerId::random();
        let mut r = quiet(0);
        let mut now = 0;
        let mut results = Vec::new();
        for _ in 0..8 {
            let mut f = facts(home, None, vec![conn()]);
            f.reserved_on_home = true;
            r.tick(&f, now);
            let c = conn();
            r.dialled(Some(c), None, now);
            r.established(c, true, now);
            r.identified(c, now);
            f.listening_open = true;
            let a = r.tick(&f, now + 2_000);
            results.push(matches!(&a[..], [Act::CloseDuplicates { reservation: true, .. }]));
            r.closed(c);
            now += 5 * 60_000; // a new duplicate every 5 minutes (a sharer restarted again and again)
            let f_ok = facts(home, None, vec![]);
            let _ = r.tick(&f_ok, now);
            r.phase = Phase::Ok;
        }
        // Moves at 0, 10, 20 min (each relay once per 10 min); the fourth would pass 3 an hour.
        assert_eq!(results, vec![true, false, true, false, true, false, false, false]);
        assert_eq!(r.counters.reservations_moved, 3);
    }

    // ── The owner's follow-ups of 20 Dec: jitter, the short retry after a lock refusal, the final attempt ──

    /// A host whose pair stays locked `host_lock_ms` after the close at 0, on a system whose figure is
    /// `fig_ms`: the restore driven every 250 ms on the controllable clock until it is up or given up.
    /// Returns (when it was up, the attempts' times, the final state).
    fn run_host(fig_ms: u64, host_lock_ms: u64, seed: u64) -> (Option<u64>, Vec<u64>, &'static str) {
        let home = PeerId::random();
        let mut r = HomeRepair::with_seed(seed);
        let mut attempts = Vec::new();
        let mut now = 1_000;
        while now < 2_400_000 {
            let mut f = facts(home, if now < fig_ms { Some((fig_ms, LockWhy::ClosedHere)) } else { None }, vec![conn()]);
            f.lock_since = Some(0);
            for a in r.tick(&f, now) {
                if let Act::Dial { .. } = a {
                    attempts.push(now);
                    let c = conn();
                    r.dialled(Some(c), None, now);
                    if now >= host_lock_ms {
                        assert!(r.established(c, true, now));
                        return (Some(now), attempts, "up");
                    }
                    assert!(r.dial_failed(c, true, None, now));
                }
            }
            if matches!(r.phase, Phase::GaveUp { .. }) && attempts.len() > 1 && now > 400_000 {
                return (None, attempts, "gave_up");
            }
            now += 250;
        }
        (None, attempts, "neither")
    }

    #[test]
    fn the_restore_comes_0_to_60_s_after_the_lock_end_plus_1_s_never_earlier_and_never_past_the_clamp() {
        let mut seen = std::collections::HashSet::new();
        for seed in 0..400u64 {
            for fig in [33_000u64, 66_000, 125_000] {
                let mut r = HomeRepair::with_seed(seed);
                let mut f = facts(PeerId::random(), Some((fig, LockWhy::ClosedHere)), vec![]);
                f.lock_since = Some(0);
                r.tick(&f, 0);
                let Phase::Waiting { at, .. } = r.phase else { panic!() };
                assert!(at >= fig + 1_000 && at <= fig + 1_000 + JITTER_MAX_MS, "{at} for {fig}");
                assert!(at < LOCK_RETRY_CAP_MS, "the first attempt before the final one: {at}");
                // Drawn once: the same time on every later look.
                r.tick(&f, 5_000);
                assert!(matches!(r.phase, Phase::Waiting { at: a2, .. } if a2 == at));
                seen.insert((at - fig) / 1_000);
            }
        }
        assert!(seen.len() >= 55, "the jitter spreads over the 60 s: {}", seen.len());
        // Windows: 125 s: never before close + 126 s.
        let mut r = HomeRepair::with_seed(1);
        let f = facts(PeerId::random(), Some((125_000, LockWhy::ClosedHere)), vec![]);
        r.tick(&f, 0);
        assert!(r.tick(&f, 125_999).is_empty());
        // The clamp: a lock ending late in the 310 s (a longer figure than today's) never has its first
        // attempt pushed past close + 310 s by the draw, and never before the lock's end + 1 s.
        for seed in 0..400u64 {
            for lock_end in [260_000u64, 280_000, 300_000, 308_000, 309_000, 312_000] {
                let mut r = HomeRepair::with_seed(seed);
                let mut f = facts(PeerId::random(), Some((lock_end, LockWhy::Refused)), vec![]);
                f.lock_since = Some(0);
                r.tick(&f, 0);
                let Phase::Waiting { at, .. } = r.phase else { panic!() };
                assert!(at >= lock_end + 1_000, "never before the lock's end + 1 s: {at}");
                assert!(at <= LOCK_RETRY_CAP_MS.max(lock_end + 1_000), "never past the clamp: {at} for {lock_end}");
            }
        }
    }

    #[test]
    fn a_restore_refused_as_locked_is_tried_after_5_10_20_40_s_and_the_last_at_close_plus_310_s() {
        // Per system: the first attempt after this system's figure, then the short retry.
        for fig in [33_000u64, 66_000, 125_000] {
            let (up, attempts, state) = run_host(fig, u64::MAX, 7);
            assert_eq!((up, state), (None, "gave_up"));
            let first = attempts[0];
            assert!(first >= fig + 1_000 && first <= fig + 1_000 + JITTER_MAX_MS + 250, "{attempts:?}");
            let gaps: Vec<u64> = attempts.windows(2).map(|w| w[1] - w[0]).collect();
            let last = *attempts.last().unwrap();
            assert_eq!(last, LOCK_RETRY_CAP_MS, "the final attempt exactly at close + 310 s: {attempts:?}");
            // Every gap but the clamped last one is 5, 10, 20, 40 … s (to the next 250 ms tick).
            for (i, g) in gaps[..gaps.len() - 1].iter().enumerate() {
                let want = LOCK_RETRY_FIRST_MS << i;
                assert!(*g >= want && *g < want + 250, "step {i}: {g} ms, want {want}: {attempts:?}");
            }
            assert!(*gaps.last().unwrap() <= LOCK_RETRY_FIRST_MS << (gaps.len() - 1), "the last step clamped");
        }
    }

    #[test]
    fn a_host_locked_240_s_is_restored_on_a_later_step_and_one_locked_300_s_on_the_final_attempt() {
        // With 0-60 s of jitter the steps after the first attempt move with it: a host locked 300 s is
        // restored at or before the clamped final attempt at close + 310 s, on it whenever the steps
        // before it come too early; never given up.
        for fig in [33_000u64, 66_000, 125_000] {
            let mut on_final = 0;
            for seed in 0..60u64 {
                let (up, attempts, _) = run_host(fig, 240_000, seed);
                let up = up.expect("restored");
                assert!(up >= 240_000 && up <= LOCK_RETRY_CAP_MS, "{up}: {attempts:?}");
                let (up, attempts, _) = run_host(fig, 300_000, seed);
                let up = up.unwrap_or_else(|| panic!("a 300 s host is restored by 310 s: {attempts:?}"));
                assert!((300_000..=LOCK_RETRY_CAP_MS).contains(&up), "{up}: {attempts:?}");
                if up == LOCK_RETRY_CAP_MS {
                    on_final += 1;
                }
            }
            assert!(on_final > 0, "the final attempt is what restores some of them ({fig})");
        }
    }

    #[test]
    fn the_final_attempt_fires_once_even_late_and_then_only_30_min_or_a_network_change() {
        let home = PeerId::random();
        let addr_f = |lock: Option<(u64, LockWhy)>| {
            let mut f = facts(home, lock, vec![conn()]);
            f.lock_since = Some(0);
            f
        };
        let mut r = quiet(9);
        r.home = Some(home);
        // Straight into the final attempt: a refusal 306 s after the close (+ 5 s would pass 310 s).
        r.phase = Phase::Dialling { conn: None, since: 306_000, origin: 0, retry: None, reconnect: false };
        let c = conn();
        r.dialled(Some(c), None, 306_000);
        assert!(r.dial_failed(c, true, None, 306_000));
        assert!(matches!(r.phase, Phase::Retrying { next: LOCK_RETRY_CAP_MS, retry: Retry { final_attempt: true, .. } }), "{:?}", r.phase);
        let st = r.status(&addr_f(None), 306_000).unwrap();
        assert_eq!((st.state.as_str(), st.why.as_deref(), st.restore_in_s), ("retrying", Some("final_attempt"), Some(4)));
        // The tick runs late (the machine slept): the final attempt still fires, once.
        let mut dials = 0;
        let mut now = 330_000;
        let a = r.tick(&addr_f(None), now);
        assert!(matches!(a[..], [Act::Dial { .. }]));
        dials += 1;
        let c = conn();
        r.dialled(Some(c), None, now);
        assert!(r.dial_failed(c, true, None, now));
        assert!(matches!(r.phase, Phase::GaveUp { .. }), "the loop ends: {:?}", r.phase);
        assert_eq!(r.status(&addr_f(None), now).unwrap().state, "gave_up");
        for t in (331_000..now + GIVE_UP_FOR_MS).step_by(1_000) {
            dials += r.tick(&addr_f(None), t).len();
        }
        assert_eq!(dials, 1, "nothing between the final attempt and the 30 minutes");
        // 30 minutes later: tried again.
        now = 330_000 + GIVE_UP_FOR_MS;
        assert!(matches!(r.tick(&addr_f(None), now)[..], [Act::Dial { .. }]));
        assert_eq!((r.counters.gave_up, r.counters.lock_refusals), (1, 2));
        // A network change ends a give-up at once.
        let mut r = quiet(9);
        r.home = Some(home);
        r.phase = Phase::GaveUp { until: 10_000_000 };
        assert!(r.tick(&addr_f(None), 500_000).is_empty());
        r.network_changed();
        assert!(matches!(r.tick(&addr_f(None), 500_001)[..], [Act::Dial { .. }]));
        // And a short retry.
        let mut r = quiet(9);
        r.home = Some(home);
        r.phase = Phase::Retrying { next: 400_000, retry: Retry { origin: 0, step: 3, final_attempt: false } };
        r.network_changed();
        assert!(matches!(r.tick(&addr_f(None), 200_000)[..], [Act::Dial { .. }]));
    }

    #[test]
    fn a_failure_that_is_not_a_lock_never_enters_the_short_retry() {
        let home = PeerId::random();
        let mut r = quiet(2);
        let f = facts(home, None, vec![conn()]);
        assert!(matches!(r.tick(&f, 0)[..], [Act::Dial { .. }]));
        let c = conn();
        r.dialled(Some(c), None, 0);
        // A failure on this device: the plain back-off (30 s, then doubling).
        assert!(r.dial_failed_as(c, RestoreFailure::Here, None, 0));
        assert!(matches!(r.phase, Phase::Waiting { at: 30_000, .. }), "{:?}", r.phase);
        assert_eq!(r.counters.lock_refusals, 0);
        assert!(r.tick(&f, 29_999).is_empty());
        assert!(matches!(r.tick(&f, 30_000)[..], [Act::Dial { .. }]));
        // A lock refusal then a refusal by the home: the loop is left, for the home's wait.
        let c = conn();
        r.dialled(Some(c), None, 30_000);
        r.dial_failed_as(c, RestoreFailure::Locked, None, 30_000);
        assert!(matches!(r.phase, Phase::Retrying { .. }));
        let a = r.tick(&f, 35_000);
        assert!(matches!(a[..], [Act::Dial { .. }]));
        let c = conn();
        r.dialled(Some(c), None, 35_000);
        r.dial_failed_as(c, RestoreFailure::ByHome, None, 35_000);
        assert!(matches!(r.phase, Phase::Rest { .. }), "{:?}", r.phase);
    }

    /// Drives a restore whose dials all fail for `why` for `ms` of 5 s ticks; the attempts' times.
    fn attempts_when_every_dial_fails(why: RestoreFailure, ms: u64) -> (HomeRepair, Vec<u64>) {
        let home = PeerId::random();
        let mut r = quiet(8);
        let mut f = facts(home, None, vec![conn()]);
        f.lock_since = Some(0);
        let mut at = Vec::new();
        for t in (0..ms).step_by(5_000) {
            for a in r.tick(&f, t) {
                if let Act::Dial { .. } = a {
                    at.push(t);
                    let c = conn();
                    r.dialled(Some(c), None, t);
                    r.dial_failed_as(c, why, None, t);
                }
            }
        }
        (r, at)
    }

    #[test]
    fn a_restore_the_home_refused_or_shed_waits_for_a_network_change_a_wake_or_30_min() {
        // Fix 4 (22 Dec). Refused by the home (the dial failed at its end): one attempt, then nothing
        // for 30 min (the old code tried again at 30, 90, 210, 450 … s).
        let (r, at) = attempts_when_every_dial_fails(RestoreFailure::ByHome, HOME_REFUSED_WAIT_MS + 5_000);
        assert_eq!(at, vec![0, HOME_REFUSED_WAIT_MS], "once, then at 30 min");
        assert_eq!((r.counters.refused_by_home, r.counters.lock_refusals), (2, 0));
        // Refused by this device's own system as still locked: the short retry, unchanged (5, 10, 20 …
        // s, the last at close + 310 s, then 30 min).
        let (r, at) = attempts_when_every_dial_fails(RestoreFailure::Locked, 400_000);
        let gaps: Vec<u64> = at.windows(2).map(|w| w[1] - w[0]).collect();
        assert_eq!(&gaps[..4], &[5_000, 10_000, 20_000, 40_000], "{at:?}");
        assert_eq!(*at.last().unwrap(), LOCK_RETRY_CAP_MS);
        assert_eq!((r.counters.refused_by_home, r.counters.gave_up), (0, 1));
        // The status of the home's wait.
        let home = PeerId::random();
        let mut r = quiet(8);
        let f = facts(home, None, vec![conn()]);
        r.tick(&f, 0);
        let c = conn();
        r.dialled(Some(c), None, 0);
        r.dial_failed_as(c, RestoreFailure::ByHome, None, 0);
        let st = r.status(&f, 1_000).unwrap();
        assert_eq!((st.state.as_str(), st.why.as_deref(), st.restore_in_s), ("waiting_trigger", Some("refused_by_home"), Some(1_799)));
        // A network change ends it at once.
        assert!(r.tick(&f, 600_000).is_empty());
        r.network_changed();
        assert!(matches!(r.tick(&f, 600_001)[..], [Act::Dial { .. }]));
        // So does a wake (the node went idle, then woke), but no other suspension.
        let mut r = quiet(8);
        r.tick(&f, 0);
        let c = conn();
        r.dialled(Some(c), None, 0);
        r.dial_failed_as(c, RestoreFailure::ByHome, None, 0);
        let mut moving = f.clone();
        moving.listen_port = None;
        assert!(r.tick(&moving, 100_000).is_empty());
        assert!(r.tick(&f, 105_000).is_empty(), "a suspension other than idleness keeps the wait");
        let mut idle = f.clone();
        idle.idle = true;
        assert!(r.tick(&idle, 200_000).is_empty());
        assert!(matches!(r.tick(&f, 300_000)[..], [Act::Dial { .. }]), "woke: tried again");
        // The home connection lost and made again (from a new port) meanwhile: still waiting.
        let mut r = quiet(8);
        r.tick(&f, 0);
        let c = conn();
        r.dialled(Some(c), None, 0);
        r.dial_failed_as(c, RestoreFailure::ByHome, None, 0);
        let mut lost = f.clone();
        lost.home_live = false;
        assert!(r.tick(&lost, 50_000).is_empty());
        assert!(r.tick(&f, 55_000).is_empty(), "back from a new port: still the home's wait");
        assert_eq!(r.status(&f, 55_000).unwrap().state, "waiting_trigger");
        // The home comes back on the listening port by itself: the wait ends (nothing to do).
        let mut r = quiet(8);
        r.tick(&f, 0);
        let c = conn();
        r.dialled(Some(c), None, 0);
        r.dial_failed_as(c, RestoreFailure::ByHome, None, 0);
        let mut on = f.clone();
        on.listening_open = true;
        assert!(r.tick(&on, 10_000).is_empty());
        assert_eq!(r.status(&on, 10_000).unwrap().state, "ok");
    }

    #[test]
    fn a_restored_connection_the_home_closes_before_it_settled_is_a_shed_restore() {
        let home = PeerId::random();
        let dup = conn();
        // Closed by the home (shed) right after it came up: the 30-minute wait, not a quick redial.
        let mut r = quiet(10);
        let c = up_at(&mut r, home, dup, 0);
        r.closed_by_home(c, 5_000);
        let f = facts(home, Some((6_100, LockWhy::ClosedByPeer)), vec![dup]);
        for t in (5_000..5_000 + HOME_REFUSED_WAIT_MS).step_by(5_000) {
            assert!(r.tick(&f, t).is_empty(), "no redial at {t}");
        }
        let st = r.status(&f, 10_000).unwrap();
        assert_eq!((st.state.as_str(), st.why.as_deref()), ("waiting_trigger", Some("closed_by_home")));
        assert!(matches!(r.tick(&facts(home, None, vec![dup]), 5_000 + HOME_REFUSED_WAIT_MS)[..], [Act::Dial { .. }]));
        // Also while the duplicate waited for relayed connections.
        let mut r = quiet(10);
        let c = up_at(&mut r, home, dup, 0);
        let mut g = facts(home, None, vec![dup]);
        g.listening_open = true;
        g.relayed_through_home = true;
        r.tick(&g, 5_000);
        r.closed_by_home(c, 20_000);
        assert!(matches!(r.phase, Phase::Rest { .. }));
        // Closed by this node (its own close, an idle timeout): nothing like that.
        let mut r = quiet(10);
        let c = up_at(&mut r, home, dup, 0);
        r.closed(c);
        assert_eq!(r.counters.refused_by_home, 0);
        assert_eq!(r.status(&facts(home, None, vec![dup]), 1_000).unwrap().state, "ok");
        // A connection that isn't the restore's: ignored.
        let mut r = quiet(10);
        up_at(&mut r, home, dup, 0);
        r.closed_by_home(dup, 1_000);
        assert_eq!(r.counters.refused_by_home, 0);
    }

    // ── After the restart investigation (RESTART-RESTORE-1222): the reconnect ──

    #[test]
    fn the_reconnect_with_no_tcp_connection_to_the_home_is_never_held_for_relayed_connections() {
        // The home live over QUIC only (no TCP connection: `duplicates` empty), relayed connections
        // through it: the dial is the node's only TCP reconnect. Not held (fix 2 re-scoped, 22 Dec).
        let home = PeerId::random();
        let mut r = quiet(11);
        let mut f = facts(home, None, vec![]);
        f.relayed_through_home = true;
        assert!(matches!(r.tick(&f, 0)[..], [Act::Dial { .. }]), "{:?}", r.phase);
        // Up: with no duplicate it settles at once after identify (one connection).
        let c = conn();
        r.dialled(Some(c), None, 0);
        assert!(r.established(c, true, 100));
        r.identified(c, 200);
        f.listening_open = true;
        assert!(r.tick(&f, 5_000).is_empty());
        assert_eq!(r.status(&f, 5_000).unwrap().state, "ok");
        assert_eq!(r.counters.duplicates_kept, 0);
        // A TCP connection to the home on a new port, relayed connections through the home: held.
        let mut r = quiet(11);
        let mut g = facts(home, None, vec![conn()]);
        g.relayed_through_home = true;
        assert!(r.tick(&g, 0).is_empty());
        assert_eq!(r.status(&g, 0).unwrap().state, "waiting_relayed");
    }

    #[test]
    fn the_reconnect_gets_0_to_60_s_of_jitter_and_the_homes_refusal_rules() {
        // Fix 3 extended (22 Dec): a restore with no lock (after a bootstrap restart: every QUIC-first
        // node at the next 5 s tick) is spread over 0-60 s from when it is first due, drawn once.
        let mut seen = std::collections::HashSet::new();
        for seed in 0..400u64 {
            let home = PeerId::random();
            let mut r = HomeRepair::with_seed(seed);
            let f = facts(home, None, vec![]);
            let t0 = 7_000;
            let a = r.tick(&f, t0);
            let at = match r.phase {
                Phase::Waiting { at, why: None } => at,
                Phase::Dialling { .. } => {
                    assert!(matches!(a[..], [Act::Dial { .. }]));
                    t0
                }
                p => panic!("{p:?}"),
            };
            assert!(at >= t0 && at <= t0 + JITTER_MAX_MS, "{at}");
            seen.insert((at - t0) / 1_000);
            if at > t0 {
                let st = r.status(&f, t0).unwrap();
                assert_eq!(st.state, "waiting_reconnect");
                assert!(r.tick(&f, at - 1).is_empty(), "not before its time");
                assert!(r.tick(&f, t0 + 1).is_empty(), "drawn once");
                assert!(matches!(r.tick(&f, at)[..], [Act::Dial { .. }]), "dialled at its time");
            }
        }
        assert!(seen.len() >= 55, "spread over the minute: {}", seen.len());
        // Fix 4 for the reconnect, as the owner changed it on 22 Dec: refused by the home → one more
        // try 60-180 s later, then the 30-minute wait (never the 30 s back-off).
        let home = PeerId::random();
        let mut r = quiet(12);
        let f = facts(home, None, vec![]);
        let dials = drive_reconnect(&mut r, &f, RestoreFailure::ByHome, HOME_REFUSED_WAIT_MS + 200_000);
        assert_eq!(dials.len(), 3, "{dials:?}");
        assert!((SHED_RETRY_MIN_MS..=SHED_RETRY_MAX_MS).contains(&dials[1]), "{dials:?}");
        assert_eq!(dials[2] - dials[1], HOME_REFUSED_WAIT_MS, "then the 30-minute rest: {dials:?}");
        // And shed by the home after it settled (no duplicate: settled once identify answered; the
        // bootstrap's probation sheds an unused connection after 5 s): the same one retry.
        let mut r = quiet(13);
        assert!(matches!(r.tick(&f, 0)[..], [Act::Dial { .. }]));
        let c = conn();
        r.dialled(Some(c), None, 0);
        assert!(r.established(c, true, 100));
        r.identified(c, 150);
        let mut on = f.clone();
        on.listening_open = true;
        assert!(r.tick(&on, 5_000).is_empty());
        assert_eq!(r.status(&on, 5_000).unwrap().state, "ok", "settled");
        r.closed_by_home(c, 5_200);
        let st = r.status(&f, 6_000).unwrap();
        assert_eq!((st.state.as_str(), st.why.as_deref()), ("waiting_reconnect", Some("shed_retry")));
        assert!(r.tick(&f, 10_000).is_empty());
        // Closed by the home later than the window: an ordinary loss (Phase 3's business), no wait.
        let mut r = quiet(14);
        r.tick(&f, 0);
        let c = conn();
        r.dialled(Some(c), None, 0);
        r.established(c, true, 100);
        r.identified(c, 150);
        r.tick(&on, 5_000);
        r.closed_by_home(c, 100 + SHED_WINDOW_MS);
        assert_eq!(r.counters.refused_by_home, 0);
    }

    // ── Q3a: the bootstrap dial marks ──

    fn conn_to(p: PeerId) -> ConnectionId {
        libp2p::swarm::dial_opts::DialOpts::peer_id(p).build().connection_id()
    }

    #[test]
    fn a_bootstrap_dial_mark_ends_on_every_way_its_dial_can_end() {
        let (home, other) = (PeerId::random(), PeerId::random());
        // Connected (its own connection, or another one to the peer).
        let mut m = BootstrapDialMarks::default();
        let c = conn_to(home);
        m.dialled(home, c, 1_000);
        assert!(m.in_flight(&home, 1_001));
        assert!(!m.in_flight(&other, 1_001), "only that bootstrap");
        m.connected(home, c);
        assert!(!m.in_flight(&home, 1_002));
        m.dialled(home, conn_to(home), 2_000);
        m.connected(home, conn_to(home));
        assert!(!m.in_flight(&home, 2_001), "another connection to it came up");
        // Failed, timed out or cancelled (the swarm's OutgoingConnectionError for that dial).
        let c = conn_to(home);
        m.dialled(home, c, 3_000);
        m.ended(conn_to(home));
        assert!(m.in_flight(&home, 3_001), "another dial's end: still in flight");
        m.ended(c);
        assert!(!m.in_flight(&home, 3_002));
        // The node goes idle, or a network change: every mark ends.
        m.dialled(home, conn_to(home), 4_000);
        m.dialled(other, conn_to(other), 4_000);
        m.clear();
        assert!(!m.in_flight(&home, 4_001) && !m.in_flight(&other, 4_001));
        // (22 Dec: Phase 3's home moving or changing is not a way a dial ends; see
        // `a_bootstrap_dial_mark_outlives_a_home_move_so_the_retry_never_races_phase_3s_redial`.)
    }

    #[test]
    fn a_bootstrap_dial_mark_whose_end_never_arrives_is_released_by_its_age() {
        let home = PeerId::random();
        let mut m = BootstrapDialMarks::default();
        m.dialled(home, conn_to(home), 10_000);
        assert!(m.in_flight(&home, 10_000 + BOOTSTRAP_DIAL_MARK_MAX_MS - 1), "1 ms before the limit");
        assert!(!m.in_flight(&home, 10_000 + BOOTSTRAP_DIAL_MARK_MAX_MS), "at the limit: released");
        // The limit covers the swarm's whole outbound set-up, with a margin, and no more than 10 s of it.
        let setup = u64::try_from(crate::transport::OUTBOUND_SETUP_TIMEOUT.as_millis()).unwrap();
        assert!(BOOTSTRAP_DIAL_MARK_MAX_MS > setup && BOOTSTRAP_DIAL_MARK_MAX_MS <= setup + 10_000);
        // Bounded.
        for i in 0..200u64 {
            m.dialled(PeerId::random(), conn_to(home), 20_000 + i);
        }
        assert!(m.marks.len() <= 64);
    }

    // ── The owner's decision of 22 Dec (after M5d): one home connection; a shed reconnect's one retry ──

    /// Ticks every 5 s for `ms`; every dial fails for `why`; the dials' times.
    fn drive_reconnect(r: &mut HomeRepair, f: &Facts, why: RestoreFailure, ms: u64) -> Vec<u64> {
        let mut at = Vec::new();
        for t in (0..ms).step_by(5_000) {
            for a in r.tick(f, t) {
                if let Act::Dial { .. } = a {
                    at.push(t);
                    let c = conn();
                    r.dialled(Some(c), None, t);
                    assert!(r.dial_failed_as(c, why, None, t));
                }
            }
        }
        at
    }

    /// A reconnect (QUIC-first home: no TCP connection) brought up and answered at `t` with `quic`
    /// open beside it; the facts once it is up.
    fn reconnect_up(r: &mut HomeRepair, home: PeerId, quic: Vec<ConnectionId>, reserved: bool, t: u64) -> (ConnectionId, Facts) {
        let mut f = facts(home, None, vec![]);
        f.quic_home = quic;
        f.reserved_on_home = reserved;
        assert!(matches!(r.tick(&f, t)[..], [Act::Dial { .. }]), "{:?}", r.phase);
        let c = conn();
        r.dialled(Some(c), None, t);
        assert!(r.established(c, true, t + 100));
        r.identified(c, t + 200);
        f.listening_open = true;
        (c, f)
    }

    #[test]
    fn a_reservation_on_a_quic_home_connection_moves_to_tcp_and_only_then_the_quic_one_closes() {
        let home = PeerId::random();
        let quic = conn();
        let mut r = quiet(20);
        let (tcp, f) = reconnect_up(&mut r, home, vec![quic], true, 0);
        // Settled once identify answered (no TCP duplicate, nothing to wait 2 s for): the move is
        // asked over the TCP connection, nothing is closed yet.
        assert_eq!(r.tick(&f, 300), vec![Act::PreferTcp { peer: home, conn: tcp, reserve: true }]);
        let st = r.status(&f, 300).unwrap();
        assert_eq!((st.state.as_str(), st.listening, st.why.as_deref()), ("ok", true, Some("quic_home_moving_reservation")));
        assert!(r.is_ours(&tcp), "the TCP connection is the restore's: never a duplicate");
        for t in (5_000..25_000).step_by(5_000) {
            assert!(r.tick(&f, t).is_empty(), "QUIC kept until the bootstrap took the reservation on TCP, at {t}");
        }
        // Accepted on TCP: the QUIC connection goes, its old listener with it.
        r.reservation_moved(true, 26_000);
        assert_eq!(r.tick(&f, 30_000), vec![Act::CloseQuic { peer: home, conns: vec![quic], at_bound: false, release: true }]);
        assert_eq!((r.counters.quic_closed, r.counters.reservations_moved, r.counters.quic_closed_at_bound), (1, 1, 0));
        // One connection: nothing more, ever (no dial, no close) while it stays so.
        let mut one = f.clone();
        one.quic_home.clear();
        for t in (35_000..3_600_000).step_by(5_000) {
            assert!(r.tick(&one, t).is_empty(), "at {t}");
        }
        assert_eq!(r.status(&one, 3_600_000).unwrap(), HomeStatus { peer_id: home.to_base58(), listening: true, state: "ok".into(), why: None, restore_in_s: None });
        assert_eq!(r.counters.restores_started, 1);
        // No reservation to move (a consumer): the relay client is pointed at TCP and QUIC closes at once.
        let mut r = quiet(21);
        let (tcp, f) = reconnect_up(&mut r, home, vec![quic], false, 0);
        assert_eq!(r.tick(&f, 300), vec![Act::PreferTcp { peer: home, conn: tcp, reserve: false }, Act::CloseQuic { peer: home, conns: vec![quic], at_bound: false, release: false }]);
        // No QUIC connection beside it: plain "ok", nothing asked.
        let mut r = quiet(22);
        let (_, f) = reconnect_up(&mut r, home, vec![], true, 0);
        assert!(r.tick(&f, 300).is_empty());
        assert_eq!(r.counters.reservations_moved, 0);
    }

    #[test]
    fn a_refused_move_keeps_both_connections_and_is_asked_again_under_the_move_rule() {
        let home = PeerId::random();
        let quic = conn();
        let mut r = quiet(23);
        let (tcp, f) = reconnect_up(&mut r, home, vec![quic], true, 0);
        assert!(matches!(r.tick(&f, 300)[..], [Act::PreferTcp { reserve: true, .. }]));
        r.reservation_moved(false, 1_000);
        assert_eq!(r.counters.quic_moves_refused, 1);
        let st = r.status(&f, 1_000).unwrap();
        assert_eq!((st.state.as_str(), st.why.as_deref(), st.restore_in_s), ("ok", Some("quic_home_move_waits"), Some(600)));
        // Both kept (no close, no other move) until the rule allows the next move: 10 min after it.
        for t in (5_000..RESERVATION_MOVE_EVERY_MS + 300).step_by(5_000) {
            assert!(r.tick(&f, t).is_empty(), "both kept at {t}");
        }
        assert_eq!(r.tick(&f, RESERVATION_MOVE_EVERY_MS + 300), vec![Act::PreferTcp { peer: home, conn: tcp, reserve: true }]);
        // No answer within 30 s counts as a refusal; the third move is the hour's last.
        assert!(r.tick(&f, RESERVATION_MOVE_EVERY_MS + 300 + DIAL_SAFETY_MS).is_empty());
        assert_eq!(r.counters.quic_moves_refused, 2);
        let third = 2 * RESERVATION_MOVE_EVERY_MS + 300 + DIAL_SAFETY_MS;
        assert!(matches!(r.tick(&f, third)[..], [Act::PreferTcp { .. }]), "{:?}", r.phase);
        r.reservation_moved(false, third);
        // Three moves this hour: the next waits for the hour after the first.
        let Phase::Single { step: Move::Wait { until }, .. } = r.phase else { panic!("{:?}", r.phase) };
        assert_eq!(until, HOUR_MS + 300, "the per-hour limit");
        assert_eq!(r.counters.reservations_moved, 3);
        assert!(r.tick(&f, until - 1).is_empty());
        assert!(matches!(r.tick(&f, until)[..], [Act::PreferTcp { .. }]));
        // Accepted at last: then closed.
        r.reservation_moved(true, until + 10);
        assert!(matches!(r.tick(&f, until + 5_000)[..], [Act::CloseQuic { release: true, .. }]));
        // A move asked while the QUIC connection is gone meanwhile: nothing to close, "ok".
        let mut r = quiet(24);
        let (_, f) = reconnect_up(&mut r, home, vec![quic], true, 0);
        r.tick(&f, 300);
        let mut gone = f.clone();
        gone.quic_home.clear();
        assert!(r.tick(&gone, 5_000).is_empty());
        assert_eq!(r.status(&gone, 5_000).unwrap().why, None);
    }

    #[test]
    fn the_quic_connection_waits_for_relayed_connections_and_goes_at_the_ten_minute_bound() {
        let home = PeerId::random();
        let quic = conn();
        // Relayed connections end before the bound: closed then, not at the bound.
        let mut r = quiet(25);
        let (_, mut f) = reconnect_up(&mut r, home, vec![quic], true, 0);
        assert!(matches!(r.tick(&f, 300)[..], [Act::PreferTcp { .. }]));
        r.reservation_moved(true, 400);
        f.relayed_through_home = true;
        assert!(r.tick(&f, 5_000).is_empty());
        let st = r.status(&f, 5_000).unwrap();
        assert_eq!((st.why.as_deref(), st.restore_in_s), (Some("quic_home_relayed"), Some(600)));
        for t in (10_000..300_000).step_by(5_000) {
            assert!(r.tick(&f, t).is_empty(), "held at {t}");
        }
        f.relayed_through_home = false;
        assert_eq!(r.tick(&f, 300_000), vec![Act::CloseQuic { peer: home, conns: vec![quic], at_bound: false, release: true }]);
        assert_eq!(r.counters.quic_closed_at_bound, 0);
        // They never end: closed anyway exactly 10 min after the hold began (the reservation is on
        // TCP by then), not 1 ms before.
        let mut r = quiet(26);
        let (_, mut f) = reconnect_up(&mut r, home, vec![quic], true, 0);
        r.tick(&f, 300);
        r.reservation_moved(true, 400);
        f.relayed_through_home = true;
        assert!(r.tick(&f, 5_000).is_empty());
        assert!(r.tick(&f, 5_000 + CLOSE_WAIT_MAX_MS - 1).is_empty());
        assert_eq!(r.tick(&f, 5_000 + CLOSE_WAIT_MAX_MS), vec![Act::CloseQuic { peer: home, conns: vec![quic], at_bound: true, release: true }]);
        assert_eq!((r.counters.quic_closed, r.counters.quic_closed_at_bound), (1, 1));
        // The hold before the move is answered does not start the bound: a refused move keeps both
        // however long relayed connections run (the node must stay reachable).
        let mut r = quiet(27);
        let (_, mut f) = reconnect_up(&mut r, home, vec![quic], true, 0);
        f.relayed_through_home = true;
        r.tick(&f, 300);
        r.reservation_moved(false, 400);
        for t in (5_000..RESERVATION_MOVE_EVERY_MS).step_by(5_000) {
            assert!(r.tick(&f, t).is_empty(), "both kept at {t}");
        }
        // Idle while it waits: suspended (the idle close ends both).
        let mut idle = f.clone();
        idle.idle = true;
        assert!(r.tick(&idle, RESERVATION_MOVE_EVERY_MS).is_empty());
        assert_eq!(r.status(&idle, RESERVATION_MOVE_EVERY_MS).unwrap().state, "suspended");
    }

    #[test]
    fn a_listening_port_connection_from_another_dial_with_a_quic_one_beside_it_also_ends_with_one() {
        // The home's only TCP connection is from the listening port but not this machine's (Phase 3's
        // or the retry's dial), and a QUIC one is open beside it: the same steps.
        let home = PeerId::random();
        let (tcp, quic) = (conn(), conn());
        let mut r = quiet(28);
        let mut f = facts(home, None, vec![tcp]);
        f.listening_open = true;
        f.quic_home = vec![quic];
        assert_eq!(r.tick(&f, 0), vec![Act::PreferTcp { peer: home, conn: tcp, reserve: false }, Act::CloseQuic { peer: home, conns: vec![quic], at_bound: false, release: false }]);
        // Two TCP connections: not this step's case (the duplicate rules); nothing here.
        let mut r = quiet(28);
        let mut g = facts(home, None, vec![tcp, conn()]);
        g.listening_open = true;
        g.quic_home = vec![quic];
        assert!(r.tick(&g, 0).is_empty());
        // A TCP duplicate closed after a restore, a QUIC connection beside: the duplicate first, then
        // the QUIC one (one connection in the end).
        let dup = conn();
        let mut r = quiet(29);
        let mut h = facts(home, None, vec![dup]);
        h.quic_home = vec![quic];
        let c = up_at(&mut r, home, dup, 0);
        h.listening_open = true;
        assert_eq!(r.tick(&h, 2_000), vec![Act::CloseDuplicates { peer: home, conns: vec![dup], reservation: false }]);
        // (The restored connection is no longer the restore's: the event loop lists it as the home's
        // one TCP connection.)
        h.duplicates = vec![c];
        assert_eq!(r.tick(&h, 5_000), vec![Act::PreferTcp { peer: home, conn: c, reserve: false }, Act::CloseQuic { peer: home, conns: vec![quic], at_bound: false, release: false }]);
    }

    #[test]
    fn a_shed_reconnect_gets_one_retry_60_to_180_s_later_then_the_rest() {
        let mut seen = std::collections::HashSet::new();
        for seed in 0..300u64 {
            let home = PeerId::random();
            let mut r = quiet(seed);
            let f = facts(home, None, vec![]);
            let dials = drive_reconnect(&mut r, &f, RestoreFailure::ByHome, 2 * HOME_REFUSED_WAIT_MS);
            assert_eq!(dials.len(), 3, "the reconnect, its one retry, then 30 min later: {dials:?}");
            let Some(at) = r.shed_retry_at.or(Some(dials[1])) else { unreachable!() };
            assert!((SHED_RETRY_MIN_MS..=SHED_RETRY_MAX_MS + 5_000).contains(&dials[1]) && (SHED_RETRY_MIN_MS..=SHED_RETRY_MAX_MS).contains(&at), "{dials:?}");
            seen.insert(dials[1] / 10_000);
            assert_eq!(dials[2] - dials[1], HOME_REFUSED_WAIT_MS);
            assert_eq!(r.counters.shed_retries, 1, "one retry");
        }
        assert!(seen.len() >= 11, "spread over the two minutes: {seen:?}");
        // Shed after it came up (the bootstrap over its soft limit sheds an unused connection after 5 s):
        // the same one retry; the retry shed too → the rest.
        let home = PeerId::random();
        let mut r = HomeRepair::with_seed(31);
        r.jitter_max = 0;
        let f = facts(home, None, vec![]);
        let (c, on) = reconnect_up(&mut r, home, vec![], false, 0);
        assert!(r.tick(&on, 300).is_empty());
        r.closed_by_home(c, 5_000);
        let Phase::Waiting { at, why: None } = r.phase else { panic!("{:?}", r.phase) };
        assert!((5_000 + SHED_RETRY_MIN_MS..=5_000 + SHED_RETRY_MAX_MS).contains(&at), "{at}");
        assert_eq!(r.status(&f, 6_000).unwrap().why.as_deref(), Some("shed_retry"));
        assert!(r.tick(&f, at - 1).is_empty(), "not before");
        // Through a suspension other than idleness the time stays.
        let mut moving = f.clone();
        moving.listen_port = None;
        assert!(r.tick(&moving, at - 10).is_empty());
        assert!(matches!(r.tick(&f, at)[..], [Act::Dial { .. }]), "{:?}", r.phase);
        let c = conn();
        r.dialled(Some(c), None, at);
        assert!(r.established(c, true, at + 50));
        r.identified(c, at + 60);
        r.tick(&on, at + 100);
        r.closed_by_home(c, at + 5_000);
        assert!(matches!(r.phase, Phase::Rest { .. }), "the retry shed too: the rest: {:?}", r.phase);
        assert_eq!((r.counters.shed_retries, r.counters.refused_by_home), (1, 1));
        // A reconnect that outlived the shed window was taken: a later shed reconnect gets its retry.
        let mut r = quiet(32);
        let (c, on) = reconnect_up(&mut r, home, vec![], false, 0);
        r.tick(&on, 300);
        r.closed_by_home(c, 5_000);
        assert_eq!(r.counters.shed_retries, 1);
        let Phase::Waiting { at, .. } = r.phase else { panic!() };
        assert!(matches!(r.tick(&f, at)[..], [Act::Dial { .. }]));
        let c = conn();
        r.dialled(Some(c), None, at);
        r.established(c, true, at);
        r.identified(c, at);
        r.tick(&on, at + 5_000);
        r.tick(&on, at + SHED_WINDOW_MS + 5_000);
        r.closed_by_home(c, at + SHED_WINDOW_MS + 6_000);
        assert_eq!(r.counters.refused_by_home, 0, "an ordinary loss later, no wait");
        assert!(!r.shed_retry_used, "a later shed reconnect gets its one retry again");
        // ... a network change, or a wake, gives it back too.
        for wake in [false, true] {
            let mut r = quiet(33);
            let (c, on) = reconnect_up(&mut r, home, vec![], false, 0);
            r.tick(&on, 300);
            r.closed_by_home(c, 5_000);
            if wake {
                let mut idle = f.clone();
                idle.idle = true;
                r.tick(&idle, 10_000);
            } else {
                r.network_changed();
            }
            let (c, on) = reconnect_up(&mut r, home, vec![], false, 20_000);
            r.tick(&on, 20_300);
            r.closed_by_home(c, 25_000);
            assert!(matches!(r.phase, Phase::Waiting { .. }), "a fresh retry after {}: {:?}", if wake { "a wake" } else { "a network change" }, r.phase);
            assert_eq!(r.counters.shed_retries, 2);
        }
    }

    #[test]
    fn a_shed_restore_with_a_tcp_connection_on_a_new_port_keeps_todays_rule() {
        // A restore (a TCP connection to the home already open on a new port): refused or shed by the
        // home → the 30-minute rest at once, no retry (the surge's restores: one attempt each).
        let home = PeerId::random();
        let mut r = quiet(34);
        let f = facts(home, None, vec![conn()]);
        let dials = drive_reconnect(&mut r, &f, RestoreFailure::ByHome, HOME_REFUSED_WAIT_MS + 10_000);
        assert_eq!(dials, vec![0, HOME_REFUSED_WAIT_MS]);
        assert_eq!(r.counters.shed_retries, 0);
        let dup = conn();
        let mut r = quiet(35);
        let c = up_at(&mut r, home, dup, 0);
        r.closed_by_home(c, 3_000);
        assert!(matches!(r.phase, Phase::Rest { .. }), "{:?}", r.phase);
        assert_eq!(r.counters.shed_retries, 0);
        // A lock refusal's short retry is unchanged too, and a home refusal inside it ends it.
        let (_, at) = attempts_when_every_dial_fails(RestoreFailure::Locked, 400_000);
        assert_eq!(*at.last().unwrap(), LOCK_RETRY_CAP_MS);
        // A refusal inside the short retry of a reconnect: the rest, not the shed retry.
        let mut r = quiet(36);
        let g = facts(home, None, vec![]);
        assert!(matches!(r.tick(&g, 0)[..], [Act::Dial { .. }]));
        let c = conn();
        r.dialled(Some(c), None, 0);
        r.dial_failed_as(c, RestoreFailure::Locked, None, 0);
        let a = r.tick(&g, 5_000);
        assert!(matches!(a[..], [Act::Dial { .. }]));
        let c = conn();
        r.dialled(Some(c), None, 5_000);
        r.dial_failed_as(c, RestoreFailure::ByHome, None, 5_000);
        assert!(matches!(r.phase, Phase::Rest { .. }), "{:?}", r.phase);
    }

    #[test]
    fn a_bootstrap_dial_mark_outlives_a_home_move_so_the_retry_never_races_phase_3s_redial() {
        // `ss-k3-k0` (22 Dec): after the home is lost, Phase 3 dials the bootstraps from the listening
        // port; 15 s retry passes come while those dials still run (the link down: SYNs re-sent).
        // The marks stay through Phase 3's move and home change, so the retry passes over them
        // (before, they were cleared at every pass while moving, and the retry's new-port dial could
        // connect first and push the listening-port connection out as the second one).
        let (b1, b2) = (PeerId::random(), PeerId::random());
        let mut m = BootstrapDialMarks::default();
        let (d1, d2) = (conn_to(b1), conn_to(b2));
        m.dialled(b1, d1, 1_000); // Phase 3's dial to the next bootstrap
        m.dialled(b2, d2, 8_000); // and to the other, after the first try timed out
        // The retry pass at +11 s (home moving, then changed): both in flight, both passed over.
        assert!(m.in_flight(&b1, 12_000) && m.in_flight(&b2, 12_000));
        // b1's dial times out (8 s connect limit): its mark ends; the retry may dial b1 again.
        m.ended(d1);
        assert!(!m.in_flight(&b1, 12_001) && m.in_flight(&b2, 12_001));
        // b2's comes up from the listening port: it ends.
        m.connected(b2, d2);
        assert!(!m.in_flight(&b2, 12_002));
        // A dial whose end is lost still ends by age.
        m.dialled(b1, conn_to(b1), 20_000);
        assert!(!m.in_flight(&b1, 20_000 + BOOTSTRAP_DIAL_MARK_MAX_MS));
    }

    #[test]
    fn the_status_block_is_small() {
        let st = TcpRepairStatus {
            listen_port_v4: Some(4112),
            home: Some(HomeStatus { peer_id: PeerId::random().to_base58(), listening: false, state: "waiting_lock".into(), why: Some("closed_here".into()), restore_in_s: Some(33) }),
            book_listening_tcp_v4: Some(0),
            counters: HomeCounters { restores_started: 9, ..HomeCounters::default() },
            guard: GuardCounters::default(),
            pairs: 12,
            last_reservation_gap_ms: Some(180),
            quic_home: 0,
        };
        let json = serde_json::to_string(&st).unwrap();
        assert!(json.len() < 2_048, "{}", json.len());
        assert!(json.contains("\"state\":\"waiting_lock\""));
    }
}
