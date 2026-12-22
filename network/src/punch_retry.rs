// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The hole punch as a retried procedure per peer (hole-punch reliability plan, work item C, phase 1,
//! 20 Dec 2026).
//!
//! For every peer this node reaches only through a relay, one procedure decides when a hole-punch
//! exchange runs. Only the listening side of a relayed connection can start an exchange (the DCUtR
//! protocol), so on that side ("starts") the patched DCUtR no longer starts one by itself on each
//! relayed connection ([`libp2p::dcutr::Behaviour::oh_set_external_start`]): this module says when,
//! on which one relayed connection, and when again after a failure, on the same relayed connection.
//! On the other side ("answers") it keeps the status and, with the second consumer-side extra on, says
//! when one new circuit should prompt the peer to try again.
//!
//! Pure: no swarm, no I/O; time is passed in (ms on the punch clock, the address book's, so the tests
//! drive the waits), jitter comes from a seeded generator. The event loop turns [`Action`]s into
//! swarm calls and reports back ([`Procedures::prepared`], [`Procedures::started`],
//! [`Procedures::not_started`], [`Procedures::outcome`], …).
//!
//! The rules (P1 part C and the owner's decisions of 20 Dec 2026; the choices made where they are
//! silent are marked CHOSEN):
//! - Triggers into a round: a relayed connection's arrival (round 1; CHOSEN: the arrival counts as
//!   use, as today's DCUtR started at once); a request in or out while a round is due; the direct
//!   connection going while a relayed one remains (reset to round 1); a network change (reset, the
//!   round under way abandoned and not counted); a new relayed connection from the peer while waiting,
//!   ≥10 s after the last exchange (reset after 10 min of silence).
//! - A round first asks work item B for a fresh QUIC address (≤ [`PREPARE_DEADLINE_MS`]), then starts
//!   the exchange, unless the address book has nothing live to offer (then no exchange: waiting,
//!   not counted in the caps).
//! - Waits after a failed round: [`BACKOFF_MS`] then every 10 min, ±20 %; ≤ [`PER_PEER_HOUR`] rounds
//!   per peer an hour, ≤ [`NODE_MINUTE`] node-wide a minute, ≥ [`MIN_GAP_MS`] apart; 8 failed rounds in
//!   an hour stop the procedure for 30 min (no router verdict yet: work item E); so do
//!   [`PAUSE_AFTER_EMPTY`] empty rounds in a row (the owner's follow-up of 20 Dec): that pause ends at
//!   once when this device's address book gains a live entry, on a network change, or on a new router
//!   verdict ([`Procedures::release_empty_pauses`]).
//! - A due round runs only while the peer is in use: a request in the last [`DUE_USE_MS`] (CHOSEN: the
//!   300 s idle timeout less 30 s for the exchange, so C never keeps an unused relayed connection
//!   open), or one pending.
//! - One extra round when a TCP address pair's lockout ends (the M1 measurements of DECISIONS.md, which
//!   replace P1's single round at t + 61 s): see [`lockout_after_own_close_ms`].

use libp2p::swarm::ConnectionId;
use libp2p::{Multiaddr, PeerId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};

/// The waits after the 1st, 2nd, … failed round (P1 C.2.4); after the last, every [`BACKOFF_THEN_MS`].
pub const BACKOFF_MS: [u64; 5] = [15_000, 45_000, 120_000, 300_000, 600_000];
pub const BACKOFF_THEN_MS: u64 = 600_000;
/// ±20 % on each wait.
pub const JITTER: f64 = 0.2;
/// Rounds per peer in any hour.
pub const PER_PEER_HOUR: usize = 8;
/// Rounds node-wide in any minute.
pub const NODE_MINUTE: usize = 30;
/// Least time between two exchanges with one peer.
pub const MIN_GAP_MS: u64 = 10_000;
/// Failed rounds in an hour that stop the procedure, and for how long.
pub const STOP_AFTER_FAILED: usize = 8;
pub const STOP_FOR_MS: u64 = 1_800_000;
/// Empty rounds in a row (no exchange: the address book had nothing live to offer) that pause a peer's
/// procedure, for [`STOP_FOR_MS`] (owner's decision of 20 Dec, "Work item C follow-up: empty rounds").
pub const PAUSE_AFTER_EMPTY: u32 = 6;
/// How long a round waits for B's fresh QUIC address (P1 B.2.5).
pub const PREPARE_DEADLINE_MS: u64 = 1_500;
/// An exchange with no outcome after this long is taken as failed.
pub const EXCHANGE_SAFETY_MS: u64 = 30_000;
/// "In use": a request in the last 5 min (P1 C.2.2), shown in the status.
pub const IN_USE_MS: u64 = 300_000;
/// A due round needs a request this recent (or one pending): CHOSEN, see the module notes.
pub const DUE_USE_MS: u64 = 270_000;
/// A new relayed connection after this much silence starts again at round 1.
pub const SILENCE_RESET_MS: u64 = 600_000;
/// A start the patched DCUtR refused (an exchange still running there) is asked again after this.
pub const REFUSED_RETRY_MS: u64 = 1_000;
/// The extra circuit (consumer-side extra 2): waits after the 1st, 2nd, … failed punch, then every
/// [`CIRCUIT_THEN_MS`]; per peer an hour; node-wide a minute.
pub const CIRCUIT_BACKOFF_MS: [u64; 2] = [120_000, 600_000];
pub const CIRCUIT_THEN_MS: u64 = 1_800_000;
pub const CIRCUITS_PER_PEER_HOUR: usize = 3;
pub const CIRCUITS_NODE_MINUTE: usize = 10;
/// The older relayed connection is closed after an extra circuit only once nothing is in flight to the
/// peer; after this long it is left to its own idle close.
pub const OLD_RELAYED_CLOSE_WITHIN_MS: u64 = 60_000;
/// No exchange answered in the last this long before an extra circuit goes out.
pub const CIRCUIT_QUIET_MS: u64 = 10_000;
/// At most this many peers are remembered (an idle one with nothing in the last hour goes first).
pub const MAX_PEERS: usize = 256;
/// At most this many peers in the status.
pub const MAX_STATUS_PEERS: usize = 32;

const HOUR_MS: u64 = 3_600_000;
const MINUTE_MS: u64 = 60_000;

/// The system this node runs on, for the TCP lockout figures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Os {
    MacOs,
    Linux,
    Windows,
    Other,
}

impl Os {
    pub fn this() -> Os {
        if cfg!(target_os = "macos") {
            Os::MacOs
        } else if cfg!(target_os = "linux") || cfg!(target_os = "android") {
            Os::Linux
        } else if cfg!(target_os = "windows") {
            Os::Windows
        } else {
            Os::Other
        }
    }
}

/// When the lock this node's own close of a TCP connection leaves on its address pair ends, after the
/// close (DECISIONS.md, M1): macOS 30–32 s → 33 s; Windows 120 s → 125 s (the owner's figure of 20 Dec:
/// 120 s measured on Windows Server 2025, the delay configurable 30–300 s); Linux usually none (TCP
/// timestamps), so `None`; another system: as Windows, the longest measured.
pub fn lockout_after_own_close_ms(os: Os) -> Option<u64> {
    match os {
        Os::MacOs => Some(33_000),
        Os::Windows | Os::Other => Some(125_000),
        Os::Linux => None,
    }
}

/// After a round failed "in use" (a refusal on the pair) with no close known: when to try once more,
/// from the failure: macOS 33 s, Linux 66 s (61–65 s when timestamps are off), Windows 125 s.
pub fn lockout_after_refusal_ms(os: Os) -> u64 {
    match os {
        Os::MacOs => 33_000,
        Os::Linux => 66_000,
        Os::Windows | Os::Other => 125_000,
    }
}

/// When the PEER closed first this node is free within 1 s (M1), but the peer holds the lock and its
/// system is unknown: the longest measured lock (CHOSEN).
pub const PEER_CLOSED_LOCKOUT_MS: u64 = 125_000;

/// At most this many lockout rounds for one lock the TCP guard's ledger knows the end of (a round met
/// the lock again: one more after its new end), then the back-off (correction of 20 Dec 2026, the
/// router test's rt-k5-k1).
pub const MAX_LOCK_ROUNDS: u32 = 2;

/// Why the next round is when it is, or why there is none. The names are an interface (they only grow).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Why {
    /// The back-off after a failed round.
    Backoff,
    /// The extra round once a TCP address pair's lock ends.
    TcpLockout,
    /// Held by the per-peer hourly cap.
    PerPeerHour,
    /// Held by the node-wide cap.
    NodeMinute,
    /// Held by the least gap between two exchanges with the peer.
    MinGap,
    /// Due, waiting for the next request (the peer is not in use).
    WaitingForUse,
    /// 8 failed rounds in an hour: no more for 30 min.
    Stopped,
    /// [`PAUSE_AFTER_EMPTY`] empty rounds in a row: paused for 30 min, or until the address book has
    /// something live (or the network or the router verdict changes).
    EmptyRounds,
    /// Direct: nothing to try.
    Direct,
    /// This side answers: the peer starts the exchanges.
    PeerStarts,
    /// This side answers; consumer-side extra 2: a new circuit to prompt the peer then.
    RetryCircuit,
    /// The address book had nothing live to offer: no exchange.
    NoLiveAddrHere,
    /// The patched DCUtR still runs an exchange with the peer.
    ExchangeRunning,
    /// The node is idle (on-demand): nothing until it is used.
    Idle,
    /// No relayed connection to the peer.
    NoRelayedConnection,
    /// Waiting for the fresh QUIC address (B) before the exchange.
    Preparing,
    /// An exchange is under way.
    Exchanging,
    /// Work item E: no direct path can form from this device's router with this peer (a confirmed
    /// verdict): stopped 30 min after one failed round, or until the verdict or the network changes.
    RouterKind,
}

impl Why {
    pub fn as_str(self) -> &'static str {
        match self {
            Why::Backoff => "backoff",
            Why::TcpLockout => "tcp_lockout",
            Why::PerPeerHour => "per_peer_hour",
            Why::NodeMinute => "node_minute",
            Why::MinGap => "min_gap",
            Why::WaitingForUse => "waiting_for_use",
            Why::Stopped => "stopped",
            Why::EmptyRounds => "empty_rounds",
            Why::Direct => "direct",
            Why::PeerStarts => "peer_starts",
            Why::RetryCircuit => "retry_circuit",
            Why::NoLiveAddrHere => "no_live_addr_here",
            Why::ExchangeRunning => "exchange_running",
            Why::Idle => "idle",
            Why::NoRelayedConnection => "no_relayed_connection",
            Why::Preparing => "preparing",
            Why::Exchanging => "exchanging",
            Why::RouterKind => "router_kind",
        }
    }
}

/// What began a round (for work item B's trigger name and the reset rules).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trigger {
    /// The first round on a relayed connection's arrival.
    Arrival,
    /// A due round (tick or request), a reset after a direct drop or a network change.
    Procedure,
    /// A new relayed connection from the peer while waiting (the peer asks for a round).
    NewRelayed,
}

/// What the event loop is to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Ask B for a fresh QUIC address before an exchange with `peer` on `relayed`, then call
    /// [`Procedures::prepared`] with the observation dial (if one is being made).
    Prepare { peer: PeerId, relayed: ConnectionId, trigger: Trigger },
    /// Start the exchange now (if the address book has something live): then call
    /// [`Procedures::started`] or [`Procedures::not_started`].
    Start { peer: PeerId, relayed: ConnectionId },
    /// Consumer-side extra 2: dial one new circuit to `peer` at `addr` (the circuit in use).
    Circuit { peer: PeerId, addr: Multiaddr },
    /// Close this older relayed connection to `peer` (after an extra circuit came up).
    CloseRelayed { peer: PeerId, conn: ConnectionId },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    Preparing { relayed: ConnectionId, obs: Option<ConnectionId>, deadline: u64, asked: bool },
    Exchanging { relayed: ConnectionId, since: u64 },
    Waiting { due: Option<u64>, why: Why },
    Direct,
    Stopped { until: u64 },
}

impl Phase {
    fn name(&self) -> &'static str {
        match self {
            Phase::Idle => "idle",
            Phase::Preparing { .. } => "preparing",
            Phase::Exchanging { .. } => "exchanging",
            Phase::Waiting { .. } => "waiting",
            Phase::Direct => "direct",
            Phase::Stopped { .. } => "stopped",
        }
    }
}

#[derive(Debug, Clone)]
struct Proc {
    phase: Phase,
    /// Inbound relayed connections (this side may start exchanges on them), with their open time.
    inbound: Vec<(ConnectionId, u64)>,
    /// Outbound relayed connections (this side answers on them), with their open time and circuit.
    outbound: Vec<(ConnectionId, u64, Option<Multiaddr>)>,
    direct: bool,
    /// The round of the procedure since its last reset (the next round is `try_n + 1`).
    try_n: u32,
    /// The back-off step (index into [`BACKOFF_MS`]).
    step: usize,
    /// Exchanges started and failed rounds in the last hour (kept across Idle: the caps hold for a
    /// peer that comes back).
    rounds: VecDeque<u64>,
    failed: VecDeque<u64>,
    last_exchange: Option<u64>,
    last_use: Option<u64>,
    last_seen: u64,
    /// The last direct TCP connection's close: when, and whether this node closed it first.
    tcp_close: Option<(u64, bool)>,
    /// The close an extra round was already scheduled for (once per close).
    extra_for_close: Option<u64>,
    /// The next round is the extra (lockout) one; the round under way is; the back-off due it came
    /// before.
    next_is_extra: bool,
    round_is_extra: bool,
    pending_backoff: Option<u64>,
    /// An exchange a network change abandoned: its outcome schedules nothing.
    abandoned: Option<ConnectionId>,
    last_result: Option<&'static str>,
    /// The answering side: punches answered, and the last one's time.
    answered_n: u32,
    last_answered: Option<u64>,
    /// Consumer-side extra 2.
    circ_step: usize,
    circ_due: Option<u64>,
    circuits: VecDeque<u64>,
    circ_dialled_at: Option<u64>,
    old_relayed: Vec<(ConnectionId, u64)>,
    /// Empty rounds in a row, and whether the Stopped phase is their pause (not the failures' stop).
    empty_in_row: u32,
    empty_pause: bool,
    /// Work item E: the Stopped phase is the router kind's (one failed round, no direct path can form).
    router_stop: bool,
    /// Lockout rounds made from the ledger's known lock end since the last round that did not meet a
    /// lock ([`MAX_LOCK_ROUNDS`]).
    lock_rounds: u32,
}

impl Proc {
    fn new(now: u64) -> Proc {
        Proc {
            phase: Phase::Idle,
            inbound: Vec::new(),
            outbound: Vec::new(),
            direct: false,
            try_n: 0,
            step: 0,
            rounds: VecDeque::new(),
            failed: VecDeque::new(),
            last_exchange: None,
            last_use: None,
            last_seen: now,
            tcp_close: None,
            extra_for_close: None,
            next_is_extra: false,
            round_is_extra: false,
            pending_backoff: None,
            abandoned: None,
            last_result: None,
            answered_n: 0,
            last_answered: None,
            circ_step: 0,
            circ_due: None,
            circuits: VecDeque::new(),
            circ_dialled_at: None,
            old_relayed: Vec::new(),
            empty_in_row: 0,
            empty_pause: false,
            router_stop: false,
            lock_rounds: 0,
        }
    }

    fn prune(&mut self, now: u64) {
        for q in [&mut self.rounds, &mut self.failed, &mut self.circuits] {
            while q.front().is_some_and(|t| now.saturating_sub(*t) >= HOUR_MS) {
                q.pop_front();
            }
        }
    }

    fn has_relayed(&self) -> bool {
        !self.inbound.is_empty() || !self.outbound.is_empty()
    }

    /// The relayed connection to start on: the oldest still open.
    fn oldest_inbound(&self) -> Option<ConnectionId> {
        self.inbound.iter().min_by_key(|(c, t)| (*t, *c)).map(|(c, _)| *c)
    }

    /// Nothing that matters is left: may be forgotten.
    fn forgettable(&self, now: u64) -> bool {
        matches!(self.phase, Phase::Idle)
            && !self.has_relayed()
            && self.rounds.iter().chain(self.failed.iter()).chain(self.circuits.iter()).all(|t| now.saturating_sub(*t) >= HOUR_MS)
            && now.saturating_sub(self.last_seen) >= HOUR_MS
    }
}

/// What the procedure says after an outcome, for the outcome line and the status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Next {
    /// The round this punch was (the starting side), or the punches answered (the answering side).
    pub try_n: u32,
    /// When the next attempt is due, from now (ms), if one is.
    pub in_ms: Option<u64>,
    pub why: Why,
}

impl Next {
    pub fn in_s(&self) -> Option<u32> {
        self.in_ms.map(|ms| u32::try_from(ms.div_ceil(1000)).unwrap_or(u32::MAX))
    }
}

/// Node-wide counters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryCounters {
    pub rounds_started: u64,
    pub rounds_direct: u64,
    pub rounds_failed: u64,
    pub rounds_abandoned: u64,
    pub extra_rounds: u64,
    pub stopped: u64,
    /// Pauses after [`PAUSE_AFTER_EMPTY`] empty rounds, and pauses ended early (a live address, a
    /// network change, a router verdict).
    #[serde(default)]
    pub empty_paused: u64,
    #[serde(default)]
    pub empty_released: u64,
    /// Work item E: peers stopped after one round because no direct path can form from this router,
    /// and Stopped phases a new router verdict ended.
    #[serde(default)]
    pub router_stopped: u64,
    #[serde(default)]
    pub router_released: u64,
    /// Rounds begun but not started as an exchange, by why (`no_live_addr_here`, `exchange_running`).
    pub not_started: BTreeMap<String, u64>,
    /// Consumer-side extras.
    pub circuits: u64,
    pub held_dials: u64,
}

/// The fixed limits, in the status (so a reader knows what the waits mean).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryLimits {
    pub backoff_s: Vec<u64>,
    pub then_every_s: u64,
    pub jitter_pct: u32,
    pub per_peer_hour: usize,
    pub node_minute: usize,
    pub min_gap_s: u64,
    pub stop_after_failed: usize,
    pub stop_for_s: u64,
    /// Empty rounds in a row that pause a peer for `stop_for_s`.
    #[serde(default)]
    pub pause_after_empty: u32,
    pub prepare_deadline_ms: u64,
    pub due_use_s: u64,
    /// The extra round after a TCP close: this system's lock after its own close (`null`: none), after
    /// an "in use" failure, and when the peer closed first.
    pub lockout_own_close_s: Option<u64>,
    pub lockout_in_use_s: u64,
    pub lockout_peer_closed_s: u64,
}

/// Which consumer-side extras are on.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Extras {
    pub hold_relay_dial: bool,
    pub retry_circuit: bool,
}

/// One peer's procedure, in the status. No addresses (owner's decision 13: and none are needed).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerRetry {
    pub peer_id: String,
    /// `starts` (this side starts the exchanges), `answers`, or `none` (no relayed connection).
    pub side: String,
    /// `idle`, `preparing`, `exchanging`, `waiting`, `direct`, `stopped`, `paused` (after empty rounds).
    pub state: String,
    #[serde(rename = "try")]
    pub try_n: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_try_in_s: Option<u32>,
    pub why: String,
    pub rounds_last_hour: usize,
    pub failed_last_hour: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_use_s_ago: Option<u64>,
    pub relayed: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_result: Option<String>,
}

/// The `punch.retry` status block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryStatus {
    pub limits: RetryLimits,
    pub extras: Extras,
    /// Peers with a procedure, most recently active first (at most [`MAX_STATUS_PEERS`]).
    pub peers: Vec<PeerRetry>,
    pub counters: RetryCounters,
}

/// The jitter source C's waits draw from (xorshift64*, seeded: tests fix the seed); work item D's home
/// restore draws from one of its own (the owner's follow-up of 20 Dec: 0-10 s on top of the lock end).
#[derive(Debug, Clone)]
pub struct Jitter(u64);

impl Jitter {
    pub fn new(seed: u64) -> Jitter {
        Jitter(seed | 1)
    }

    /// A number in [0, 1).
    pub fn unit(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Whether work item C runs, from the switches: `--punch-retry` on, the address book on, not legacy.
pub fn enabled(c: &crate::punch::PunchConfig) -> bool {
    crate::punch::PunchSwitches::from_config(c).retry
}

/// Every peer's procedure, and the node-wide windows.
pub struct Procedures {
    peers: HashMap<PeerId, Proc>,
    /// Exchanges started node-wide in the last minute; extra circuits too.
    node_rounds: VecDeque<u64>,
    node_circuits: VecDeque<u64>,
    idle: bool,
    os: Os,
    extras: Extras,
    rng: Jitter,
    counters: RetryCounters,
}

impl Procedures {
    /// `seed`: the jitter's (tests fix it); `os`: whose lockout figures apply.
    pub fn new(seed: u64, os: Os, extras: Extras) -> Procedures {
        Procedures {
            peers: HashMap::new(),
            node_rounds: VecDeque::new(),
            node_circuits: VecDeque::new(),
            idle: false,
            os,
            extras,
            rng: Jitter::new(seed),
            counters: RetryCounters::default(),
        }
    }

    pub fn extras(&self) -> &Extras {
        &self.extras
    }

    pub fn counters(&self) -> &RetryCounters {
        &self.counters
    }

    /// A relayed dial was held for a fresh address (extra 1): counted.
    pub fn note_held_dial(&mut self) {
        self.counters.held_dials += 1;
    }

    fn rand01(&mut self) -> f64 {
        self.rng.unit()
    }

    /// `ms` ± [`JITTER`].
    fn jittered(&mut self, ms: u64) -> u64 {
        let f = 1.0 + JITTER * (2.0 * self.rand01() - 1.0);
        (ms as f64 * f).round() as u64
    }

    fn proc(&mut self, peer: PeerId, now: u64) -> &mut Proc {
        if !self.peers.contains_key(&peer) && self.peers.len() >= MAX_PEERS {
            // An idle one with nothing in the last hour first, else the idle one seen least lately.
            // (A peer with a relayed connection is never forgotten: those are bounded by the swarm.)
            let gone = self
                .peers
                .iter()
                .filter(|(_, p)| p.forgettable(now))
                .min_by_key(|(_, p)| p.last_seen)
                .or_else(|| self.peers.iter().filter(|(_, p)| matches!(p.phase, Phase::Idle) && !p.has_relayed()).min_by_key(|(_, p)| p.last_seen))
                .map(|(k, _)| *k);
            if let Some(k) = gone {
                self.peers.remove(&k);
            }
        }
        let p = self.peers.entry(peer).or_insert_with(|| Proc::new(now));
        p.last_seen = now;
        p
    }

    fn prune_node(&mut self, now: u64) {
        for q in [&mut self.node_rounds, &mut self.node_circuits] {
            while q.front().is_some_and(|t| now.saturating_sub(*t) >= MINUTE_MS) {
                q.pop_front();
            }
        }
    }

    fn backoff_ms(step: usize) -> u64 {
        BACKOFF_MS.get(step).copied().unwrap_or(BACKOFF_THEN_MS)
    }

    fn circuit_backoff_ms(step: usize) -> u64 {
        CIRCUIT_BACKOFF_MS.get(step).copied().unwrap_or(CIRCUIT_THEN_MS)
    }

    /// The node went idle (`true`) or is in use again: while idle no round begins, and going idle
    /// ends every procedure (its connections are being closed).
    pub fn set_idle(&mut self, idle: bool, now: u64) {
        if idle && !self.idle {
            for p in self.peers.values_mut() {
                p.phase = Phase::Idle;
                p.inbound.clear();
                p.outbound.clear();
                p.old_relayed.clear();
                p.circ_due = None;
                p.last_seen = now;
            }
        }
        self.idle = idle;
    }

    pub fn is_idle(&self) -> bool {
        self.idle
    }

    /// Whether `p` is in use for a due round at `now` (`pending`: a request in flight or a push stream).
    fn in_use(p: &Proc, now: u64, pending: bool) -> bool {
        pending || p.last_use.is_some_and(|u| now.saturating_sub(u) <= DUE_USE_MS)
    }

    /// Begin a round with `peer` (caps first, then B's fresh address).
    fn begin(&mut self, peer: PeerId, now: u64, trigger: Trigger, on: Option<ConnectionId>) -> Vec<Action> {
        self.prune_node(now);
        // Rounds being prepared count too: a batch of rounds begun at once (a network change, the release
        // of every peer paused after empty rounds) must not pass the node-wide cap before any of them
        // has started (20 Dec, work item D's builder, with the empty-rounds rule).
        let preparing = self.peers.values().filter(|p| matches!(p.phase, Phase::Preparing { .. })).count();
        let node_full = self.node_rounds.len() + preparing >= NODE_MINUTE;
        let node_free_at = Some(self.node_rounds.front().map_or(now + REFUSED_RETRY_MS, |t| t + MINUTE_MS));
        let idle = self.idle;
        let Some(p) = self.peers.get_mut(&peer) else { return Vec::new() };
        p.prune(now);
        if idle {
            p.phase = Phase::Idle;
            return Vec::new();
        }
        if p.direct {
            p.phase = Phase::Direct;
            return Vec::new();
        }
        let relayed = match on.filter(|c| p.inbound.iter().any(|(x, _)| x == c)).or_else(|| p.oldest_inbound()) {
            Some(r) => r,
            None => {
                p.phase = if p.outbound.is_empty() { Phase::Idle } else { Phase::Waiting { due: None, why: Why::PeerStarts } };
                return Vec::new();
            }
        };
        if let Phase::Stopped { until } = p.phase {
            if now < until {
                return Vec::new();
            }
        }
        if matches!(p.phase, Phase::Preparing { .. } | Phase::Exchanging { .. }) {
            return Vec::new();
        }
        if p.rounds.len() >= PER_PEER_HOUR {
            let due = p.rounds.front().map(|t| t + HOUR_MS);
            p.phase = Phase::Waiting { due, why: Why::PerPeerHour };
            return Vec::new();
        }
        if let Some(last) = p.last_exchange {
            if now < last + MIN_GAP_MS {
                p.phase = Phase::Waiting { due: Some(last + MIN_GAP_MS), why: Why::MinGap };
                return Vec::new();
            }
        }
        if node_full {
            p.phase = Phase::Waiting { due: node_free_at, why: Why::NodeMinute };
            return Vec::new();
        }
        p.phase = Phase::Preparing { relayed, obs: None, deadline: now + PREPARE_DEADLINE_MS, asked: false };
        vec![Action::Prepare { peer, relayed, trigger }]
    }

    /// B's answer for the round being prepared: `obs`, the observation dial to wait for (`None`: no
    /// dial, start now).
    pub fn prepared(&mut self, peer: PeerId, obs: Option<ConnectionId>, now: u64) -> Vec<Action> {
        let Some(p) = self.peers.get_mut(&peer) else { return Vec::new() };
        let Phase::Preparing { relayed, deadline, .. } = p.phase else { return Vec::new() };
        match obs {
            Some(c) if now < deadline => {
                p.phase = Phase::Preparing { relayed, obs: Some(c), deadline, asked: true };
                Vec::new()
            }
            _ => {
                p.phase = Phase::Preparing { relayed, obs: None, deadline, asked: true };
                vec![Action::Start { peer, relayed }]
            }
        }
    }

    /// The exchange went out on `relayed`.
    pub fn started(&mut self, peer: PeerId, relayed: ConnectionId, now: u64) {
        self.prune_node(now);
        self.node_rounds.push_back(now);
        self.counters.rounds_started += 1;
        let Some(p) = self.peers.get_mut(&peer) else { return };
        p.round_is_extra = std::mem::take(&mut p.next_is_extra);
        if p.round_is_extra {
            self.counters.extra_rounds += 1;
        }
        p.try_n += 1;
        p.rounds.push_back(now);
        p.last_exchange = Some(now);
        p.empty_in_row = 0;
        p.empty_pause = false;
        p.phase = Phase::Exchanging { relayed, since: now };
    }

    /// The round did not start an exchange (`NoLiveAddrHere`: the book had nothing live, not counted
    /// in the caps, the back-off advances; `ExchangeRunning`: asked again shortly).
    pub fn not_started(&mut self, peer: PeerId, why: Why, now: u64) {
        *self.counters.not_started.entry(why.as_str().to_string()).or_default() += 1;
        let wait = match why {
            Why::NoLiveAddrHere => {
                let step = self.peers.get(&peer).map(|p| p.step).unwrap_or(0);
                Some(self.jittered(Self::backoff_ms(step)))
            }
            _ => None,
        };
        let Some(p) = self.peers.get_mut(&peer) else { return };
        match wait {
            Some(w) => {
                p.step += 1;
                p.empty_in_row += 1;
                if p.empty_in_row >= PAUSE_AFTER_EMPTY {
                    // The owner's follow-up of 20 Dec: paused, as after 8 failed rounds.
                    p.phase = Phase::Stopped { until: now + STOP_FOR_MS };
                    p.empty_pause = true;
                    p.router_stop = false;
                    p.pending_backoff = None;
                    self.counters.empty_paused += 1;
                } else {
                    p.phase = Phase::Waiting { due: Some(now + w), why };
                }
            }
            None => p.phase = Phase::Waiting { due: Some(now + REFUSED_RETRY_MS), why },
        }
    }

    /// Whether a peer's procedure is paused after empty rounds (the event loop then watches the address
    /// book for a live entry).
    pub fn has_empty_pauses(&self) -> bool {
        self.peers.values().any(|p| p.empty_pause && matches!(p.phase, Phase::Stopped { .. }))
    }

    /// This device's address book gained a live entry, or (work item E, once built) a new router verdict
    /// came: every peer's empty-round count is cleared, and every pause they made ends at once (a due
    /// round for each, in use, through the usual caps: node-wide a minute, the gap per peer, B's limits).
    pub fn release_empty_pauses(&mut self, now: u64, pending: &dyn Fn(&PeerId) -> bool) -> Vec<Action> {
        let mut begin = Vec::new();
        for (peer, p) in self.peers.iter_mut() {
            p.empty_in_row = 0;
            if !std::mem::take(&mut p.empty_pause) || !matches!(p.phase, Phase::Stopped { .. }) {
                continue;
            }
            self.counters.empty_released += 1;
            p.last_seen = now;
            if p.inbound.is_empty() {
                p.phase = if p.outbound.is_empty() { Phase::Idle } else { Phase::Waiting { due: None, why: Why::PeerStarts } };
                continue;
            }
            p.phase = Phase::Waiting { due: Some(now), why: Why::WaitingForUse };
            if Self::in_use(p, now, pending(peer)) {
                begin.push(*peer);
            }
        }
        begin.into_iter().flat_map(|peer| self.begin(peer, now, Trigger::Procedure, None)).collect()
    }

    /// Work item E: a new router verdict (its confirmed verdicts changed). Every Stopped phase ends at
    /// once: the router kind's own stop, the 8-failures stop (the lead's provisional answer for the
    /// owner, 20 Dec 2026), and the empty rounds' pause (`release_empty_pauses`, DECISIONS). Each
    /// peer in use gets a round, through the usual caps (node-wide a minute, the gap per peer, the
    /// hourly cap, B's limits).
    pub fn router_verdict_changed(&mut self, now: u64, pending: &dyn Fn(&PeerId) -> bool) -> Vec<Action> {
        let mut begin = Vec::new();
        for (peer, p) in self.peers.iter_mut() {
            if p.empty_pause || !matches!(p.phase, Phase::Stopped { .. }) {
                continue;
            }
            p.router_stop = false;
            self.counters.router_released += 1;
            p.last_seen = now;
            if p.inbound.is_empty() {
                p.phase = if p.outbound.is_empty() { Phase::Idle } else { Phase::Waiting { due: None, why: Why::PeerStarts } };
                continue;
            }
            p.phase = Phase::Waiting { due: Some(now), why: Why::WaitingForUse };
            if Self::in_use(p, now, pending(peer)) {
                begin.push(*peer);
            }
        }
        let mut acts: Vec<Action> = begin.into_iter().flat_map(|peer| self.begin(peer, now, Trigger::Procedure, None)).collect();
        acts.extend(self.release_empty_pauses(now, pending));
        acts
    }

    /// A relayed connection to `peer` came up. `inbound`: this side listens on it (it may start the
    /// exchanges); `circuit`: its address (an outbound one's, for extra 2); `direct`: a direct
    /// connection to the peer is up.
    pub fn relayed_up(&mut self, peer: PeerId, conn: ConnectionId, inbound: bool, circuit: Option<Multiaddr>, direct: bool, now: u64) -> Vec<Action> {
        let p = self.proc(peer, now);
        p.direct = direct;
        let quiet_since = p.last_use.max(p.last_exchange).max(p.last_answered);
        let was = p.phase;
        if inbound {
            p.inbound.push((conn, now));
        } else {
            // After an extra circuit: the older relayed connections go once nothing is in flight.
            if p.circ_dialled_at.take().is_some() {
                let old: Vec<(ConnectionId, u64)> = p.outbound.iter().map(|(c, ..)| (*c, now)).collect();
                p.old_relayed.extend(old);
            }
            p.outbound.push((conn, now, circuit));
        }
        if p.direct {
            p.phase = Phase::Direct;
            return Vec::new();
        }
        if !inbound {
            if matches!(was, Phase::Idle) && p.inbound.is_empty() {
                p.phase = Phase::Waiting { due: None, why: Why::PeerStarts };
            }
            return Vec::new();
        }
        match was {
            Phase::Idle => {
                p.try_n = 0;
                p.step = 0;
                p.pending_backoff = None;
                p.next_is_extra = false;
                self.begin(peer, now, Trigger::Arrival, Some(conn))
            }
            Phase::Waiting { why, .. } => {
                // The peer asks for a round (a released consumer, or extra 2's circuit).
                let silent = quiet_since.is_none_or(|t| now.saturating_sub(t) >= SILENCE_RESET_MS);
                if p.last_exchange.is_some_and(|t| now < t + MIN_GAP_MS) {
                    return Vec::new();
                }
                if silent || why == Why::PeerStarts {
                    p.try_n = 0;
                    p.step = 0;
                    p.pending_backoff = None;
                }
                p.next_is_extra = false;
                self.begin(peer, now, Trigger::NewRelayed, Some(conn))
            }
            _ => Vec::new(),
        }
    }

    /// A relayed connection to `peer` closed.
    pub fn relayed_down(&mut self, peer: PeerId, conn: ConnectionId, now: u64) -> Vec<Action> {
        let Some(p) = self.peers.get_mut(&peer) else { return Vec::new() };
        p.inbound.retain(|(c, _)| *c != conn);
        p.outbound.retain(|(c, ..)| *c != conn);
        p.old_relayed.retain(|(c, _)| *c != conn);
        p.last_seen = now;
        if p.direct {
            p.phase = Phase::Direct;
            return Vec::new();
        }
        if !p.has_relayed() {
            if !matches!(p.phase, Phase::Stopped { .. }) {
                p.phase = Phase::Idle;
            }
            p.circ_due = None;
            return Vec::new();
        }
        let phase = p.phase;
        match phase {
            Phase::Preparing { relayed, .. } if relayed == conn => {
                if p.inbound.is_empty() {
                    p.phase = Phase::Waiting { due: None, why: Why::PeerStarts };
                    Vec::new()
                } else {
                    // Prepare again on the oldest relayed connection left.
                    p.phase = Phase::Waiting { due: Some(now), why: Why::Backoff };
                    self.begin(peer, now, Trigger::Procedure, None)
                }
            }
            Phase::Waiting { .. } if p.inbound.is_empty() => {
                p.phase = Phase::Waiting { due: None, why: Why::PeerStarts };
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    /// A direct connection to `peer` came up (only a peer with a procedure is followed).
    pub fn direct_up(&mut self, peer: PeerId, now: u64) {
        let Some(p) = self.peers.get_mut(&peer) else { return };
        p.last_seen = now;
        p.direct = true;
        p.circ_due = None;
        p.circ_step = 0;
        if !matches!(p.phase, Phase::Exchanging { .. }) {
            p.phase = Phase::Direct;
        }
    }

    /// A direct connection to `peer` closed; `still_direct`: another one is up; `tcp_closed_by_us`:
    /// it was a TCP connection, and whether this node closed it first (`None`: not TCP).
    pub fn direct_down(&mut self, peer: PeerId, still_direct: bool, tcp_closed_by_us: Option<bool>, pending: bool, now: u64) -> Vec<Action> {
        let Some(p) = self.peers.get_mut(&peer) else { return Vec::new() };
        if let Some(by_us) = tcp_closed_by_us {
            p.tcp_close = Some((now, by_us));
            p.lock_rounds = 0;
            p.extra_for_close = None;
        }
        if still_direct {
            return Vec::new();
        }
        p.direct = false;
        p.last_seen = now;
        if !p.has_relayed() {
            p.phase = Phase::Idle;
            return Vec::new();
        }
        // Trigger 3: round 1 again, at once if in use.
        p.try_n = 0;
        p.step = 0;
        p.pending_backoff = None;
        p.next_is_extra = false;
        if p.inbound.is_empty() {
            p.phase = Phase::Waiting { due: None, why: Why::PeerStarts };
            return Vec::new();
        }
        if matches!(p.phase, Phase::Exchanging { .. }) {
            return Vec::new();
        }
        p.phase = Phase::Waiting { due: Some(now), why: Why::WaitingForUse };
        if Self::in_use(p, now, pending) {
            self.begin(peer, now, Trigger::Procedure, None)
        } else {
            Vec::new()
        }
    }

    /// A request to or from `peer` (trigger 2: a due round begins).
    pub fn used(&mut self, peer: PeerId, now: u64) -> Vec<Action> {
        let Some(p) = self.peers.get_mut(&peer) else { return Vec::new() };
        p.last_use = Some(now);
        p.last_seen = now;
        let phase = p.phase;
        let inbound = !p.inbound.is_empty();
        match phase {
            Phase::Waiting { due: Some(d), .. } if d <= now && inbound => self.begin(peer, now, Trigger::Procedure, None),
            Phase::Stopped { until } if until <= now && inbound => self.begin(peer, now, Trigger::Procedure, None),
            _ => Vec::new(),
        }
    }

    /// A network change on this side (the rebootstrap): rounds under way are abandoned (not counted),
    /// every procedure with a relayed connection in use starts again at round 1; Stopped ends.
    pub fn network_change(&mut self, now: u64, pending: &dyn Fn(&PeerId) -> bool) -> Vec<Action> {
        let mut begin = Vec::new();
        for (peer, p) in self.peers.iter_mut() {
            // The empty rounds' count and pause end with the network they were counted on.
            p.empty_in_row = 0;
            if std::mem::take(&mut p.empty_pause) && matches!(p.phase, Phase::Stopped { .. }) {
                self.counters.empty_released += 1;
            }
            if !p.has_relayed() || p.direct {
                if matches!(p.phase, Phase::Stopped { .. }) {
                    p.phase = Phase::Idle;
                }
                continue;
            }
            if let Phase::Exchanging { relayed, .. } = p.phase {
                p.abandoned = Some(relayed);
                p.rounds.pop_back();
                p.try_n = p.try_n.saturating_sub(1);
                if let Some(pos) = self.node_rounds.iter().rposition(|t| *t == p.last_exchange.unwrap_or(u64::MAX)) {
                    self.node_rounds.remove(pos);
                }
                p.last_exchange = None;
                self.counters.rounds_abandoned += 1;
            }
            p.try_n = 0;
            p.step = 0;
            p.pending_backoff = None;
            p.next_is_extra = false;
            p.last_seen = now;
            if p.inbound.is_empty() {
                p.phase = Phase::Waiting { due: None, why: Why::PeerStarts };
                continue;
            }
            p.phase = Phase::Waiting { due: Some(now), why: Why::WaitingForUse };
            if Self::in_use(p, now, pending(peer)) {
                begin.push(*peer);
            }
        }
        begin.into_iter().flat_map(|peer| self.begin(peer, now, Trigger::Procedure, None)).collect()
    }

    /// The extra round for a TCP lockout, if one is due for a round that failed at `now`.
    ///
    /// Returns the round's time, the close it is for (if any), and whether the ledger's known lock end
    /// gave it.
    fn lockout_due(&self, p: &Proc, now: u64, in_use: bool, lock_ends: Option<u64>) -> Option<(u64, Option<u64>, bool)> {
        // Work item D: the TCP guard's ledger knows when the refused pair is free: a round just after,
        // ahead of any estimate (the 125 s one for a pair the peer closed included), and also after an
        // extra round that met the lock again, up to MAX_LOCK_ROUNDS for one lock. Correction of
        // 20 Dec 2026 (the router test's rt-k5-k1, Linux without timestamps): the peer-closed estimate
        // was taken first and the ledger's end (58 s) never used; an extra round refused "in use" lost
        // the lock and waited out the whole back-off.
        if let Some(t) = lock_ends.filter(|t| in_use && *t > now) {
            if p.lock_rounds < MAX_LOCK_ROUNDS {
                return Some((t + 1_000, p.tcp_close.map(|(at, _)| at), true));
            }
            return None;
        }
        if p.round_is_extra {
            return None;
        }
        let after_refusal = now + lockout_after_refusal_ms(self.os);
        if let Some((at, by_us)) = p.tcp_close {
            if p.extra_for_close != Some(at) {
                let ends = if by_us { lockout_after_own_close_ms(self.os).map(|l| at + l) } else { Some(at + PEER_CLOSED_LOCKOUT_MS) };
                match ends {
                    Some(t) if t > now => return Some((t, Some(at), false)),
                    // Linux: no lock after our own close, unless the round met one.
                    None if in_use => return Some((after_refusal, Some(at), false)),
                    _ => {}
                }
            }
        }
        if in_use {
            return Some((after_refusal, None, false));
        }
        None
    }

    /// A punch with `peer` ended (the patched DCUtR's outcome). `started`: this side started it;
    /// `relayed`: the relayed connection it ran on; `in_use`: it failed "address in use".
    pub fn outcome(&mut self, peer: PeerId, relayed: ConnectionId, started: bool, direct: bool, in_use: bool, now: u64) -> Next {
        self.outcome_with_lock(peer, relayed, started, direct, in_use, None, now)
    }

    /// [`Procedures::outcome`], with `lock_ends`: when the TCP guard's ledger expects the pairs that
    /// failed "in use" to be free (work item D), so the extra round comes right after that instead of
    /// this system's whole figure from the failure.
    #[allow(clippy::too_many_arguments)]
    pub fn outcome_with_lock(&mut self, peer: PeerId, relayed: ConnectionId, started: bool, direct: bool, in_use: bool, lock_ends: Option<u64>, now: u64) -> Next {
        self.outcome_full(peer, relayed, started, direct, in_use, lock_ends, false, now)
    }

    /// [`Procedures::outcome_with_lock`], with `cannot_form`: work item E's confirmed verdict says no
    /// direct path can form from this router for this round ([`crate::router_kind::cannot_form`]): a
    /// failed round then stops the procedure with the peer for [`STOP_FOR_MS`] (one round per peer per
    /// 30 min), until the verdict or the network changes ([`Procedures::router_verdict_changed`],
    /// [`Procedures::network_change`]).
    #[allow(clippy::too_many_arguments)]
    pub fn outcome_full(&mut self, peer: PeerId, relayed: ConnectionId, started: bool, direct: bool, in_use: bool, lock_ends: Option<u64>, cannot_form: bool, now: u64) -> Next {
        let extras = self.extras.clone();
        if !self.peers.contains_key(&peer) {
            self.proc(peer, now);
        }
        // The waits are drawn before `p` is borrowed.
        let step = self.peers[&peer].step;
        let circ_step = self.peers[&peer].circ_step;
        let backoff = self.jittered(Self::backoff_ms(step));
        let circ_wait = self.jittered(Self::circuit_backoff_ms(circ_step));
        if !started {
            let p = self.peers.get_mut(&peer).expect("just made");
            p.answered_n += 1;
            p.last_answered = Some(now);
            p.last_result = Some(if direct { "direct" } else { "relay" });
            if direct {
                p.circ_due = None;
                p.circ_step = 0;
                return Next { try_n: p.answered_n, in_ms: None, why: Why::Direct };
            }
            if cannot_form && extras.retry_circuit && !p.outbound.is_empty() {
                // Extra 2 stops too: no new circuit can bring a direct path from this router.
                p.circ_due = None;
                p.phase = Phase::Stopped { until: now + STOP_FOR_MS };
                p.router_stop = true;
                p.empty_pause = false;
                self.counters.router_stopped += 1;
                return Next { try_n: p.answered_n, in_ms: Some(STOP_FOR_MS), why: Why::RouterKind };
            }
            if extras.retry_circuit && !p.outbound.is_empty() {
                p.circ_due = Some(now + circ_wait);
                p.circ_step += 1;
                return Next { try_n: p.answered_n, in_ms: Some(circ_wait), why: Why::RetryCircuit };
            }
            return Next { try_n: p.answered_n, in_ms: None, why: Why::PeerStarts };
        }
        let lockout = {
            let p = &self.peers[&peer];
            self.lockout_due(p, now, in_use, lock_ends)
        };
        let p = self.peers.get_mut(&peer).expect("just made");
        p.last_seen = now;
        p.last_result = Some(if direct { "direct" } else { "relay" });
        if p.abandoned == Some(relayed) {
            p.abandoned = None;
            if direct {
                p.phase = Phase::Direct;
            }
            return Self::next_of(p, now);
        }
        let was_extra = std::mem::take(&mut p.round_is_extra);
        if direct || p.direct || !in_use {
            // A round that met no lock ends the lock's count.
            p.lock_rounds = 0;
        }
        if direct || p.direct {
            self.counters.rounds_direct += 1;
            p.step = 0;
            p.pending_backoff = None;
            p.phase = Phase::Direct;
            return Next { try_n: p.try_n, in_ms: None, why: Why::Direct };
        }
        self.counters.rounds_failed += 1;
        p.prune(now);
        p.failed.push_back(now);
        if cannot_form {
            p.phase = Phase::Stopped { until: now + STOP_FOR_MS };
            p.router_stop = true;
            p.empty_pause = false;
            p.pending_backoff = None;
            self.counters.router_stopped += 1;
            return Next { try_n: p.try_n, in_ms: Some(STOP_FOR_MS), why: Why::RouterKind };
        }
        if p.failed.len() >= STOP_AFTER_FAILED {
            p.router_stop = false;
            p.phase = Phase::Stopped { until: now + STOP_FOR_MS };
            p.pending_backoff = None;
            self.counters.stopped += 1;
            return Next { try_n: p.try_n, in_ms: Some(STOP_FOR_MS), why: Why::Stopped };
        }
        // An extra round's failure keeps the back-off it came before.
        let backoff_due = match (was_extra, p.pending_backoff.take()) {
            (true, Some(d)) if d > now => d,
            _ => {
                p.step += 1;
                now + backoff
            }
        };
        let (due, why) = match lockout {
            Some((t, close, from_ledger)) if (!was_extra || from_ledger) && t > now && t < backoff_due => {
                if let Some(at) = close {
                    p.extra_for_close = Some(at);
                }
                if from_ledger {
                    p.lock_rounds += 1;
                }
                p.next_is_extra = true;
                p.pending_backoff = Some(backoff_due);
                (t, Why::TcpLockout)
            }
            _ => (backoff_due, Why::Backoff),
        };
        p.phase = Phase::Waiting { due: Some(due), why };
        Next { try_n: p.try_n, in_ms: Some(due - now), why }
    }

    fn next_of(p: &Proc, now: u64) -> Next {
        let try_n = if p.inbound.is_empty() && !p.outbound.is_empty() { p.answered_n } else { p.try_n };
        let (in_ms, why) = match p.phase {
            Phase::Idle => (None, Why::NoRelayedConnection),
            Phase::Preparing { .. } => (None, Why::Preparing),
            Phase::Exchanging { .. } => (None, Why::Exchanging),
            Phase::Waiting { due, why } => match (due, why) {
                (_, Why::PeerStarts) => match p.circ_due {
                    Some(c) => (Some(c.saturating_sub(now)), Why::RetryCircuit),
                    None => (None, Why::PeerStarts),
                },
                (Some(d), w) if d > now => (Some(d - now), w),
                (Some(_), _) => (Some(0), Why::WaitingForUse),
                (None, w) => (None, w),
            },
            Phase::Direct => (None, Why::Direct),
            Phase::Stopped { until } => (
                Some(until.saturating_sub(now)),
                if p.empty_pause {
                    Why::EmptyRounds
                } else if p.router_stop {
                    Why::RouterKind
                } else {
                    Why::Stopped
                },
            ),
        };
        Next { try_n, in_ms, why }
    }

    /// What the procedure with `peer` says now (`None`: no procedure).
    pub fn next_for(&self, peer: &PeerId, now: u64) -> Option<Next> {
        let p = self.peers.get(peer)?;
        if self.idle {
            return Some(Next { try_n: p.try_n, in_ms: None, why: Why::Idle });
        }
        Some(Self::next_of(p, now))
    }

    /// Whether this side answers `peer`'s exchanges (it dialled its relayed connections, none inbound).
    pub fn answers(&self, peer: &PeerId) -> bool {
        self.peers.get(peer).is_some_and(|p| p.inbound.is_empty() && !p.outbound.is_empty())
    }

    /// The relayed connection `peer`'s round is being prepared on, and its observation dial.
    pub fn preparing(&self, peer: &PeerId) -> Option<(ConnectionId, Option<ConnectionId>)> {
        match self.peers.get(peer)?.phase {
            Phase::Preparing { relayed, obs, .. } => Some((relayed, obs)),
            _ => None,
        }
    }

    /// Every half second or so: rounds due, preparations over (`obs_waiting`: B's dial has not answered
    /// and not ended), exchanges past their safety, extra circuits due, old relayed connections to
    /// close (`pending`: something in flight to the peer).
    pub fn tick(&mut self, now: u64, pending: &dyn Fn(&PeerId) -> bool, obs_waiting: &dyn Fn(ConnectionId) -> bool) -> Vec<Action> {
        let mut out = Vec::new();
        if self.idle {
            return out;
        }
        let mut begin = Vec::new();
        let mut timed_out = Vec::new();
        let mut circuit = Vec::new();
        for (peer, p) in self.peers.iter_mut() {
            match p.phase {
                Phase::Preparing { relayed, obs, deadline, asked: true } => {
                    if now >= deadline || obs.is_none_or(|c| !obs_waiting(c)) {
                        p.phase = Phase::Preparing { relayed, obs: None, deadline, asked: true };
                        out.push(Action::Start { peer: *peer, relayed });
                    }
                }
                Phase::Exchanging { relayed, since } if now.saturating_sub(since) >= EXCHANGE_SAFETY_MS => {
                    timed_out.push((*peer, relayed));
                }
                Phase::Waiting { due: Some(d), why } if d <= now && !p.inbound.is_empty() && !p.direct => {
                    if Self::in_use(p, now, pending(peer)) {
                        begin.push(*peer);
                    } else if why != Why::WaitingForUse {
                        p.phase = Phase::Waiting { due: Some(d), why: Why::WaitingForUse };
                    }
                }
                Phase::Stopped { until } if until <= now && !p.inbound.is_empty() => {
                    if Self::in_use(p, now, pending(peer)) {
                        begin.push(*peer);
                    } else {
                        p.phase = Phase::Waiting { due: Some(until), why: Why::WaitingForUse };
                    }
                }
                _ => {}
            }
            // Extra 2: the older relayed connections, once nothing is in flight to the peer.
            if !p.old_relayed.is_empty() {
                let busy = pending(peer);
                let mut keep = Vec::new();
                for (c, since) in std::mem::take(&mut p.old_relayed) {
                    if now.saturating_sub(since) >= OLD_RELAYED_CLOSE_WITHIN_MS {
                        continue;
                    }
                    if busy {
                        keep.push((c, since));
                    } else {
                        out.push(Action::CloseRelayed { peer: *peer, conn: c });
                    }
                }
                p.old_relayed = keep;
            }
            if self.extras.retry_circuit && p.circ_due.is_some_and(|d| d <= now) && !p.direct && p.inbound.is_empty() && !p.outbound.is_empty() {
                circuit.push(*peer);
            }
        }
        for (peer, relayed) in timed_out {
            tracing::warn!(%peer, "hole punch: an exchange had no outcome after 30 s; taken as failed");
            self.outcome(peer, relayed, true, false, false, now);
        }
        for peer in begin {
            out.extend(self.begin(peer, now, Trigger::Procedure, None));
        }
        for peer in circuit {
            out.extend(self.circuit_due(peer, now, pending(&peer)));
        }
        out
    }

    fn circuit_due(&mut self, peer: PeerId, now: u64, pending: bool) -> Vec<Action> {
        self.prune_node(now);
        let node_full = self.node_circuits.len() >= CIRCUITS_NODE_MINUTE;
        let node_free = self.node_circuits.front().map(|t| t + MINUTE_MS);
        let Some(p) = self.peers.get_mut(&peer) else { return Vec::new() };
        p.prune(now);
        if !Self::in_use(p, now, pending) {
            return Vec::new();
        }
        if p.last_answered.is_some_and(|t| now.saturating_sub(t) < CIRCUIT_QUIET_MS) {
            p.circ_due = p.last_answered.map(|t| t + CIRCUIT_QUIET_MS);
            return Vec::new();
        }
        if p.circuits.len() >= CIRCUITS_PER_PEER_HOUR {
            p.circ_due = p.circuits.front().map(|t| t + HOUR_MS);
            return Vec::new();
        }
        if node_full {
            p.circ_due = node_free;
            return Vec::new();
        }
        let Some(addr) = p.outbound.iter().rev().find_map(|(_, _, a)| a.clone()) else {
            p.circ_due = None;
            return Vec::new();
        };
        p.circ_due = None;
        p.circuits.push_back(now);
        p.circ_dialled_at = Some(now);
        self.node_circuits.push_back(now);
        self.counters.circuits += 1;
        vec![Action::Circuit { peer, addr }]
    }

    /// The extra circuit did not go out: forget that it was asked.
    pub fn circuit_not_dialled(&mut self, peer: PeerId) {
        if let Some(p) = self.peers.get_mut(&peer) {
            p.circ_dialled_at = None;
        }
    }

    /// The `punch.retry` block.
    pub fn status(&self, now: u64) -> RetryStatus {
        let mut peers: Vec<(&PeerId, &Proc)> = self.peers.iter().collect();
        peers.sort_by_key(|(_, p)| std::cmp::Reverse(p.last_seen));
        let peers = peers
            .into_iter()
            .take(MAX_STATUS_PEERS)
            .map(|(peer, p)| {
                let next = if self.idle { Next { try_n: p.try_n, in_ms: None, why: Why::Idle } } else { Self::next_of(p, now) };
                let within = |q: &VecDeque<u64>| q.iter().filter(|t| now.saturating_sub(**t) < HOUR_MS).count();
                PeerRetry {
                    peer_id: peer.to_base58(),
                    side: if !p.inbound.is_empty() { "starts" } else if !p.outbound.is_empty() { "answers" } else { "none" }.into(),
                    state: if p.empty_pause && matches!(p.phase, Phase::Stopped { .. }) { "paused" } else { p.phase.name() }.into(),
                    try_n: next.try_n,
                    next_try_in_s: next.in_s(),
                    why: next.why.as_str().into(),
                    rounds_last_hour: within(&p.rounds),
                    failed_last_hour: within(&p.failed),
                    last_use_s_ago: p.last_use.filter(|u| now.saturating_sub(*u) < IN_USE_MS).map(|u| now.saturating_sub(u) / 1000),
                    relayed: p.inbound.len() + p.outbound.len(),
                    last_result: p.last_result.map(str::to_string),
                }
            })
            .collect();
        RetryStatus {
            limits: RetryLimits {
                backoff_s: BACKOFF_MS.iter().map(|m| m / 1000).collect(),
                then_every_s: BACKOFF_THEN_MS / 1000,
                jitter_pct: (JITTER * 100.0).round() as u32,
                per_peer_hour: PER_PEER_HOUR,
                node_minute: NODE_MINUTE,
                min_gap_s: MIN_GAP_MS / 1000,
                stop_after_failed: STOP_AFTER_FAILED,
                stop_for_s: STOP_FOR_MS / 1000,
                pause_after_empty: PAUSE_AFTER_EMPTY,
                prepare_deadline_ms: PREPARE_DEADLINE_MS,
                due_use_s: DUE_USE_MS / 1000,
                lockout_own_close_s: lockout_after_own_close_ms(self.os).map(|m| m / 1000),
                lockout_in_use_s: lockout_after_refusal_ms(self.os) / 1000,
                lockout_peer_closed_s: PEER_CLOSED_LOCKOUT_MS / 1000,
            },
            extras: self.extras.clone(),
            peers,
            counters: self.counters.clone(),
        }
    }

    #[cfg(test)]
    fn phase_of(&self, peer: &PeerId) -> Phase {
        self.peers[peer].phase
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conn() -> ConnectionId {
        // From the swarm's own counter, so every id is new.
        libp2p::swarm::dial_opts::DialOpts::peer_id(PeerId::random()).build().connection_id()
    }

    fn procs() -> Procedures {
        Procedures::new(7, Os::MacOs, Extras::default())
    }

    const NO: &dyn Fn(&PeerId) -> bool = &|_| false;
    const BUSY: &dyn Fn(&PeerId) -> bool = &|_| true;
    const OBS_DONE: &dyn Fn(ConnectionId) -> bool = &|_| false;

    /// The event loop's part of a round: B made no dial, the exchange went out.
    fn run(p: &mut Procedures, actions: Vec<Action>, now: u64) -> Vec<(PeerId, ConnectionId)> {
        let mut started = Vec::new();
        let mut queue: VecDeque<Action> = actions.into();
        while let Some(a) = queue.pop_front() {
            match a {
                Action::Prepare { peer, .. } => queue.extend(p.prepared(peer, None, now)),
                Action::Start { peer, relayed } => {
                    p.started(peer, relayed, now);
                    started.push((peer, relayed));
                }
                _ => {}
            }
        }
        started
    }

    fn tick_run(p: &mut Procedures, now: u64, pending: &dyn Fn(&PeerId) -> bool) -> Vec<(PeerId, ConnectionId)> {
        let a = p.tick(now, pending, OBS_DONE);
        run(p, a, now)
    }

    /// A starting-side peer with one inbound relayed connection; its first round started at `now`.
    fn arrived(p: &mut Procedures, now: u64) -> (PeerId, ConnectionId) {
        let peer = PeerId::random();
        let c = conn();
        let a = p.relayed_up(peer, c, true, None, false, now);
        assert!(matches!(a[..], [Action::Prepare { trigger: Trigger::Arrival, .. }]), "{a:?}");
        assert_eq!(run(p, a, now), vec![(peer, c)]);
        (peer, c)
    }

    #[test]
    fn the_first_round_begins_when_a_relayed_connection_arrives_and_waits_for_bs_address() {
        let mut p = procs();
        let peer = PeerId::random();
        let c = conn();
        let a = p.relayed_up(peer, c, true, None, false, 0);
        assert_eq!(a, vec![Action::Prepare { peer, relayed: c, trigger: Trigger::Arrival }]);
        // B dials: no start yet.
        let obs = conn();
        assert!(p.prepared(peer, Some(obs), 0).is_empty());
        assert!(p.tick(500, NO, &|_| true).is_empty(), "the observation is not in yet");
        // It arrives (or the dial ended): start.
        assert_eq!(p.tick(700, NO, OBS_DONE), vec![Action::Start { peer, relayed: c }]);
        // The deadline ends the wait even without it.
        let mut p = procs();
        p.relayed_up(peer, c, true, None, false, 0);
        p.prepared(peer, Some(obs), 0);
        assert!(p.tick(PREPARE_DEADLINE_MS - 1, NO, &|_| true).is_empty());
        assert_eq!(p.tick(PREPARE_DEADLINE_MS, NO, &|_| true), vec![Action::Start { peer, relayed: c }]);
    }

    #[test]
    fn one_exchange_per_peer_on_the_oldest_relayed_connection() {
        let mut p = procs();
        let (peer, first) = arrived(&mut p, 0);
        // Two more relayed connections while the exchange runs: no exchange on them.
        assert!(p.relayed_up(peer, conn(), true, None, false, 100).is_empty());
        assert!(p.relayed_up(peer, conn(), true, None, false, 200).is_empty());
        let n = p.outcome(peer, first, true, false, false, 5_000);
        assert_eq!(n.why, Why::Backoff);
        // The retry runs on the oldest still open.
        let due = 5_000 + n.in_ms.unwrap();
        p.used(peer, 1_000);
        let a = p.tick(due, BUSY, OBS_DONE);
        assert_eq!(run(&mut p, a, due), vec![(peer, first)]);
    }

    #[test]
    fn the_back_off_follows_p1_with_jitter_and_stops_after_eight_failures() {
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        let mut now = 0;
        let mut waits = Vec::new();
        for round in 1..=8u32 {
            now += 4_000;
            let n = p.outcome(peer, c, true, false, false, now);
            assert_eq!(n.try_n, round);
            if round == 8 {
                assert_eq!((n.why, n.in_ms), (Why::Stopped, Some(STOP_FOR_MS)), "8 failed rounds in an hour");
                break;
            }
            let w = n.in_ms.unwrap();
            waits.push(w);
            let base = Procedures::backoff_ms(round as usize - 1);
            assert!(w as f64 >= base as f64 * 0.8 - 1.0 && w as f64 <= base as f64 * 1.2 + 1.0, "round {round}: {w} vs {base}");
            assert_eq!(n.why, Why::Backoff);
            now += w;
            p.used(peer, now - 1);
            let a = p.tick(now, BUSY, OBS_DONE);
            assert_eq!(run(&mut p, a, now).len(), 1, "round {} goes out", round + 1);
        }
        assert_eq!(waits.len(), 7);
        assert!(waits.windows(2).take(4).all(|w| w[1] > w[0]), "growing waits: {waits:?}");
        assert!(matches!(p.phase_of(&peer), Phase::Stopped { .. }));
        // Nothing while stopped, even in use.
        assert!(p.tick(now + 60_000, BUSY, OBS_DONE).is_empty());
        assert!(p.used(peer, now + 60_000).is_empty());
        // After 30 min it goes on.
        let later = now + STOP_FOR_MS;
        assert_eq!(tick_run(&mut p, later, BUSY).len(), 1);
        // The jitter is not the same every time.
        let mut a = procs();
        let mut b = Procedures::new(99, Os::MacOs, Extras::default());
        let (pa, ca) = arrived(&mut a, 0);
        let (pb, cb) = arrived(&mut b, 0);
        assert_ne!(a.outcome(pa, ca, true, false, false, 1).in_ms, b.outcome(pb, cb, true, false, false, 1).in_ms);
    }

    #[test]
    fn a_due_round_waits_for_use_and_a_request_begins_it() {
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        let n = p.outcome(peer, c, true, false, false, 3_000);
        let due = 3_000 + n.in_ms.unwrap();
        // Due, but no request for longer than 270 s and none pending: no round.
        let late = due.max(DUE_USE_MS + 10_000);
        assert!(p.tick(late, NO, OBS_DONE).is_empty());
        assert_eq!(p.next_for(&peer, late).unwrap().why, Why::WaitingForUse);
        // A request now (trigger 2): the round begins at once.
        let a = p.used(peer, late + 1);
        assert_eq!(run(&mut p, a, late + 1), vec![(peer, c)]);
        // One pending counts as use too.
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        let n = p.outcome(peer, c, true, false, false, 3_000);
        let due = 3_000 + n.in_ms.unwrap() + DUE_USE_MS;
        assert_eq!(tick_run(&mut p, due, BUSY).len(), 1);
        // A request 270 s ago is still use; 271 s ago is not (the relayed connection would idle out).
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        p.used(peer, 10_000);
        let n = p.outcome(peer, c, true, false, false, 10_000);
        assert!(n.in_ms.unwrap() < DUE_USE_MS);
        assert_eq!(tick_run(&mut p, 10_000 + DUE_USE_MS, NO).len(), 1);
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        p.used(peer, 10_000);
        p.outcome(peer, c, true, false, false, 10_000);
        assert!(p.tick(10_000 + DUE_USE_MS + 1, NO, OBS_DONE).is_empty());
    }

    #[test]
    fn caps_hold_a_flood_of_new_relayed_connections() {
        // Trigger 5 floods: a new relayed connection every 2 s from one peer, each exchange failing.
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        let mut exchanges = vec![0u64];
        let mut now = 0;
        let mut last = c;
        p.outcome(peer, last, true, false, false, 1_000);
        while now < HOUR_MS - 5_000 {
            now += 2_000;
            let nc = conn();
            let a = p.relayed_up(peer, nc, true, None, false, now);
            for (_, r) in run(&mut p, a, now) {
                exchanges.push(now);
                last = r;
                p.outcome(peer, last, true, false, false, now + 1_000);
            }
        }
        assert!(exchanges.windows(2).all(|w| w[1] - w[0] >= MIN_GAP_MS), "≥10 s apart: {exchanges:?}");
        assert!(exchanges.len() <= PER_PEER_HOUR, "≤8 an hour: {}", exchanges.len());
        // Node-wide: 40 peers arriving in one minute: at most 30 exchanges.
        let mut p = procs();
        let mut n = 0;
        for i in 0..40u64 {
            let a = p.relayed_up(PeerId::random(), conn(), true, None, false, i * 1_000);
            n += run(&mut p, a, i * 1_000).len();
        }
        assert_eq!(n, NODE_MINUTE);
        let held = p.status(40_000).peers.iter().filter(|s| s.why == "node_minute").count();
        assert_eq!(held, 10);
        // They go once the minute frees.
        let a = p.tick(61_000, BUSY, OBS_DONE);
        assert!(!run(&mut p, a, 61_000).is_empty());
    }

    #[test]
    fn the_direct_connection_dropping_starts_again_at_round_one_at_once() {
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        let n = p.outcome(peer, c, true, false, false, 4_000);
        let due = 4_000 + n.in_ms.unwrap();
        p.used(peer, due - 1);
        tick_run(&mut p, due, BUSY);
        p.direct_up(peer, due + 500);
        let n = p.outcome(peer, c, true, true, false, due + 500);
        assert_eq!((n.try_n, n.why, n.in_ms), (2, Why::Direct, None));
        assert!(p.tick(due + 100_000, BUSY, OBS_DONE).is_empty(), "direct: nothing to try");
        // The direct connection goes while the relayed one is up and in use: round 1 now.
        let t = due + 20_000;
        p.used(peer, t - 1);
        let a = p.direct_down(peer, false, Some(false), false, t);
        assert_eq!(run(&mut p, a, t), vec![(peer, c)]);
        let n = p.outcome(peer, c, true, false, false, t + 2_000);
        assert_eq!(n.try_n, 1, "counted from round 1 again");
        // Another direct connection still up: nothing.
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        p.direct_up(peer, 100);
        p.outcome(peer, c, true, true, false, 100);
        assert!(p.direct_down(peer, true, Some(true), true, 200).is_empty());
    }

    #[test]
    fn a_network_change_abandons_the_round_without_counting_it_and_starts_again() {
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        p.used(peer, 0);
        let a = p.network_change(1_000, NO);
        assert!(matches!(a[..], [Action::Prepare { trigger: Trigger::Procedure, .. }]), "round 1 again at once (in use): {a:?}");
        assert_eq!(p.counters().rounds_abandoned, 1);
        assert_eq!(p.status(1_000).peers[0].rounds_last_hour, 0, "not counted");
        // DCUtR still runs the abandoned exchange: the start is refused and asked again shortly.
        assert_eq!(p.prepared(peer, None, 1_000), vec![Action::Start { peer, relayed: c }]);
        p.not_started(peer, Why::ExchangeRunning, 1_000);
        // Its late outcome schedules nothing and counts nothing.
        p.outcome(peer, c, true, false, false, 1_500);
        assert_eq!(p.counters().rounds_failed, 0);
        assert_eq!(tick_run(&mut p, 2_100, BUSY).len(), 1, "asked again: it goes out");
        assert_eq!(p.outcome(peer, c, true, false, false, 3_000).try_n, 1, "counted from round 1");
        // A stopped procedure leaves Stopped on a network change.
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        let mut now = 0;
        loop {
            now += 4_000;
            let n = p.outcome(peer, c, true, false, false, now);
            if n.why == Why::Stopped {
                break;
            }
            now += n.in_ms.unwrap();
            p.used(peer, now - 1);
            tick_run(&mut p, now, BUSY);
        }
        assert!(matches!(p.phase_of(&peer), Phase::Stopped { .. }));
        let a = p.network_change(now + 1, BUSY);
        assert!(a.is_empty());
        assert!(!matches!(p.phase_of(&peer), Phase::Stopped { .. }), "no longer stopped");
        assert_eq!(p.next_for(&peer, now + 1).unwrap().why, Why::PerPeerHour, "but the hourly cap still holds");
    }

    #[test]
    fn no_exchange_when_the_book_has_nothing_live_and_it_does_not_count() {
        let mut p = procs();
        let peer = PeerId::random();
        let c = conn();
        let a = p.relayed_up(peer, c, true, None, false, 0);
        assert!(matches!(a[..], [Action::Prepare { .. }]));
        assert_eq!(p.prepared(peer, None, 0), vec![Action::Start { peer, relayed: c }]);
        p.not_started(peer, Why::NoLiveAddrHere, 0);
        let n = p.next_for(&peer, 0).unwrap();
        assert_eq!(n.why, Why::NoLiveAddrHere);
        assert!(n.in_ms.unwrap() >= 12_000 && n.in_ms.unwrap() <= 18_000);
        let s = p.status(0);
        assert_eq!((s.peers[0].rounds_last_hour, s.counters.rounds_started), (0, 0));
        assert_eq!(s.counters.not_started.get("no_live_addr_here"), Some(&1));
        // DCUtR refused (its exchange still running): asked again a second later.
        let a = p.used(peer, 20_000);
        assert!(matches!(a[..], [Action::Prepare { .. }]), "{a:?}");
        p.prepared(peer, None, 20_000);
        p.not_started(peer, Why::ExchangeRunning, 20_000);
        assert_eq!(p.next_for(&peer, 20_000).unwrap().in_ms, Some(REFUSED_RETRY_MS));
        assert_eq!(tick_run(&mut p, 21_000, BUSY).len(), 1);
    }

    #[test]
    fn an_exchange_without_an_outcome_is_taken_as_failed_after_30_s() {
        let mut p = procs();
        let (peer, _) = arrived(&mut p, 0);
        assert!(p.tick(EXCHANGE_SAFETY_MS - 1, NO, OBS_DONE).is_empty());
        p.tick(EXCHANGE_SAFETY_MS, NO, OBS_DONE);
        assert_eq!(p.next_for(&peer, EXCHANGE_SAFETY_MS).unwrap().why, Why::Backoff);
        assert_eq!(p.counters().rounds_failed, 1);
    }

    #[test]
    fn going_idle_ends_every_procedure_and_nothing_runs_while_idle() {
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        p.used(peer, 0);
        p.outcome(peer, c, true, false, false, 3_000);
        p.set_idle(true, 4_000);
        assert!(p.is_idle());
        assert_eq!(p.next_for(&peer, 4_000).unwrap().why, Why::Idle);
        assert!(p.tick(100_000, BUSY, OBS_DONE).is_empty());
        assert!(p.relayed_up(peer, conn(), true, None, false, 100_000).is_empty(), "no round while idle");
        assert!(p.used(peer, 100_000).is_empty());
        // Woken: the next relayed connection's arrival is round 1.
        p.set_idle(false, 200_000);
        let a = p.relayed_up(peer, conn(), true, None, false, 200_000);
        assert!(matches!(a[..], [Action::Prepare { trigger: Trigger::Arrival, .. }]), "{a:?}");
    }

    /// One round failed at `fail` after a TCP close at `close` (by this node or the peer): the next round.
    fn after_close(os: Os, by_us: bool, close: u64, fail: u64, in_use: bool) -> Next {
        let mut p = Procedures::new(7, os, Extras::default());
        let (peer, c) = arrived(&mut p, 0);
        p.direct_up(peer, 0);
        p.outcome(peer, c, true, true, false, 0);
        p.used(peer, close);
        p.direct_down(peer, false, Some(by_us), true, close);
        p.outcome(peer, c, true, false, in_use, fail)
    }

    #[test]
    fn the_lockout_round_per_system() {
        // macOS: our own close locks the pair 30-32 s: one extra round at close + 33 s, when that comes
        // before the back-off (12-18 s after a failure at close + 25 s: 37-43 s)...
        let n = after_close(Os::MacOs, true, 100_000, 125_000, false);
        assert_eq!((n.why, n.in_ms), (Why::TcpLockout, Some(8_000)));
        // ...and not when the back-off comes first.
        assert_eq!(after_close(Os::MacOs, true, 100_000, 102_000, false).why, Why::Backoff);
        // Windows: 120 s measured, the owner's figure 125 s: close + 125 s, and not 1 ms later.
        let n = after_close(Os::Windows, true, 100_000, 214_000, false);
        assert_eq!((n.why, n.in_ms), (Why::TcpLockout, Some(11_000)));
        let n = after_close(Os::Windows, true, 100_000, 224_999, false);
        assert_eq!((n.why, n.in_ms), (Why::TcpLockout, Some(1)));
        assert_ne!(after_close(Os::Windows, true, 100_000, 225_000, false).why, Why::TcpLockout, "the lock is over at close + 125 s");
        assert_eq!(after_close(Os::Windows, true, 100_000, 125_000, false).why, Why::Backoff, "the back-off first");
        // Linux: no lock after our own close: no extra round...
        assert_eq!(after_close(Os::Linux, true, 100_000, 110_000, false).why, Why::Backoff);
        // ...unless the round met one ("in use"): failure + 66 s, before a later back-off.
        let mut p = Procedures::new(7, Os::Linux, Extras::default());
        let (peer, c) = arrived(&mut p, 0);
        let mut now = 0;
        for _ in 0..2 {
            now += 4_000;
            let n = p.outcome(peer, c, true, false, false, now);
            now += n.in_ms.unwrap();
            p.used(peer, now - 1);
            assert_eq!(tick_run(&mut p, now, BUSY).len(), 1);
        }
        // The 3rd failure: back-off 96-144 s; "in use" → + 66 s first.
        let n = p.outcome(peer, c, true, false, true, now + 1_000);
        assert_eq!((n.why, n.in_ms), (Why::TcpLockout, Some(66_000)));
        let backoff_due = p.peers[&peer].pending_backoff.unwrap();
        // The extra round fails too: the back-off it came before, no second extra round.
        let t = now + 1_000 + 66_000;
        p.used(peer, t - 1);
        assert_eq!(tick_run(&mut p, t, BUSY).len(), 1);
        let n2 = p.outcome(peer, c, true, false, true, t + 1_000);
        assert_eq!((n2.why, t + 1_000 + n2.in_ms.unwrap()), (Why::Backoff, backoff_due));
        assert_eq!(p.counters().extra_rounds, 1);
        // The peer closed first: this side is free, the peer's (unknown system) may not be: + 125 s.
        let n = after_close(Os::Linux, false, 100_000, 214_000, false);
        assert_eq!((n.why, n.in_ms), (Why::TcpLockout, Some(11_000)));
        let n = after_close(Os::MacOs, false, 100_000, 214_000, false);
        assert_eq!((n.why, n.in_ms), (Why::TcpLockout, Some(11_000)));
        // The figures (DECISIONS.md, M1; they replace P1's single t + 61 s).
        assert_eq!(lockout_after_own_close_ms(Os::MacOs), Some(33_000));
        assert_eq!(lockout_after_own_close_ms(Os::Windows), Some(125_000));
        assert_eq!(lockout_after_own_close_ms(Os::Linux), None);
        assert_eq!((lockout_after_refusal_ms(Os::MacOs), lockout_after_refusal_ms(Os::Linux), lockout_after_refusal_ms(Os::Windows)), (33_000, 66_000, 125_000));
        assert_eq!(PEER_CLOSED_LOCKOUT_MS, 125_000);
    }

    #[test]
    fn the_lockout_round_comes_once_per_close() {
        let mut p = Procedures::new(7, Os::MacOs, Extras::default());
        let (peer, c) = arrived(&mut p, 0);
        p.direct_up(peer, 0);
        p.outcome(peer, c, true, true, false, 0);
        p.direct_down(peer, false, Some(true), true, 100_000);
        // A round after the close failed at +25 s: the extra round at +33 s.
        let n = p.outcome(peer, c, true, false, false, 125_000);
        assert_eq!(n.why, Why::TcpLockout);
        let pending = p.peers[&peer].pending_backoff.unwrap();
        p.used(peer, 132_999);
        assert_eq!(tick_run(&mut p, 133_000, BUSY).len(), 1);
        // It failed: the back-off it came before, not another extra round.
        let n = p.outcome(peer, c, true, false, false, 134_000);
        assert_eq!((n.why, 134_000 + n.in_ms.unwrap()), (Why::Backoff, pending));
        let t = pending.max(133_000 + MIN_GAP_MS);
        p.used(peer, t - 1);
        assert_eq!(tick_run(&mut p, t, BUSY).len(), 1);
        assert_eq!(p.outcome(peer, c, true, false, false, t + 1_000).why, Why::Backoff, "once per close");
    }

    #[test]
    fn the_answering_side_says_the_peer_starts_and_extra_two_prompts_with_a_circuit() {
        let mut p = procs();
        let peer = PeerId::random();
        let c = conn();
        let circuit: Multiaddr = "/ip4/127.0.0.1/tcp/4001/p2p/12D3KooWHNQ9nMedT3ZaMjj4xX7Mf4dxmTZ3cAX3tnJfyERV9Bua/p2p-circuit".parse().unwrap();
        assert!(p.relayed_up(peer, c, false, Some(circuit.clone()), false, 0).is_empty(), "this side never starts");
        let n = p.outcome(peer, c, false, false, false, 3_000);
        assert_eq!((n.try_n, n.why, n.in_ms), (1, Why::PeerStarts, None));
        assert!(p.tick(1_000_000, BUSY, OBS_DONE).is_empty(), "extra 2 off: no circuit");
        // Extra 2 on: 2 min, 10 min, then every 30 min, ±20 %; ≤3 an hour; only in use.
        let mut p = Procedures::new(7, Os::MacOs, Extras { hold_relay_dial: false, retry_circuit: true });
        p.relayed_up(peer, c, false, Some(circuit.clone()), false, 0);
        let n = p.outcome(peer, c, false, false, false, 3_000);
        assert_eq!(n.why, Why::RetryCircuit);
        let w = n.in_ms.unwrap();
        assert!((96_000..=144_000).contains(&w), "{w}");
        assert!(p.tick(3_000 + w, NO, OBS_DONE).is_empty(), "not in use: no circuit");
        assert_eq!(p.tick(3_000 + w, BUSY, OBS_DONE), vec![Action::Circuit { peer, addr: circuit.clone() }]);
        // The new relayed connection comes: the old one is closed once nothing is in flight.
        let t = 3_000 + w + 500;
        let c2 = conn();
        p.relayed_up(peer, c2, false, Some(circuit.clone()), false, t);
        assert!(p.tick(t + 250, BUSY, OBS_DONE).is_empty(), "a request in flight: kept");
        assert_eq!(p.tick(t + 500, NO, OBS_DONE), vec![Action::CloseRelayed { peer, conn: c }]);
        // The peer's punch on the new one fails again: 10 min.
        let n = p.outcome(peer, c2, false, false, false, t + 2_000);
        assert!((480_000..=720_000).contains(&n.in_ms.unwrap()));
        assert_eq!(p.counters().circuits, 1);
        // A direct punch ends the prompts.
        let n = p.outcome(peer, c2, false, true, false, t + 3_000);
        assert_eq!(n.why, Why::Direct);
        assert!(p.tick(t + 10_000_000, BUSY, OBS_DONE).iter().all(|a| !matches!(a, Action::Circuit { .. })));
    }

    #[test]
    fn extra_two_is_capped_per_peer_and_node_wide() {
        let circuit: Multiaddr = "/ip4/127.0.0.1/tcp/4001/p2p/12D3KooWHNQ9nMedT3ZaMjj4xX7Mf4dxmTZ3cAX3tnJfyERV9Bua/p2p-circuit".parse().unwrap();
        let mut p = Procedures::new(7, Os::MacOs, Extras { hold_relay_dial: false, retry_circuit: true });
        let peer = PeerId::random();
        let mut c = conn();
        p.relayed_up(peer, c, false, Some(circuit.clone()), false, 0);
        let mut now = 0;
        let mut dialled = 0;
        for _ in 0..10 {
            now += 1_000;
            p.outcome(peer, c, false, false, false, now);
            // Force it due now (the waits are tested above).
            p.peers.get_mut(&peer).unwrap().circ_due = Some(now + CIRCUIT_QUIET_MS);
            now += CIRCUIT_QUIET_MS;
            for a in p.tick(now, BUSY, OBS_DONE) {
                if matches!(a, Action::Circuit { .. }) {
                    dialled += 1;
                    c = conn();
                    p.relayed_up(peer, c, false, Some(circuit.clone()), false, now);
                }
            }
        }
        assert_eq!(dialled, CIRCUITS_PER_PEER_HOUR);
        // Node-wide: 12 peers due at once: 10 a minute.
        let mut p = Procedures::new(7, Os::MacOs, Extras { hold_relay_dial: false, retry_circuit: true });
        for _ in 0..12 {
            let peer = PeerId::random();
            let c = conn();
            p.relayed_up(peer, c, false, Some(circuit.clone()), false, 0);
            p.outcome(peer, c, false, false, false, 0);
            p.peers.get_mut(&peer).unwrap().circ_due = Some(20_000);
        }
        let n = p.tick(20_000, BUSY, OBS_DONE).iter().filter(|a| matches!(a, Action::Circuit { .. })).count();
        assert_eq!(n, CIRCUITS_NODE_MINUTE);
    }

    #[test]
    fn a_new_relayed_connection_while_waiting_asks_for_a_round_and_resets_after_silence() {
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        p.used(peer, 0);
        p.outcome(peer, c, true, false, false, 3_000);
        // Within 10 s of the last exchange: nothing.
        assert!(p.relayed_up(peer, conn(), true, None, false, 5_000).is_empty());
        // Later, before the back-off: a round now, on the new connection.
        let nc = conn();
        let a = p.relayed_up(peer, nc, true, None, false, 11_000);
        assert_eq!(run(&mut p, a, 11_000), vec![(peer, nc)]);
        assert_eq!(p.outcome(peer, nc, true, false, false, 12_000).try_n, 2, "counted on");
        // After 10 min of silence the count starts again.
        let nc = conn();
        let a = p.relayed_up(peer, nc, true, None, false, 12_000 + SILENCE_RESET_MS);
        run(&mut p, a, 12_000 + SILENCE_RESET_MS);
        assert_eq!(p.outcome(peer, nc, true, false, false, 13_000 + SILENCE_RESET_MS).try_n, 1);
    }

    #[test]
    fn the_last_relayed_connection_closing_ends_the_procedure_and_keeps_the_caps() {
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        p.outcome(peer, c, true, false, false, 3_000);
        p.relayed_down(peer, c, 4_000);
        assert_eq!(p.next_for(&peer, 4_000).unwrap().why, Why::NoRelayedConnection);
        assert!(p.tick(1_000_000, BUSY, OBS_DONE).is_empty());
        assert_eq!(p.status(5_000).peers[0].rounds_last_hour, 1, "kept across idle");
    }

    #[test]
    fn the_peer_table_and_the_status_are_bounded() {
        let mut p = procs();
        for i in 0..(MAX_PEERS as u64 + 50) {
            let peer = PeerId::random();
            let c = conn();
            p.relayed_up(peer, c, false, None, false, i);
            p.relayed_down(peer, c, i);
        }
        assert!(p.peers.len() <= MAX_PEERS);
        let s = p.status(10_000);
        assert_eq!(s.peers.len(), MAX_STATUS_PEERS);
        let bytes = serde_json::to_vec(&s).unwrap().len();
        assert!(bytes < 12_000, "{bytes}");
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(v["limits"]["backoff_s"], serde_json::json!([15, 45, 120, 300, 600]));
        assert_eq!(v["limits"]["lockout_own_close_s"], serde_json::json!(33));
        assert!(v["peers"][0].get("try").is_some());
        let text = v.to_string();
        assert!(!text.contains("/ip4/") && !text.contains("/ip6/"), "no addresses in the block");
    }

    #[test]
    fn the_switch_follows_the_flags() {
        use crate::punch::PunchConfig;
        assert!(enabled(&PunchConfig::default()));
        assert!(!enabled(&PunchConfig { retry: false, ..PunchConfig::default() }));
        assert!(!enabled(&PunchConfig { address_book: false, ..PunchConfig::default() }), "C needs A");
        assert!(!enabled(&PunchConfig { legacy: true, ..PunchConfig::default() }));
    }

    // ── The owner's follow-up of 20 Dec: empty rounds (built by work item D's builder) ──

    /// One empty round with `peer` at `now`: begun (by a request), no exchange (nothing live).
    fn empty_round(p: &mut Procedures, peer: PeerId, now: u64) -> bool {
        let a = p.used(peer, now);
        let mut began = false;
        for act in a {
            if let Action::Prepare { .. } = act {
                for s in p.prepared(peer, None, now) {
                    if let Action::Start { .. } = s {
                        p.not_started(peer, Why::NoLiveAddrHere, now);
                        began = true;
                    }
                }
            }
        }
        began
    }

    /// A starting-side peer whose rounds are all empty, `n` of them; returns it and the time after.
    fn empty_rounds(p: &mut Procedures, n: u32) -> (PeerId, u64) {
        let peer = PeerId::random();
        let c = conn();
        let a = p.relayed_up(peer, c, true, None, false, 0);
        assert!(matches!(a[..], [Action::Prepare { .. }]));
        assert_eq!(p.prepared(peer, None, 0), vec![Action::Start { peer, relayed: c }]);
        p.not_started(peer, Why::NoLiveAddrHere, 0);
        let mut now = 0;
        for _ in 1..n {
            now += p.next_for(&peer, now).unwrap().in_ms.unwrap();
            assert!(empty_round(p, peer, now), "a due round begins on the request");
        }
        (peer, now)
    }

    // ── Work item E: the router kind's stop ──

    #[test]
    fn a_round_that_cannot_form_from_this_router_stops_the_peer_for_30_minutes_after_one_round() {
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        p.used(peer, 1_000);
        let n = p.outcome_full(peer, c, true, false, false, None, true, 5_000);
        assert_eq!((n.why, n.in_ms, n.try_n), (Why::RouterKind, Some(STOP_FOR_MS), 1), "one round, then stopped");
        assert_eq!(n.why.as_str(), "router_kind");
        let s = p.status(5_000);
        assert_eq!((s.peers[0].state.as_str(), s.peers[0].why.as_str()), ("stopped", "router_kind"));
        assert_eq!(s.counters.router_stopped, 1);
        // Requests and ticks begin nothing for 30 min.
        assert!(p.used(peer, 60_000).is_empty());
        assert!(tick_run(&mut p, 5_000 + STOP_FOR_MS - 1, BUSY).is_empty());
        // Then one round again (one round per peer per 30 min).
        assert_eq!(tick_run(&mut p, 5_000 + STOP_FOR_MS, BUSY).len(), 1);
        // Without the fact: the back-off, as before.
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        assert_eq!(p.outcome_full(peer, c, true, false, false, None, false, 5_000).why, Why::Backoff);
        // A success is a success, whatever the verdict.
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        assert_eq!(p.outcome_full(peer, c, true, true, false, None, true, 5_000).why, Why::Direct);
    }

    #[test]
    fn a_new_router_verdict_ends_the_routers_stop_the_failures_stop_and_the_empty_pause() {
        // The router's stop.
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        p.used(peer, 1_000);
        p.outcome_full(peer, c, true, false, false, None, true, 5_000);
        // (20 s on: the least gap of 10 s between two exchanges with a peer holds as always.)
        let a = p.router_verdict_changed(20_000, BUSY);
        assert_eq!(run(&mut p, a, 20_000).len(), 1, "a round at once (in use)");
        assert_eq!(p.status(20_000).counters.router_released, 1);
        // The 8-failures stop (the lead's provisional answer for the owner).
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        let mut now = 0;
        for round in 1..=8u32 {
            now += 4_000;
            let n = p.outcome(peer, c, true, false, false, now);
            if round == 8 {
                assert_eq!(n.why, Why::Stopped);
                break;
            }
            now += n.in_ms.unwrap();
            p.used(peer, now - 1);
            let a = p.tick(now, BUSY, OBS_DONE);
            run(&mut p, a, now);
        }
        assert!(matches!(p.phase_of(&peer), Phase::Stopped { .. }));
        p.router_verdict_changed(now + 1, BUSY);
        assert!(!matches!(p.phase_of(&peer), Phase::Stopped { .. }), "no longer stopped");
        assert_ne!(p.next_for(&peer, now + 1).unwrap().why, Why::Stopped);
        // The empty pause (DECISIONS: a new router verdict ends it).
        let mut p = procs();
        let (peer, now) = empty_rounds(&mut p, 6);
        assert_eq!(p.next_for(&peer, now).unwrap().why, Why::EmptyRounds);
        let a = p.router_verdict_changed(now + 1, BUSY);
        assert!(matches!(a[..], [Action::Prepare { .. }]), "{a:?}");
        assert!(!p.has_empty_pauses());
        // Nothing stopped: nothing happens.
        let mut p = procs();
        arrived(&mut p, 0);
        assert!(p.router_verdict_changed(1, BUSY).is_empty());
    }

    #[test]
    fn a_network_change_ends_the_routers_stop() {
        let mut p = procs();
        let (peer, c) = arrived(&mut p, 0);
        p.used(peer, 1_000);
        p.outcome_full(peer, c, true, false, false, None, true, 5_000);
        let a = p.network_change(20_000, BUSY);
        assert_eq!(run(&mut p, a, 20_000).len(), 1);
        assert_ne!(p.next_for(&peer, 20_000).unwrap().why, Why::RouterKind);
    }

    #[test]
    fn six_empty_rounds_in_a_row_pause_the_peer_for_30_minutes_and_five_do_not() {
        let mut p = procs();
        let (peer, now) = empty_rounds(&mut p, 5);
        let n = p.next_for(&peer, now).unwrap();
        assert_eq!(n.why, Why::NoLiveAddrHere, "5: not paused");
        assert!(!p.has_empty_pauses());
        let mut p = procs();
        let (peer, now) = empty_rounds(&mut p, 6);
        let n = p.next_for(&peer, now).unwrap();
        assert_eq!((n.why, n.in_ms), (Why::EmptyRounds, Some(STOP_FOR_MS)), "6: paused 30 min");
        assert_eq!(n.why.as_str(), "empty_rounds");
        assert!(p.has_empty_pauses());
        let s = p.status(now);
        assert_eq!((s.peers[0].state.as_str(), s.peers[0].why.as_str()), ("paused", "empty_rounds"));
        assert_eq!((s.counters.empty_paused, s.counters.rounds_started, s.peers[0].rounds_last_hour), (1, 0, 0), "empty rounds still count for no cap");
        assert_eq!(s.limits.pause_after_empty, PAUSE_AFTER_EMPTY);
        // Paused: a request begins nothing until the 30 min are over.
        assert!(p.used(peer, now + 60_000).is_empty());
        assert!(p.tick(now + STOP_FOR_MS - 1, BUSY, OBS_DONE).is_empty());
        // Then a round again; still empty: the count was not cleared by the time, so it pauses at once.
        let a = p.tick(now + STOP_FOR_MS, BUSY, OBS_DONE);
        assert!(matches!(a[..], [Action::Prepare { .. }]), "{a:?}");
        p.prepared(peer, None, now + STOP_FOR_MS);
        p.not_started(peer, Why::NoLiveAddrHere, now + STOP_FOR_MS);
        assert_eq!(p.next_for(&peer, now + STOP_FOR_MS).unwrap().why, Why::EmptyRounds);
    }

    #[test]
    fn a_round_that_starts_an_exchange_clears_the_count() {
        let mut p = procs();
        let (peer, mut now) = empty_rounds(&mut p, 5);
        now += p.next_for(&peer, now).unwrap().in_ms.unwrap();
        let a = p.used(peer, now);
        let started = run(&mut p, a, now);
        assert_eq!(started.len(), 1, "this round starts an exchange");
        let n = p.outcome(peer, started[0].1, true, false, false, now + 1_000);
        assert_eq!(n.why, Why::Backoff);
        now += 1_000;
        // Five more empty rounds: still no pause (the count began again).
        for _ in 0..5 {
            now += p.next_for(&peer, now).unwrap().in_ms.unwrap();
            assert!(empty_round(&mut p, peer, now));
        }
        assert_eq!(p.next_for(&peer, now).unwrap().why, Why::NoLiveAddrHere);
        assert!(!p.has_empty_pauses());
    }

    #[test]
    fn a_live_address_ends_every_empty_pause_at_once_and_clears_every_count() {
        let mut p = procs();
        let (a_peer, t_a) = empty_rounds(&mut p, 6);
        let (b_peer, t_b) = empty_rounds(&mut p, 6);
        let (c_peer, t_c) = empty_rounds(&mut p, 4);
        let now = t_a.max(t_b).max(t_c) + 1_000;
        assert_eq!(p.next_for(&a_peer, now).unwrap().why, Why::EmptyRounds);
        let actions = p.release_empty_pauses(now, BUSY);
        let started = run(&mut p, actions, now);
        let peers: Vec<PeerId> = started.iter().map(|(p, _)| *p).collect();
        assert!(peers.contains(&a_peer) && peers.contains(&b_peer) && !peers.contains(&c_peer), "{peers:?}");
        assert!(!p.has_empty_pauses());
        assert_eq!(p.status(now).counters.empty_released, 2);
        // c's count was cleared too: six more empty rounds are needed to pause it.
        let mut t = now;
        for _ in 0..5 {
            t += p.next_for(&c_peer, t).unwrap().in_ms.unwrap();
            assert!(empty_round(&mut p, c_peer, t));
        }
        assert_eq!(p.next_for(&c_peer, t).unwrap().why, Why::NoLiveAddrHere);
        // A paused peer not in use goes when it is used next.
        let mut p = procs();
        let (peer, now) = empty_rounds(&mut p, 6);
        assert!(p.release_empty_pauses(now + 400_000, NO).is_empty(), "not in use: nothing at once");
        assert_eq!(p.next_for(&peer, now + 400_000).unwrap().why, Why::WaitingForUse);
        assert!(matches!(p.used(peer, now + 401_000)[..], [Action::Prepare { .. }]));
    }

    #[test]
    fn a_network_change_ends_an_empty_pause_and_clears_the_count() {
        let mut p = procs();
        let (peer, now) = empty_rounds(&mut p, 6);
        let a = p.network_change(now + 1_000, BUSY);
        let started = run(&mut p, a, now + 1_000);
        assert_eq!(started.iter().map(|(x, _)| *x).collect::<Vec<_>>(), vec![peer], "round 1 again at once");
        assert!(!p.has_empty_pauses());
        assert_eq!(p.status(now + 1_000).counters.empty_released, 1);
        // The pause is per peer, and a peer's failures' stop is not ended by a live address.
        let mut p = procs();
        let (paused, now) = empty_rounds(&mut p, 6);
        let (other, t) = empty_rounds(&mut p, 2);
        assert_eq!(p.next_for(&other, t).unwrap().why, Why::NoLiveAddrHere, "another peer is not paused");
        assert_eq!(p.next_for(&paused, now).unwrap().why, Why::EmptyRounds);
    }

    #[test]
    fn releasing_many_paused_peers_keeps_every_limit() {
        use crate::observe_dial::{Decision, ObserveDials, Situation, Trigger as ObsTrigger};
        let mut p = procs();
        let peers: Vec<PeerId> = (0..60).map(|_| empty_rounds(&mut p, 6).0).collect();
        assert!(p.has_empty_pauses());
        let boot = PeerId::random();
        let situation = Situation { idle: false, listening_quic_v4: true, confirmed_quic_v4: None, target: Some((boot, "/ip4/192.0.2.1/udp/4001/quic-v1".parse().unwrap())) };
        let mut obs = ObserveDials::new();
        let mut b_dials: Vec<u64> = Vec::new();
        let mut starts: Vec<(PeerId, u64)> = Vec::new();
        let release_at = 1_400_000;
        // The event loop's part, with B: every round asks for a fresh address (a dial that fails at once),
        // then starts its exchange, which fails a second later.
        let drive = |p: &mut Procedures, actions: Vec<Action>, now: u64, obs: &mut ObserveDials, b: &mut Vec<u64>, st: &mut Vec<(PeerId, u64)>| {
            let mut queue: VecDeque<Action> = actions.into();
            while let Some(a) = queue.pop_front() {
                match a {
                    Action::Prepare { peer, .. } => {
                        if let Decision::Dial { target, .. } = obs.decide(ObsTrigger::Procedure, Some(peer), &situation, now) {
                            let c = conn();
                            obs.started(c, ObsTrigger::Procedure, Some(peer), target, now);
                            obs.failed(c);
                            b.push(now);
                        }
                        queue.extend(p.prepared(peer, None, now));
                    }
                    Action::Start { peer, relayed } => {
                        p.started(peer, relayed, now);
                        st.push((peer, now));
                    }
                    _ => {}
                }
            }
        };
        let first = p.release_empty_pauses(release_at, BUSY);
        drive(&mut p, first, release_at, &mut obs, &mut b_dials, &mut starts);
        let mut exchanging: Vec<(PeerId, u64)> = starts.clone();
        let mut now = release_at;
        while now < release_at + 600_000 {
            now += 250;
            // Exchanges end (failed) a second after they began.
            let (done, left): (Vec<_>, Vec<_>) = exchanging.drain(..).partition(|(_, t)| now >= t + 1_000);
            exchanging = left;
            for (peer, _) in done {
                if let Phase::Exchanging { relayed, .. } = p.phase_of(&peer) {
                    p.outcome(peer, relayed, true, false, false, now);
                }
            }
            let a = p.tick(now, BUSY, OBS_DONE);
            let before = starts.len();
            drive(&mut p, a, now, &mut obs, &mut b_dials, &mut starts);
            exchanging.extend(starts[before..].iter().cloned());
        }
        assert!(starts.len() >= 60, "every released peer had a round: {}", starts.len());
        for peer in &peers {
            assert!(starts.iter().any(|(p, _)| p == peer), "a released peer never went");
        }
        let in_minute = |v: &[u64], t: u64| v.iter().filter(|x| **x >= t && **x < t + 60_000).count();
        let times: Vec<u64> = starts.iter().map(|(_, t)| *t).collect();
        for &t in &times {
            assert!(in_minute(&times, t) <= NODE_MINUTE, "more than {NODE_MINUTE} rounds a minute node-wide");
        }
        for peer in &peers {
            let mine: Vec<u64> = starts.iter().filter(|(p, _)| p == peer).map(|(_, t)| *t).collect();
            assert!(mine.windows(2).all(|w| w[1] - w[0] >= MIN_GAP_MS), "rounds with one peer less than 10 s apart: {mine:?}");
        }
        assert!(!b_dials.is_empty());
        for &t in &b_dials {
            assert!(in_minute(&b_dials, t) <= crate::observe_dial::PER_MINUTE, "B made more than its limit of dials a minute");
        }
    }

    #[test]
    fn the_ledgers_known_lock_end_comes_before_the_peer_closed_estimate_on_every_system() {
        // Correction of 20 Dec 2026 (router test rt-k5-k1, trial 3): the peer closed the direct TCP
        // connection; a round 9 s later failed "in use" and the ledger knew the lock ended at +58 s, yet
        // the round was put at close + 125 s. Now: the ledger's end + 1 s, on every system's figures.
        for os in [Os::MacOs, Os::Linux, Os::Windows] {
            for by_us in [false, true] {
                let mut p = Procedures::new(7, os, Extras::default());
                let (peer, c) = arrived(&mut p, 0);
                p.direct_up(peer, 0);
                p.outcome(peer, c, true, true, false, 0);
                p.used(peer, 100_000);
                p.direct_down(peer, false, Some(by_us), true, 100_000);
                // The ledger's lock ends 6 s after the failure (before the 12-18 s back-off).
                let n = p.outcome_with_lock(peer, c, true, false, true, Some(115_000), 109_000);
                assert_eq!((n.why, n.in_ms), (Why::TcpLockout, Some(7_000)), "{os:?} closed by us {by_us}: lock end + 1 s");
            }
        }
    }

    #[test]
    fn after_this_nodes_own_close_a_refused_round_is_put_at_the_ledgers_lock_end_plus_1_s_on_every_system() {
        // 22 Dec 2026 (router test lkn-k5-k1, after-2 trial 4): on Linux the TCP guard explained the
        // refusal as this node's own close but gave no lock end, so the round went to the back-off.
        // Now the ledger's end (close + 33 s macOS, + 66 s Linux once the system refused, + 125 s
        // Windows) reaches the round: lock end + 1 s. The refusal comes 10 s before that end.
        use crate::tcp_guard::{Ledger, LockWhy};
        let remote: std::net::SocketAddr = "203.0.113.7:4406".parse().unwrap();
        for (os, fig) in [(Os::MacOs, 33_000), (Os::Linux, 66_000), (Os::Windows, 125_000)] {
            let mut l = Ledger::new(os);
            l.listen_added(libp2p::core::transport::ListenerId::next(), &"/ip4/0.0.0.0/tcp/4100".parse().unwrap());
            let key = (4100, remote);
            let close = 100_000;
            let mut p = Procedures::new(7, os, Extras::default());
            let (peer, c) = arrived(&mut p, 0);
            p.direct_up(peer, 0);
            p.outcome(peer, c, true, true, false, 0);
            // The direct TCP connection: this node's FIN first.
            let id = l.stream_opened(key, 0);
            l.stream_shutdown(id, close);
            l.stream_eof(id, close);
            l.stream_closed(id, close);
            p.used(peer, close);
            p.direct_down(peer, false, Some(true), true, close);
            let fail = close + fig - 10_000;
            let _ = l.explain_refusal(key, fail);
            let lock = l.view(remote, fail).lock;
            assert_eq!(lock, Some((close + fig, LockWhy::ClosedHere)), "{os:?}: the ledger knows the end");
            let n = p.outcome_with_lock(peer, c, true, false, true, lock.map(|(t, _)| t), fail);
            assert_eq!((n.why, n.in_ms), (Why::TcpLockout, Some(11_000)), "{os:?}: lock end + 1 s");
        }
    }

    /// A starting-side peer whose round failed "in use" at `fail` with the ledger's lock end `lock`.
    fn locked_round(os: Os, fail: u64, lock: u64) -> (Procedures, PeerId, ConnectionId, Next) {
        let mut p = Procedures::new(7, os, Extras::default());
        let (peer, c) = arrived(&mut p, 0);
        let mut now = 1_000;
        for _ in 0..2 {
            let n = p.outcome(peer, c, true, false, false, now);
            now += n.in_ms.unwrap();
            p.used(peer, now - 1);
            assert_eq!(tick_run(&mut p, now, BUSY).len(), 1);
            now += 1_000;
        }
        let fail = now.max(fail);
        let n = p.outcome_with_lock(peer, c, true, false, true, Some(fail + lock), fail);
        (p, peer, c, n)
    }

    #[test]
    fn an_extra_round_that_meets_the_lock_again_gets_one_more_at_its_new_end_and_then_the_back_off() {
        // Correction of 20 Dec 2026 (router test rt-k5-k1, trial 1): the extra round itself was refused
        // "in use" with a known lock end, and the whole back-off (123-138 s) followed.
        for os in [Os::MacOs, Os::Linux, Os::Windows] {
            let (mut p, peer, c, n) = locked_round(os, 0, 20_000);
            assert_eq!((n.why, n.in_ms), (Why::TcpLockout, Some(21_000)), "{os:?}");
            let backoff_due = p.peers[&peer].pending_backoff.unwrap();
            // The extra round runs at lock end + 1 s and meets the lock again (a new end 15 s on).
            let extra_at = p_extra_at(&p, &peer);
            p.used(peer, extra_at - 1);
            assert_eq!(tick_run(&mut p, extra_at, BUSY).len(), 1, "{os:?}: the extra round goes out");
            let n2 = p.outcome_with_lock(peer, c, true, false, true, Some(extra_at + 2_000 + 15_000), extra_at + 2_000);
            assert_eq!((n2.why, n2.in_ms), (Why::TcpLockout, Some(16_000)), "{os:?}: one more at the new end + 1 s");
            assert_eq!(p.peers[&peer].pending_backoff, Some(backoff_due), "the back-off it came before is kept");
            // The limit: a third meeting of the lock goes to that back-off.
            let extra2 = p_extra_at(&p, &peer);
            p.used(peer, extra2 - 1);
            assert_eq!(tick_run(&mut p, extra2, BUSY).len(), 1);
            let n3 = p.outcome_with_lock(peer, c, true, false, true, Some(extra2 + 2_000 + 15_000), extra2 + 2_000);
            assert_eq!((n3.why, extra2 + 2_000 + n3.in_ms.unwrap()), (Why::Backoff, backoff_due), "{os:?}: at most {MAX_LOCK_ROUNDS} lockout rounds per lock");
        }
    }

    /// When the peer's next round is due (it is waiting).
    fn p_extra_at(p: &Procedures, peer: &PeerId) -> u64 {
        match p.peers[peer].phase {
            Phase::Waiting { due: Some(d), .. } => d,
            ph => panic!("not waiting: {ph:?}"),
        }
    }

    #[test]
    fn a_round_that_meets_no_lock_ends_the_lock_count() {
        let (mut p, peer, c, n) = locked_round(Os::MacOs, 0, 20_000);
        assert_eq!(n.why, Why::TcpLockout);
        let at = p_extra_at(&p, &peer);
        p.used(peer, at - 1);
        tick_run(&mut p, at, BUSY);
        // The extra round fails, not "in use": the count is cleared.
        p.outcome_with_lock(peer, c, true, false, false, None, at + 2_000);
        assert_eq!(p.peers[&peer].lock_rounds, 0);
    }

    #[test]
    fn the_tcp_guards_lock_end_brings_the_extra_round_forward() {
        // Work item D: an "in use" failure whose pair the ledger expects free 20 s later: the extra round
        // 1 s after that, not this system's whole figure (33 s on macOS) from the failure.
        let third_round = |lock: Option<u64>| {
            let mut p = procs();
            let (peer, c) = arrived(&mut p, 0);
            let mut now = 1_000;
            for _ in 0..2 {
                let n = p.outcome(peer, c, true, false, false, now);
                now += n.in_ms.unwrap();
                p.used(peer, now - 1);
                assert_eq!(tick_run(&mut p, now, BUSY).len(), 1);
                now += 1_000;
            }
            // The back-off after this third failure is 2 min ± 20 %: the lockout round comes first.
            p.outcome_with_lock(peer, c, true, false, true, lock.map(|l| now + l), now)
        };
        let n = third_round(Some(20_000));
        assert_eq!((n.why, n.in_ms), (Why::TcpLockout, Some(21_000)));
        let n = third_round(None);
        assert_eq!((n.why, n.in_ms), (Why::TcpLockout, Some(33_000)), "without the ledger, as before");
        let n = third_round(Some(0));
        assert_eq!(n.in_ms, Some(33_000), "a lock already over: as before too");
    }
}
