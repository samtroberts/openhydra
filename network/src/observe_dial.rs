// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! A fresh outside QUIC address before a hole punch: the observation dial (hole-punch plan, work
//! item B, phase 1, 20 Dec 2026).
//!
//! Behind a router that gives each TCP connection its own outside port, only QUIC on IPv4 can be
//! punched, and only when both sides offer a QUIC v4 address that is live at that moment. A node has
//! one only while a QUIC connection it made from its LISTENING UDP socket to a public node is open (or
//! shortly after). So when a punch is about to happen, the node makes a short QUIC v4 connection from
//! its listening socket to a bootstrap it is connected to; identify on that connection reports the
//! outside address, which goes into the verified address book ([`crate::own_addrs`]) as an
//! observation by a bootstrap on an open listening-socket connection (class 1 there), and the
//! connection closes [`CLOSE_AFTER_EXCHANGE_MS`] after that answer, or as soon as the punch it was
//! made for ends, whichever is first (owner's decision 8 as revised after the load run, 20 Dec 2026:
//! it was 8 s after the answer; at 4,500 users per bootstrap that kept the bootstrap over its soft
//! connection limit, 2 s kept it under).
//!
//! The rules (owner's decisions, 20 Dec 2026):
//! - **Skip rule:** no dial ONLY while the book holds a live, CONFIRMED QUIC v4 address (seen from the
//!   listening socket, its connection still open, reported by a bootstrap or by two or more peers that
//!   agree: [`crate::own_addrs::OwnAddrBook::confirmed_live_quic_v4`]).
//! - **Limits:** at most [`PER_MINUTE`] dials in any 60 s and [`PER_HOUR`] in any hour, per node.
//!   When a limit is reached no dial is made: the punch goes ahead at once with the addresses the book
//!   already has, and the reason (`limited`, `per_minute` / `per_hour`, with when the next dial is
//!   allowed) is in the status and on that punch's outcome line.
//! - A refused or dropped dial is never read as "QUIC is blocked", and never changes how a bootstrap
//!   is judged (the event loop keeps these connections out of the home-bootstrap rules).
//! - No standing QUIC link (decision 7): every dial is closed, whatever else happens on it.
//!
//! Pure bookkeeping: no I/O, every method takes the time (ms on the address book's clock,
//! [`crate::punch::Clock::now_mono_ms`]) from its caller; the event loop makes the dials and closes.
//! Bounded: one dial at a time, [`MAX_RECENT`] entries in the status, [`MAX_PEER_NOTES`] peers' notes.

use std::collections::{HashMap, VecDeque};

use libp2p::swarm::ConnectionId;
use libp2p::{Multiaddr, PeerId};
use serde::{Deserialize, Serialize};

/// The dial closes this long after the address exchange (identify's answer) on it, or when the punch
/// it serves ends if that is sooner (owner's decision 8, revised after the load run: was 8 s).
pub const CLOSE_AFTER_EXCHANGE_MS: u64 = 2_000;
/// ... and at the latest this long after it came up, if identify never answers on it.
pub const MAX_UP_MS: u64 = 15_000;
/// The handshake must finish within this (the patched swarm's per-attempt timeout).
pub const HANDSHAKE_TIMEOUT_MS: u64 = 1_500;
/// At most this many dials in any 60 seconds, per node (owner, 20 Dec 2026).
pub const PER_MINUTE: usize = 4;
/// At most this many dials in any hour, per node (owner, 20 Dec 2026).
pub const PER_HOUR: usize = 24;
const MINUTE_MS: u64 = 60_000;
const HOUR_MS: u64 = 3_600_000;
/// Decisions kept for the status, newest first.
pub const MAX_RECENT: usize = 8;
/// The last decision about this many punch partners is kept, for their outcome lines.
pub const MAX_PEER_NOTES: usize = 64;

/// What asked for a fresh address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Trigger {
    /// This node is about to dial a peer through a relay (the chat side; the first such dial after
    /// waking from the on-demand idle is one too).
    RelayedDial,
    /// A peer reached this node through a relay (the sharing side, which starts the exchange).
    RelayedInbound,
    /// Work item C's procedure, before a round.
    Procedure,
}

/// What was decided.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decided {
    Dialled,
    Skipped,
    Limited,
}

impl Decided {
    pub fn as_str(self) -> &'static str {
        match self {
            Decided::Dialled => "dialled",
            Decided::Skipped => "skipped",
            Decided::Limited => "limited",
        }
    }
}

/// Why. Serialised as snake-case strings; an interface (the list only grows).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Why {
    /// Dialled: the book held no confirmed live QUIC v4 address.
    NoConfirmedQuicV4,
    /// Skipped (the skip rule): the book holds a confirmed live QUIC v4 address.
    ConfirmedQuicV4Held,
    /// Skipped: a dial is already under way; its answer serves this punch too.
    InFlight,
    /// Skipped: this node does not listen on IPv4 QUIC (a dial would leave from another socket, and
    /// what it saw would be of no use to a punch).
    NoIpv4QuicListener,
    /// Skipped: no bootstrap this node is connected to has told it a QUIC v4 address.
    NoBootstrapQuicV4,
    /// Skipped: the node is idle (no dials while idle).
    Idle,
    /// Skipped: the swarm did not start the dial.
    DialNotStarted,
    /// Limited: [`PER_MINUTE`] dials in the last 60 s.
    PerMinute,
    /// Limited: [`PER_HOUR`] dials in the last hour.
    PerHour,
    /// Work item E: a companion dial beside this punch's dial, to a second bootstrap, so two servers
    /// see the listening UDP socket at once ([`crate::router_kind`]).
    RouterCompanion,
}

impl Why {
    pub fn as_str(self) -> &'static str {
        match self {
            Why::NoConfirmedQuicV4 => "no_confirmed_quic_v4",
            Why::ConfirmedQuicV4Held => "confirmed_quic_v4_held",
            Why::InFlight => "in_flight",
            Why::NoIpv4QuicListener => "no_ipv4_quic_listener",
            Why::NoBootstrapQuicV4 => "no_bootstrap_quic_v4",
            Why::Idle => "idle",
            Why::DialNotStarted => "dial_not_started",
            Why::PerMinute => "per_minute",
            Why::PerHour => "per_hour",
            Why::RouterCompanion => "router_companion",
        }
    }
}

/// What became of a dial that was made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Progress {
    /// Dialled, no connection yet.
    Dialling,
    /// Connected, identify not answered yet.
    Up,
    /// Identify answered: the address is in the book; the connection is open.
    Observed,
    /// Closed by this node, [`CLOSE_AFTER_EXCHANGE_MS`] after the answer (or going idle).
    Closed,
    /// Closed by the other side after the answer (a bootstrap over its soft limit sheds new
    /// connections after 5 s): the address was had.
    Shed,
    /// Closed by the other side before the answer (a full bootstrap closes it at once).
    Refused,
    /// Closed by this node with no answer after [`MAX_UP_MS`].
    NoAnswer,
    /// The handshake failed or timed out (UDP dropped somewhere, a firewall's rate limit, …). Not
    /// read as "QUIC is blocked".
    Failed,
}

impl Progress {
    pub fn as_str(self) -> &'static str {
        match self {
            Progress::Dialling => "dialling",
            Progress::Up => "up",
            Progress::Observed => "observed",
            Progress::Closed => "closed",
            Progress::Shed => "shed",
            Progress::Refused => "refused",
            Progress::NoAnswer => "no_answer",
            Progress::Failed => "failed",
        }
    }

    /// Whether the dial is over.
    pub fn ended(self) -> bool {
        !matches!(self, Progress::Dialling | Progress::Up | Progress::Observed)
    }
}

/// What the node knows when a fresh address is asked for (read from the address book and the event
/// loop by the caller).
#[derive(Debug, Clone, Default)]
pub struct Situation {
    pub idle: bool,
    /// This node listens on IPv4 QUIC (one port): [`crate::own_addrs::OwnAddrBook::listening_port`].
    pub listening_quic_v4: bool,
    /// The skip rule's address: [`crate::own_addrs::OwnAddrBook::confirmed_live_quic_v4`].
    pub confirmed_quic_v4: Option<Multiaddr>,
    /// The bootstrap to dial and its QUIC v4 address ([`pick_target`]).
    pub target: Option<(PeerId, Multiaddr)>,
}

/// The answer to "a fresh address, please".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// Make this dial now, then report it with [`ObserveDials::started`] (or
    /// [`ObserveDials::not_started`] if the swarm refused it).
    Dial { target: PeerId, addr: Multiaddr },
    /// No dial; recorded already. With [`Why::InFlight`], `conn` is the dial under way.
    NoDial { decided: Decided, why: Why, conn: Option<ConnectionId> },
}

/// What [`crate::event_loop`]'s `want_fresh_quic` did (work item C's answer before a round).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Asked {
    /// A dial went out as this connection: wait (at most C's deadline) for
    /// [`ObserveDials::progress`] to say `Observed`; `None` there means it ended (failed or closed).
    Dialling(ConnectionId),
    /// No dial. With [`Why::InFlight`], `conn` is the dial under way (wait for it as above); with any
    /// other reason the punch goes ahead at once with the addresses the book has.
    NoDial { decided: Decided, why: Why, conn: Option<ConnectionId> },
}

/// One decision, as the status shows it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FreshQuicEntry {
    /// Seconds since it was decided.
    pub age_s: u32,
    pub trigger: Trigger,
    /// The punch partner it was for (none: asked without one).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peer_id: Option<String>,
    pub result: Decided,
    pub why: Why,
    /// The bootstrap dialled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// What became of the dial (dialled only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<Progress>,
    /// From the dial to identify's answer (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_after_ms: Option<u64>,
    /// How long the connection was open (ms), once closed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_ms: Option<u64>,
    /// Limited only: seconds until a dial is allowed again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_allowed_in_s: Option<u32>,
}

/// Counters since the node started.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FreshQuicCounters {
    pub dialled: u64,
    pub skipped: u64,
    pub limited: u64,
    pub observed: u64,
    pub failed: u64,
    pub refused: u64,
    pub shed: u64,
    pub no_answer: u64,
    /// Work item E's companion dials (counted in `dialled` and in the limits too).
    #[serde(default)]
    pub companions: u64,
}

/// The limits in force.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FreshQuicLimits {
    pub per_minute: u32,
    pub per_hour: u32,
}

/// The `fresh_quic` part of the status's `punch` block (absent with the switch off).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FreshQuicStatus {
    pub limits: FreshQuicLimits,
    /// Dials made in the last 60 s and the last hour.
    pub last_minute: u32,
    pub last_hour: u32,
    /// Whether a dial's connection is open now.
    pub open: bool,
    /// Whether the skip rule holds now (a confirmed live QUIC v4 address in the book).
    pub held: bool,
    /// The latest decisions, newest first (at most [`MAX_RECENT`]).
    pub recent: Vec<FreshQuicEntry>,
    pub counters: FreshQuicCounters,
}

#[derive(Debug, Clone)]
struct Dial {
    entry: u64,
    started_ms: u64,
    up_ms: Option<u64>,
    observed_ms: Option<u64>,
    close_at: Option<u64>,
    /// This node is closing it.
    closing: bool,
    /// The punch partners whose punch it serves (the one it was made for, and any asked while it
    /// was under way); when all their punches have ended it closes at once.
    serves: Vec<PeerId>,
    /// Work item E's companion of another dial (nothing waits for it; it never serves an ask).
    companion: bool,
}

#[derive(Debug, Clone)]
struct Entry {
    id: u64,
    at_ms: u64,
    trigger: Trigger,
    peer: Option<PeerId>,
    decided: Decided,
    why: Why,
    target: Option<PeerId>,
    progress: Option<Progress>,
    observed_after_ms: Option<u64>,
    open_ms: Option<u64>,
    next_allowed_ms: Option<u64>,
}

/// The observation dials of one node.
#[derive(Debug, Default)]
pub struct ObserveDials {
    /// When each dial of the last hour was made (oldest first).
    starts: VecDeque<u64>,
    dials: HashMap<ConnectionId, Dial>,
    recent: VecDeque<Entry>,
    next_entry: u64,
    counters: FreshQuicCounters,
    /// The last decision about each punch partner (newest last), for its outcome line.
    peer_notes: VecDeque<(PeerId, Decided, Why)>,
}

impl ObserveDials {
    pub fn new() -> ObserveDials {
        ObserveDials::default()
    }

    fn prune(&mut self, now: u64) {
        while self.starts.front().is_some_and(|t| now.saturating_sub(*t) >= HOUR_MS) {
            self.starts.pop_front();
        }
    }

    fn in_last(&self, window: u64, now: u64) -> usize {
        self.starts.iter().filter(|t| now.saturating_sub(**t) < window).count()
    }

    /// Whether a limit is reached now, and when a dial is allowed again (ms on the same clock).
    fn limited(&mut self, now: u64) -> Option<(Why, u64)> {
        self.prune(now);
        let minute: Vec<u64> = self.starts.iter().copied().filter(|t| now.saturating_sub(*t) < MINUTE_MS).collect();
        if minute.len() >= PER_MINUTE {
            // Allowed again when the oldest of the last PER_MINUTE leaves the window.
            return Some((Why::PerMinute, minute[minute.len() - PER_MINUTE] + MINUTE_MS));
        }
        if self.starts.len() >= PER_HOUR {
            let at = self.starts[self.starts.len() - PER_HOUR] + HOUR_MS;
            return Some((Why::PerHour, at));
        }
        None
    }

    /// The dial under way (not yet answered, not ended), if any.
    fn in_flight(&self) -> Option<ConnectionId> {
        let mine = || self.dials.iter().filter(|(_, d)| !d.companion);
        mine().filter(|(_, d)| d.observed_ms.is_none()).map(|(c, _)| *c).next().or_else(|| mine().map(|(c, _)| *c).next())
    }

    fn record(&mut self, now: u64, trigger: Trigger, peer: Option<PeerId>, decided: Decided, why: Why, target: Option<PeerId>, next_allowed_ms: Option<u64>) -> u64 {
        let id = self.next_entry;
        self.next_entry += 1;
        match decided {
            Decided::Dialled => self.counters.dialled += 1,
            Decided::Skipped => self.counters.skipped += 1,
            Decided::Limited => self.counters.limited += 1,
        }
        let progress = (decided == Decided::Dialled).then_some(Progress::Dialling);
        self.recent.push_front(Entry { id, at_ms: now, trigger, peer, decided, why, target, progress, observed_after_ms: None, open_ms: None, next_allowed_ms });
        self.recent.truncate(MAX_RECENT);
        if let Some(p) = peer {
            self.peer_notes.retain(|(q, ..)| *q != p);
            self.peer_notes.push_back((p, decided, why));
            while self.peer_notes.len() > MAX_PEER_NOTES {
                self.peer_notes.pop_front();
            }
        }
        id
    }

    /// A fresh QUIC v4 address is wanted (for the punch with `peer`, if known). Decides, in this
    /// order: no dials while idle; the skip rule; a listener on IPv4 QUIC is needed; one dial at a
    /// time; the limits; a bootstrap to dial. Every answer but [`Decision::Dial`] is recorded here.
    pub fn decide(&mut self, trigger: Trigger, peer: Option<PeerId>, s: &Situation, now: u64) -> Decision {
        let no = |me: &mut ObserveDials, decided: Decided, why: Why, next: Option<u64>| {
            me.record(now, trigger, peer, decided, why, None, next);
            Decision::NoDial { decided, why, conn: None }
        };
        if s.idle {
            return no(self, Decided::Skipped, Why::Idle, None);
        }
        if s.confirmed_quic_v4.is_some() {
            return no(self, Decided::Skipped, Why::ConfirmedQuicV4Held, None);
        }
        if !s.listening_quic_v4 {
            return no(self, Decided::Skipped, Why::NoIpv4QuicListener, None);
        }
        if let Some(conn) = self.in_flight() {
            if let (Some(p), Some(d)) = (peer, self.dials.get_mut(&conn)) {
                if !d.serves.contains(&p) {
                    d.serves.push(p);
                }
            }
            self.record(now, trigger, peer, Decided::Skipped, Why::InFlight, None, None);
            return Decision::NoDial { decided: Decided::Skipped, why: Why::InFlight, conn: Some(conn) };
        }
        if let Some((why, at)) = self.limited(now) {
            return no(self, Decided::Limited, why, Some(at));
        }
        match &s.target {
            Some((target, addr)) => Decision::Dial { target: *target, addr: addr.clone() },
            None => no(self, Decided::Skipped, Why::NoBootstrapQuicV4, None),
        }
    }

    /// The dial [`Decision::Dial`] asked for went out as connection `conn`: it counts towards the
    /// limits from now.
    pub fn started(&mut self, conn: ConnectionId, trigger: Trigger, peer: Option<PeerId>, target: PeerId, now: u64) {
        self.prune(now);
        self.starts.push_back(now);
        let entry = self.record(now, trigger, peer, Decided::Dialled, Why::NoConfirmedQuicV4, Some(target), None);
        self.dials.insert(conn, Dial { entry, started_ms: now, up_ms: None, observed_ms: None, close_at: None, closing: false, serves: peer.into_iter().collect(), companion: false });
    }

    /// Work item E: whether a companion may go out now, beside the dial just made (B's limits hold
    /// for it too: when only one slot was left, the punch's own dial took it).
    pub fn companion_allowed(&mut self, now: u64) -> bool {
        self.limited(now).is_none()
    }

    /// Work item E's companion of dial `of` went out as `conn` to `target`: it counts towards the
    /// limits, and closes by the same rules as the dial it rides with (2 s after its own answer, or
    /// when the punches that dial serves have ended, 15 s at the latest).
    pub fn started_companion(&mut self, conn: ConnectionId, of: ConnectionId, trigger: Trigger, target: PeerId, now: u64) {
        self.prune(now);
        self.starts.push_back(now);
        self.counters.companions += 1;
        let serves = self.dials.get(&of).map(|d| d.serves.clone()).unwrap_or_default();
        let entry = self.record(now, trigger, None, Decided::Dialled, Why::RouterCompanion, Some(target), None);
        self.dials.insert(conn, Dial { entry, started_ms: now, up_ms: None, observed_ms: None, close_at: None, closing: false, serves, companion: true });
    }

    /// The swarm refused to start it (counts towards nothing).
    pub fn not_started(&mut self, trigger: Trigger, peer: Option<PeerId>, now: u64) {
        self.record(now, trigger, peer, Decided::Skipped, Why::DialNotStarted, None, None);
    }

    /// Whether `conn` is an observation dial's (made, not yet ended).
    pub fn is_ours(&self, conn: &ConnectionId) -> bool {
        self.dials.contains_key(conn)
    }

    fn set_progress(&mut self, entry: u64, f: impl FnOnce(&mut Entry)) {
        if let Some(e) = self.recent.iter_mut().find(|e| e.id == entry) {
            f(e);
        }
    }

    /// Its connection came up: closed at the latest [`MAX_UP_MS`] from now.
    pub fn established(&mut self, conn: ConnectionId, now: u64) {
        let Some(d) = self.dials.get_mut(&conn) else { return };
        d.up_ms = Some(now);
        if d.observed_ms.is_none() {
            d.close_at = Some(now + MAX_UP_MS);
        }
        let entry = d.entry;
        self.set_progress(entry, |e| e.progress = Some(Progress::Up));
    }

    /// Identify answered on it (the address exchange): closed [`CLOSE_AFTER_EXCHANGE_MS`] from now.
    /// Only the first answer counts.
    pub fn observed(&mut self, conn: ConnectionId, now: u64) {
        let Some(d) = self.dials.get_mut(&conn) else { return };
        if d.observed_ms.is_some() {
            return;
        }
        d.observed_ms = Some(now);
        d.up_ms.get_or_insert(now);
        if !d.closing {
            d.close_at = Some(now + CLOSE_AFTER_EXCHANGE_MS);
        }
        let (entry, after) = (d.entry, now.saturating_sub(d.started_ms));
        self.counters.observed += 1;
        self.set_progress(entry, |e| {
            e.progress = Some(Progress::Observed);
            e.observed_after_ms = Some(after);
        });
    }

    /// The dials to close now; each is marked as closed by this node.
    pub fn due(&mut self, now: u64) -> Vec<ConnectionId> {
        let mut out: Vec<ConnectionId> = Vec::new();
        for (c, d) in self.dials.iter_mut() {
            if !d.closing && d.close_at.is_some_and(|t| t <= now) {
                d.closing = true;
                out.push(*c);
            }
        }
        out.sort_by_key(|c| format!("{c:?}"));
        out
    }

    /// The punch with `peer` ended (its outcome, or work item C's round that made no exchange): a dial
    /// that served only punches that have now ended closes at once (owner's decision 8, revised).
    /// A dial made for no punch (a test's ask) keeps the time rule only.
    pub fn punch_ended(&mut self, peer: &PeerId, now: u64) {
        for d in self.dials.values_mut() {
            if d.closing || !d.serves.contains(peer) {
                continue;
            }
            d.serves.retain(|p| p != peer);
            if d.serves.is_empty() {
                d.close_at = Some(d.close_at.map_or(now, |t| t.min(now)));
            }
        }
    }

    /// When the next one is due (for a test's or a timer's wait).
    pub fn next_due(&self) -> Option<u64> {
        self.dials.values().filter(|d| !d.closing).filter_map(|d| d.close_at).min()
    }

    /// This node is closing every dial (going idle).
    pub fn closing_all(&mut self) {
        for d in self.dials.values_mut() {
            d.closing = true;
        }
    }

    /// Its connection closed. Returns what became of it (`None`: not ours).
    pub fn closed(&mut self, conn: ConnectionId, now: u64) -> Option<Progress> {
        let d = self.dials.remove(&conn)?;
        let p = match (d.closing, d.observed_ms.is_some()) {
            (true, true) => Progress::Closed,
            (true, false) => Progress::NoAnswer,
            (false, true) => Progress::Shed,
            (false, false) => Progress::Refused,
        };
        match p {
            Progress::Shed => self.counters.shed += 1,
            Progress::Refused => self.counters.refused += 1,
            Progress::NoAnswer => self.counters.no_answer += 1,
            _ => {}
        }
        let open = d.up_ms.map(|u| now.saturating_sub(u));
        self.set_progress(d.entry, |e| {
            e.progress = Some(p);
            e.open_ms = open;
        });
        Some(p)
    }

    /// Its dial failed (no connection). Returns `true` if it was ours.
    pub fn failed(&mut self, conn: ConnectionId) -> bool {
        let Some(d) = self.dials.remove(&conn) else { return false };
        self.counters.failed += 1;
        self.set_progress(d.entry, |e| e.progress = Some(Progress::Failed));
        true
    }

    /// What happened, for the punch with `peer`: `dialled:no_confirmed_quic_v4`,
    /// `skipped:confirmed_quic_v4_held`, `limited:per_minute`, … (the outcome line's `fresh_quic=`).
    pub fn note_for(&self, peer: &PeerId) -> Option<String> {
        self.peer_notes.iter().rev().find(|(p, ..)| p == peer).map(|(_, d, w)| format!("{}:{}", d.as_str(), w.as_str()))
    }

    /// The status part. `held`: whether the skip rule holds now.
    pub fn status(&mut self, held: bool, now: u64) -> FreshQuicStatus {
        self.prune(now);
        let secs = |ms: u64| u32::try_from(ms / 1000).unwrap_or(u32::MAX);
        let up_secs = |ms: u64| u32::try_from(ms.div_ceil(1000)).unwrap_or(u32::MAX);
        FreshQuicStatus {
            limits: FreshQuicLimits { per_minute: PER_MINUTE as u32, per_hour: PER_HOUR as u32 },
            last_minute: self.in_last(MINUTE_MS, now) as u32,
            last_hour: self.starts.len() as u32,
            open: self.dials.values().any(|d| d.up_ms.is_some()),
            held,
            recent: self
                .recent
                .iter()
                .map(|e| FreshQuicEntry {
                    age_s: secs(now.saturating_sub(e.at_ms)),
                    trigger: e.trigger,
                    peer_id: e.peer.map(|p| p.to_base58()),
                    result: e.decided,
                    why: e.why,
                    target: e.target.map(|p| p.to_base58()),
                    progress: e.progress,
                    observed_after_ms: e.observed_after_ms,
                    open_ms: e.open_ms,
                    next_allowed_in_s: e.next_allowed_ms.map(|t| up_secs(t.saturating_sub(now))),
                })
                .collect(),
            counters: self.counters.clone(),
        }
    }

    /// Work item C, before a round: what became of dial `conn` (`None`: not known any more).
    /// `Observed` (or later, `Closed`/`Shed`) means the fresh address is in the book.
    pub fn progress(&self, conn: &ConnectionId) -> Option<Progress> {
        let d = self.dials.get(conn)?;
        Some(if d.observed_ms.is_some() {
            Progress::Observed
        } else if d.up_ms.is_some() {
            Progress::Up
        } else {
            Progress::Dialling
        })
    }
}

/// Whether work item B runs on this node: its switch, the kill switch, and the address book (B feeds
/// the book; without it a fresh address would reach no punch message).
pub fn enabled(c: &crate::punch::PunchConfig) -> bool {
    c.fresh_quic && c.address_book && !c.legacy
}

/// The QUIC v4 address a bootstrap's identify lists on the IP our connection to it runs over
/// (`conn_ip`): `/ip4/<conn_ip>/udp/<port>/quic-v1/p2p/<bootstrap>` (the rule `kad_addrs_from_identify`
/// follows: a peer's claims are taken only on the address it really answers at).
pub fn target_addr(bootstrap: PeerId, conn_ip: std::net::IpAddr, listen_addrs: &[Multiaddr]) -> Option<Multiaddr> {
    use libp2p::multiaddr::Protocol;
    let std::net::IpAddr::V4(ip) = conn_ip else { return None };
    listen_addrs.iter().find_map(|a| {
        let mut it = a.iter();
        let (Some(Protocol::Ip4(i)), Some(Protocol::Udp(port)), Some(Protocol::QuicV1)) = (it.next(), it.next(), it.next()) else { return None };
        match it.next() {
            None => {}
            Some(Protocol::P2p(p)) if p == bootstrap && it.next().is_none() => {}
            _ => return None,
        }
        (i == ip && port != 0).then(|| Multiaddr::empty().with(Protocol::Ip4(i)).with(Protocol::Udp(port)).with(Protocol::QuicV1).with(Protocol::P2p(bootstrap)))
    })
}

/// The bootstrap to dial: the home first, then the others in the order given (the ranking, then the
/// configured order), among those `connected` (a second connection from a node the bootstrap already
/// holds, as the load measurement M5 made them) whose QUIC v4 address is known (`known`).
pub fn pick_target(home: Option<PeerId>, order: &[PeerId], connected: impl Fn(&PeerId) -> bool, known: &HashMap<PeerId, Multiaddr>) -> Option<(PeerId, Multiaddr)> {
    home.into_iter().chain(order.iter().copied()).filter(|b| connected(b)).find_map(|b| known.get(&b).map(|a| (b, a.clone())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::own_addrs::{Class, Family, ObserverKind, OwnAddrBook, Socket, Transport};

    fn ma(s: &str) -> Multiaddr {
        s.parse().unwrap()
    }

    fn cid(n: usize) -> ConnectionId {
        ConnectionId::new_unchecked(n)
    }

    const QUIC_PORT: u16 = 4112;

    /// A node behind a router on the public network, listening on IPv4 QUIC 4112 and TCP 4112.
    fn book(me: PeerId) -> OwnAddrBook {
        let mut b = OwnAddrBook::new(me);
        b.set_public_network(true);
        b.listen_added(&ma("/ip4/192.168.1.20/udp/4112/quic-v1"), 0);
        b.listen_added(&ma("/ip4/192.168.1.20/tcp/4112"), 0);
        b
    }

    fn situation(b: &mut OwnAddrBook, target: Option<(PeerId, Multiaddr)>, now: u64) -> Situation {
        Situation {
            idle: false,
            listening_quic_v4: b.listening_port(Transport::Quic, Family::V4).is_some(),
            confirmed_quic_v4: b.confirmed_live_quic_v4(now),
            target,
        }
    }

    fn home() -> (PeerId, Multiaddr) {
        let p = PeerId::random();
        (p, ma(&format!("/ip4/45.79.1.2/udp/4001/quic-v1/p2p/{p}")))
    }

    /// An observation of `addr` by `observer` (`kind`) on a new connection `conn` from `socket`.
    fn observe(b: &mut OwnAddrBook, conn: usize, observer: PeerId, kind: ObserverKind, socket: Socket, addr: &str, remote: &str, now: u64) {
        b.connection_established(cid(conn), socket, &ma(remote), now);
        b.observed(cid(conn), observer, kind, &ma(addr), now).unwrap();
    }

    fn decide_now(o: &mut ObserveDials, b: &mut OwnAddrBook, now: u64) -> Decision {
        let s = situation(b, Some(home()), now);
        o.decide(Trigger::RelayedDial, Some(PeerId::random()), &s, now)
    }

    fn dialled(d: &Decision) -> bool {
        matches!(d, Decision::Dial { .. })
    }

    const OUT: &str = "/ip4/49.36.1.2/udp/38438/quic-v1";

    // ── work item E's companion ──────────────────────────────────────────────────────────────────

    #[test]
    fn a_companion_rides_with_the_dial_inside_the_limits_and_closes_by_its_rules() {
        let mut b = book(PeerId::random());
        let mut o = ObserveDials::new();
        let peer = PeerId::random();
        let (t, addr) = home();
        let s = situation(&mut b, Some((t, addr)), 0);
        assert!(dialled(&o.decide(Trigger::RelayedInbound, Some(peer), &s, 0)));
        o.started(cid(1), Trigger::RelayedInbound, Some(peer), t, 0);
        assert!(o.companion_allowed(0));
        o.started_companion(cid(2), cid(1), Trigger::RelayedInbound, PeerId::random(), 0);
        assert!(o.is_ours(&cid(2)));
        let st = o.status(false, 0);
        assert_eq!((st.last_minute, st.counters.dialled, st.counters.companions), (2, 2, 1), "it counts in the limits");
        assert_eq!(st.recent[0].why, Why::RouterCompanion);
        assert_eq!(o.note_for(&peer).as_deref(), Some("dialled:no_confirmed_quic_v4"), "the punch's note is its own dial's");
        // A later ask waits for the punch's dial, never the companion.
        let s = situation(&mut b, Some(home()), 10);
        assert_eq!(o.decide(Trigger::Procedure, Some(PeerId::random()), &s, 10), Decision::NoDial { decided: Decided::Skipped, why: Why::InFlight, conn: Some(cid(1)) });
        // Closes 2 s after its own answer, or when the punch it rides with ends.
        o.established(cid(2), 20);
        o.observed(cid(2), 30);
        assert_eq!(o.due(30 + CLOSE_AFTER_EXCHANGE_MS - 1), Vec::<ConnectionId>::new());
        assert_eq!(o.due(30 + CLOSE_AFTER_EXCHANGE_MS), vec![cid(2)]);
        // With only one slot left, the punch's dial takes it and no companion goes.
        let mut o = ObserveDials::new();
        // Three earlier dials, then the punch's own takes the fourth (last) slot of the minute.
        for i in 0..PER_MINUTE as u64 {
            o.started(cid(10 + i as usize), Trigger::RelayedDial, None, t, i);
        }
        assert!(!o.companion_allowed(10));
        assert_eq!(Why::RouterCompanion.as_str(), "router_companion");
    }

    // ── the skip rule, each condition on its own ────────────────────────────────────────────────

    #[test]
    fn skip_rule_holds_for_a_bootstraps_report_from_the_listening_socket_on_an_open_connection() {
        let mut b = book(PeerId::random());
        let mut o = ObserveDials::new();
        observe(&mut b, 1, PeerId::random(), ObserverKind::Bootstrap, Socket::Listening(QUIC_PORT), OUT, "/ip4/45.79.1.2/udp/4001/quic-v1", 1_000);
        assert_eq!(
            decide_now(&mut o, &mut b, 2_000),
            Decision::NoDial { decided: Decided::Skipped, why: Why::ConfirmedQuicV4Held, conn: None },
            "all conditions hold: skipped"
        );
    }

    #[test]
    fn skip_rule_needs_the_listening_socket() {
        for socket in [Socket::NonListening, Socket::NewPort, Socket::Unknown] {
            let mut b = book(PeerId::random());
            let mut o = ObserveDials::new();
            observe(&mut b, 1, PeerId::random(), ObserverKind::Bootstrap, socket, OUT, "/ip4/45.79.1.2/udp/4001/quic-v1", 1_000);
            assert!(dialled(&decide_now(&mut o, &mut b, 2_000)), "{socket:?}: not from the listening socket, so the dial goes ahead");
        }
    }

    #[test]
    fn skip_rule_needs_the_connection_still_open() {
        let mut b = book(PeerId::random());
        let mut o = ObserveDials::new();
        observe(&mut b, 1, PeerId::random(), ObserverKind::Bootstrap, Socket::Listening(QUIC_PORT), OUT, "/ip4/45.79.1.2/udp/4001/quic-v1", 1_000);
        b.connection_closed(cid(1), 1_500);
        // Still offered (closed under 20 s ago), but not "connection open": no skip.
        assert!(b.offer(None, false, 2_000).addrs.iter().any(|a| a.class == Some(Class::QuicV4Recent)));
        assert!(dialled(&decide_now(&mut o, &mut b, 2_000)), "its connection closed: dialled");
    }

    #[test]
    fn skip_rule_needs_a_bootstrap_or_two_agreeing_peers() {
        // One peer alone: no skip.
        let mut b = book(PeerId::random());
        let mut o = ObserveDials::new();
        observe(&mut b, 1, PeerId::random(), ObserverKind::Peer, Socket::Listening(QUIC_PORT), OUT, "/ip4/81.2.3.4/udp/4111/quic-v1", 1_000);
        assert!(dialled(&decide_now(&mut o, &mut b, 2_000)), "one open connection to a single new peer does not count");
        // Two peers that disagree: no skip.
        observe(&mut b, 2, PeerId::random(), ObserverKind::Peer, Socket::Listening(QUIC_PORT), "/ip4/49.36.1.2/udp/40000/quic-v1", "/ip4/82.2.3.4/udp/4111/quic-v1", 1_100);
        let mut o = ObserveDials::new();
        assert!(dialled(&decide_now(&mut o, &mut b, 2_000)), "two peers that do not agree");
        // A second peer that agrees with the first: skip.
        observe(&mut b, 3, PeerId::random(), ObserverKind::Peer, Socket::Listening(QUIC_PORT), OUT, "/ip4/83.2.3.4/udp/4111/quic-v1", 1_200);
        let mut o = ObserveDials::new();
        assert!(matches!(decide_now(&mut o, &mut b, 2_000), Decision::NoDial { why: Why::ConfirmedQuicV4Held, .. }), "two agreeing peers count");
    }

    #[test]
    fn skip_rule_is_about_quic_on_ipv4_only() {
        let mut b = book(PeerId::random());
        b.listen_added(&ma("/ip6/2001:db8::20/udp/4112/quic-v1"), 0);
        let mut o = ObserveDials::new();
        // A bootstrap's report of a TCP v4 address and of a QUIC v6 one: neither stops the dial.
        observe(&mut b, 1, PeerId::random(), ObserverKind::Bootstrap, Socket::Listening(QUIC_PORT), "/ip4/49.36.1.2/tcp/4112", "/ip4/45.79.1.2/tcp/4001", 1_000);
        observe(&mut b, 2, PeerId::random(), ObserverKind::Bootstrap, Socket::Listening(QUIC_PORT), "/ip6/2001:db8::20/udp/4112/quic-v1", "/ip6/2001:db8::1/udp/4001/quic-v1", 1_000);
        assert!(dialled(&decide_now(&mut o, &mut b, 2_000)));
    }

    #[test]
    fn no_dial_without_an_ipv4_quic_listener_idle_or_a_target() {
        let mut b = OwnAddrBook::new(PeerId::random());
        b.listen_added(&ma("/ip4/192.168.1.20/tcp/4112"), 0);
        let mut o = ObserveDials::new();
        assert_eq!(decide_now(&mut o, &mut b, 1).clone(), Decision::NoDial { decided: Decided::Skipped, why: Why::NoIpv4QuicListener, conn: None });
        let mut b = book(PeerId::random());
        let s = Situation { idle: true, ..situation(&mut b, Some(home()), 1) };
        assert!(matches!(o.decide(Trigger::RelayedDial, None, &s, 1), Decision::NoDial { why: Why::Idle, .. }));
        let s = situation(&mut b, None, 1);
        assert!(matches!(o.decide(Trigger::RelayedInbound, None, &s, 1), Decision::NoDial { why: Why::NoBootstrapQuicV4, .. }));
        assert_eq!(o.status(false, 1).last_hour, 0, "none of these counts towards the limits");
    }

    // ── one at a time, the 2-second close (decision 8 as revised after the load run; was 8 s) ────

    #[test]
    fn one_dial_at_a_time_and_closed_2_s_after_the_address_exchange() {
        let mut o = ObserveDials::new();
        let (h, _) = home();
        let s = Situation { listening_quic_v4: true, target: Some(home()), ..Default::default() };
        assert!(matches!(o.decide(Trigger::RelayedDial, None, &s, 0), Decision::Dial { .. }));
        o.started(cid(7), Trigger::RelayedDial, None, h, 0);
        assert_eq!(o.decide(Trigger::RelayedInbound, None, &s, 10), Decision::NoDial { decided: Decided::Skipped, why: Why::InFlight, conn: Some(cid(7)) });
        o.established(cid(7), 40);
        assert_eq!(o.progress(&cid(7)), Some(Progress::Up));
        o.observed(cid(7), 90);
        assert_eq!(o.progress(&cid(7)), Some(Progress::Observed));
        o.observed(cid(7), 1_000); // identify again: the first answer counts
        assert_eq!(CLOSE_AFTER_EXCHANGE_MS, 2_000, "the owner's revised decision 8");
        assert!(o.due(90 + CLOSE_AFTER_EXCHANGE_MS - 1).is_empty(), "still open 1.999 s after the answer");
        assert_eq!(o.next_due(), Some(90 + CLOSE_AFTER_EXCHANGE_MS));
        assert_eq!(o.due(90 + CLOSE_AFTER_EXCHANGE_MS), vec![cid(7)], "closed 2 s after the answer");
        assert!(o.due(90 + CLOSE_AFTER_EXCHANGE_MS + 1).is_empty(), "once");
        assert_eq!(o.closed(cid(7), 2_100), Some(Progress::Closed));
        let st = o.status(false, 2_100);
        assert_eq!(st.recent[0].why, Why::InFlight, "newest first");
        let e = &st.recent[1];
        assert_eq!((e.result, e.why, e.progress, e.observed_after_ms, e.open_ms), (Decided::Dialled, Why::NoConfirmedQuicV4, Some(Progress::Closed), Some(90), Some(2_060)));
        assert!(!st.open && !o.is_ours(&cid(7)));
    }

    #[test]
    fn the_dial_closes_as_soon_as_the_punch_it_serves_ends() {
        let (h, _) = home();
        let s = Situation { listening_quic_v4: true, target: Some(home()), ..Default::default() };
        let (p1, p2) = (PeerId::random(), PeerId::random());
        // Ends before the 2 s: closed at once.
        let mut o = ObserveDials::new();
        o.started(cid(8), Trigger::RelayedInbound, Some(p1), h, 0);
        o.established(cid(8), 20);
        o.observed(cid(8), 50);
        o.punch_ended(&PeerId::random(), 300);
        assert!(o.due(300).is_empty(), "another peer's punch: nothing");
        o.punch_ended(&p1, 400);
        assert_eq!(o.due(400), vec![cid(8)], "its punch ended: closed now, not at 2.05 s");
        assert_eq!(o.closed(cid(8), 410), Some(Progress::Closed));
        // Ended before identify answered: closed too (the address is no longer needed).
        let mut o = ObserveDials::new();
        o.started(cid(9), Trigger::Procedure, Some(p1), h, 0);
        o.punch_ended(&p1, 100);
        assert_eq!(o.due(100), vec![cid(9)]);
        // Serving two punches (the second asked while it was under way): closed when both ended.
        let mut o = ObserveDials::new();
        o.started(cid(10), Trigger::RelayedDial, Some(p1), h, 0);
        assert!(matches!(o.decide(Trigger::RelayedInbound, Some(p2), &s, 10), Decision::NoDial { why: Why::InFlight, .. }));
        o.observed(cid(10), 40);
        o.punch_ended(&p1, 200);
        assert!(o.due(200).is_empty(), "the other punch still runs");
        o.punch_ended(&p2, 300);
        assert_eq!(o.due(300), vec![cid(10)]);
        // The 2 s rule still applies when the punch runs longer.
        let mut o = ObserveDials::new();
        o.started(cid(11), Trigger::RelayedDial, Some(p1), h, 0);
        o.observed(cid(11), 40);
        assert_eq!(o.due(40 + CLOSE_AFTER_EXCHANGE_MS), vec![cid(11)]);
        o.punch_ended(&p1, 5_000);
        assert!(o.due(5_000).is_empty(), "once");
    }

    #[test]
    fn a_dial_without_an_answer_closes_15_s_after_it_came_up() {
        let mut o = ObserveDials::new();
        o.started(cid(1), Trigger::RelayedDial, None, PeerId::random(), 0);
        o.established(cid(1), 100);
        assert!(o.due(100 + MAX_UP_MS - 1).is_empty());
        assert_eq!(o.due(100 + MAX_UP_MS), vec![cid(1)]);
        assert_eq!(o.closed(cid(1), 100 + MAX_UP_MS), Some(Progress::NoAnswer));
    }

    #[test]
    fn closes_by_the_other_side_and_failures_are_told_apart() {
        let mut o = ObserveDials::new();
        // Shed after the answer (a bootstrap over its soft limit, 5.4 s after up): the address was had.
        o.started(cid(1), Trigger::RelayedDial, None, PeerId::random(), 0);
        o.established(cid(1), 10);
        o.observed(cid(1), 30);
        assert_eq!(o.closed(cid(1), 5_400), Some(Progress::Shed));
        // Refused right after the handshake (a full bootstrap).
        o.started(cid(2), Trigger::RelayedDial, None, PeerId::random(), 6_000);
        o.established(cid(2), 6_010);
        assert_eq!(o.closed(cid(2), 6_010), Some(Progress::Refused));
        // No handshake (UDP dropped).
        o.started(cid(3), Trigger::RelayedDial, None, PeerId::random(), 7_000);
        assert!(o.failed(cid(3)));
        assert!(!o.failed(cid(3)), "once");
        assert_eq!(o.closed(cid(99), 7_000), None, "not ours");
        let c = o.status(false, 7_000).counters;
        assert_eq!((c.dialled, c.observed, c.shed, c.refused, c.failed), (3, 1, 1, 1, 1));
        // Going idle: this node closes them; read as closed, not as the other side's.
        o.started(cid(4), Trigger::RelayedDial, None, PeerId::random(), 8_000);
        o.established(cid(4), 8_010);
        o.observed(cid(4), 8_020);
        o.closing_all();
        assert!(o.due(100_000).is_empty(), "already closing");
        assert_eq!(o.closed(cid(4), 8_030), Some(Progress::Closed));
    }

    // ── the limits and their reset ──────────────────────────────────────────────────────────────

    fn dial_through(o: &mut ObserveDials, n: usize, now: u64) -> Decision {
        let s = Situation { listening_quic_v4: true, target: Some(home()), ..Default::default() };
        let d = o.decide(Trigger::RelayedDial, None, &s, now);
        if let Decision::Dial { target, .. } = &d {
            o.started(cid(n), Trigger::RelayedDial, None, *target, now);
            assert!(o.failed(cid(n)), "each one ends at once here (a failed one counts too)");
        }
        d
    }

    #[test]
    fn four_a_minute_then_limited_until_the_oldest_leaves_the_minute() {
        let mut o = ObserveDials::new();
        for (i, t) in [0u64, 10_000, 20_000, 30_000].into_iter().enumerate() {
            assert!(dialled(&dial_through(&mut o, i, t)), "dial {i}");
        }
        let d = dial_through(&mut o, 10, 59_999);
        assert_eq!(d, Decision::NoDial { decided: Decided::Limited, why: Why::PerMinute, conn: None });
        let st = o.status(false, 59_999);
        assert_eq!((st.last_minute, st.recent[0].result, st.recent[0].next_allowed_in_s), (4, Decided::Limited, Some(1)));
        // The first leaves the minute at 60 s: one more is allowed.
        assert!(dialled(&dial_through(&mut o, 11, 60_000)));
        assert!(matches!(dial_through(&mut o, 12, 60_001), Decision::NoDial { why: Why::PerMinute, .. }));
        assert_eq!(o.status(false, 60_001).counters.limited, 2);
    }

    #[test]
    fn twenty_four_an_hour_then_limited_until_the_oldest_leaves_the_hour() {
        let mut o = ObserveDials::new();
        // 24 dials, 4 a minute at most (one every 15 s... then 6 minutes of 4).
        let times: Vec<u64> = (0..24u64).map(|i| (i / 4) * 60_000 + (i % 4) * 1_000).collect();
        for (i, t) in times.iter().enumerate() {
            assert!(dialled(&dial_through(&mut o, i, *t)), "dial {i} at {t}");
        }
        let later = 30 * 60_000;
        assert_eq!(dial_through(&mut o, 100, later), Decision::NoDial { decided: Decided::Limited, why: Why::PerHour, conn: None });
        let st = o.status(false, later);
        assert_eq!(st.last_hour, 24);
        assert_eq!(st.recent[0].next_allowed_in_s, Some(30 * 60), "the first leaves the hour at 60 min");
        assert!(matches!(dial_through(&mut o, 101, HOUR_MS - 1), Decision::NoDial { why: Why::PerHour, .. }));
        assert!(dialled(&dial_through(&mut o, 102, HOUR_MS)), "reset: the oldest left the hour");
        assert_eq!(o.status(false, HOUR_MS).last_hour, 24);
    }

    #[test]
    fn skips_and_limits_do_not_count_towards_the_limits() {
        let mut o = ObserveDials::new();
        let mut b = book(PeerId::random());
        observe(&mut b, 1, PeerId::random(), ObserverKind::Bootstrap, Socket::Listening(QUIC_PORT), OUT, "/ip4/45.79.1.2/udp/4001/quic-v1", 0);
        for t in 0..20 {
            assert!(matches!(decide_now(&mut o, &mut b, t * 1_000), Decision::NoDial { why: Why::ConfirmedQuicV4Held, .. }));
        }
        o.not_started(Trigger::RelayedDial, None, 21_000);
        let st = o.status(true, 21_000);
        assert_eq!((st.last_minute, st.last_hour, st.counters.skipped, st.counters.dialled), (0, 0, 21, 0));
        assert!(st.held);
        assert_eq!(st.recent.len(), MAX_RECENT, "bounded");
    }

    // ── the outcome line's note, the status ─────────────────────────────────────────────────────

    #[test]
    fn the_last_decision_per_punch_partner_is_kept_for_its_outcome_line() {
        let mut o = ObserveDials::new();
        let (a, b) = (PeerId::random(), PeerId::random());
        let s = Situation { listening_quic_v4: true, target: Some(home()), ..Default::default() };
        let Decision::Dial { target, .. } = o.decide(Trigger::RelayedInbound, Some(a), &s, 0) else { panic!() };
        o.started(cid(1), Trigger::RelayedInbound, Some(a), target, 0);
        o.decide(Trigger::RelayedInbound, Some(b), &s, 5);
        assert_eq!(o.note_for(&a).as_deref(), Some("dialled:no_confirmed_quic_v4"));
        assert_eq!(o.note_for(&b).as_deref(), Some("skipped:in_flight"));
        assert_eq!(o.note_for(&PeerId::random()), None);
        for _ in 0..(MAX_PEER_NOTES + 5) {
            o.decide(Trigger::RelayedDial, Some(PeerId::random()), &s, 6);
        }
        assert_eq!(o.note_for(&a), None, "bounded: the oldest partners go");
    }

    #[test]
    fn the_status_part_is_small_and_names_nothing_secret() {
        let mut o = ObserveDials::new();
        let s = Situation { listening_quic_v4: true, target: Some(home()), ..Default::default() };
        for i in 0..40 {
            let now = i * 20_000;
            if let Decision::Dial { target, .. } = o.decide(Trigger::Procedure, Some(PeerId::random()), &s, now) {
                o.started(cid(i as usize), Trigger::Procedure, Some(PeerId::random()), target, now);
                o.established(cid(i as usize), now + 5);
                o.observed(cid(i as usize), now + 9);
                o.closed(cid(i as usize), now + 8_009);
            }
        }
        let st = o.status(false, 800_000);
        assert_eq!(st.recent.len(), MAX_RECENT);
        let text = serde_json::to_string(&st).unwrap();
        assert!(text.len() < 4_000, "{} bytes", text.len());
        // Field names and values: peer ids (left out here: random ones may spell anything), fixed
        // words and numbers only.
        let mut words = st.clone();
        for e in &mut words.recent {
            e.peer_id = None;
            e.target = None;
        }
        let words = serde_json::to_string(&words).unwrap().to_ascii_lowercase();
        for bad in ["token", "secret", "key", "password", "/users/", "/home/"] {
            assert!(!words.contains(bad), "{bad}");
        }
        let v = serde_json::to_value(&st).unwrap();
        assert_eq!(v["limits"], serde_json::json!({"per_minute": 4, "per_hour": 24}));
        // 40 asks 20 s apart: the 25th and later reach the hour's limit.
        assert_eq!((v["recent"][0]["result"].as_str(), v["recent"][0]["why"].as_str()), (Some("limited"), Some("per_hour")));
        assert!(v["recent"][0]["next_allowed_in_s"].as_u64().is_some());
        assert_eq!(st.counters.dialled, 24);
        assert!(st.counters.limited > 0);
        for w in [
            Why::NoConfirmedQuicV4,
            Why::ConfirmedQuicV4Held,
            Why::InFlight,
            Why::NoIpv4QuicListener,
            Why::NoBootstrapQuicV4,
            Why::Idle,
            Why::DialNotStarted,
            Why::PerMinute,
            Why::PerHour,
        ] {
            assert_eq!(serde_json::to_value(w).unwrap(), serde_json::json!(w.as_str()));
        }
    }

    // ── the switch ──────────────────────────────────────────────────────────────────────────────

    #[test]
    fn the_switch_off_the_kill_switch_or_the_book_off_means_no_dials() {
        use crate::punch::PunchConfig;
        assert!(enabled(&PunchConfig::default()));
        assert!(!enabled(&PunchConfig { fresh_quic: false, ..PunchConfig::default() }));
        assert!(!enabled(&PunchConfig { legacy: true, ..PunchConfig::default() }));
        assert!(!enabled(&PunchConfig { address_book: false, ..PunchConfig::default() }), "B feeds the book: without it nothing to feed");
        let s = crate::punch::PunchSwitches::from_config(&PunchConfig { address_book: false, ..PunchConfig::default() });
        assert!(!s.fresh_quic, "reported as off then");
    }

    // ── with the address book's 20 s / 30 s rule (A's decision 6) ───────────────────────────────

    /// The dial's own connection: identify answers within its first 2 s, and nothing else on it is
    /// answered before the close 2 s later, so the book has no proof of two-way traffic spread over
    /// more than 2 s, and its address stays offered 20 s after the close (not 30 s). Physically the
    /// QUIC keep-alive (5 s) does give such traffic; the book does not see it, and this module adds
    /// nothing to the bootstrap's load to prove it (decided for B, see the build log).
    #[test]
    fn a_closed_observation_dial_is_offered_20_s_after_its_close() {
        let mut b = book(PeerId::random());
        let mut o = ObserveDials::new();
        let boot = PeerId::random();
        let (t0, answer) = (1_000u64, 1_060u64);
        o.started(cid(5), Trigger::RelayedDial, None, boot, t0);
        b.connection_established(cid(5), Socket::Listening(QUIC_PORT), &ma("/ip4/45.79.1.2/udp/4001/quic-v1"), t0 + 30);
        o.established(cid(5), t0 + 30);
        b.observed(cid(5), boot, ObserverKind::Bootstrap, &ma(OUT), answer).unwrap();
        b.two_way_traffic(cid(5), answer); // identify's own exchange, inside the first 2 s: no proof
        o.observed(cid(5), answer);
        // While open: class 1, and the skip rule holds.
        let l = b.offer(None, false, answer + 100);
        assert!(l.addrs.iter().any(|a| a.class == Some(Class::QuicV4Open) && a.addr.to_string().starts_with(OUT)));
        assert!(b.confirmed_live_quic_v4(answer + 100).is_some());
        let close = answer + CLOSE_AFTER_EXCHANGE_MS;
        assert_eq!(o.due(close), vec![cid(5)]);
        b.connection_closed(cid(5), close);
        o.closed(cid(5), close);
        assert!(b.confirmed_live_quic_v4(close).is_none(), "closed: the skip rule no longer holds");
        let quic = |b: &mut OwnAddrBook, t: u64| b.offer(None, false, t).addrs.iter().any(|a| a.class == Some(Class::QuicV4Recent) && a.addr.to_string().starts_with(OUT));
        assert!(quic(&mut b, close + 19_999), "offered 19.999 s after the close");
        assert!(!quic(&mut b, close + 20_000), "not 20 s after: no proof of two-way traffic past 2 s");

        // Had something on it been answered more than 2 s after it opened (a ping, say), 30 s.
        let mut b = book(PeerId::random());
        b.connection_established(cid(6), Socket::Listening(QUIC_PORT), &ma("/ip4/45.79.1.2/udp/4001/quic-v1"), t0);
        b.observed(cid(6), boot, ObserverKind::Bootstrap, &ma(OUT), answer).unwrap();
        b.two_way_traffic(cid(6), t0 + 2_500);
        b.connection_closed(cid(6), close);
        assert!(quic(&mut b, close + 29_999));
        assert!(!quic(&mut b, close + 30_000));
    }

    // ── the target ──────────────────────────────────────────────────────────────────────────────

    #[test]
    fn the_target_is_a_connected_bootstraps_quic_v4_address_on_the_ip_we_reach_it_at() {
        let b = PeerId::random();
        let listed = vec![
            ma("/ip4/10.0.0.5/udp/4001/quic-v1"),
            ma("/ip6/2600::1/udp/4001/quic-v1"),
            ma("/ip4/45.79.1.2/tcp/4001"),
            ma(&format!("/ip4/45.79.1.2/udp/4001/quic-v1/p2p/{b}")),
        ];
        assert_eq!(target_addr(b, "45.79.1.2".parse().unwrap(), &listed), Some(ma(&format!("/ip4/45.79.1.2/udp/4001/quic-v1/p2p/{b}"))));
        assert_eq!(target_addr(b, "45.79.9.9".parse().unwrap(), &listed), None, "never an address on another IP");
        assert_eq!(target_addr(b, "2600::1".parse().unwrap(), &listed), None, "IPv4 only");
        let other = PeerId::random();
        assert_eq!(target_addr(b, "45.79.1.2".parse().unwrap(), &[ma(&format!("/ip4/45.79.1.2/udp/4001/quic-v1/p2p/{other}"))]), None, "not someone else's");
        assert_eq!(target_addr(b, "45.79.1.2".parse().unwrap(), &[ma("/ip4/45.79.1.2/udp/4001/quic-v1/p2p-circuit")]), None);

        let (h, x, y) = (PeerId::random(), PeerId::random(), PeerId::random());
        let mut known = HashMap::new();
        known.insert(x, ma("/ip4/1.1.1.1/udp/4001/quic-v1"));
        known.insert(y, ma("/ip4/2.2.2.2/udp/4001/quic-v1"));
        // The home has no QUIC v4 address known: the next one in order that is connected.
        assert_eq!(pick_target(Some(h), &[x, y], |_| true, &known).map(|t| t.0), Some(x));
        assert_eq!(pick_target(Some(h), &[x, y], |p| *p != x, &known).map(|t| t.0), Some(y), "only connected ones");
        known.insert(h, ma("/ip4/3.3.3.3/udp/4001/quic-v1"));
        assert_eq!(pick_target(Some(h), &[x, y], |_| true, &known).map(|t| t.0), Some(h), "the home first");
        assert_eq!(pick_target(None, &[y, x], |_| true, &known).map(|t| t.0), Some(y), "no home (one bootstrap): the order given");
        assert_eq!(pick_target(Some(h), &[x], |_| false, &known), None);
    }
}
