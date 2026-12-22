// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The TCP guard (hole-punch reliability plan, work item D, phase 2, 20 Dec 2026): a thin layer
//! directly under libp2p-tcp that keeps a ledger of the address pairs this node's TCP listening port
//! uses, and dials hole punches from that port only.
//!
//! Why. Every TCP dial of a punch leaves from the listening port (port reuse), so it needs the address
//! pair (listening port, peer's address) to be free. The system refuses a busy pair with one error for
//! every reason (the M1 measurements of DECISIONS.md): open, being dialled, or locked after a close —
//! macOS 30–32 s after this node's own close (`AddrInUse` at once), Windows 120 s, 125 s assumed (`AddrInUse` only
//! after the wait for writable), Linux none when TCP timestamps were agreed and 61–65 s without
//! (`AddrNotAvailable`, on which libp2p-tcp silently dials from a new port instead, which a punch can't
//! use). When the remote side closed first, every system is free again within a second. The normal
//! close is kept (owner's decision 11: no abrupt close), so the locks stay; only the node's own ledger
//! can say which case a refusal is, and when it ends.
//!
//! What it does:
//! - Records, per pair on a listening port: dials under way, open streams (which side shut down
//!   first), closes, the system's refusals, and libp2p-tcp's silent moves to a new port.
//! - A punch dial (role `Listener`: the side that starts the exchange, which work item C retries on;
//!   or a remote marked "reuse only", the home bootstrap's restore) is answered from the ledger first
//!   (open, busy, or locked after this node's own close: refused at once, no system call), else dialled
//!   by the guard itself with libp2p-tcp 0.42's exact socket set-up from the listening port, never from
//!   a new port. A refusal is an `io::Error` of kind `AddrInUse` carrying a [`PairRefused`].
//! - Every other dial goes to libp2p-tcp unchanged; the guard only watches it.
//!
//! - The TCP punch order (owner, 21 Dec 2026): before a TCP punch dial, on the side that starts the
//!   exchange and on the side that answers it, a side that has NO unanswered SYN of its own to that
//!   exact pair in the last [`TCP_ORDER_WINDOW_MS`] waits [`TCP_ORDER_DELAY_MS`]; a side that HAS one
//!   sends at once. Why: that earlier SYN left a SYN_SENT entry on this side's router (Linux conntrack
//!   keeps it 120 s); if the peer's SYN arrives through it before this side's new SYN, the router
//!   judges this side's SYN-ACK out of window (INVALID) and drops it, and the round fails (the router
//!   test of 21 Dec, `RIG-GAPS-1221` §3). A new SYN of this side's sent first re-opens the entry, and
//!   the round connects. Both sides with such a SYN send at once (as before); neither, both wait the
//!   same (the starting side adds [`TCP_ORDER_STARTING_EXTRA_MS`], so timer error cannot reverse the
//!   order DCUtR gave the two dials before). Only the timing of this node's own SYN changes; nothing
//!   sent to the peer does. QUIC is untouched (this layer is TCP only).
//!
//! The ledger is pure (time passed in, ms on the punch clock, so tests drive it); [`TcpGuard`] holds it
//! for the transport and the event loop.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::pin::Pin;
use std::sync::{Arc, Mutex, Weak};
use std::task::{Context, Poll};

use futures::future::BoxFuture;
use futures::FutureExt;
use libp2p::core::transport::{DialOpts, ListenerId, PortUse, TransportError, TransportEvent};
use libp2p::core::Endpoint;
use libp2p::multiaddr::Protocol;
use libp2p::{Multiaddr, PeerId};
use serde::{Deserialize, Serialize};

use crate::punch::Clock;
use crate::punch_retry::{lockout_after_own_close_ms, lockout_after_refusal_ms, Os};

/// When the remote side closed first, the pair is free within this long (M1: 1.0–1.04 s on macOS and
/// Linux, at once on Windows). A refusal inside it is explained as that close, not given a full lock.
pub const PEER_CLOSE_FREE_MS: u64 = 1_100;
/// A dial's pair is busy at most this long (the TCP connect timeout, `transport::TCP_CONNECT_TIMEOUT`).
pub const PENDING_MS: u64 = 8_000;
/// How long a remote stays "reuse only" after [`Ledger::reuse_only`].
pub const REUSE_ONLY_MS: u64 = 10_000;
/// TCP punch order: how long after a dial of this node's that put a SYN on the wire and got no reply
/// ENDED that dial still counts as "recent unanswered" for its exact pair (Linux conntrack's default
/// `nf_conntrack_tcp_timeout_syn_sent`; counted from the dial's end, which is conservative where the
/// router does not renew the entry on a retransmission). One constant.
pub const TCP_ORDER_WINDOW_MS: u64 = 120_000;
/// TCP punch order: how long after an unanswered dial STARTED a new SYN of this system's on the same
/// pair still compares as "after" that dial's SYN in sequence space (the router re-opens its entry
/// only for a SYN that does): the system's starting-number clock times 2^31. Linux: a 64 ns clock
/// (`secure_tcp_seq`), 137.4 s; macOS: a 128 ns uptime clock (`tcp_new_isn`), 274.9 s; Windows: not
/// known yet (no bound beyond [`TCP_ORDER_WINDOW_MS`] from the dial's end). See the owner's decision
/// "Window end per system" and `KERNEL-CHECK-1221`.
pub const ISN_AFTER_LINUX_MS: Option<u64> = Some(137_000);
pub const ISN_AFTER_MACOS_MS: Option<u64> = Some(274_000);
pub const ISN_AFTER_WINDOWS_MS: Option<u64> = None;
/// This system's bound, chosen at compile time.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub const ISN_AFTER_MS: Option<u64> = ISN_AFTER_LINUX_MS;
#[cfg(target_os = "macos")]
pub const ISN_AFTER_MS: Option<u64> = ISN_AFTER_MACOS_MS;
#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
pub const ISN_AFTER_MS: Option<u64> = ISN_AFTER_WINDOWS_MS;

/// The bound of [`ISN_AFTER_MS`] for `os` (the ledger is told its system, so tests can drive each).
pub fn isn_after_ms(os: Os) -> Option<u64> {
    match os {
        Os::Linux => ISN_AFTER_LINUX_MS,
        Os::MacOs => ISN_AFTER_MACOS_MS,
        Os::Windows | Os::Other => ISN_AFTER_WINDOWS_MS,
    }
}
/// TCP punch order: the wait before a TCP punch dial of a side with no recent unanswered SYN to the
/// pair. It covers the skew measured in the router test (21 Dec): the patched swarm's 250 ms
/// QUIC-before-TCP stagger, which only the side whose peer offered QUIC pays, plus the difference in
/// when DCUtR's trigger reaches each side (under 1 ms there; on the internet half the asymmetry of the
/// relayed paths). One constant.
pub const TCP_ORDER_DELAY_MS: u64 = 500;
/// TCP punch order: what the side that STARTS the exchange adds to its wait, when it waits. Before
/// this rule, the answering side dialled the moment DCUtR's SYNC arrived and the starting side after
/// its own RTT/2 timer, so the answering side's SYN normally left a little first. Two independent
/// waits of the same length add independent timer error (tokio's timer has a 1 ms grain, Windows' a
/// coarser one), which can reverse that order when the two dials are under a millisecond apart (two
/// nodes on one host or one LAN). The starting side's SYN then reaches the answering side's listening
/// socket, and the connection it makes has no initiator for its handshake (the starting side's dial
/// is the responder by DCUtR's role override, and so is the accepted side): seen on macOS loopback,
/// where nothing moves the answering side's own dial to a new port. These 25 ms keep the old order
/// against timer error; they only ever lengthen the starting side's wait.
pub const TCP_ORDER_STARTING_EXTRA_MS: u64 = 25;
/// How long an address the answering side's punch dial goes to is handled as a punch target (the
/// patched DCUtR names it just before the dial; the dial comes within milliseconds).
pub const PUNCH_TARGET_MS: u64 = 10_000;
/// Bounds.
pub const MAX_PAIRS: usize = 1_024;
const MAX_ORDERS: usize = 64;
const MAX_PUNCH_TARGETS: usize = 64;
pub const MAX_MOVED: usize = 64;
const MOVED_KEEP_MS: u64 = 600_000;

/// Whether work item D runs, from the switches: `--punch-tcp-repair` on, not legacy (it does not need
/// the address book).
pub fn enabled(c: &crate::punch::PunchConfig) -> bool {
    crate::punch::PunchSwitches::from_config(c).tcp_repair
}

/// Why a pair is locked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LockWhy {
    /// This node closed a connection on the pair first.
    ClosedHere,
    /// The peer closed first, a moment ago.
    ClosedByPeer,
    /// The system refused a dial on the pair, with nothing in the ledger to say why (a previous
    /// process's close, another program).
    Refused,
    /// libp2p-tcp moved a dial from the listening port to a new port (Linux), which means the system
    /// refused the pair.
    MovedPort,
    /// A dial of this node's on the pair is under way.
    Busy,
}

impl LockWhy {
    pub fn as_str(self) -> &'static str {
        match self {
            LockWhy::ClosedHere => "closed_here",
            LockWhy::ClosedByPeer => "closed_by_peer",
            LockWhy::Refused => "refused",
            LockWhy::MovedPort => "moved_port",
            LockWhy::Busy => "busy",
        }
    }
}

/// The TCP punch order decided for one dial (see the module notes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TcpOrder {
    /// Sent at once: this node's own SYN to the pair went unanswered `syn_age_ms` ago (that dial's end).
    First { syn_age_ms: u64 },
    /// Waited [`TCP_ORDER_DELAY_MS`]: no unanswered SYN to the pair in the window.
    Waited,
}

impl TcpOrder {
    /// `first:unanswered_syn_<n>s` or `waited:no_unanswered_syn` (the outcome line's `tcp_order`).
    pub fn text(self) -> String {
        match self {
            TcpOrder::First { syn_age_ms } => format!("first:unanswered_syn_{}s", syn_age_ms / 1000),
            TcpOrder::Waited => "waited:no_unanswered_syn".into(),
        }
    }

    /// The wait before the dial (the answering side's; the starting side adds
    /// [`TCP_ORDER_STARTING_EXTRA_MS`] to a wait).
    pub fn delay(self) -> std::time::Duration {
        match self {
            TcpOrder::First { .. } => std::time::Duration::ZERO,
            TcpOrder::Waited => std::time::Duration::from_millis(TCP_ORDER_DELAY_MS),
        }
    }

    /// Wait as decided (`First`: not even a timer tick); `starting`: the side that starts the
    /// exchange, which adds [`TCP_ORDER_STARTING_EXTRA_MS`] to a wait.
    async fn wait(self, starting: bool) {
        let mut d = self.delay();
        if d.is_zero() {
            return;
        }
        if starting {
            d += std::time::Duration::from_millis(TCP_ORDER_STARTING_EXTRA_MS);
        }
        tokio::time::sleep(d).await;
    }
}

/// A punch dial refused by the guard (the ledger or the system). Carried inside an `io::Error` of kind
/// `AddrInUse`, so everything that reads today's system error reads it the same way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairRefused {
    /// A connection on the pair is open.
    AlreadyConnected,
    /// A dial on the pair is under way until `until` (ms, punch clock).
    Busy { until: u64 },
    /// Locked until `until` (ms, punch clock).
    LockedOut { until: u64, why: LockWhy },
}

impl PairRefused {
    /// When the pair is expected free (`None`: open).
    pub fn until(&self) -> Option<u64> {
        match self {
            PairRefused::AlreadyConnected => None,
            PairRefused::Busy { until } | PairRefused::LockedOut { until, .. } => Some(*until),
        }
    }

    fn into_io(self) -> io::Error {
        io::Error::new(io::ErrorKind::AddrInUse, self)
    }
}

impl std::fmt::Display for PairRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PairRefused::AlreadyConnected => f.write_str("address pair in use: already connected"),
            PairRefused::Busy { .. } => f.write_str("address pair in use: this device is dialling it"),
            PairRefused::LockedOut { why, .. } => write!(f, "address pair in use: locked ({})", why.as_str()),
        }
    }
}

impl std::error::Error for PairRefused {}

/// The [`PairRefused`] inside `err` or anything it wraps.
pub fn pair_refused(err: &(dyn std::error::Error + 'static)) -> Option<PairRefused> {
    let mut found = None;
    crate::transport::walk_errors(err, &mut |e| {
        if found.is_none() {
            found = e.downcast_ref::<PairRefused>().copied();
        }
    });
    found
}

/// The socket address of a TCP multiaddr (`/ip4|ip6/…/tcp/…`, an optional `/p2p/…`); `None` for
/// anything else (DNS, circuits, QUIC).
pub fn tcp_socket_addr(addr: &Multiaddr) -> Option<SocketAddr> {
    let mut it = addr.iter();
    let ip: IpAddr = match it.next()? {
        Protocol::Ip4(a) => a.into(),
        Protocol::Ip6(a) => a.into(),
        _ => return None,
    };
    let port = match it.next()? {
        Protocol::Tcp(p) => p,
        _ => return None,
    };
    match it.next() {
        None | Some(Protocol::P2p(_)) => {}
        _ => return None,
    }
    it.next().is_none().then_some(SocketAddr::new(ip, port))
}

#[derive(Debug, Clone, Default)]
struct Pair {
    open: u32,
    pending: u32,
    pending_until: u64,
    /// The last close on the pair: when, and whether this node closed first.
    closed: Option<(u64, bool)>,
    /// The system refused a punch dial on the pair inside its refusal figure of this node's own last
    /// close (Linux without TCP timestamps, where no lock is assumed in advance): that close's lock is
    /// real, and ends at the close + this system's refusal figure (22 Dec 2026).
    own_close_refused: bool,
    /// The first refusal of the current refused spell.
    refused_at: Option<u64>,
    /// TCP punch order: the last dial of this node's on the pair that put a SYN on the wire and ended
    /// without any reply: (when its first SYN went out, when it ended). Cleared by any reply on the
    /// pair (a connection, a reset).
    syn_unanswered_at: Option<(u64, u64)>,
    touched: u64,
}

#[derive(Debug, Clone)]
struct StreamRec {
    key: (u16, SocketAddr),
    /// The order the peer's end-of-stream and this node's shutdown were seen in (the ledger's event
    /// count: two in the same millisecond still have an order).
    eof_at: Option<u64>,
    shutdown_at: Option<u64>,
}

/// Counters, in the status.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardCounters {
    /// Punch dials refused from the ledger without a system call, by why.
    pub refused_already_connected: u64,
    pub refused_busy: u64,
    pub refused_locked: u64,
    /// Punch dials the system refused (the guard's own connect), and dials the guard made itself.
    pub refused_by_system: u64,
    pub own_dials: u64,
    /// libp2p-tcp's silent moves to a new port seen.
    pub ports_moved: u64,
    /// Of those, moves because this node's own connection or dial held the pair (not a lock; Q3b, 22
    /// Dec 2026).
    #[serde(default)]
    pub ports_moved_own: u64,
    /// TCP punch order: punch dials sent at once (this node's SYN to the pair went unanswered within
    /// the window) and punch dials that waited.
    #[serde(default)]
    pub order_first: u64,
    #[serde(default)]
    pub order_waited: u64,
}

/// What the event loop asks about one pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PairView {
    /// The listening port a reuse dial to the remote binds.
    pub listen_port: Option<u16>,
    /// A connection from the listening port to the remote is open.
    pub open: bool,
    /// When the pair is expected free, and why it is not now.
    pub lock: Option<(u64, LockWhy)>,
    /// When what locks it happened (the close, the first refusal, the move): "the original close" the
    /// home restore's last attempt is counted from (the owner's follow-up of 20 Dec: close + 310 s).
    pub lock_since: Option<u64>,
}

/// The ledger (pure).
#[derive(Debug)]
pub struct Ledger {
    os: Os,
    listen: HashMap<ListenerId, HashSet<(IpAddr, u16)>>,
    pairs: HashMap<(u16, SocketAddr), Pair>,
    streams: HashMap<u64, StreamRec>,
    next_stream: u64,
    moved: VecDeque<(SocketAddr, u64)>,
    reuse_only: HashMap<SocketAddr, u64>,
    /// TCP punch order: the answering side's punch targets (until when), and the decisions made, newest
    /// last: (when, pair, decision).
    punch_targets: HashMap<SocketAddr, u64>,
    orders: VecDeque<(u64, (u16, SocketAddr), TcpOrder)>,
    pub counters: GuardCounters,
}

impl Ledger {
    pub fn new(os: Os) -> Ledger {
        Ledger {
            os,
            listen: HashMap::new(),
            pairs: HashMap::new(),
            streams: HashMap::new(),
            next_stream: 0,
            moved: VecDeque::new(),
            reuse_only: HashMap::new(),
            punch_targets: HashMap::new(),
            orders: VecDeque::new(),
            counters: GuardCounters::default(),
        }
    }

    pub fn os(&self) -> Os {
        self.os
    }

    // ── listening ──

    pub fn listen_added(&mut self, id: ListenerId, addr: &Multiaddr) {
        if let Some(s) = tcp_socket_addr(addr) {
            self.listen.entry(id).or_default().insert((s.ip(), s.port()));
        }
    }

    pub fn listen_expired(&mut self, id: ListenerId, addr: &Multiaddr) {
        if let (Some(s), Some(set)) = (tcp_socket_addr(addr), self.listen.get_mut(&id)) {
            set.remove(&(s.ip(), s.port()));
        }
    }

    pub fn listener_closed(&mut self, id: ListenerId) {
        self.listen.remove(&id);
    }

    /// The listening port a reuse dial to `remote` binds: libp2p-tcp 0.42's rule (`local_dial_addr`:
    /// a listen address of the same family and loopback-ness; the lowest port, where libp2p-tcp takes
    /// any, so the answer is stable).
    pub fn listen_port_for(&self, remote: &IpAddr) -> Option<u16> {
        self.listen
            .values()
            .flatten()
            .filter(|(ip, _)| ip.is_ipv4() == remote.is_ipv4() && ip.is_loopback() == remote.is_loopback())
            .map(|(_, p)| *p)
            .min()
    }

    /// The node's IPv4 TCP listening port towards global addresses (the status).
    pub fn listen_port_v4(&self) -> Option<u16> {
        self.listen_port_for(&IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)))
            .or_else(|| self.listen_port_for(&IpAddr::V4(Ipv4Addr::LOCALHOST)))
    }

    // ── dials ──

    fn pair(&mut self, key: (u16, SocketAddr), now: u64) -> &mut Pair {
        if !self.pairs.contains_key(&key) && self.pairs.len() >= MAX_PAIRS {
            self.prune(now);
            if self.pairs.len() >= MAX_PAIRS {
                if let Some(k) = self.pairs.iter().filter(|(_, p)| p.open == 0 && p.pending == 0).min_by_key(|(_, p)| (p.syn_unanswered_at.is_some(), p.touched)).map(|(k, _)| *k) {
                    self.pairs.remove(&k);
                }
            }
        }
        let p = self.pairs.entry(key).or_default();
        p.touched = now;
        p
    }

    pub fn dial_started(&mut self, key: (u16, SocketAddr), now: u64) {
        let p = self.pair(key, now);
        p.pending += 1;
        p.pending_until = p.pending_until.max(now + PENDING_MS);
    }

    pub fn dial_ended(&mut self, key: (u16, SocketAddr), now: u64) {
        if let Some(p) = self.pairs.get_mut(&key) {
            p.pending = p.pending.saturating_sub(1);
            p.touched = now;
        }
    }

    /// The system refused a dial on the pair (the first refusal of a spell is kept).
    pub fn refused(&mut self, key: (u16, SocketAddr), now: u64) {
        let fig = lockout_after_refusal_ms(self.os);
        let p = self.pair(key, now);
        if p.refused_at.is_none_or(|t| now >= t + fig) {
            p.refused_at = Some(now);
        }
    }

    /// Whether this node's own connection or dial holds the pair now (open, or a dial under way).
    pub fn own_busy(&self, key: (u16, SocketAddr)) -> bool {
        self.pairs.get(&key).is_some_and(|p| p.open > 0 || p.pending > 0)
    }

    /// libp2p-tcp moved a reuse dial on `key` to a new port. `own_busy`: this node's own connection or
    /// dial held the pair when the dial started or when the move was seen (two dials of this node's to
    /// one remote at once: the wake race of RESTART-RESTORE-1222, Q3). Then the pair is busy, not
    /// locked: counted, but no lock is recorded (Q3b, 22 Dec 2026). Otherwise as [`Ledger::moved`].
    pub fn moved_from(&mut self, key: (u16, SocketAddr), own_busy: bool, now: u64) {
        if own_busy {
            self.counters.ports_moved += 1;
            self.counters.ports_moved_own += 1;
            return;
        }
        self.moved(key.1, now);
    }

    /// libp2p-tcp moved a reuse dial to `remote` to a new port: the system's refusal figure from now
    /// (a busy pair that is not this node's own, or a lock).
    pub fn moved(&mut self, remote: SocketAddr, now: u64) {
        self.counters.ports_moved += 1;
        self.moved.push_back((remote, now));
        while self.moved.len() > MAX_MOVED {
            self.moved.pop_front();
        }
    }

    pub fn reuse_only(&mut self, remote: SocketAddr, now: u64) {
        if self.reuse_only.len() >= 64 {
            self.reuse_only.retain(|_, until| *until > now);
        }
        self.reuse_only.insert(remote, now + REUSE_ONLY_MS);
    }

    pub fn is_reuse_only(&self, remote: &SocketAddr, now: u64) -> bool {
        self.reuse_only.get(remote).is_some_and(|until| *until > now)
    }

    // ── the TCP punch order ──

    /// A dial of this node's on the pair put its first SYN on the wire at `started` and ended (now)
    /// without any reply.
    pub fn syn_unanswered(&mut self, key: (u16, SocketAddr), started: u64, now: u64) {
        self.pair(key, now).syn_unanswered_at = Some((started.min(now), now));
    }

    /// Something answered on the pair (a connection, a reset): the router's entry for it is no longer
    /// an unanswered SYN's.
    pub fn syn_answered(&mut self, key: (u16, SocketAddr), now: u64) {
        if let Some(p) = self.pairs.get_mut(&key) {
            p.syn_unanswered_at = None;
            p.touched = now;
        }
    }

    /// The order for a TCP punch dial on the pair now: at once while this node's own unanswered SYN
    /// to it still counts, else after the wait. It counts until the earlier of that dial's end +
    /// [`TCP_ORDER_WINDOW_MS`] and its start + this system's [`isn_after_ms`] (the owner's
    /// "Window end per system").
    pub fn tcp_order(&self, key: (u16, SocketAddr), now: u64) -> TcpOrder {
        match self.pairs.get(&key).and_then(|p| p.syn_unanswered_at) {
            Some((started, ended)) if now < self.order_window_end(started, ended) => TcpOrder::First { syn_age_ms: now.saturating_sub(ended) },
            _ => TcpOrder::Waited,
        }
    }

    /// When an unanswered dial that ran from `started` to `ended` stops giving priority.
    pub fn order_window_end(&self, started: u64, ended: u64) -> u64 {
        let by_end = ended.saturating_add(TCP_ORDER_WINDOW_MS);
        match isn_after_ms(self.os) {
            Some(b) => by_end.min(started.saturating_add(b)),
            None => by_end,
        }
    }

    /// Decide the order for a punch dial on the pair, and keep the decision for the outcome line.
    pub fn decide_order(&mut self, key: (u16, SocketAddr), now: u64) -> TcpOrder {
        let o = self.tcp_order(key, now);
        match o {
            TcpOrder::First { .. } => self.counters.order_first += 1,
            TcpOrder::Waited => self.counters.order_waited += 1,
        }
        self.orders.push_back((now, key, o));
        while self.orders.len() > MAX_ORDERS {
            self.orders.pop_front();
        }
        o
    }

    /// The decisions made since `since` for dials to any of `remotes`, oldest first.
    pub fn orders_since(&self, remotes: &[SocketAddr], since: u64) -> Vec<TcpOrder> {
        self.orders.iter().filter(|(at, (_, r), _)| *at >= since && remotes.contains(r)).map(|(_, _, o)| *o).collect()
    }

    /// The answering side's punch dial is about to go to these addresses (the patched DCUtR's hook):
    /// its TCP ones are punch targets for [`PUNCH_TARGET_MS`]. Anything else (QUIC, circuits) is not.
    pub fn punch_targets(&mut self, addrs: &[Multiaddr], now: u64) {
        if self.punch_targets.len() >= MAX_PUNCH_TARGETS {
            self.punch_targets.retain(|_, until| *until > now);
        }
        for s in addrs.iter().filter_map(tcp_socket_addr) {
            if self.punch_targets.len() < MAX_PUNCH_TARGETS || self.punch_targets.contains_key(&s) {
                self.punch_targets.insert(s, now + PUNCH_TARGET_MS);
            }
        }
    }

    pub fn is_punch_target(&self, remote: &SocketAddr, now: u64) -> bool {
        self.punch_targets.get(remote).is_some_and(|until| *until > now)
    }

    // ── streams ──

    /// A stream on the pair opened (dialled or accepted); its id for the calls below.
    pub fn stream_opened(&mut self, key: (u16, SocketAddr), now: u64) -> u64 {
        let p = self.pair(key, now);
        p.open += 1;
        p.refused_at = None;
        p.syn_unanswered_at = None;
        self.next_stream += 1;
        self.streams.insert(self.next_stream, StreamRec { key, eof_at: None, shutdown_at: None });
        self.next_stream
    }

    pub fn stream_eof(&mut self, id: u64, _now: u64) {
        self.next_stream += 1;
        let seq = self.next_stream;
        if let Some(s) = self.streams.get_mut(&id) {
            s.eof_at.get_or_insert(seq);
        }
    }

    pub fn stream_shutdown(&mut self, id: u64, _now: u64) {
        self.next_stream += 1;
        let seq = self.next_stream;
        if let Some(s) = self.streams.get_mut(&id) {
            s.shutdown_at.get_or_insert(seq);
        }
    }

    /// The peer reset the stream (a read or write said the connection was reset, or this node's
    /// shutdown found it no longer connected): the peer's end, like its end-of-stream. A reset leaves
    /// this side no TIME_WAIT, so no lock here. 22 Dec 2026, the router test's lkn-k5-k1 trial 4: the
    /// stopping peer closed its socket with unread data, so its system sent a reset and no FIN; the
    /// stream was dropped with neither an end-of-stream nor a shutdown and was taken for this node's
    /// close.
    pub fn stream_reset(&mut self, id: u64, now: u64) {
        self.stream_eof(id, now);
    }

    /// The stream is gone. This node closed first unless the peer's end-of-stream (or reset) came
    /// before this node's shutdown (a drop with neither counts as this node's close: a lock is
    /// assumed).
    pub fn stream_closed(&mut self, id: u64, now: u64) {
        let Some(s) = self.streams.remove(&id) else { return };
        let we_first = match (s.eof_at, s.shutdown_at) {
            (Some(eof), Some(sd)) => sd < eof,
            (Some(_), None) => false,
            _ => true,
        };
        let p = self.pair(s.key, now);
        p.open = p.open.saturating_sub(1);
        p.closed = Some((now, we_first));
        p.own_close_refused = false;
    }

    /// Who closed the pair's last connection first, if it closed within the last two minutes: `true`
    /// this node, `false` the peer.
    pub fn closed_first(&self, key: (u16, SocketAddr), now: u64) -> Option<bool> {
        self.pairs.get(&key).and_then(|p| p.closed).filter(|(at, _)| now.saturating_sub(*at) <= 125_000).map(|(_, w)| w)
    }

    // ── answers ──

    /// The ledger's answer for a punch dial before any system call: `Some` refuses it.
    pub fn precheck(&self, key: (u16, SocketAddr), now: u64) -> Option<PairRefused> {
        let p = self.pairs.get(&key)?;
        if p.open > 0 {
            return Some(PairRefused::AlreadyConnected);
        }
        if p.pending > 0 {
            return Some(PairRefused::Busy { until: p.pending_until });
        }
        if let (Some((at, true)), Some(lock)) = (p.closed, lockout_after_own_close_ms(self.os)) {
            if now < at + lock {
                return Some(PairRefused::LockedOut { until: at + lock, why: LockWhy::ClosedHere });
            }
        }
        None
    }

    /// The system refused a punch dial on the pair just now: recorded, and what the ledger can say
    /// about it.
    pub fn explain_refusal(&mut self, key: (u16, SocketAddr), now: u64) -> PairRefused {
        if let Some(r) = self.precheck(key, now) {
            return r;
        }
        let refusal = lockout_after_refusal_ms(self.os);
        if let Some((at, we_first)) = self.pairs.get(&key).and_then(|p| p.closed) {
            if !we_first && now < at + PEER_CLOSE_FREE_MS {
                return PairRefused::LockedOut { until: at + PEER_CLOSE_FREE_MS, why: LockWhy::ClosedByPeer };
            }
            // Linux without TCP timestamps (or a system whose own lock is longer than measured):
            // counted from the close, and kept, so the pair's lock end ([`Ledger::lock_since`], the
            // outcome line's `tcp_lock`, work item C's lockout round) says the same (22 Dec 2026).
            if we_first && now < at + refusal {
                if let Some(p) = self.pairs.get_mut(&key) {
                    p.own_close_refused = true;
                }
                return PairRefused::LockedOut { until: at + refusal, why: LockWhy::ClosedHere };
            }
        }
        self.refused(key, now);
        let at = self.pairs.get(&key).and_then(|p| p.refused_at).unwrap_or(now);
        PairRefused::LockedOut { until: at + refusal, why: LockWhy::Refused }
    }

    /// When the pair is expected free, and why (the home's restore, and work item C's round after an
    /// "in use" failure). `None`: free now as far as the ledger knows.
    pub fn lock(&self, key: (u16, SocketAddr), now: u64) -> Option<(u64, LockWhy)> {
        self.lock_since(key, now).map(|(until, why, _)| (until, why))
    }

    /// [`Ledger::lock`], with when what locks the pair happened.
    pub fn lock_since(&self, key: (u16, SocketAddr), now: u64) -> Option<(u64, LockWhy, u64)> {
        let refusal = lockout_after_refusal_ms(self.os);
        let mut best: Option<(u64, LockWhy, u64)> = None;
        let mut take = |until: u64, why: LockWhy, since: u64| {
            if until > now && best.is_none_or(|(b, _, _)| until > b) {
                best = Some((until, why, since));
            }
        };
        if let Some(p) = self.pairs.get(&key) {
            if p.pending > 0 {
                take(p.pending_until, LockWhy::Busy, p.pending_until.saturating_sub(PENDING_MS));
            }
            match p.closed {
                Some((at, true)) => {
                    // This system's own-close figure (macOS 33 s, Windows 125 s), or, where none is
                    // assumed (Linux), the refusal figure (66 s) once the system refused the pair
                    // inside it ([`Ledger::explain_refusal`]).
                    let seen = p.own_close_refused.then_some(refusal);
                    if let Some(l) = lockout_after_own_close_ms(self.os).max(seen) {
                        take(at + l, LockWhy::ClosedHere, at);
                    }
                }
                Some((at, false)) => take(at + PEER_CLOSE_FREE_MS, LockWhy::ClosedByPeer, at),
                None => {}
            }
            if let Some(at) = p.refused_at {
                take(at + refusal, LockWhy::Refused, at);
            }
        }
        if let Some((_, at)) = self.moved.iter().rev().find(|(r, _)| *r == key.1) {
            take(at + refusal, LockWhy::MovedPort, *at);
        }
        best
    }

    /// The pair from the listening port a reuse dial to `remote` would bind.
    pub fn view(&self, remote: SocketAddr, now: u64) -> PairView {
        let listen_port = self.listen_port_for(&remote.ip());
        let Some(port) = listen_port else { return PairView { listen_port, open: false, lock: None, lock_since: None } };
        let key = (port, remote);
        let open = self.pairs.get(&key).is_some_and(|p| p.open > 0);
        let lock = if open { None } else { self.lock_since(key, now) };
        PairView { listen_port, open, lock: lock.map(|(u, w, _)| (u, w)), lock_since: lock.map(|(_, _, s)| s) }
    }

    /// Forget what no longer matters (pairs with nothing open or under way whose locks ended 5 s ago).
    pub fn prune(&mut self, now: u64) {
        let keep = lockout_after_refusal_ms(self.os).max(lockout_after_own_close_ms(self.os).unwrap_or(0)) + 5_000;
        self.pairs.retain(|_, p| {
            p.open > 0 || p.pending > 0 || now.saturating_sub(p.touched) < keep || p.syn_unanswered_at.is_some_and(|(_, t)| now.saturating_sub(t) < TCP_ORDER_WINDOW_MS)
        });
        self.punch_targets.retain(|_, until| *until > now);
        while self.moved.front().is_some_and(|(_, at)| now.saturating_sub(*at) > MOVED_KEEP_MS) {
            self.moved.pop_front();
        }
        self.reuse_only.retain(|_, until| *until > now);
    }

    pub fn pair_count(&self) -> usize {
        self.pairs.len()
    }

    /// Every stored time moved by `delta` ms (the clock was swapped: ages stay).
    pub fn shift_time(&mut self, delta: i64) {
        let s = |t: u64| (t as i64).saturating_add(delta).max(0) as u64;
        for p in self.pairs.values_mut() {
            p.pending_until = s(p.pending_until);
            p.touched = s(p.touched);
            p.closed = p.closed.map(|(t, w)| (s(t), w));
            p.refused_at = p.refused_at.map(s);
            p.syn_unanswered_at = p.syn_unanswered_at.map(|(a, b)| (s(a), s(b)));
        }
        for o in self.orders.iter_mut() {
            o.0 = s(o.0);
        }
        for u in self.punch_targets.values_mut() {
            *u = s(*u);
        }
        for m in self.moved.iter_mut() {
            m.1 = s(m.1);
        }
        for u in self.reuse_only.values_mut() {
            *u = s(*u);
        }
    }
}

// ── the shared guard ──

/// The ledger, shared by the TCP transport and the event loop, with its clock.
pub struct TcpGuard {
    inner: Mutex<(Ledger, Arc<dyn Clock>)>,
}

impl std::fmt::Debug for TcpGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TcpGuard")
    }
}

impl TcpGuard {
    pub fn new(os: Os) -> Arc<TcpGuard> {
        Arc::new(TcpGuard { inner: Mutex::new((Ledger::new(os), Arc::new(crate::punch::SystemClock))) })
    }

    /// Run `f` on the ledger with the time now (ms, punch clock).
    pub fn with<R>(&self, f: impl FnOnce(&mut Ledger, u64) -> R) -> R {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now = g.1.now_mono_ms();
        f(&mut g.0, now)
    }

    /// The clock from now on (the tests' hook); stored times move with it.
    pub fn set_clock(&self, clock: Arc<dyn Clock>) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let delta = clock.now_mono_ms() as i64 - g.1.now_mono_ms() as i64;
        g.0.shift_time(delta);
        g.1 = clock;
    }
}

static NODES: Mutex<Vec<(PeerId, Weak<TcpGuard>)>> = Mutex::new(Vec::new());

/// A guard for the node `me` builds (its TCP transport gets it), found again by [`registered`] from
/// its event loop.
pub fn register(me: PeerId, os: Os) -> Arc<TcpGuard> {
    let guard = TcpGuard::new(os);
    let mut nodes = NODES.lock().unwrap_or_else(|e| e.into_inner());
    nodes.retain(|(p, w)| *p != me && w.strong_count() > 0);
    nodes.push((me, Arc::downgrade(&guard)));
    guard
}

/// The guard [`register`] made for `me` (`None` with work item D off).
pub fn registered(me: &PeerId) -> Option<Arc<TcpGuard>> {
    NODES.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(p, _)| p == me).and_then(|(_, w)| w.upgrade())
}

// ── the stream ──

/// libp2p-tcp's stream, followed in the ledger when it is on a listening port.
pub struct Tracked {
    inner: libp2p::tcp::tokio::TcpStream,
    rec: Option<(Arc<TcpGuard>, u64)>,
}

impl std::fmt::Debug for Tracked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tracked").field("stream", &self.inner).field("tracked", &self.rec.is_some()).finish()
    }
}

impl Tracked {
    pub fn untracked(inner: libp2p::tcp::tokio::TcpStream) -> Tracked {
        Tracked { inner, rec: None }
    }

    /// The system's stream.
    pub fn get_ref(&self) -> &tokio::net::TcpStream {
        &self.inner.0
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        if let Some((g, id)) = self.rec.take() {
            g.with(|l, now| l.stream_closed(id, now));
        }
    }
}

/// An error that says the peer reset the connection (its system sent a reset: no FIN of its own, so
/// this side keeps no TIME_WAIT): `ConnectionReset`, and `BrokenPipe` (a write after the reset was
/// already reported elsewhere).
fn peer_reset(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::ConnectionReset | io::ErrorKind::BrokenPipe)
}

impl Tracked {
    /// A read or write ended in `r`: a reset is the peer's end (22 Dec 2026, see [`Ledger::stream_reset`]).
    fn note<T>(&self, r: &Poll<io::Result<T>>) {
        if let (Poll::Ready(Err(e)), Some((g, id))) = (r, &self.rec) {
            if peer_reset(e) {
                g.with(|l, now| l.stream_reset(*id, now));
            }
        }
    }
}

impl futures::AsyncRead for Tracked {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut [u8]) -> Poll<io::Result<usize>> {
        let r = Pin::new(&mut self.inner).poll_read(cx, buf);
        if let (Poll::Ready(Ok(0)), false, Some((g, id))) = (&r, buf.is_empty(), &self.rec) {
            g.with(|l, now| l.stream_eof(*id, now));
        }
        self.note(&r);
        r
    }
}

impl futures::AsyncWrite for Tracked {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<io::Result<usize>> {
        let r = Pin::new(&mut self.inner).poll_write(cx, buf);
        self.note(&r);
        r
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let r = Pin::new(&mut self.inner).poll_flush(cx);
        self.note(&r);
        r
    }

    fn poll_close(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let r = Pin::new(&mut self.inner).poll_close(cx);
        if let Some((g, id)) = &self.rec {
            // A shutdown that finds the connection already reset (`NotConnected`: the system had
            // nothing left to send a FIN on) is the peer's end, not this node's close.
            match &r {
                Poll::Ready(Err(e)) if peer_reset(e) || e.kind() == io::ErrorKind::NotConnected => g.with(|l, now| l.stream_reset(*id, now)),
                _ => g.with(|l, now| l.stream_shutdown(*id, now)),
            }
        }
        r
    }

    fn poll_write_vectored(mut self: Pin<&mut Self>, cx: &mut Context<'_>, bufs: &[io::IoSlice<'_>]) -> Poll<io::Result<usize>> {
        let r = Pin::new(&mut self.inner).poll_write_vectored(cx, bufs);
        self.note(&r);
        r
    }
}

/// The local and remote socket of a TCP transport's stream (the transport notes a dial's for work item
/// A's book).
pub trait TcpSockets {
    fn sockets(&self) -> io::Result<(SocketAddr, SocketAddr)>;
}

impl TcpSockets for libp2p::tcp::tokio::TcpStream {
    fn sockets(&self) -> io::Result<(SocketAddr, SocketAddr)> {
        Ok((self.0.local_addr()?, self.0.peer_addr()?))
    }
}

impl TcpSockets for Tracked {
    fn sockets(&self) -> io::Result<(SocketAddr, SocketAddr)> {
        self.inner.sockets()
    }
}

/// `stream`, followed in the ledger if its local port is a listening port.
fn track(guard: &Arc<TcpGuard>, stream: libp2p::tcp::tokio::TcpStream) -> Tracked {
    let (Ok(local), Ok(remote)) = (stream.0.local_addr(), stream.0.peer_addr()) else { return Tracked::untracked(stream) };
    let id = guard.with(|l, now| {
        let listening = l.listen.values().flatten().any(|(_, p)| *p == local.port());
        listening.then(|| l.stream_opened((local.port(), remote), now))
    });
    Tracked { inner: stream, rec: id.map(|id| (guard.clone(), id)) }
}

/// Clears a dial's "under way" mark however its future ends (a timeout drops it).
struct PendingMark {
    guard: Arc<TcpGuard>,
    key: Option<(u16, SocketAddr)>,
}

impl Drop for PendingMark {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            self.guard.with(|l, now| l.dial_ended(key, now));
        }
    }
}

fn in_use_kind(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::AddrInUse | io::ErrorKind::AddrNotAvailable)
}

/// TCP punch order: follows one connect from the listening port and records, when it ends, whether
/// its SYN went unanswered. "On the wire" = the system accepted the connect and it is in progress (the
/// first poll was pending); a refusal the system gives at once (`AddrInUse` on macOS,
/// `AddrNotAvailable` on Linux) never got that far. It ended unanswered when it was dropped while in
/// progress (the 8 s connect timeout, the punch's attempt timeout, or the dial given up because
/// another address connected) or timed out. A connection or a reset is a reply; a refusal "in use"
/// that Windows reports only after the wait for writable is a local refusal and never counts; any other
/// error (an ICMP-reported unreachable, …) is not counted either.
struct SynWatch {
    guard: Arc<TcpGuard>,
    key: (u16, SocketAddr),
    on_wire: bool,
    settled: bool,
    /// When the connect was first polled (its first SYN), ms on the punch clock.
    started: u64,
}

impl SynWatch {
    fn new(guard: Arc<TcpGuard>, key: (u16, SocketAddr)) -> SynWatch {
        let started = guard.with(|_, now| now);
        SynWatch { guard, key, on_wire: false, settled: false, started }
    }

    async fn connect<F>(&mut self, connect: F) -> io::Result<libp2p::tcp::tokio::TcpStream>
    where
        F: std::future::Future<Output = io::Result<libp2p::tcp::tokio::TcpStream>>,
    {
        let mut connect = std::pin::pin!(connect);
        let on_wire = &mut self.on_wire;
        let result = futures::future::poll_fn(|cx| {
            let p = connect.as_mut().poll(cx);
            if p.is_pending() {
                *on_wire = true;
            }
            p
        })
        .await;
        match &result {
            Ok(_) => self.answered(),
            Err(e) if matches!(e.kind(), io::ErrorKind::ConnectionRefused | io::ErrorKind::ConnectionReset) => self.answered(),
            Err(e) if e.kind() == io::ErrorKind::TimedOut && self.on_wire => {} // unanswered: recorded at the drop
            Err(_) => self.settled = true,
        }
        result
    }

    fn answered(&mut self) {
        self.settled = true;
        let key = self.key;
        self.guard.with(|l, now| l.syn_answered(key, now));
    }
}

impl Drop for SynWatch {
    fn drop(&mut self) {
        if self.on_wire && !self.settled {
            let (key, started) = (self.key, self.started);
            self.guard.with(|l, now| l.syn_unanswered(key, started, now));
        }
    }
}

/// A punch's TCP dial from `port` to `remote`, with libp2p-tcp 0.42's socket set-up
/// (`Config::create_socket` with OpenHydra's `nodelay(true)` and `PortUse::Reuse`, `Transport::dial`,
/// `provider::tokio::new_stream`) minus its move to a new port: `SO_REUSEADDR`, `SO_REUSEPORT` on Unix
/// (nothing else on Windows), `IPV6_V6ONLY` for IPv6, `TCP_NODELAY`, non-blocking, bound to the
/// unspecified address of the family on the listening port; tokio waits for writable and reads
/// `SO_ERROR` (where Windows reports a busy pair).
async fn connect_from(port: u16, remote: SocketAddr) -> io::Result<libp2p::tcp::tokio::TcpStream> {
    use socket2::{Domain, Protocol as SockProtocol, Socket, Type};
    let socket = Socket::new(Domain::for_address(remote), Type::STREAM, Some(SockProtocol::TCP))?;
    if remote.is_ipv6() {
        socket.set_only_v6(true)?;
    }
    socket.set_nodelay(true)?;
    socket.set_reuse_address(true)?;
    #[cfg(all(unix, not(any(target_os = "solaris", target_os = "illumos"))))]
    socket.set_reuse_port(true)?;
    socket.set_nonblocking(true)?;
    let bind = if remote.is_ipv4() { SocketAddr::new(Ipv4Addr::UNSPECIFIED.into(), port) } else { SocketAddr::new(Ipv6Addr::UNSPECIFIED.into(), port) };
    socket.bind(&bind.into())?;
    let std_stream: std::net::TcpStream = socket.into();
    let stream = tokio::net::TcpSocket::from_std_stream(std_stream).connect(remote).await?;
    Ok(libp2p::tcp::tokio::TcpStream(stream))
}

// ── the transport ──

/// libp2p-tcp's transport with the guard around it (see the module notes).
pub struct PairGuard {
    inner: libp2p::tcp::tokio::Transport,
    guard: Arc<TcpGuard>,
}

impl PairGuard {
    pub fn new(inner: libp2p::tcp::tokio::Transport, guard: Arc<TcpGuard>) -> PairGuard {
        PairGuard { inner, guard }
    }
}

impl libp2p::core::Transport for PairGuard {
    type Output = Tracked;
    type Error = io::Error;
    type ListenerUpgrade = BoxFuture<'static, io::Result<Tracked>>;
    type Dial = BoxFuture<'static, io::Result<Tracked>>;

    fn listen_on(&mut self, id: ListenerId, addr: Multiaddr) -> Result<(), TransportError<Self::Error>> {
        self.inner.listen_on(id, addr)
    }

    fn remove_listener(&mut self, id: ListenerId) -> bool {
        self.inner.remove_listener(id)
    }

    fn dial(&mut self, addr: Multiaddr, opts: DialOpts) -> Result<Self::Dial, TransportError<Self::Error>> {
        let guard = self.guard.clone();
        let remote = tcp_socket_addr(&addr);
        let (port, punch) = match remote {
            Some(r) => guard.with(|l, now| {
                let port = (opts.port_use == PortUse::Reuse).then(|| l.listen_port_for(&r.ip())).flatten();
                (port, opts.role == Endpoint::Listener || l.is_reuse_only(&r, now))
            }),
            None => (None, false),
        };
        if let (Some(remote), Some(port), true) = (remote, port, punch) {
            // A punch: the ledger first, then the guard's own dial from the listening port.
            let key = (port, remote);
            if let Some(r) = guard.with(|l, now| l.precheck(key, now)) {
                guard.with(|l, _| match r {
                    PairRefused::AlreadyConnected => l.counters.refused_already_connected += 1,
                    PairRefused::Busy { .. } => l.counters.refused_busy += 1,
                    PairRefused::LockedOut { .. } => l.counters.refused_locked += 1,
                });
                tracing::debug!(%remote, port, refused = %r, "tcp guard: punch dial refused from the ledger");
                return Ok(async move { Err(r.into_io()) }.boxed());
            }
            // The TCP punch order: at once, or after the wait (see the module notes).
            let order = guard.with(|l, now| {
                l.dial_started(key, now);
                l.counters.own_dials += 1;
                l.decide_order(key, now)
            });
            let mark = PendingMark { guard: guard.clone(), key: Some(key) };
            return Ok(async move {
                order.wait(true).await;
                let mut watch = SynWatch::new(guard.clone(), key);
                let result = watch.connect(connect_from(port, remote)).await;
                drop(watch);
                drop(mark);
                match result {
                    Ok(stream) => Ok(track(&guard, stream)),
                    Err(e) if in_use_kind(&e) => {
                        let r = guard.with(|l, now| {
                            l.counters.refused_by_system += 1;
                            l.explain_refusal(key, now)
                        });
                        tracing::debug!(%remote, port, error = %e, refused = %r, "tcp guard: the system refused a punch dial");
                        Err(r.into_io())
                    }
                    Err(e) => Err(e),
                }
            }
            .boxed());
        }
        // The answering side's punch dial (the patched DCUtR named its addresses just now): the TCP punch
        // order, then a connect from the listening port with libp2p-tcp's socket, so the guard sees
        // whether its SYN went out on the pair and whether it was answered. Where the system refuses
        // the pair with `AddrNotAvailable` (Linux), libp2p-tcp's own dial runs, which moves it to a new
        // port exactly as before; any other refusal is returned as libp2p-tcp would return it.
        let answering = match (remote, port) {
            (Some(r), Some(_)) => opts.port_use == PortUse::Reuse && guard.with(|l, now| l.is_punch_target(&r, now)),
            _ => false,
        };
        if let (Some(remote), Some(port), true) = (remote, port, answering) {
            let key = (port, remote);
            let fallback = self.inner.dial(addr, opts)?;
            let order = guard.with(|l, now| {
                l.dial_started(key, now);
                l.counters.own_dials += 1;
                l.decide_order(key, now)
            });
            let mark = PendingMark { guard: guard.clone(), key: Some(key) };
            return Ok(async move {
                order.wait(false).await;
                let mut watch = SynWatch::new(guard.clone(), key);
                let result = watch.connect(connect_from(port, remote)).await;
                drop(watch);
                drop(mark);
                match result {
                    Ok(stream) => Ok(track(&guard, stream)),
                    // Recorded as the ordinary path records libp2p-tcp's dial: a move when it connects
                    // from a new port, a refusal when it ends refused.
                    Err(e) if e.kind() == io::ErrorKind::AddrNotAvailable => match fallback.await {
                        Ok(stream) => {
                            if stream.0.local_addr().is_ok_and(|local| local.port() != port) {
                                guard.with(|l, now| l.moved(remote, now));
                                tracing::debug!(%remote, port, "tcp guard: libp2p-tcp dialled from a new port (the pair was busy)");
                            }
                            Ok(track(&guard, stream))
                        }
                        Err(e) => {
                            if in_use_kind(&e) {
                                guard.with(|l, now| l.refused(key, now));
                            }
                            Err(e)
                        }
                    },
                    Err(e) => {
                        if in_use_kind(&e) {
                            guard.with(|l, now| l.refused(key, now));
                        }
                        Err(e)
                    }
                }
            }
            .boxed());
        }
        // Any other dial: libp2p-tcp's, watched. Whether this node already held the pair (its own
        // connection or dial) is noted at the start: a move then is not a lock (Q3b).
        let dial = self.inner.dial(addr, opts)?;
        let key = remote.zip(port).map(|(r, p)| (p, r));
        let busy_before = key.is_some_and(|key| {
            guard.with(|l, now| {
                let busy = l.own_busy(key);
                l.dial_started(key, now);
                busy
            })
        });
        let mark = PendingMark { guard: guard.clone(), key };
        Ok(async move {
            let result = dial.await;
            drop(mark);
            match result {
                Ok(stream) => {
                    if let (Some((port, remote)), Ok(local)) = (key, stream.0.local_addr()) {
                        if local.port() != port {
                            let own = guard.with(|l, now| {
                                let own = busy_before || l.own_busy((port, remote));
                                l.moved_from((port, remote), own, now);
                                own
                            });
                            tracing::debug!(%remote, port, local_port = local.port(), own, "tcp guard: libp2p-tcp dialled from a new port (the pair was busy)");
                        }
                    }
                    Ok(track(&guard, stream))
                }
                Err(e) => {
                    if let (Some(key), true) = (key, in_use_kind(&e)) {
                        guard.with(|l, now| l.refused(key, now));
                    }
                    Err(e)
                }
            }
        }
        .boxed())
    }

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<TransportEvent<Self::ListenerUpgrade, Self::Error>> {
        let this = self.get_mut();
        let ev = match Pin::new(&mut this.inner).poll(cx) {
            Poll::Ready(ev) => ev,
            Poll::Pending => return Poll::Pending,
        };
        let guard = this.guard.clone();
        match &ev {
            TransportEvent::NewAddress { listener_id, listen_addr } => guard.with(|l, _| l.listen_added(*listener_id, listen_addr)),
            TransportEvent::AddressExpired { listener_id, listen_addr } => guard.with(|l, _| l.listen_expired(*listener_id, listen_addr)),
            TransportEvent::ListenerClosed { listener_id, .. } => guard.with(|l, _| l.listener_closed(*listener_id)),
            _ => {}
        }
        Poll::Ready(ev.map_upgrade(move |upgrade| async move { upgrade.await.map(|s| track(&guard, s)) }.boxed()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: &str = "203.0.113.7:4001";

    fn remote() -> SocketAddr {
        R.parse().unwrap()
    }

    fn listening(os: Os) -> (Ledger, (u16, SocketAddr)) {
        let mut l = Ledger::new(os);
        l.listen_added(ListenerId::next(), &"/ip4/192.168.0.3/tcp/4112".parse().unwrap());
        l.listen_added(ListenerId::next(), &"/ip4/127.0.0.1/tcp/4112".parse().unwrap());
        (l, (4112, remote()))
    }

    const ALL: [Os; 3] = [Os::MacOs, Os::Windows, Os::Linux];

    #[test]
    fn the_listening_port_follows_libp2p_tcps_rule() {
        let (l, _) = listening(Os::Linux);
        assert_eq!(l.listen_port_for(&remote().ip()), Some(4112));
        assert_eq!(l.listen_port_for(&"127.0.0.1".parse().unwrap()), Some(4112));
        assert_eq!(l.listen_port_for(&"2001:db8::1".parse().unwrap()), None, "no IPv6 listener");
        assert_eq!(l.listen_port_v4(), Some(4112));
        let mut l = Ledger::new(Os::Linux);
        let id = ListenerId::next();
        l.listen_added(id, &"/ip4/127.0.0.1/tcp/5000".parse().unwrap());
        assert_eq!(l.listen_port_for(&remote().ip()), None, "a loopback listener serves only loopback dials");
        l.listener_closed(id);
        assert_eq!(l.listen_port_for(&"127.0.0.1".parse().unwrap()), None);
        assert_eq!(tcp_socket_addr(&"/ip6/2001:db8::1/tcp/9/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb".parse().unwrap()), Some("[2001:db8::1]:9".parse().unwrap()));
        assert_eq!(tcp_socket_addr(&"/ip4/1.2.3.4/udp/9/quic-v1".parse().unwrap()), None);
        assert_eq!(tcp_socket_addr(&"/dns4/a.example/tcp/9".parse().unwrap()), None);
    }

    #[test]
    fn an_open_or_pending_pair_is_refused_on_every_system() {
        for os in ALL {
            let (mut l, key) = listening(os);
            assert_eq!(l.precheck(key, 0), None);
            l.dial_started(key, 1_000);
            assert_eq!(l.precheck(key, 1_500), Some(PairRefused::Busy { until: 1_000 + PENDING_MS }));
            assert_eq!(l.lock(key, 1_500), Some((1_000 + PENDING_MS, LockWhy::Busy)));
            l.dial_ended(key, 2_000);
            let id = l.stream_opened(key, 2_000);
            assert_eq!(l.precheck(key, 2_100), Some(PairRefused::AlreadyConnected), "{os:?}");
            assert!(l.view(remote(), 2_100).open);
            l.stream_closed(id, 3_000);
            assert!(!l.view(remote(), 3_000).open);
        }
    }

    #[test]
    fn this_nodes_own_close_locks_the_pair_per_system() {
        for (os, lock) in [(Os::MacOs, Some(33_000)), (Os::Windows, Some(125_000)), (Os::Linux, None)] {
            let (mut l, key) = listening(os);
            let id = l.stream_opened(key, 0);
            l.stream_shutdown(id, 10_000);
            l.stream_eof(id, 10_050);
            l.stream_closed(id, 10_060);
            assert_eq!(l.closed_first(key, 10_100), Some(true));
            match lock {
                Some(ms) => {
                    let until = 10_060 + ms;
                    assert_eq!(l.precheck(key, until - 1), Some(PairRefused::LockedOut { until, why: LockWhy::ClosedHere }), "{os:?}");
                    assert_eq!(l.precheck(key, until), None, "{os:?}: free when the lock ends");
                    assert_eq!(l.view(remote(), until - 1).lock, Some((until, LockWhy::ClosedHere)));
                }
                None => {
                    // Linux: no lock assumed; a refusal (timestamps off) counts from the close: + 66 s.
                    assert_eq!(l.precheck(key, 10_100), None, "{os:?}");
                    assert_eq!(l.view(remote(), 10_100).lock, None);
                    assert_eq!(l.explain_refusal(key, 11_000), PairRefused::LockedOut { until: 10_060 + 66_000, why: LockWhy::ClosedHere });
                }
            }
        }
    }

    #[test]
    fn the_peers_close_first_assumes_no_lock() {
        for os in ALL {
            let (mut l, key) = listening(os);
            let id = l.stream_opened(key, 0);
            l.stream_eof(id, 5_000);
            l.stream_shutdown(id, 5_010);
            l.stream_closed(id, 5_020);
            assert_eq!(l.closed_first(key, 5_100), Some(false));
            assert_eq!(l.precheck(key, 5_100), None, "{os:?}: nothing refused in advance");
            // A refusal right after (LAST_ACK): explained by that close, not a full lock.
            assert_eq!(l.explain_refusal(key, 5_100), PairRefused::LockedOut { until: 5_020 + PEER_CLOSE_FREE_MS, why: LockWhy::ClosedByPeer });
            // Later, a refusal with nothing to explain it.
            let fig = lockout_after_refusal_ms(os);
            assert_eq!(l.explain_refusal(key, 9_000), PairRefused::LockedOut { until: 9_000 + fig, why: LockWhy::Refused });
        }
    }

    #[test]
    fn a_drop_without_shutdown_or_end_of_stream_counts_as_this_nodes_close() {
        let (mut l, key) = listening(Os::MacOs);
        let id = l.stream_opened(key, 0);
        l.stream_closed(id, 100);
        assert_eq!(l.closed_first(key, 200), Some(true));
    }

    #[test]
    fn a_refusal_after_this_nodes_own_close_carries_the_lock_end_per_system() {
        // 22 Dec 2026 (the router test's lkn-k5-k1, after-2 trial 4): on Linux the refusal was explained
        // as this node's own close, but the pair's lock had no end, so the outcome line had no
        // `tcp_lock` and work item C's lockout round had nothing to go by. Close at 10 s, a refused
        // punch dial 10 s before the lock would end.
        for (os, fig) in [(Os::MacOs, 33_000), (Os::Windows, 125_000), (Os::Linux, 66_000)] {
            let (mut l, key) = listening(os);
            let close = 10_000;
            let id = l.stream_opened(key, 0);
            l.stream_shutdown(id, close);
            l.stream_eof(id, close + 40);
            l.stream_closed(id, close + 50);
            let (close, until) = (close + 50, close + 50 + fig);
            let at = until - 10_000;
            if os == Os::Linux {
                assert_eq!(l.precheck(key, at), None, "Linux: no lock assumed in advance, the dial goes to the system");
                assert_eq!(l.view(remote(), at).lock, None, "nothing known before the system refuses");
            }
            assert_eq!(l.explain_refusal(key, at), PairRefused::LockedOut { until, why: LockWhy::ClosedHere }, "{os:?}");
            let v = l.view(remote(), at);
            assert_eq!((v.lock, v.lock_since), (Some((until, LockWhy::ClosedHere)), Some(close)), "{os:?}: the same end as the refusal");
            assert_eq!(l.view(remote(), until - 1).lock, Some((until, LockWhy::ClosedHere)), "{os:?}");
            assert_eq!(l.view(remote(), until).lock, None, "{os:?}: free when it ends");
            assert_eq!(l.precheck(key, until), None, "{os:?}");
            // A new connection's close starts afresh (Linux: no lock assumed again).
            let id = l.stream_opened(key, until + 1_000);
            l.stream_shutdown(id, until + 2_000);
            l.stream_closed(id, until + 2_010);
            let expect = (os != Os::Linux).then_some((until + 2_010 + fig, LockWhy::ClosedHere));
            assert_eq!(l.view(remote(), until + 3_000).lock, expect, "{os:?}");
        }
        // Linux, a refusal after the close's 66 s: the refusal's own lock, as before.
        let (mut l, key) = listening(Os::Linux);
        let id = l.stream_opened(key, 0);
        l.stream_closed(id, 1_000);
        assert_eq!(l.explain_refusal(key, 70_000), PairRefused::LockedOut { until: 70_000 + 66_000, why: LockWhy::Refused });
        assert_eq!(l.view(remote(), 70_000).lock, Some((136_000, LockWhy::Refused)));
    }

    #[test]
    fn after_the_peers_close_a_refusal_is_explained_as_before() {
        // Unchanged by the fix above: inside 1.1 s the peer's close, later a refusal of its own.
        for os in ALL {
            let fig = lockout_after_refusal_ms(os);
            let (mut l, key) = listening(os);
            let id = l.stream_opened(key, 0);
            l.stream_eof(id, 5_000);
            l.stream_shutdown(id, 5_010);
            l.stream_closed(id, 5_020);
            assert_eq!(l.view(remote(), 5_100).lock, Some((5_020 + PEER_CLOSE_FREE_MS, LockWhy::ClosedByPeer)));
            let at = 5_020 + 36_000;
            assert_eq!(l.precheck(key, at), None);
            assert_eq!(l.explain_refusal(key, at), PairRefused::LockedOut { until: at + fig, why: LockWhy::Refused }, "{os:?}");
            let v = l.view(remote(), at + 1);
            assert_eq!((v.lock, v.lock_since), (Some((at + fig, LockWhy::Refused)), Some(at)), "{os:?}");
        }
    }

    #[test]
    fn a_reset_by_the_peer_is_the_peers_close() {
        // 22 Dec 2026 (lkn-k5-k1, after-2 trial 4, both captures): the stopping consumer closed its
        // socket with unread data, its system sent a reset and no FIN, and the provider's stream was
        // dropped with neither an end-of-stream nor a shutdown: taken for the provider's own close.
        for os in ALL {
            let (mut l, key) = listening(os);
            let id = l.stream_opened(key, 0);
            l.stream_reset(id, 1_000);
            l.stream_closed(id, 1_000);
            assert_eq!(l.closed_first(key, 1_100), Some(false), "{os:?}: a reset alone");
            assert_eq!(l.precheck(key, 1_100), None, "{os:?}");
            // This node's shutdown that came after the reset (it found the connection gone).
            let id = l.stream_opened(key, 2_000);
            l.stream_reset(id, 3_000);
            l.stream_shutdown(id, 3_000);
            l.stream_closed(id, 3_000);
            assert_eq!(l.closed_first(key, 3_100), Some(false), "{os:?}: reset, then our shutdown");
            // This node's FIN first, then the peer's reset: this node's close, as before.
            let id = l.stream_opened(key, 4_000);
            l.stream_shutdown(id, 5_000);
            l.stream_reset(id, 5_000);
            l.stream_closed(id, 5_000);
            assert_eq!(l.closed_first(key, 5_100), Some(true), "{os:?}: our shutdown, then a reset");
        }
    }

    #[test]
    fn an_unexplained_refusal_keeps_its_first_time() {
        for (os, fig) in [(Os::MacOs, 33_000), (Os::Linux, 66_000), (Os::Windows, 125_000)] {
            let (mut l, key) = listening(os);
            assert_eq!(l.explain_refusal(key, 1_000), PairRefused::LockedOut { until: 1_000 + fig, why: LockWhy::Refused });
            assert_eq!(l.explain_refusal(key, 20_000), PairRefused::LockedOut { until: 1_000 + fig, why: LockWhy::Refused }, "{os:?}: the first refusal counts");
            assert_eq!(l.view(remote(), 20_000).lock, Some((1_000 + fig, LockWhy::Refused)));
            assert_eq!(l.view(remote(), 20_000).lock_since, Some(1_000), "the first refusal is the lock's origin");
            assert_eq!(l.view(remote(), 1_000 + fig).lock, None);
            // A connection on the pair ends the refused spell.
            let id = l.stream_opened(key, 1_000 + fig);
            l.stream_eof(id, 1_000 + fig + 5);
            l.stream_closed(id, 1_000 + fig + 10);
            assert_eq!(l.view(remote(), 1_000 + fig + 10_000).lock, None);
        }
    }

    #[test]
    fn a_move_to_a_new_port_is_a_refusal_for_the_restore() {
        let (mut l, key) = listening(Os::Linux);
        l.moved(remote(), 2_000);
        assert_eq!(l.view(remote(), 3_000).lock, Some((2_000 + 66_000, LockWhy::MovedPort)));
        assert_eq!(l.precheck(key, 3_000), None, "not a refusal of a punch in advance");
        assert_eq!(l.counters.ports_moved, 1);
        l.prune(2_000 + MOVED_KEEP_MS + 1);
        assert_eq!(l.view(remote(), 2_000 + MOVED_KEEP_MS + 1).lock, None);
    }

    /// Q3b (22 Dec 2026): a move because this node's own connection or dial held the pair (two dials of
    /// its own to one remote at once, the wake race) is not a lock; a move with the pair not held by
    /// this node still is (the system's refusal figure).
    #[test]
    fn a_move_caused_by_this_nodes_own_dial_or_connection_is_not_a_lock() {
        for os in [Os::Linux, Os::MacOs, Os::Windows] {
            // A dial of this node's under way on the pair: a second dial moved.
            let (mut l, key) = listening(os);
            l.dial_started(key, 1_000);
            assert!(l.own_busy(key));
            l.moved_from(key, l.own_busy(key), 1_001);
            assert_eq!(l.view(remote(), 1_002).lock, Some((1_000 + PENDING_MS, LockWhy::Busy)), "{os:?}: busy while the first dial runs, no move lock");
            l.dial_ended(key, 1_050);
            let id = l.stream_opened(key, 1_050);
            assert_eq!((l.counters.ports_moved, l.counters.ports_moved_own), (1, 1));
            // Its connection open: another move is not a lock either, and when it closes (the peer
            // first) nothing of the moves is left.
            l.moved_from(key, l.own_busy(key), 2_000);
            l.stream_eof(id, 3_000);
            l.stream_closed(id, 3_000);
            assert_eq!(l.view(remote(), 4_200).lock, None, "{os:?}: no 66 s lock from the moves");
            assert_eq!((l.counters.ports_moved, l.counters.ports_moved_own), (2, 2));
            // Nothing of this node's on the pair: a move is the refusal figure, as before.
            let (mut l, key) = listening(os);
            assert!(!l.own_busy(key));
            l.moved_from(key, false, 5_000);
            assert_eq!(l.view(remote(), 5_001).lock, Some((5_000 + lockout_after_refusal_ms(os), LockWhy::MovedPort)));
            assert_eq!((l.counters.ports_moved, l.counters.ports_moved_own), (1, 0));
        }
    }

    #[test]
    fn reuse_only_targets_expire_and_the_ledger_is_bounded() {
        let (mut l, _) = listening(Os::MacOs);
        l.reuse_only(remote(), 0);
        assert!(l.is_reuse_only(&remote(), REUSE_ONLY_MS - 1));
        assert!(!l.is_reuse_only(&remote(), REUSE_ONLY_MS));
        for i in 0..(MAX_PAIRS as u16 + 50) {
            let k = (4112, SocketAddr::new("198.51.100.1".parse().unwrap(), 1 + i));
            l.refused(k, u64::from(i));
        }
        assert!(l.pair_count() <= MAX_PAIRS);
        l.prune(10_000_000);
        assert_eq!(l.pair_count(), 0);
    }

    #[test]
    fn a_swapped_clock_keeps_the_locks() {
        let (mut l, key) = listening(Os::MacOs);
        let id = l.stream_opened(key, 1_000);
        l.stream_closed(id, 2_000);
        l.shift_time(1_000_000);
        assert_eq!(l.precheck(key, 1_002_000 + 32_999), Some(PairRefused::LockedOut { until: 1_002_000 + 33_000, why: LockWhy::ClosedHere }));
    }

    #[test]
    fn a_refusal_is_read_as_the_systems_address_in_use() {
        let e = PairRefused::LockedOut { until: 5, why: LockWhy::ClosedHere }.into_io();
        assert_eq!(e.kind(), io::ErrorKind::AddrInUse);
        assert_eq!(pair_refused(&e), Some(PairRefused::LockedOut { until: 5, why: LockWhy::ClosedHere }));
        let wrapped = io::Error::new(io::ErrorKind::Other, e);
        assert!(pair_refused(&wrapped).is_some());
        let err = libp2p::swarm::DialError::Transport(vec![("/ip4/1.2.3.4/tcp/1".parse().unwrap(), TransportError::Other(wrapped))]);
        assert_eq!(crate::transport::addrs_refused_as_in_use(&err).len(), 1);
    }

    // ── the TCP punch order (owner, 21 Dec 2026) ──

    /// An unanswered dial on `key` that ran from `start` to `end` (ms).
    fn unanswered(l: &mut Ledger, key: (u16, SocketAddr), start: u64, end: u64) {
        l.syn_unanswered(key, start, end);
    }

    #[test]
    fn with_no_unanswered_syn_a_punch_dial_waits() {
        for os in ALL {
            let (l, key) = listening(os);
            assert_eq!(l.tcp_order(key, 5_000), TcpOrder::Waited, "{os:?}");
            assert_eq!(TcpOrder::Waited.delay(), std::time::Duration::from_millis(TCP_ORDER_DELAY_MS));
            assert_eq!(TcpOrder::Waited.text(), "waited:no_unanswered_syn");
        }
    }

    #[test]
    fn an_unanswered_syn_119_s_ago_on_the_same_pair_sends_at_once_and_121_s_ago_waits() {
        for os in ALL {
            let (mut l, key) = listening(os);
            // A punch dial of 3 s that got no reply, ending at 1_000_000.
            unanswered(&mut l, key, 997_000, 1_000_000);
            let o = l.tcp_order(key, 1_000_000 + 119_000);
            assert_eq!(o, TcpOrder::First { syn_age_ms: 119_000 }, "{os:?}");
            assert_eq!(o.delay(), std::time::Duration::ZERO);
            assert_eq!(o.text(), "first:unanswered_syn_119s");
            assert_eq!(l.tcp_order(key, 1_000_000 + 121_000), TcpOrder::Waited, "{os:?}");
            // The window is counted from the dial's END, and is one constant.
            assert_eq!(l.tcp_order(key, 1_000_000 + TCP_ORDER_WINDOW_MS - 1), TcpOrder::First { syn_age_ms: TCP_ORDER_WINDOW_MS - 1 });
            assert_eq!(l.tcp_order(key, 1_000_000 + TCP_ORDER_WINDOW_MS), TcpOrder::Waited);
        }
    }

    #[test]
    fn the_window_ends_at_this_systems_starting_number_bound_for_a_long_dial() {
        // The owner's "Window end per system": min(end + 120 s, start + bound).
        assert_eq!(isn_after_ms(Os::this()), ISN_AFTER_MS, "this system's bound is the compile-time constant");
        let start = 1_000_000;
        // Linux, a 25 s dial: priority until start + 137 s, not end + 120 s.
        let (mut l, key) = listening(Os::Linux);
        unanswered(&mut l, key, start, start + 25_000);
        assert_eq!(l.order_window_end(start, start + 25_000), start + 137_000);
        assert!(matches!(l.tcp_order(key, start + 136_999), TcpOrder::First { .. }));
        assert_eq!(l.tcp_order(key, start + 137_000), TcpOrder::Waited);
        // A punch dial as long as the connect timeout (8 s): the end + 120 s binds.
        assert_eq!(l.order_window_end(start, start + PENDING_MS), start + PENDING_MS + TCP_ORDER_WINDOW_MS);
        // macOS: the same 25 s dial is bound by end + 120 s; a 160 s one by start + 274 s.
        let (mut l, key) = listening(Os::MacOs);
        unanswered(&mut l, key, start, start + 25_000);
        assert!(matches!(l.tcp_order(key, start + 144_999), TcpOrder::First { .. }));
        assert_eq!(l.tcp_order(key, start + 145_000), TcpOrder::Waited);
        assert_eq!(l.order_window_end(start, start + 160_000), start + 274_000);
        unanswered(&mut l, key, start, start + 160_000);
        assert!(matches!(l.tcp_order(key, start + 273_999), TcpOrder::First { .. }));
        assert_eq!(l.tcp_order(key, start + 274_000), TcpOrder::Waited);
        // Windows (its clock not measured yet): end + 120 s only, however long the dial.
        let (mut l, key) = listening(Os::Windows);
        unanswered(&mut l, key, start, start + 200_000);
        assert_eq!(l.order_window_end(start, start + 200_000), start + 320_000);
        assert!(matches!(l.tcp_order(key, start + 319_999), TcpOrder::First { .. }));
        assert_eq!(l.tcp_order(key, start + 320_000), TcpOrder::Waited);
    }

    #[test]
    fn a_local_refusal_never_counts() {
        for os in ALL {
            let (mut l, key) = listening(os);
            // The system's refusals (in use / address not available) and libp2p-tcp's move: nothing on the wire.
            l.explain_refusal(key, 1_000);
            l.refused(key, 2_000);
            l.moved(key.1, 3_000);
            assert_eq!(l.tcp_order(key, 4_000), TcpOrder::Waited, "{os:?}");
        }
    }

    #[test]
    fn another_local_port_or_remote_port_is_another_pair() {
        let (mut l, key) = listening(Os::Linux);
        unanswered(&mut l, key, 9_000, 10_000);
        assert!(matches!(l.tcp_order(key, 20_000), TcpOrder::First { .. }));
        assert_eq!(l.tcp_order((key.0 + 1, key.1), 20_000), TcpOrder::Waited, "a dial from another local port");
        let other_remote = SocketAddr::new(key.1.ip(), key.1.port() + 1);
        assert_eq!(l.tcp_order((key.0, other_remote), 20_000), TcpOrder::Waited, "another remote port");
        let other_host: SocketAddr = "203.0.113.8:4001".parse().unwrap();
        assert_eq!(l.tcp_order((key.0, other_host), 20_000), TcpOrder::Waited, "another remote address");
    }

    #[test]
    fn any_reply_on_the_pair_ends_the_priority() {
        let (mut l, key) = listening(Os::Linux);
        unanswered(&mut l, key, 9_000, 10_000);
        l.syn_answered(key, 11_000);
        assert_eq!(l.tcp_order(key, 12_000), TcpOrder::Waited, "a reset or a connection");
        unanswered(&mut l, key, 12_000, 13_000);
        let id = l.stream_opened(key, 14_000);
        assert_eq!(l.tcp_order(key, 14_000), TcpOrder::Waited, "a connection opened on the pair");
        l.stream_eof(id, 15_000);
        l.stream_closed(id, 15_000);
    }

    #[test]
    fn the_rig_case_puts_the_side_holding_the_stale_entry_first() {
        // RIG-GAPS-1221 §3: the consumer's earlier SYN went unanswered (the provider's pair was held);
        // the provider's own dials were refused by its system. Next round: the consumer sends at once,
        // the provider waits; both stale = both at once (as before); neither = both wait.
        let (mut consumer, ck) = listening(Os::Linux);
        let (mut provider, pk) = listening(Os::Linux);
        unanswered(&mut consumer, ck, 50_000, 58_000);
        provider.explain_refusal(pk, 50_000);
        assert!(matches!(consumer.decide_order(ck, 60_000), TcpOrder::First { syn_age_ms: 2_000 }));
        assert_eq!(provider.decide_order(pk, 60_000), TcpOrder::Waited);
        unanswered(&mut provider, pk, 61_000, 64_000);
        assert!(matches!(provider.tcp_order(pk, 70_000), TcpOrder::First { .. }) && matches!(consumer.tcp_order(ck, 70_000), TcpOrder::First { .. }));
        let (a, ak) = listening(Os::Linux);
        let (b, bk) = listening(Os::Linux);
        assert_eq!((a.tcp_order(ak, 1), b.tcp_order(bk, 1)), (TcpOrder::Waited, TcpOrder::Waited));
        // The decisions are kept for the outcome line, and counted.
        assert_eq!(consumer.orders_since(&[ck.1], 0), vec![TcpOrder::First { syn_age_ms: 2_000 }]);
        assert_eq!(consumer.orders_since(&[ck.1], 60_001), vec![]);
        assert_eq!((consumer.counters.order_first, consumer.counters.order_waited), (1, 0));
        assert_eq!((provider.counters.order_first, provider.counters.order_waited), (0, 1));
    }

    #[test]
    fn quic_and_circuit_addresses_are_never_punch_targets() {
        let (mut l, _) = listening(Os::Linux);
        let quic: Multiaddr = "/ip4/203.0.113.7/udp/4001/quic-v1".parse().unwrap();
        let circuit: Multiaddr = "/ip4/198.51.100.9/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb/p2p-circuit".parse().unwrap();
        let tcp: Multiaddr = "/ip4/203.0.113.7/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb".parse().unwrap();
        l.punch_targets(&[quic, circuit], 1_000);
        assert!(!l.is_punch_target(&remote(), 1_000), "QUIC is untouched: only TCP addresses");
        assert!(!l.is_punch_target(&"198.51.100.9:4001".parse().unwrap(), 1_000));
        l.punch_targets(&[tcp], 1_000);
        assert!(l.is_punch_target(&remote(), 1_000 + PUNCH_TARGET_MS - 1));
        assert!(!l.is_punch_target(&remote(), 1_000 + PUNCH_TARGET_MS));
    }

    #[test]
    fn the_record_outlives_the_pairs_lock_for_the_window_and_moves_with_the_clock() {
        // macOS keeps a pair 38 s after its lock; the unanswered SYN must stay its 120 s.
        let (mut l, key) = listening(Os::MacOs);
        unanswered(&mut l, key, 9_000, 10_000);
        l.prune(10_000 + 100_000);
        assert!(matches!(l.tcp_order(key, 110_000), TcpOrder::First { .. }));
        l.shift_time(1_000_000);
        assert!(matches!(l.tcp_order(key, 1_110_000), TcpOrder::First { syn_age_ms: 100_000 }));
        l.prune(1_010_000 + TCP_ORDER_WINDOW_MS);
        assert_eq!(l.pair_count(), 0);
    }

    // The SYN watch: what counts as "a SYN on the wire that ended with no reply".
    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap()
    }

    fn pending_then<T>(out: Option<io::Result<T>>) -> impl std::future::Future<Output = io::Result<T>> {
        let mut polled = false;
        let mut out = out;
        futures::future::poll_fn(move |cx| {
            if !polled {
                polled = true;
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }
            match out.take() {
                Some(r) => Poll::Ready(r),
                None => Poll::Pending,
            }
        })
    }

    #[test]
    fn the_syn_watch_counts_only_a_syn_on_the_wire_that_got_no_reply() {
        rt().block_on(async {
            let key = (4112, remote());
            let order = |g: &Arc<TcpGuard>| g.with(|l, now| l.tcp_order(key, now));
            // Dropped while in progress (a timeout, or the dial given up): unanswered.
            let g = TcpGuard::new(Os::Linux);
            {
                let mut w = SynWatch::new(g.clone(), key);
                let r = tokio::time::timeout(std::time::Duration::from_millis(20), w.connect(pending_then(None))).await;
                assert!(r.is_err());
            }
            assert!(matches!(order(&g), TcpOrder::First { .. }));
            // Refused at once by the system (macOS AddrInUse, Linux AddrNotAvailable): nothing on the wire.
            let g = TcpGuard::new(Os::MacOs);
            {
                let mut w = SynWatch::new(g.clone(), key);
                let e = w.connect(async { Err(io::Error::from(io::ErrorKind::AddrInUse)) }).await.unwrap_err();
                assert_eq!(e.kind(), io::ErrorKind::AddrInUse);
            }
            assert_eq!(order(&g), TcpOrder::Waited);
            // Windows reports "in use" only after the wait for writable: still a local refusal.
            let g = TcpGuard::new(Os::Windows);
            {
                let mut w = SynWatch::new(g.clone(), key);
                assert!(w.connect(pending_then(Some(Err(io::Error::from(io::ErrorKind::AddrInUse))))).await.is_err());
            }
            assert_eq!(order(&g), TcpOrder::Waited);
            // A reset is a reply; a timeout reported by the system is not.
            let g = TcpGuard::new(Os::Linux);
            g.with(|l, now| l.syn_unanswered(key, now, now));
            {
                let mut w = SynWatch::new(g.clone(), key);
                assert!(w.connect(pending_then(Some(Err(io::Error::from(io::ErrorKind::ConnectionRefused))))).await.is_err());
            }
            assert_eq!(order(&g), TcpOrder::Waited, "the reset answered the pair");
            {
                let mut w = SynWatch::new(g.clone(), key);
                assert!(w.connect(pending_then(Some(Err(io::Error::from(io::ErrorKind::TimedOut))))).await.is_err());
            }
            assert!(matches!(order(&g), TcpOrder::First { .. }));
        });
    }

    // ── on the real system, loopback ──

    use futures::{AsyncReadExt, AsyncWriteExt};
    use libp2p::core::Transport as _;

    /// The transport's next event.
    async fn next_event(t: &mut PairGuard) -> TransportEvent<BoxFuture<'static, io::Result<Tracked>>, io::Error> {
        futures::future::poll_fn(|cx| Pin::new(&mut *t).poll(cx)).await
    }

    struct Rig {
        t: PairGuard,
        guard: Arc<TcpGuard>,
        port: u16,
    }

    async fn rig() -> Rig {
        let guard = TcpGuard::new(Os::this());
        let mut t = PairGuard::new(libp2p::tcp::tokio::Transport::new(libp2p::tcp::Config::default().nodelay(true)), guard.clone());
        t.listen_on(ListenerId::next(), "/ip4/127.0.0.1/tcp/0".parse().unwrap()).unwrap();
        let port = loop {
            if let TransportEvent::NewAddress { listen_addr, .. } = next_event(&mut t).await {
                break tcp_socket_addr(&listen_addr).unwrap().port();
            }
        };
        Rig { t, guard, port }
    }

    fn opts(role: Endpoint, port_use: PortUse) -> DialOpts {
        DialOpts { role, port_use }
    }

    /// Dial `to`, driving the transport meanwhile (it accepts its own inbound connections too).
    async fn dial(r: &mut Rig, to: SocketAddr, role: Endpoint) -> io::Result<Tracked> {
        let addr: Multiaddr = format!("/ip4/127.0.0.1/tcp/{}", to.port()).parse().unwrap();
        let mut d = r.t.dial(addr, opts(role, PortUse::Reuse)).map_err(|e| io::Error::other(format!("{e:?}")))?;
        loop {
            tokio::select! {
                res = &mut d => return res,
                _ = next_event(&mut r.t) => {}
            }
        }
    }

    /// A plain listener elsewhere on loopback: (its address, a task that accepts and holds sockets).
    fn far_end() -> (SocketAddr, tokio::sync::mpsc::UnboundedReceiver<tokio::net::TcpStream>) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.set_nonblocking(true).unwrap();
        let addr = l.local_addr().unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(async move {
            let l = tokio::net::TcpListener::from_std(l).unwrap();
            while let Ok((s, _)) = l.accept().await {
                if tx.send(s).is_err() {
                    break;
                }
            }
        });
        (addr, rx)
    }

    #[tokio::test]
    async fn a_punch_dial_leaves_from_the_listening_port_and_an_open_pair_is_refused_without_a_dial() {
        let mut r = rig().await;
        let (far, mut accepted) = far_end();
        let s = dial(&mut r, far, Endpoint::Listener).await.unwrap();
        assert_eq!(s.get_ref().local_addr().unwrap().port(), r.port, "from the listening port");
        let _far_side = accepted.recv().await.unwrap();
        let before = r.guard.with(|l, _| l.counters.clone());
        let e = dial(&mut r, far, Endpoint::Listener).await.unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::AddrInUse);
        assert_eq!(pair_refused(&e), Some(PairRefused::AlreadyConnected));
        let after = r.guard.with(|l, _| l.counters.clone());
        assert_eq!((after.refused_already_connected, after.own_dials), (before.refused_already_connected + 1, before.own_dials), "no dial was made");
        drop(s);
    }

    #[tokio::test]
    async fn after_this_nodes_own_close_a_punch_dial_waits_for_the_systems_lock() {
        let mut r = rig().await;
        let (far, mut accepted) = far_end();
        let mut s = dial(&mut r, far, Endpoint::Listener).await.unwrap();
        let mut far_side = accepted.recv().await.unwrap();
        // libp2p's graceful close: our FIN first; the far side then reads the end and closes.
        s.close().await.unwrap();
        let mut buf = [0u8; 8];
        let n = tokio::io::AsyncReadExt::read(&mut far_side, &mut buf).await.unwrap();
        assert_eq!(n, 0);
        drop(far_side);
        let _ = s.read(&mut buf).await;
        drop(s);
        let key = (r.port, far);
        assert_eq!(r.guard.with(|l, now| l.closed_first(key, now)), Some(true));
        let again = dial(&mut r, far, Endpoint::Listener).await;
        match Os::this() {
            Os::MacOs | Os::Windows | Os::Other => {
                let e = again.unwrap_err();
                assert!(matches!(pair_refused(&e), Some(PairRefused::LockedOut { why: LockWhy::ClosedHere, .. })), "{e}");
                let counters = r.guard.with(|l, _| l.counters.clone());
                assert_eq!(counters.refused_by_system, 0, "refused from the ledger, not by the system");
            }
            // Linux: no lock assumed; on loopback the system lets the pair be reused at once.
            Os::Linux => {
                let s2 = again.unwrap();
                assert_eq!(s2.get_ref().local_addr().unwrap().port(), r.port);
            }
        }
    }

    #[tokio::test]
    async fn an_ordinary_dial_of_a_busy_pair_is_watched_not_changed() {
        let mut r = rig().await;
        let (far, mut accepted) = far_end();
        let first = dial(&mut r, far, Endpoint::Listener).await.unwrap();
        let _f = accepted.recv().await.unwrap();
        let second = dial(&mut r, far, Endpoint::Dialer).await;
        match Os::this() {
            // libp2p-tcp moves it to a new port (`AddrNotAvailable`): it connects, and the move is seen.
            Os::Linux => {
                let s = second.unwrap();
                assert_ne!(s.get_ref().local_addr().unwrap().port(), r.port);
                assert_eq!(r.guard.with(|l, _| l.counters.ports_moved), 1);
                // The pair was this node's own open connection: busy, not locked (Q3b).
                assert_eq!(r.guard.with(|l, _| l.counters.ports_moved_own), 1);
                assert_eq!(r.guard.with(|l, now| l.lock((r.port, far), now)), None, "no move lock recorded");
            }
            // The system refuses it (`AddrInUse`; after the writable wait on Windows), as today.
            _ => {
                let e = second.unwrap_err();
                assert_eq!(e.kind(), io::ErrorKind::AddrInUse, "{e}");
                assert_eq!(pair_refused(&e), None, "the system's own error, unchanged");
            }
        }
        drop(first);
    }

    #[tokio::test]
    async fn a_pair_busy_outside_the_ledger_is_refused_by_the_system_and_never_moved() {
        // Another socket (a previous process's, another program's) holds the pair: the ledger knows
        // nothing, the guard's own dial meets the system's refusal (macOS `AddrInUse` at once, Linux
        // `AddrNotAvailable` at once, Windows `AddrInUse` only after the writable wait) and reports a
        // lock from this first refusal for this system's figure; never a dial from a new port.
        let mut r = rig().await;
        let (far, mut accepted) = far_end();
        let other = {
            use socket2::{Domain, Protocol as SockProtocol, Socket, Type};
            let s = Socket::new(Domain::IPV4, Type::STREAM, Some(SockProtocol::TCP)).unwrap();
            s.set_reuse_address(true).unwrap();
            #[cfg(unix)]
            s.set_reuse_port(true).unwrap();
            s.bind(&SocketAddr::from(([127, 0, 0, 1], r.port)).into()).unwrap();
            s.connect(&far.into()).unwrap();
            std::net::TcpStream::from(s)
        };
        let _f = accepted.recv().await.unwrap();
        let e = dial(&mut r, far, Endpoint::Listener).await.unwrap_err();
        let fig = lockout_after_refusal_ms(Os::this());
        match pair_refused(&e) {
            Some(PairRefused::LockedOut { until, why: LockWhy::Refused }) => {
                let now = r.guard.with(|_, now| now);
                assert!(until <= now + fig && until + 5_000 >= now + fig, "{until} vs {now} + {fig}");
            }
            other => panic!("{other:?}: {e}"),
        }
        let c = r.guard.with(|l, _| l.counters.clone());
        assert_eq!((c.refused_by_system, c.ports_moved), (1, 0), "the system's refusal, no new port");
        drop(other);
    }

    #[tokio::test]
    async fn punch_dials_on_both_sides_wait_without_an_unanswered_syn_and_go_at_once_with_one() {
        let mut r = rig().await;
        let wait = std::time::Duration::from_millis(TCP_ORDER_DELAY_MS);
        let counters = |r: &Rig| r.guard.with(|l, _| (l.counters.order_first, l.counters.order_waited, l.counters.own_dials));
        // The starting side's punch dial, no history: it waits (with its extra), then leaves from the
        // listening port.
        let (far, mut acc) = far_end();
        let t = std::time::Instant::now();
        let s1 = dial(&mut r, far, Endpoint::Listener).await.unwrap();
        assert!(t.elapsed() >= wait + std::time::Duration::from_millis(TCP_ORDER_STARTING_EXTRA_MS), "{:?}", t.elapsed());
        assert_eq!(s1.get_ref().local_addr().unwrap().port(), r.port);
        let _a1 = acc.recv().await.unwrap();
        assert_eq!(counters(&r), (0, 1, 1));
        // The answering side's punch dial (an ordinary dial to an address DCUtR named): the same.
        let (far2, mut acc2) = far_end();
        let addr2: Multiaddr = format!("/ip4/127.0.0.1/tcp/{}", far2.port()).parse().unwrap();
        r.guard.with(|l, now| l.punch_targets(&[addr2], now));
        let t = std::time::Instant::now();
        let s2 = dial(&mut r, far2, Endpoint::Dialer).await.unwrap();
        assert!(t.elapsed() >= wait, "{:?}", t.elapsed());
        assert_eq!(s2.get_ref().local_addr().unwrap().port(), r.port, "from the listening port");
        let _a2 = acc2.recv().await.unwrap();
        assert_eq!(counters(&r), (0, 2, 2));
        // This node's SYN to the pair went unanswered a moment ago: at once.
        let (far3, mut acc3) = far_end();
        r.guard.with(|l, now| l.syn_unanswered((r.port, far3), now.saturating_sub(8_000), now));
        let t = std::time::Instant::now();
        let s3 = dial(&mut r, far3, Endpoint::Listener).await.unwrap();
        assert!(t.elapsed() < wait, "{:?}", t.elapsed());
        let _a3 = acc3.recv().await.unwrap();
        assert_eq!(counters(&r).0, 1);
        assert_eq!(r.guard.with(|l, now| l.tcp_order((r.port, far3), now)), TcpOrder::Waited, "the connection answered the pair");
        // An ordinary dial that is no punch: no decision, no wait.
        let (far4, mut acc4) = far_end();
        let t = std::time::Instant::now();
        let s4 = dial(&mut r, far4, Endpoint::Dialer).await.unwrap();
        assert!(t.elapsed() < wait, "{:?}", t.elapsed());
        let _a4 = acc4.recv().await.unwrap();
        assert_eq!(counters(&r), (1, 2, 3));
        drop((s1, s2, s3, s4));
    }

    #[tokio::test]
    async fn an_accepted_stream_is_followed_like_a_dialled_one() {
        let mut r = rig().await;
        let port = r.port;
        let client = tokio::spawn(async move { tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap() });
        let upgrade = loop {
            if let TransportEvent::Incoming { upgrade, .. } = next_event(&mut r.t).await {
                break upgrade;
            }
        };
        let mut s = upgrade.await.unwrap();
        let c = client.await.unwrap();
        let remote = c.local_addr().unwrap();
        assert!(r.guard.with(|l, now| l.view(remote, now).open || l.pairs.get(&(port, remote)).is_some_and(|p| p.open > 0)));
        drop(c);
        let mut buf = [0u8; 4];
        assert_eq!(s.read(&mut buf).await.unwrap(), 0, "the peer closed");
        s.close().await.ok();
        drop(s);
        assert_eq!(r.guard.with(|l, now| l.closed_first((port, remote), now)), Some(false));
    }

    #[tokio::test]
    async fn a_peer_that_closes_with_unread_data_resets_and_that_is_its_close() {
        // The lkn-k5-k1 trial 4 shape on real sockets: this node sends, the peer closes without reading
        // it (Linux then resets the connection, no FIN), this node's next read fails with the reset.
        // The far side (the test's peer, not this node) also sets a zero linger, so the peer resets on
        // every system: macOS and Windows peers need not reset for unread data alone.
        let mut r = rig().await;
        let (far, mut accepted) = far_end();
        let mut s = dial(&mut r, far, Endpoint::Listener).await.unwrap();
        let far_side = accepted.recv().await.unwrap();
        s.write_all(b"never read").await.unwrap();
        s.flush().await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        socket2::SockRef::from(&far_side).set_linger(Some(std::time::Duration::ZERO)).unwrap();
        drop(far_side);
        let mut buf = [0u8; 8];
        let e = tokio::time::timeout(std::time::Duration::from_secs(5), s.read(&mut buf)).await.expect("the reset arrives").unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::ConnectionReset, "{e}");
        drop(s);
        let key = (r.port, far);
        assert_eq!(r.guard.with(|l, now| l.closed_first(key, now)), Some(false), "the peer's reset, not this node's close");
        assert_eq!(r.guard.with(|l, now| l.precheck(key, now)), None, "no lock assumed");
    }

    #[tokio::test]
    async fn an_ipv6_punch_dial_leaves_from_the_listening_port_too() {
        let guard = TcpGuard::new(Os::this());
        let mut t = PairGuard::new(libp2p::tcp::tokio::Transport::new(libp2p::tcp::Config::default().nodelay(true)), guard.clone());
        if t.listen_on(ListenerId::next(), "/ip6/::1/tcp/0".parse().unwrap()).is_err() {
            eprintln!("no IPv6 loopback here: skipped");
            return;
        }
        let port = loop {
            if let TransportEvent::NewAddress { listen_addr, .. } = next_event(&mut t).await {
                break tcp_socket_addr(&listen_addr).unwrap().port();
            }
        };
        let l = std::net::TcpListener::bind("[::1]:0").unwrap();
        let far = l.local_addr().unwrap();
        let addr: Multiaddr = format!("/ip6/::1/tcp/{}", far.port()).parse().unwrap();
        let mut d = t.dial(addr, opts(Endpoint::Listener, PortUse::Reuse)).unwrap();
        let s = loop {
            tokio::select! {
                res = &mut d => break res.unwrap(),
                _ = next_event(&mut t) => {}
            }
        };
        assert_eq!(s.get_ref().local_addr().unwrap().port(), port);
        assert_eq!(guard.with(|l, _| l.counters.own_dials), 1);
    }
}
