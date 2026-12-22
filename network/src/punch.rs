// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! What this node knows about its hole punches (DCUtR), for the status endpoint, the app's exported
//! log and the tests (hole-punch reliability plan, work item G, phase 0, 20 Dec 2026).
//!
//! Read-only bookkeeping: nothing here changes how a punch is made. The event loop feeds it each
//! punch outcome the patched DCUtR reports (on the side that started the exchange and, since this
//! phase, on the side that answered it too) and asks it for the `punch` block of the status snapshot.
//!
//! Interface notes for the later work items (they read and fill this):
//! - [`Reason`] names are serialised as snake-case strings and are an interface: the list only grows,
//!   a name never changes meaning. [`REASONS_VERSION`] goes up when one is added.
//! - [`Offer`] carries `age_s` and `live` for each address this node would offer: from the verified
//!   address book ([`crate::own_addrs`], work item A, phase 1) when it is on; `null` / `"unknown"`
//!   with it off (`--punch-address-book off` or `--punch-legacy`: DCUtR's old candidate list).
//! - [`PeerPunch::next_try_in_s`] says when work item C (the retried procedure,
//!   [`crate::punch_retry`]) tries next, [`PeerPunch::next_try_why`] why then (or why not), and
//!   [`PeerPunch::try_n`] which of its rounds the punch was; all absent with C off.
//! - [`PunchSwitches`] reports the work-item switches; [`PunchSwitches::built`] lists the work items
//!   this build contains ([`BUILT`]; a switch of an item not built yet is parsed and switches nothing).
//!
//! Bounds: at most [`MAX_OFFERS`] offers, [`MAX_PEERS`] peers, [`MAX_ADDRS`] addresses per list.
//! No keys, tokens, file paths or chat text are ever put here: only peer ids, addresses and counts
//! (the status endpoint already serves both).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

/// The tracing target of the one INFO line written per punch outcome. The app's quiet log filter
/// names it, so the line is kept even when everything else below a warning is not.
pub const LOG_TARGET: &str = "openhydra_network::punch";

/// The log filter for a node that keeps only warnings, plus the punch outcome lines.
pub const QUIET_FILTER: &str = "warn,openhydra_network::punch=info";

/// At most this many of this node's addresses are listed (DCUtR keeps up to 20).
pub const MAX_OFFERS: usize = 8;
/// At most this many peers' last punches are kept (the most recent).
pub const MAX_PEERS: usize = 32;
/// At most this many addresses per list (offered by either side, tried).
pub const MAX_ADDRS: usize = 8;
/// The version of the [`Reason`] list; goes up when a reason is added.
pub const REASONS_VERSION: u32 = 1;

/// Why a punch ended on the relay. Decided locally from what this side saw; nothing is added to the
/// DCUtR messages (released peers must keep punching).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    /// This device offered no address of its own in the exchange.
    NoLiveAddrHere,
    /// The peer offered nothing this device could dial (an empty list, or only addresses of a kind
    /// this device can't use).
    NoUsableAddrPeer,
    /// The attempts failed locally with "address in use" (an earlier connection still held the
    /// address pair).
    InUse,
    /// The attempts timed out with no answer.
    TimedOut,
    /// The peer's addresses actively refused the attempt (nothing mapped there).
    Refused,
    /// This device's router gives each destination its own port (work item E measures it).
    OwnRouterPerDestination,
    /// The peer's router seems to give each destination its own port (an inference; work item E).
    PeerRouterPerDestination,
    /// This network blocks UDP and the peer offered no TCP address that answered (work item E).
    UdpBlocked,
    /// The request to connect directly (the CONNECT/SYNC exchange through the relay) failed.
    NoAnswerToRequest,
    /// The relayed connection closed during the attempt.
    RelayClosed,
    /// None of the above: see the addresses tried and their results.
    Other,
}

impl Reason {
    /// Every reason, in a fixed order.
    pub const ALL: [Reason; 11] = [
        Reason::NoLiveAddrHere,
        Reason::NoUsableAddrPeer,
        Reason::InUse,
        Reason::TimedOut,
        Reason::Refused,
        Reason::OwnRouterPerDestination,
        Reason::PeerRouterPerDestination,
        Reason::UdpBlocked,
        Reason::NoAnswerToRequest,
        Reason::RelayClosed,
        Reason::Other,
    ];

    /// The stable name (as serialised).
    pub fn as_str(self) -> &'static str {
        match self {
            Reason::NoLiveAddrHere => "no_live_addr_here",
            Reason::NoUsableAddrPeer => "no_usable_addr_peer",
            Reason::InUse => "in_use",
            Reason::TimedOut => "timed_out",
            Reason::Refused => "refused",
            Reason::OwnRouterPerDestination => "own_router_per_destination",
            Reason::PeerRouterPerDestination => "peer_router_per_destination",
            Reason::UdpBlocked => "udp_blocked",
            Reason::NoAnswerToRequest => "no_answer_to_request",
            Reason::RelayClosed => "relay_closed",
            Reason::Other => "other",
        }
    }
}

/// Which side of the exchange this node was.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// It sent the first CONNECT (the listening side of the relayed connection: usually the sharer).
    Started,
    /// It answered the peer's CONNECT (the dialling side of the relayed connection: usually the chat
    /// side).
    Answered,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Started => "started",
            Role::Answered => "answered",
        }
    }
}

/// How the punch ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PunchResult {
    /// A direct connection to the peer was made.
    Direct,
    /// The peer stays reached through the relay.
    Relay,
}

impl PunchResult {
    pub fn as_str(self) -> &'static str {
        match self {
            PunchResult::Direct => "direct",
            PunchResult::Relay => "relay",
        }
    }
}

/// The transport of a direct connection a punch made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PunchTransport {
    QuicV4,
    QuicV6,
    Tcp,
}

impl PunchTransport {
    pub fn as_str(self) -> &'static str {
        match self {
            PunchTransport::QuicV4 => "quic_v4",
            PunchTransport::QuicV6 => "quic_v6",
            PunchTransport::Tcp => "tcp",
        }
    }

    /// The transport of an address (`None`: neither QUIC nor TCP, e.g. a relayed or bare address).
    pub fn of(addr: &libp2p::Multiaddr) -> Option<PunchTransport> {
        use libp2p::multiaddr::Protocol;
        let mut v6 = false;
        let mut quic = false;
        let mut tcp = false;
        for p in addr.iter() {
            match p {
                Protocol::P2pCircuit => return None,
                Protocol::Ip6(_) => v6 = true,
                Protocol::QuicV1 | Protocol::Quic => quic = true,
                Protocol::Tcp(_) => tcp = true,
                _ => {}
            }
        }
        match (quic, tcp, v6) {
            (true, _, false) => Some(PunchTransport::QuicV4),
            (true, _, true) => Some(PunchTransport::QuicV6),
            (false, true, _) => Some(PunchTransport::Tcp),
            _ => None,
        }
    }
}

/// What happened to one address a punch tried.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriedResult {
    Connected,
    TimedOut,
    Refused,
    InUse,
    Unsupported,
    /// The address answered as another peer than the one dialled, or reached this node itself
    /// ("Unexpected peer ID"; the router test of 20 Dec 2026: a loopback address of a node on
    /// another machine).
    WrongPeer,
    Other,
}

impl TriedResult {
    pub fn as_str(self) -> &'static str {
        match self {
            TriedResult::Connected => "connected",
            TriedResult::TimedOut => "timed_out",
            TriedResult::Refused => "refused",
            TriedResult::InUse => "in_use",
            TriedResult::Unsupported => "unsupported",
            TriedResult::WrongPeer => "wrong_peer",
            TriedResult::Other => "other",
        }
    }

    /// Classify a failed attempt from the I/O error kinds found in its error chain and the chain's
    /// text (what the transports say: "Connection refused", "Handshake with the remote timed out",
    /// "dial attempt timed out (hole punch)", "Address already in use", …).
    pub fn of_failure(kinds: &[std::io::ErrorKind], text: &str, unsupported: bool) -> TriedResult {
        use std::io::ErrorKind as K;
        if unsupported {
            return TriedResult::Unsupported;
        }
        let t = text.to_ascii_lowercase();
        if t.contains("unexpected peer id") {
            return TriedResult::WrongPeer;
        }
        if kinds.iter().any(|k| matches!(k, K::AddrInUse | K::AddrNotAvailable)) || t.contains("address already in use") {
            TriedResult::InUse
        } else if kinds.contains(&K::ConnectionRefused) || t.contains("connection refused") {
            TriedResult::Refused
        } else if kinds.contains(&K::TimedOut) || t.contains("timed out") || t.contains("timeout") {
            TriedResult::TimedOut
        } else {
            TriedResult::Other
        }
    }
}

/// One address tried and its result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tried {
    pub addr: String,
    pub result: TriedResult,
}

/// Whether an address this node offers is backed by a live mapping right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Liveness {
    Live,
    Stale,
    /// Not known: today's candidate list keeps no age or connection (work item A adds them).
    Unknown,
}

/// An address this node would offer in a hole punch now.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Offer {
    pub addr: String,
    /// `quic`, `tcp` or `other`.
    pub transport: String,
    /// `v4`, `v6` or `other`.
    pub family: String,
    /// Seconds since it was last seen; `null` when not known (the address book off).
    pub age_s: Option<u32>,
    pub live: Liveness,
    /// Who reported it: `bootstrap`, `peer`, `peers` (two or more agreeing), `address_test`,
    /// `port_mapping`, `this_device`; `unknown` with the address book off.
    pub source: String,
    /// The local socket it was seen from (`listening:<port>`, …). The fields below are absent with
    /// the address book off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub socket: Option<String>,
    /// How many observers' reports still count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observers: Option<u32>,
    /// Confirmed by the address test or a port mapping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirmed: Option<bool>,
    /// Its place in the offer order (`quic_v4_open`, `quic_v6`, `tcp_v4_agreed`, `tcp_v6`,
    /// `tcp_v4_single`, `quic_v4_recent`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
    /// Whether a connection that reported it is still open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conn_open: Option<bool>,
}

/// What the address book knew of one address this node sent in a punch, when it sent it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfferNote {
    pub age_s: Option<u32>,
    pub live: Liveness,
    pub source: String,
}

/// An address of this node the address book holds and does not offer, and why (`new_port_socket`,
/// `non_listening_socket`, `unknown_socket`, `home_network`, `ipv6_not_announceable`, `suspect`,
/// `stale`, `single_peer`, `limit`, `observed_address_instead`: this device's own listen address,
/// not needed beside an observed one; `this_device_only`: a loopback address, which goes only to a
/// peer on this host).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Withheld {
    pub addr: String,
    pub why: String,
    pub age_s: Option<u32>,
    pub socket: String,
}

impl Offer {
    /// An address of today's candidate list: no age, liveness or source is known for it.
    pub fn unknown_age(addr: &libp2p::Multiaddr) -> Offer {
        use libp2p::multiaddr::Protocol;
        let mut transport = "other";
        let mut family = "other";
        for p in addr.iter() {
            match p {
                Protocol::Ip4(_) => family = "v4",
                Protocol::Ip6(_) => family = "v6",
                Protocol::QuicV1 | Protocol::Quic => transport = "quic",
                Protocol::Tcp(_) if transport != "quic" => transport = "tcp",
                _ => {}
            }
        }
        Offer {
            addr: addr.to_string(),
            transport: transport.into(),
            family: family.into(),
            age_s: None,
            live: Liveness::Unknown,
            source: "unknown".into(),
            socket: None,
            observers: None,
            confirmed: None,
            class: None,
            conn_open: None,
        }
    }
}

/// One peer's most recent punch, as this side saw it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerPunch {
    pub peer_id: String,
    /// When it ended (unix ms).
    pub at_unix_ms: u64,
    pub role: Role,
    pub result: PunchResult,
    /// The direct connection's transport (`null` when it stayed on the relay).
    pub transport: Option<PunchTransport>,
    /// Why it stayed on the relay (`null` when it went direct).
    pub reason: Option<Reason>,
    /// Exchanges (CONNECT rounds) in this punch.
    pub rounds: u8,
    /// How long it took, from the first exchange to the outcome (ms), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub took_ms: Option<u64>,
    /// The relay the relayed connection ran through, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relay: Option<String>,
    /// What this node offered in its last exchange (at most [`MAX_ADDRS`]).
    pub offered_here: Vec<String>,
    /// For each of `offered_here`, what the address book knew of it when it was sent (absent with
    /// the address book off).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub offered_here_notes: Vec<OfferNote>,
    /// What the peer offered in its last exchange (at most [`MAX_ADDRS`]).
    pub offered_by_peer: Vec<String>,
    /// Each address tried, oldest first, with its result (at most [`MAX_ADDRS`], the latest).
    pub tried: Vec<Tried>,
    /// When the next attempt is due (s), work item C ([`crate::punch_retry`]); absent with it off or
    /// when no attempt is scheduled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_try_in_s: Option<u32>,
    /// Work item C: why the next attempt is then, or why there is none (`backoff`, `tcp_lockout`,
    /// `direct`, `peer_starts`, `stopped`, …; [`crate::punch_retry::Why`]). Absent with C off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_try_why: Option<String>,
    /// Work item C: which round of the procedure with this peer the punch was (1 = the first since
    /// the procedure began or was reset). Absent with C off. (`rounds` stays the CONNECT exchanges
    /// inside this one punch.)
    #[serde(rename = "try", default, skip_serializing_if = "Option::is_none")]
    pub try_n: Option<u32>,
    /// Work item B: what was decided about a fresh QUIC address for this punch
    /// (`dialled:no_confirmed_quic_v4`, `skipped:confirmed_quic_v4_held`, `limited:per_minute`, …;
    /// [`crate::observe_dial`]). Absent with the switch off, or when nothing was asked for this peer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fresh_quic: Option<String>,
    /// Work item D: when a TCP address of this punch refused as "in use" is expected free, in s from
    /// the outcome, as the TCP guard's ledger knows it ([`crate::tcp_guard`]). Absent with D off or
    /// when no refused address has a known lock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tcp_lock_s: Option<u32>,
    /// Work item E: this device's confirmed router verdicts at the outcome, `<udp>/<tcp>`
    /// (`same_port`, `per_destination`, `unknown`). Absent with E off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router: Option<String>,
    /// TCP punch order (owner, 21 Dec 2026; with work item D): the order this side's TCP punch dials of
    /// this punch took, oldest first, comma-separated: `first:unanswered_syn_<n>s` (sent at once: its
    /// own SYN to the pair went unanswered n s before) or `waited:no_unanswered_syn`
    /// ([`crate::tcp_guard::TcpOrder`]). Absent with D off or when no TCP punch dial was made.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tcp_order: Option<String>,
}

/// Direct connections made by punches, by transport.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OkByTransport {
    pub quic_v4: u64,
    pub quic_v6: u64,
    pub tcp: u64,
    /// A direct connection whose transport could not be told.
    #[serde(default)]
    pub other: u64,
}

/// Punch counters since the network side started.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PunchCounters {
    pub ok: OkByTransport,
    pub failed: u64,
    pub by_reason: BTreeMap<Reason, u64>,
    /// Outcomes on the side that started the exchange, and on the side that answered.
    pub started: u64,
    pub answered: u64,
}

impl PunchCounters {
    pub fn succeeded(&self) -> u64 {
        self.ok.quic_v4 + self.ok.quic_v6 + self.ok.tcp + self.ok.other
    }
}

/// The router kind, as work item E measures it ([`crate::router_kind`]); `unknown` until a verdict
/// is confirmed by two agreeing measurements. With E off only the two mapping fields, `unknown`
/// (phase 0's shape). No address of any kind is in it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouterKind {
    /// The CONFIRMED verdict: `same_port`, `per_destination` or `unknown`.
    pub udp_mapping: String,
    pub tcp_mapping: String,
    /// The fewest servers (bootstrap IPs) in a measurement behind a confirmed verdict above (0: none).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub servers: u32,
    /// Each transport's measurements (absent with E off).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udp: Option<crate::router_kind::SideStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tcp: Option<crate::router_kind::SideStatus>,
    /// `no_nat`, `nat66` or `unknown` (logged, nothing acts on it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ipv6: Option<String>,
    /// Companion dials made this epoch (work item B's dial to a second bootstrap).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub companions: Option<u32>,
    /// How often the confirmed verdicts changed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict_changes: Option<u32>,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

impl Default for RouterKind {
    fn default() -> Self {
        RouterKind { udp_mapping: "unknown".into(), tcp_mapping: "unknown".into(), servers: 0, udp: None, tcp: None, ipv6: None, companions: None, verdict_changes: None }
    }
}

/// The hole-punch work items' switches (one flag each, plus one kill switch that returns a node to
/// today's behaviour). Effective values: with `legacy` on, every item is off.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PunchSwitches {
    /// The kill switch (`--punch-legacy`).
    pub legacy: bool,
    /// A: one verified address book (`--punch-address-book`).
    pub address_book: bool,
    /// B: a fresh address at the moment of the punch (`--punch-fresh-quic`).
    pub fresh_quic: bool,
    /// C: the punch as a retried procedure (`--punch-retry`).
    pub retry: bool,
    /// D: the TCP repairs (`--punch-tcp-repair`).
    pub tcp_repair: bool,
    /// E: measuring the router kind (`--punch-router-probe`).
    pub router_probe: bool,
    /// F: IPv6 listening (`--punch-ipv6`).
    pub ipv6: bool,
    /// C's consumer-side extra 1: hold a relayed dial up to 300 ms for a fresh QUIC address
    /// (`--punch-hold-relay-dial`; off by default, owner's decision 9).
    #[serde(default)]
    pub hold_relay_dial: bool,
    /// C's consumer-side extra 2: one new circuit to prompt the peer's retry
    /// (`--punch-retry-circuit`; off by default, owner's decision 9).
    #[serde(default)]
    pub retry_circuit: bool,
    /// The work items this build contains, by switch name. Empty in phase 0.
    pub built: Vec<String>,
}

impl Default for PunchSwitches {
    fn default() -> Self {
        PunchSwitches::from_config(&PunchConfig::default())
    }
}

/// The switches as configured (flags), before the kill switch is applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PunchConfig {
    pub legacy: bool,
    pub address_book: bool,
    pub fresh_quic: bool,
    pub retry: bool,
    pub tcp_repair: bool,
    pub router_probe: bool,
    pub ipv6: bool,
    /// Work item C's consumer-side extras (owner's decision 9: off by default, behind their own flags).
    pub hold_relay_dial: bool,
    pub retry_circuit: bool,
}

/// Owner's decision 3 (20 Dec 2026): A–F on by default, the kill switch off; decision 9: C's
/// consumer-side extras off.
impl Default for PunchConfig {
    fn default() -> Self {
        PunchConfig {
            legacy: false,
            address_book: true,
            fresh_quic: true,
            retry: true,
            tcp_repair: true,
            router_probe: true,
            ipv6: true,
            hold_relay_dial: false,
            retry_circuit: false,
        }
    }
}

/// The work items built so far (switch names). Phase 4: F, IPv6 listening (temporary addresses
/// announced only by the desktop app). Phase 3: E, the router kind. Phase 2: D, the TCP repairs. Phase 1: A, the verified address book; B, a fresh
/// QUIC address before the punch; C, the punch as a retried procedure.
pub const BUILT: &[&str] = &["address_book", "fresh_quic", "retry", "tcp_repair", "router_probe", "ipv6"];

impl PunchSwitches {
    pub fn from_config(c: &PunchConfig) -> PunchSwitches {
        let on = |v: bool| v && !c.legacy;
        let fresh_quic = on(c.fresh_quic) && on(c.address_book);
        // C retries with the book's live addresses (a retry on the same relayed connection with the
        // old list would repeat the list frozen when it was made): off with it
        // ([`crate::punch_retry::enabled`]).
        let retry = on(c.retry) && on(c.address_book);
        PunchSwitches {
            legacy: c.legacy,
            address_book: on(c.address_book),
            // B feeds A's book: off with it ([`crate::observe_dial::enabled`]).
            fresh_quic,
            retry,
            tcp_repair: on(c.tcp_repair),
            // E reads the address book: off with it ([`crate::router_kind::enabled`]).
            router_probe: on(c.router_probe) && on(c.address_book),
            ipv6: on(c.ipv6),
            // The hold waits for B's observation dial.
            hold_relay_dial: retry && fresh_quic && on(c.hold_relay_dial),
            retry_circuit: retry && on(c.retry_circuit),
            built: BUILT.iter().map(|s| s.to_string()).collect(),
        }
    }
}

static CONFIG: std::sync::Mutex<Option<PunchConfig>> = std::sync::Mutex::new(None);

/// Set the switches for every node this process starts from now on (the agent's `--punch-…`
/// flags), like [`crate::node::disable_mdns`]: a process-wide setting, so the many places that build
/// a [`crate::node::NodeConfig`] don't change. Read when a node starts (its swarm and event loop).
pub fn set_config(c: PunchConfig) {
    *CONFIG.lock().unwrap_or_else(|e| e.into_inner()) = Some(c);
}

/// The process's switches (defaults until [`set_config`] is called).
pub fn config() -> PunchConfig {
    CONFIG.lock().unwrap_or_else(|e| e.into_inner()).unwrap_or_default()
}

/// The `punch` block of the status snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PunchStatus {
    /// [`REASONS_VERSION`].
    pub reasons_version: u32,
    /// What this node would offer in a punch now (at most [`MAX_OFFERS`]).
    pub offers: Vec<Offer>,
    /// How many addresses it holds in all (offered or not).
    pub offers_total: usize,
    /// Addresses held and not offered, with why (at most 8; the address book only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub withheld: Vec<Withheld>,
    /// Work item B, the observation dials: limits, counts, the latest decisions with their reasons
    /// (absent with the switch off).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fresh_quic: Option<crate::observe_dial::FreshQuicStatus>,
    /// Work item C, the retried procedure: limits, each peer's procedure, counters (absent with the
    /// switch off).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry: Option<crate::punch_retry::RetryStatus>,
    /// Work item D, the TCP repairs: the home bootstrap's connection from the listening port, the TCP
    /// guard's counters (absent with the switch off).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tcp_repair: Option<crate::listen_port::TcpRepairStatus>,
    /// Work item F, IPv6: which of this device's IPv6 addresses are announced (temporary ones only)
    /// and why none is (absent with the switch off).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ipv6: Option<crate::ipv6_announce::Ipv6Status>,
    pub router: RouterKind,
    /// The most recent punch per peer, newest first (at most [`MAX_PEERS`]).
    pub peers: Vec<PeerPunch>,
    pub counters: PunchCounters,
    pub switches: PunchSwitches,
}

/// A clock for the punch records: wall time for `at_unix_ms`, and a steady time for ages and
/// lifetimes (the address book's). Tests use [`ManualClock`], where both are the same.
pub trait Clock: Send + Sync {
    fn now_unix_ms(&self) -> u64;
    /// Milliseconds on a clock that never goes back (ages, lifetimes, waits).
    fn now_mono_ms(&self) -> u64 {
        self.now_unix_ms()
    }
}

/// The system clock.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_unix_ms(&self) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
    fn now_mono_ms(&self) -> u64 {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        u64::try_from(START.get_or_init(std::time::Instant::now).elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

/// A clock that moves only when told (tests; with the `test-hooks` feature).
#[cfg(any(test, feature = "test-hooks"))]
#[derive(Debug, Default)]
pub struct ManualClock(std::sync::atomic::AtomicU64);

#[cfg(any(test, feature = "test-hooks"))]
impl ManualClock {
    pub fn new(unix_ms: u64) -> ManualClock {
        ManualClock(std::sync::atomic::AtomicU64::new(unix_ms))
    }
    pub fn advance_ms(&self, ms: u64) {
        self.0.fetch_add(ms, std::sync::atomic::Ordering::Relaxed);
    }
    pub fn set_unix_ms(&self, ms: u64) {
        self.0.store(ms, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(any(test, feature = "test-hooks"))]
impl Clock for ManualClock {
    fn now_unix_ms(&self) -> u64 {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// How the exchange part of a failed punch ended, as the patched DCUtR reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ended {
    /// It went direct.
    Direct,
    /// Every dial of the punch failed (see the tried list).
    Dials,
    /// The CONNECT/SYNC exchange failed. `peer_sent_nothing`: the peer's CONNECT carried no address.
    Exchange { peer_sent_nothing: bool },
    /// The relayed connection closed while an exchange or dial was under way.
    RelayClosed,
}

/// One punch outcome, as the event loop hands it over.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub peer: String,
    pub role: Role,
    pub ended: Ended,
    /// The direct connection's address, when it went direct.
    pub direct_addr: Option<libp2p::Multiaddr>,
    pub rounds: u8,
    pub took_ms: Option<u64>,
    pub relay: Option<String>,
    pub offered_here: Vec<libp2p::Multiaddr>,
    /// What the address book knew of each of `offered_here` when it was sent (empty with it off).
    pub offered_here_notes: Vec<OfferNote>,
    pub offered_by_peer: Vec<libp2p::Multiaddr>,
    /// Failed attempts, oldest first: address and result.
    pub failed: Vec<(libp2p::Multiaddr, TriedResult)>,
    /// Work item B's decision for this peer (`None` with it off).
    pub fresh_quic: Option<String>,
    /// Work item C: the procedure's round, and when (and why) it tries next (`None` with C off).
    pub try_n: Option<u32>,
    pub next_try_in_s: Option<u32>,
    pub next_try_why: Option<String>,
    /// Work item D: see [`PeerPunch::tcp_lock_s`].
    pub tcp_lock_s: Option<u32>,
    /// TCP punch order: see [`PeerPunch::tcp_order`].
    pub tcp_order: Option<String>,
    /// Work item E: this device's confirmed router verdicts (`None` with E off): they give the
    /// router reasons, and turn on the precise reading of "in use" (see [`reason_of`]).
    pub router: Option<crate::router_kind::Facts>,
}

/// The outcome the patched DCUtR reports, as this module keeps it; `relay`: the relayed
/// connection's relay, when the event loop still knows it.
pub fn outcome_from_dcutr(e: &libp2p::dcutr::Event, relay: Option<String>) -> Outcome {
    use libp2p::dcutr::{Ended as E, Role as R};
    let d = &e.detail;
    Outcome {
        peer: e.remote_peer_id.to_base58(),
        role: match d.role {
            R::Initiator => Role::Started,
            R::Answerer => Role::Answered,
        },
        ended: match d.ended {
            E::Direct => Ended::Direct,
            E::Dials => Ended::Dials,
            E::Exchange { peer_sent_nothing } => Ended::Exchange { peer_sent_nothing },
            E::RelayClosed => Ended::RelayClosed,
        },
        direct_addr: d.direct_addr.clone(),
        rounds: d.rounds,
        took_ms: d.took.map(|t| u64::try_from(t.as_millis()).unwrap_or(u64::MAX)),
        relay,
        offered_here: d.offered.clone(),
        offered_here_notes: Vec::new(),
        offered_by_peer: d.remote_offered.clone(),
        failed: d.failed.iter().map(|f| (f.addr.clone(), TriedResult::of_failure(&f.io_kinds, &f.text, f.unsupported))).collect(),
        fresh_quic: None,
        try_n: None,
        next_try_in_s: None,
        next_try_why: None,
        tcp_lock_s: None,
        tcp_order: None,
        router: None,
    }
}

/// The hole-punch test hooks (feature `test-hooks`, this crate's own tests only): an address offered
/// as if a peer had reported it (into DCUtR's old candidate list, and into the address book as an
/// observation by an observer of the chosen kind from the chosen socket, on a test connection that
/// stays open until `CloseCandidate`), and the clock the punch records and the address book use.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub enum TestHook {
    Candidate(libp2p::Multiaddr),
    CandidateFrom { addr: libp2p::Multiaddr, kind: crate::own_addrs::ObserverKind, socket: crate::own_addrs::Socket },
    CloseCandidate(libp2p::Multiaddr),
    /// Work item B: ask for a fresh QUIC address now, as work item C's procedure will before a round.
    FreshQuic,
    /// Work item B's tests: close every direct QUIC v4 connection this node holds that is not an
    /// observation dial (on loopback other QUIC connections, an address test's dial-back say, can
    /// hold a confirmed address of their own, and then the skip rule rightly holds).
    CloseQuicV4,
    Clock(std::sync::Arc<dyn Clock>),
    /// Work item C's tests (P3's dial-fault hook): every direct dial to `peer` (any peer with `None`)
    /// fails with `kind` until `punches` punch outcomes with it were recorded ([`crate::punch_fault`]).
    DialFault { peer: Option<libp2p::PeerId>, punches: u32, kind: crate::punch_fault::FaultKind },
    /// Work item E's tests: from now on, what `bootstrap` reports of this node's address carries
    /// `port` instead (a router that gives that destination its own port, on loopback).
    RouterRewrite { bootstrap: libp2p::PeerId, port: u16 },
}

/// The reason a failed punch is given, from what this side saw. Precedence when the attempts failed
/// in different ways: in use (a retry once the address is free can work) before timed out (a mapping
/// may have been there) before refused; an attempt list with only addresses this device can't use is
/// "the peer offered nothing usable".
///
/// With work item E on (`o.router` is `Some`), first: `own_router_per_destination` when every IPv4
/// transport both sides offered is confirmed per destination here
/// ([`crate::router_kind::own_router_blocks`]); then `peer_router_per_destination` when the peer's
/// offer looks like a per-destination router's ([`crate::router_kind::peer_router_seems_strict`], an
/// inference); and an "in use" attempt on an address that an earlier attempt of the SAME punch had
/// failed in another way is this node's own earlier attempt still holding the pair, not a lock, so it
/// does not count (the phase-1 gate's `f-mac-k3`: each TCP address first timed out, then was "in use";
/// an address in use on every attempt, a real lock, still gives `in_use`).
pub fn reason_of(o: &Outcome) -> Option<Reason> {
    match o.ended {
        Ended::Direct => None,
        Ended::RelayClosed => Some(Reason::RelayClosed),
        Ended::Exchange { .. } if o.offered_here.is_empty() => Some(Reason::NoLiveAddrHere),
        Ended::Exchange { peer_sent_nothing: true } => Some(Reason::NoUsableAddrPeer),
        Ended::Exchange { .. } => Some(Reason::NoAnswerToRequest),
        Ended::Dials => {
            if let Some(f) = o.router {
                if crate::router_kind::own_router_blocks(f, &o.offered_here, &o.offered_by_peer) {
                    return Some(Reason::OwnRouterPerDestination);
                }
                if crate::router_kind::peer_router_seems_strict(&o.offered_by_peer) {
                    return Some(Reason::PeerRouterPerDestination);
                }
            }
            let results: Vec<TriedResult> = if o.router.is_some() {
                // R1: an "in use" after an earlier other failure of the same address in this punch.
                o.failed
                    .iter()
                    .enumerate()
                    .filter(|(i, (a, r))| !(*r == TriedResult::InUse && o.failed[..*i].iter().any(|(b, q)| b == a && *q != TriedResult::InUse)))
                    .map(|(_, (_, r))| *r)
                    .collect()
            } else {
                o.failed.iter().map(|(_, r)| *r).collect()
            };
            let any = |r: TriedResult| results.contains(&r);
            // Addresses that answered as another peer are of no use either: the peer offered nothing
            // this device could reach it at.
            Some(if results.is_empty() || results.iter().all(|r| matches!(r, TriedResult::Unsupported | TriedResult::WrongPeer)) {
                Reason::NoUsableAddrPeer
            } else if any(TriedResult::InUse) {
                Reason::InUse
            } else if any(TriedResult::TimedOut) {
                Reason::TimedOut
            } else if any(TriedResult::Refused) {
                Reason::Refused
            } else {
                Reason::Other
            })
        }
    }
}

fn capped<T: ToString>(v: &[T]) -> Vec<String> {
    v.iter().take(MAX_ADDRS).map(|a| a.to_string()).collect()
}

/// The punches seen, kept for the status snapshot: the latest per peer and the counters.
pub struct PunchBook {
    clock: std::sync::Arc<dyn Clock>,
    /// Newest first.
    peers: VecDeque<PeerPunch>,
    counters: PunchCounters,
}

impl Default for PunchBook {
    fn default() -> Self {
        PunchBook::new(std::sync::Arc::new(SystemClock))
    }
}

impl PunchBook {
    pub fn new(clock: std::sync::Arc<dyn Clock>) -> PunchBook {
        PunchBook { clock, peers: VecDeque::new(), counters: PunchCounters::default() }
    }

    /// Use another clock from now on (the tests' hook).
    pub fn set_clock(&mut self, clock: std::sync::Arc<dyn Clock>) {
        self.clock = clock;
    }

    /// Record an outcome; returns the entry kept for the peer (for the log line).
    pub fn record(&mut self, o: &Outcome) -> PeerPunch {
        let reason = reason_of(o);
        let transport = o.direct_addr.as_ref().and_then(PunchTransport::of);
        let result = if matches!(o.ended, Ended::Direct) { PunchResult::Direct } else { PunchResult::Relay };
        let mut tried: Vec<Tried> = o.failed.iter().map(|(a, r)| Tried { addr: a.to_string(), result: *r }).collect();
        if let Some(a) = &o.direct_addr {
            tried.push(Tried { addr: a.to_string(), result: TriedResult::Connected });
        }
        if tried.len() > MAX_ADDRS {
            tried.drain(..tried.len() - MAX_ADDRS);
        }
        let entry = PeerPunch {
            peer_id: o.peer.clone(),
            at_unix_ms: self.clock.now_unix_ms(),
            role: o.role,
            result,
            transport,
            reason,
            rounds: o.rounds,
            took_ms: o.took_ms,
            relay: o.relay.clone(),
            offered_here: capped(&o.offered_here),
            offered_here_notes: o.offered_here_notes.iter().take(MAX_ADDRS).cloned().collect(),
            offered_by_peer: capped(&o.offered_by_peer),
            tried,
            next_try_in_s: o.next_try_in_s,
            next_try_why: o.next_try_why.clone(),
            try_n: o.try_n,
            fresh_quic: o.fresh_quic.clone(),
            tcp_lock_s: o.tcp_lock_s,
            tcp_order: o.tcp_order.clone(),
            router: o.router.map(|f| format!("{}/{}", f.udp.as_str(), f.tcp.as_str())),
        };
        match o.role {
            Role::Started => self.counters.started += 1,
            Role::Answered => self.counters.answered += 1,
        }
        match (result, transport) {
            (PunchResult::Direct, Some(PunchTransport::QuicV4)) => self.counters.ok.quic_v4 += 1,
            (PunchResult::Direct, Some(PunchTransport::QuicV6)) => self.counters.ok.quic_v6 += 1,
            (PunchResult::Direct, Some(PunchTransport::Tcp)) => self.counters.ok.tcp += 1,
            (PunchResult::Direct, None) => self.counters.ok.other += 1,
            (PunchResult::Relay, _) => {
                self.counters.failed += 1;
                *self.counters.by_reason.entry(reason.unwrap_or(Reason::Other)).or_default() += 1;
            }
        }
        self.peers.retain(|p| p.peer_id != entry.peer_id);
        self.peers.push_front(entry.clone());
        self.peers.truncate(MAX_PEERS);
        entry
    }

    pub fn counters(&self) -> &PunchCounters {
        &self.counters
    }

    /// The `punch` block, with the addresses this node would offer now.
    pub fn status(&self, candidates: &[libp2p::Multiaddr], switches: PunchSwitches) -> PunchStatus {
        PunchStatus {
            reasons_version: REASONS_VERSION,
            offers: candidates.iter().take(MAX_OFFERS).map(Offer::unknown_age).collect(),
            offers_total: candidates.len(),
            withheld: Vec::new(),
            fresh_quic: None,
            retry: None,
            tcp_repair: None,
            ipv6: None,
            router: RouterKind::default(),
            peers: self.peers.iter().cloned().collect(),
            counters: self.counters.clone(),
            switches,
        }
    }

    /// The `punch` block with the address book's view of this node's addresses
    /// ([`crate::own_addrs::OwnAddrBook::status`]).
    pub fn status_from_book(&self, offers: Vec<Offer>, offers_total: usize, withheld: Vec<Withheld>, switches: PunchSwitches) -> PunchStatus {
        let mut s = self.status(&[], switches);
        s.offers = offers.into_iter().take(MAX_OFFERS).collect();
        s.offers_total = offers_total;
        s.withheld = withheld;
        s
    }
}

/// `age=<n>s live=<live|stale>`, or `age=unknown live=unknown` when the address book did not say.
fn note_text(n: Option<&OfferNote>) -> String {
    match n {
        Some(OfferNote { age_s: Some(a), live, .. }) => format!("age={a}s live={}", match live {
            Liveness::Live => "live",
            Liveness::Stale => "stale",
            Liveness::Unknown => "unknown",
        }),
        _ => "age=unknown live=unknown".into(),
    }
}

/// The outcome line's text (one line), e.g.
/// `hole punch outcome peer=12D3… role=answered result=relay transport=none reason=timed_out rounds=3
/// took_ms=8123 relay=12D3… here=[/ip4/…/tcp/4112 age=unknown live=unknown] peer_offered=[/ip4/…/tcp/4111]
/// tried=[/ip4/…/tcp/4111 timed_out] next_try=none`, and with work item B on
/// ` fresh_quic=<dialled|skipped|limited>:<why>` at the end, then with work item C on
/// ` try=<n> next_try_why=<why>`, then with work item D on and a refused TCP address's lock known
/// ` tcp_lock=<n>s`, then with work item E on ` router=<udp>/<tcp>` (the confirmed verdicts), then
/// with D on and a TCP punch dial made ` tcp_order=<first:unanswered_syn_<n>s|waited:no_unanswered_syn>[,…]`.
pub fn outcome_line(e: &PeerPunch) -> String {
    let here: Vec<String> = e.offered_here.iter().enumerate().map(|(i, a)| format!("{a} {}", note_text(e.offered_here_notes.get(i)))).collect();
    let tried: Vec<String> = e.tried.iter().map(|t| format!("{} {}", t.addr, t.result.as_str())).collect();
    let fresh = e.fresh_quic.as_ref().map(|f| format!(" fresh_quic={f}")).unwrap_or_default();
    let retry = match (e.try_n, &e.next_try_why) {
        (Some(n), why) => format!(" try={n} next_try_why={}", why.as_deref().unwrap_or("none")),
        _ => String::new(),
    };
    let tcp_lock = e.tcp_lock_s.map(|s| format!(" tcp_lock={s}s")).unwrap_or_default();
    let router = e.router.as_ref().map(|r| format!(" router={r}")).unwrap_or_default();
    let tcp_order = e.tcp_order.as_ref().map(|o| format!(" tcp_order={o}")).unwrap_or_default();
    format!(
        "hole punch outcome peer={} role={} result={} transport={} reason={} rounds={} took_ms={} relay={} here=[{}] peer_offered=[{}] tried=[{}] next_try={}{}{}{}{}{}",
        e.peer_id,
        e.role.as_str(),
        e.result.as_str(),
        e.transport.map(PunchTransport::as_str).unwrap_or("none"),
        e.reason.map(Reason::as_str).unwrap_or("none"),
        e.rounds,
        e.took_ms.map(|t| t.to_string()).unwrap_or_else(|| "unknown".into()),
        e.relay.as_deref().unwrap_or("unknown"),
        here.join(", "),
        e.offered_by_peer.join(", "),
        tried.join(", "),
        e.next_try_in_s.map(|s| format!("{s}s")).unwrap_or_else(|| "none".into()),
        fresh,
        retry,
        tcp_lock,
        router,
        tcp_order,
    )
}

/// Write the outcome line, at INFO under [`LOG_TARGET`].
pub fn log_outcome(e: &PeerPunch) {
    tracing::info!(target: "openhydra_network::punch", "{}", outcome_line(e));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn ma(s: &str) -> libp2p::Multiaddr {
        s.parse().unwrap()
    }

    fn failed_outcome(peer: &str, failed: Vec<(&str, TriedResult)>) -> Outcome {
        Outcome {
            peer: peer.into(),
            role: Role::Answered,
            ended: Ended::Dials,
            direct_addr: None,
            rounds: 3,
            took_ms: Some(8123),
            relay: Some("12D3KooWRelay".into()),
            offered_here: vec![ma("/ip4/49.36.1.2/tcp/4112"), ma("/ip4/49.36.1.2/udp/38438/quic-v1")],
            offered_here_notes: Vec::new(),
            offered_by_peer: vec![ma("/ip4/1.2.3.4/tcp/4111")],
            failed: failed.into_iter().map(|(a, r)| (ma(a), r)).collect(),
            fresh_quic: None,
            try_n: None,
            next_try_in_s: None,
            next_try_why: None,
            tcp_lock_s: None,
            tcp_order: None,
            router: None,
        }
    }

    /// Work item E's reasons, and the precise "in use" (R1), with E on.
    #[test]
    fn with_the_router_kind_the_router_is_named_and_a_leftover_in_use_is_not_the_reason() {
        use crate::router_kind::{Facts, Mapping::*};
        // The phase-1 gate's f-mac-k3 (masked): each TCP address timed out first, then was "in use".
        let mut o = failed_outcome(
            "p",
            vec![
                ("/ip4/13.203.1.2/tcp/29506", TriedResult::TimedOut),
                ("/ip4/13.203.1.2/tcp/5149", TriedResult::TimedOut),
                ("/ip4/13.203.1.2/tcp/29506", TriedResult::InUse),
                ("/ip4/13.203.1.2/tcp/5149", TriedResult::InUse),
                ("/ip4/13.203.1.2/udp/33485/quic-v1", TriedResult::TimedOut),
                ("/ip4/13.203.1.2/tcp/29506", TriedResult::InUse),
            ],
        );
        o.offered_by_peer = vec![ma("/ip4/13.203.1.2/tcp/29506"), ma("/ip4/13.203.1.2/tcp/5149"), ma("/ip4/13.203.1.2/udp/33485/quic-v1")];
        assert_eq!(reason_of(&o), Some(Reason::InUse), "E off: as before");
        o.router = Some(Facts::default());
        assert_eq!(reason_of(&o), Some(Reason::TimedOut), "E on: its own leftovers are not the reason");
        // A real lock: in use on every attempt.
        let mut lock = failed_outcome("p", vec![("/ip4/1.2.3.4/tcp/4111", TriedResult::InUse), ("/ip4/1.2.3.4/tcp/4111", TriedResult::InUse), ("/ip4/1.2.3.4/udp/4111/quic-v1", TriedResult::TimedOut)]);
        lock.router = Some(Facts::default());
        assert_eq!(reason_of(&lock), Some(Reason::InUse));
        // This device strict on both: its router is the reason (both offered TCP and QUIC v4).
        o.router = Some(Facts { udp: PerDestination, tcp: PerDestination });
        assert_eq!(reason_of(&o), Some(Reason::OwnRouterPerDestination));
        o.router = Some(Facts { udp: SamePort, tcp: PerDestination });
        assert_eq!(reason_of(&o), Some(Reason::TimedOut), "QUIC could have formed here: not the router's doing alone");
        // The peer offered two ports on one IP for every transport: it seems strict.
        o.offered_by_peer.push(ma("/ip4/13.203.1.2/udp/40001/quic-v1"));
        assert_eq!(reason_of(&o), Some(Reason::PeerRouterPerDestination));
        // A success has no reason, whatever the router.
        let mut d = o.clone();
        d.ended = Ended::Direct;
        assert_eq!(reason_of(&d), None);
        // The line names the verdicts at the end, only with E on.
        let mut book = PunchBook::new(Arc::new(ManualClock::new(5)));
        let e = book.record(&o);
        assert!(outcome_line(&e).ends_with(" router=same_port/per_destination"), "{}", outcome_line(&e));
        let mut off = o.clone();
        off.router = None;
        assert!(!outcome_line(&book.record(&off)).contains(" router="));
    }

    #[test]
    fn reason_codes_serialise_to_stable_strings() {
        // An interface: these names must never change (the list may only grow).
        let names: Vec<&str> = Reason::ALL.iter().map(|r| r.as_str()).collect();
        assert_eq!(
            names,
            [
                "no_live_addr_here",
                "no_usable_addr_peer",
                "in_use",
                "timed_out",
                "refused",
                "own_router_per_destination",
                "peer_router_per_destination",
                "udp_blocked",
                "no_answer_to_request",
                "relay_closed",
                "other"
            ]
        );
        for r in Reason::ALL {
            assert_eq!(serde_json::to_value(r).unwrap(), serde_json::json!(r.as_str()));
            let back: Reason = serde_json::from_value(serde_json::json!(r.as_str())).unwrap();
            assert_eq!(back, r);
        }
        assert_eq!(REASONS_VERSION, 1);
        // As map keys too (the counters' by_reason).
        let mut c = PunchCounters::default();
        c.by_reason.insert(Reason::InUse, 2);
        assert_eq!(serde_json::to_value(&c).unwrap()["by_reason"], serde_json::json!({"in_use": 2}));
    }

    #[test]
    fn tried_results_are_classified_from_the_error_chain() {
        use std::io::ErrorKind as K;
        assert_eq!(TriedResult::of_failure(&[K::AddrInUse], "", false), TriedResult::InUse);
        assert_eq!(TriedResult::of_failure(&[K::AddrNotAvailable], "", false), TriedResult::InUse);
        assert_eq!(TriedResult::of_failure(&[], "Address already in use (os error 48)", false), TriedResult::InUse);
        assert_eq!(TriedResult::of_failure(&[K::ConnectionRefused], "", false), TriedResult::Refused);
        assert_eq!(TriedResult::of_failure(&[], "Connection refused (os error 61)", false), TriedResult::Refused);
        assert_eq!(TriedResult::of_failure(&[K::TimedOut], "dial attempt timed out (hole punch)", false), TriedResult::TimedOut);
        assert_eq!(TriedResult::of_failure(&[], "Handshake with the remote timed out", false), TriedResult::TimedOut);
        assert_eq!(TriedResult::of_failure(&[], "TCP connect timed out", false), TriedResult::TimedOut);
        assert_eq!(TriedResult::of_failure(&[], "Multiaddr is not supported", true), TriedResult::Unsupported);
        assert_eq!(TriedResult::of_failure(&[], "noise handshake failed", false), TriedResult::Other);
        // The router test of 20 Dec 2026: an address that answered as another peer.
        assert_eq!(TriedResult::of_failure(&[K::Other], "Unexpected peer ID 12D3KooWAbc (dialled 12D3KooWDef)", false), TriedResult::WrongPeer);
        assert_eq!(TriedResult::of_failure(&[], "Unexpected peer ID: the address reached this node itself", false), TriedResult::WrongPeer);
        assert_eq!(serde_json::to_value(TriedResult::WrongPeer).unwrap(), serde_json::json!("wrong_peer"));
    }

    #[test]
    fn a_punch_whose_addresses_all_answered_as_another_peer_found_nothing_usable_and_says_what_it_tried() {
        let o = failed_outcome("p", vec![("/ip4/127.0.0.1/udp/4100/quic-v1", TriedResult::WrongPeer), ("/ip4/10.99.1.2/udp/4100/quic-v1", TriedResult::WrongPeer)]);
        assert_eq!(reason_of(&o), Some(Reason::NoUsableAddrPeer));
        let mut book = PunchBook::new(Arc::new(ManualClock::new(5)));
        let e = book.record(&o);
        assert_eq!(e.tried.len(), 2);
        assert!(outcome_line(&e).contains("tried=[/ip4/127.0.0.1/udp/4100/quic-v1 wrong_peer, /ip4/10.99.1.2/udp/4100/quic-v1 wrong_peer]"), "{}", outcome_line(&e));
        // Beside a real failure, the real one is the reason.
        let o = failed_outcome("p", vec![("/ip4/127.0.0.1/udp/4100/quic-v1", TriedResult::WrongPeer), ("/ip4/15.207.1.2/tcp/4100", TriedResult::TimedOut)]);
        assert_eq!(reason_of(&o), Some(Reason::TimedOut));
    }

    #[test]
    fn reasons_follow_what_this_side_saw() {
        // The 21:09 IST shape of 19 Dec: one pair in use, three refused, QUIC timed out.
        let o = failed_outcome(
            "p",
            vec![
                ("/ip4/1.2.3.4/tcp/4111", TriedResult::InUse),
                ("/ip4/1.2.3.4/tcp/43303", TriedResult::Refused),
                ("/ip4/1.2.3.4/udp/43853/quic-v1", TriedResult::TimedOut),
            ],
        );
        assert_eq!(reason_of(&o), Some(Reason::InUse));
        let o = failed_outcome("p", vec![("/ip4/1.2.3.4/tcp/43303", TriedResult::Refused), ("/ip4/1.2.3.4/udp/1/quic-v1", TriedResult::TimedOut)]);
        assert_eq!(reason_of(&o), Some(Reason::TimedOut));
        let o = failed_outcome("p", vec![("/ip4/1.2.3.4/tcp/43303", TriedResult::Refused)]);
        assert_eq!(reason_of(&o), Some(Reason::Refused));
        let o = failed_outcome("p", vec![]);
        assert_eq!(reason_of(&o), Some(Reason::NoUsableAddrPeer));
        let o = failed_outcome("p", vec![("/dns4/x/tcp/1", TriedResult::Unsupported)]);
        assert_eq!(reason_of(&o), Some(Reason::NoUsableAddrPeer));
        let o = failed_outcome("p", vec![("/ip4/1.2.3.4/tcp/1", TriedResult::Other)]);
        assert_eq!(reason_of(&o), Some(Reason::Other));
        let mut o = failed_outcome("p", vec![]);
        o.ended = Ended::Exchange { peer_sent_nothing: false };
        assert_eq!(reason_of(&o), Some(Reason::NoAnswerToRequest));
        o.ended = Ended::Exchange { peer_sent_nothing: true };
        assert_eq!(reason_of(&o), Some(Reason::NoUsableAddrPeer));
        o.offered_here.clear();
        assert_eq!(reason_of(&o), Some(Reason::NoLiveAddrHere), "we offered nothing: that comes first");
        o.ended = Ended::RelayClosed;
        assert_eq!(reason_of(&o), Some(Reason::RelayClosed));
        o.ended = Ended::Direct;
        assert_eq!(reason_of(&o), None);
    }

    #[test]
    fn answering_side_failure_counted() {
        let mut b = PunchBook::new(Arc::new(ManualClock::new(1_000)));
        let e = b.record(&failed_outcome("peerA", vec![("/ip4/1.2.3.4/tcp/4111", TriedResult::TimedOut)]));
        assert_eq!(e.role, Role::Answered);
        assert_eq!(e.result, PunchResult::Relay);
        assert_eq!(e.reason, Some(Reason::TimedOut));
        assert_eq!(e.at_unix_ms, 1_000);
        let c = b.counters();
        assert_eq!((c.failed, c.answered, c.started, c.succeeded()), (1, 1, 0, 0));
        assert_eq!(c.by_reason.get(&Reason::TimedOut), Some(&1));
    }

    #[test]
    fn successes_are_counted_by_transport_and_the_latest_per_peer_kept() {
        let clock = Arc::new(ManualClock::new(5_000));
        let mut b = PunchBook::new(clock.clone());
        b.record(&failed_outcome("peerA", vec![("/ip4/1.2.3.4/tcp/4111", TriedResult::Refused)]));
        clock.advance_ms(2_000);
        let mut ok = failed_outcome("peerA", vec![("/ip4/1.2.3.4/tcp/4111", TriedResult::InUse)]);
        ok.ended = Ended::Direct;
        ok.role = Role::Started;
        ok.direct_addr = Some(ma("/ip4/1.2.3.4/udp/4111/quic-v1/p2p/12D3KooWAbLYyX4tHc1TZSBj5hT8nXMYZ1oZMJ5htJGkfBqn2mmr"));
        let e = b.record(&ok);
        assert_eq!(e.transport, Some(PunchTransport::QuicV4));
        assert_eq!(e.reason, None);
        assert_eq!(e.tried.last().unwrap().result, TriedResult::Connected);
        let s = b.status(&[], PunchSwitches::default());
        assert_eq!(s.peers.len(), 1, "one entry per peer: the latest");
        assert_eq!(s.peers[0].at_unix_ms, 7_000);
        assert_eq!(s.counters.ok.quic_v4, 1);
        assert_eq!(s.counters.failed, 1);
        for (addr, t) in [
            ("/ip6/2001:db8::1/udp/1/quic-v1", Some(PunchTransport::QuicV6)),
            ("/ip4/1.2.3.4/tcp/1", Some(PunchTransport::Tcp)),
            ("/ip6/2001:db8::1/tcp/1", Some(PunchTransport::Tcp)),
            ("/ip4/1.2.3.4/tcp/1/p2p/12D3KooWAbLYyX4tHc1TZSBj5hT8nXMYZ1oZMJ5htJGkfBqn2mmr/p2p-circuit", None),
        ] {
            assert_eq!(PunchTransport::of(&ma(addr)), t, "{addr}");
        }
    }

    #[test]
    fn punch_status_is_bounded() {
        let mut b = PunchBook::default();
        let many: Vec<(String, TriedResult)> = (0..40).map(|i| (format!("/ip4/1.2.3.4/tcp/{}", 1000 + i), TriedResult::TimedOut)).collect();
        for i in 0..100 {
            let mut o = failed_outcome(&format!("peer{i}"), vec![]);
            o.failed = many.iter().map(|(a, r)| (ma(a), *r)).collect();
            o.offered_here = (0..40).map(|j| ma(&format!("/ip4/49.36.1.2/tcp/{}", 2000 + j))).collect();
            o.offered_by_peer = o.offered_here.clone();
            b.record(&o);
        }
        let cands: Vec<libp2p::Multiaddr> = (0..20).map(|j| ma(&format!("/ip4/49.36.1.2/udp/{}/quic-v1", 3000 + j))).collect();
        let s = b.status(&cands, PunchSwitches::default());
        assert_eq!(s.peers.len(), MAX_PEERS);
        assert_eq!(s.peers[0].peer_id, "peer99", "newest first");
        assert!(s.peers.iter().all(|p| p.tried.len() <= MAX_ADDRS && p.offered_here.len() <= MAX_ADDRS && p.offered_by_peer.len() <= MAX_ADDRS));
        assert_eq!(s.peers[0].tried.last().unwrap().addr, "/ip4/1.2.3.4/tcp/1039", "the latest attempts are kept");
        assert_eq!(s.offers.len(), MAX_OFFERS);
        assert_eq!(s.offers_total, 20);
        assert_eq!(s.counters.failed, 100, "counters are not bounded by the peer list");
        let bytes = serde_json::to_vec(&s).unwrap().len();
        assert!(bytes < 40_000, "the block stays small: {bytes} bytes");
    }

    #[test]
    fn offers_say_unknown_rather_than_inventing_an_age() {
        let o = Offer::unknown_age(&ma("/ip4/49.36.1.2/udp/38438/quic-v1/p2p/12D3KooWAbLYyX4tHc1TZSBj5hT8nXMYZ1oZMJ5htJGkfBqn2mmr"));
        assert_eq!((o.transport.as_str(), o.family.as_str(), o.age_s, o.live, o.source.as_str()), ("quic", "v4", None, Liveness::Unknown, "unknown"));
        let v = serde_json::to_value(&o).unwrap();
        assert_eq!(v["age_s"], serde_json::Value::Null, "explicitly unknown, not left out");
        assert_eq!(v["live"], "unknown");
        let o = Offer::unknown_age(&ma("/ip6/2001:db8::1/tcp/4112"));
        assert_eq!((o.transport.as_str(), o.family.as_str()), ("tcp", "v6"));
    }

    #[test]
    fn punch_status_has_no_secret_values() {
        let mut b = PunchBook::default();
        b.record(&failed_outcome("12D3KooWAbLYyX4tHc1TZSBj5hT8nXMYZ1oZMJ5htJGkfBqn2mmr", vec![("/ip4/1.2.3.4/tcp/4111", TriedResult::TimedOut)]));
        let s = b.status(&[ma("/ip4/49.36.1.2/tcp/4112")], PunchSwitches::default());
        let text = serde_json::to_string(&s).unwrap();
        // Field names and values: peer ids, addresses, counts and fixed words only.
        for bad in ["token", "secret", "key", "password", "/Users/", "/home/", "\\Users\\", "identity", "prompt"] {
            assert!(!text.to_ascii_lowercase().contains(&bad.to_ascii_lowercase()), "{bad} in {text}");
        }
    }

    #[test]
    fn outcome_line_lists_offered_and_tried_with_ages() {
        let mut b = PunchBook::new(Arc::new(ManualClock::new(1)));
        let e = b.record(&failed_outcome(
            "12D3KooWPeer",
            vec![("/ip4/1.2.3.4/udp/43853/quic-v1", TriedResult::TimedOut), ("/ip4/1.2.3.4/tcp/4111", TriedResult::InUse)],
        ));
        assert_eq!(
            outcome_line(&e),
            "hole punch outcome peer=12D3KooWPeer role=answered result=relay transport=none reason=in_use rounds=3 took_ms=8123 \
             relay=12D3KooWRelay here=[/ip4/49.36.1.2/tcp/4112 age=unknown live=unknown, /ip4/49.36.1.2/udp/38438/quic-v1 age=unknown live=unknown] \
             peer_offered=[/ip4/1.2.3.4/tcp/4111] tried=[/ip4/1.2.3.4/udp/43853/quic-v1 timed_out, /ip4/1.2.3.4/tcp/4111 in_use] next_try=none"
        );
        assert!(!outcome_line(&e).contains('\n'), "one line");
        // With the address book's notes: the real age at the time it was sent.
        let mut o = failed_outcome("12D3KooWPeer", vec![]);
        o.offered_here_notes = vec![
            OfferNote { age_s: Some(3), live: Liveness::Live, source: "bootstrap".into() },
            OfferNote { age_s: Some(41), live: Liveness::Stale, source: "peer".into() },
        ];
        let e = b.record(&o);
        let line = outcome_line(&e);
        assert!(line.contains("here=[/ip4/49.36.1.2/tcp/4112 age=3s live=live, /ip4/49.36.1.2/udp/38438/quic-v1 age=41s live=stale]"), "{line}");
        assert!(line.ends_with(" next_try=none"), "no fresh_quic field when B said nothing: {line}");
        // Work item B's decision for the peer, last on the line.
        o.fresh_quic = Some("limited:per_minute".into());
        let line = outcome_line(&b.record(&o));
        assert!(line.ends_with(" next_try=none fresh_quic=limited:per_minute"), "{line}");
        // Work item C: when the next round is due and why, and which round this was, last.
        o.try_n = Some(1);
        o.next_try_in_s = Some(15);
        o.next_try_why = Some("backoff".into());
        let e = b.record(&o);
        let line = outcome_line(&e);
        assert!(line.ends_with(" next_try=15s fresh_quic=limited:per_minute try=1 next_try_why=backoff"), "{line}");
        let v = serde_json::to_value(&e).unwrap();
        assert_eq!((v["try"].clone(), v["next_try_in_s"].clone(), v["next_try_why"].clone()), (serde_json::json!(1), serde_json::json!(15), serde_json::json!("backoff")));
        // With C off none of it is there.
        o.try_n = None;
        o.next_try_in_s = None;
        o.next_try_why = None;
        let e = b.record(&o);
        assert!(!outcome_line(&e).contains(" try="));
        let v = serde_json::to_value(&e).unwrap();
        assert!(v.get("try").is_none() && v.get("next_try_why").is_none() && v.get("next_try_in_s").is_none());
        // Work item D: a refused TCP address's lock, at the very end; absent when not known.
        assert!(!outcome_line(&e).contains("tcp_lock="));
        o.try_n = Some(2);
        o.next_try_why = Some("tcp_lockout".into());
        o.tcp_lock_s = Some(28);
        let e = b.record(&o);
        assert!(outcome_line(&e).ends_with(" try=2 next_try_why=tcp_lockout tcp_lock=28s"), "{}", outcome_line(&e));
        assert_eq!(serde_json::to_value(&e).unwrap()["tcp_lock_s"], serde_json::json!(28));
        // TCP punch order: absent until a TCP punch dial was made, then last on the line.
        assert!(!outcome_line(&e).contains("tcp_order="));
        assert!(serde_json::to_value(&e).unwrap().get("tcp_order").is_none());
        o.tcp_order = Some("waited:no_unanswered_syn,first:unanswered_syn_3s".into());
        let e = b.record(&o);
        assert!(outcome_line(&e).ends_with(" tcp_lock=28s tcp_order=waited:no_unanswered_syn,first:unanswered_syn_3s"), "{}", outcome_line(&e));
        assert_eq!(serde_json::to_value(&e).unwrap()["tcp_order"], serde_json::json!("waited:no_unanswered_syn,first:unanswered_syn_3s"));
    }

    #[test]
    fn switches_follow_the_flags_and_the_kill_switch() {
        let s = PunchSwitches::default();
        assert!(!s.legacy && s.address_book && s.fresh_quic && s.retry && s.tcp_repair && s.router_probe && s.ipv6, "A-F on by default");
        assert_eq!(s.built, vec!["address_book".to_string(), "fresh_quic".to_string(), "retry".to_string(), "tcp_repair".to_string(), "router_probe".to_string(), "ipv6".to_string()], "phases 1 to 4 build work items A, B, C, D, E and F");
        assert!(!s.hold_relay_dial && !s.retry_circuit, "C's consumer-side extras off by default (decision 9)");
        let s = PunchSwitches::from_config(&PunchConfig { address_book: false, ..PunchConfig::default() });
        assert!(!s.address_book && !s.fresh_quic && !s.retry && !s.router_probe, "B, C and E work with A only");
        let s = PunchSwitches::from_config(&PunchConfig { hold_relay_dial: true, retry_circuit: true, ..PunchConfig::default() });
        assert!(s.hold_relay_dial && s.retry_circuit, "each extra by its own flag");
        let s = PunchSwitches::from_config(&PunchConfig { hold_relay_dial: true, retry_circuit: true, retry: false, ..PunchConfig::default() });
        assert!(!s.hold_relay_dial && !s.retry_circuit, "the extras are part of C: off with it");
        let s = PunchSwitches::from_config(&PunchConfig { hold_relay_dial: true, fresh_quic: false, ..PunchConfig::default() });
        assert!(!s.hold_relay_dial, "the hold waits for B's dial: off without B");
        let s = PunchSwitches::from_config(&PunchConfig { retry: false, ..PunchConfig::default() });
        assert!(!s.retry && s.address_book);
        let s = PunchSwitches::from_config(&PunchConfig { legacy: true, ..PunchConfig::default() });
        assert!(s.legacy && !s.address_book && !s.fresh_quic && !s.retry && !s.tcp_repair && !s.router_probe && !s.ipv6, "the kill switch turns every item off");
        let s = PunchSwitches::from_config(&PunchConfig { legacy: true, hold_relay_dial: true, retry_circuit: true, ..PunchConfig::default() });
        assert!(!s.hold_relay_dial && !s.retry_circuit, "and the extras");
        let v = serde_json::to_value(PunchSwitches::default()).unwrap();
        for k in ["legacy", "address_book", "fresh_quic", "retry", "tcp_repair", "router_probe", "ipv6", "built"] {
            assert!(v.get(k).is_some(), "{k}");
        }
    }

    #[test]
    fn outcome_line_written_under_quiet_filter() {
        use std::io::Write;
        use tracing_subscriber::layer::SubscriberExt;
        #[derive(Clone, Default)]
        struct Buf(Arc<std::sync::Mutex<Vec<u8>>>);
        impl Write for Buf {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let buf = Buf::default();
        let w = buf.clone();
        let sub = tracing_subscriber::registry()
            .with(tracing_subscriber::EnvFilter::new(QUIET_FILTER))
            .with(tracing_subscriber::fmt::layer().with_ansi(false).with_writer(move || w.clone()));
        tracing::subscriber::with_default(sub, || {
            tracing::info!(target: "openhydra_network::event_loop", "an ordinary info line");
            let e = PunchBook::default().record(&failed_outcome("12D3KooWPeer", vec![]));
            log_outcome(&e);
        });
        let out = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        assert!(out.contains("INFO openhydra_network::punch: hole punch outcome peer=12D3KooWPeer"), "{out}");
        assert!(!out.contains("an ordinary info line"), "nothing else changes: {out}");
    }
}
