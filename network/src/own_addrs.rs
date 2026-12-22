// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! This node's own outside addresses, as peers and tests saw them: the one verified address book
//! of the hole-punch reliability plan (work item A, phase 1, 20 Dec 2026). It replaces, for what a
//! hole punch offers, the patched DCUtR's cache of the last 20 reported addresses, which kept no
//! age, no connection, no socket and no observer, and so offered dead and guessed addresses.
//!
//! Not to be confused with [`crate::address_book`] (PEERS' addresses, for our own dials) or
//! [`crate::observed`] (one observed IP, for the app's map).
//!
//! What it holds, per observation: the address as observed (raw, never translated), its transport
//! and family, the local socket it was seen from ([`Socket`]: the listening socket, a new port, a
//! socket nothing listens on), who observed it and what kind of observer ([`ObserverKind`]), the
//! connection that produced it, whether that connection is still open, and when it was first seen,
//! last seen and closed. Confirmations by the address test (AutoNAT) or a port mapping (UPnP, PCP)
//! are kept beside them.
//!
//! What it offers ([`OwnAddrBook::offer`]), per the owner's decisions of 20 Dec 2026
//! (`DECISIONS.md`, "Work item A: the offer order"): at most [`MAX_OFFERED`] addresses, at most
//! [`MAX_PER_KIND`] per transport and family, ranked by [`Class`]; a confirmed address goes first
//! within its own transport and family; one place each is reserved for the best QUIC IPv4, QUIC IPv6
//! and TCP IPv4 entry. Never offered: an entry with no network part, one seen from a new-port or
//! non-listening socket, a translated address (identify's raw observation is all that is kept), a
//! home-network address towards a peer outside that network, one that a single peer alone reported
//! (unless a bootstrap or a second peer reported the same IP, or it is an IP of this device). An
//! IPv6 address goes through [`ipv6_announceable`] (the seam work item F fills in phase 4).
//!
//! Lifetimes (measured 20 Dec 2026, `M1-M4-measurements.md`): QUIC on IPv4 is usable while its
//! connection is open, and for [`QUIC_V4_GRACE_LONG_MS`] after the close of a connection that is
//! known to have carried traffic both ways spread over more than [`TWO_WAY_MIN_MS`]
//! ([`QUIC_V4_GRACE_SHORT_MS`] whenever that is not known; see [`OwnAddrBook::two_way_traffic`]); TCP on IPv4 while
//! some TCP connection from the listening port is open, plus [`TCP_V4_GRACE_MS`]; an address that is
//! one of this device's own listen addresses (IPv6, a LAN, a host with a public interface address)
//! while that listen address exists. A listen address that expires only makes the entries it
//! carries suspect for [`SUSPECT_MS`]: not offered meanwhile, back if it returns, deleted if not.
//!
//! The patched DCUtR reads the book when it builds each hole-punch message (both sides), through
//! [`OwnAddrs`]'s [`libp2p::dcutr::CandidateSource`]. Pure data otherwise: no I/O, every method
//! takes the time (ms on [`crate::punch::Clock::now_mono_ms`]) from its caller.

use std::collections::{HashMap, HashSet, VecDeque};
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex, Weak};

use libp2p::core::transport::PortUse;
use libp2p::core::ConnectedPoint;
use libp2p::multiaddr::Protocol;
use libp2p::swarm::ConnectionId;
use libp2p::{Multiaddr, PeerId};

use crate::punch::{Clock, Liveness, Offer, OfferNote, Withheld};

/// A QUIC IPv4 address stays offered this long after its connection closed, when the connection is
/// known to have carried traffic both ways spread over more than [`TWO_WAY_MIN_MS`] (a router's
/// mapping after such traffic: alive at 110-115 s, M3).
pub const QUIC_V4_GRACE_LONG_MS: u64 = 30_000;
/// ... and this long otherwise, whenever that is not known (a mapping made by one exchange: alive at
/// 28 s, gone at 32 s, M3). A connection up 3 s whose only traffic was identify at its start is this case.
pub const QUIC_V4_GRACE_SHORT_MS: u64 = 20_000;
/// Two-way traffic must spread over more than this for the longer lifetime.
pub const TWO_WAY_MIN_MS: u64 = 2_000;
/// The QUIC idle timeout in use: libp2p-quic's default `max_idle_timeout` (10 s,
/// `patched-deps/libp2p-quic/src/config.rs`), which `transport::build_quic_transport` does not change;
/// quinn uses the smaller of both sides' values, so at most this. A QUIC connection still alive more
/// than `TWO_WAY_MIN_MS + QUIC_MAX_IDLE_MS` after it opened has received a packet from the peer more
/// than 2 s after it opened (else it would have timed out), and it sends its own keep-alives (every
/// 5 s, the same config): proof of two-way traffic spread over more than 2 s. Checked by a test.
pub const QUIC_MAX_IDLE_MS: u64 = 10_000;
/// A TCP IPv4 address stays offered this long after the last TCP connection from the listening
/// port closed.
pub const TCP_V4_GRACE_MS: u64 = 5_000;
/// How long an expired listen address leaves its entries suspect before they go.
pub const SUSPECT_MS: u64 = 10_000;
/// At most this many addresses in one hole-punch message.
pub const MAX_OFFERED: usize = 6;
/// At most this many per transport and family.
pub const MAX_PER_KIND: usize = 2;
/// At most this many observations kept in all, and per observer.
pub const MAX_ENTRIES: usize = 64;
pub const MAX_PER_OBSERVER: usize = 8;
/// An observation that can no longer be offered is kept this long after its connection closed, as
/// evidence (status, work items B and E), then dropped.
pub const EVIDENCE_KEEP_MS: u64 = 60_000;
/// A TCP dial's local socket, noted by the transport, waits this long for its connection.
const TCP_NOTE_KEEP_MS: u64 = 60_000;
/// The last answer to this many peers is kept, for the ages in the outcome line.
const MAX_LAST_OFFERS: usize = 64;
/// Port disagreements kept (the latest).
const MAX_DISAGREEMENTS: usize = 8;
/// At most this many withheld addresses are listed in the status.
const MAX_WITHHELD: usize = 8;

/// The one place that decides whether an IPv6 address of this device may be announced in a hole
/// punch (the scope rule for non-global addresses applies separately). Work item F (phase 4, owner's
/// decision 12): temporary addresses only, and none at all where the system has them turned off
/// ([`crate::ipv6_announce::announceable`]); with `--punch-ipv6 off` every address may, as before.
pub fn ipv6_announceable(ip: &std::net::Ipv6Addr) -> bool {
    crate::ipv6_announce::announceable(ip)
}

/// TCP or QUIC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Transport {
    Tcp,
    Quic,
}

impl Transport {
    pub fn as_str(self) -> &'static str {
        match self {
            Transport::Tcp => "tcp",
            Transport::Quic => "quic",
        }
    }
}

/// IPv4 or IPv6.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Family {
    V4,
    V6,
}

impl Family {
    pub fn of(ip: &IpAddr) -> Family {
        if ip.is_ipv4() {
            Family::V4
        } else {
            Family::V6
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Family::V4 => "v4",
            Family::V6 => "v6",
        }
    }
}

/// The local socket a connection (and so an observation) went through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Socket {
    /// The listening socket, on this port: the only one whose outside mapping a peer can dial.
    Listening(u16),
    /// A socket of its own (a `PortUse::New` dial, or libp2p-tcp's silent re-dial from a new port
    /// when the listening port's pair was busy, Linux).
    NewPort,
    /// A socket nothing listens on (QUIC's separate dialer when there is no listener of the family;
    /// a TCP dial with no listener of the family).
    NonListening,
    /// Not known (a TCP dial whose local port the transport did not note, or an ambiguous one).
    Unknown,
}

impl Socket {
    pub fn label(self) -> String {
        match self {
            Socket::Listening(p) => format!("listening:{p}"),
            Socket::NewPort => "new_port".into(),
            Socket::NonListening => "non_listening".into(),
            Socket::Unknown => "unknown".into(),
        }
    }
}

/// Who reported an address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObserverKind {
    /// A bootstrap or relay this node uses (OpenHydra's own on the public network): trusted alone.
    Bootstrap,
    /// Any other peer: trusted once a bootstrap or a second peer reports the same IP.
    Peer,
    /// The address test (AutoNAT) found the address reachable: a confirmation.
    AddressTest,
    /// A port mapping (UPnP, PCP) gave the address: a confirmation.
    PortMapping,
    /// One of this device's own (non-global) listen addresses, offered only where a home-network
    /// address may be (a peer on this network, or a private deployment).
    Local,
}

impl ObserverKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ObserverKind::Bootstrap => "bootstrap",
            ObserverKind::Peer => "peer",
            ObserverKind::AddressTest => "address_test",
            ObserverKind::PortMapping => "port_mapping",
            ObserverKind::Local => "this_device",
        }
    }
    fn confirms(self) -> bool {
        matches!(self, ObserverKind::AddressTest | ObserverKind::PortMapping)
    }
}

/// The owner's offer order (`DECISIONS.md`, 20 Dec 2026), best first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    /// 1. QUIC on IPv4 with its connection open (or an address of this device's own).
    QuicV4Open = 1,
    /// 2. QUIC on IPv6, on a live address of this device.
    QuicV6 = 2,
    /// 3. TCP on IPv4 that two or more observers agree on.
    TcpV4Agreed = 3,
    /// 4. TCP on IPv6, on a live address of this device.
    TcpV6 = 4,
    /// 5. TCP on IPv4 from one observer.
    TcpV4Single = 5,
    /// 6. QUIC on IPv4 whose connection closed less than its lifetime ago.
    QuicV4Recent = 6,
}

impl Class {
    pub fn as_str(self) -> &'static str {
        match self {
            Class::QuicV4Open => "quic_v4_open",
            Class::QuicV6 => "quic_v6",
            Class::TcpV4Agreed => "tcp_v4_agreed",
            Class::TcpV6 => "tcp_v6",
            Class::TcpV4Single => "tcp_v4_single",
            Class::QuicV4Recent => "quic_v4_recent",
        }
    }
    /// The best class of a transport and family (where a confirmed address goes).
    fn top(t: Transport, f: Family) -> Class {
        match (t, f) {
            (Transport::Quic, Family::V4) => Class::QuicV4Open,
            (Transport::Quic, Family::V6) => Class::QuicV6,
            (Transport::Tcp, Family::V4) => Class::TcpV4Agreed,
            (Transport::Tcp, Family::V6) => Class::TcpV6,
        }
    }
}

/// An address split into what the rules look at. `base`: without any `/p2p/…`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parsed {
    pub base: Multiaddr,
    pub ip: IpAddr,
    pub port: u16,
    pub transport: Transport,
    pub family: Family,
}

/// `addr` as `/ip4|ip6/<ip>/tcp/<port>` or `/ip4|ip6/<ip>/udp/<port>/quic-v1`, with an optional
/// trailing `/p2p/<id>`; `None` for anything else (no network part, a bare `/p2p/…`, a circuit, a DNS
/// name, another transport).
pub fn parse(addr: &Multiaddr) -> Option<Parsed> {
    let mut it = addr.iter();
    let ip: IpAddr = match it.next()? {
        Protocol::Ip4(ip) => ip.into(),
        Protocol::Ip6(ip) => ip.into(),
        _ => return None,
    };
    let (port, transport) = match it.next()? {
        Protocol::Tcp(p) => (p, Transport::Tcp),
        Protocol::Udp(p) => match it.next()? {
            Protocol::QuicV1 => (p, Transport::Quic),
            _ => return None,
        },
        _ => return None,
    };
    match it.next() {
        None | Some(Protocol::P2p(_)) => {}
        _ => return None,
    }
    if it.next().is_some() || port == 0 || ip.is_unspecified() {
        return None;
    }
    let mut base = Multiaddr::empty().with(match ip {
        IpAddr::V4(v4) => Protocol::Ip4(v4),
        IpAddr::V6(v6) => Protocol::Ip6(v6),
    });
    base = match transport {
        Transport::Tcp => base.with(Protocol::Tcp(port)),
        Transport::Quic => base.with(Protocol::Udp(port)).with(Protocol::QuicV1),
    };
    Some(Parsed { base, ip, port, transport, family: Family::of(&ip) })
}

/// IPv4 ranges virtual interfaces use (container bridges, Tailscale/carrier NAT, libvirt, macOS
/// virtualization) and link-local: their going away is not leaving a network (as the DCUtR patch of
/// 29 Oct 2026 had it).
fn is_virtual_v4(ip: std::net::Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_link_local()
        || (o[0] == 172 && (16..32).contains(&o[1]))
        || (o[0] == 100 && (64..128).contains(&o[1]))
        || (o[0] == 192 && o[1] == 168 && (o[2] == 122 || o[2] == 64))
}

fn non_global(ip: IpAddr) -> bool {
    crate::event_loop::is_non_global_ip(ip)
}

/// One observation: an address one observer reported on one connection.
#[derive(Debug, Clone)]
struct Seen {
    p: Parsed,
    socket: Socket,
    observer: PeerId,
    kind: ObserverKind,
    conn: ConnectionId,
    open: bool,
    first_ms: u64,
    last_ms: u64,
    closed_ms: Option<u64>,
    /// Its connection is known to have carried two-way traffic spread over more than
    /// [`TWO_WAY_MIN_MS`] (decided when it closed): the longer QUIC lifetime.
    long: bool,
    /// The TCP listening-port period it was seen in (see [`TcpLink`]).
    tcp_period: u64,
    /// Suspect since a listen address expired: (that address, deleted at).
    suspect: Option<(Multiaddr, u64)>,
}

/// A direct connection this node holds, as far as the book needs it.
#[derive(Debug, Clone)]
struct Conn {
    transport: Transport,
    family: Family,
    socket: Socket,
    /// A TCP connection from the listening port that keeps the router's mapping (towards a global
    /// address, or any on a private deployment).
    keeps_tcp_mapping: bool,
    established_ms: u64,
    /// An exchange both ways (a ping answered, identify) was seen on it more than [`TWO_WAY_MIN_MS`]
    /// after it opened.
    two_way: bool,
}

impl Conn {
    /// Whether it is known, at `now`, to have carried two-way traffic spread over more than 2 s.
    fn two_way_by(&self, now: u64) -> bool {
        self.two_way || (self.transport == Transport::Quic && now.saturating_sub(self.established_ms) > TWO_WAY_MIN_MS + QUIC_MAX_IDLE_MS)
    }
}

/// TCP connections from the listening port, per family. A "period" lasts while at least one is
/// open (bridged by [`TCP_V4_GRACE_MS`]); a TCP observation is live only in the period it was made
/// in, so a mapping that may have changed during a gap is never offered again.
#[derive(Debug, Clone, Default)]
struct TcpLink {
    open: usize,
    zero_ms: Option<u64>,
    period: u64,
}

impl TcpLink {
    fn live(&self, now: u64) -> bool {
        self.open > 0 || self.zero_ms.is_some_and(|z| now.saturating_sub(z) < TCP_V4_GRACE_MS)
    }
}

/// One of this node's listen addresses.
#[derive(Debug, Clone)]
struct Listen {
    p: Parsed,
    /// Expired at; deleted [`SUSPECT_MS`] later unless it returns.
    expired_ms: Option<u64>,
}

/// How a peer is reached on one connection (work item A's correction of 20 Dec 2026: who may be
/// sent this device's loopback and home-network addresses).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Link {
    /// A direct connection to this remote IP.
    Direct(IpAddr),
    /// A relayed connection through this relay.
    Relayed(PeerId),
}

/// Where a server (a bootstrap or relay this node uses) can be reached from, by its own listen
/// addresses (identify): only on this host (every address loopback), only on a private network
/// (every address non-global), or from anywhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    Loopback,
    Private,
    Public,
}

/// What this node knows of a peer's place: on this same host, or on a network this device is on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Scope {
    host: bool,
    net: bool,
}

/// At most this many servers' reach kept.
const MAX_SERVER_REACH: usize = 64;

/// Observers that disagree on the outside port for one local socket (work item E reads these; the
/// book does not act on them).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortDisagreement {
    pub transport: Transport,
    pub family: Family,
    /// The listening socket's port.
    pub local_port: u16,
    /// The outside IP the observers agree on.
    pub outside_ip: IpAddr,
    /// Each outside port seen, with how many observers saw it (on connections open at the time).
    pub ports: Vec<(u16, usize)>,
    /// When it was (last) seen.
    pub at_ms: u64,
}

/// One bootstrap's report of this device's listening socket ([`OwnAddrBook::bootstrap_reports`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootstrapReport {
    pub conn: ConnectionId,
    pub observer: PeerId,
    pub transport: Transport,
    pub family: Family,
    pub local_port: u16,
    pub ip: IpAddr,
    pub port: u16,
    /// When it was last refreshed (an identify answer on the connection).
    pub at_ms: u64,
    /// One of this device's own listen addresses (no NAT between).
    pub ours: bool,
}

/// One address of an answer, with what the book knew of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OfferedAddr {
    /// With `/p2p/<this node>`, as it goes on the wire.
    pub addr: Multiaddr,
    pub base: Multiaddr,
    pub transport: Transport,
    pub family: Family,
    /// `None` for a fallback entry (not live, not trusted or suspect).
    pub class: Option<Class>,
    pub confirmed: bool,
    /// Who reported it (the strongest kind), or `peers` for two or more ordinary peers.
    pub source: &'static str,
    /// Distinct observers whose report still counts.
    pub observers: usize,
    pub socket: Socket,
    pub age_ms: u64,
    pub conn_open: bool,
}

/// An answer: the addresses, and whether it is the never-empty fallback (nothing passed the rules;
/// work item C can decide not to start an exchange on it).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OfferList {
    pub addrs: Vec<OfferedAddr>,
    pub fallback: bool,
}

impl OfferList {
    pub fn multiaddrs(&self) -> Vec<Multiaddr> {
        self.addrs.iter().map(|a| a.addr.clone()).collect()
    }
}

/// Everything known about one address, before the rules pick.
#[derive(Debug, Clone)]
struct Cand {
    p: Parsed,
    class: Option<Class>,
    confirmed: Option<ObserverKind>,
    trusted: bool,
    suspect: bool,
    local: bool,
    /// Seen from the listening socket (or a confirmation, or this device's own).
    listening: bool,
    socket: Socket,
    observers: usize,
    source: &'static str,
    last_ms: u64,
    conn_open: bool,
    /// Observed or confirmed (not only this device's own listen address).
    held: bool,
}

/// Why an address held is not offered (status).
fn why_not(c: &Cand, scope_ok: bool) -> &'static str {
    if !c.listening {
        match c.socket {
            Socket::NewPort => "new_port_socket",
            Socket::NonListening => "non_listening_socket",
            _ => "unknown_socket",
        }
    } else if !scope_ok {
        "home_network"
    } else if c.p.family == Family::V6 && !matches!(c.p.ip, IpAddr::V6(v6) if ipv6_announceable(&v6)) {
        "ipv6_not_announceable"
    } else if c.suspect {
        "suspect"
    } else if c.class.is_none() {
        "stale"
    } else if !c.trusted {
        "single_peer"
    } else {
        "limit"
    }
}

/// The last answer to one peer (for the outcome line's ages).
#[derive(Debug, Clone)]
struct LastOffer {
    peer: PeerId,
    notes: Vec<(String, OfferNote)>,
}

/// The book. Owned by [`OwnAddrs`] (shared with DCUtR's handlers and the TCP transport).
#[derive(Debug)]
pub struct OwnAddrBook {
    me: PeerId,
    seen: Vec<Seen>,
    conns: HashMap<ConnectionId, Conn>,
    listens: Vec<Listen>,
    confirmed: HashMap<Multiaddr, (ObserverKind, u64)>,
    tcp: HashMap<Family, TcpLink>,
    lan_peers: HashSet<PeerId>,
    public: bool,
    tcp_notes: VecDeque<(SocketAddr, SocketAddr, u64)>,
    last_offers: VecDeque<LastOffer>,
    disagreements: VecDeque<PortDisagreement>,
    refused: HashMap<&'static str, u64>,
    next_test_conn: usize,
    /// Every open connection's peer and how it is reached ([`OwnAddrBook::peer_link`]).
    peer_links: HashMap<ConnectionId, (PeerId, Link)>,
    /// Servers' reach, from their identify ([`OwnAddrBook::server_listen_addrs`]).
    server_reach: HashMap<PeerId, Reach>,
}

impl OwnAddrBook {
    pub fn new(me: PeerId) -> OwnAddrBook {
        OwnAddrBook {
            me,
            seen: Vec::new(),
            conns: HashMap::new(),
            listens: Vec::new(),
            confirmed: HashMap::new(),
            tcp: HashMap::new(),
            lan_peers: HashSet::new(),
            public: false,
            tcp_notes: VecDeque::new(),
            last_offers: VecDeque::new(),
            disagreements: VecDeque::new(),
            refused: HashMap::new(),
            next_test_conn: usize::MAX,
            peer_links: HashMap::new(),
            server_reach: HashMap::new(),
        }
    }

    // ── settings ────────────────────────────────────────────────────────────────────────────────

    /// On OpenHydra's public network a home-network address goes only to a peer on this network; on
    /// a private deployment (or a local test) anywhere.
    pub fn set_public_network(&mut self, public: bool) {
        self.public = public;
    }

    /// `peer` is (or no longer is) reached over this network (a connection to a non-global address).
    pub fn set_lan_peer(&mut self, peer: PeerId, on_lan: bool) {
        if on_lan {
            self.lan_peers.insert(peer);
        } else {
            self.lan_peers.remove(&peer);
        }
    }

    /// A connection to `peer` came up, reached as `link` (direct to an IP, or through a relay). Gone
    /// again with [`OwnAddrBook::connection_closed`].
    pub fn peer_link(&mut self, conn: ConnectionId, peer: PeerId, link: Link) {
        self.peer_links.insert(conn, (peer, link));
    }

    /// A server (bootstrap or relay this node uses) told its listen addresses (identify): where it
    /// can be reached from decides whether a peer that reaches this device through it is on this
    /// host (a relay listening on loopback only) or on a private network (one listening on
    /// non-global addresses only).
    pub fn server_listen_addrs(&mut self, server: PeerId, addrs: &[Multiaddr]) {
        let ips: Vec<IpAddr> = addrs
            .iter()
            .filter(|a| !a.iter().any(|p| p == Protocol::P2pCircuit))
            .filter_map(|a| match a.iter().next() {
                Some(Protocol::Ip4(ip)) => Some(IpAddr::V4(ip)),
                Some(Protocol::Ip6(ip)) => Some(IpAddr::V6(ip)),
                _ => None,
            })
            .collect();
        if ips.is_empty() {
            return;
        }
        let reach = if ips.iter().all(|ip| ip.is_loopback()) {
            Reach::Loopback
        } else if ips.iter().all(|ip| non_global(*ip)) {
            Reach::Private
        } else {
            Reach::Public
        };
        if self.server_reach.len() >= MAX_SERVER_REACH && !self.server_reach.contains_key(&server) {
            return;
        }
        self.server_reach.insert(server, reach);
    }

    /// Where `to` is, as far as this device can tell (`None`: the status's view, a peer reaching this
    /// device through a server it holds now). On this host: a direct connection to it over loopback,
    /// or a relayed one through a relay that listens on loopback only. On a network this device is
    /// on: that, or a direct connection to a non-global address (a LAN), or a relayed one through a
    /// relay that listens on non-global addresses only.
    fn scope_of(&self, to: Option<&PeerId>) -> Scope {
        let mut s = Scope::default();
        let reach = |r: &PeerId| self.server_reach.get(r).copied();
        match to {
            Some(peer) => {
                for (p, link) in self.peer_links.values() {
                    if p != peer {
                        continue;
                    }
                    match link {
                        Link::Direct(ip) if ip.is_loopback() => s.host = true,
                        Link::Direct(ip) if non_global(*ip) => s.net = true,
                        Link::Relayed(r) if reach(r) == Some(Reach::Loopback) => s.host = true,
                        Link::Relayed(r) if reach(r) == Some(Reach::Private) => s.net = true,
                        _ => {}
                    }
                }
                s.net |= self.lan_peers.contains(peer);
            }
            None => {
                for (p, link) in self.peer_links.values() {
                    if !matches!(link, Link::Direct(_)) {
                        continue;
                    }
                    match reach(p) {
                        Some(Reach::Loopback) => s.host = true,
                        Some(Reach::Private) => s.net = true,
                        _ => {}
                    }
                }
                s.net |= !self.lan_peers.is_empty();
            }
        }
        s.net |= s.host;
        s
    }

    // ── feeding ─────────────────────────────────────────────────────────────────────────────────

    /// A listen address of ours came up (or came back).
    pub fn listen_added(&mut self, addr: &Multiaddr, now: u64) {
        self.prune(now);
        let Some(p) = parse(addr) else { return };
        match self.listens.iter_mut().find(|l| l.p.base == p.base) {
            Some(l) => l.expired_ms = None,
            None => self.listens.push(Listen { p: p.clone(), expired_ms: None }),
        }
        for s in &mut self.seen {
            if s.suspect.as_ref().is_some_and(|(cause, _)| *cause == p.base) {
                s.suspect = None;
            }
        }
    }

    /// A listen address of ours went away. Its entries are suspect for [`SUSPECT_MS`], not deleted:
    /// those on its IP (no NAT there), and, when it was the last real IPv4 listen address of its
    /// transport, every IPv4 entry of that transport seen from the listening socket (behind NAT they
    /// carry the router's address, which can't be told apart per interface). Loopback and
    /// virtual-interface addresses touch only entries on their own IP.
    pub fn listen_expired(&mut self, addr: &Multiaddr, now: u64) {
        self.prune(now);
        let Some(p) = parse(addr) else { return };
        let Some(l) = self.listens.iter_mut().find(|l| l.p.base == p.base) else { return };
        if l.expired_ms.is_some() {
            return;
        }
        l.expired_ms = Some(now);
        let real_v4 = |ip: &IpAddr| matches!(ip, IpAddr::V4(v4) if !v4.is_loopback() && !is_virtual_v4(*v4));
        let other_real_v4 = self.listens.iter().any(|o| o.expired_ms.is_none() && o.p.transport == p.transport && real_v4(&o.p.ip));
        let all_v4 = real_v4(&p.ip) && !other_real_v4;
        let until = now + SUSPECT_MS;
        for s in &mut self.seen {
            let on_ip = s.p.ip == p.ip && s.p.transport == p.transport;
            let behind_nat = all_v4 && s.p.family == Family::V4 && s.p.transport == p.transport && matches!(s.socket, Socket::Listening(_));
            if on_ip || behind_nat {
                s.suspect = Some((p.base.clone(), until));
            }
        }
    }

    /// The transport noted a TCP dial's sockets (`local` → `remote`), before its handshakes.
    pub fn note_tcp_socket(&mut self, local: SocketAddr, remote: SocketAddr, now: u64) {
        while self.tcp_notes.front().is_some_and(|(_, _, at)| now.saturating_sub(*at) > TCP_NOTE_KEEP_MS) {
            self.tcp_notes.pop_front();
        }
        self.tcp_notes.push_back((local, remote, now));
        while self.tcp_notes.len() > 256 {
            self.tcp_notes.pop_front();
        }
    }

    /// The local socket of a TCP dial to `remote` that just connected: the noted one, if exactly one
    /// local port was noted for that remote (taken out); `None` if none or several (ambiguous).
    pub fn take_tcp_local(&mut self, remote: SocketAddr, now: u64) -> Option<SocketAddr> {
        let fresh = |at: u64| now.saturating_sub(at) <= TCP_NOTE_KEEP_MS;
        let ports: HashSet<u16> = self.tcp_notes.iter().filter(|(_, r, at)| *r == remote && fresh(*at)).map(|(l, _, _)| l.port()).collect();
        if ports.len() != 1 {
            return None;
        }
        let i = self.tcp_notes.iter().position(|(_, r, at)| *r == remote && fresh(*at))?;
        self.tcp_notes.remove(i).map(|(l, _, _)| l)
    }

    /// The local socket of a direct connection, from its endpoint and (TCP dials) the local socket
    /// the transport noted; `None` for a relayed connection or an address the book can't read.
    /// libp2p-tcp re-dials from a new port when the listening port's pair is busy (Linux) while the
    /// connection still says `PortUse::Reuse`: the noted local port is what counts, not the option.
    pub fn socket_of(&self, endpoint: &ConnectedPoint, tcp_local: Option<SocketAddr>) -> Option<Socket> {
        if endpoint.is_relayed() {
            return None;
        }
        match endpoint {
            ConnectedPoint::Listener { local_addr, .. } => {
                let p = parse(local_addr)?;
                Some(if self.listen_ports(p.transport, p.family).contains(&p.port) { Socket::Listening(p.port) } else { Socket::Unknown })
            }
            ConnectedPoint::Dialer { address, port_use, .. } => {
                let p = parse(address)?;
                let ports = self.listen_ports(p.transport, p.family);
                Some(match (p.transport, port_use) {
                    (Transport::Quic, PortUse::New) => Socket::NewPort,
                    (Transport::Quic, _) => match ports.len() {
                        0 => Socket::NonListening,
                        1 => Socket::Listening(*ports.iter().next().expect("one port")),
                        _ => Socket::Unknown,
                    },
                    (Transport::Tcp, _) => match tcp_local {
                        None => Socket::Unknown,
                        Some(l) if ports.contains(&l.port()) => Socket::Listening(l.port()),
                        Some(_) if *port_use == PortUse::New || !ports.is_empty() => Socket::NewPort,
                        Some(_) => Socket::NonListening,
                    },
                })
            }
        }
    }

    /// A connection came up, as the swarm reports it: a direct one is recorded with its socket (for a
    /// TCP dial, the local socket the transport noted for its remote); a relayed one is not.
    pub fn on_established(&mut self, conn: ConnectionId, endpoint: &ConnectedPoint, now: u64) {
        if endpoint.is_relayed() {
            return;
        }
        let remote = endpoint.get_remote_address();
        let tcp_local = match (endpoint, parse(remote)) {
            (ConnectedPoint::Dialer { .. }, Some(p)) if p.transport == Transport::Tcp => self.take_tcp_local(SocketAddr::new(p.ip, p.port), now),
            _ => None,
        };
        if let Some(socket) = self.socket_of(endpoint, tcp_local) {
            self.connection_established(conn, socket, remote, now);
        }
    }

    /// A direct connection came up (`remote`: its remote address).
    pub fn connection_established(&mut self, conn: ConnectionId, socket: Socket, remote: &Multiaddr, now: u64) {
        self.prune(now);
        let Some(p) = parse(remote) else { return };
        let keeps = p.transport == Transport::Tcp && matches!(socket, Socket::Listening(_)) && (!self.public || !non_global(p.ip));
        self.add_conn(conn, Conn { transport: p.transport, family: p.family, socket, keeps_tcp_mapping: keeps, established_ms: now, two_way: false }, now);
    }

    /// An exchange both ways happened on `conn` now: a ping answered, an identify request answered
    /// (either side's), or any request/response or stream exchange the caller can see (work item B's
    /// observation dial may call this for its own). Counts as evidence for the longer QUIC lifetime
    /// only more than [`TWO_WAY_MIN_MS`] after the connection opened.
    pub fn two_way_traffic(&mut self, conn: ConnectionId, now: u64) {
        if let Some(c) = self.conns.get_mut(&conn) {
            if now.saturating_sub(c.established_ms) > TWO_WAY_MIN_MS {
                c.two_way = true;
            }
        }
    }

    fn add_conn(&mut self, conn: ConnectionId, c: Conn, now: u64) {
        if c.keeps_tcp_mapping {
            let link = self.tcp.entry(c.family).or_default();
            if link.open == 0 {
                if !link.live(now) {
                    link.period += 1;
                }
                link.zero_ms = None;
            }
            link.open += 1;
        }
        self.conns.insert(conn, c);
    }

    /// A direct connection closed.
    pub fn connection_closed(&mut self, conn: ConnectionId, now: u64) {
        self.peer_links.remove(&conn);
        let Some(c) = self.conns.remove(&conn) else { return };
        if c.keeps_tcp_mapping {
            let link = self.tcp.entry(c.family).or_default();
            link.open = link.open.saturating_sub(1);
            if link.open == 0 {
                link.zero_ms = Some(now);
            }
        }
        let long = c.two_way_by(now);
        for s in self.seen.iter_mut().filter(|s| s.conn == conn && s.open) {
            s.open = false;
            s.closed_ms = Some(now);
            s.long = long;
        }
        self.prune(now);
    }

    /// `observer` (of `kind`) reported on connection `conn` that it sees this node at `addr`
    /// (identify's raw `observedAddr`). Refused (and counted) when it has no network part or the
    /// connection is not a direct one the book knows.
    pub fn observed(&mut self, conn: ConnectionId, observer: PeerId, kind: ObserverKind, addr: &Multiaddr, now: u64) -> Result<(), &'static str> {
        self.prune(now);
        let refuse = |b: &mut OwnAddrBook, why: &'static str| {
            *b.refused.entry(why).or_default() += 1;
            Err(why)
        };
        if addr.iter().any(|p| p == Protocol::P2pCircuit) {
            return refuse(self, "relayed");
        }
        let Some(p) = parse(addr) else { return refuse(self, "no_network_part") };
        let Some(c) = self.conns.get(&conn).cloned() else { return refuse(self, "unknown_connection") };
        let socket = if c.transport == p.transport && c.family == p.family { c.socket } else { Socket::Unknown };
        // The connection's observation changed: the old one is over now.
        let long = c.two_way_by(now);
        for s in self.seen.iter_mut().filter(|s| s.conn == conn && s.open && s.p.base != p.base) {
            s.open = false;
            s.closed_ms = Some(now);
            s.long = long;
        }
        let period = self.tcp.get(&p.family).map(|l| l.period).unwrap_or(0);
        match self.seen.iter_mut().find(|s| s.conn == conn && s.p.base == p.base) {
            Some(s) => {
                s.last_ms = now;
                s.kind = kind;
                s.observer = observer;
            }
            None => self.seen.push(Seen {
                p,
                socket,
                observer,
                kind,
                conn,
                open: true,
                first_ms: now,
                last_ms: now,
                closed_ms: None,
                long: false,
                tcp_period: period,
                suspect: None,
            }),
        }
        self.cap();
        self.note_disagreement(now);
        Ok(())
    }

    /// The address test or a port mapping confirmed `addr` (an external address of ours).
    pub fn confirmed(&mut self, addr: &Multiaddr, kind: ObserverKind, now: u64) {
        if !kind.confirms() || addr.iter().any(|p| p == Protocol::P2pCircuit) {
            return;
        }
        if let Some(p) = parse(addr) {
            self.confirmed.entry(p.base).or_insert((kind, now));
        }
    }

    /// A confirmation no longer holds.
    pub fn unconfirmed(&mut self, addr: &Multiaddr) {
        if let Some(p) = parse(addr) {
            self.confirmed.remove(&p.base);
        }
    }

    /// Every direct confirmation goes (the node left its network).
    pub fn unconfirm_all(&mut self) {
        self.confirmed.clear();
    }

    /// Tests: an observation of `addr` by `observer` (of `kind`) on a connection of its own from
    /// `socket`, open until [`OwnAddrBook::close_test_observation`]. Returns that connection's id.
    pub fn test_observation(&mut self, addr: &Multiaddr, observer: PeerId, kind: ObserverKind, socket: Socket, now: u64) -> Option<ConnectionId> {
        let p = parse(addr)?;
        if kind.confirms() {
            self.confirmed(addr, kind, now);
            return None;
        }
        let conn = ConnectionId::new_unchecked(self.next_test_conn);
        self.next_test_conn -= 1;
        let keeps = p.transport == Transport::Tcp && matches!(socket, Socket::Listening(_));
        self.add_conn(conn, Conn { transport: p.transport, family: p.family, socket, keeps_tcp_mapping: keeps, established_ms: now, two_way: false }, now);
        self.observed(conn, observer, kind, addr, now).ok()?;
        Some(conn)
    }

    /// Tests: close the test connections that carry `addr`.
    pub fn close_test_observation(&mut self, addr: &Multiaddr, now: u64) {
        let Some(p) = parse(addr) else { return };
        let conns: Vec<ConnectionId> = self.seen.iter().filter(|s| s.p.base == p.base && s.open).map(|s| s.conn).collect();
        for c in conns {
            self.connection_closed(c, now);
        }
    }

    /// Move every time the book holds by `delta` ms (a test replaced the clock: ages stay as they were).
    pub fn shift_time(&mut self, delta: i64) {
        let sh = |t: &mut u64| *t = (*t as i128 + delta as i128).max(0) as u64;
        for s in &mut self.seen {
            sh(&mut s.first_ms);
            sh(&mut s.last_ms);
            if let Some(c) = &mut s.closed_ms {
                sh(c);
            }
            if let Some((_, u)) = &mut s.suspect {
                sh(u);
            }
        }
        for c in self.conns.values_mut() {
            sh(&mut c.established_ms);
        }
        for l in &mut self.listens {
            if let Some(e) = &mut l.expired_ms {
                sh(e);
            }
        }
        for (_, at) in self.confirmed.values_mut() {
            sh(at);
        }
        for l in self.tcp.values_mut() {
            if let Some(z) = &mut l.zero_ms {
                sh(z);
            }
        }
        for (_, _, at) in &mut self.tcp_notes {
            sh(at);
        }
        for d in &mut self.disagreements {
            sh(&mut d.at_ms);
        }
    }

    // ── housekeeping ────────────────────────────────────────────────────────────────────────────

    fn listen_ports(&self, t: Transport, f: Family) -> HashSet<u16> {
        self.listens.iter().filter(|l| l.p.transport == t && l.p.family == f).map(|l| l.p.port).collect()
    }

    /// (ip, port, transport) is one of our live listen addresses: no NAT between.
    fn is_ours(&self, p: &Parsed) -> bool {
        self.listens.iter().any(|l| l.expired_ms.is_none() && l.p.ip == p.ip && l.p.port == p.port && l.p.transport == p.transport)
    }

    fn ip_is_ours(&self, ip: &IpAddr) -> bool {
        self.listens.iter().any(|l| l.expired_ms.is_none() && l.p.ip == *ip)
    }

    /// Drop what is past its time: suspect entries whose listen address did not return, expired
    /// listen addresses past the window, closed observations past [`EVIDENCE_KEEP_MS`].
    fn prune(&mut self, now: u64) {
        // An observation of one of our own live listen addresses (no NAT) lives as long as that address.
        let ours: HashSet<(IpAddr, u16, Transport)> = self.listens.iter().filter(|l| l.expired_ms.is_none()).map(|l| (l.p.ip, l.p.port, l.p.transport)).collect();
        self.seen.retain(|s| {
            let suspect_gone = s.suspect.as_ref().is_some_and(|(_, until)| now >= *until);
            let old = s.closed_ms.is_some_and(|c| now.saturating_sub(c) > EVIDENCE_KEEP_MS) && !ours.contains(&(s.p.ip, s.p.port, s.p.transport));
            !suspect_gone && !old
        });
        self.listens.retain(|l| l.expired_ms.is_none_or(|e| now.saturating_sub(e) < SUSPECT_MS));
    }

    /// At most [`MAX_PER_OBSERVER`] per observer and [`MAX_ENTRIES`] in all: closed ones go first,
    /// oldest first.
    fn cap(&mut self) {
        let victim = |seen: &[Seen], pick: &dyn Fn(&Seen) -> bool| -> Option<usize> {
            seen.iter()
                .enumerate()
                .filter(|(_, s)| pick(s))
                .min_by_key(|(_, s)| (s.open, s.closed_ms.unwrap_or(u64::MAX), s.last_ms))
                .map(|(i, _)| i)
        };
        let mut per: HashMap<PeerId, usize> = HashMap::new();
        for s in &self.seen {
            *per.entry(s.observer).or_default() += 1;
        }
        for (observer, n) in per {
            for _ in MAX_PER_OBSERVER..n {
                if let Some(i) = victim(&self.seen, &|s| s.observer == observer) {
                    self.seen.remove(i);
                }
            }
        }
        while self.seen.len() > MAX_ENTRIES {
            match victim(&self.seen, &|_| true) {
                Some(i) => {
                    self.seen.remove(i);
                }
                None => break,
            }
        }
    }

    /// Record observers that see the same listening socket at different outside ports (open
    /// connections, same transport, family and outside IP) as evidence for work item E.
    fn note_disagreement(&mut self, now: u64) {
        let mut groups: HashMap<(Transport, Family, u16, IpAddr), HashMap<u16, HashSet<PeerId>>> = HashMap::new();
        for s in self.seen.iter().filter(|s| s.open && s.suspect.is_none() && s.kind != ObserverKind::Local) {
            if let Socket::Listening(lp) = s.socket {
                groups.entry((s.p.transport, s.p.family, lp, s.p.ip)).or_default().entry(s.p.port).or_default().insert(s.observer);
            }
        }
        for ((transport, family, local_port, outside_ip), ports) in groups {
            if ports.len() < 2 {
                continue;
            }
            let mut ports: Vec<(u16, usize)> = ports.into_iter().map(|(p, o)| (p, o.len())).collect();
            ports.sort();
            let d = PortDisagreement { transport, family, local_port, outside_ip, ports, at_ms: now };
            self.disagreements.retain(|o| !(o.transport == transport && o.family == family && o.local_port == local_port && o.outside_ip == outside_ip));
            self.disagreements.push_back(d);
            while self.disagreements.len() > MAX_DISAGREEMENTS {
                self.disagreements.pop_front();
            }
        }
    }

    // ── reading ─────────────────────────────────────────────────────────────────────────────────

    /// Everything known per address, before the rules pick.
    fn candidates(&self, now: u64) -> Vec<Cand> {
        let mut out: Vec<Cand> = Vec::new();
        let mut bases: Vec<Multiaddr> = Vec::new();
        for s in &self.seen {
            if !bases.contains(&s.p.base) {
                bases.push(s.p.base.clone());
            }
        }
        // IP-level trust: a bootstrap's report of the IP, or two observers agreeing on it.
        let mut ip_observers: HashMap<IpAddr, HashSet<PeerId>> = HashMap::new();
        let mut ip_by_server: HashSet<IpAddr> = HashSet::new();
        for s in &self.seen {
            match s.kind {
                ObserverKind::Bootstrap => {
                    ip_by_server.insert(s.p.ip);
                    ip_observers.entry(s.p.ip).or_default().insert(s.observer);
                }
                ObserverKind::Peer => {
                    ip_observers.entry(s.p.ip).or_default().insert(s.observer);
                }
                _ => {
                    ip_by_server.insert(s.p.ip);
                }
            }
        }
        for base in bases {
            let all: Vec<&Seen> = self.seen.iter().filter(|s| s.p.base == base).collect();
            let p = all[0].p.clone();
            let listening: Vec<&Seen> = all.iter().copied().filter(|s| matches!(s.socket, Socket::Listening(_))).collect();
            let socket = listening.first().map(|s| s.socket).unwrap_or(all[0].socket);
            let ours = self.is_ours(&p);
            let clear: Vec<&Seen> = listening.iter().copied().filter(|s| s.suspect.is_none()).collect();
            let suspect = !listening.is_empty() && clear.is_empty() && !ours;
            let grace = |s: &Seen| if s.long { QUIC_V4_GRACE_LONG_MS } else { QUIC_V4_GRACE_SHORT_MS };
            let tcp = self.tcp.get(&p.family).cloned().unwrap_or_default();
            // The observations that still count, and the class they make.
            let (current, class): (Vec<&Seen>, Option<Class>) = if ours {
                let n = distinct(&clear);
                let class = match (p.transport, p.family) {
                    (Transport::Quic, Family::V4) => Class::QuicV4Open,
                    (Transport::Tcp, Family::V4) if n >= 2 => Class::TcpV4Agreed,
                    (Transport::Tcp, Family::V4) => Class::TcpV4Single,
                    (t, f) => Class::top(t, f),
                };
                (clear.clone(), (!clear.is_empty()).then_some(class))
            } else {
                match (p.transport, p.family) {
                    (Transport::Quic, Family::V4) => {
                        let cur: Vec<&Seen> = clear.iter().copied().filter(|s| s.open || s.closed_ms.is_some_and(|c| now.saturating_sub(c) < grace(s))).collect();
                        let class = if cur.iter().any(|s| s.open) {
                            Some(Class::QuicV4Open)
                        } else if !cur.is_empty() {
                            Some(Class::QuicV4Recent)
                        } else {
                            None
                        };
                        (cur, class)
                    }
                    (Transport::Tcp, Family::V4) => {
                        let cur: Vec<&Seen> = clear.iter().copied().filter(|s| tcp.live(now) && s.tcp_period == tcp.period).collect();
                        let class = match distinct(&cur) {
                            0 => None,
                            1 => Some(Class::TcpV4Single),
                            _ => Some(Class::TcpV4Agreed),
                        };
                        (cur, class)
                    }
                    // IPv6: only on a live address of this device (no NAT); else not live.
                    _ => (Vec::new(), None),
                }
            };
            let confirmed = self.confirmed.get(&p.base).map(|(k, _)| *k);
            let has_server = current.iter().any(|s| s.kind == ObserverKind::Bootstrap);
            let peers = distinct(&current);
            let source = match confirmed {
                Some(k) => k.as_str(),
                None if has_server => "bootstrap",
                None if peers >= 2 => "peers",
                None => all.iter().map(|s| s.kind).next().map(ObserverKind::as_str).unwrap_or("peer"),
            };
            let trusted = confirmed.is_some()
                || self.ip_is_ours(&p.ip)
                || ip_by_server.contains(&p.ip)
                || ip_observers.get(&p.ip).is_some_and(|o| o.len() >= 2);
            out.push(Cand {
                class: if confirmed.is_some() { Some(Class::top(p.transport, p.family)) } else { class },
                confirmed,
                trusted,
                suspect: suspect && confirmed.is_none(),
                local: false,
                listening: !listening.is_empty(),
                socket,
                observers: peers,
                source,
                last_ms: all.iter().map(|s| s.last_ms).max().unwrap_or(0),
                conn_open: current.iter().any(|s| s.open),
                held: true,
                p,
            });
        }
        // Confirmed addresses no peer reported.
        for (base, (kind, at)) in &self.confirmed {
            if out.iter().any(|c| c.p.base == *base) {
                continue;
            }
            if let Some(p) = parse(base) {
                out.push(Cand {
                    class: Some(Class::top(p.transport, p.family)),
                    confirmed: Some(*kind),
                    trusted: true,
                    suspect: false,
                    local: false,
                    listening: true,
                    socket: Socket::Listening(p.port),
                    observers: 0,
                    source: kind.as_str(),
                    last_ms: *at,
                    conn_open: false,
                    held: true,
                    p,
                });
            }
        }
        // This device's own home-network listen addresses (the scope rule decides who gets them).
        for l in self.listens.iter().filter(|l| l.expired_ms.is_none() && non_global(l.p.ip)) {
            if let Some(c) = out.iter_mut().find(|c| c.p.base == l.p.base) {
                c.local = true;
                c.trusted = true;
                c.listening = true;
                c.suspect = false;
                if c.class.is_none() {
                    c.class = Some(local_class(&l.p));
                }
                c.socket = Socket::Listening(l.p.port);
                c.last_ms = now;
                continue;
            }
            out.push(Cand {
                class: Some(local_class(&l.p)),
                confirmed: None,
                trusted: true,
                suspect: false,
                local: true,
                listening: true,
                socket: Socket::Listening(l.p.port),
                observers: 0,
                source: ObserverKind::Local.as_str(),
                last_ms: now,
                conn_open: false,
                held: false,
                p: l.p.clone(),
            });
        }
        out
    }

    /// The scope rule (work item A's decision 5 as corrected on 20 Dec 2026): a loopback address goes
    /// only to a peer known to be on this host, a home-network (non-global) address only to a peer
    /// known to be on a network this device is on, on the public network and on a private deployment
    /// alike; when that can't be known, never (`to` = `None`: the status's view, see
    /// [`OwnAddrBook::scope_of`]). The router test of 20 Dec (run pr-20261220-142220-5fb4) found a
    /// private-deployment node sending its loopback and namespace addresses to a peer on another
    /// machine, where the loopback QUIC address reached a different node.
    fn scope_ok(&self, ip: IpAddr, to: Option<&PeerId>) -> bool {
        if ip.is_loopback() {
            self.scope_of(to).host
        } else if non_global(ip) {
            self.scope_of(to).net
        } else {
            true
        }
    }

    /// Whether `c` may go to `to` at all (the scope and IPv6 rules: also for the fallback).
    fn allowed(&self, c: &Cand, to: Option<&PeerId>) -> bool {
        let scope_ok = self.scope_ok(c.p.ip, to);
        let v6_ok = match c.p.ip {
            IpAddr::V6(v6) => ipv6_announceable(&v6),
            IpAddr::V4(_) => true,
        };
        c.listening && scope_ok && v6_ok
    }

    /// What this node offers `to` (`None`: a peer outside this network, as the status shows it) in a
    /// hole-punch message built now. With `never_empty`, an empty answer is replaced by the single best
    /// entry that passes the hard rules (a released peer's handshake fails on an empty list).
    pub fn offer(&mut self, to: Option<&PeerId>, never_empty: bool, now: u64) -> OfferList {
        self.prune(now);
        let cands = self.candidates(now);
        let mut ok: Vec<&Cand> = cands.iter().filter(|c| self.allowed(c, to) && c.class.is_some() && !c.suspect && c.trusted).collect();
        // This device's own listen address only where no observed address of its transport and
        // family is on offer (a loopback test, a node that could not reach anyone from its listening
        // socket): next to a real observation it only takes a place (a private deployment behind NAT
        // would send its LAN and loopback addresses to peers elsewhere).
        let observed: HashSet<(Transport, Family)> = ok.iter().filter(|c| c.held).map(|c| kind_of(c)).collect();
        ok.retain(|c| c.held || !observed.contains(&kind_of(c)));
        ok.sort_by(|a, b| rank_key(a).cmp(&rank_key(b)).then(b.last_ms.cmp(&a.last_ms)).then(a.p.base.to_string().cmp(&b.p.base.to_string())));
        let picked = select(&ok);
        let mut list = OfferList { addrs: picked.iter().map(|&i| self.offered(ok[i], now)).collect(), fallback: false };
        if list.addrs.is_empty() && never_empty {
            let mut pool: Vec<&Cand> = cands.iter().filter(|c| self.allowed(c, to)).collect();
            pool.sort_by(|a, b| fallback_stage(a).cmp(&fallback_stage(b)).then(rank_key(a).cmp(&rank_key(b))).then(b.last_ms.cmp(&a.last_ms)));
            if let Some(c) = pool.first() {
                let mut a = self.offered(c, now);
                a.class = None;
                list = OfferList { addrs: vec![a], fallback: true };
            }
        }
        list
    }

    fn offered(&self, c: &Cand, now: u64) -> OfferedAddr {
        OfferedAddr {
            addr: c.p.base.clone().with(Protocol::P2p(self.me)),
            base: c.p.base.clone(),
            transport: c.p.transport,
            family: c.p.family,
            class: c.class,
            confirmed: c.confirmed.is_some(),
            source: c.source,
            observers: c.observers,
            socket: c.socket,
            age_ms: if c.local { 0 } else { now.saturating_sub(c.last_ms) },
            conn_open: c.conn_open,
        }
    }

    /// Remember what was sent to `peer` (the outcome line shows these ages).
    pub fn remember_offer(&mut self, peer: PeerId, list: &OfferList) {
        let notes = list.addrs.iter().map(|a| (a.addr.to_string(), note_of(a, list.fallback))).collect();
        self.last_offers.retain(|o| o.peer != peer);
        self.last_offers.push_back(LastOffer { peer, notes });
        while self.last_offers.len() > MAX_LAST_OFFERS {
            self.last_offers.pop_front();
        }
    }

    /// For each address offered to `peer` (as the outcome reports them), what the book knew of it
    /// when it was sent; unknown for one it did not send (or if nothing is remembered).
    pub fn notes_for(&self, peer: &PeerId, offered: &[String]) -> Vec<OfferNote> {
        let last = self.last_offers.iter().find(|o| o.peer == *peer);
        offered
            .iter()
            .map(|a| {
                last.and_then(|l| l.notes.iter().find(|(x, _)| x == a).map(|(_, n)| n.clone()))
                    .unwrap_or(OfferNote { age_s: None, live: Liveness::Unknown, source: "unknown".into() })
            })
            .collect()
    }

    /// The `offers` of the status (what a peer outside this network would be sent now, with what the
    /// book knows of each), how many addresses the book holds, and the ones it withholds and why.
    pub fn status(&mut self, now: u64) -> (Vec<Offer>, usize, Vec<Withheld>) {
        let list = self.offer(None, false, now);
        let cands = self.candidates(now);
        let offers = list.addrs.iter().map(|a| offer_of(a, false)).collect();
        let mut withheld: Vec<Withheld> = cands
            .iter()
            .filter(|c| !list.addrs.iter().any(|a| a.base == c.p.base))
            .map(|c| {
                let scope_ok = self.scope_ok(c.p.ip, None);
                let why = match why_not(c, scope_ok) {
                    "home_network" if c.p.ip.is_loopback() => "this_device_only",
                    "limit" if !c.held => "observed_address_instead",
                    w => w,
                };
                Withheld {
                    addr: c.p.base.clone().with(Protocol::P2p(self.me)).to_string(),
                    why: why.into(),
                    age_s: Some(secs(now.saturating_sub(c.last_ms))),
                    socket: c.socket.label(),
                }
            })
            .collect();
        withheld.truncate(MAX_WITHHELD);
        (offers, cands.iter().filter(|c| c.held).count(), withheld)
    }

    // ── for the work items built on this one ────────────────────────────────────────────────────

    /// B's skip rule (owner, 20 Dec 2026): a live, CONFIRMED QUIC address on IPv4 — seen from the
    /// listening socket, its connection still open, and reported by a bootstrap or by two or more
    /// peers that agree on it. One open connection to a single new peer does not count. The newest
    /// such address, if any.
    pub fn confirmed_live_quic_v4(&mut self, now: u64) -> Option<Multiaddr> {
        self.prune(now);
        let mut best: Option<(&Seen, u64)> = None;
        for s in self.seen.iter().filter(|s| {
            s.p.transport == Transport::Quic && s.p.family == Family::V4 && s.open && s.suspect.is_none() && matches!(s.socket, Socket::Listening(_))
        }) {
            let same: Vec<&Seen> = self
                .seen
                .iter()
                .filter(|o| o.p.base == s.p.base && o.open && o.suspect.is_none() && matches!(o.socket, Socket::Listening(_)))
                .collect();
            let ok = same.iter().any(|o| o.kind == ObserverKind::Bootstrap)
                || same.iter().filter(|o| o.kind == ObserverKind::Peer).map(|o| o.observer).collect::<HashSet<_>>().len() >= 2;
            if ok && best.is_none_or(|(_, t)| s.last_ms > t) {
                best = Some((s, s.last_ms));
            }
        }
        best.map(|(s, _)| s.p.base.clone().with(Protocol::P2p(self.me)))
    }

    /// The port this node listens on for `transport` and `family` (one port; `None` if none or
    /// several), e.g. B's precondition "we listen on IPv4 QUIC".
    pub fn listening_port(&self, transport: Transport, family: Family) -> Option<u16> {
        let ports = self.listen_ports(transport, family);
        (ports.len() == 1).then(|| *ports.iter().next().expect("one port"))
    }

    /// How many TCP connections from the listening port that keep the router's mapping are open now
    /// (work item D's ledger reads it).
    pub fn tcp_listening_connections(&self, family: Family) -> usize {
        self.tcp.get(&family).map(|l| l.open).unwrap_or(0)
    }

    /// Observers that disagree right now on the outside port of one listening socket (open
    /// connections, same transport, family and outside IP): work item E's evidence.
    pub fn port_disagreements(&mut self, now: u64) -> Vec<PortDisagreement> {
        self.prune(now);
        let mut groups: HashMap<(Transport, Family, u16, IpAddr), HashMap<u16, HashSet<PeerId>>> = HashMap::new();
        for s in self.seen.iter().filter(|s| s.open && s.suspect.is_none() && s.kind != ObserverKind::Local) {
            if let Socket::Listening(lp) = s.socket {
                groups.entry((s.p.transport, s.p.family, lp, s.p.ip)).or_default().entry(s.p.port).or_default().insert(s.observer);
            }
        }
        let mut out: Vec<PortDisagreement> = groups
            .into_iter()
            .filter(|(_, ports)| ports.len() >= 2)
            .map(|((transport, family, local_port, outside_ip), ports)| {
                let mut ports: Vec<(u16, usize)> = ports.into_iter().map(|(p, o)| (p, o.len())).collect();
                ports.sort();
                PortDisagreement { transport, family, local_port, outside_ip, ports, at_ms: now }
            })
            .collect();
        out.sort_by_key(|d| (d.transport as u8, d.family as u8, d.local_port));
        out
    }

    /// The disagreements seen so far (the latest [`MAX_DISAGREEMENTS`]), oldest first.
    pub fn recent_port_disagreements(&self) -> Vec<PortDisagreement> {
        self.disagreements.iter().cloned().collect()
    }

    /// Work item E's reports: what each bootstrap (or relay in use) reported for this device's
    /// LISTENING socket, on connections open now and not made suspect by a lost listen address.
    pub fn bootstrap_reports(&mut self, now: u64) -> Vec<BootstrapReport> {
        self.prune(now);
        self.seen
            .iter()
            .filter(|s| s.open && s.suspect.is_none() && s.kind == ObserverKind::Bootstrap)
            .filter_map(|s| match s.socket {
                Socket::Listening(local_port) => Some(BootstrapReport {
                    conn: s.conn,
                    observer: s.observer,
                    transport: s.p.transport,
                    family: s.p.family,
                    local_port,
                    ip: s.p.ip,
                    port: s.p.port,
                    at_ms: s.last_ms,
                    ours: self.is_ours(&s.p),
                }),
                _ => None,
            })
            .collect()
    }

    /// Observations refused at entry, by reason (`relayed`, `no_network_part`, `unknown_connection`).
    pub fn refused_counts(&self) -> HashMap<&'static str, u64> {
        self.refused.clone()
    }

    /// How many observations the book holds.
    pub fn len(&self) -> usize {
        self.seen.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }
}

/// The fallback's preference: live but not trusted first, then suspect, then anything else.
fn fallback_stage(c: &Cand) -> u8 {
    if c.class.is_some() && !c.suspect {
        0
    } else if c.suspect {
        1
    } else {
        2
    }
}

fn kind_of(c: &Cand) -> (Transport, Family) {
    (c.p.transport, c.p.family)
}

fn local_class(p: &Parsed) -> Class {
    match (p.transport, p.family) {
        (Transport::Tcp, Family::V4) => Class::TcpV4Single,
        (t, f) => Class::top(t, f),
    }
}

fn distinct(v: &[&Seen]) -> usize {
    v.iter().map(|s| s.observer).collect::<HashSet<_>>().len()
}

/// The sort key: the class (a confirmed address first within its transport and family, which the
/// class already says), confirmed before not, observed before this device's own.
fn rank_key(c: &Cand) -> (u8, u8, u8) {
    (c.class.map(|k| k as u8).unwrap_or(u8::MAX), u8::from(c.confirmed.is_none()), u8::from(c.local))
}

/// Which of the sorted entries go: first the reserved places (the best QUIC IPv4, QUIC IPv6 and TCP
/// IPv4 entry, when there is one), then the rest in order, at most [`MAX_PER_KIND`] per transport
/// and family and [`MAX_OFFERED`] in all. Returned in rank order.
fn select(ok: &[&Cand]) -> Vec<usize> {
    let mut picked: Vec<usize> = Vec::new();
    for reserved in [(Transport::Quic, Family::V4), (Transport::Quic, Family::V6), (Transport::Tcp, Family::V4)] {
        if let Some(i) = ok.iter().position(|c| kind_of(c) == reserved) {
            picked.push(i);
        }
    }
    for (i, c) in ok.iter().enumerate() {
        if picked.len() >= MAX_OFFERED {
            break;
        }
        if picked.contains(&i) || picked.iter().filter(|&&j| kind_of(ok[j]) == kind_of(c)).count() >= MAX_PER_KIND {
            continue;
        }
        picked.push(i);
    }
    picked.sort();
    picked
}

fn secs(ms: u64) -> u32 {
    u32::try_from(ms / 1000).unwrap_or(u32::MAX)
}

fn note_of(a: &OfferedAddr, fallback: bool) -> OfferNote {
    OfferNote { age_s: Some(secs(a.age_ms)), live: if fallback { Liveness::Stale } else { Liveness::Live }, source: a.source.into() }
}

fn offer_of(a: &OfferedAddr, fallback: bool) -> Offer {
    Offer {
        addr: a.addr.to_string(),
        transport: a.transport.as_str().into(),
        family: a.family.as_str().into(),
        age_s: Some(secs(a.age_ms)),
        live: if fallback { Liveness::Stale } else { Liveness::Live },
        source: a.source.into(),
        socket: Some(a.socket.label()),
        observers: Some(u32::try_from(a.observers).unwrap_or(u32::MAX)),
        confirmed: Some(a.confirmed),
        class: a.class.map(|c| c.as_str().to_string()),
        conn_open: Some(a.conn_open),
    }
}

// ── the shared book ─────────────────────────────────────────────────────────────────────────────

/// The book as the node shares it: the event loop feeds it, the TCP transport notes its dials'
/// local sockets in it, and the patched DCUtR asks it for the addresses of each hole-punch message
/// it builds ([`libp2p::dcutr::CandidateSource`]). One lock, held for microseconds.
pub struct OwnAddrs {
    inner: Mutex<Inner>,
}

struct Inner {
    book: OwnAddrBook,
    clock: Arc<dyn Clock>,
}

impl std::fmt::Debug for OwnAddrs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OwnAddrs")
    }
}

impl OwnAddrs {
    pub fn new(me: PeerId) -> Arc<OwnAddrs> {
        Arc::new(OwnAddrs { inner: Mutex::new(Inner { book: OwnAddrBook::new(me), clock: Arc::new(crate::punch::SystemClock) }) })
    }

    /// Run `f` on the book with the time now.
    pub fn with<R>(&self, f: impl FnOnce(&mut OwnAddrBook, u64) -> R) -> R {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now = g.clock.now_mono_ms();
        f(&mut g.book, now)
    }

    /// The clock from now on (the tests' hook); the book's times move with it, so ages stay.
    pub fn set_clock(&self, clock: Arc<dyn Clock>) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let delta = clock.now_mono_ms() as i64 - g.clock.now_mono_ms() as i64;
        g.book.shift_time(delta);
        g.clock = clock;
    }

    /// The TCP transport's note of a dial's local and remote socket (before its handshakes).
    pub fn note_tcp_socket(&self, local: SocketAddr, remote: SocketAddr) {
        self.with(|b, now| b.note_tcp_socket(local, remote, now));
    }
}

impl libp2p::dcutr::CandidateSource for OwnAddrs {
    fn candidates(&self, remote: &PeerId, _role: libp2p::dcutr::Role) -> Vec<Multiaddr> {
        // Never empty, on either side: an empty list fails the other side's handshake (released
        // peers included) and leaves both without each other's addresses. Work item C decides,
        // before starting an exchange, whether to start one on a fallback answer (`OfferList`).
        self.with(|b, now| {
            let list = b.offer(Some(remote), true, now);
            b.remember_offer(*remote, &list);
            list.multiaddrs()
        })
    }
}

static NODES: Mutex<Vec<(PeerId, Weak<OwnAddrs>)>> = Mutex::new(Vec::new());

/// A new book for the node `me` builds (its swarm's TCP transport and DCUtR get it), found again by
/// [`registered`] from its event loop.
pub fn register(me: PeerId) -> Arc<OwnAddrs> {
    let book = OwnAddrs::new(me);
    let mut nodes = NODES.lock().unwrap_or_else(|e| e.into_inner());
    nodes.retain(|(p, w)| *p != me && w.strong_count() > 0);
    nodes.push((me, Arc::downgrade(&book)));
    book
}

/// The book [`register`] made for `me` (`None` with the address book switched off).
pub fn registered(me: &PeerId) -> Option<Arc<OwnAddrs>> {
    NODES.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(p, _)| p == me).and_then(|(_, w)| w.upgrade())
}

#[cfg(test)]
mod tests {
    use super::*;
    use libp2p::core::Endpoint;

    const ME: &str = "12D3KooWEL5wuLYgmM2yWhDFTb6UyrQvjXaSNZ9MRLEXuCfAiw2a";

    fn ma(s: &str) -> Multiaddr {
        s.parse().unwrap()
    }
    fn me() -> PeerId {
        ME.parse().unwrap()
    }
    fn wire(s: &str) -> String {
        format!("{s}/p2p/{ME}")
    }

    /// A book listening on TCP and QUIC 4111 on a home LAN address (behind NAT), on the public network.
    /// The IPv6 addresses these tests give this device count as its temporary ones (work item F).
    fn book() -> OwnAddrBook {
        for a in ["2001:4860:4860:9e97::4", "2001:4860:4860:9e97::5", "2001:4860:4860:9e97::99"] {
            crate::ipv6_announce::mark_temporary_for_tests(a.parse().unwrap(), true);
        }
        let mut b = OwnAddrBook::new(me());
        b.set_public_network(true);
        b.listen_added(&ma("/ip4/192.168.0.3/tcp/4111"), 0);
        b.listen_added(&ma("/ip4/192.168.0.3/udp/4111/quic-v1"), 0);
        b
    }

    /// Open a direct connection from `socket` to a global peer over `transport`; returns its id.
    fn conn(b: &mut OwnAddrBook, n: usize, quic: bool, socket: Socket, now: u64) -> ConnectionId {
        let id = ConnectionId::new_unchecked(n);
        let remote = if quic { ma("/ip4/45.79.190.172/udp/4001/quic-v1") } else { ma("/ip4/45.79.190.172/tcp/4001") };
        b.connection_established(id, socket, &remote, now);
        id
    }

    fn offered(b: &mut OwnAddrBook, now: u64) -> Vec<String> {
        b.offer(None, false, now).addrs.iter().map(|a| a.addr.to_string()).collect()
    }

    fn offered_to(b: &mut OwnAddrBook, to: &PeerId, now: u64) -> Vec<String> {
        b.offer(Some(to), false, now).addrs.iter().map(|a| a.addr.to_string()).collect()
    }

    // ── lifetimes ──

    /// `(up_ms, evidence_at_ms)` → the lifetime after the close: 30 s only with evidence of two-way
    /// traffic spread over more than 2 s, 20 s whenever that is not known.
    fn quic_grace(up_ms: u64, evidence_at_ms: Option<u64>) -> u64 {
        let mut b = book();
        let bs = PeerId::random();
        let c = conn(&mut b, 1, true, Socket::Listening(4111), 1_000);
        b.observed(c, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/udp/4111/quic-v1"), 1_100).unwrap();
        let a = b.offer(None, false, 1_200);
        assert_eq!(a.addrs[0].class, Some(Class::QuicV4Open));
        assert!(a.addrs[0].conn_open);
        if let Some(t) = evidence_at_ms {
            b.two_way_traffic(c, 1_000 + t);
        }
        let closed = 1_000 + up_ms;
        b.connection_closed(c, closed);
        for grace in [QUIC_V4_GRACE_LONG_MS, QUIC_V4_GRACE_SHORT_MS] {
            if b.offer(None, false, closed + grace - 1).addrs.first().is_some_and(|a| a.class == Some(Class::QuicV4Recent))
                && b.offer(None, false, closed + grace).addrs.is_empty()
            {
                return grace;
            }
        }
        panic!("up {up_ms} ms, evidence {evidence_at_ms:?}: neither lifetime");
    }

    #[test]
    fn quic_v4_lives_30_s_after_the_close_only_with_evidence_of_two_way_traffic_over_2_s_else_20_s() {
        // Identify at the start only (the observation): the one-exchange case, however long it was up,
        // as long as nothing proves the later traffic (M3: such a mapping is gone by 32 s).
        assert_eq!(quic_grace(3_000, None), QUIC_V4_GRACE_SHORT_MS);
        assert_eq!(quic_grace(8_000, None), QUIC_V4_GRACE_SHORT_MS, "an 8 s connection with nothing seen after its start");
        // A ping answered (or identify, or B's own exchange) after 2 s: proof.
        assert_eq!(quic_grace(3_000, Some(2_001)), QUIC_V4_GRACE_LONG_MS);
        assert_eq!(quic_grace(3_000, Some(2_000)), QUIC_V4_GRACE_SHORT_MS, "at 2 s exactly: not more than 2 s");
        assert_eq!(quic_grace(1_500, Some(1_000)), QUIC_V4_GRACE_SHORT_MS, "an exchange inside the first 2 s proves nothing");
        // A QUIC connection alive past 2 s + the 10 s idle timeout must have heard the peer after 2 s.
        assert_eq!(quic_grace(TWO_WAY_MIN_MS + QUIC_MAX_IDLE_MS, None), QUIC_V4_GRACE_SHORT_MS, "12 s exactly: not proven");
        assert_eq!(quic_grace(TWO_WAY_MIN_MS + QUIC_MAX_IDLE_MS + 1, None), QUIC_V4_GRACE_LONG_MS);
    }

    #[test]
    fn the_quic_idle_timeout_and_keep_alive_are_the_ones_the_lifetime_relies_on() {
        // `transport::build_quic_transport` keeps libp2p-quic's defaults for both.
        let c = libp2p::quic::Config::new(&libp2p::identity::Keypair::generate_ed25519());
        assert_eq!(u64::from(c.max_idle_timeout), QUIC_MAX_IDLE_MS);
        assert!(c.keep_alive_interval < std::time::Duration::from_millis(QUIC_MAX_IDLE_MS), "keep-alives inside the idle timeout");
    }

    #[test]
    fn tcp_v4_lives_while_a_listening_port_connection_is_open_plus_5_s() {
        let mut b = book();
        let (bs, other) = (PeerId::random(), PeerId::random());
        let c1 = conn(&mut b, 1, false, Socket::Listening(4111), 0);
        b.observed(c1, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/tcp/39293"), 10).unwrap();
        // Another listening-port connection (to anyone) keeps the mapping when the observer's closes.
        let c2 = conn(&mut b, 2, false, Socket::Listening(4111), 20);
        // (A second bootstrap: the first one's report is dropped 60 s after its connection closed, and
        // one ordinary peer's word alone would not be trusted.)
        b.observed(c2, other, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/tcp/39293"), 30).unwrap();
        b.connection_closed(c1, 1_000);
        assert_eq!(offered(&mut b, 50_000), vec![wire("/ip4/49.36.1.2/tcp/39293")], "c2 still open");
        b.connection_closed(c2, 60_000);
        assert_eq!(offered(&mut b, 60_000 + TCP_V4_GRACE_MS - 1).len(), 1, "inside the 5 s");
        assert!(offered(&mut b, 60_000 + TCP_V4_GRACE_MS).is_empty(), "gone 5 s after the last one closed");
        // A connection made after the gap does not bring the old observation back (the mapping may have
        // changed meanwhile): only a new observation counts.
        let c3 = conn(&mut b, 3, false, Socket::Listening(4111), 70_000);
        assert!(offered(&mut b, 70_001).is_empty());
        b.observed(c3, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/tcp/39293"), 70_100).unwrap();
        assert_eq!(offered(&mut b, 70_200).len(), 1);
    }

    #[test]
    fn a_new_listening_connection_inside_the_5_s_continues_the_period() {
        let mut b = book();
        let bs = PeerId::random();
        let c1 = conn(&mut b, 1, false, Socket::Listening(4111), 0);
        b.observed(c1, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/tcp/39293"), 10).unwrap();
        b.connection_closed(c1, 1_000);
        conn(&mut b, 2, false, Socket::Listening(4111), 1_000 + TCP_V4_GRACE_MS - 1);
        assert_eq!(offered(&mut b, 30_000).len(), 1, "no gap: the mapping held");
    }

    #[test]
    fn an_ipv6_address_lives_while_it_is_a_live_address_of_this_device() {
        let mut b = book();
        b.listen_added(&ma("/ip6/2001:4860:4860:9e97::4/udp/4111/quic-v1"), 0);
        let bs = PeerId::random();
        let c = ConnectionId::new_unchecked(1);
        b.connection_established(c, Socket::Listening(4111), &ma("/ip6/2a01:4f8::7/udp/4001/quic-v1"), 0);
        b.observed(c, bs, ObserverKind::Bootstrap, &ma("/ip6/2001:4860:4860:9e97::4/udp/4111/quic-v1"), 1).unwrap();
        b.connection_closed(c, 5);
        let a = b.offer(None, false, 3_600_000);
        assert_eq!(a.addrs.len(), 1, "no NAT: live as long as the address is ours, connection or not");
        assert_eq!(a.addrs[0].class, Some(Class::QuicV6));
        // An observed IPv6 address that is not one of ours is not live.
        let c2 = ConnectionId::new_unchecked(2);
        b.connection_established(c2, Socket::Listening(4111), &ma("/ip6/2a01:4f8::7/udp/4001/quic-v1"), 10);
        b.observed(c2, bs, ObserverKind::Bootstrap, &ma("/ip6/2001:4860:4860:9e97::99/udp/4111/quic-v1"), 11).unwrap();
        assert_eq!(offered(&mut b, 12).len(), 1);
        // The address goes: suspect (not offered) for 10 s, then deleted.
        b.listen_expired(&ma("/ip6/2001:4860:4860:9e97::4/udp/4111/quic-v1"), 100_000);
        assert!(offered(&mut b, 100_001).is_empty());
        assert!(offered(&mut b, 100_000 + SUSPECT_MS).is_empty());
        b.listen_added(&ma("/ip6/2001:4860:4860:9e97::4/udp/4111/quic-v1"), 100_000 + SUSPECT_MS + 1);
        assert!(offered(&mut b, 100_000 + SUSPECT_MS + 2).is_empty(), "deleted: a return after 10 s brings nothing back");
    }

    // ── the suspect window ──

    #[test]
    fn a_4_s_listen_flap_keeps_the_entries_and_11_s_removes_them() {
        for (gap, kept) in [(4_000u64, true), (11_000, false)] {
            let mut b = book();
            let bs = PeerId::random();
            let t = conn(&mut b, 1, false, Socket::Listening(4111), 0);
            b.observed(t, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/tcp/39293"), 1).unwrap();
            let q = conn(&mut b, 2, true, Socket::Listening(4111), 0);
            b.observed(q, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/udp/4111/quic-v1"), 1).unwrap();
            assert_eq!(offered(&mut b, 2).len(), 2);
            // The Mac's 16:10:16 shape: the LAN address goes (both transports) and comes back.
            b.listen_expired(&ma("/ip4/192.168.0.3/tcp/4111"), 1_000);
            b.listen_expired(&ma("/ip4/192.168.0.3/udp/4111/quic-v1"), 1_000);
            assert!(offered(&mut b, 1_001).is_empty(), "suspect: not offered meanwhile");
            assert_eq!(b.offer(None, true, 1_001).addrs.len(), 1, "but kept: the fallback can still use one");
            b.listen_added(&ma("/ip4/192.168.0.3/tcp/4111"), 1_000 + gap);
            b.listen_added(&ma("/ip4/192.168.0.3/udp/4111/quic-v1"), 1_000 + gap);
            assert_eq!(offered(&mut b, 1_000 + gap + 1).len(), if kept { 2 } else { 0 }, "gap {gap} ms");
        }
    }

    #[test]
    fn another_real_ipv4_interface_still_up_keeps_entries_unsuspected() {
        let mut b = book();
        b.listen_added(&ma("/ip4/10.0.0.7/tcp/4111"), 0);
        let bs = PeerId::random();
        let t = conn(&mut b, 1, false, Socket::Listening(4111), 0);
        b.observed(t, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/tcp/39293"), 1).unwrap();
        b.listen_expired(&ma("/ip4/192.168.0.3/tcp/4111"), 10);
        assert_eq!(offered(&mut b, 11).len(), 1, "Wi-Fi down, Ethernet up: still offered");
        // A container bridge or loopback address going changes nothing for NAT'd entries either.
        b.listen_added(&ma("/ip4/172.17.0.1/tcp/4111"), 12);
        b.listen_expired(&ma("/ip4/172.17.0.1/tcp/4111"), 13);
        assert_eq!(offered(&mut b, 14).len(), 1);
    }

    // ── never offered ──

    #[test]
    fn observations_without_a_network_part_or_through_a_relay_are_refused() {
        let mut b = book();
        let c = conn(&mut b, 1, false, Socket::Listening(4111), 0);
        let bs = PeerId::random();
        assert_eq!(b.observed(c, bs, ObserverKind::Bootstrap, &Multiaddr::empty(), 1), Err("no_network_part"));
        assert_eq!(b.observed(c, bs, ObserverKind::Bootstrap, &ma(&format!("/p2p/{ME}")), 1), Err("no_network_part"));
        assert_eq!(b.observed(c, bs, ObserverKind::Bootstrap, &ma("/dns4/example.org/tcp/4111"), 1), Err("no_network_part"));
        let circuit = ma(&format!("/ip4/45.79.190.172/tcp/4001/p2p/{}/p2p-circuit", PeerId::random()));
        assert_eq!(b.observed(c, bs, ObserverKind::Bootstrap, &circuit, 1), Err("relayed"));
        assert_eq!(b.observed(ConnectionId::new_unchecked(99), bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/tcp/1"), 1), Err("unknown_connection"));
        assert!(b.is_empty());
        assert_eq!(b.refused_counts().get("no_network_part"), Some(&3));
        assert!(b.offer(None, true, 2).addrs.is_empty(), "nothing to fall back on either");
    }

    #[test]
    fn new_port_non_listening_and_unknown_sockets_are_never_offered_even_as_fallback() {
        let mut b = book();
        let bs = PeerId::random();
        for (n, s) in [(1, Socket::NewPort), (2, Socket::NonListening), (3, Socket::Unknown)] {
            let c = conn(&mut b, n, false, s, 0);
            b.observed(c, bs, ObserverKind::Bootstrap, &ma(&format!("/ip4/49.36.1.2/tcp/{}", 50000 + n)), 1).unwrap();
        }
        // The IPv6 QUIC address of QUIC's separate dialer socket (E §7(c)).
        let c = ConnectionId::new_unchecked(4);
        b.connection_established(c, Socket::NonListening, &ma("/ip6/2a01:4f8::7/udp/4001/quic-v1"), 0);
        b.observed(c, bs, ObserverKind::Bootstrap, &ma("/ip6/2001:4860:4860:9e97::4/udp/53123/quic-v1"), 1).unwrap();
        assert!(b.offer(None, true, 2).addrs.is_empty());
        let (_, total, withheld) = b.status(2);
        assert_eq!(total, 4, "the four observed (this device's own LAN listen addresses are not counted)");
        let whys: HashSet<String> = withheld.iter().map(|w| w.why.clone()).collect();
        assert!(whys.contains("new_port_socket") && whys.contains("non_listening_socket") && whys.contains("unknown_socket"), "{withheld:?}");
    }

    #[test]
    fn a_translated_address_is_never_produced() {
        // A new-port dial observed at its own outside port: the listening port never appears unless a
        // peer reports it raw from the listening socket (identify's translation is not used).
        let mut b = book();
        let bs = PeerId::random();
        let c = conn(&mut b, 1, false, Socket::NewPort, 0);
        b.observed(c, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/tcp/52478"), 1).unwrap();
        let (offers, _, withheld) = b.status(2);
        assert!(offers.is_empty());
        assert!(withheld.iter().all(|w| !w.addr.contains("49.36.1.2/tcp/4111")), "{withheld:?}");
        assert!(withheld.iter().any(|w| w.addr.contains("192.168.0.3/tcp/4111") && w.why == "home_network"), "{withheld:?}");
    }

    #[test]
    fn a_home_network_address_goes_only_to_a_peer_on_that_network() {
        let mut b = book();
        let (lan_peer, outside) = (PeerId::random(), PeerId::random());
        let c = ConnectionId::new_unchecked(1);
        b.connection_established(c, Socket::Listening(4111), &ma("/ip4/192.168.0.9/tcp/4111"), 0);
        b.observed(c, lan_peer, ObserverKind::Peer, &ma("/ip4/192.168.0.3/tcp/4111"), 1).unwrap();
        b.set_lan_peer(lan_peer, true);
        assert!(offered_to(&mut b, &outside, 2).is_empty(), "a LAN address towards an outside peer: never");
        assert!(b.offer(Some(&outside), true, 2).addrs.is_empty(), "not even as the fallback");
        assert!(offered_to(&mut b, &lan_peer, 2).contains(&wire("/ip4/192.168.0.3/tcp/4111")), "to the LAN peer: yes (it is this device's own)");
        // Corrected 20 Dec 2026 (decision 5): a private deployment no longer sends it to anyone.
        b.set_public_network(false);
        assert!(offered_to(&mut b, &outside, 2).is_empty(), "a private deployment, a peer elsewhere: no");
    }

    /// Work item A's decision 5 as corrected on 20 Dec 2026 (the router test: a node of a private
    /// deployment sent its loopback and namespace addresses to a peer on another machine, whose dial
    /// of the loopback QUIC address reached a different node there).
    #[test]
    fn loopback_goes_only_to_a_peer_on_this_host_and_a_home_address_only_to_one_on_this_network() {
        for public in [false, true] {
            let mut b = OwnAddrBook::new(me());
            b.set_public_network(public);
            for a in ["/ip4/127.0.0.1/udp/4100/quic-v1", "/ip4/10.99.5.2/udp/4100/quic-v1", "/ip4/10.99.5.2/tcp/4100"] {
                b.listen_added(&ma(a), 0);
            }
            let c = ConnectionId::new_unchecked(1);
            b.connection_established(c, Socket::Listening(4100), &ma("/ip4/13.203.1.2/tcp/4001"), 0);
            let server = PeerId::random();
            b.peer_link(c, server, Link::Direct("13.203.1.2".parse().unwrap()));
            b.observed(c, server, ObserverKind::Bootstrap, &ma("/ip4/15.207.1.2/tcp/4100"), 1).unwrap();
            // The relay listens on public and private addresses (the router rig's relays do).
            b.server_listen_addrs(server, &[ma("/ip4/10.77.0.5/tcp/4001"), ma("/ip4/13.203.1.2/tcp/4001"), ma("/ip4/127.0.0.1/tcp/4001")]);
            let far = PeerId::random();
            b.peer_link(ConnectionId::new_unchecked(2), far, Link::Relayed(server));
            let to_far = b.offer(Some(&far), true, 2).multiaddrs();
            assert_eq!(to_far, vec![ma(&wire("/ip4/15.207.1.2/tcp/4100"))], "public {public}: only the public address, never loopback or the namespace's");
            let (offers, _, withheld) = b.status(2);
            assert!(offers.iter().all(|o| o.addr.starts_with("/ip4/15.207.")), "{offers:?}");
            assert!(withheld.iter().any(|w| w.addr.starts_with("/ip4/127.0.0.1/") && w.why == "this_device_only"), "{withheld:?}");
            assert!(withheld.iter().any(|w| w.addr.starts_with("/ip4/10.99.5.2/") && w.why == "home_network"), "{withheld:?}");
            // A peer reached over this LAN gets the LAN addresses, still not loopback.
            let lan = PeerId::random();
            b.peer_link(ConnectionId::new_unchecked(3), lan, Link::Direct("10.99.5.9".parse().unwrap()));
            let to_lan = b.offer(Some(&lan), true, 2).multiaddrs();
            assert!(to_lan.contains(&ma(&wire("/ip4/10.99.5.2/udp/4100/quic-v1"))), "{to_lan:?}");
            assert!(!to_lan.iter().any(|a| a.to_string().starts_with("/ip4/127.")), "{to_lan:?}");
            // A peer connected over loopback is on this host: loopback too.
            let here = PeerId::random();
            b.peer_link(ConnectionId::new_unchecked(4), here, Link::Direct("127.0.0.1".parse().unwrap()));
            assert!(b.offer(Some(&here), true, 2).multiaddrs().contains(&ma(&wire("/ip4/127.0.0.1/udp/4100/quic-v1"))));
            // Once that connection closes, nothing tells any more.
            b.connection_closed(ConnectionId::new_unchecked(4), 3);
            assert!(!b.offer(Some(&here), true, 3).multiaddrs().iter().any(|a| a.to_string().starts_with("/ip4/127.")));
        }
    }

    #[test]
    fn a_peer_through_a_relay_that_listens_only_on_loopback_is_on_this_host() {
        // The loopback rig and the in-process tests: the relay listens on 127.0.0.1 only, so whoever
        // reaches this node through it runs on this host.
        let mut b = OwnAddrBook::new(me());
        b.listen_added(&ma("/ip4/127.0.0.1/tcp/4640"), 0);
        b.listen_added(&ma("/ip4/192.168.0.3/tcp/4640"), 0);
        let relay = PeerId::random();
        let c = ConnectionId::new_unchecked(1);
        b.connection_established(c, Socket::NewPort, &ma("/ip4/127.0.0.1/tcp/4601"), 0);
        b.peer_link(c, relay, Link::Direct("127.0.0.1".parse().unwrap()));
        let peer = PeerId::random();
        b.peer_link(ConnectionId::new_unchecked(2), peer, Link::Relayed(relay));
        assert!(b.offer(Some(&peer), false, 1).addrs.is_empty(), "the relay's reach not known yet: nothing local");
        b.server_listen_addrs(relay, &[ma("/ip4/127.0.0.1/tcp/4601")]);
        let to = b.offer(Some(&peer), false, 1).multiaddrs();
        assert!(to.contains(&ma(&wire("/ip4/127.0.0.1/tcp/4640"))), "{to:?}");
        assert_eq!(b.offer(None, false, 1).multiaddrs().len(), 2, "the status's view: a peer through the relay held");
        // A relay on a private network only (a LAN deployment): the LAN address, not loopback.
        let lan_relay = PeerId::random();
        b.server_listen_addrs(lan_relay, &[ma("/ip4/192.168.0.20/tcp/4001")]);
        let p2 = PeerId::random();
        b.peer_link(ConnectionId::new_unchecked(3), p2, Link::Relayed(lan_relay));
        assert_eq!(b.offer(Some(&p2), false, 1).multiaddrs(), vec![ma(&wire("/ip4/192.168.0.3/tcp/4640"))]);
    }

    #[test]
    fn one_peer_alone_is_not_trusted_but_a_bootstrap_or_a_second_peer_is() {
        let mut b = book();
        let (p1, p2, bs) = (PeerId::random(), PeerId::random(), PeerId::random());
        let c1 = conn(&mut b, 1, true, Socket::Listening(4111), 0);
        b.observed(c1, p1, ObserverKind::Peer, &ma("/ip4/49.36.1.2/udp/4111/quic-v1"), 1).unwrap();
        assert!(offered(&mut b, 2).is_empty(), "one peer's word");
        // The second peer reports the same IP (any port): agreed.
        let c2 = conn(&mut b, 2, false, Socket::Listening(4111), 3);
        b.observed(c2, p2, ObserverKind::Peer, &ma("/ip4/49.36.1.2/tcp/39293"), 4).unwrap();
        assert_eq!(offered(&mut b, 5).len(), 2);
        // A bootstrap alone is enough.
        let mut b = book();
        let c = conn(&mut b, 1, true, Socket::Listening(4111), 0);
        b.observed(c, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/udp/4111/quic-v1"), 1).unwrap();
        assert_eq!(offered(&mut b, 2).len(), 1);
        // And a peer reporting another IP than the bootstrap's is still alone.
        let c2 = conn(&mut b, 2, false, Socket::Listening(4111), 3);
        b.observed(c2, p1, ObserverKind::Peer, &ma("/ip4/5.6.7.8/tcp/39293"), 4).unwrap();
        assert_eq!(offered(&mut b, 5), vec![wire("/ip4/49.36.1.2/udp/4111/quic-v1")]);
        let (_, _, withheld) = b.status(5);
        assert!(withheld.iter().any(|w| w.addr.starts_with("/ip4/5.6.7.8/") && w.why == "single_peer"), "{withheld:?}");
    }

    // ── order, boost, reserved places, limits ──

    /// A book with one trusted live entry of each class (TCP v4 single and agreed on different ports).
    fn every_class() -> OwnAddrBook {
        let mut b = book();
        b.listen_added(&ma("/ip6/2001:4860:4860:9e97::4/udp/4111/quic-v1"), 0);
        b.listen_added(&ma("/ip6/2001:4860:4860:9e97::4/tcp/4111"), 0);
        let (bs, p2) = (PeerId::random(), PeerId::random());
        let q_open = conn(&mut b, 1, true, Socket::Listening(4111), 0);
        b.observed(q_open, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/udp/4111/quic-v1"), 100).unwrap();
        let q_old = conn(&mut b, 2, true, Socket::Listening(4111), 0);
        b.observed(q_old, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/udp/40000/quic-v1"), 50).unwrap();
        b.connection_closed(q_old, 10_000);
        let t1 = conn(&mut b, 3, false, Socket::Listening(4111), 0);
        b.observed(t1, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/tcp/39293"), 100).unwrap();
        let t2 = conn(&mut b, 4, false, Socket::Listening(4111), 0);
        b.observed(t2, p2, ObserverKind::Peer, &ma("/ip4/49.36.1.2/tcp/39293"), 100).unwrap();
        let t3 = conn(&mut b, 5, false, Socket::Listening(4111), 0);
        b.observed(t3, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/tcp/41000"), 100).unwrap();
        for (n, a) in [(6, "/ip6/2001:4860:4860:9e97::4/udp/4111/quic-v1"), (7, "/ip6/2001:4860:4860:9e97::4/tcp/4111")] {
            let c = ConnectionId::new_unchecked(n);
            b.connection_established(c, Socket::Listening(4111), &ma(if n == 6 { "/ip6/2a01:4f8::7/udp/4001/quic-v1" } else { "/ip6/2a01:4f8::7/tcp/4001" }), 0);
            b.observed(c, bs, ObserverKind::Bootstrap, &ma(a), 100).unwrap();
        }
        b
    }

    #[test]
    fn the_offer_follows_the_owners_order() {
        let mut b = every_class();
        let a = b.offer(None, false, 11_000);
        let classes: Vec<Class> = a.addrs.iter().map(|a| a.class.unwrap()).collect();
        assert_eq!(classes, vec![Class::QuicV4Open, Class::QuicV6, Class::TcpV4Agreed, Class::TcpV6, Class::TcpV4Single, Class::QuicV4Recent]);
        assert_eq!(a.addrs[2].addr.to_string(), wire("/ip4/49.36.1.2/tcp/39293"));
        assert_eq!(a.addrs[2].observers, 2);
        assert_eq!(a.addrs[5].addr.to_string(), wire("/ip4/49.36.1.2/udp/40000/quic-v1"));
        assert!(!a.fallback);
    }

    #[test]
    fn a_confirmed_address_goes_first_within_its_transport_and_family_only() {
        let mut b = every_class();
        b.confirmed(&ma("/ip4/49.36.1.2/tcp/41000"), ObserverKind::AddressTest, 1);
        let a = b.offer(None, false, 11_000);
        let names: Vec<String> = a.addrs.iter().map(|a| a.base.to_string()).collect();
        let first_tcp = names.iter().position(|n| n.contains("/ip4/") && n.contains("/tcp/")).unwrap();
        assert_eq!(names[first_tcp], "/ip4/49.36.1.2/tcp/41000", "{names:?}");
        assert!(a.addrs[first_tcp].confirmed && a.addrs[first_tcp].source == "address_test");
        assert_eq!(a.addrs[0].class, Some(Class::QuicV4Open), "it does not jump ahead of QUIC: {names:?}");
        assert_eq!(a.addrs[1].class, Some(Class::QuicV6));
        // A confirmed address no peer reported is offered too (UPnP mapping).
        let mut b = book();
        b.confirmed(&ma("/ip4/49.36.1.2/udp/4111/quic-v1"), ObserverKind::PortMapping, 1);
        assert_eq!(offered(&mut b, 2), vec![wire("/ip4/49.36.1.2/udp/4111/quic-v1")]);
        b.unconfirmed(&ma("/ip4/49.36.1.2/udp/4111/quic-v1"));
        assert!(offered(&mut b, 3).is_empty());
    }

    #[test]
    fn at_most_two_per_transport_and_family_and_six_in_all() {
        let mut b = book();
        let bs = PeerId::random();
        for n in 0..5 {
            let c = conn(&mut b, 10 + n, true, Socket::Listening(4111), 0);
            b.observed(c, bs, ObserverKind::Bootstrap, &ma(&format!("/ip4/49.36.1.2/udp/{}/quic-v1", 40000 + n)), 1 + n as u64).unwrap();
        }
        for n in 0..5 {
            let c = conn(&mut b, 20 + n, false, Socket::Listening(4111), 0);
            b.observed(c, PeerId::random(), ObserverKind::Bootstrap, &ma(&format!("/ip4/49.36.1.2/tcp/{}", 41000 + n)), 1 + n as u64).unwrap();
        }
        let a = b.offer(None, false, 100);
        assert_eq!(a.addrs.len(), 4, "two QUIC v4 and two TCP v4: {:?}", a.addrs);
        assert_eq!(a.addrs.iter().filter(|a| a.transport == Transport::Quic).count(), 2);
        assert_eq!(a.addrs[0].base.to_string(), "/ip4/49.36.1.2/udp/40004/quic-v1", "newest first inside a class");
        let mut b = every_class();
        b.listen_added(&ma("/ip6/2001:4860:4860:9e97::5/tcp/4111"), 0);
        let c = ConnectionId::new_unchecked(30);
        b.connection_established(c, Socket::Listening(4111), &ma("/ip6/2a01:4f8::7/tcp/4001"), 0);
        b.observed(c, PeerId::random(), ObserverKind::Bootstrap, &ma("/ip6/2001:4860:4860:9e97::5/tcp/4111"), 100).unwrap();
        assert_eq!(b.offer(None, false, 11_000).addrs.len(), MAX_OFFERED);
    }

    #[test]
    fn the_reserved_places_keep_one_quic_v6_and_one_tcp_v4_and_the_best_quic_v4() {
        let bs = PeerId::random();
        // (1) An IPv6 QUIC entry survives a full set of IPv4 entries.
        let mut b = book();
        b.listen_added(&ma("/ip6/2001:4860:4860:9e97::4/udp/4111/quic-v1"), 0);
        for n in 0..4 {
            let c = conn(&mut b, 10 + n, true, Socket::Listening(4111), 0);
            b.observed(c, bs, ObserverKind::Bootstrap, &ma(&format!("/ip4/49.36.1.2/udp/{}/quic-v1", 40000 + n)), 5).unwrap();
            if n >= 2 {
                b.connection_closed(c, 6);
            }
            let t = conn(&mut b, 20 + n, false, Socket::Listening(4111), 0);
            b.observed(t, PeerId::random(), ObserverKind::Bootstrap, &ma(&format!("/ip4/49.36.1.2/tcp/{}", 41000 + n)), 5).unwrap();
        }
        let c = ConnectionId::new_unchecked(30);
        b.connection_established(c, Socket::Listening(4111), &ma("/ip6/2a01:4f8::7/udp/4001/quic-v1"), 0);
        b.observed(c, bs, ObserverKind::Bootstrap, &ma("/ip6/2001:4860:4860:9e97::4/udp/4111/quic-v1"), 1).unwrap();
        let a = b.offer(None, false, 10);
        assert!(a.addrs.iter().any(|a| a.family == Family::V6), "{:?}", a.addrs);
        // (2) A TCP v4 entry from one observer survives two QUIC v4, two QUIC v6 and two TCP v6.
        let mut b = book();
        for a in ["/ip6/2001:4860:4860:9e97::4", "/ip6/2001:4860:4860:9e97::5"] {
            b.listen_added(&ma(&format!("{a}/udp/4111/quic-v1")), 0);
            b.listen_added(&ma(&format!("{a}/tcp/4111")), 0);
        }
        let mut n = 40;
        for a in ["/ip6/2001:4860:4860:9e97::4", "/ip6/2001:4860:4860:9e97::5"] {
            for (t, remote) in [("/udp/4111/quic-v1", "/ip6/2a01:4f8::7/udp/4001/quic-v1"), ("/tcp/4111", "/ip6/2a01:4f8::7/tcp/4001")] {
                let c = ConnectionId::new_unchecked(n);
                n += 1;
                b.connection_established(c, Socket::Listening(4111), &ma(remote), 0);
                b.observed(c, bs, ObserverKind::Bootstrap, &ma(&format!("{a}{t}")), 1).unwrap();
            }
        }
        for k in 0..2 {
            let c = conn(&mut b, 10 + k, true, Socket::Listening(4111), 0);
            b.observed(c, bs, ObserverKind::Bootstrap, &ma(&format!("/ip4/49.36.1.2/udp/{}/quic-v1", 40000 + k)), 1).unwrap();
        }
        let t = conn(&mut b, 20, false, Socket::Listening(4111), 0);
        b.observed(t, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/tcp/39293"), 1).unwrap();
        let a = b.offer(None, false, 10);
        assert_eq!(a.addrs.len(), MAX_OFFERED);
        assert!(a.addrs.iter().any(|a| a.class == Some(Class::TcpV4Single)), "the single-observer TCP v4 entry has its place: {:?}", a.addrs);
        // (3) The best QUIC v4 entry survives even when it is only "closed under 30 s ago".
        let mut b = book();
        for a in ["/ip6/2001:4860:4860:9e97::4", "/ip6/2001:4860:4860:9e97::5"] {
            b.listen_added(&ma(&format!("{a}/udp/4111/quic-v1")), 0);
            b.listen_added(&ma(&format!("{a}/tcp/4111")), 0);
        }
        let mut n = 40;
        for a in ["/ip6/2001:4860:4860:9e97::4", "/ip6/2001:4860:4860:9e97::5"] {
            for (t, remote) in [("/udp/4111/quic-v1", "/ip6/2a01:4f8::7/udp/4001/quic-v1"), ("/tcp/4111", "/ip6/2a01:4f8::7/tcp/4001")] {
                let c = ConnectionId::new_unchecked(n);
                n += 1;
                b.connection_established(c, Socket::Listening(4111), &ma(remote), 0);
                b.observed(c, bs, ObserverKind::Bootstrap, &ma(&format!("{a}{t}")), 1).unwrap();
            }
        }
        for k in 0..2 {
            let t = conn(&mut b, 20 + k, false, Socket::Listening(4111), 0);
            b.observed(t, PeerId::random(), ObserverKind::Bootstrap, &ma(&format!("/ip4/49.36.1.2/tcp/{}", 41000 + k)), 1).unwrap();
        }
        let q = conn(&mut b, 10, true, Socket::Listening(4111), 0);
        b.observed(q, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/udp/4111/quic-v1"), 1).unwrap();
        b.connection_closed(q, 5_000);
        let a = b.offer(None, false, 10_000);
        assert_eq!(a.addrs.len(), MAX_OFFERED);
        assert!(a.addrs.iter().any(|a| a.class == Some(Class::QuicV4Recent)), "{:?}", a.addrs);
    }

    // ── the never-empty answer ──

    #[test]
    fn an_answer_is_never_empty_while_the_book_holds_an_allowed_entry() {
        let mut b = book();
        let p1 = PeerId::random();
        let c = conn(&mut b, 1, false, Socket::Listening(4111), 0);
        b.observed(c, p1, ObserverKind::Peer, &ma("/ip4/49.36.1.2/tcp/39293"), 1).unwrap();
        b.connection_closed(c, 2);
        assert!(b.offer(None, false, 40_000).addrs.is_empty(), "single peer, stale");
        let a = b.offer(None, true, 50_000);
        assert!(a.fallback);
        assert_eq!(a.multiaddrs(), vec![ma(&wire("/ip4/49.36.1.2/tcp/39293"))]);
        assert_eq!(a.addrs[0].class, None);
        // The source the patched DCUtR reads gives the fallback, and remembers it as stale.
        let shared = OwnAddrs::new(me());
        shared.with(|bk, now| {
            bk.set_public_network(true);
            bk.listen_added(&ma("/ip4/192.168.0.3/tcp/4111"), now);
            let c = ConnectionId::new_unchecked(1);
            bk.connection_established(c, Socket::Listening(4111), &ma("/ip4/45.79.190.172/tcp/4001"), now);
            bk.observed(c, p1, ObserverKind::Peer, &ma("/ip4/49.36.1.2/tcp/39293"), now).unwrap();
        });
        let peer = PeerId::random();
        let sent = <OwnAddrs as libp2p::dcutr::CandidateSource>::candidates(&shared, &peer, libp2p::dcutr::Role::Answerer);
        assert_eq!(sent.len(), 1, "never empty: {sent:?}");
        let notes = shared.with(|bk, _| bk.notes_for(&peer, &[sent[0].to_string(), "/ip4/1.1.1.1/tcp/1".into()]));
        assert_eq!(notes[0].live, Liveness::Stale);
        assert_eq!(notes[1].live, Liveness::Unknown);
    }

    // ── the IPv6 seam ──

    #[test]
    fn ipv6_offers_follow_the_rule_temporary_only_or_global() {
        // Work item F (owner's decision 12, amended 20 Dec). The desktop's rule (temporary only): an
        // address the system does not call temporary is never offered, however it looks (stable
        // EUI-64-looking, random-looking, non-global); one it does (here: a test mark standing for the
        // system's flag) is. With the switch off: all, as before.
        use crate::ipv6_announce::{set_rule_on_this_thread_for_tests, Ipv6Rule};
        let on = crate::punch::PunchSwitches::from_config(&crate::punch::config()).ipv6;
        set_rule_on_this_thread_for_tests(Some(Ipv6Rule::TemporaryOnly));
        for a in ["2001:4860:4860:9e97:a1b2:c3ff:fed4:e5f6", "2001:4860:4860:9e97:3c1a:9d2e:7f40:1b8c", "2a01:4f8::7", "fe80::1", "fd00::1"] {
            assert_eq!(ipv6_announceable(&a.parse().unwrap()), !on, "{a}");
        }
        let temp: std::net::Ipv6Addr = "2001:4860:4860:9e97:3c1a:9d2e:7f40:1b8d".parse().unwrap();
        crate::ipv6_announce::mark_temporary_for_tests(temp, true);
        assert!(ipv6_announceable(&temp));
        // In the book: a stable address seen from the listening socket, a bootstrap's report, is held
        // and not offered, with the reason.
        let mut b = book();
        b.listen_added(&ma("/ip6/2001:4860:4860:9e97:a1b2:c3ff:fed4:e5f6/udp/4111/quic-v1"), 0);
        b.listen_added(&ma(&format!("/ip6/{temp}/udp/4111/quic-v1")), 0);
        let bs = PeerId::random();
        for (n, a) in [(1, "2001:4860:4860:9e97:a1b2:c3ff:fed4:e5f6".to_string()), (2, temp.to_string())] {
            let c = ConnectionId::new_unchecked(n);
            b.connection_established(c, Socket::Listening(4111), &ma("/ip6/2a01:4f8::7/udp/4001/quic-v1"), 0);
            b.observed(c, bs, ObserverKind::Bootstrap, &ma(&format!("/ip6/{a}/udp/4111/quic-v1")), 1).unwrap();
        }
        let offered: Vec<String> = b.offer(None, false, 10).addrs.iter().map(|a| a.base.to_string()).collect();
        assert!(offered.contains(&format!("/ip6/{temp}/udp/4111/quic-v1")), "{offered:?}");
        assert_eq!(offered.iter().any(|a| a.contains("a1b2:c3ff:fed4:e5f6")), !on, "{offered:?}");
        if on {
            let (_, _, withheld) = b.status(10);
            assert!(withheld.iter().any(|w| w.addr.contains("a1b2:c3ff:fed4:e5f6") && w.why == "ipv6_not_announceable"), "{withheld:?}");
            // Nor as the never-empty fallback.
            let mut only_stable = book();
            only_stable.listen_added(&ma("/ip6/2001:4860:4860:9e97:a1b2:c3ff:fed4:e5f6/udp/4111/quic-v1"), 0);
            let c = ConnectionId::new_unchecked(3);
            only_stable.connection_established(c, Socket::Listening(4111), &ma("/ip6/2a01:4f8::7/udp/4001/quic-v1"), 0);
            only_stable.observed(c, bs, ObserverKind::Bootstrap, &ma("/ip6/2001:4860:4860:9e97:a1b2:c3ff:fed4:e5f6/udp/4111/quic-v1"), 1).unwrap();
            assert!(only_stable.offer(None, true, 10).addrs.is_empty());
        }
        // A command-line node's rule (global): the stable address is offered too; non-global and
        // deprecated ones never, even where home-network addresses may go (a private deployment).
        set_rule_on_this_thread_for_tests(Some(Ipv6Rule::Global));
        let offered: Vec<String> = b.offer(None, false, 10).addrs.iter().map(|a| a.base.to_string()).collect();
        assert!(offered.iter().any(|a| a.contains("a1b2:c3ff:fed4:e5f6")), "{offered:?}");
        assert!(ipv6_announceable(&"2a01:4f8::7".parse().unwrap()), "global, unknown to this system: as before");
        for a in ["fe80::1", "fd00::1", "::1", "2001:0:4136:e378:8000:63bf:3fff:fdd2"] {
            assert_eq!(ipv6_announceable(&a.parse().unwrap()), !on, "{a}");
        }
        let dep: std::net::Ipv6Addr = "2001:4860:4860:9e97:3c1a:9d2e:7f40:1b8e".parse().unwrap();
        crate::ipv6_announce::mark_class_for_tests(dep, Some(crate::ipv6_announce::linux_class(0x20)));
        assert_eq!(ipv6_announceable(&dep), !on, "deprecated");
        let mut private = OwnAddrBook::new(me());
        private.set_public_network(false);
        private.listen_added(&ma("/ip6/fd00::5/tcp/4111"), 0);
        assert_eq!(private.offer(None, false, 10).addrs.iter().any(|a| a.base.to_string().starts_with("/ip6/fd00::5/")), !on, "unique-local: never with F on");
        crate::ipv6_announce::mark_class_for_tests(dep, None);
        set_rule_on_this_thread_for_tests(None);
    }

    // ── sockets ──

    #[test]
    fn the_socket_comes_from_the_endpoint_and_the_tcp_local_port() {
        let mut b = book();
        let dial = |addr: &str, port_use| ConnectedPoint::Dialer { address: ma(addr), role_override: Endpoint::Dialer, port_use };
        let quic = "/ip4/45.79.190.172/udp/4001/quic-v1";
        let tcp = "/ip4/45.79.190.172/tcp/4001";
        assert_eq!(b.socket_of(&dial(quic, PortUse::Reuse), None), Some(Socket::Listening(4111)));
        assert_eq!(b.socket_of(&dial(quic, PortUse::New), None), Some(Socket::NewPort));
        assert_eq!(b.socket_of(&dial("/ip6/2a01:4f8::7/udp/4001/quic-v1", PortUse::Reuse), None), Some(Socket::NonListening), "no IPv6 QUIC listener");
        let l: SocketAddr = "192.168.0.3:4111".parse().unwrap();
        let n: SocketAddr = "192.168.0.3:52000".parse().unwrap();
        assert_eq!(b.socket_of(&dial(tcp, PortUse::Reuse), Some(l)), Some(Socket::Listening(4111)));
        assert_eq!(b.socket_of(&dial(tcp, PortUse::Reuse), Some(n)), Some(Socket::NewPort), "Linux's silent re-dial from a new port");
        assert_eq!(b.socket_of(&dial(tcp, PortUse::New), Some(n)), Some(Socket::NewPort));
        assert_eq!(b.socket_of(&dial(tcp, PortUse::Reuse), None), Some(Socket::Unknown), "not trusted from the dial options");
        assert_eq!(b.socket_of(&dial("/ip6/2a01:4f8::7/tcp/4001", PortUse::Reuse), Some("[2406::1]:52000".parse().unwrap())), Some(Socket::NonListening));
        let inbound = ConnectedPoint::Listener { local_addr: ma("/ip4/192.168.0.3/tcp/4111"), send_back_addr: ma("/ip4/45.79.190.172/tcp/50123") };
        assert_eq!(b.socket_of(&inbound, None), Some(Socket::Listening(4111)));
        let circuit = format!("/ip4/45.79.190.172/tcp/4001/p2p/{}/p2p-circuit", PeerId::random());
        assert_eq!(b.socket_of(&dial(&circuit, PortUse::Reuse), None), None, "relayed: not recorded");
        // The transport's notes: one per dial, taken once; ambiguous ones give nothing.
        let r: SocketAddr = "45.79.190.172:4001".parse().unwrap();
        b.note_tcp_socket(l, r, 0);
        assert_eq!(b.take_tcp_local(r, 1), Some(l));
        assert_eq!(b.take_tcp_local(r, 2), None, "taken");
        b.note_tcp_socket(l, r, 3);
        b.note_tcp_socket(n, r, 3);
        assert_eq!(b.take_tcp_local(r, 4), None, "two local ports to one remote: ambiguous");
        b.note_tcp_socket(l, "1.2.3.4:5".parse().unwrap(), 5);
        assert_eq!(b.take_tcp_local("1.2.3.4:5".parse().unwrap(), 5 + TCP_NOTE_KEEP_MS + 1), None, "too old");
    }

    // ── evidence, bounds, clock, the skip rule ──

    #[test]
    fn observers_disagreeing_on_the_port_of_one_socket_are_kept_as_evidence() {
        let mut b = book();
        let (b1, b2, b3) = (PeerId::random(), PeerId::random(), PeerId::random());
        for (n, o, port) in [(1, b1, 52478), (2, b2, 56439), (3, b3, 56439)] {
            let c = conn(&mut b, n, false, Socket::Listening(4111), 0);
            b.observed(c, o, ObserverKind::Bootstrap, &ma(&format!("/ip4/49.36.1.2/tcp/{port}")), 7).unwrap();
        }
        let d = b.port_disagreements(8);
        assert_eq!(d.len(), 1);
        assert_eq!((d[0].transport, d[0].family, d[0].local_port), (Transport::Tcp, Family::V4, 4111));
        assert_eq!(d[0].ports, vec![(52478, 1), (56439, 2)]);
        assert_eq!(b.recent_port_disagreements().len(), 1);
        // Nothing is done about it: both ports stay on offer (E decides).
        assert_eq!(offered(&mut b, 8).len(), 2);
        b.connection_closed(ConnectionId::new_unchecked(1), 9);
        assert!(b.port_disagreements(10).is_empty(), "now only open connections agree");
        assert_eq!(b.recent_port_disagreements().len(), 1, "the record of it stays");
    }

    #[test]
    fn the_book_is_bounded() {
        let mut b = book();
        let loud = PeerId::random();
        for n in 0..20 {
            let c = conn(&mut b, n, false, Socket::Listening(4111), 0);
            b.observed(c, loud, ObserverKind::Peer, &ma(&format!("/ip4/49.36.1.2/tcp/{}", 40000 + n)), n as u64).unwrap();
        }
        assert_eq!(b.len(), MAX_PER_OBSERVER, "at most 8 per observer");
        for n in 100..200 {
            let c = conn(&mut b, n, false, Socket::Listening(4111), 0);
            b.observed(c, PeerId::random(), ObserverKind::Peer, &ma(&format!("/ip4/49.36.1.2/tcp/{}", 40000 + n)), n as u64).unwrap();
        }
        assert_eq!(b.len(), MAX_ENTRIES);
        let (offers, total, withheld) = b.status(300);
        assert!(offers.len() <= MAX_OFFERED && withheld.len() <= MAX_WITHHELD && total == MAX_ENTRIES);
        // Closed observations go after EVIDENCE_KEEP_MS.
        let mut b = book();
        let c = conn(&mut b, 1, false, Socket::NewPort, 0);
        b.observed(c, loud, ObserverKind::Peer, &ma("/ip4/49.36.1.2/tcp/50000"), 1).unwrap();
        b.connection_closed(c, 2);
        assert_eq!(b.len(), 1);
        b.offer(None, false, 2 + EVIDENCE_KEEP_MS + 1);
        assert!(b.is_empty());
    }

    #[test]
    fn a_replaced_clock_keeps_the_ages() {
        let shared = OwnAddrs::new(me());
        let c = shared.with(|b, now| {
            b.set_public_network(true);
            b.listen_added(&ma("/ip4/192.168.0.3/udp/4111/quic-v1"), now);
            b.test_observation(&ma("/ip4/49.36.1.2/udp/4111/quic-v1"), PeerId::random(), ObserverKind::Bootstrap, Socket::Listening(4111), now)
        });
        assert!(c.is_some());
        let clock = Arc::new(crate::punch::ManualClock::new(1_000));
        shared.set_clock(clock.clone());
        assert!(shared.with(|b, now| b.offer(None, false, now).addrs[0].age_ms) < 100);
        clock.advance_ms(7_000);
        let age = shared.with(|b, now| b.offer(None, false, now).addrs[0].age_ms);
        assert!((7_000..7_100).contains(&age), "{age}");
        shared.with(|b, now| b.close_test_observation(&ma("/ip4/49.36.1.2/udp/4111/quic-v1"), now));
        clock.advance_ms(QUIC_V4_GRACE_LONG_MS);
        assert!(shared.with(|b, now| b.offer(None, false, now).addrs.is_empty()), "the controllable clock drives the lifetimes");
    }

    #[test]
    fn the_skip_rule_wants_a_bootstrap_or_two_agreeing_peers_on_an_open_listening_connection() {
        let mut b = book();
        let (p1, p2, bs) = (PeerId::random(), PeerId::random(), PeerId::random());
        let a = "/ip4/49.36.1.2/udp/4111/quic-v1";
        let c1 = conn(&mut b, 1, true, Socket::Listening(4111), 0);
        b.observed(c1, p1, ObserverKind::Peer, &ma(a), 1).unwrap();
        assert_eq!(b.confirmed_live_quic_v4(2), None, "one open connection to a single new peer does not count");
        let c2 = conn(&mut b, 2, true, Socket::Listening(4111), 0);
        b.observed(c2, p2, ObserverKind::Peer, &ma(a), 3).unwrap();
        assert_eq!(b.confirmed_live_quic_v4(4), Some(ma(&wire(a))));
        b.connection_closed(c2, 5);
        assert_eq!(b.confirmed_live_quic_v4(6), None, "its connection must be open");
        let c3 = conn(&mut b, 3, true, Socket::NewPort, 0);
        b.observed(c3, bs, ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/udp/50000/quic-v1"), 7).unwrap();
        assert_eq!(b.confirmed_live_quic_v4(8), None, "not from the listening socket");
        let c4 = conn(&mut b, 4, true, Socket::Listening(4111), 0);
        b.observed(c4, bs, ObserverKind::Bootstrap, &ma(a), 9).unwrap();
        assert_eq!(b.confirmed_live_quic_v4(10), Some(ma(&wire(a))));
        assert_eq!(b.listening_port(Transport::Quic, Family::V4), Some(4111));
        assert_eq!(b.tcp_listening_connections(Family::V4), 0);
    }

    #[test]
    fn this_devices_own_lan_address_is_offered_where_home_addresses_may_go() {
        // A private deployment (or a local test): the node's own listen address on its LAN/loopback is
        // a live address of this device, offered even when no observer reported it from the listening
        // socket (the macOS restart case: the bootstrap connection had to leave from a new port).
        let mut b = OwnAddrBook::new(me());
        b.listen_added(&ma("/ip4/127.0.0.1/tcp/4640"), 0);
        let c = ConnectionId::new_unchecked(1);
        b.connection_established(c, Socket::NewPort, &ma("/ip4/127.0.0.1/tcp/4601"), 0);
        let relay = PeerId::random();
        b.observed(c, relay, ObserverKind::Bootstrap, &ma("/ip4/127.0.0.1/tcp/52000"), 1).unwrap();
        // Since 20 Dec 2026 only towards a peer on this host: here, the status's view through a relay
        // that listens on loopback only.
        b.peer_link(c, relay, Link::Direct("127.0.0.1".parse().unwrap()));
        b.server_listen_addrs(relay, &[ma("/ip4/127.0.0.1/tcp/4601")]);
        let a = b.offer(None, false, 2);
        assert_eq!(a.multiaddrs(), vec![ma(&wire("/ip4/127.0.0.1/tcp/4640"))]);
        assert_eq!(a.addrs[0].source, "this_device");
        b.connection_closed(c, 3);
        assert!(b.offer(None, true, 3).addrs.is_empty(), "with no peer known to be on this host: never");
        // Next to an observed address of the same transport and family it is not sent at all.
        let mut b = OwnAddrBook::new(me());
        b.listen_added(&ma("/ip4/192.168.0.3/tcp/4001"), 0);
        b.listen_added(&ma("/ip4/127.0.0.1/tcp/4001"), 0);
        let c = ConnectionId::new_unchecked(1);
        b.connection_established(c, Socket::Listening(4001), &ma("/ip4/45.79.190.172/tcp/4001"), 0);
        b.observed(c, PeerId::random(), ObserverKind::Bootstrap, &ma("/ip4/49.36.1.2/tcp/39293"), 1).unwrap();
        assert_eq!(b.offer(None, false, 2).multiaddrs(), vec![ma(&wire("/ip4/49.36.1.2/tcp/39293"))]);
        let (_, total, withheld) = b.status(2);
        assert_eq!(total, 1);
        // Since 20 Dec 2026 the scope rule says it first: towards no peer known to be on this network.
        assert!(withheld.iter().all(|w| matches!(w.why.as_str(), "home_network" | "this_device_only")), "{withheld:?}");
    }
}
