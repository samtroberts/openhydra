//! Limits on the incoming connections one network address can make a node hold (review 2026-10-14,
//! M8). `connection_limits` bounds the totals and each peer id, but peer ids are free: one host can
//! fill a node's whole incoming allowance under fresh identities and turn every other peer away. This
//! counts by the remote address instead: an IPv4 address, or an IPv6 /64 (what one host or one home
//! network gets), and an IPv6 /48 too, which may hold [`SITE_SHARE`] times as many (one site's many
//! /64s; second review 2026-10-19: a /48 alone is 65,536 /64s, so one attacker could otherwise spread
//! over enough of them to fill the node). Relayed connections aren't counted here (the relay's own
//! limits bound them), nor, by default, loopback ones (local agents: the desktop's own gateway and
//! provider, test rigs). A QUIC connection still being set up isn't counted per address either: its
//! sender's address isn't proven until the handshake ends (a forged source could otherwise use up
//! another host's share), and the QUIC listener makes senders prove it under a burst.

use std::collections::HashMap;
use std::net::{Ipv4Addr, Ipv6Addr};

use libp2p::core::transport::PortUse;
use libp2p::core::Endpoint;
use libp2p::multiaddr::Protocol;
use libp2p::swarm::{
    dummy, ConnectionClosed, ConnectionDenied, ConnectionId, FromSwarm, ListenFailure, NetworkBehaviour, THandler,
    THandlerInEvent, THandlerOutEvent, ToSwarm,
};
use libp2p::{Multiaddr, PeerId};

/// How many incoming connections one address may have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpLimitsConfig {
    /// Still being set up (handshakes).
    pub max_pending_per_ip: u32,
    /// Established, per IPv4 address.
    pub max_established_per_ip: u32,
    /// Established, per IPv6 /64 (a /48 may hold [`SITE_SHARE`] times as many). Lower than the IPv4
    /// limit on a bootstrap: many users share one IPv4 address behind carrier-grade NAT, while a /64
    /// is one home or host (review 2026-10-29: at 256, one /64 could hold every relay slot).
    pub max_established_per_v6: u32,
    /// Loopback connections aren't counted.
    pub exempt_loopback: bool,
}

impl IpLimitsConfig {
    /// A peer node. Per IPv4 address 128: users behind one carrier-NAT or office address share it,
    /// and a popular provider turned the 33rd away (load test 28 Nov: past 32 from one address its
    /// QUIC connections were refused just after the handshake, 1–3% of requests failed; none with
    /// the limit lifted). A /64 is one home or host, so it keeps 32.
    pub const PEER: Self = Self { max_pending_per_ip: 8, max_established_per_ip: 128, max_established_per_v6: 32, exempt_loopback: true };
    /// A bootstrap: carrier-grade NAT puts many users behind one IPv4 address, but one address must
    /// not take the whole bootstrap: 512 is a quarter of its 2,048 incoming connections
    /// (`behaviour::BOOTSTRAP_MAX_ESTABLISHED_INCOMING`, measured 30 Nov). With current clients a
    /// connected user holds about one connection, and an idle one none (on-demand), so 512 covers
    /// several hundred to about 1,700 users behind one carrier-NAT address. At 1,800 one address
    /// could exhaust the bootstrap's memory (adversarial review 29 Nov). The firewall's per-IPv4
    /// limit (`ops/network_limits.sh`) sits just above, so this one refuses first and cleanly. A /64
    /// stays at 32 (L2 passed).
    pub const BOOTSTRAP: Self =
        Self { max_pending_per_ip: 32, max_established_per_ip: 512, max_established_per_v6: 32, exempt_loopback: true };
}

/// The network an IP counts under when what one source may hold is capped (registry entries, DHT
/// records): an IPv4 address (carrier-grade NAT puts many users behind one), or an IPv6 /48 (one
/// site; a /64 alone is cheap to multiply, review 2026-10-29).
pub fn origin_key(ip: std::net::IpAddr) -> String {
    match ip {
        std::net::IpAddr::V4(v4) => v4.to_string(),
        std::net::IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => v4.to_string(),
            None => {
                let s = v6.segments();
                format!("{:x}:{:x}:{:x}::/48", s[0], s[1], s[2])
            }
        },
    }
}

/// How many times one address's limit an IPv6 /48 may hold.
pub const SITE_SHARE: u32 = 4;

/// A network a remote address is counted under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Net {
    V4(Ipv4Addr),
    /// The /64 prefix.
    V6([u8; 8]),
    /// The /48 prefix.
    V6Site([u8; 6]),
}

impl Net {
    /// What this network may hold, for a per-address `limit`.
    fn limit(self, limit: u32) -> u32 {
        match self {
            Net::V6Site(_) => limit.saturating_mul(SITE_SHARE),
            _ => limit,
        }
    }
}

/// The networks `remote` is counted under: none for a relayed connection, or a loopback one when
/// loopback is exempt.
fn nets_of(remote: &Multiaddr, exempt_loopback: bool) -> Vec<Net> {
    if remote.iter().any(|p| matches!(p, Protocol::P2pCircuit)) {
        return Vec::new();
    }
    let v4 = |ip: Ipv4Addr| if exempt_loopback && ip.is_loopback() { Vec::new() } else { vec![Net::V4(ip)] };
    match remote.iter().next() {
        Some(Protocol::Ip4(ip)) => v4(ip),
        Some(Protocol::Ip6(ip)) => match ip.to_ipv4_mapped() {
            Some(mapped) => v4(mapped),
            None if exempt_loopback && ip == Ipv6Addr::LOCALHOST => Vec::new(),
            None => {
                let o = ip.octets();
                let mut prefix = [0u8; 8];
                prefix.copy_from_slice(&o[..8]);
                let mut site = [0u8; 6];
                site.copy_from_slice(&o[..6]);
                vec![Net::V6(prefix), Net::V6Site(site)]
            }
        },
        _ => Vec::new(),
    }
}

/// Whether `remote` is a QUIC address.
fn is_quic(remote: &Multiaddr) -> bool {
    remote.iter().any(|p| matches!(p, Protocol::QuicV1 | Protocol::Quic))
}

/// The QUIC application error code a connection refused here goes out with (28 Nov 2026): this
/// node holds as many connections from the dialler's address as it may. A dialler that knows it
/// reaches the node through a relay for a while instead of redialling, which the limit would only
/// refuse again (load test 28 Nov: refused within milliseconds). TCP has no close code; there the
/// dialler goes by how soon the connection closed (`event_loop`).
pub const REFUSED_CLOSE_CODE: u32 = 0x4f48_f011;

/// Peers that refused a direct connection of ours because they hold as many from our address as
/// they may, and when (work item 2, 28 Nov), per address family. The event loop notes them;
/// [`Behaviour`] holds back direct dials to them for [`RefusedPeers::BACKOFF`], from whatever wants
/// one (Kademlia, hole punching, a request): each would only be refused again (load test 28 Nov: a
/// full peer was redialled about every 3 s by each node behind the address). Dials through a relay
/// circuit go. Per family because the limit is per address: a refusal of our carrier-NAT IPv4
/// address says nothing about our own IPv6 one, and holding back IPv6 dials with it blocked the
/// direct IPv6 connection and hole punch that get past the carrier NAT (adversarial review 29 Nov).
#[derive(Clone, Default)]
pub struct RefusedPeers(std::sync::Arc<std::sync::Mutex<HashMap<(PeerId, bool), std::time::Instant>>>);

impl RefusedPeers {
    /// How long a peer that refused us is reached through relays only.
    pub const BACKOFF: std::time::Duration = std::time::Duration::from_secs(60);

    fn map(&self) -> std::sync::MutexGuard<'_, HashMap<(PeerId, bool), std::time::Instant>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `peer` refused a direct connection of ours over IPv6 (`v6`) or IPv4 at `at`.
    pub fn note(&self, peer: PeerId, v6: bool, at: std::time::Instant) {
        self.map().insert((peer, v6), at);
    }

    /// When `peer` last refused us, over either family, if it did.
    pub fn refused_at(&self, peer: &PeerId) -> Option<std::time::Instant> {
        let m = self.map();
        [false, true].iter().filter_map(|v6| m.get(&(*peer, *v6)).copied()).max()
    }

    /// Whether `peer` refused us over either family within [`Self::BACKOFF`] of `now`.
    pub fn active(&self, peer: &PeerId, now: std::time::Instant) -> bool {
        self.active_over(peer, false, now) || self.active_over(peer, true, now)
    }

    /// Whether `peer` refused us over IPv6 (`v6`) or IPv4 within [`Self::BACKOFF`] of `now`.
    pub fn active_over(&self, peer: &PeerId, v6: bool, now: std::time::Instant) -> bool {
        self.map().get(&(*peer, v6)).is_some_and(|at| now.saturating_duration_since(*at) < Self::BACKOFF)
    }

    /// Forget refusals older than [`Self::BACKOFF`].
    pub fn prune(&self, now: std::time::Instant) {
        self.map().retain(|_, at| now.saturating_duration_since(*at) < Self::BACKOFF);
    }

    /// How many refusals are held.
    pub fn len(&self) -> usize {
        self.map().len()
    }

    /// Whether a direct dial to `peer` at `addresses` waits at `now`: with no address of its own
    /// (the behaviours supply them: Kademlia) while either family is backed off, as the family it
    /// will use isn't known; else when every direct address it names is in a family backed off
    /// (one IPv6 address among them, with only IPv4 refused, goes: that's the way past the limit).
    fn holds_back(&self, peer: &PeerId, addresses: &[Multiaddr], now: std::time::Instant) -> bool {
        let families: Vec<bool> = addresses.iter().filter_map(addr_is_v6).collect();
        if families.is_empty() {
            return self.active(peer, now);
        }
        families.iter().all(|v6| self.active_over(peer, *v6, now))
    }
}

/// Whether a direct address is IPv6 (`Some(true)`), IPv4 (`Some(false)`), or of no family yet (a
/// DNS name: `None`, which [`RefusedPeers::holds_back`] passes over).
fn addr_is_v6(addr: &Multiaddr) -> Option<bool> {
    match addr.iter().next()? {
        Protocol::Ip4(_) | Protocol::Dns4(_) => Some(false),
        Protocol::Ip6(_) | Protocol::Dns6(_) => Some(true),
        _ => None,
    }
}

/// Phase 2b: a node that only uses the network and has been idle for a while closes its
/// connections and keeps none, reading the model list from a bootstrap now and then. While it is
/// idle, only the dials it asks for go out ([`IdleGate::allow`]: the list's pull); the rest
/// (Kademlia's refresh, redials of what it dropped) would only reconnect it. Whatever the address:
/// a bootstrap on a private address (a private deployment, or the load test's cloud network) is
/// still a bootstrap (load test 29 Nov: letting LAN addresses through let every idle node redial its
/// bootstrap at once). Connections it keeps when going idle (its own provider, LAN peers) stay up.
#[derive(Clone, Default)]
pub struct IdleGate(std::sync::Arc<IdleGateInner>);

#[derive(Default)]
struct IdleGateInner {
    idle: std::sync::atomic::AtomicBool,
    allowed: std::sync::Mutex<std::collections::HashSet<ConnectionId>>,
}

impl IdleGate {
    /// Whether the node is idle now.
    pub fn is_idle(&self) -> bool {
        self.0.idle.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Go idle (`true`) or wake (`false`); waking forgets the dials allowed meanwhile.
    pub fn set_idle(&self, idle: bool) {
        self.0.idle.store(idle, std::sync::atomic::Ordering::Relaxed);
        if !idle {
            self.0.allowed.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    /// Let the dial with this connection id go out while idle.
    pub fn allow(&self, id: ConnectionId) {
        let mut a = self.0.allowed.lock().unwrap_or_else(|e| e.into_inner());
        if a.len() < 1024 {
            a.insert(id);
        }
    }

    /// Take back an allowance a dial didn't use (it was refused before it reached the gate, by its
    /// peer condition, say), so none is left for a dial that never comes.
    pub fn revoke(&self, id: ConnectionId) {
        self.0.allowed.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
    }

    /// How many allowances are held (for tests).
    pub fn allowances(&self) -> usize {
        self.0.allowed.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Whether the dial `id` may go out now; takes its allowance either way, so one given to a dial
    /// that went out while the node was awake doesn't stay behind (adversarial review 29 Nov: such
    /// allowances piled up to the cap).
    fn permits(&self, id: ConnectionId) -> bool {
        let allowed = self.0.allowed.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
        !self.is_idle() || allowed
    }
}

/// A dial held back because the node is idle ([`IdleGate`]).
#[derive(Debug)]
pub struct HeldWhileIdle;

impl std::fmt::Display for HeldWhileIdle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the node is idle (not connected); this dial waits until it is in use again")
    }
}

impl std::error::Error for HeldWhileIdle {}

/// A direct dial held back: the peer refused us lately ([`RefusedPeers`]).
#[derive(Debug)]
pub struct RefusedUsLately;

impl std::fmt::Display for RefusedUsLately {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the peer refused us lately (full for our address); reached through a relay for now")
    }
}

impl std::error::Error for RefusedUsLately {}

/// An address that has as many connections as it may.
#[derive(Debug)]
pub struct TooManyFromThisAddress {
    pending: bool,
    limit: u32,
}

impl std::fmt::Display for TooManyFromThisAddress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let what = if self.pending { "connections being set up" } else { "connections" };
        write!(f, "this address already has {} incoming {what}", self.limit)
    }
}

impl std::error::Error for TooManyFromThisAddress {}

/// The behaviour: put it first in a node's behaviour, before `connection_limits`.
pub struct Behaviour {
    config: IpLimitsConfig,
    pending: HashMap<ConnectionId, Vec<Net>>,
    established: HashMap<ConnectionId, Vec<Net>>,
    pending_per_net: HashMap<Net, u32>,
    established_per_net: HashMap<Net, u32>,
    /// Where a refused QUIC connection's close code is set ([`REFUSED_CLOSE_CODE`]), if anywhere.
    close_codes: Option<crate::kad_idle::QuicCloseCodes>,
    /// Peers that refused us lately; no direct dial to them goes out.
    refused: RefusedPeers,
    /// Phase 2b: while the node is idle, only the dials it allows go out.
    idle: IdleGate,
}

fn bump(counts: &mut HashMap<Net, u32>, net: Net) {
    *counts.entry(net).or_default() += 1;
}

fn drop_one(counts: &mut HashMap<Net, u32>, net: Net) {
    if let Some(n) = counts.get_mut(&net) {
        *n = n.saturating_sub(1);
        if *n == 0 {
            counts.remove(&net);
        }
    }
}

impl Behaviour {
    pub fn new(config: IpLimitsConfig) -> Self {
        Self {
            config,
            pending: HashMap::new(),
            established: HashMap::new(),
            pending_per_net: HashMap::new(),
            established_per_net: HashMap::new(),
            close_codes: None,
            refused: RefusedPeers::default(),
            idle: IdleGate::default(),
        }
    }

    /// The idle gate, shared with the event loop.
    pub fn idle_gate(&self) -> IdleGate {
        self.idle.clone()
    }

    /// The peers that refused us lately, shared with whoever notes them.
    pub fn refused_peers(&self) -> RefusedPeers {
        self.refused.clone()
    }

    /// Refused QUIC connections close with [`REFUSED_CLOSE_CODE`], set through `codes` (the
    /// registry the QUIC transport registers each connection in).
    pub fn with_close_codes(mut self, codes: crate::kad_idle::QuicCloseCodes) -> Self {
        self.close_codes = Some(codes);
        self
    }

    fn forget_pending(&mut self, connection_id: ConnectionId) {
        for net in self.pending.remove(&connection_id).unwrap_or_default() {
            drop_one(&mut self.pending_per_net, net);
        }
    }
}

impl NetworkBehaviour for Behaviour {
    type ConnectionHandler = dummy::ConnectionHandler;
    type ToSwarm = std::convert::Infallible;

    fn handle_pending_inbound_connection(
        &mut self,
        connection_id: ConnectionId,
        _local: &Multiaddr,
        remote: &Multiaddr,
    ) -> Result<(), ConnectionDenied> {
        // A QUIC sender's address is proven only once its handshake ends: counted then.
        if is_quic(remote) {
            return Ok(());
        }
        let nets = nets_of(remote, self.config.exempt_loopback);
        let per_ip = self.config.max_pending_per_ip;
        if let Some(full) = nets.iter().find(|n| self.pending_per_net.get(n).copied().unwrap_or(0) >= n.limit(per_ip)) {
            return Err(ConnectionDenied::new(TooManyFromThisAddress { pending: true, limit: full.limit(per_ip) }));
        }
        if nets.is_empty() {
            return Ok(());
        }
        for &net in &nets {
            bump(&mut self.pending_per_net, net);
        }
        self.pending.insert(connection_id, nets);
        Ok(())
    }

    fn handle_established_inbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        _local: &Multiaddr,
        remote: &Multiaddr,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        self.forget_pending(connection_id);
        let (per_ip, per_v6) = (self.config.max_established_per_ip, self.config.max_established_per_v6);
        let nets = nets_of(remote, self.config.exempt_loopback);
        let limit = |n: &Net| match n {
            Net::V4(_) => per_ip,
            _ => n.limit(per_v6),
        };
        if let Some(full) = nets.iter().find(|n| self.established_per_net.get(n).copied().unwrap_or(0) >= limit(n)) {
            if let Some(codes) = self.close_codes.as_ref().filter(|_| is_quic(remote)) {
                codes.close_newest_with(&peer, remote, REFUSED_CLOSE_CODE);
            }
            return Err(ConnectionDenied::new(TooManyFromThisAddress { pending: false, limit: limit(full) }));
        }
        Ok(dummy::ConnectionHandler)
    }

    fn handle_pending_outbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: Option<PeerId>,
        addresses: &[Multiaddr],
        _role: Endpoint,
    ) -> Result<Vec<Multiaddr>, ConnectionDenied> {
        if !self.idle.permits(connection_id) {
            return Err(ConnectionDenied::new(HeldWhileIdle));
        }
        let through_relay = addresses.iter().any(|a| a.iter().any(|p| matches!(p, Protocol::P2pCircuit)));
        if !through_relay && peer.is_some_and(|p| self.refused.holds_back(&p, addresses, std::time::Instant::now())) {
            return Err(ConnectionDenied::new(RefusedUsLately));
        }
        Ok(Vec::new())
    }

    fn handle_established_outbound_connection(
        &mut self,
        _connection_id: ConnectionId,
        _peer: PeerId,
        _addr: &Multiaddr,
        _role_override: Endpoint,
        _port_use: PortUse,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        Ok(dummy::ConnectionHandler)
    }

    fn on_swarm_event(&mut self, event: FromSwarm) {
        match event {
            // Counted once every behaviour accepted it.
            FromSwarm::ConnectionEstablished(e) => {
                if let libp2p::core::ConnectedPoint::Listener { send_back_addr, .. } = e.endpoint {
                    // Accepted: a refusal code set on it (a refusal of another connection from the
                    // same socket, `close_newest_with`) goes back to 0.
                    if let Some(codes) = self.close_codes.as_ref().filter(|_| is_quic(send_back_addr)) {
                        codes.accepted(&e.peer_id, send_back_addr, REFUSED_CLOSE_CODE);
                    }
                    let nets = nets_of(send_back_addr, self.config.exempt_loopback);
                    if !nets.is_empty() {
                        for &net in &nets {
                            bump(&mut self.established_per_net, net);
                        }
                        self.established.insert(e.connection_id, nets);
                    }
                }
            }
            FromSwarm::ConnectionClosed(ConnectionClosed { connection_id, .. }) => {
                for net in self.established.remove(&connection_id).unwrap_or_default() {
                    drop_one(&mut self.established_per_net, net);
                }
            }
            FromSwarm::ListenFailure(ListenFailure { connection_id, .. }) => self.forget_pending(connection_id),
            _ => {}
        }
    }

    fn on_connection_handler_event(&mut self, _peer: PeerId, _id: ConnectionId, event: THandlerOutEvent<Self>) {
        match event {}
    }

    fn poll(&mut self, _cx: &mut std::task::Context<'_>) -> std::task::Poll<ToSwarm<Self::ToSwarm, THandlerInEvent<Self>>> {
        std::task::Poll::Pending
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bootstrap_holds_fewer_connections_per_ipv6_64_than_per_ipv4_address() {
        let c = IpLimitsConfig::BOOTSTRAP;
        let mut b = Behaviour::new(c);
        let local: Multiaddr = "/ip4/0.0.0.0/tcp/4001".parse().unwrap();
        let mut held = |remote: &str, n: u32| -> u32 {
            let remote: Multiaddr = remote.parse().unwrap();
            let mut ok = 0;
            for i in 0..n {
                let id = ConnectionId::new_unchecked(10_000 + ok as usize + i as usize * 100_000);
                let peer = PeerId::random();
                if b.handle_established_inbound_connection(id, peer, &local, &remote).is_ok() {
                    let endpoint = libp2p::core::ConnectedPoint::Listener { local_addr: local.clone(), send_back_addr: remote.clone() };
                    b.on_swarm_event(FromSwarm::ConnectionEstablished(libp2p::swarm::behaviour::ConnectionEstablished {
                        peer_id: peer,
                        connection_id: id,
                        endpoint: &endpoint,
                        failed_addresses: &[],
                        other_established: 0,
                    }));
                    ok += 1;
                }
            }
            ok
        };
        assert_eq!(held("/ip6/2001:db8:1:1::1/tcp/5", 100), c.max_established_per_v6);
        assert_eq!(held("/ip4/203.0.113.9/tcp/5", c.max_established_per_ip + 50), c.max_established_per_ip);
    }
    use futures::StreamExt;
    use libp2p::swarm::dial_opts::{DialOpts, PeerCondition};
    use libp2p::swarm::{NetworkBehaviour, Swarm, SwarmEvent};
    use std::time::Duration;

    #[test]
    fn addresses_are_counted_by_host_and_v6_slash_64_and_slash_48() {
        let m = |s: &str| s.parse::<Multiaddr>().unwrap();
        let a = nets_of(&m("/ip4/203.0.113.7/tcp/4001"), true);
        assert_eq!(a, vec![Net::V4("203.0.113.7".parse().unwrap())]);
        assert_eq!(nets_of(&m("/ip6/2001:db8:1:2:aaaa::1/udp/4001/quic-v1"), true), nets_of(&m("/ip6/2001:db8:1:2:bbbb::9/tcp/1"), true));
        let (x, y) = (nets_of(&m("/ip6/2001:db8:1:2::1/tcp/1"), true), nets_of(&m("/ip6/2001:db8:1:3::1/tcp/1"), true));
        assert_ne!(x[0], y[0], "another /64");
        assert_eq!(x[1], y[1], "the same /48");
        assert_ne!(nets_of(&m("/ip6/2001:db8:2::1/tcp/1"), true)[1], x[1], "another /48");
        assert_eq!(nets_of(&m("/ip6/::ffff:203.0.113.7/tcp/1"), true), a, "IPv4-mapped counts as the IPv4 address");
        assert!(nets_of(&m("/ip4/127.0.0.1/tcp/1"), true).is_empty(), "loopback exempt");
        assert!(!nets_of(&m("/ip4/127.0.0.1/tcp/1"), false).is_empty());
        assert!(nets_of(&m("/ip6/::1/tcp/1"), true).is_empty());
        let circuit = m("/ip4/203.0.113.7/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb/p2p-circuit");
        assert!(nets_of(&circuit, true).is_empty(), "relayed: the relay's limits apply");
    }

    /// Second review 2026-10-19: one site's /64s together get [`SITE_SHARE`] addresses' worth, and a
    /// QUIC connection being set up (its sender unproven) isn't counted per address.
    #[test]
    fn many_slash_64s_of_one_site_share_its_limit_and_unproven_quic_is_not_counted() {
        let config = IpLimitsConfig { max_pending_per_ip: 2, max_established_per_ip: 2, max_established_per_v6: 2, exempt_loopback: true };
        let mut b = Behaviour::new(config);
        let local: Multiaddr = "/ip6/::/tcp/4001".parse().unwrap();
        let mut held = 0;
        for i in 0..64u32 {
            let remote: Multiaddr = format!("/ip6/2001:db8:7:{i:x}::1/tcp/5000").parse().unwrap();
            if b.handle_pending_inbound_connection(ConnectionId::new_unchecked(i as usize), &local, &remote).is_ok() {
                held += 1;
            }
        }
        assert_eq!(held, 2 * SITE_SHARE, "64 /64s of one /48 hold the site's share, not 64 addresses' worth");
        let other: Multiaddr = "/ip6/2001:db8:8::1/tcp/5000".parse().unwrap();
        assert!(b.handle_pending_inbound_connection(ConnectionId::new_unchecked(100), &local, &other).is_ok(), "another site is unaffected");
        // Forged-source QUIC: never counted while pending, however many.
        let victim: Multiaddr = "/ip4/198.51.100.9/udp/4001/quic-v1".parse().unwrap();
        for i in 0..20 {
            assert!(b.handle_pending_inbound_connection(ConnectionId::new_unchecked(200 + i), &local, &victim).is_ok());
        }
        assert!(!b.pending_per_net.contains_key(&Net::V4("198.51.100.9".parse().unwrap())));
        let tcp: Multiaddr = "/ip4/198.51.100.9/tcp/4001".parse().unwrap();
        assert!(b.handle_pending_inbound_connection(ConnectionId::new_unchecked(300), &local, &tcp).is_ok(), "the victim can still connect");
    }

    #[derive(NetworkBehaviour)]
    #[behaviour(prelude = "libp2p::swarm::derive_prelude")]
    struct Limited {
        ip: Behaviour,
        keep: libp2p::swarm::dummy::Behaviour,
    }

    fn node(config: IpLimitsConfig) -> Swarm<Limited> {
        let key = libp2p::identity::Keypair::generate_ed25519();
        let transport = crate::transport::build_tcp_transport(&key).unwrap();
        let cfg = libp2p::swarm::Config::with_tokio_executor().with_idle_connection_timeout(Duration::from_secs(60));
        Swarm::new(transport, Limited { ip: Behaviour::new(config), keep: libp2p::swarm::dummy::Behaviour }, PeerId::from(key.public()), cfg)
    }

    #[tokio::test]
    async fn one_address_cannot_make_us_hold_more_than_its_share() {
        // Loopback counted here, so the test's connections (all from 127.0.0.1) are one address.
        let config = IpLimitsConfig { max_pending_per_ip: 64, max_established_per_ip: 6, max_established_per_v6: 6, exempt_loopback: false };
        let mut a = node(config);
        a.listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap()).unwrap();
        let addr = loop {
            if let SwarmEvent::NewListenAddr { address, .. } = a.select_next_some().await {
                break address;
            }
        };
        // Ten dialers, fresh identities each (as an attacker would use).
        let mut dialers: Vec<Swarm<Limited>> = (0..10).map(|_| node(IpLimitsConfig::PEER)).collect();
        for d in dialers.iter_mut() {
            d.dial(DialOpts::peer_id(*a.local_peer_id()).addresses(vec![addr.clone()]).condition(PeerCondition::Always).build()).unwrap();
        }
        let deadline = tokio::time::sleep(Duration::from_secs(5));
        tokio::pin!(deadline);
        loop {
            let mut any = futures::future::select_all(dialers.iter_mut().map(|d| Box::pin(d.select_next_some())));
            tokio::select! {
                _ = a.select_next_some() => {}
                _ = &mut any => {}
                _ = &mut deadline => break,
            }
        }
        assert_eq!(a.network_info().connection_counters().num_established(), 6, "ten identities, one address: six held");
        // Another address is unaffected: the limit is per address, not in all.
        assert!(a.behaviour().ip.established_per_net.len() == 1);
    }

    /// Second review 2026-10-19: more new QUIC senders at once than the listener takes unproven are
    /// asked to prove their address (a Retry), and still connect.
    #[tokio::test]
    async fn a_burst_of_quic_dials_all_connect_through_the_address_check() {
        let quic_node = || {
            let key = libp2p::identity::Keypair::generate_ed25519();
            let transport = crate::transport::build_quic_transport(&key, None).unwrap();
            let cfg = libp2p::swarm::Config::with_tokio_executor().with_idle_connection_timeout(Duration::from_secs(60));
            Swarm::new(transport, Limited { ip: Behaviour::new(IpLimitsConfig::PEER), keep: libp2p::swarm::dummy::Behaviour }, PeerId::from(key.public()), cfg)
        };
        let mut a = quic_node();
        a.listen_on("/ip4/127.0.0.1/udp/0/quic-v1".parse().unwrap()).unwrap();
        let addr = loop {
            if let SwarmEvent::NewListenAddr { address, .. } = a.select_next_some().await {
                break address;
            }
        };
        let mut dialers: Vec<Swarm<Limited>> = (0..40).map(|_| quic_node()).collect();
        for d in dialers.iter_mut() {
            d.dial(DialOpts::peer_id(*a.local_peer_id()).addresses(vec![addr.clone()]).build()).unwrap();
        }
        let deadline = tokio::time::sleep(Duration::from_secs(15));
        tokio::pin!(deadline);
        while a.network_info().connection_counters().num_established() < 40 {
            let mut any = futures::future::select_all(dialers.iter_mut().map(|d| Box::pin(d.select_next_some())));
            tokio::select! {
                _ = a.select_next_some() => {}
                _ = &mut any => {}
                _ = &mut deadline => break,
            }
        }
        assert_eq!(a.network_info().connection_counters().num_established(), 40);
    }

    #[tokio::test]
    async fn silent_sockets_from_one_address_leave_room_for_others() {
        let config = IpLimitsConfig { max_pending_per_ip: 3, max_established_per_ip: 32, max_established_per_v6: 32, exempt_loopback: false };
        let mut a = node(config);
        a.listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap()).unwrap();
        let addr = loop {
            if let SwarmEvent::NewListenAddr { address, .. } = a.select_next_some().await {
                break address;
            }
        };
        let port = addr.iter().find_map(|p| if let Protocol::Tcp(p) = p { Some(p) } else { None }).unwrap();
        let mut held = Vec::new();
        for _ in 0..10 {
            held.push(tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap());
        }
        let settle = tokio::time::sleep(Duration::from_millis(300));
        tokio::pin!(settle);
        loop {
            tokio::select! {
                _ = a.select_next_some() => {}
                _ = &mut settle => break,
            }
        }
        assert_eq!(a.behaviour().ip.pending.len(), 3, "only three of ten silent sockets hold a slot");
        // And another address still gets in.
        let other = libp2p::swarm::ConnectionId::new_unchecked(usize::MAX);
        let local: Multiaddr = "/ip4/127.0.0.1/tcp/1".parse().unwrap();
        let elsewhere: Multiaddr = "/ip4/127.0.0.2/tcp/1".parse().unwrap();
        assert!(a.behaviour_mut().ip.handle_pending_inbound_connection(other, &local, &elsewhere).is_ok());
    }

    /// A peer that refused us gets no direct dial for a while, from anything; a dial through a relay
    /// circuit still goes, and other peers are dialled as ever.
    #[test]
    fn a_peer_that_refused_us_is_dialled_only_through_relays_for_a_while() {
        let m = |s: &str| -> Multiaddr { s.parse().unwrap() };
        let mut b = Behaviour::new(IpLimitsConfig::PEER);
        let full = PeerId::random();
        let direct = m("/ip4/203.0.113.7/udp/4001/quic-v1");
        let circuit = m("/ip4/198.51.100.1/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb/p2p-circuit");
        let dial = |b: &mut Behaviour, p: PeerId, a: &[Multiaddr]| b.handle_pending_outbound_connection(ConnectionId::new_unchecked(1), Some(p), a, Endpoint::Dialer).is_ok();
        assert!(dial(&mut b, full, &[direct.clone()]));
        let now = std::time::Instant::now();
        b.refused_peers().note(full, false, now);
        assert!(!dial(&mut b, full, &[direct.clone()]), "direct: held back");
        assert!(!dial(&mut b, full, &[]), "addresses from the behaviours (Kademlia): held back");
        assert!(dial(&mut b, full, &[circuit.clone()]), "through a relay: goes");
        assert!(dial(&mut b, PeerId::random(), &[direct.clone()]), "another peer: goes");
        b.refused_peers().note(full, false, now - RefusedPeers::BACKOFF);
        assert!(dial(&mut b, full, &[direct]), "after the back-off: direct again");
        b.refused_peers().prune(now);
        assert_eq!(b.refused_peers().len(), 0);
    }

    /// A refusal over IPv4 (a carrier-NAT address full at the peer) holds back IPv4 dials only: an
    /// IPv6 dial or hole punch to the same peer goes (adversarial review 29 Nov).
    #[test]
    fn a_refusal_holds_back_only_its_own_address_family() {
        let m = |s: &str| -> Multiaddr { s.parse().unwrap() };
        let mut b = Behaviour::new(IpLimitsConfig::PEER);
        let full = PeerId::random();
        let v4 = m("/ip4/203.0.113.7/udp/4001/quic-v1");
        let v6 = m("/ip6/2001:db8::7/udp/4001/quic-v1");
        let dial = |b: &mut Behaviour, a: &[Multiaddr]| b.handle_pending_outbound_connection(ConnectionId::new_unchecked(1), Some(full), a, Endpoint::Dialer).is_ok();
        let now = std::time::Instant::now();
        b.refused_peers().note(full, false, now);
        assert!(!dial(&mut b, &[v4.clone()]), "IPv4: held back");
        assert!(dial(&mut b, &[v6.clone()]), "IPv6: goes");
        assert!(dial(&mut b, &[v4.clone(), v6.clone()]), "both: goes, for the IPv6 one");
        assert!(!dial(&mut b, &[]), "no address of its own: the family isn't known, held back");
        assert!(b.refused_peers().active(&full, now) && !b.refused_peers().active_over(&full, true, now));
        b.refused_peers().note(full, true, now);
        assert!(!dial(&mut b, &[v4, v6]), "both families refused");
        assert_eq!(b.refused_peers().refused_at(&full), Some(now));
    }

    /// While idle, only the dials allowed go out, whatever the address; awake, all do.
    #[test]
    fn an_idle_node_dials_only_what_it_asked_for() {
        let m = |s: &str| -> Multiaddr { s.parse().unwrap() };
        let mut b = Behaviour::new(IpLimitsConfig::PEER);
        let gate = b.idle_gate();
        let public = vec![m("/ip4/45.79.190.172/tcp/4001")];
        let dial = |b: &mut Behaviour, id: u64, a: &[Multiaddr]| b.handle_pending_outbound_connection(ConnectionId::new_unchecked(id as usize), Some(PeerId::random()), a, Endpoint::Dialer).is_ok();
        assert!(dial(&mut b, 1, &public), "awake: everything");
        gate.set_idle(true);
        assert!(!dial(&mut b, 2, &public), "idle: an internet dial nobody asked for waits");
        assert!(!dial(&mut b, 3, &[]), "idle: Kademlia's own addresses too");
        assert!(!dial(&mut b, 4, &[m("/ip4/172.31.21.29/tcp/4001")]), "a bootstrap on a private address waits too");
        assert!(!dial(&mut b, 5, &[m("/ip4/127.0.0.1/tcp/4001")]), "so does a loopback one: the connection it kept is the way");
        gate.allow(ConnectionId::new_unchecked(6));
        assert!(dial(&mut b, 6, &public), "the pull it asked for");
        assert!(!dial(&mut b, 6, &public), "an allowance is used once");
        gate.allow(ConnectionId::new_unchecked(7));
        gate.set_idle(false);
        assert!(dial(&mut b, 8, &public), "awake again: everything");
        gate.set_idle(true);
        assert!(!dial(&mut b, 7, &public), "waking forgot the old allowance");
        gate.allow(ConnectionId::new_unchecked(9));
        gate.revoke(ConnectionId::new_unchecked(9));
        assert_eq!(gate.allowances(), 0, "an allowance a dial didn't use is taken back");
        assert!(!dial(&mut b, 9, &public));
    }

    /// An allowance given to a dial that went out while the node was awake is used up by it, so
    /// allowances don't pile up while awake (adversarial review 29 Nov).
    #[test]
    fn an_awake_dial_uses_up_its_allowance() {
        let mut b = Behaviour::new(IpLimitsConfig::PEER);
        let gate = b.idle_gate();
        let public: Vec<Multiaddr> = vec!["/ip4/45.79.190.172/tcp/4001".parse().unwrap()];
        gate.allow(ConnectionId::new_unchecked(11));
        assert!(b.handle_pending_outbound_connection(ConnectionId::new_unchecked(11), Some(PeerId::random()), &public, Endpoint::Dialer).is_ok());
        assert_eq!(gate.allowances(), 0, "used by the dial it was for");
    }
}
