//! A private deployment's fence (second review 2026-10-19, after M1): with OpenHydra's public network
//! off (`--public-relays off`), the node never connects to OpenHydra's own bootstraps and relays, by
//! peer id or by address, however it hears of them. Dropping them from the configured bootstraps isn't
//! enough: a peer that is also on the public network can name them (its relayed listen address in
//! identify, the peers a DHT lookup returns, the routing cache), and a stale entry can carry another
//! peer id at the same address. Two parts:
//! * [`FenceTransport`] refuses to dial an address that names one of them (its IP, a `*.openhydra.co`
//!   name, or its peer id, a relay hop included), before any packet leaves;
//! * [`Behaviour`] refuses a connection to or from their peer ids, whatever the address.
//!
//! The same behaviour enforces an optional **peer allowlist** ([`set_allowed_peers`], the agent's
//! `--allow-peers-file`): when one is set, a connection with any peer not on it is refused, on every
//! transport (TCP, QUIC, a relay circuit), so outsiders can't join a private deployment's network even
//! if they know its addresses.

use std::collections::HashSet;
use std::net::IpAddr;
use std::pin::Pin;
use std::task::{Context, Poll};

use libp2p::core::transport::{DialOpts, ListenerId, PortUse, TransportError, TransportEvent};
use libp2p::core::{Endpoint, Transport};
use libp2p::multiaddr::Protocol;
use libp2p::swarm::{
    dummy, ConnectionDenied, ConnectionId, FromSwarm, NetworkBehaviour, THandler, THandlerInEvent, THandlerOutEvent,
    ToSwarm,
};
use libp2p::{Multiaddr, PeerId};

use crate::transport::BoxedTransport;

/// What the fence keeps out.
#[derive(Debug, Clone, Default)]
pub struct Fenced {
    ips: HashSet<IpAddr>,
    peers: HashSet<PeerId>,
}

impl Fenced {
    /// OpenHydra's own bootstraps and relays.
    /// With a list known only to keep away from ([`crate::bootstrap_list::set_fence_only`]): its
    /// bootstraps too.
    pub fn openhydra() -> Self {
        Self::of(crate::relay::openhydra_bootstrap_ips(), crate::relay::openhydra_bootstrap_peer_ids_to_avoid())
    }

    /// These IP addresses and peer ids (tests give their own).
    pub(crate) fn of(ips: Vec<IpAddr>, peers: Vec<PeerId>) -> Self {
        Self { ips: ips.into_iter().collect(), peers: peers.into_iter().collect() }
    }

    /// Whether `peer` is one of them.
    pub fn peer(&self, peer: &PeerId) -> bool {
        self.peers.contains(peer)
    }

    /// Whether `addr` names one of them anywhere: an IP, an `openhydra.co` name, a peer id (a relay
    /// hop's too).
    pub fn addr(&self, addr: &Multiaddr) -> bool {
        addr.iter().any(|p| match p {
            Protocol::Ip4(ip) => self.ips.contains(&IpAddr::V4(ip)),
            Protocol::Ip6(ip) => self.ips.contains(&IpAddr::V6(ip)),
            Protocol::Dns(n) | Protocol::Dns4(n) | Protocol::Dns6(n) | Protocol::Dnsaddr(n) => {
                let n = n.trim_end_matches('.').to_ascii_lowercase();
                n == "openhydra.co" || n.ends_with(".openhydra.co")
            }
            Protocol::P2p(pid) => self.peers.contains(&pid),
            _ => false,
        })
    }
}

fn refused(addr: &Multiaddr) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::PermissionDenied,
        format!("{addr} is OpenHydra's public network, which this private deployment doesn't use"),
    )
}

/// Wraps a node's transport: dials to a fenced address fail at once.
pub struct FenceTransport {
    inner: BoxedTransport,
    fenced: Fenced,
}

impl FenceTransport {
    pub fn new(inner: BoxedTransport, fenced: Fenced) -> Self {
        Self { inner, fenced }
    }
}

impl Transport for FenceTransport {
    type Output = <BoxedTransport as Transport>::Output;
    type Error = <BoxedTransport as Transport>::Error;
    type ListenerUpgrade = <BoxedTransport as Transport>::ListenerUpgrade;
    type Dial = <BoxedTransport as Transport>::Dial;

    fn listen_on(&mut self, id: ListenerId, addr: Multiaddr) -> Result<(), TransportError<Self::Error>> {
        // Listening through one of OpenHydra's relays is a dial to it.
        if self.fenced.addr(&addr) {
            return Err(TransportError::Other(refused(&addr)));
        }
        self.inner.listen_on(id, addr)
    }

    fn remove_listener(&mut self, id: ListenerId) -> bool {
        self.inner.remove_listener(id)
    }

    fn dial(&mut self, addr: Multiaddr, opts: DialOpts) -> Result<Self::Dial, TransportError<Self::Error>> {
        if self.fenced.addr(&addr) {
            return Err(TransportError::Other(refused(&addr)));
        }
        self.inner.dial(addr, opts)
    }

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<TransportEvent<Self::ListenerUpgrade, Self::Error>> {
        Pin::new(&mut self.inner).poll(cx)
    }
}

fn no_hop(addr: &Multiaddr) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::PermissionDenied,
        format!("{addr} goes through one of OpenHydra's relays, which this node doesn't use (--no-openhydra-relays)"),
    )
}

/// Wraps a node's transport for `--no-openhydra-relays` ([`crate::relay::disable_openhydra_relays`]):
/// a reservation on (a listen through) or a dial through one of OpenHydra's relays fails at once,
/// before any packet leaves. Direct dials to them (as bootstraps) go through unchanged.
pub struct NoOpenHydraHopTransport {
    inner: BoxedTransport,
    relays: Box<dyn Fn() -> Vec<PeerId> + Send + Sync>,
}

impl NoOpenHydraHopTransport {
    /// OpenHydra's relays as the node knows them at each dial ([`crate::relay::bootstrap_relay_peer_ids`]:
    /// the built-in ones and the signed list's).
    pub fn new(inner: BoxedTransport) -> Self {
        Self::with_relays(inner, Box::new(crate::relay::bootstrap_relay_peer_ids))
    }

    /// With its own list of relays to avoid (tests).
    pub(crate) fn with_relays(inner: BoxedTransport, relays: Box<dyn Fn() -> Vec<PeerId> + Send + Sync>) -> Self {
        Self { inner, relays }
    }
}

impl Transport for NoOpenHydraHopTransport {
    type Output = <BoxedTransport as Transport>::Output;
    type Error = <BoxedTransport as Transport>::Error;
    type ListenerUpgrade = <BoxedTransport as Transport>::ListenerUpgrade;
    type Dial = <BoxedTransport as Transport>::Dial;

    fn listen_on(&mut self, id: ListenerId, addr: Multiaddr) -> Result<(), TransportError<Self::Error>> {
        if crate::relay::relay_hop_in(&addr, &(self.relays)()) {
            return Err(TransportError::Other(no_hop(&addr)));
        }
        self.inner.listen_on(id, addr)
    }

    fn remove_listener(&mut self, id: ListenerId) -> bool {
        self.inner.remove_listener(id)
    }

    fn dial(&mut self, addr: Multiaddr, opts: DialOpts) -> Result<Self::Dial, TransportError<Self::Error>> {
        if crate::relay::relay_hop_in(&addr, &(self.relays)()) {
            return Err(TransportError::Other(no_hop(&addr)));
        }
        self.inner.dial(addr, opts)
    }

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<TransportEvent<Self::ListenerUpgrade, Self::Error>> {
        Pin::new(&mut self.inner).poll(cx)
    }
}

/// The process-wide peer allowlist ([`set_allowed_peers`]); unset = every peer may connect.
static ALLOWED_PEERS: std::sync::OnceLock<HashSet<PeerId>> = std::sync::OnceLock::new();

/// Allow connections with `peers` only, for every node this process starts afterwards. Set once,
/// before the first node starts (like `node::disable_mdns`); a second call is an error, and so is a
/// call after a swarm was built ([`crate::transport::freeze_network_settings`]): that swarm decided
/// whether to run QUIC without it.
pub fn set_allowed_peers(peers: HashSet<PeerId>) -> Result<(), String> {
    crate::transport::refuse_if_frozen("the peer allowlist")?;
    ALLOWED_PEERS.set(peers).map_err(|_| "the peer allowlist is already set".to_string())
}

/// The peer allowlist, if one is set.
pub fn allowed_peers() -> Option<&'static HashSet<PeerId>> {
    ALLOWED_PEERS.get()
}

/// Peers allowed besides the fixed allowlist because the node's swarm credentials name them (the
/// agent's `--allow-swarm-peers`: an owner's approved members, a gateway's card providers). Unlike
/// the fixed list it changes while the node runs: a member approved now gets in, and one revoked or
/// expired is cut off (its open connections closed within one poll of the fence, seconds at most).
/// It counts only while an allowlist is set ([`set_allowed_peers`]); it never turns one on.
static CREDENTIAL_PEERS: std::sync::RwLock<Option<HashSet<PeerId>>> = std::sync::RwLock::new(None);
/// Bumped on every change to [`CREDENTIAL_PEERS`], so each fence re-checks its open connections.
static CREDENTIAL_PEERS_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Peers this node's user has blocked ("Block this computer"): no connection with them is made or
/// taken, on any transport, and open ones are closed within one poll of the fence. It applies with
/// or without an allowlist, and changes while the node runs.
static BLOCKED_PEERS: std::sync::RwLock<Option<HashSet<PeerId>>> = std::sync::RwLock::new(None);
/// Bumped on every change to [`BLOCKED_PEERS`], so each fence re-checks its open connections.
static BLOCKED_PEERS_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Replace the blocked peers.
pub fn set_blocked_peers(peers: HashSet<PeerId>) {
    let mut slot = BLOCKED_PEERS.write().unwrap_or_else(|e| e.into_inner());
    if slot.as_ref() != Some(&peers) {
        *slot = Some(peers);
        BLOCKED_PEERS_GENERATION.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Block `peer` (true if it wasn't blocked already).
pub fn block_peer(peer: PeerId) -> bool {
    let mut slot = BLOCKED_PEERS.write().unwrap_or_else(|e| e.into_inner());
    let added = slot.get_or_insert_with(HashSet::new).insert(peer);
    if added {
        BLOCKED_PEERS_GENERATION.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    added
}

/// Stop blocking `peer` (true if it was blocked).
pub fn unblock_peer(peer: &PeerId) -> bool {
    let mut slot = BLOCKED_PEERS.write().unwrap_or_else(|e| e.into_inner());
    let removed = slot.as_mut().is_some_and(|s| s.remove(peer));
    if removed {
        BLOCKED_PEERS_GENERATION.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    removed
}

/// The blocked peers, as base58 ids, sorted.
pub fn blocked_peers() -> Vec<String> {
    let mut out: Vec<String> = BLOCKED_PEERS.read().unwrap_or_else(|e| e.into_inner()).iter().flatten().map(|p| p.to_base58()).collect();
    out.sort();
    out
}

fn blocked(peer: &PeerId) -> bool {
    BLOCKED_PEERS.read().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| s.contains(peer))
}

/// Whether `peer` (base58) is blocked. A string that isn't a peer id isn't.
pub fn peer_blocked(peer: &str) -> bool {
    peer.parse::<PeerId>().is_ok_and(|p| blocked(&p))
}

/// Replace the peers the node's credentials allow ([`CREDENTIAL_PEERS`]).
pub fn set_credential_peers(peers: HashSet<PeerId>) {
    let mut slot = CREDENTIAL_PEERS.write().unwrap_or_else(|e| e.into_inner());
    if slot.as_ref() != Some(&peers) {
        *slot = Some(peers);
        CREDENTIAL_PEERS_GENERATION.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// [`set_credential_peers`] from base58 peer ids; one that doesn't parse is left out.
pub fn set_credential_peer_ids<'a>(peers: impl IntoIterator<Item = &'a str>) {
    set_credential_peers(peers.into_iter().filter_map(|p| p.parse().ok()).collect());
}

/// Whether `s` is a peer id (base58).
pub fn is_peer_id(s: &str) -> bool {
    s.parse::<PeerId>().is_ok()
}

/// Whether this process's fence would let `peer` (base58) connect: no allowlist, or on the fixed
/// list or the credential-allowed set. A peer id that doesn't parse isn't allowed when there is one.
pub fn peer_allowed(peer: &str) -> bool {
    let Some(fixed) = allowed_peers() else { return true };
    let Ok(p) = peer.parse::<PeerId>() else { return false };
    fixed.contains(&p) || credential_peer(&p)
}

/// Whether the node's credentials allow `peer` ([`set_credential_peers`]).
fn credential_peer(peer: &PeerId) -> bool {
    CREDENTIAL_PEERS.read().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| s.contains(peer))
}

/// Read an allowlist file: one base58 peer id per line; blank lines and `#` comments are ignored.
/// Any line that isn't a peer id is an error, so a typo can't silently shut a peer out.
pub fn parse_allowlist(text: &str) -> Result<HashSet<PeerId>, String> {
    text.lines()
        .map(|l| l.split('#').next().unwrap_or("").trim())
        .filter(|l| !l.is_empty())
        .map(|l| l.parse::<PeerId>().map_err(|e| format!("not a peer id: {l:?} ({e})")))
        .collect()
}

/// The peer id a multiaddr string names (its `/p2p/` part), if any.
pub fn peer_id_in(addr: &str) -> Option<PeerId> {
    addr.parse::<Multiaddr>().ok()?.iter().find_map(|p| match p {
        Protocol::P2p(id) => Some(id),
        _ => None,
    })
}

/// Refused connection with a peer that isn't on the allowlist.
#[derive(Debug)]
pub struct NotAllowed;

impl std::fmt::Display for NotAllowed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("not on this node's peer allowlist")
    }
}

impl std::error::Error for NotAllowed {}

/// Refused connection with a peer this node's user blocked.
#[derive(Debug)]
pub struct Blocked;

impl std::fmt::Display for Blocked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("blocked on this node")
    }
}

impl std::error::Error for Blocked {}

/// Refused connection to or from one of OpenHydra's own peers.
#[derive(Debug)]
pub struct FencedPeer;

impl std::fmt::Display for FencedPeer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OpenHydra's public network, which this private deployment doesn't use")
    }
}

impl std::error::Error for FencedPeer {}

/// The behaviour: refuses connections with fenced peers, and with peers off the allowlist when one is
/// set (neither: refuses nothing).
pub struct Behaviour {
    fenced: Option<Fenced>,
    allowed: Option<HashSet<PeerId>>,
    /// Whether the process's credential-allowed peers ([`set_credential_peers`]) count too.
    credentials: bool,
    /// Open connections, so a peer whose credential lapses can be cut off.
    open: std::collections::HashMap<ConnectionId, PeerId>,
    /// The [`CREDENTIAL_PEERS_GENERATION`] the open connections were last checked against.
    checked_generation: u64,
    /// The [`BLOCKED_PEERS_GENERATION`] they were last checked against.
    checked_blocked: u64,
    /// Connections to close, found by that check.
    to_close: std::collections::VecDeque<(PeerId, ConnectionId)>,
}

impl Behaviour {
    /// The process's allowlist ([`set_allowed_peers`]) applies, and the peers its credentials allow
    /// ([`set_credential_peers`]).
    pub fn new(fenced: Option<Fenced>) -> Self {
        Self { credentials: true, ..Self::with_allowlist(fenced, allowed_peers().cloned()) }
    }

    pub fn with_allowlist(fenced: Option<Fenced>, allowed: Option<HashSet<PeerId>>) -> Self {
        Self {
            fenced,
            allowed,
            credentials: false,
            open: std::collections::HashMap::new(),
            checked_generation: CREDENTIAL_PEERS_GENERATION.load(std::sync::atomic::Ordering::SeqCst),
            checked_blocked: BLOCKED_PEERS_GENERATION.load(std::sync::atomic::Ordering::SeqCst),
            to_close: std::collections::VecDeque::new(),
        }
    }

    fn allows(&self, p: &PeerId) -> bool {
        match &self.allowed {
            None => true,
            Some(a) => a.contains(p) || (self.credentials && credential_peer(p)),
        }
    }

    fn check_peer(&self, peer: Option<PeerId>) -> Result<(), ConnectionDenied> {
        let Some(p) = peer else { return Ok(()) };
        if blocked(&p) {
            return Err(ConnectionDenied::new(Blocked));
        }
        if self.fenced.as_ref().is_some_and(|f| f.peer(&p)) {
            return Err(ConnectionDenied::new(FencedPeer));
        }
        if !self.allows(&p) {
            return Err(ConnectionDenied::new(NotAllowed));
        }
        Ok(())
    }
}

impl NetworkBehaviour for Behaviour {
    type ConnectionHandler = dummy::ConnectionHandler;
    type ToSwarm = std::convert::Infallible;

    fn handle_pending_inbound_connection(
        &mut self,
        _connection_id: ConnectionId,
        _local: &Multiaddr,
        remote: &Multiaddr,
    ) -> Result<(), ConnectionDenied> {
        match &self.fenced {
            Some(f) if f.addr(remote) => Err(ConnectionDenied::new(FencedPeer)),
            _ => Ok(()),
        }
    }

    fn handle_pending_outbound_connection(
        &mut self,
        _connection_id: ConnectionId,
        maybe_peer: Option<PeerId>,
        _addresses: &[Multiaddr],
        _effective_role: Endpoint,
    ) -> Result<Vec<Multiaddr>, ConnectionDenied> {
        self.check_peer(maybe_peer)?;
        Ok(Vec::new())
    }

    fn handle_established_inbound_connection(
        &mut self,
        _connection_id: ConnectionId,
        peer: PeerId,
        _local: &Multiaddr,
        _remote: &Multiaddr,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        self.check_peer(Some(peer))?;
        Ok(dummy::ConnectionHandler)
    }

    fn handle_established_outbound_connection(
        &mut self,
        _connection_id: ConnectionId,
        peer: PeerId,
        _addr: &Multiaddr,
        _role_override: Endpoint,
        _port_use: PortUse,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        self.check_peer(Some(peer))?;
        Ok(dummy::ConnectionHandler)
    }

    fn on_swarm_event(&mut self, event: FromSwarm) {
        match event {
            // Every open connection is kept: a peer may be blocked, or its credential lapse, later.
            FromSwarm::ConnectionEstablished(e) => {
                self.open.insert(e.connection_id, e.peer_id);
            }
            FromSwarm::ConnectionClosed(e) => {
                self.open.remove(&e.connection_id);
            }
            _ => {}
        }
    }

    fn on_connection_handler_event(&mut self, _peer: PeerId, _id: ConnectionId, event: THandlerOutEvent<Self>) {
        match event {}
    }

    fn poll(&mut self, _cx: &mut Context<'_>) -> Poll<ToSwarm<Self::ToSwarm, THandlerInEvent<Self>>> {
        // The credential-allowed peers changed: close every open connection with a peer no longer
        // allowed (a member revoked or expired). The swarm polls its behaviours on every event, and
        // ping runs every few seconds, so this is seen promptly without a waker of its own.
        if self.credentials && self.allowed.is_some() {
            let now = CREDENTIAL_PEERS_GENERATION.load(std::sync::atomic::Ordering::SeqCst);
            if now != self.checked_generation {
                self.checked_generation = now;
                let gone: Vec<(PeerId, ConnectionId)> =
                    self.open.iter().filter(|(_, p)| !self.allows(p)).map(|(c, p)| (*p, *c)).collect();
                self.to_close.extend(gone);
            }
        }
        // The blocklist changed: close every open connection with a peer blocked since.
        let now = BLOCKED_PEERS_GENERATION.load(std::sync::atomic::Ordering::SeqCst);
        if now != self.checked_blocked {
            self.checked_blocked = now;
            let gone: Vec<(PeerId, ConnectionId)> = self.open.iter().filter(|(_, p)| blocked(p)).map(|(c, p)| (*p, *c)).collect();
            self.to_close.extend(gone);
        }
        if let Some((peer_id, connection)) = self.to_close.pop_front() {
            self.open.remove(&connection);
            return Poll::Ready(ToSwarm::CloseConnection {
                peer_id,
                connection: libp2p::swarm::CloseConnection::One(connection),
            });
        }
        Poll::Pending
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bootstrap_us() -> (Multiaddr, PeerId) {
        let a: Multiaddr = crate::relay::BOOTSTRAP_RELAYS[0].parse().unwrap();
        let pid = a.iter().find_map(|p| if let Protocol::P2p(p) = p { Some(p) } else { None }).unwrap();
        (a, pid)
    }

    #[test]
    fn openhydras_own_addresses_are_fenced_however_they_are_named() {
        let f = Fenced::openhydra();
        let (us, pid) = bootstrap_us();
        assert!(f.addr(&us));
        assert!(f.peer(&pid));
        let m = |s: &str| s.parse::<Multiaddr>().unwrap();
        // Its address with another peer id (a stale or rotated entry), and by name.
        assert!(f.addr(&m("/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT")));
        assert!(f.addr(&m("/ip4/45.79.190.172/udp/4001/quic-v1")));
        assert!(f.addr(&m("/dns4/bootstrap-us.openhydra.co/tcp/4001")));
        assert!(f.addr(&m("/dnsaddr/openhydra.co")));
        // A peer that is also on the public network, reached through OpenHydra's relay.
        let circuit = format!("{}/p2p-circuit/p2p/12D3KooWHNQ9nMedT3ZaMjj4xX7Mf4dxmTZ3cAX3tnJfyERV9Bua", us);
        assert!(f.addr(&m(&circuit)));
        // Everything else is untouched.
        assert!(!f.addr(&m("/ip4/192.168.1.20/tcp/4001")));
        assert!(!f.addr(&m("/dns4/relay.example.com/tcp/4001")));
        assert!(!f.addr(&m("/dns4/notopenhydra.co/tcp/4001")));
    }

    /// Review 7 Dec (B2): with a list (the signed one, or one known only to keep away from), its
    /// bootstraps are fenced by peer id and by IP, as `Fenced::openhydra` builds it.
    #[test]
    fn a_lists_bootstraps_are_fenced_too() {
        let extra = PeerId::random();
        let list = crate::bootstrap_list::BootstrapList {
            format: crate::bootstrap_list::FORMAT,
            sequence: 1,
            issued_ms: 1,
            bootstraps: vec![crate::bootstrap_list::Bootstrap {
                peer_id: extra.to_string(),
                addrs: vec![format!("/ip4/1.2.3.4/tcp/4001/p2p/{extra}")],
                region: "eu".into(),
                label: String::new(),
            }],
        };
        let ips = crate::bootstrap_list::list_ips(&list);
        let m = |s: &str| s.parse::<Multiaddr>().unwrap();
        let without = Fenced::of(crate::relay::bootstrap_ips_from(&[None, None]), crate::relay::bootstrap_peer_ids_from(&[None, None]));
        assert!(!without.peer(&extra) && !without.addr(&m("/ip4/1.2.3.4/udp/4001/quic-v1")));
        let with = Fenced::of(crate::relay::bootstrap_ips_from(&[None, Some(&ips)]), crate::relay::bootstrap_peer_ids_from(&[None, Some(&list)]));
        assert!(with.peer(&extra));
        assert!(with.addr(&m("/ip4/1.2.3.4/udp/4001/quic-v1")), "by IP, under any port or transport");
        assert!(with.addr(&m(&format!("/ip4/5.6.7.8/tcp/4001/p2p/{extra}"))), "by peer id, at any address");
        assert!(with.peer(&bootstrap_us().1), "and the built-in ones still");
        // No list set in this process: Fenced::openhydra is the built-in ones.
        let f = Fenced::openhydra();
        assert_eq!((f.ips.len(), f.peers.len()), (without.ips.len(), without.peers.len()));
    }

    #[test]
    fn the_behaviour_refuses_openhydras_peers_only_when_on() {
        let (_, pid) = bootstrap_us();
        let other = PeerId::random();
        let mut on = Behaviour::new(Some(Fenced::openhydra()));
        assert!(on.handle_pending_outbound_connection(ConnectionId::new_unchecked(1), Some(pid), &[], Endpoint::Dialer).is_err());
        assert!(on.handle_pending_outbound_connection(ConnectionId::new_unchecked(2), Some(other), &[], Endpoint::Dialer).is_ok());
        let local: Multiaddr = "/ip4/0.0.0.0/tcp/4001".parse().unwrap();
        let from_bootstrap: Multiaddr = "/ip4/45.79.190.172/tcp/40000".parse().unwrap();
        assert!(on.handle_pending_inbound_connection(ConnectionId::new_unchecked(3), &local, &from_bootstrap).is_err());
        let mut off = Behaviour::new(None);
        assert!(off.handle_pending_outbound_connection(ConnectionId::new_unchecked(4), Some(pid), &[], Endpoint::Dialer).is_ok());
    }

    #[tokio::test]
    async fn the_transport_refuses_to_dial_them_before_sending_anything() {
        let key = libp2p::identity::Keypair::generate_ed25519();
        let mut t = FenceTransport::new(crate::transport::build_tcp_transport(&key).unwrap(), Fenced::openhydra());
        let opts = DialOpts { role: Endpoint::Dialer, port_use: PortUse::New };
        let (us, _) = bootstrap_us();
        match t.dial(us, opts) {
            Err(TransportError::Other(e)) => assert_eq!(e.kind(), std::io::ErrorKind::PermissionDenied),
            other => panic!("dialled OpenHydra's bootstrap: {:?}", other.is_ok()),
        }
        // Anything else goes to the inner transport as before (here: a local port nobody listens on).
        assert!(t.dial("/ip4/127.0.0.1/tcp/9".parse().unwrap(), opts).is_ok());
    }

    #[tokio::test]
    async fn no_openhydra_relays_refuses_their_relay_hop_but_still_dials_them_directly() {
        let key = libp2p::identity::Keypair::generate_ed25519();
        let (_, relay) = bootstrap_us();
        let mut t = NoOpenHydraHopTransport::new(crate::transport::build_tcp_transport(&key).unwrap());
        let opts = DialOpts { role: Endpoint::Dialer, port_use: PortUse::New };
        let m = |s: String| s.parse::<Multiaddr>().unwrap();
        let other = PeerId::random();
        let refused = |r: Result<_, TransportError<std::io::Error>>| matches!(r, Err(TransportError::Other(e)) if e.kind() == std::io::ErrorKind::PermissionDenied);
        // A dial through it, and a reservation on it (a listen through it), fail at once.
        assert!(refused(t.dial(m(format!("/ip4/127.0.0.1/tcp/9/p2p/{relay}/p2p-circuit/p2p/{other}")), opts)));
        let listened = t.listen_on(ListenerId::next(), m(format!("/ip4/127.0.0.1/tcp/9/p2p/{relay}/p2p-circuit")));
        assert!(matches!(listened, Err(TransportError::Other(e)) if e.kind() == std::io::ErrorKind::PermissionDenied));
        // Dialled directly (as a bootstrap: discovery and announcing go through it) it isn't refused.
        assert!(t.dial(m(format!("/ip4/127.0.0.1/tcp/9/p2p/{relay}")), opts).is_ok());
        // Another relay's hop (the user's own bootstrap) isn't either: it goes to the inner transport
        // (plain TCP here, which can't dial a circuit itself and says so, not this refusal).
        assert!(!refused(t.dial(m(format!("/ip4/127.0.0.1/tcp/9/p2p/{other}/p2p-circuit/p2p/{relay}")), opts)));
    }
}

#[cfg(test)]
mod allowlist_tests {
    use super::*;

    #[test]
    fn only_listed_peers_pass_when_an_allowlist_is_set() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let open = Behaviour::with_allowlist(None, None);
        assert!(open.check_peer(Some(b)).is_ok(), "no allowlist: everyone");
        let only_a = Behaviour::with_allowlist(None, Some(HashSet::from([a])));
        assert!(only_a.check_peer(Some(a)).is_ok());
        assert!(only_a.check_peer(Some(b)).is_err());
        assert!(only_a.check_peer(None).is_ok(), "an unknown peer is checked once it is known");
        // The fence still applies to a listed peer.
        let fenced = Fenced { ips: HashSet::new(), peers: HashSet::from([a]) };
        assert!(Behaviour::with_allowlist(Some(fenced), Some(HashSet::from([a]))).check_peer(Some(a)).is_err());
    }

    #[test]
    fn credential_peers_come_and_go_while_the_node_runs() {
        let (listed, member, stranger) = (PeerId::random(), PeerId::random(), PeerId::random());
        let mut fence = Behaviour { credentials: true, ..Behaviour::with_allowlist(None, Some(HashSet::from([listed]))) };
        set_credential_peers(HashSet::from([member]));
        assert!(fence.check_peer(Some(member)).is_ok(), "a member its credentials name gets in");
        assert!(fence.check_peer(Some(listed)).is_ok());
        assert!(fence.check_peer(Some(stranger)).is_err());
        // Credential peers never open a node with no allowlist, nor one built without them.
        assert!(Behaviour::with_allowlist(None, Some(HashSet::new())).check_peer(Some(member)).is_err());
        // Both are connected; the member is revoked: its connection is closed, the listed peer's kept.
        let (cm, cl) = (ConnectionId::new_unchecked(1), ConnectionId::new_unchecked(2));
        fence.open.insert(cm, member);
        fence.open.insert(cl, listed);
        fence.checked_generation = CREDENTIAL_PEERS_GENERATION.load(std::sync::atomic::Ordering::SeqCst);
        set_credential_peers(HashSet::new());
        let waker = std::task::Waker::noop();
        let mut cx = Context::from_waker(waker);
        match fence.poll(&mut cx) {
            Poll::Ready(ToSwarm::CloseConnection { peer_id, connection: libp2p::swarm::CloseConnection::One(c) }) => {
                assert_eq!((peer_id, c), (member, cm));
            }
            _ => panic!("the revoked member's connection wasn't closed"),
        }
        assert!(fence.poll(&mut cx).is_pending(), "nothing else to close");
        assert!(fence.check_peer(Some(member)).is_err(), "and it can't come back");
    }

    /// "Block this computer": refused both ways whatever else is set, its open connections closed,
    /// and let in again once unblocked.
    #[test]
    fn a_blocked_peer_is_refused_and_cut_off_until_unblocked() {
        let (bad, good) = (PeerId::random(), PeerId::random());
        let mut fence = Behaviour::with_allowlist(None, None);
        assert!(fence.check_peer(Some(bad)).is_ok());
        let (cb, cg) = (ConnectionId::new_unchecked(11), ConnectionId::new_unchecked(12));
        fence.open.insert(cb, bad);
        fence.open.insert(cg, good);
        assert!(block_peer(bad));
        assert!(!block_peer(bad), "already blocked");
        assert!(peer_blocked(&bad.to_base58()) && !peer_blocked(&good.to_base58()) && !peer_blocked("not a peer id"));
        assert!(blocked_peers().contains(&bad.to_base58()));
        assert!(fence.check_peer(Some(bad)).is_err(), "no new connection with it, in or out");
        assert!(fence.check_peer(Some(good)).is_ok());
        // On an allowlist too: blocking wins.
        assert!(Behaviour::with_allowlist(None, Some(HashSet::from([bad]))).check_peer(Some(bad)).is_err());
        let waker = std::task::Waker::noop();
        let mut cx = Context::from_waker(waker);
        match fence.poll(&mut cx) {
            Poll::Ready(ToSwarm::CloseConnection { peer_id, connection: libp2p::swarm::CloseConnection::One(c) }) => {
                assert_eq!((peer_id, c), (bad, cb));
            }
            _ => panic!("the blocked peer's open connection wasn't closed"),
        }
        assert!(fence.poll(&mut cx).is_pending(), "the other peer's connection is kept");
        assert!(unblock_peer(&bad));
        assert!(!unblock_peer(&bad));
        assert!(fence.check_peer(Some(bad)).is_ok(), "unblocked: it may connect again");
        assert!(!blocked_peers().contains(&bad.to_base58()));
    }

    #[test]
    fn allowlist_files_are_strict() {
        let a = PeerId::random();
        let text = format!("# the gateway\n{a}  # trailing note\n\n");
        assert_eq!(parse_allowlist(&text).unwrap(), HashSet::from([a]));
        assert!(parse_allowlist("12D3KooWnotapeer").is_err(), "a typo is an error, not a silent omission");
    }
}
