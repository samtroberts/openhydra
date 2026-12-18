//! Addresses we keep for our own dials to a peer (a reconnect after a drop, a dial-back by peer id),
//! and never hand out: they aren't in the routing table, so they never appear in DHT answers, and a
//! private LAN address is fine here.
//!
//! The swarm has no store of its own: `Swarm::add_peer_address` only broadcasts
//! `FromSwarm::NewExternalAddrOfPeer`, and no other behaviour of ours keeps it (identify's cache is
//! off), so addresses passed to it went nowhere (review 2026-10-29). This behaviour is that store.
//! It is filled only by [`Behaviour::insert`], called by the event loop with addresses it has
//! checked. It ignores `NewExternalAddrOfPeer`: Kademlia emits that for addresses from its table, so
//! taking it would let other peers' claims in by a side door.

use std::collections::HashMap;
use std::task::{Context, Poll};
use std::time::Instant;

use libp2p::core::transport::PortUse;
use libp2p::core::Endpoint;
use libp2p::swarm::{
    dummy, ConnectionDenied, ConnectionId, FromSwarm, NetworkBehaviour, THandler, THandlerInEvent, THandlerOutEvent,
    ToSwarm,
};
use libp2p::{Multiaddr, PeerId};

/// Addresses kept per peer, at most; past it, the least recently added goes.
pub const MAX_ADDRS_PER_PEER: usize = 8;
/// Peers kept, at most; past it, the least recently used goes.
pub const MAX_PEERS: usize = 4096;

#[derive(Debug, Default)]
struct Entry {
    addrs: Vec<Multiaddr>,
    used: u64,
}

/// The addresses a provider's signed locator put in the book (and no other source gave), and when
/// that locator's life ends (review 7 Dec, C2: they stayed for good, a newer locator only adding).
#[derive(Debug)]
struct Lent {
    addrs: Vec<Multiaddr>,
    until: Instant,
}

/// The behaviour (see the module docs).
#[derive(Debug, Default)]
pub struct Behaviour {
    peers: HashMap<PeerId, Entry>,
    clock: u64,
    locators: HashMap<PeerId, Lent>,
}

impl Behaviour {
    pub fn new() -> Self {
        Self::default()
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Keep `addr` for dials to `peer`. Returns whether it was new. Learned this way (identify, a
    /// record, mDNS), it stays when a locator that also named it ends.
    pub fn insert(&mut self, peer: PeerId, addr: Multiaddr) -> bool {
        let addr = without_peer_id(addr, &peer);
        if let Some(lent) = self.locators.get_mut(&peer) {
            lent.addrs.retain(|a| *a != addr);
        }
        self.insert_one(peer, addr)
    }

    fn insert_one(&mut self, peer: PeerId, addr: Multiaddr) -> bool {
        let now = self.tick();
        if !self.peers.contains_key(&peer) && self.peers.len() >= MAX_PEERS {
            if let Some(oldest) = self.peers.iter().min_by_key(|(_, e)| e.used).map(|(p, _)| *p) {
                self.peers.remove(&oldest);
                self.locators.remove(&oldest);
            }
        }
        let entry = self.peers.entry(peer).or_default();
        entry.used = now;
        if entry.addrs.contains(&addr) {
            return false;
        }
        if entry.addrs.len() >= MAX_ADDRS_PER_PEER {
            entry.addrs.remove(0);
        }
        entry.addrs.push(addr);
        true
    }

    /// Forget one address of `peer` (the peer goes when it has none left).
    pub fn remove(&mut self, peer: &PeerId, addr: &Multiaddr) {
        let addr = without_peer_id(addr.clone(), peer);
        if let Some(entry) = self.peers.get_mut(peer) {
            entry.addrs.retain(|a| *a != addr);
            if entry.addrs.is_empty() {
                self.peers.remove(peer);
            }
        }
    }

    /// Forget every address of `peer`.
    pub fn remove_peer(&mut self, peer: &PeerId) {
        self.peers.remove(peer);
        self.locators.remove(peer);
    }

    /// Keep `addrs`, from `peer`'s signed locator, for dials to it until `until` (the locator's
    /// end). They replace those its previous locator put in: an address that one named and this one
    /// doesn't goes. An address the book had from elsewhere (identify, mDNS, a record) is not the
    /// locator's: it stays when the locator ends. Returns how many of `addrs` the book holds now.
    pub fn insert_from_locator(&mut self, peer: PeerId, addrs: Vec<Multiaddr>, until: Instant) -> usize {
        let addrs: Vec<Multiaddr> = addrs.into_iter().map(|a| without_peer_id(a, &peer)).collect();
        let before = self.locators.remove(&peer).map(|l| l.addrs).unwrap_or_default();
        for a in before.iter().filter(|a| !addrs.contains(a)) {
            self.remove(&peer, a);
        }
        let mut lent: Vec<Multiaddr> = Vec::new();
        for a in addrs {
            if lent.contains(&a) {
                continue;
            }
            let known = self.addresses(&peer).contains(&a);
            if !known {
                self.insert_one(peer, a.clone());
            }
            if !known || before.contains(&a) {
                lent.push(a);
            }
        }
        let held = self.addresses(&peer).len();
        if !lent.is_empty() {
            self.locators.insert(peer, Lent { addrs: lent, until });
        }
        held
    }

    /// Drop what `peer`'s locator put in the book (it left the swarm, or its locator ended);
    /// addresses learned another way stay.
    pub fn forget_locator(&mut self, peer: &PeerId) {
        if let Some(lent) = self.locators.remove(peer) {
            for a in &lent.addrs {
                self.remove(peer, a);
            }
        }
    }

    /// Drop what each locator that ended by `now` put in the book.
    pub fn expire_locators(&mut self, now: Instant) {
        let ended: Vec<PeerId> = self.locators.iter().filter(|(_, l)| l.until <= now).map(|(p, _)| *p).collect();
        for p in ended {
            self.forget_locator(&p);
        }
    }

    /// The addresses kept for `peer`, oldest first.
    pub fn addresses(&self, peer: &PeerId) -> &[Multiaddr] {
        self.peers.get(peer).map(|e| e.addrs.as_slice()).unwrap_or(&[])
    }

    /// How many peers have addresses kept.
    pub fn len(&self) -> usize {
        self.peers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.peers.is_empty()
    }
}

/// `addr` without a trailing `/p2p/<peer>` (identify gives addresses without it, mDNS and Kademlia
/// with it), so both forms are the same entry.
fn without_peer_id(mut addr: Multiaddr, peer: &PeerId) -> Multiaddr {
    if let Some(libp2p::multiaddr::Protocol::P2p(p)) = addr.iter().last() {
        if p == *peer {
            addr.pop();
        }
    }
    addr
}

impl NetworkBehaviour for Behaviour {
    type ConnectionHandler = dummy::ConnectionHandler;
    type ToSwarm = std::convert::Infallible;

    fn handle_pending_outbound_connection(
        &mut self,
        _connection_id: ConnectionId,
        maybe_peer: Option<PeerId>,
        _addresses: &[Multiaddr],
        _effective_role: Endpoint,
    ) -> Result<Vec<Multiaddr>, ConnectionDenied> {
        let Some(peer) = maybe_peer else { return Ok(Vec::new()) };
        // A locator that ended gives no address to a dial.
        if self.locators.get(&peer).is_some_and(|l| l.until <= Instant::now()) {
            self.forget_locator(&peer);
        }
        let now = self.tick();
        Ok(match self.peers.get_mut(&peer) {
            Some(entry) => {
                entry.used = now;
                entry.addrs.clone()
            }
            None => Vec::new(),
        })
    }

    fn handle_established_inbound_connection(
        &mut self,
        _connection_id: ConnectionId,
        _peer: PeerId,
        _local: &Multiaddr,
        _remote: &Multiaddr,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        Ok(dummy::ConnectionHandler)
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

    // Deliberately ignores `NewExternalAddrOfPeer` (see the module docs).
    fn on_swarm_event(&mut self, _event: FromSwarm) {}

    fn on_connection_handler_event(&mut self, _peer: PeerId, _id: ConnectionId, event: THandlerOutEvent<Self>) {
        match event {}
    }

    fn poll(&mut self, _cx: &mut Context<'_>) -> Poll<ToSwarm<Self::ToSwarm, THandlerInEvent<Self>>> {
        Poll::Pending
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;
    use libp2p::core::transport::{MemoryTransport, Transport};
    use libp2p::core::upgrade::Version;
    use libp2p::swarm::dial_opts::DialOpts;
    use libp2p::swarm::{NewExternalAddrOfPeer, Swarm, SwarmEvent};
    use libp2p::{identity, noise, yamux};
    use std::time::Duration;

    fn addr(n: u16) -> Multiaddr {
        format!("/ip4/192.168.1.{}/tcp/4001", n % 250 + 1).parse().unwrap()
    }

    #[test]
    fn keeps_addresses_and_supplies_them_to_a_dial_by_peer_id() {
        let mut book = Behaviour::new();
        let p = PeerId::random();
        assert!(book.insert(p, addr(1)));
        assert!(!book.insert(p, addr(1)), "a repeat isn't new");
        assert!(book.insert(p, addr(2)));
        let got = book
            .handle_pending_outbound_connection(ConnectionId::new_unchecked(1), Some(p), &[], Endpoint::Dialer)
            .unwrap();
        assert_eq!(got, vec![addr(1), addr(2)]);
        let none = book
            .handle_pending_outbound_connection(ConnectionId::new_unchecked(2), Some(PeerId::random()), &[], Endpoint::Dialer)
            .unwrap();
        assert!(none.is_empty());
    }

    #[test]
    fn per_peer_and_total_caps_hold() {
        let mut book = Behaviour::new();
        let p = PeerId::random();
        for n in 0..(MAX_ADDRS_PER_PEER as u16 + 3) {
            book.insert(p, addr(n));
        }
        assert_eq!(book.addresses(&p).len(), MAX_ADDRS_PER_PEER);
        assert_eq!(book.addresses(&p)[0], addr(3), "the oldest went first");

        let mut book = Behaviour::new();
        let first = PeerId::random();
        book.insert(first, addr(1));
        let second = PeerId::random();
        book.insert(second, addr(1));
        // `first` is used by a dial, so `second` is now the least recently used.
        book.handle_pending_outbound_connection(ConnectionId::new_unchecked(1), Some(first), &[], Endpoint::Dialer)
            .unwrap();
        for _ in 0..(MAX_PEERS - 2) {
            book.insert(PeerId::random(), addr(1));
        }
        assert_eq!(book.len(), MAX_PEERS);
        book.insert(PeerId::random(), addr(1));
        assert_eq!(book.len(), MAX_PEERS);
        assert!(!book.addresses(&first).is_empty(), "the recently used peer stays");
        assert!(book.addresses(&second).is_empty(), "the least recently used peer went");
    }

    #[test]
    fn an_address_with_or_without_the_peer_id_is_one_entry() {
        let mut book = Behaviour::new();
        let p = PeerId::random();
        book.insert(p, addr(1));
        assert!(!book.insert(p, addr(1).with_p2p(p).unwrap()), "same address");
        book.remove(&p, &addr(1).with_p2p(p).unwrap());
        assert!(book.is_empty());
    }

    #[test]
    fn remove_forgets_one_address_then_the_peer() {
        let mut book = Behaviour::new();
        let p = PeerId::random();
        book.insert(p, addr(1));
        book.insert(p, addr(2));
        book.remove(&p, &addr(1));
        assert_eq!(book.addresses(&p), &[addr(2)]);
        book.remove(&p, &addr(2));
        assert!(book.is_empty());
        book.insert(p, addr(3));
        book.remove_peer(&p);
        assert!(book.is_empty());
    }

    #[test]
    fn other_behaviours_peer_address_events_are_ignored() {
        let mut book = Behaviour::new();
        let p = PeerId::random();
        let a = addr(9);
        book.on_swarm_event(FromSwarm::NewExternalAddrOfPeer(NewExternalAddrOfPeer { peer_id: p, addr: &a }));
        assert!(book.addresses(&p).is_empty());
    }

    /// Review 7 Dec (C2): a locator's addresses are the locator's: a newer one replaces them, its
    /// end or its provider leaving drops them, and an address learned another way stays.
    #[test]
    fn a_locators_addresses_go_with_it() {
        let mut book = Behaviour::new();
        let p = PeerId::random();
        let t0 = Instant::now();
        let hour = Duration::from_secs(3600);
        // Learned from identify first: never the locator's.
        book.insert(p, addr(1));
        book.insert_from_locator(p, vec![addr(1), addr(2), addr(3).with_p2p(p).unwrap()], t0 + hour);
        assert_eq!(book.addresses(&p), &[addr(1), addr(2), addr(3)]);
        // A newer locator: what the old one gave and this one doesn't name goes.
        book.insert_from_locator(p, vec![addr(3), addr(4)], t0 + hour * 2);
        assert_eq!(book.addresses(&p), &[addr(1), addr(3), addr(4)]);
        // Learned another way after the locator gave it (identify on a successful dial): it stays.
        book.insert(p, addr(4));
        // The locator ends: its own addresses go.
        book.expire_locators(t0 + hour);
        assert_eq!(book.addresses(&p).len(), 3, "not ended yet");
        book.expire_locators(t0 + hour * 2);
        assert_eq!(book.addresses(&p), &[addr(1), addr(4)]);
        // The provider leaves: its locator's addresses go, the rest stay.
        book.insert_from_locator(p, vec![addr(5)], t0 + hour * 3);
        assert_eq!(book.addresses(&p), &[addr(1), addr(4), addr(5)]);
        book.forget_locator(&p);
        assert_eq!(book.addresses(&p), &[addr(1), addr(4)]);
        // A peer only a locator knew: gone with it, and an ended locator gives a dial nothing.
        let q = PeerId::random();
        book.insert_from_locator(q, vec![addr(7)], Instant::now() - Duration::from_secs(1));
        let got = book.handle_pending_outbound_connection(ConnectionId::new_unchecked(3), Some(q), &[], Endpoint::Dialer).unwrap();
        assert!(got.is_empty() && book.addresses(&q).is_empty());
    }

    fn node() -> Swarm<Behaviour> {
        let key = identity::Keypair::generate_ed25519();
        let transport = MemoryTransport::default()
            .upgrade(Version::V1)
            .authenticate(noise::Config::new(&key).unwrap())
            .multiplex(yamux::Config::default())
            .boxed();
        let cfg = libp2p::swarm::Config::with_tokio_executor().with_idle_connection_timeout(Duration::from_secs(60));
        Swarm::new(transport, Behaviour::new(), PeerId::from(key.public()), cfg)
    }

    #[tokio::test]
    async fn a_dial_by_peer_id_alone_reaches_a_peer_through_its_kept_address() {
        let mut a = node();
        let mut b = node();
        let b_id = *b.local_peer_id();
        b.listen_on("/memory/0".parse().unwrap()).unwrap();
        let b_addr = loop {
            if let SwarmEvent::NewListenAddr { address, .. } = b.select_next_some().await {
                break address;
            }
        };
        a.behaviour_mut().insert(b_id, b_addr);
        // No address in the dial itself: only the book can supply one.
        a.dial(DialOpts::peer_id(b_id).build()).unwrap();
        let connected = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                tokio::select! {
                    e = a.select_next_some() => if let SwarmEvent::ConnectionEstablished { peer_id, .. } = e {
                        if peer_id == b_id { break true; }
                    },
                    _ = b.select_next_some() => {}
                }
            }
        })
        .await
        .unwrap_or(false);
        assert!(connected, "the dial by peer id didn't use the kept address");
    }
}
