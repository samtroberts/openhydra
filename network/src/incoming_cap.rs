// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! A bootstrap's caps on incoming connections in all (2 Dec 2026), with its peer bootstraps exempt.
//!
//! libp2p's `connection_limits` caps incoming connections (established, and handshakes in progress)
//! but can't exempt anyone, so a bootstrap at its cap refused the other bootstraps too, and gossip,
//! registry sharing and "provider gone" checks between them then rode only on each side's own
//! outgoing dial (review, 1 Dec). This takes over those two caps: a configured peer bootstrap is
//! never refused by them, nor counted: by its peer id once the connection is established, by its IP
//! address while the handshake is under way (no peer id yet). The per-IP caps (`ip_limits`) and the
//! per-peer cap (`connection_limits`) are unchanged.

use std::collections::{HashMap, HashSet};
use std::net::IpAddr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use libp2p::core::transport::PortUse;
use libp2p::core::Endpoint;
use libp2p::swarm::{dummy, ConnectionClosed, ConnectionDenied, ConnectionId, FromSwarm, ListenFailure, NetworkBehaviour, THandler, THandlerInEvent, THandlerOutEvent, ToSwarm};
use libp2p::{Multiaddr, PeerId};

/// A connection refused by a cap in all.
#[derive(Debug)]
pub struct AtCapacity {
    pub pending: bool,
    pub limit: u32,
}

impl std::fmt::Display for AtCapacity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let what = if self.pending { "handshakes in progress" } else { "incoming connections" };
        write!(f, "at its limit of {} {what}", self.limit)
    }
}

impl std::error::Error for AtCapacity {}

/// The counts and the exemptions, apart from libp2p (unit-tested on their own).
#[derive(Debug, Default)]
pub struct Counts {
    pending: HashSet<ConnectionId>,
    established: HashSet<ConnectionId>,
    exempt_peers: HashSet<PeerId>,
    exempt_ips: HashSet<IpAddr>,
}

impl Counts {
    pub fn new(exempt_peers: HashSet<PeerId>, exempt_ips: HashSet<IpAddr>) -> Self {
        Self { exempt_peers, exempt_ips, ..Default::default() }
    }

    /// A handshake from `remote` begins: refused at `limit` in progress, unless from an exempt IP.
    pub fn pending(&mut self, id: ConnectionId, remote: &Multiaddr, limit: u32) -> Result<(), AtCapacity> {
        if ip_of(remote).is_some_and(|ip| self.exempt_ips.contains(&ip)) {
            return Ok(());
        }
        if self.pending.len() as u32 >= limit {
            return Err(AtCapacity { pending: true, limit });
        }
        self.pending.insert(id);
        Ok(())
    }

    /// A handshake ended with `peer` established: refused at `limit` established, unless exempt.
    pub fn established(&mut self, id: ConnectionId, peer: &PeerId, limit: u32) -> Result<(), AtCapacity> {
        self.pending.remove(&id);
        if self.exempt_peers.contains(peer) {
            return Ok(());
        }
        if self.established.len() as u32 >= limit {
            return Err(AtCapacity { pending: false, limit });
        }
        Ok(())
    }

    /// Every behaviour accepted it: counted (not an exempt peer's).
    pub fn counted(&mut self, id: ConnectionId, peer: &PeerId) {
        if !self.exempt_peers.contains(peer) {
            self.established.insert(id);
        }
    }

    pub fn ended(&mut self, id: ConnectionId) {
        self.pending.remove(&id);
        self.established.remove(&id);
    }

    pub fn len(&self) -> (usize, usize) {
        (self.pending.len(), self.established.len())
    }
}

fn ip_of(addr: &Multiaddr) -> Option<IpAddr> {
    addr.iter().find_map(|p| match p {
        libp2p::multiaddr::Protocol::Ip4(ip) => Some(IpAddr::V4(ip)),
        libp2p::multiaddr::Protocol::Ip6(ip) => Some(IpAddr::V6(ip)),
        _ => None,
    })
}

/// The IP addresses in `addrs` (a DNS name has none: such a bootstrap is exempt once established).
pub fn ips_of(addrs: &[Multiaddr]) -> HashSet<IpAddr> {
    addrs.iter().filter_map(ip_of).collect()
}

/// The behaviour. The handshake cap can be changed while running (`pending_limit`): the shedder
/// lowers it over its soft limit.
pub struct Behaviour {
    counts: Counts,
    max_established: u32,
    pending_limit: Arc<AtomicU32>,
    incoming: HashMap<ConnectionId, ()>,
}

impl Behaviour {
    pub fn new(max_established: u32, max_pending: u32, exempt_peers: HashSet<PeerId>, exempt_ips: HashSet<IpAddr>) -> Self {
        Self {
            counts: Counts::new(exempt_peers, exempt_ips),
            max_established,
            pending_limit: Arc::new(AtomicU32::new(max_pending)),
            incoming: HashMap::new(),
        }
    }

    /// The handshake cap, to change while running.
    pub fn pending_limit(&self) -> Arc<AtomicU32> {
        self.pending_limit.clone()
    }

    /// (handshakes in progress, established) counted now.
    pub fn counts(&self) -> (usize, usize) {
        self.counts.len()
    }
}

impl NetworkBehaviour for Behaviour {
    type ConnectionHandler = dummy::ConnectionHandler;
    type ToSwarm = std::convert::Infallible;

    fn handle_pending_inbound_connection(&mut self, id: ConnectionId, _local: &Multiaddr, remote: &Multiaddr) -> Result<(), ConnectionDenied> {
        self.counts.pending(id, remote, self.pending_limit.load(Ordering::Relaxed)).map_err(ConnectionDenied::new)
    }

    fn handle_established_inbound_connection(
        &mut self,
        id: ConnectionId,
        peer: PeerId,
        _local: &Multiaddr,
        _remote: &Multiaddr,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        self.counts.established(id, &peer, self.max_established).map_err(ConnectionDenied::new)?;
        self.incoming.insert(id, ());
        Ok(dummy::ConnectionHandler)
    }

    fn handle_established_outbound_connection(
        &mut self,
        _id: ConnectionId,
        _peer: PeerId,
        _addr: &Multiaddr,
        _role: Endpoint,
        _port_use: PortUse,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        Ok(dummy::ConnectionHandler)
    }

    fn on_swarm_event(&mut self, event: FromSwarm) {
        match event {
            FromSwarm::ConnectionEstablished(e) => {
                if self.incoming.remove(&e.connection_id).is_some() {
                    self.counts.counted(e.connection_id, &e.peer_id);
                }
            }
            FromSwarm::ConnectionClosed(ConnectionClosed { connection_id, .. }) => self.counts.ended(connection_id),
            FromSwarm::ListenFailure(ListenFailure { connection_id, .. }) => {
                self.incoming.remove(&connection_id);
                self.counts.ended(connection_id);
            }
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

    fn cid(n: usize) -> ConnectionId {
        ConnectionId::new_unchecked(n)
    }

    #[test]
    fn a_peer_bootstrap_gets_in_when_the_bootstrap_is_full() {
        let peer_bootstrap = PeerId::random();
        let ip: IpAddr = "198.51.100.9".parse().unwrap();
        let mut c = Counts::new([peer_bootstrap].into_iter().collect(), [ip].into_iter().collect());
        let user: Multiaddr = "/ip4/203.0.113.1/tcp/5000".parse().unwrap();
        let from_peer: Multiaddr = "/ip4/198.51.100.9/tcp/4001".parse().unwrap();
        // Full: one established, one handshake in progress.
        assert!(c.pending(cid(1), &user, 1).is_ok());
        assert!(c.established(cid(1), &PeerId::random(), 1).is_ok());
        c.counted(cid(1), &PeerId::random());
        assert!(c.pending(cid(2), &user, 1).is_ok());
        assert!(c.pending(cid(3), &user, 1).is_err(), "a second handshake: refused");
        assert!(c.established(cid(2), &PeerId::random(), 1).is_err(), "a second user: refused");
        // The peer bootstrap, from its address: handshake and connection both let in, not counted.
        assert!(c.pending(cid(4), &from_peer, 1).is_ok());
        assert!(c.established(cid(4), &peer_bootstrap, 1).is_ok());
        c.counted(cid(4), &peer_bootstrap);
        assert_eq!(c.len(), (0, 1));
        // From an address not on the list (it moved, a DNS name), its handshake waits like anyone's,
        // but once established it is let in.
        assert!(c.pending(cid(5), &user, 1).is_ok());
        assert!(c.established(cid(5), &peer_bootstrap, 1).is_ok());
    }

    #[test]
    fn closed_and_failed_connections_free_their_place() {
        let mut c = Counts::default();
        let a: Multiaddr = "/ip4/203.0.113.1/tcp/5000".parse().unwrap();
        assert!(c.pending(cid(1), &a, 1).is_ok());
        c.ended(cid(1)); // the handshake failed
        assert!(c.pending(cid(2), &a, 1).is_ok());
        assert!(c.established(cid(2), &PeerId::random(), 1).is_ok());
        c.counted(cid(2), &PeerId::random());
        assert!(c.established(cid(3), &PeerId::random(), 1).is_err());
        c.ended(cid(2));
        assert!(c.established(cid(3), &PeerId::random(), 1).is_ok());
    }
}
