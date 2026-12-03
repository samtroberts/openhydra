// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! OpenHydra patch (30 Nov 2026): the pool's established connections, by peer and by connection id.
//!
//! Upstream keeps only a map of peer -> (connection id -> connection), so finding a connection by
//! its id (`Pool::get_established`) scans every peer's map. The swarm does that for every event it
//! hands a connection (`notify_any`, `NotifyHandler::One`, closing one connection), so the cost per
//! event grows with the number of peers and the total with its square: at 2,500 peers it was 46%
//! of a bootstrap's CPU (profile, 30 Nov). This keeps an index from connection id to peer beside
//! the map, so the lookup is two hash lookups.
//!
//! The two maps change only through [`Established::insert`] and [`Established::remove`], which keep
//! them in step; everything else reads, or reaches a connection's value without changing which
//! connections there are. [`Established::check`] verifies the invariant (tests).

use crate::connection::ConnectionId;
use fnv::FnvHashMap;
use libp2p_identity::PeerId;

/// Established connections (values `V`) by peer, with an index from connection id to peer.
///
/// Invariant: `(peer, id)` is in `by_peer` exactly when `peer_of[id] == peer`, and no peer has an
/// empty map (a peer is listed only while it has a connection).
#[derive(Debug)]
pub struct Established<V> {
    by_peer: FnvHashMap<PeerId, FnvHashMap<ConnectionId, V>>,
    peer_of: FnvHashMap<ConnectionId, PeerId>,
}

impl<V> Default for Established<V> {
    fn default() -> Self {
        Self {
            by_peer: Default::default(),
            peer_of: Default::default(),
        }
    }
}

impl<V> Established<V> {
    /// Adds connection `id` of `peer`, returning the value it replaces when `id` was already
    /// there. Connection ids are never reused (`ConnectionId::next`), so an id already listed under
    /// another peer is a bug: a debug build stops on it; a release build moves it, so the index
    /// never holds two peers for one id (that drops the other peer's entry without its close
    /// event, which can't happen while ids aren't reused; adversarial review 30 Nov).
    pub fn insert(&mut self, peer: PeerId, id: ConnectionId, value: V) -> Option<V> {
        let mut replaced = None;
        if let Some(old) = self.peer_of.insert(id, peer) {
            debug_assert_eq!(old, peer, "connection {id:?} already listed under another peer");
            if old != peer {
                replaced = self.take_from(&old, id);
            }
        }
        let now = self.by_peer.entry(peer).or_default().insert(id, value);
        now.or(replaced)
    }

    /// Removes connection `id` of `peer`: its value and the ids of the peer's connections left
    /// (none: the peer is no longer listed). `None` when `peer` has no connection `id`.
    pub fn remove(&mut self, peer: &PeerId, id: ConnectionId) -> Option<(V, Vec<ConnectionId>)> {
        let conns = self.by_peer.get_mut(peer)?;
        let value = conns.remove(&id)?;
        self.peer_of.remove(&id);
        let left: Vec<ConnectionId> = conns.keys().copied().collect();
        if left.is_empty() {
            self.by_peer.remove(peer);
        }
        Some((value, left))
    }

    /// Takes `id` out of `peer`'s map only (the index entry is the caller's business).
    fn take_from(&mut self, peer: &PeerId, id: ConnectionId) -> Option<V> {
        let conns = self.by_peer.get_mut(peer)?;
        let value = conns.remove(&id);
        if conns.is_empty() {
            self.by_peer.remove(peer);
        }
        value
    }

    /// The connection with id `id`, whichever peer it is to: two hash lookups.
    pub fn get_mut(&mut self, id: ConnectionId) -> Option<&mut V> {
        let peer = self.peer_of.get(&id)?;
        self.by_peer.get_mut(peer)?.get_mut(&id)
    }

    /// Connection `id` of `peer`.
    pub fn get_of_peer_mut(&mut self, peer: &PeerId, id: ConnectionId) -> Option<&mut V> {
        self.by_peer.get_mut(peer)?.get_mut(&id)
    }

    /// The peer connection `id` is to.
    pub fn peer_of(&self, id: ConnectionId) -> Option<PeerId> {
        self.peer_of.get(&id).copied()
    }

    /// Whether `peer` has a connection.
    pub fn contains_peer(&self, peer: &PeerId) -> bool {
        self.by_peer.contains_key(peer)
    }

    /// How many peers have a connection.
    pub fn num_peers(&self) -> usize {
        self.by_peer.len()
    }

    /// How many connections there are.
    pub fn num_connections(&self) -> usize {
        self.peer_of.len()
    }

    /// The peers with a connection.
    pub fn peers(&self) -> impl Iterator<Item = &PeerId> {
        self.by_peer.keys()
    }

    /// The ids of `peer`'s connections.
    pub fn ids_of_peer(&self, peer: &PeerId) -> impl Iterator<Item = ConnectionId> + '_ {
        self.by_peer.get(peer).into_iter().flat_map(|c| c.keys().copied())
    }

    /// `peer`'s connections, to act on (not to add or remove: that goes through `insert`/`remove`).
    pub fn values_of_peer_mut(&mut self, peer: &PeerId) -> impl Iterator<Item = &mut V> + '_ {
        self.by_peer.get_mut(peer).into_iter().flat_map(|c| c.values_mut())
    }

    /// Checks the invariant: `Err` says what is out of step.
    pub fn check(&self) -> Result<(), String> {
        let mut listed = 0;
        for (peer, conns) in &self.by_peer {
            if conns.is_empty() {
                return Err(format!("peer {peer} is listed with no connection"));
            }
            for id in conns.keys() {
                listed += 1;
                match self.peer_of.get(id) {
                    Some(p) if p == peer => {}
                    Some(p) => return Err(format!("{id:?} is under {peer} but indexed to {p}")),
                    None => return Err(format!("{id:?} of {peer} is not indexed")),
                }
            }
        }
        if listed != self.peer_of.len() {
            return Err(format!("{} connections listed, {} indexed", listed, self.peer_of.len()));
        }
        Ok(())
    }
}
