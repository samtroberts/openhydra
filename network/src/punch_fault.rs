// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The dial-fault test hook (hole-punch plan P3, built with work item C, 20 Dec 2026): every direct
//! dial to a chosen peer fails at once with a chosen error, until a chosen number of punch outcomes
//! with that peer were recorded. It drives the retried punch (C) and the reasons deterministically.
//!
//! Only with the `test-hooks` feature, which only this crate's own tests and a test build of the agent
//! for the loopback rig turn on: never in a release build. Armed through
//! [`crate::handle::NetworkHandle::fail_punch_dials_for_tests`], or, in such a build, by the
//! environment variable [`ENV`] (`<punches>:<refused|timed_out|in_use>`) for every peer this node
//! gets a relayed connection with.

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use libp2p::core::transport::{DialOpts, ListenerId, TransportError, TransportEvent};
use libp2p::core::Transport;
use libp2p::multiaddr::Protocol;
use libp2p::{Multiaddr, PeerId};

use crate::transport::BoxedTransport;

/// The environment variable that arms the hook at start in a `test-hooks` build of the agent.
pub const ENV: &str = "OPENHYDRA_TEST_PUNCH_DIAL_FAULT";

/// The error a failed dial gets (what the transports would report).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultKind {
    Refused,
    TimedOut,
    InUse,
}

impl FaultKind {
    pub fn parse(s: &str) -> Option<FaultKind> {
        match s.trim() {
            "refused" => Some(FaultKind::Refused),
            "timed_out" => Some(FaultKind::TimedOut),
            "in_use" => Some(FaultKind::InUse),
            _ => None,
        }
    }

    fn error(self, addr: &Multiaddr) -> std::io::Error {
        let kind = match self {
            FaultKind::Refused => std::io::ErrorKind::ConnectionRefused,
            FaultKind::TimedOut => std::io::ErrorKind::TimedOut,
            FaultKind::InUse => std::io::ErrorKind::AddrInUse,
        };
        std::io::Error::new(kind, format!("test hook: dial to {addr} failed on purpose ({kind:?})"))
    }
}

/// `<punches>:<kind>`.
pub fn parse_env(v: &str) -> Option<(u32, FaultKind)> {
    let (n, k) = v.split_once(':')?;
    Some((n.trim().parse().ok()?, FaultKind::parse(k)?))
}

#[derive(Default)]
struct Armed {
    /// For every peer a relayed connection comes with (the environment's arming).
    any: Option<(u32, FaultKind)>,
    /// Per peer: punches left, and the error.
    peers: HashMap<PeerId, (u32, FaultKind)>,
    /// Peers the `any` arming was already given to (once per peer).
    adopted: std::collections::HashSet<PeerId>,
}

/// One node's hook.
#[derive(Default)]
pub struct Faults(Mutex<Armed>);

impl Faults {
    fn lock(&self) -> std::sync::MutexGuard<'_, Armed> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Fail direct dials to `peer` (every peer that gets a relayed connection with this node, with
    /// `None`) for its next `punches` punches.
    pub fn arm(&self, peer: Option<PeerId>, punches: u32, kind: FaultKind) {
        let mut a = self.lock();
        match peer {
            Some(p) => {
                if punches == 0 {
                    a.peers.remove(&p);
                } else {
                    a.peers.insert(p, (punches, kind));
                }
            }
            None => a.any = (punches > 0).then_some((punches, kind)),
        }
    }

    /// A relayed connection with `peer` came up: the arming for every peer applies to it (once).
    pub fn relayed_with(&self, peer: PeerId) {
        let mut a = self.lock();
        if let Some(any) = a.any {
            if a.adopted.insert(peer) {
                a.peers.entry(peer).or_insert(any);
            }
        }
    }

    /// A punch with `peer` ended: one fewer to fail.
    pub fn punch_ended(&self, peer: &PeerId) {
        let mut a = self.lock();
        if let Some((n, _)) = a.peers.get_mut(peer) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                a.peers.remove(peer);
            }
        }
    }

    /// The error for a dial to `addr`, if it is to fail.
    fn fault_for(&self, addr: &Multiaddr) -> Option<FaultKind> {
        if addr.iter().any(|p| p == Protocol::P2pCircuit) {
            return None;
        }
        let peer = addr.iter().find_map(|p| match p {
            Protocol::P2p(id) => Some(id),
            _ => None,
        })?;
        self.lock().peers.get(&peer).map(|(_, k)| *k)
    }
}

static REGISTRY: Mutex<Option<HashMap<PeerId, Arc<Faults>>>> = Mutex::new(None);

/// The hook of the node `me` (made at its swarm's build), armed from [`ENV`] if it is set.
pub fn register(me: PeerId) -> Arc<Faults> {
    let f = Arc::new(Faults::default());
    if let Some((n, kind)) = std::env::var(ENV).ok().as_deref().and_then(parse_env) {
        tracing::warn!(punches = n, ?kind, "test hook: direct dials to each relayed peer fail on purpose for its first punches");
        f.arm(None, n, kind);
    }
    REGISTRY.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(me, f.clone());
    f
}

/// The hook of the node `me`.
pub fn registered(me: &PeerId) -> Option<Arc<Faults>> {
    REGISTRY.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(me).cloned()
}

/// Wraps a node's transport: armed dials fail at once.
pub struct FaultTransport {
    inner: BoxedTransport,
    faults: Arc<Faults>,
}

impl FaultTransport {
    pub fn new(inner: BoxedTransport, faults: Arc<Faults>) -> Self {
        Self { inner, faults }
    }
}

impl Transport for FaultTransport {
    type Output = <BoxedTransport as Transport>::Output;
    type Error = <BoxedTransport as Transport>::Error;
    type ListenerUpgrade = <BoxedTransport as Transport>::ListenerUpgrade;
    type Dial = <BoxedTransport as Transport>::Dial;

    fn listen_on(&mut self, id: ListenerId, addr: Multiaddr) -> Result<(), TransportError<Self::Error>> {
        self.inner.listen_on(id, addr)
    }

    fn remove_listener(&mut self, id: ListenerId) -> bool {
        self.inner.remove_listener(id)
    }

    fn dial(&mut self, addr: Multiaddr, opts: DialOpts) -> Result<Self::Dial, TransportError<Self::Error>> {
        if let Some(kind) = self.faults.fault_for(&addr) {
            return Err(TransportError::Other(kind.error(&addr)));
        }
        self.inner.dial(addr, opts)
    }

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<TransportEvent<Self::ListenerUpgrade, Self::Error>> {
        Pin::new(&mut self.inner).poll(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn armed_direct_dials_fail_until_the_punches_ended() {
        let f = Faults::default();
        let peer = PeerId::random();
        let direct: Multiaddr = format!("/ip4/127.0.0.1/tcp/4112/p2p/{peer}").parse().unwrap();
        let relay = PeerId::random();
        let circuit: Multiaddr = format!("/ip4/127.0.0.1/tcp/4001/p2p/{relay}/p2p-circuit/p2p/{peer}").parse().unwrap();
        assert_eq!(f.fault_for(&direct), None);
        f.arm(Some(peer), 2, FaultKind::InUse);
        assert_eq!(f.fault_for(&direct), Some(FaultKind::InUse));
        assert_eq!(f.fault_for(&circuit), None, "never a relayed dial");
        let other: Multiaddr = format!("/ip4/127.0.0.1/tcp/4112/p2p/{}", PeerId::random()).parse().unwrap();
        assert_eq!(f.fault_for(&other), None, "only that peer");
        f.punch_ended(&peer);
        assert!(f.fault_for(&direct).is_some());
        f.punch_ended(&peer);
        assert_eq!(f.fault_for(&direct), None);
        // Armed for every peer: from its relayed connection on, once per peer.
        f.arm(None, 1, FaultKind::Refused);
        assert_eq!(f.fault_for(&direct), None);
        f.relayed_with(peer);
        assert_eq!(f.fault_for(&direct), Some(FaultKind::Refused));
        f.punch_ended(&peer);
        f.relayed_with(peer);
        assert_eq!(f.fault_for(&direct), None, "once per peer");
        let e = FaultKind::TimedOut.error(&direct);
        assert_eq!(e.kind(), std::io::ErrorKind::TimedOut);
        assert_eq!(parse_env("1:refused"), Some((1, FaultKind::Refused)));
        assert_eq!(parse_env("2:in_use"), Some((2, FaultKind::InUse)));
        assert_eq!(parse_env("x:refused"), None);
        assert_eq!(parse_env("1:maybe"), None);
    }
}
