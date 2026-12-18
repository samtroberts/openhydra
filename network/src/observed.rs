// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The address other computers say they see this node at (libp2p identify's *observed* address),
//! kept for one purpose: the desktop app's map places "you" by it when no address is confirmed (a
//! computer behind a home router has none). It is never used or shown as an address of this node:
//! nothing here feeds external addresses, AutoNAT, records, cards or anything sent to a peer.
//!
//! A peer can put anything in its identify message, so one peer's word is not taken: an address is
//! given when a server this node is connected to reports it (a bootstrap it uses, or one of
//! OpenHydra's own while on the public network), else when at least
//! [`OBSERVED_MIN_PEERS`](crate::types::OBSERVED_MIN_PEERS) other computers agree on it.

use std::collections::HashMap;
use std::net::IpAddr;

use libp2p::multiaddr::Protocol;
use libp2p::{Multiaddr, PeerId};

use crate::types::{ObservedAddr, OBSERVED_MIN_PEERS};

/// What each connected peer last said it sees this node at (one entry a peer: its newest identify).
#[derive(Debug, Default)]
pub struct Observations {
    by_peer: HashMap<PeerId, IpAddr>,
}

impl Observations {
    /// A peer's identify said it sees this node at `observed`. A circuit address (it names the
    /// relay, not this node) or a non-global one (loopback, a private network, carrier NAT) is not
    /// kept, and replaces nothing but that peer's own earlier report.
    pub fn note(&mut self, peer: PeerId, observed: &Multiaddr) {
        match observed_ip(observed) {
            Some(ip) => {
                self.by_peer.insert(peer, ip);
            }
            None => {
                self.by_peer.remove(&peer);
            }
        }
    }

    /// The peer is no longer connected: its report goes.
    pub fn forget(&mut self, peer: &PeerId) {
        self.by_peer.remove(peer);
    }

    /// The address to place this node by, from the reports of the peers connected now; `servers`
    /// are the peer ids that count as servers.
    pub fn pick(&self, servers: &[PeerId]) -> Option<ObservedAddr> {
        pick(self.by_peer.iter().map(|(p, ip)| (*ip, servers.contains(p))))
    }

    /// How many peers' reports are kept (tests).
    pub fn len(&self) -> usize {
        self.by_peer.len()
    }

    /// Whether no report is kept.
    pub fn is_empty(&self) -> bool {
        self.by_peer.is_empty()
    }
}

/// The IP of an observed address worth keeping: a direct one (no `/p2p-circuit`), global.
pub fn observed_ip(addr: &Multiaddr) -> Option<IpAddr> {
    if addr.iter().any(|p| matches!(p, Protocol::P2pCircuit)) {
        return None;
    }
    let ip = addr.iter().find_map(|p| match p {
        Protocol::Ip4(ip) => Some(IpAddr::V4(ip)),
        Protocol::Ip6(ip) => Some(IpAddr::V6(ip)),
        _ => None,
    })?;
    (!crate::event_loop::is_non_global_ip(ip)).then_some(ip)
}

/// The rule, over `(ip, reported by a server)` pairs, one a peer: the address most servers report
/// (ties: more peers agreeing, then the lower address, so IPv4 before IPv6); with no server's
/// report, the address most peers agree on if at least [`OBSERVED_MIN_PEERS`] do; else none.
pub fn pick(reports: impl IntoIterator<Item = (IpAddr, bool)>) -> Option<ObservedAddr> {
    let mut votes: HashMap<IpAddr, (u32, u32)> = HashMap::new();
    for (ip, server) in reports {
        let v = votes.entry(ip).or_default();
        if server {
            v.0 += 1;
        } else {
            v.1 += 1;
        }
    }
    let by_servers = votes.iter().filter(|(_, v)| v.0 > 0).max_by(|a, b| (a.1 .0, a.1 .1).cmp(&(b.1 .0, b.1 .1)).then(b.0.cmp(a.0)));
    let chosen = by_servers.or_else(|| {
        votes
            .iter()
            .filter(|(_, v)| v.1 >= OBSERVED_MIN_PEERS)
            .max_by(|a, b| a.1 .1.cmp(&b.1 .1).then(b.0.cmp(a.0)))
    })?;
    Some(ObservedAddr { ip: chosen.0.to_string(), servers: chosen.1 .0, peers: chosen.1 .1 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn one_server_is_enough_and_its_word_wins_over_peers() {
        let got = pick([(ip("49.36.1.2"), true), (ip("5.6.7.8"), false), (ip("5.6.7.8"), false), (ip("5.6.7.8"), false)]).unwrap();
        assert_eq!(got, ObservedAddr { ip: "49.36.1.2".into(), servers: 1, peers: 0 });
    }

    #[test]
    fn one_peers_claim_alone_is_not_used() {
        assert_eq!(pick([(ip("5.6.7.8"), false)]), None);
        // Two peers saying different things: neither is agreed on.
        assert_eq!(pick([(ip("5.6.7.8"), false), (ip("9.9.9.9"), false)]), None);
        assert_eq!(pick([]), None);
    }

    #[test]
    fn two_peers_agreeing_are_used_when_no_server_says() {
        let got = pick([(ip("5.6.7.8"), false), (ip("5.6.7.8"), false), (ip("9.9.9.9"), false)]).unwrap();
        assert_eq!(got, ObservedAddr { ip: "5.6.7.8".into(), servers: 0, peers: 2 });
    }

    #[test]
    fn servers_that_disagree_go_by_the_most_then_ipv4() {
        let got = pick([(ip("2a01::1"), true), (ip("49.36.1.2"), true), (ip("2a01::1"), true)]).unwrap();
        assert_eq!(got.ip, "2a01::1", "two servers against one");
        let tie = pick([(ip("2a01::1"), true), (ip("49.36.1.2"), true)]).unwrap();
        assert_eq!(tie.ip, "49.36.1.2", "a tie goes to the lower address, IPv4 first");
        let agreed = pick([(ip("2a01::1"), true), (ip("49.36.1.2"), true), (ip("49.36.1.2"), false)]).unwrap();
        assert_eq!(agreed, ObservedAddr { ip: "49.36.1.2".into(), servers: 1, peers: 1 }, "peers agreeing break a tie between servers");
    }

    #[test]
    fn circuits_and_non_global_addresses_are_never_kept() {
        let relay = "12D3KooWHNQ9nMedT3ZaMjj4xX7Mf4dxmTZ3cAX3tnJfyERV9Bua";
        for a in [
            format!("/ip4/85.209.48.209/tcp/4001/p2p/{relay}/p2p-circuit"),
            "/ip4/192.168.1.20/udp/4111/quic-v1".into(),
            "/ip4/127.0.0.1/tcp/4111".into(),
            "/ip4/100.64.3.4/tcp/4111".into(),
            "/ip6/fe80::1/udp/4111/quic-v1".into(),
            "/ip6/fd00::1/udp/4111/quic-v1".into(),
            "/dns4/example.org/tcp/4001".into(),
        ] {
            assert_eq!(observed_ip(&a.parse().unwrap()), None, "{a}");
        }
        assert_eq!(observed_ip(&"/ip4/49.36.1.2/udp/50123/quic-v1".parse().unwrap()), Some(ip("49.36.1.2")));
        assert_eq!(observed_ip(&"/ip6/2a01:4f8::7/tcp/4111".parse().unwrap()), Some(ip("2a01:4f8::7")));
    }

    #[test]
    fn a_peer_counts_once_and_leaves_with_its_connection() {
        let (server, a, b) = (PeerId::random(), PeerId::random(), PeerId::random());
        let mut o = Observations::default();
        let at = |s: &str| -> Multiaddr { s.parse().unwrap() };
        // The same peer saying it three times is still one peer.
        for _ in 0..3 {
            o.note(a, &at("/ip4/5.6.7.8/tcp/1"));
        }
        assert_eq!(o.pick(&[server]), None, "one peer, however often");
        o.note(b, &at("/ip4/5.6.7.8/tcp/2"));
        assert_eq!(o.pick(&[server]).map(|x| x.peers), Some(2));
        o.note(server, &at("/ip4/49.36.1.2/tcp/3"));
        assert_eq!(o.pick(&[server]).map(|x| x.ip), Some("49.36.1.2".into()), "the server's report wins");
        o.forget(&server);
        assert_eq!(o.pick(&[server]).map(|x| x.ip), Some("5.6.7.8".into()));
        // A later report through a circuit replaces the peer's earlier one with nothing.
        o.note(b, &at(&format!("/ip4/85.209.48.209/tcp/4001/p2p/{server}/p2p-circuit")));
        assert_eq!(o.pick(&[server]), None);
        assert_eq!(o.len(), 1);
    }
}
