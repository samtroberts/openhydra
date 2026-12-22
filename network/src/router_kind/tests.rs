// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Work item E's rules, on a clock the tests move (every method takes the time).

use super::*;

const LP: u16 = 4111;
const S: u64 = 1_000;

fn ip(s: &str) -> IpAddr {
    s.parse().unwrap()
}
fn key(s: &str) -> ObserverKey {
    ObserverKey::Ip(ip(s))
}
fn conn(n: usize) -> ConnectionId {
    ConnectionId::new_unchecked(n)
}
fn ma(s: &str) -> Multiaddr {
    s.parse().unwrap()
}

/// A report by server `obs` (an IP) of `out:port` for transport `t`, on connection `c`, refreshed at `at`.
fn r(c: usize, obs: &str, t: Transport, port: u16, at: u64) -> Report {
    Report { conn: conn(c), observer: key(obs), transport: t, family: Family::V4, local_port: LP, ip: ip("49.36.1.2"), port, at_ms: at, ours: false }
}

const B1: &str = "45.79.190.172";
const B2: &str = "172.105.69.49";
const B3: &str = "172.104.164.98";
const B4: &str = "85.209.48.209";

#[test]
fn one_report_is_no_measurement_two_agreeing_servers_are_one_and_pending() {
    let mut k = RouterKind::new();
    assert_eq!(k.feed(&[r(1, B1, Transport::Tcp, 39293, 0)], 2, 0), None);
    assert!(k.status(0).tcp.unwrap().last.is_none());
    assert_eq!(k.feed(&[r(1, B1, Transport::Tcp, 39293, 0), r(2, B2, Transport::Tcp, 39293, 10)], 2, 10), None, "one measurement acts on nothing");
    let st = k.status(10);
    assert_eq!(st.tcp_mapping, "unknown");
    assert_eq!(st.tcp.as_ref().unwrap().pending, Some(Mapping::SamePort));
    assert_eq!(st.tcp.as_ref().unwrap().last.as_ref().unwrap().servers, 2);
    assert_eq!(k.facts(), Facts::default());
}

#[test]
fn a_second_agreeing_measurement_60_s_later_on_a_newer_report_confirms_and_not_a_ms_sooner() {
    for (gap, confirmed) in [(MIN_GAP_MS - 1, false), (MIN_GAP_MS, true)] {
        let mut k = RouterKind::new();
        k.feed(&[r(1, B1, Transport::Tcp, 7, 0), r(2, B2, Transport::Tcp, 7, 0)], 2, 0);
        // New reports from both servers (new connections), `gap` later.
        let c = k.feed(&[r(5, B1, Transport::Tcp, 7, gap), r(3, B2, Transport::Tcp, 7, gap)], 2, gap);
        assert_eq!(c.is_some(), confirmed, "gap {gap}");
        assert_eq!(k.facts().tcp, if confirmed { Mapping::SamePort } else { Mapping::Unknown }, "gap {gap}");
        if confirmed {
            assert_eq!(c.unwrap().why, "confirmed");
            let st = k.status(gap);
            assert_eq!((st.tcp_mapping.as_str(), st.servers, st.tcp.unwrap().measurements), ("same_port", 2, 2));
        }
    }
}

#[test]
fn the_same_records_read_again_are_not_a_second_measurement() {
    let mut k = RouterKind::new();
    let rs = [r(1, B1, Transport::Tcp, 7, 0), r(2, B2, Transport::Tcp, 7, 0)];
    k.feed(&rs, 2, 0);
    assert_eq!(k.feed(&rs, 2, 10 * MIN_GAP_MS), None, "nothing new in them");
    assert_eq!(k.facts().tcp, Mapping::Unknown);
    // Identify answers refreshing BOTH held connections, close together, are newer reports: they count.
    let rs2 = [r(1, B1, Transport::Tcp, 7, 600 * S), r(2, B2, Transport::Tcp, 7, 605 * S)];
    assert!(k.feed(&rs2, 2, 605 * S).is_some());
    assert_eq!(k.facts().tcp, Mapping::SamePort);
}

#[test]
fn two_servers_on_one_ip_are_one_server_and_loopback_servers_are_told_apart_by_peer_id() {
    let mut k = RouterKind::new();
    assert_eq!(k.feed(&[r(1, B1, Transport::Tcp, 7, 0), r(2, B1, Transport::Tcp, 8, 0)], 2, 0), None);
    assert!(k.status(0).tcp.unwrap().last.is_none(), "one vantage point: no measurement");
    let (a, b) = (PeerId::random(), PeerId::random());
    assert_eq!(ObserverKey::of(a, Some(ip("127.0.0.1"))), Some(ObserverKey::Peer(a)));
    assert_eq!(ObserverKey::of(a, Some(ip(B1))), Some(ObserverKey::Ip(ip(B1))));
    assert_eq!(ObserverKey::of(a, None), None);
    let mut rs = [r(1, B1, Transport::Quic, 7, 0), r(2, B1, Transport::Quic, 7, 0)];
    rs[0].observer = ObserverKey::Peer(a);
    rs[1].observer = ObserverKey::Peer(b);
    k.feed(&rs, 2, 0);
    assert_eq!(k.status(0).udp.unwrap().last.unwrap().servers, 2);
}

#[test]
fn per_destination_needs_every_port_different_and_two_measurements() {
    let mut k = RouterKind::new();
    k.feed(&[r(1, B1, Transport::Tcp, 52478, 0), r(2, B2, Transport::Tcp, 56439, 0)], 2, 0);
    assert_eq!(k.status(0).tcp.unwrap().pending, Some(Mapping::PerDestination));
    assert_eq!(k.facts().tcp, Mapping::Unknown, "one measurement: not acted on");
    let c = k.feed(&[r(3, B1, Transport::Tcp, 19480, MIN_GAP_MS), r(4, B2, Transport::Tcp, 61000, MIN_GAP_MS)], 2, MIN_GAP_MS).unwrap();
    assert_eq!((c.tcp, c.udp), (Mapping::PerDestination, Mapping::Unknown));
    assert_eq!(k.status(MIN_GAP_MS).servers, 2);
}

#[test]
fn mixed_and_multiple_ips_never_confirm_and_reopen_a_confirmed_verdict() {
    let mut k = RouterKind::new();
    let three = |c: usize, at: u64, p3: u16| [r(c, B1, Transport::Tcp, 7, at), r(c + 1, B2, Transport::Tcp, 7, at), r(c + 2, B3, Transport::Tcp, p3, at)];
    k.feed(&three(1, 0, 9), 4, 0);
    k.feed(&three(10, MIN_GAP_MS, 9), 4, MIN_GAP_MS);
    assert_eq!(k.facts().tcp, Mapping::Unknown, "two agree, one differs: mixed, twice: still nothing");
    assert_eq!(k.status(MIN_GAP_MS).tcp.unwrap().last.unwrap().result, Found::Mixed);
    // Confirmed same port, then a mixed measurement reopens it at once.
    let mut k = RouterKind::new();
    k.feed(&three(1, 0, 7), 4, 0);
    k.feed(&three(10, MIN_GAP_MS, 7), 4, MIN_GAP_MS);
    assert_eq!(k.facts().tcp, Mapping::SamePort);
    let c = k.feed(&three(20, MIN_GAP_MS + 1, 9), 4, MIN_GAP_MS + 1).unwrap();
    assert_eq!((c.tcp, c.why), (Mapping::Unknown, "reopened"));
    // Different outside IPs (multi-WAN): no verdict.
    let mut k = RouterKind::new();
    let mut a = r(1, B1, Transport::Quic, 7, 0);
    a.ip = ip("49.36.9.9");
    k.feed(&[a, r(2, B2, Transport::Quic, 7, 0)], 2, 0);
    assert_eq!(k.status(0).udp.unwrap().last.unwrap().result, Found::MultipleIps);
    assert_eq!(k.status(0).udp.unwrap().pending, None);
}

// ── The owner's freshness rule (20 Dec 2026) ──

#[test]
fn a_stale_report_beside_a_fresh_one_is_no_measurement() {
    let mut k = RouterKind::new();
    // B1's report is 20 s older than B2's (an identify answer made long ago on an open connection).
    k.feed(&[r(1, B1, Transport::Quic, 7, 0), r(2, B2, Transport::Quic, 8, 20 * S)], 2, 20 * S);
    assert!(k.status(20 * S).udp.unwrap().last.is_none(), "not compared");
    // 10 s apart is still a measurement; 10.001 s is not.
    let mut k = RouterKind::new();
    k.feed(&[r(1, B1, Transport::Quic, 7, 0), r(2, B2, Transport::Quic, 8, REPORT_SPREAD_MS)], 2, REPORT_SPREAD_MS);
    assert!(k.status(REPORT_SPREAD_MS).udp.unwrap().last.is_some());
    let mut k = RouterKind::new();
    k.feed(&[r(1, B1, Transport::Quic, 7, 0), r(2, B2, Transport::Quic, 8, REPORT_SPREAD_MS + 1)], 2, REPORT_SPREAD_MS + 1);
    assert!(k.status(REPORT_SPREAD_MS + 1).udp.unwrap().last.is_none());
    // Reports made before the last network change never count.
    let mut k = RouterKind::new();
    k.network_change(5 * S);
    k.feed(&[r(1, B1, Transport::Quic, 7, 4 * S), r(2, B2, Transport::Quic, 7, 6 * S)], 2, 6 * S);
    assert!(k.status(6 * S).udp.unwrap().last.is_none());
}

#[test]
fn a_second_bootstrap_connecting_30_s_later_never_forms_a_tcp_measurement() {
    // The owner's note (20 Dec): a staggered reconnect, its 600 s identify cycle out of phase with the
    // first connection's: TCP stays unknown, the intended, safe result.
    let mut k = RouterKind::new();
    for cycle in 0..5u64 {
        let base = cycle * 600 * S;
        // B1 re-reads at base; B2 (connected 30 s later) at base + 30 s; each feed sees both latest.
        if cycle == 0 {
            k.feed(&[r(1, B1, Transport::Tcp, 7, base)], 2, base);
        } else {
            k.feed(&[r(1, B1, Transport::Tcp, 7, base), r(2, B2, Transport::Tcp, 7, base - 570 * S)], 2, base);
        }
        k.feed(&[r(1, B1, Transport::Tcp, 7, base), r(2, B2, Transport::Tcp, 7, base + 30 * S)], 2, base + 30 * S);
    }
    let st = k.status(5 * 600 * S);
    assert!(st.tcp.unwrap().last.is_none(), "never compared");
    assert_eq!(st.tcp_mapping, "unknown");
}

#[test]
fn a_mapping_that_rebinds_between_two_reports_does_not_confirm_per_destination() {
    // An ordinary router: both servers see port 7; then the UDP mapping times out and is re-made on
    // port 9, seen by B2 only, while B1's report of port 7 is still the latest it made.
    let mut k = RouterKind::new();
    k.feed(&[r(1, B1, Transport::Quic, 7, 0), r(2, B2, Transport::Quic, 7, 0)], 2, 0);
    for t in [100 * S, 200 * S, 300 * S] {
        k.feed(&[r(1, B1, Transport::Quic, 7, 0), r(3, B2, Transport::Quic, 9, t)], 2, t);
        k.feed(&[r(4, B1, Transport::Quic, 7, t - 50 * S), r(3, B2, Transport::Quic, 9, t)], 2, t);
    }
    assert_ne!(k.facts().udp, Mapping::PerDestination);
    assert_eq!(k.status(300 * S).udp.unwrap().last.unwrap().result, Found::SamePort, "only the first, fresh pair was ever compared");
}

#[test]
fn two_fresh_concurrent_reports_measure_and_two_such_measurements_confirm() {
    let mut k = RouterKind::new();
    k.feed(&[r(1, B1, Transport::Quic, 52478, 0), r(2, B2, Transport::Quic, 56439, 5 * S)], 2, 5 * S);
    assert_eq!(k.status(5 * S).udp.unwrap().pending, Some(Mapping::PerDestination));
    let t = 5 * S + MIN_GAP_MS;
    let c = k.feed(&[r(3, B1, Transport::Quic, 19480, t), r(4, B2, Transport::Quic, 61000, t + 3 * S)], 2, t + 3 * S).unwrap();
    assert_eq!(c.udp, Mapping::PerDestination);
    // The second rests on reports from ALL its servers made after the first: one refreshed server
    // beside the other's old report is no second measurement.
    let mut k = RouterKind::new();
    k.feed(&[r(1, B1, Transport::Quic, 52478, 0), r(2, B2, Transport::Quic, 56439, 0)], 2, 0);
    assert_eq!(k.feed(&[r(1, B1, Transport::Quic, 52478, 0), r(2, B2, Transport::Quic, 56439, 0), r(5, B3, Transport::Quic, 40001, MIN_GAP_MS)], 2, MIN_GAP_MS), None);
    assert_eq!(k.facts().udp, Mapping::Unknown);
}

#[test]
fn every_port_different_but_one_the_inside_port_is_a_clash_not_per_destination() {
    let mut k = RouterKind::new();
    k.feed(&[r(1, B1, Transport::Quic, LP, 0), r(2, B2, Transport::Quic, LP + 1, 0)], 2, 0);
    assert_eq!(k.status(0).udp.unwrap().last.unwrap().result, Found::Mixed);
    assert_eq!(k.status(0).udp.unwrap().pending, None);
}

#[test]
fn with_three_or_more_bootstraps_a_tcp_per_destination_needs_three_servers() {
    // Another device behind a port-preserving router holds the same inside port towards ONE
    // bootstrap: that one sees another port. Two servers would read it as per destination.
    let mut k = RouterKind::new();
    // (A router that does not keep the inside port: 39293 is its port for this device.)
    assert_eq!(k.feed(&[r(1, B1, Transport::Tcp, 39293, 0), r(2, B2, Transport::Tcp, 40001, 0)], 4, 0), None);
    assert!(k.status(0).tcp.unwrap().last.is_none(), "inconclusive with 2 of 4");
    // With all four it reads mixed, never per destination.
    let rs = [r(1, B1, Transport::Tcp, 39293, 1), r(2, B2, Transport::Tcp, 40001, 1), r(3, B3, Transport::Tcp, 39293, 1), r(4, B4, Transport::Tcp, 39293, 1)];
    k.feed(&rs, 4, 1);
    assert_eq!(k.status(1).tcp.unwrap().last.unwrap().result, Found::Mixed);
    // UDP keeps two (the companion pair).
    k.feed(&[r(5, B1, Transport::Quic, 1, 2), r(6, B2, Transport::Quic, 2, 2)], 4, 2);
    assert_eq!(k.status(2).udp.unwrap().pending, Some(Mapping::PerDestination));
}

#[test]
fn network_change_listen_loss_and_24_h_without_fresh_evidence_drop_the_verdict() {
    let confirmed = || {
        let mut k = RouterKind::new();
        k.feed(&[r(1, B1, Transport::Quic, 7, 0), r(2, B2, Transport::Quic, 7, 0)], 2, 0);
        k.feed(&[r(3, B1, Transport::Quic, 7, MIN_GAP_MS), r(4, B2, Transport::Quic, 7, MIN_GAP_MS)], 2, MIN_GAP_MS);
        assert_eq!(k.facts().udp, Mapping::SamePort);
        k
    };
    let mut k = confirmed();
    assert_eq!(k.network_change(MIN_GAP_MS).unwrap().why, "network_change");
    assert_eq!(k.facts(), Facts::default());
    assert_eq!(k.status(0).verdict_changes, Some(2), "the count survives");
    let mut k = confirmed();
    assert_eq!(k.listen_lost_v4(MIN_GAP_MS).unwrap().why, "listen_lost");
    let mut k = confirmed();
    assert_eq!(k.tick(MIN_GAP_MS + EXPIRE_MS), None, "24 h exactly: kept");
    assert_eq!(k.tick(MIN_GAP_MS + EXPIRE_MS + 1).unwrap().why, "expired");
    // A fresh agreeing measurement keeps it.
    let mut k = confirmed();
    k.feed(&[r(5, B1, Transport::Quic, 7, 20 * 3_600_000), r(6, B2, Transport::Quic, 7, 20 * 3_600_000)], 2, 20 * 3_600_000);
    assert_eq!(k.tick(MIN_GAP_MS + EXPIRE_MS + 1), None);
    assert_eq!(k.facts().udp, Mapping::SamePort);
}

#[test]
fn port_kept_and_the_ipv6_check() {
    let mut k = RouterKind::new();
    k.feed(&[r(1, B1, Transport::Tcp, LP, 0), r(2, B2, Transport::Tcp, LP, 0)], 2, 0);
    assert_eq!(k.status(0).tcp.unwrap().port_kept, Some(true));
    k.feed(&[r(1, B1, Transport::Quic, 39293, 0), r(2, B2, Transport::Quic, 39293, 0)], 2, 0);
    assert_eq!(k.status(0).udp.unwrap().port_kept, Some(false));
    assert_eq!(k.status(0).ipv6.as_deref(), Some("unknown"));
    let mut v6 = r(3, B1, Transport::Quic, LP, 1);
    v6.family = Family::V6;
    v6.ip = ip("2001:4860:4860::4");
    v6.ours = true;
    k.feed(&[v6.clone()], 2, 1);
    assert_eq!(k.status(1).ipv6.as_deref(), Some("no_nat"));
    v6.ours = false;
    v6.at_ms = 2;
    k.feed(&[v6], 2, 2);
    assert_eq!(k.status(2).ipv6.as_deref(), Some("nat66"));
}

#[test]
fn the_companion_budget() {
    let mut k = RouterKind::new();
    assert!(k.wants_udp_pair(0));
    k.companion_started();
    k.feed(&[r(1, B1, Transport::Quic, 7, 0), r(2, B2, Transport::Quic, 7, 0)], 2, 0);
    assert!(!k.wants_udp_pair(MIN_GAP_MS - 1), "not within the gap");
    assert!(k.wants_udp_pair(MIN_GAP_MS));
    k.companion_started();
    k.feed(&[r(3, B1, Transport::Quic, 7, MIN_GAP_MS), r(4, B2, Transport::Quic, 7, MIN_GAP_MS)], 2, MIN_GAP_MS);
    assert_eq!(k.facts().udp, Mapping::SamePort);
    assert!(!k.wants_udp_pair(10 * MIN_GAP_MS), "confirmed: none more in the first epoch");
    k.new_epoch();
    assert!(k.wants_udp_pair(10 * MIN_GAP_MS), "a later epoch: one refresh");
    k.companion_started();
    assert!(!k.wants_udp_pair(20 * MIN_GAP_MS));
    // Unconfirmed: at most two per epoch.
    let mut k = RouterKind::new();
    k.companion_started();
    k.companion_started();
    assert!(!k.wants_udp_pair(0));
    k.network_change(0);
    assert!(k.wants_udp_pair(0), "a network change starts over");
}

#[test]
fn what_acts_on_a_verdict() {
    let q = ma("/ip4/49.36.1.2/udp/4111/quic-v1");
    let t = ma("/ip4/49.36.1.2/tcp/4111");
    let pq = ma("/ip4/1.2.3.4/udp/4001/quic-v1");
    let pt = ma("/ip4/1.2.3.4/tcp/4001");
    let p6 = ma("/ip6/2001:4860:4860::9/udp/4001/quic-v1");
    let both = Facts { udp: Mapping::PerDestination, tcp: Mapping::PerDestination };
    let tcp_only = Facts { udp: Mapping::SamePort, tcp: Mapping::PerDestination };
    let unknown = Facts::default();
    // Every transport both offered strict here.
    assert!(own_router_blocks(both, &[q.clone(), t.clone()], &[pq.clone(), pt.clone()]));
    assert!(!own_router_blocks(tcp_only, &[q.clone(), t.clone()], &[pq.clone(), pt.clone()]), "QUIC can form");
    assert!(own_router_blocks(tcp_only, &[t.clone()], &[pt.clone()]), "a TCP-only pair, strict TCP");
    assert!(own_router_blocks(tcp_only, &[q.clone(), t.clone()], &[pt.clone()]), "the peer offered TCP only");
    assert!(!own_router_blocks(both, &[q.clone()], &[pt.clone()]), "nothing in common: not this router's doing");
    assert!(!own_router_blocks(both, &[q.clone(), t.clone()], &[pq.clone(), p6.clone()]), "IPv6 offered: no NAT there");
    assert!(!own_router_blocks(unknown, &[t.clone()], &[pt.clone()]), "only confirmed verdicts act");
    // C's stop: the above, or strict on both with no IPv6.
    assert!(cannot_form(both, &[q.clone()], &[pt.clone()]));
    assert!(!cannot_form(both, &[q.clone()], &[p6.clone()]));
    assert!(!cannot_form(tcp_only, &[q.clone(), t.clone()], &[pq.clone(), pt.clone()]));
    assert!(!cannot_form(unknown, &[t.clone()], &[pt.clone()]));
    // The peer seems strict: two ports on one IP for every IPv4 transport it offered.
    let v0325 = [ma("/ip4/1.2.3.4/tcp/52478"), ma("/ip4/1.2.3.4/tcp/56439"), ma("/ip4/1.2.3.4/tcp/19480"), ma("/ip4/1.2.3.4/tcp/61000")];
    assert!(peer_router_seems_strict(&v0325), "the 19 Dec peer's shape");
    assert!(!peer_router_seems_strict(&[ma("/ip4/1.2.3.4/tcp/29506"), ma("/ip4/1.2.3.4/tcp/5149"), pq.clone()]), "its QUIC is one port");
    assert!(peer_router_seems_strict(&[ma("/ip4/1.2.3.4/tcp/29506"), ma("/ip4/1.2.3.4/tcp/5149"), pq.clone(), ma("/ip4/1.2.3.4/udp/4002/quic-v1")]));
    assert!(!peer_router_seems_strict(&[pt.clone()]));
    assert!(!peer_router_seems_strict(&[ma("/ip4/1.2.3.4/tcp/1"), ma("/ip4/1.2.3.4/tcp/2"), p6]), "IPv6 offered");
    assert!(!peer_router_seems_strict(&[]));
}

#[test]
fn the_status_holds_no_address_and_is_small() {
    let mut k = RouterKind::new();
    k.feed(&[r(1, B1, Transport::Tcp, 52478, 0), r(2, B2, Transport::Tcp, 56439, 0)], 2, 0);
    k.feed(&[r(3, B1, Transport::Tcp, 1, MIN_GAP_MS), r(4, B2, Transport::Tcp, 2, MIN_GAP_MS)], 2, MIN_GAP_MS);
    let j = serde_json::to_string(&k.status(MIN_GAP_MS)).unwrap();
    assert!(j.len() < 1_000, "{j}");
    for s in ["49.36", B1, B2, "52478"] {
        assert!(!j.contains(s), "{s} in {j}");
    }
    assert!(j.contains("\"tcp_mapping\":\"per_destination\"") && j.contains("\"servers\":2"), "{j}");
}

// ── The owner's formal criteria, as property tests ───────────────────────────────────────────────

/// A small deterministic generator (the tests' seeds).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Model {
    /// One outside port for every destination; `preserve`: it is the inside port (Linux masquerade,
    /// K0/K1/K4/K5/K6/WIN-K1); not (the owner's home router, M3).
    Ordinary { preserve: bool },
    /// A new outside port per connection for TCP (K2), or for both (K3).
    StrictTcp,
    StrictBoth,
}

/// One simulated start of a node behind `m`, with `n` bootstraps (2: the rig; 4: the public network),
/// fed to `k` with the event shapes of the real code: the start race (every bootstrap from the
/// listening port, identify answers spread over 0–400 ms), Phase 3's close of the extras at +20 s, the
/// +30 s reactive redial (from the listening port on Linux, from a new port, so not seen, elsewhere),
/// B's dials with companions at the node's punches, re-measures, identify re-reads every 600 s, random
/// closes, and (with `clash`) another device holding the same inside port towards bootstrap 0.
fn simulate(seed: u64, m: Model, n: usize, linux: bool, clash: bool, k: &mut RouterKind) {
    let mut rng = Rng(seed | 1);
    let servers: Vec<String> = (0..n).map(|i| format!("198.51.100.{}", i + 1)).collect();
    let mut next_conn = 1usize;
    let base_port = 30_000 + rng.below(20_000) as u16;
    // Outside port for (transport, server index, connection).
    let port = |t: Transport, s: usize, c: usize, rng: &mut Rng| -> u16 {
        let strict = matches!((m, t), (Model::StrictTcp, Transport::Tcp) | (Model::StrictBoth, _));
        if strict {
            return 1024 + rng.below(60_000) as u16 + (c % 7) as u16;
        }
        let p = match m {
            Model::Ordinary { preserve: true } => LP,
            _ => base_port,
        };
        if clash && s == 0 {
            p.wrapping_add(1)
        } else {
            p
        }
    };
    // Open connections: (conn, server, transport, outside port, refreshed at).
    let mut open: Vec<(usize, usize, Transport, u16, u64)> = Vec::new();
    let feed = |open: &Vec<(usize, usize, Transport, u16, u64)>, k: &mut RouterKind, now: u64| {
        let rs: Vec<Report> = open
            .iter()
            .map(|(c, s, t, p, at)| Report { conn: conn(*c), observer: key(&servers[*s]), transport: *t, family: Family::V4, local_port: LP, ip: ip("203.0.113.7"), port: *p, at_ms: *at, ours: false })
            .collect();
        k.feed(&rs, n, now);
    };
    let mut now = 0u64;
    // The start race.
    for s in 0..n {
        let c = next_conn;
        next_conn += 1;
        let at = now + rng.below(400);
        let p = port(Transport::Tcp, s, c, &mut rng);
        open.push((c, s, Transport::Tcp, p, at));
        feed(&open, k, at);
    }
    now = 20_000;
    // Phase 3 closes all but the home (server 0) (a sharer keeps two).
    let keep = if rng.below(2) == 0 { 1 } else { 2.min(n) };
    open.retain(|(_, s, ..)| *s < keep);
    now += 10_000;
    if linux {
        for s in keep..n {
            let c = next_conn;
            next_conn += 1;
            let p = port(Transport::Tcp, s, c, &mut rng);
            open.push((c, s, Transport::Tcp, p, now + rng.below(300)));
            feed(&open, k, now + 300);
        }
        now += 20_000;
        open.retain(|(_, s, ..)| *s < keep);
    }
    // Ten minutes of life: punches with B's dial (+ companion), identify re-reads, re-measures.
    for step in 0..40u64 {
        now += 15_000 + rng.below(30_000);
        if step == 10 || step == 30 {
            // A re-measure (Phase 3: the first after 15-30 min; here twice in the run): every
            // unconnected bootstrap for 12 s.
            k.new_epoch();
            let held: Vec<usize> = open.iter().map(|e| e.1).collect();
            for s in 0..n {
                if held.contains(&s) {
                    continue;
                }
                let c = next_conn;
                next_conn += 1;
                let p = port(Transport::Tcp, s, c, &mut rng);
                open.push((c, s, Transport::Tcp, p, now + rng.below(200)));
            }
            feed(&open, k, now + 200);
            open.retain(|(_, s, ..)| *s < keep);
        }
        match rng.below(5) {
            0 | 1 => {
                // A punch: B's dial to the home, and a companion when E wants one.
                let c = next_conn;
                next_conn += 2;
                let p = port(Transport::Quic, 0, c, &mut rng);
                open.push((c, 0, Transport::Quic, p, now));
                if k.wants_udp_pair(now) && n > 1 {
                    k.companion_started();
                    let s2 = 1 + rng.below((n - 1) as u64) as usize;
                    let p2 = port(Transport::Quic, s2, c + 1, &mut rng);
                    open.push((c + 1, s2, Transport::Quic, p2, now + rng.below(50)));
                }
                feed(&open, k, now + 60);
                open.retain(|(_, _, t, ..)| *t != Transport::Quic);
            }
            2 => {
                // An identify re-read on a held connection.
                if let Some(e) = open.iter_mut().find(|e| e.2 == Transport::Tcp) {
                    e.4 = now;
                }
                feed(&open, k, now);
            }
            _ => {
                // A connection closes and comes back (a re-home).
                if !open.is_empty() && rng.below(3) == 0 {
                    let i = rng.below(open.len() as u64) as usize;
                    let (_, s, t, ..) = open.remove(i);
                    let c = next_conn;
                    next_conn += 1;
                    let p = port(t, s, c, &mut rng);
                    open.push((c, s, t, p, now + 100));
                    feed(&open, k, now + 100);
                }
            }
        }
        k.tick(now);
    }
}

/// The owner's formal criterion: no confirmed one-port-per-destination verdict on an ordinary router
/// across at least 20 starts (here 200 per shape: 2 and 4 bootstraps, Linux and not, port-preserving or
/// not, with and without another device clashing on the same inside port when 4 bootstraps are known).
#[test]
fn no_confirmed_per_destination_verdict_on_an_ordinary_router_across_hundreds_of_starts() {
    let mut confirmed_same = 0;
    let mut starts = 0;
    for seed in 1..=200u64 {
        // A clash (another device on the same inside port holding one destination's mapping) happens
        // only behind a port-preserving router: one that picks its own outside port gives each inside
        // endpoint its own. With 2 servers and a clash, the port-preserved observer tells it apart.
        for (n, linux, preserve, clash) in [(2, true, true, false), (2, false, false, false), (4, true, false, false), (4, false, true, false), (4, true, true, true), (4, false, true, true), (2, true, true, true), (2, false, true, true)] {
            let mut k = RouterKind::new();
            simulate(seed * 7919, Model::Ordinary { preserve }, n, linux, clash, &mut k);
            starts += 1;
            let f = k.facts();
            assert_ne!(f.tcp, Mapping::PerDestination, "seed {seed} n {n} linux {linux} clash {clash}");
            assert_ne!(f.udp, Mapping::PerDestination, "seed {seed} n {n} linux {linux} clash {clash}");
            if f.tcp == Mapping::SamePort || f.udp == Mapping::SamePort {
                confirmed_same += 1;
            }
        }
    }
    assert!(starts >= 20);
    assert!(confirmed_same * 4 > starts, "the criterion is not vacuous: {confirmed_same} of {starts} starts confirmed a verdict");
}

#[test]
fn strict_routers_confirm_per_destination_on_the_strict_transport_and_never_same_port() {
    let mut tcp_seen = 0;
    let mut udp_seen = 0;
    for seed in 1..=200u64 {
        for (m, n, linux) in [(Model::StrictTcp, 4, true), (Model::StrictBoth, 4, false), (Model::StrictBoth, 2, true), (Model::StrictTcp, 2, false)] {
            let mut k = RouterKind::new();
            simulate(seed * 104_729, m, n, linux, false, &mut k);
            let f = k.facts();
            assert_ne!(f.tcp, Mapping::SamePort, "{m:?} seed {seed}");
            if m == Model::StrictBoth {
                assert_ne!(f.udp, Mapping::SamePort, "{m:?} seed {seed}");
            } else {
                assert_ne!(f.udp, Mapping::PerDestination, "{m:?} seed {seed}");
            }
            tcp_seen += (f.tcp == Mapping::PerDestination) as u32;
            udp_seen += (m == Model::StrictBoth && f.udp == Mapping::PerDestination) as u32;
        }
    }
    // (With 2 bootstraps a sharer holding both, or a node holding one, rarely has two FRESH TCP
    // reports at once after the start race: its TCP verdict then waits for a later race.)
    assert!(tcp_seen > 150 && udp_seen > 100, "confirmed: tcp {tcp_seen}, udp {udp_seen}");
}

/// The owner's other formal criterion: nothing acts on fewer than two agreeing measurements. Across
/// random report streams, whenever the facts say per destination, two measurements at least
/// [`MIN_GAP_MS`] apart agreed.
#[test]
fn nothing_acts_on_fewer_than_two_agreeing_measurements() {
    for seed in 1..=500u64 {
        let mut rng = Rng(seed * 31 + 7);
        let mut k = RouterKind::new();
        let mut now = 0;
        for c in 0..30usize {
            now += rng.below(90_000);
            let ports = [rng.below(3) as u16, rng.below(3) as u16];
            let rs = [r(2 * c, B1, Transport::Quic, 100 + ports[0], now), r(2 * c + 1, B2, Transport::Quic, 100 + ports[1], now)];
            k.feed(&rs, 2, now);
            let st = k.status(now);
            if k.facts().udp != Mapping::Unknown {
                let side = st.udp.unwrap();
                assert!(side.measurements >= 2, "seed {seed}: {side:?}");
                assert!(st.servers >= 2);
            }
            let q = ma("/ip4/49.36.1.2/udp/4111/quic-v1");
            if cannot_form(k.facts(), &[q.clone()], &[q.clone()]) {
                assert!(k.status(now).udp.unwrap().measurements >= 2);
            }
        }
    }
}
