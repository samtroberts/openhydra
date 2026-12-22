// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Work item E (the router kind), through the event loop: two real bootstraps on loopback report this
//! node's listening socket; the start race gives a TCP measurement, work item B's observation dial and
//! E's companion give a UDP one, a second agreeing measurement at least 60 s later (on the test's
//! clock) confirms the verdict. Loopback has no NAT, so "one port per destination" is made with the
//! test hook that rewrites one bootstrap's reports; then the punch's reason and work item C's stop.
//!
//! Run:  cargo test -p openhydra-network --test punch_router_kind

mod punch_common;

use openhydra_network::observe_dial::{Decided, Progress};
use openhydra_network::punch::{ManualClock, PunchResult, Reason, Role};
use openhydra_network::punch_fault::FaultKind;
use openhydra_network::router_kind::{Found, Mapping, MIN_GAP_MS};
use punch_common::*;
use std::sync::Arc;
use std::time::Duration;

fn router(n: &openhydra_network::handle::NetworkHandle) -> openhydra_network::punch::RouterKind {
    n.status().map(|s| s.punch.router).unwrap_or_default()
}

/// Ask for a fresh QUIC address (B's dial, and E's companion while the UDP verdict is open), after
/// closing other QUIC connections from the listening socket (on loopback they hold a confirmed QUIC
/// address of their own, and B's skip rule then rightly makes no dial).
fn ask(n: &openhydra_network::handle::NetworkHandle) {
    n.close_quic_v4_connections_for_tests().unwrap();
    std::thread::sleep(Duration::from_millis(300));
    n.want_fresh_quic_for_tests().unwrap();
}

/// Two UDP measurements 61 s apart on the test clock; the second confirms when they agree.
fn two_udp_measurements(n: &openhydra_network::handle::NetworkHandle, clock: &ManualClock, want: Found) {
    ask(n);
    assert!(
        wait_for(Duration::from_secs(20), || router(n).udp.and_then(|u| u.last).is_some_and(|l| l.servers == 2 && l.result == want)),
        "a UDP measurement from two servers: {:?}\n{}",
        router(n),
        log_text()
    );
    assert_eq!(router(n).udp_mapping, "unknown", "one measurement acts on nothing");
    // (The first pair may come from B's dial and its companion, or from QUIC connections already
    // open to both bootstraps: either is a measurement.)
    clock.advance_ms(MIN_GAP_MS + 1_000);
    // Every dial made so far must have ENDED (closed by its rules: 2 s after its answer, 15 s after it
    // came up without one, on the test clock) before the next ask, or that ask waits on it. A dial can
    // still be coming up on a slow machine (macOS run, 20 Dec): move the clock on in small steps until
    // every one has ended.
    let ended = || {
        n.status().is_ok_and(|s| {
            s.punch.fresh_quic.is_some_and(|f| {
                f.recent.iter().filter(|e| e.result == Decided::Dialled).all(|e| {
                    e.progress.is_some_and(|p| !matches!(p, Progress::Dialling | Progress::Up | Progress::Observed))
                })
            })
        })
    };
    let mut steps = 0;
    while !ended() && steps < 40 {
        std::thread::sleep(Duration::from_millis(500));
        clock.advance_ms(2_000);
        steps += 1;
    }
    assert!(wait_for(Duration::from_secs(10), ended), "the dials ended: {:?}", n.status().map(|s| s.punch.fresh_quic));
    ask(n);
}

#[test]
fn two_bootstraps_measure_the_router_and_two_agreeing_measurements_confirm_it() {
    setup();
    let dir = tempfile::tempdir().unwrap();
    let (_r1, a1, _) = start_relay_quic(dir.path());
    let (_r2, a2, _) = start_relay_quic(&dir.path().join("r2").tap_mkdir());
    let (node, _q) = node_relays(dir.path(), "node", &[&a1, &a2], false, true);
    let clock = Arc::new(ManualClock::new(10_000_000));
    node.set_punch_clock_for_tests(clock.clone()).unwrap();
    // The start race: both bootstraps over TCP from the listening port, at once.
    assert!(
        wait_for(Duration::from_secs(30), || router(&node).tcp.and_then(|t| t.last).is_some_and(|l| l.servers == 2)),
        "a TCP measurement from two servers: {:?}",
        router(&node)
    );
    let tcp = router(&node).tcp.unwrap();
    let last = tcp.last.unwrap();
    assert_eq!((last.result, last.port_kept), (Found::SamePort, true), "loopback: no NAT, the listening port itself");
    assert_eq!(tcp.pending, Some(Mapping::SamePort));
    // UDP: two measurements (B's dial and the companion each time), 61 s apart.
    two_udp_measurements(&node, &clock, Found::SamePort);
    assert!(
        wait_for(Duration::from_secs(20), || router(&node).udp_mapping == "same_port"),
        "confirmed by two agreeing measurements: {:?}\n{}",
        router(&node),
        log_text()
    );
    let r = router(&node);
    assert_eq!((r.servers, r.udp.as_ref().unwrap().measurements), (2, 2), "{r:?}");
    assert!(r.companions.is_some_and(|c| (1..=2).contains(&c)), "{r:?}");
    assert!(log_text().contains("router kind udp=same_port"), "the verdict line");
    let fq = node.status().unwrap().punch.fresh_quic.unwrap();
    assert!((1..=2).contains(&fq.counters.companions), "{fq:?}");
    assert!(fq.last_hour <= 24, "inside B's limits");
    let j = serde_json::to_string(&r).unwrap();
    assert!(!j.contains("127.0.0.1"), "no address in the router block: {j}");
}

#[test]
fn a_router_that_gives_each_destination_its_own_port_names_itself_and_stops_the_retries() {
    setup();
    let dir = tempfile::tempdir().unwrap();
    let (relay1, a1, _) = start_relay_quic(dir.path());
    let (_r2, a2, _) = start_relay_quic(&dir.path().join("r2").tap_mkdir());
    // The provider listens on QUIC only: its offers are QUIC v4 only, so its UDP verdict decides.
    let (provider, _q) = node_relays(dir.path(), "provider", &[&a1, &a2], true, false);
    let provider = Arc::new(provider);
    let provider_id = provider.libp2p_peer_id().to_string();
    assert!(wait_for(Duration::from_secs(60), || provider.status().is_ok_and(|s| !s.relay_reservations.is_empty())), "no reservation:\n{}", relay1.log());
    let clock = Arc::new(ManualClock::new(20_000_000));
    provider.set_punch_clock_for_tests(clock.clone()).unwrap();
    // What each bootstrap reports carries a port of its own (neither the listening port): a router
    // that picks a port per destination, on loopback. Whatever was measured before goes stale: the
    // QUIC connections that reported it are closed and the clock moves past the least gap.
    provider.rewrite_bootstrap_observation_for_tests(relay_id(&a1), 9).unwrap();
    provider.rewrite_bootstrap_observation_for_tests(relay_id(&a2), 10).unwrap();
    provider.close_quic_v4_connections_for_tests().unwrap();
    std::thread::sleep(Duration::from_millis(500));
    clock.advance_ms(MIN_GAP_MS + 1_000);
    two_udp_measurements(&provider, &clock, Found::PerDestination);
    assert!(wait_for(Duration::from_secs(20), || router(&provider).udp_mapping == "per_destination"), "{:?}\n{}", router(&provider), log_text());
    assert_eq!(router(&provider).tcp_mapping, "unknown");
    announce(&provider);
    let _responder = respond_on(provider.clone());
    // A consumer whose punch dials all fail (the dial-fault hook on both sides).
    let (consumer, _) = node_relays(dir.path(), "consumer", &[&a1], false, true);
    let consumer_id = consumer.libp2p_peer_id().to_string();
    provider.fail_punch_dials_for_tests(Some(consumer_id.parse().unwrap()), 3, FaultKind::Refused).unwrap();
    consumer.fail_punch_dials_for_tests(Some(provider_id.parse().unwrap()), 3, FaultKind::Refused).unwrap();
    assert!(request(&consumer, &provider_id).is_ok(), "a request through the relay");
    assert!(wait_for(Duration::from_secs(40), || punch_with(&provider, &consumer_id).is_some()), "{}", log_text());
    let started = punch_with(&provider, &consumer_id).unwrap();
    assert_eq!((started.role, started.result), (Role::Started, PunchResult::Relay), "{started:?}");
    assert_eq!(started.reason, Some(Reason::OwnRouterPerDestination), "{started:?}");
    assert_eq!(started.router.as_deref(), Some("per_destination/unknown"));
    assert_eq!(started.next_try_why.as_deref(), Some("router_kind"), "{started:?}");
    let line = outcome_lines(&consumer_id).into_iter().last().expect("the provider's line");
    assert!(line.contains("reason=own_router_per_destination") && line.contains("next_try_why=router_kind") && line.ends_with(" router=per_destination/unknown"), "{line}");
    let retry = provider.status().unwrap().punch.retry.unwrap();
    let p = retry.peers.iter().find(|p| p.peer_id == consumer_id).expect("the procedure");
    assert_eq!((p.state.as_str(), p.why.as_str()), ("stopped", "router_kind"), "{p:?}");
    assert_eq!(retry.counters.router_stopped, 1);
    // No second round for the next 30 min of the test clock, however much the peer is used.
    clock.advance_ms(20 * 60_000);
    let _ = request(&consumer, &provider_id);
    std::thread::sleep(Duration::from_secs(2));
    assert_eq!(outcome_lines(&consumer_id).len(), 1, "one round only: {}", log_text());
}

/// `Path::join` then create it (each relay keeps its key in a folder of its own).
trait MkDir {
    fn tap_mkdir(self) -> Self;
}
impl MkDir for std::path::PathBuf {
    fn tap_mkdir(self) -> Self {
        std::fs::create_dir_all(&self).unwrap();
        self
    }
}
