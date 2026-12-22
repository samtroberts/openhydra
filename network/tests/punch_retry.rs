// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Work item C of the hole-punch plan (phase 1, 20 Dec 2026): the punch as a retried procedure per
//! peer. On loopback, with the real bootstrap binary as relay and two listening nodes, the first punch
//! is made to fail on purpose (the dial-fault hook: every direct dial between them is refused until
//! one punch outcome), and the procedure tries again on the SAME relayed connection after its wait
//! (15 s ± 20 %, on the test's clock), which then goes direct; both sides' status and outcome lines
//! say which round it was and when the next one is due. A due round waits for the peer to be in use.
//!
//! The switches are process-wide, so this file is a process of its own (`punch_retry_off.rs` has the
//! switch off) and its tests run one at a time.
//!
//! Run:  cargo test -p openhydra-network --test punch_retry

mod punch_common;

use openhydra_network::punch::{ManualClock, PunchConfig, PunchResult, Reason, Role};
use openhydra_network::punch_fault::FaultKind;
use punch_common::*;
use std::sync::{Arc, Mutex};
use std::time::Duration;

static SERIAL: Mutex<()> = Mutex::new(());

struct Pair {
    relay: Relay,
    provider: Arc<openhydra_network::handle::NetworkHandle>,
    consumer: openhydra_network::handle::NetworkHandle,
    provider_id: String,
    consumer_id: String,
    clock: Arc<ManualClock>,
    _responder: Responder,
    _dir: tempfile::TempDir,
}

/// A provider and a consumer listening on loopback, on the test's clock, with every direct dial
/// between them failing (refused) until each side has recorded one punch outcome with the other.
fn pair() -> Pair {
    setup();
    openhydra_network::punch::set_config(PunchConfig::default());
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr) = start_relay(dir.path());
    let provider = Arc::new(node(dir.path(), "provider", &relay_addr, true, true));
    let provider_id = provider.libp2p_peer_id().to_string();
    assert!(wait_for(Duration::from_secs(60), || provider.status().is_ok_and(|s| !s.relay_reservations.is_empty())), "no reservation:\n{}", relay.log());
    announce(&provider);
    let responder = respond_on(provider.clone());
    let consumer = node(dir.path(), "consumer", &relay_addr, false, true);
    let consumer_id = consumer.libp2p_peer_id().to_string();
    let clock = Arc::new(ManualClock::new(5_000_000));
    for n in [&*provider, &consumer] {
        n.set_punch_clock_for_tests(clock.clone()).unwrap();
    }
    provider.fail_punch_dials_for_tests(Some(consumer_id.parse().unwrap()), 1, FaultKind::Refused).unwrap();
    consumer.fail_punch_dials_for_tests(Some(provider_id.parse().unwrap()), 1, FaultKind::Refused).unwrap();
    Pair { relay, provider, consumer, provider_id, consumer_id, clock, _responder: responder, _dir: dir }
}

impl Pair {
    /// The first punch: through the relay, refused on both sides by the hook.
    fn first_punch_fails(&self) {
        assert!(request(&self.consumer, &self.provider_id).is_ok(), "a request through the relay (log:\n{})", self.relay.log());
        assert!(
            wait_for(Duration::from_secs(40), || {
                punch_with(&self.provider, &self.consumer_id).is_some_and(|p| p.result == PunchResult::Relay)
                    && punch_with(&self.consumer, &self.provider_id).is_some_and(|p| p.result == PunchResult::Relay)
            }),
            "the first punch fails on both sides\n{}",
            log_text()
        );
        let p = punch_with(&self.provider, &self.consumer_id).unwrap();
        assert_eq!((p.role, p.reason, p.try_n), (Role::Started, Some(Reason::Refused), Some(1)), "{p:?}");
        assert_eq!(p.next_try_why.as_deref(), Some("backoff"), "{p:?}");
        let next = p.next_try_in_s.unwrap_or_else(|| panic!("a next try: {p:?}"));
        assert!((12..=18).contains(&next), "15 s ± 20 %: {next} s");
        let c = punch_with(&self.consumer, &self.provider_id).unwrap();
        assert_eq!((c.role, c.next_try_why.as_deref()), (Role::Answered, Some("peer_starts")), "{c:?}");
        let lines = outcome_lines(&self.consumer_id);
        assert_eq!(lines.len(), 1, "one outcome so far on the starting side: {lines:?}");
        assert!(lines[0].contains(" next_try=") && lines[0].contains(" try=1 next_try_why=backoff"), "{}", lines[0]);
        let r = self.provider.status().unwrap().punch.retry.unwrap();
        let e = r.peers.iter().find(|e| e.peer_id == self.consumer_id).unwrap_or_else(|| panic!("{r:?}"));
        assert_eq!((e.side.as_str(), e.state.as_str(), e.why.as_str(), e.rounds_last_hour), ("starts", "waiting", "backoff", 1), "{e:?}");
        assert!(serde_json::to_string(&r).unwrap().find("/ip4/").is_none(), "no addresses in the block");
    }

    fn direct_both(&self) -> bool {
        punch_with(&self.provider, &self.consumer_id).is_some_and(|p| p.result == PunchResult::Direct)
            && punch_with(&self.consumer, &self.provider_id).is_some_and(|p| p.result == PunchResult::Direct)
    }

    /// The relay accepted this many circuits from the consumer to the provider.
    fn circuits(&self) -> usize {
        self.relay
            .log()
            .lines()
            .filter(|l| l.contains("relay circuit request accepted") && l.contains(&self.consumer_id) && l.contains(&self.provider_id))
            .count()
    }
}

#[test]
fn a_failed_first_punch_is_tried_again_on_the_same_relayed_connection_and_goes_direct() {
    let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let t = pair();
    t.first_punch_fails();
    assert!(!t.direct_both());
    // Not before the wait: nothing more happens.
    t.clock.advance_ms(10_000);
    std::thread::sleep(Duration::from_millis(1_500));
    assert_eq!(outcome_lines(&t.consumer_id).len(), 1, "no round before its time");
    // The wait is over: the second round, on the same relayed connection, goes direct.
    t.clock.advance_ms(8_500);
    assert!(wait_for(Duration::from_secs(30), || t.direct_both()), "the retry goes direct\n{}", log_text());
    let p = punch_with(&t.provider, &t.consumer_id).unwrap();
    assert_eq!((p.try_n, p.next_try_in_s, p.next_try_why.as_deref()), (Some(2), None, Some("direct")), "{p:?}");
    let lines = outcome_lines(&t.consumer_id);
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines[1].contains(" result=direct ") && lines[1].contains(" next_try=none") && lines[1].contains(" try=2 next_try_why=direct"), "{}", lines[1]);
    assert_eq!(t.circuits(), 1, "the same relayed connection: one circuit\n{}", t.relay.log());
    let s = t.provider.status().unwrap();
    assert!(s.punch.switches.retry && s.punch.switches.built.contains(&"retry".to_string()), "{:?}", s.punch.switches);
    let r = s.punch.retry.unwrap();
    let e = r.peers.iter().find(|e| e.peer_id == t.consumer_id).unwrap();
    assert_eq!((e.state.as_str(), e.why.as_str(), e.rounds_last_hour, e.failed_last_hour), ("direct", "direct", 2, 1), "{e:?}");
    assert_eq!((r.counters.rounds_started, r.counters.rounds_failed, r.counters.rounds_direct), (2, 1, 1), "{:?}", r.counters);
    assert!(!r.extras.hold_relay_dial && !r.extras.retry_circuit, "the consumer-side extras are off by default");
}

#[test]
fn a_due_round_waits_until_the_peer_is_used_again() {
    let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let t = pair();
    t.first_punch_fails();
    // Long past the wait with no request: the procedure does not keep the relayed connection busy.
    t.clock.advance_ms(280_000);
    std::thread::sleep(Duration::from_millis(2_000));
    assert_eq!(outcome_lines(&t.consumer_id).len(), 1, "no round while the peer is not in use");
    let r = t.provider.status().unwrap().punch.retry.unwrap();
    let e = r.peers.iter().find(|e| e.peer_id == t.consumer_id).unwrap();
    assert_eq!((e.state.as_str(), e.why.as_str()), ("waiting", "waiting_for_use"), "{e:?}");
    // A request (over the same relayed connection): the round begins, and goes direct.
    assert!(request(&t.consumer, &t.provider_id).is_ok());
    assert!(wait_for(Duration::from_secs(30), || t.direct_both()), "the round after the request goes direct\n{}", log_text());
    assert_eq!(punch_with(&t.provider, &t.consumer_id).unwrap().try_n, Some(2));
    assert_eq!(t.circuits(), 1, "{}", t.relay.log());
}
