// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Work item C switched off (`--punch-retry off`): as before it. DCUtR starts the exchange at once on
//! the inbound relayed connection, a failed punch is not tried again on that connection however long
//! it stays and however much it is used, there is no `punch.retry` block, and the outcome line has no
//! `try=` field. A process of its own: the switches are process-wide.
//!
//! Run:  cargo test -p openhydra-network --test punch_retry_off

mod punch_common;

use openhydra_network::punch::{ManualClock, PunchConfig, PunchResult};
use openhydra_network::punch_fault::FaultKind;
use punch_common::*;
use std::sync::Arc;
use std::time::Duration;

#[test]
fn with_the_switch_off_a_failed_punch_is_not_tried_again() {
    setup();
    openhydra_network::punch::set_config(PunchConfig { retry: false, ..PunchConfig::default() });
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr) = start_relay(dir.path());
    let provider = Arc::new(node(dir.path(), "provider", &relay_addr, true, true));
    let provider_id = provider.libp2p_peer_id().to_string();
    assert!(wait_for(Duration::from_secs(60), || provider.status().is_ok_and(|s| !s.relay_reservations.is_empty())), "no reservation:\n{}", relay.log());
    announce(&provider);
    let _responder = respond_on(provider.clone());
    let consumer = node(dir.path(), "consumer", &relay_addr, false, true);
    let consumer_id = consumer.libp2p_peer_id().to_string();
    let clock = Arc::new(ManualClock::new(5_000_000));
    for n in [&*provider, &consumer] {
        n.set_punch_clock_for_tests(clock.clone()).unwrap();
    }
    provider.fail_punch_dials_for_tests(Some(consumer_id.parse().unwrap()), 1, FaultKind::Refused).unwrap();
    consumer.fail_punch_dials_for_tests(Some(provider_id.parse().unwrap()), 1, FaultKind::Refused).unwrap();

    assert!(request(&consumer, &provider_id).is_ok(), "a request through the relay (log:\n{})", relay.log());
    assert!(
        wait_for(Duration::from_secs(40), || punch_with(&provider, &consumer_id).is_some_and(|p| p.result == PunchResult::Relay)),
        "the punch fails\n{}",
        log_text()
    );
    // Well past every wait, and used again: nothing more.
    clock.advance_ms(60_000);
    std::thread::sleep(Duration::from_millis(1_500));
    assert!(request(&consumer, &provider_id).is_ok());
    std::thread::sleep(Duration::from_millis(3_000));
    let lines = outcome_lines(&consumer_id);
    assert_eq!(lines.len(), 1, "one punch on the relayed connection, as before: {lines:?}");
    assert!(!lines[0].contains(" try="), "no work-item-C field on the line: {}", lines[0]);
    assert!(lines[0].contains(" next_try=none"), "{}", lines[0]);
    let s = provider.status().unwrap();
    assert!(s.punch.retry.is_none(), "{:?}", s.punch.retry);
    assert!(!s.punch.switches.retry && s.punch.switches.built.contains(&"retry".to_string()), "built, switched off: {:?}", s.punch.switches);
    let p = punch_with(&provider, &consumer_id).unwrap();
    assert!(p.try_n.is_none() && p.next_try_in_s.is_none() && p.next_try_why.is_none(), "{p:?}");
    assert!(punch_with(&consumer, &provider_id).is_none_or(|c| c.result == PunchResult::Relay), "still on the relay");
    openhydra_network::punch::set_config(PunchConfig::default());
}
