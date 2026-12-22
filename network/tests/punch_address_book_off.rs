// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The hole punch with the verified address book (work item A) switched off
//! (`--punch-address-book off`; `--punch-legacy` turns it off too): DCUtR's own candidate list is
//! offered exactly as before phase 1, with no age known, and a punch between two listening nodes
//! still goes direct. The same punch with the book on is `punch_outcome.rs`'s first test. A test
//! binary of its own, because the switches are process-wide and set before any node starts.
//!
//! Run:  cargo test -p openhydra-network --test punch_address_book_off

mod punch_common;

use openhydra_network::punch::{Liveness, ManualClock, PunchConfig, PunchResult, PunchTransport, Role};
use punch_common::*;
use std::sync::Arc;
use std::time::Duration;

#[test]
fn with_the_address_book_off_the_old_candidate_list_is_offered_as_before() {
    openhydra_network::punch::set_config(PunchConfig { address_book: false, ..PunchConfig::default() });
    setup();
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr) = start_relay(dir.path());
    let provider = Arc::new(node(dir.path(), "provider", &relay_addr, true, true));
    let provider_id = provider.libp2p_peer_id().to_string();
    assert!(wait_for(Duration::from_secs(60), || provider.status().is_ok_and(|s| !s.relay_reservations.is_empty())), "no reservation:\n{}", relay.log());
    announce(&provider);
    let _responder = respond_on(provider.clone());
    let consumer = node(dir.path(), "consumer", &relay_addr, false, true);
    let consumer_id = consumer.libp2p_peer_id().to_string();
    let clock = Arc::new(ManualClock::new(1_766_000_000_000));
    provider.set_punch_clock_for_tests(clock.clone()).unwrap();
    consumer.set_punch_clock_for_tests(clock.clone()).unwrap();

    assert!(request(&consumer, &provider_id).is_ok(), "a request through the relay (log:\n{})", relay.log());
    assert!(
        wait_for(Duration::from_secs(30), || punch_with(&provider, &consumer_id).is_some() && punch_with(&consumer, &provider_id).is_some()),
        "both sides record the punch\n{}",
        log_text()
    );
    for (e, role) in [(punch_with(&provider, &consumer_id).unwrap(), Role::Started), (punch_with(&consumer, &provider_id).unwrap(), Role::Answered)] {
        assert_eq!((e.role, e.result, e.transport), (role, PunchResult::Direct, Some(PunchTransport::Tcp)), "{e:?}");
        assert!(!e.offered_here.is_empty(), "{e:?}");
        assert!(e.offered_here_notes.is_empty(), "no notes without the book: {e:?}");
    }
    for s in [provider.status().unwrap(), consumer.status().unwrap()] {
        assert!(!s.punch.offers.is_empty());
        for o in &s.punch.offers {
            assert!(o.age_s.is_none() && o.live == Liveness::Unknown && o.source == "unknown", "{o:?}");
            assert!(o.socket.is_none() && o.class.is_none() && o.observers.is_none(), "the phase-0 shape: {o:?}");
        }
        assert!(s.punch.withheld.is_empty());
        assert!(!s.punch.switches.address_book && !s.punch.switches.legacy, "{:?}", s.punch.switches);
        assert_eq!(s.punch.switches.built, vec!["address_book".to_string(), "fresh_quic".to_string(), "retry".to_string(), "tcp_repair".to_string(), "router_probe".to_string(), "ipv6".to_string()], "built, switched off");
        // Work item C retries with the book's addresses: off with it too, and silent.
        assert!(!s.punch.switches.retry && s.punch.retry.is_none(), "{:?}", s.punch.switches);
        // Work item B feeds the book: with the book off it is off too, and says nothing.
        assert!(!s.punch.switches.fresh_quic, "{:?}", s.punch.switches);
        assert!(s.punch.fresh_quic.is_none());
    }
    assert!(
        wait_for(Duration::from_secs(5), || !outcome_lines(&consumer_id).is_empty() && !outcome_lines(&provider_id).is_empty()),
        "{}",
        log_text()
    );
    for l in [&outcome_lines(&consumer_id)[0], &outcome_lines(&provider_id)[0]] {
        assert!(l.contains("result=direct transport=tcp") && l.contains(" age=unknown live=unknown"), "{l}");
        assert!(!l.contains("fresh_quic=") && !l.contains(" try="), "the phase-0 line: {l}");
    }
}
