// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The router test of 20 Dec 2026 (run pr-20261220-142220-5fb4, cell rt-k5-k1): a peer offered a
//! loopback QUIC address that, on the dialling host, belonged to ANOTHER node. That node answered in
//! about 1 ms, the punch dial ended there ("Unexpected peer ID"), and the peer's good TCP address,
//! held back 250 ms for QUIC by the patched swarm's dial order, was never tried. The outcome said
//! `tried=[] reason=no_usable_addr_peer`.
//!
//! Here: a stranger node listens on a loopback QUIC port; the consumer offers that QUIC address
//! (as if a bootstrap had reported it) beside its real TCP listening address. The provider, which
//! starts the exchange, must still try the TCP address and connect over it; and an address that
//! answered as another peer is listed as tried, `wrong_peer`.

mod punch_common;

use openhydra_network::own_addrs::{ObserverKind, Socket};
use openhydra_network::punch::{PunchResult, PunchTransport, Reason, Role, TriedResult};
use punch_common::*;
use std::sync::Arc;
use std::time::Duration;

/// The consumer's status lists `addr` among what it offers.
fn offers(node: &openhydra_network::handle::NetworkHandle, addr: &str) -> bool {
    node.status().is_ok_and(|s| s.punch.offers.iter().any(|o| o.addr.starts_with(addr)))
}

#[test]
fn a_quic_address_that_answers_as_another_peer_does_not_stop_the_tcp_address_being_tried() {
    // The router test's direction: the side that starts the exchange (the provider) dials what the
    // consumer offered: a QUIC address answered by another node, and the consumer's real TCP address.
    // The TCP address must be tried too. (On loopback that dial itself cannot connect: the starting
    // side dials in the listener role, and so does the consumer that accepts it; behind real routers
    // it opens this side's pinhole for the consumer's own dial. Its connecting is the next test.)
    setup();
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr, _) = start_relay_quic(dir.path());
    let (_stranger, stranger_quic) = node_quic(dir.path(), "stranger", &relay_addr, false);
    let provider = Arc::new(node(dir.path(), "provider", &relay_addr, true, false));
    let provider_id = provider.libp2p_peer_id().to_string();
    assert!(wait_for(Duration::from_secs(60), || provider.status().is_ok_and(|s| !s.relay_reservations.is_empty())), "no reservation:\n{}", relay.log());
    let closed_p = format!("/ip4/127.0.0.1/tcp/{}", free_port());
    provider.inject_punch_candidate_for_tests(&closed_p).unwrap();
    announce(&provider);
    let _responder = respond_on(provider.clone());
    let consumer = node(dir.path(), "consumer", &relay_addr, false, true);
    let consumer_id = consumer.libp2p_peer_id().to_string();
    let wrong = format!("/ip4/127.0.0.1/udp/{stranger_quic}/quic-v1");
    consumer.inject_punch_candidate_from_for_tests(&wrong, ObserverKind::Bootstrap, Socket::Listening(stranger_quic)).unwrap();
    assert!(wait_for(Duration::from_secs(20), || offers(&consumer, &wrong)), "the QUIC address is on offer: {:?}", consumer.status().map(|s| s.punch.offers));
    assert!(
        wait_for(Duration::from_secs(20), || consumer.status().is_ok_and(|s| s.punch.offers.iter().any(|o| o.transport == "tcp"))),
        "the TCP listening address is on offer: {:?}",
        consumer.status().map(|s| s.punch.offers)
    );
    let tcp = consumer.status().unwrap().punch.offers.into_iter().find(|o| o.transport == "tcp").unwrap().addr;

    assert!(request(&consumer, &provider_id).is_ok(), "a request through the relay (log:\n{})", relay.log());
    assert!(wait_for(Duration::from_secs(40), || punch_with(&provider, &consumer_id).is_some()), "the provider records the punch:\n{}", log_text());
    let started = punch_with(&provider, &consumer_id).unwrap();
    assert_eq!(started.role, Role::Started);
    assert!(started.offered_by_peer.iter().any(|a| a.starts_with(&wrong)), "the wrong-peer address was offered: {started:?}");
    assert!(started.tried.iter().any(|t| t.addr.starts_with(&wrong) && t.result == TriedResult::WrongPeer), "listed as answered by another peer: {started:?}");
    assert!(started.tried.iter().any(|t| t.addr == tcp), "the TCP address was tried: {started:?}\n{}", log_text());
}

#[test]
fn the_good_tcp_address_beside_a_wrong_peer_quic_address_connects() {
    // The other direction, where loopback can show the connection itself: the provider offers a
    // QUIC address answered by another node beside its own TCP listening address; the consumer (the
    // answering side, which dials as the dialer) must get through over TCP.
    setup();
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr, _) = start_relay_quic(dir.path());
    let (_stranger, stranger_quic) = node_quic(dir.path(), "stranger3", &relay_addr, false);
    let provider = Arc::new(node(dir.path(), "provider3", &relay_addr, true, true));
    let provider_id = provider.libp2p_peer_id().to_string();
    assert!(wait_for(Duration::from_secs(60), || provider.status().is_ok_and(|s| !s.relay_reservations.is_empty())), "no reservation:\n{}", relay.log());
    let wrong = format!("/ip4/127.0.0.1/udp/{stranger_quic}/quic-v1");
    provider.inject_punch_candidate_from_for_tests(&wrong, ObserverKind::Bootstrap, Socket::Listening(stranger_quic)).unwrap();
    assert!(wait_for(Duration::from_secs(20), || offers(&provider, &wrong)), "{:?}", provider.status().map(|s| s.punch.offers));
    announce(&provider);
    let _responder = respond_on(provider.clone());
    // The consumer listens on nothing and offers a closed port: only its own dial can connect.
    let consumer = node(dir.path(), "consumer3", &relay_addr, false, false);
    let closed = format!("/ip4/127.0.0.1/tcp/{}", free_port());
    consumer.inject_punch_candidate_for_tests(&closed).unwrap();

    assert!(request(&consumer, &provider_id).is_ok(), "a request through the relay (log:\n{})", relay.log());
    assert!(wait_for(Duration::from_secs(40), || punch_with(&consumer, &provider_id).is_some()), "{}", log_text());
    let answered = punch_with(&consumer, &provider_id).unwrap();
    assert_eq!(answered.role, Role::Answered);
    assert!(answered.offered_by_peer.iter().any(|a| a.starts_with(&wrong)), "{answered:?}");
    assert_eq!(
        (answered.result, answered.transport),
        (PunchResult::Direct, Some(PunchTransport::Tcp)),
        "the TCP address was tried and connected: {answered:?}\n{}",
        log_text()
    );
}

#[test]
fn an_address_that_answers_as_another_peer_is_listed_as_tried_wrong_peer() {
    setup();
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr, _) = start_relay_quic(dir.path());
    let (_stranger, stranger_quic) = node_quic(dir.path(), "stranger2", &relay_addr, false);
    let provider = Arc::new(node(dir.path(), "provider2", &relay_addr, true, false));
    let provider_id = provider.libp2p_peer_id().to_string();
    assert!(wait_for(Duration::from_secs(60), || provider.status().is_ok_and(|s| !s.relay_reservations.is_empty())), "no reservation:\n{}", relay.log());
    let closed_p = format!("/ip4/127.0.0.1/tcp/{}", free_port());
    provider.inject_punch_candidate_for_tests(&closed_p).unwrap();
    announce(&provider);
    let _responder = respond_on(provider.clone());
    // The consumer listens on nothing: the stranger's QUIC port is all it offers (one address).
    let consumer = node(dir.path(), "consumer2", &relay_addr, false, false);
    let consumer_id = consumer.libp2p_peer_id().to_string();
    let wrong = format!("/ip4/127.0.0.1/udp/{stranger_quic}/quic-v1");
    consumer.inject_punch_candidate_from_for_tests(&wrong, ObserverKind::Bootstrap, Socket::Listening(stranger_quic)).unwrap();
    assert!(wait_for(Duration::from_secs(20), || offers(&consumer, &wrong)), "{:?}", consumer.status().map(|s| s.punch.offers));

    assert!(request(&consumer, &provider_id).is_ok(), "a request through the relay (log:\n{})", relay.log());
    assert!(wait_for(Duration::from_secs(40), || punch_with(&provider, &consumer_id).is_some()), "{}", log_text());
    let started = punch_with(&provider, &consumer_id).unwrap();
    assert_eq!(started.result, PunchResult::Relay, "{started:?}");
    assert!(!started.tried.is_empty(), "the address tried is listed: {started:?}");
    assert!(
        started.tried.iter().all(|t| t.addr.starts_with(&wrong) && t.result == TriedResult::WrongPeer),
        "listed as answered by another peer: {started:?}"
    );
    assert_eq!(started.reason, Some(Reason::NoUsableAddrPeer), "{started:?}");
    let line = outcome_lines(&consumer_id).into_iter().next().expect("an outcome line");
    assert!(line.contains(&format!("{wrong}/p2p/{consumer_id} wrong_peer")), "{line}");
}
