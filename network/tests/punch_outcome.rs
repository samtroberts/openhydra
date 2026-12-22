// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Hole-punch outcomes, read back from both sides (hole-punch reliability plan, phase 0, work item
//! G, 20 Dec 2026): the first tests that assert what a punch ended in. Two nodes and a relay (the
//! real bootstrap binary) on loopback; each node's `punch` status block and its one INFO outcome
//! line under `openhydra_network::punch` are read on both sides.
//!
//! Test-only hooks (feature `test-hooks`, which only this crate's own tests turn on; nothing of it
//! is in a release build): `inject_punch_candidate_for_tests` offers an address in hole punches as
//! if a peer had reported it (to make a punch fail on purpose, or to see what a node offers), and
//! `set_punch_clock_for_tests` gives the punch records a clock the test moves.
//!
//! Loopback has no NAT: a punch between two listening nodes succeeds; one between two nodes that
//! listen on nothing fails (each offers only the port of its connection to the relay, which no one
//! listens on, so every attempt is refused). That is what these tests use; NAT behaviour is the
//! router rig's (tools/punch-rig).
//!
//! Phase 1 (work item A, the verified address book, on by default): what each side offers comes from
//! the book, with real ages; `the_address_book_offers_live_addresses_only_and_lets_a_stale_one_go`
//! shows its rules on a running node. The same punch with the book switched off is in
//! `punch_address_book_off.rs` (a process of its own: the switches are process-wide).
//!
//! Run:  cargo test -p openhydra-network --test punch_outcome

mod punch_common;

use openhydra_network::own_addrs::{ObserverKind, Socket};
use openhydra_network::punch::{Liveness, ManualClock, PunchResult, PunchTransport, Reason, Role};
use punch_common::*;
use std::sync::Arc;
use std::time::Duration;

#[test]
fn punch_succeeds_and_both_sides_record_one_outcome() {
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

    // The punch records' clock, set by the test on both sides.
    let clock = Arc::new(ManualClock::new(1_766_000_000_000));
    provider.set_punch_clock_for_tests(clock.clone()).unwrap();
    consumer.set_punch_clock_for_tests(clock.clone()).unwrap();

    assert!(request(&consumer, &provider_id).is_ok(), "a request through the relay (log:\n{})", relay.log());
    assert!(
        wait_for(Duration::from_secs(30), || punch_with(&provider, &consumer_id).is_some() && punch_with(&consumer, &provider_id).is_some()),
        "both sides record the punch: provider {:?}, consumer {:?}\n{}",
        punch_with(&provider, &consumer_id),
        punch_with(&consumer, &provider_id),
        log_text()
    );
    let started = punch_with(&provider, &consumer_id).unwrap();
    let answered = punch_with(&consumer, &provider_id).unwrap();
    for (e, role) in [(&started, Role::Started), (&answered, Role::Answered)] {
        assert_eq!(e.role, role, "{e:?}");
        assert_eq!(e.result, PunchResult::Direct, "{e:?}");
        assert_eq!(e.transport, Some(PunchTransport::Tcp), "{e:?}");
        assert_eq!(e.reason, None);
        assert!(e.rounds >= 1);
        assert_eq!(e.at_unix_ms, 1_766_000_000_000, "the test's clock");
        assert!(!e.offered_here.is_empty() && !e.offered_by_peer.is_empty(), "{e:?}");
        assert!(e.tried.iter().any(|t| t.result == openhydra_network::punch::TriedResult::Connected), "{e:?}");
        // Work item C (on by default): direct, so nothing more to try.
        assert!(e.next_try_in_s.is_none(), "{e:?}");
        assert_eq!(e.next_try_why.as_deref(), Some("direct"), "{e:?}");
    }
    // Each side counts its outcome once; the side that answered too (it never counted before). The
    // consumer races two circuits through the relay and the starting side may need a second round
    // (its dial loses the address pair to the other side's): still one punch, one outcome, each side.
    let (ps, cs) = (provider.status().unwrap(), consumer.status().unwrap());
    assert!(ps.punch.counters.started == 1 && ps.punch.counters.answered == 0, "{:?}", ps.punch.counters);
    assert!(cs.punch.counters.answered == 1 && cs.punch.counters.started == 0, "{:?}", cs.punch.counters);
    assert_eq!(cs.punch.counters.failed + ps.punch.counters.failed, 0);
    assert_eq!(cs.counters.dcutr_successes, 1, "the answering side counts its punch: {:?}", cs.counters);
    // One outcome line per outcome counted, on each side, as the app keeps them.
    assert!(
        wait_for(Duration::from_secs(5), || outcome_lines(&consumer_id).len() as u64 == ps.punch.counters.started
            && outcome_lines(&provider_id).len() as u64 == cs.punch.counters.answered),
        "lines {}/{} vs counters {:?} / {:?}\n{}",
        outcome_lines(&consumer_id).len(),
        outcome_lines(&provider_id).len(),
        ps.punch.counters,
        cs.punch.counters,
        log_text()
    );
    let on_provider = &outcome_lines(&consumer_id)[0];
    let on_consumer = &outcome_lines(&provider_id)[0];
    assert!(on_provider.contains("INFO openhydra_network::punch: ") && on_provider.contains("role=started result=direct transport=tcp reason=none"), "{on_provider}");
    assert!(on_consumer.contains("role=answered result=direct transport=tcp reason=none"), "{on_consumer}");
    for l in [on_provider, on_consumer] {
        assert!(l.contains(" here=[/ip4/127.0.0.1/tcp/") && l.contains(" peer_offered=[/ip4/127.0.0.1/tcp/") && l.contains(" connected]"), "{l}");
        // Work item A: each address sent with its real age and liveness at the time it was sent.
        assert!(l.contains("s live=live") && !l.contains("age=unknown"), "{l}");
    }
    for e in [&started, &answered] {
        assert_eq!(e.offered_here_notes.len(), e.offered_here.len(), "{e:?}");
        assert!(e.offered_here_notes.iter().all(|n| n.age_s.is_some() && n.live == Liveness::Live), "{e:?}");
    }
    // What each side offers now: from the verified address book, live, with an age and its socket.
    for s in [&ps, &cs] {
        assert!(!s.punch.offers.is_empty() && s.punch.offers.len() <= 6, "{:?}", s.punch.offers);
        for o in &s.punch.offers {
            assert!(o.age_s.is_some() && o.live == Liveness::Live && o.source != "unknown", "{o:?}");
            assert!(o.socket.as_deref().is_some_and(|x| x.starts_with("listening:")), "seen from the listening socket: {o:?}");
            assert!(o.addr.starts_with("/ip4/127.0.0.1/tcp/"), "{o:?}");
        }
        assert_eq!(s.punch.switches.built, vec!["address_book".to_string(), "fresh_quic".to_string(), "retry".to_string(), "tcp_repair".to_string(), "router_probe".to_string(), "ipv6".to_string()]);
        assert!(s.punch.switches.address_book && !s.punch.switches.legacy);
        // Work item B is on, but these nodes listen on TCP only: no observation dial, and why.
        let fq = s.punch.fresh_quic.as_ref().expect("the fresh_quic block with B on");
        assert!(fq.recent.iter().all(|e| e.why == openhydra_network::observe_dial::Why::NoIpv4QuicListener), "{fq:?}");
        assert_eq!(fq.last_hour, 0);
    }
}

#[test]
fn answering_side_reports_failure_reason() {
    setup();
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr) = start_relay(dir.path());
    // Neither listens: each can only offer the port of its connection to the relay, where nothing
    // listens, so every punch attempt is refused, on both sides.
    let provider = Arc::new(node(dir.path(), "provider", &relay_addr, true, false));
    let provider_id = provider.libp2p_peer_id().to_string();
    assert!(wait_for(Duration::from_secs(60), || provider.status().is_ok_and(|s| !s.relay_reservations.is_empty())), "no reservation:\n{}", relay.log());
    announce(&provider);
    let _responder = respond_on(provider.clone());
    let consumer = node(dir.path(), "consumer", &relay_addr, false, false);
    let consumer_id = consumer.libp2p_peer_id().to_string();
    // The punch records' (and the address book's) clock, set before anything is injected: the hooks go
    // through the same command queue, so the injection is stamped on this clock.
    let clock = Arc::new(ManualClock::new(1_000));
    consumer.set_punch_clock_for_tests(clock.clone()).unwrap();
    // An address of the test's choosing, offered as if a peer had reported it.
    let closed = format!("/ip4/127.0.0.1/tcp/{}", free_port());
    consumer.inject_punch_candidate_for_tests(&closed).unwrap();
    let closed_p = format!("/ip4/127.0.0.1/tcp/{}", free_port());
    provider.inject_punch_candidate_for_tests(&closed_p).unwrap();
    assert!(
        wait_for(Duration::from_secs(10), || consumer.status().is_ok_and(|s| s.punch.offers.iter().any(|o| o.addr.starts_with(&closed)))),
        "the injected address is on offer: {:?}",
        consumer.status().map(|s| s.punch.offers)
    );
    clock.advance_ms(41_000);

    assert!(request(&consumer, &provider_id).is_ok(), "a request through the relay (log:\n{})", relay.log());
    assert!(
        wait_for(Duration::from_secs(40), || punch_with(&consumer, &provider_id).is_some() && punch_with(&provider, &consumer_id).is_some()),
        "both sides record the failed punch: consumer {:?}, provider {:?}\n{}",
        punch_with(&consumer, &provider_id),
        punch_with(&provider, &consumer_id),
        log_text()
    );
    let answered = punch_with(&consumer, &provider_id).unwrap();
    assert_eq!(answered.role, Role::Answered);
    assert_eq!(answered.result, PunchResult::Relay);
    assert_eq!(answered.transport, None);
    assert_eq!(answered.reason, Some(Reason::Refused), "{answered:?}");
    assert_eq!(answered.rounds, 3, "the other side's three attempts, each answered");
    assert_eq!(answered.at_unix_ms, 42_000, "the test's clock");
    assert!(answered.tried.iter().all(|t| t.result == openhydra_network::punch::TriedResult::Refused), "{answered:?}");
    assert!(answered.offered_here.iter().any(|a| a.starts_with(&closed)), "the injected address was offered: {answered:?}");
    let started = punch_with(&provider, &consumer_id).unwrap();
    assert_eq!((started.role, started.result), (Role::Started, PunchResult::Relay));
    assert!(started.offered_by_peer.iter().any(|a| a.starts_with(&closed)), "the provider was offered it: {started:?}");
    assert!(started.tried.iter().any(|t| t.addr.starts_with(&closed) && t.result == openhydra_network::punch::TriedResult::Refused), "and tried it: {started:?}");

    assert!(answered.offered_by_peer.iter().any(|a| a.starts_with(&closed_p)), "{answered:?}");
    let cs = consumer.status().unwrap();
    let ps = provider.status().unwrap();
    assert!(cs.punch.counters.failed >= 1 && cs.punch.counters.answered == cs.punch.counters.failed, "{:?}", cs.punch.counters);
    assert_eq!(cs.punch.counters.by_reason.get(&Reason::Refused), Some(&cs.punch.counters.failed));
    assert_eq!(cs.counters.dcutr_failures, cs.punch.counters.failed, "the answering side's failure is counted (it never was)");
    assert_eq!(cs.punch.counters.succeeded() + ps.punch.counters.succeeded(), 0);
    // One outcome line per outcome counted; the old warning stays beside it for a release.
    assert!(
        wait_for(Duration::from_secs(5), || outcome_lines(&provider_id).len() as u64 == cs.punch.counters.answered
            && outcome_lines(&consumer_id).len() as u64 == ps.punch.counters.started),
        "{}",
        log_text()
    );
    let on_consumer = &outcome_lines(&provider_id)[0];
    assert!(on_consumer.contains("role=answered result=relay transport=none reason=refused rounds=3"), "{on_consumer}");
    // The injected address went out with its age on the test's clock (injected at 1 s, sent at 42 s)
    // and as live (its test connection is open).
    assert!(on_consumer.contains(&format!("{closed}/p2p/{consumer_id} age=41s live=live")), "{on_consumer}");
    assert!(on_consumer.contains(" refused") && on_consumer.contains("next_try=none"), "{on_consumer}");
    let on_provider = &outcome_lines(&consumer_id)[0];
    assert!(on_provider.contains("role=started result=relay transport=none reason=refused rounds=3"), "{on_provider}");
    // Work item C (on by default): the starting side says when it tries again; the answering side
    // that the peer starts the rounds.
    assert!(on_provider.contains(" try=1 next_try_why=backoff") && !on_provider.contains(" next_try=none"), "{on_provider}");
    assert!(on_consumer.contains(" try=1 next_try_why=peer_starts"), "{on_consumer}");
    // Work item E (on by default): this device's confirmed router verdicts at the very end.
    assert!(on_consumer.ends_with(" router=unknown/unknown"), "{on_consumer}");
    // Shown with `--nocapture`: the lines as written.
    println!("answering side: {on_consumer}\nstarting side:  {on_provider}");
    assert!(log_text().contains("DCUtR: hole punch failed, staying on relay"));
}

/// Work item A on a running node (loopback, private deployment, so the loopback addresses may go out):
/// what is offered is live, seen from the listening socket and trusted; a QUIC address whose
/// connection closed is offered for its lifetime (20 s, or 30 s with proof of two-way traffic over
/// more than 2 s) and then no longer; a new-port observation and one
/// peer's word alone are held back, with the reason in `withheld`.
#[test]
fn the_address_book_offers_live_addresses_only_and_lets_a_stale_one_go() {
    setup();
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr) = start_relay(dir.path());
    let n = node(dir.path(), "solo", &relay_addr, false, true);
    // Its own listening address, reported by the relay over the connection from that port.
    let listen = wait_for(Duration::from_secs(30), || n.status().is_ok_and(|s| !s.punch.offers.is_empty()));
    let s = n.status().unwrap();
    assert!(listen, "the node offers its listening address: {:?}\n{}", s.punch, relay.log());
    let own = s.listen_addrs.iter().find(|a| a.starts_with("/ip4/127.0.0.1/tcp/")).cloned().expect("a loopback listen address");
    assert!(s.punch.offers.iter().any(|o| o.addr.starts_with(&own)), "{:?}", s.punch.offers);
    // ... and, once the relay's identify has answered, as the relay's report from the listening socket
    // (before that, it is offered as this device's own address: a private deployment).
    assert!(
        wait_for(Duration::from_secs(30), || n.status().is_ok_and(|s| s.punch.offers.iter().any(|o| o.addr.starts_with(&own) && o.source == "bootstrap"))),
        "{:?}",
        n.status().map(|s| s.punch)
    );

    let clock = Arc::new(ManualClock::new(5_000_000));
    n.set_punch_clock_for_tests(clock.clone()).unwrap();
    let qport = free_port();
    let quic = format!("/ip4/127.0.0.1/udp/{qport}/quic-v1");
    n.inject_punch_candidate_from_for_tests(&quic, ObserverKind::Bootstrap, Socket::Listening(qport)).unwrap();
    let new_port = format!("/ip4/127.0.0.1/tcp/{}", free_port());
    n.inject_punch_candidate_from_for_tests(&new_port, ObserverKind::Bootstrap, Socket::NewPort).unwrap();
    let lone = "/ip4/9.9.9.9/tcp/4111".to_string();
    n.inject_punch_candidate_from_for_tests(&lone, ObserverKind::Peer, Socket::Listening(4111)).unwrap();
    let offer = |a: &str| n.status().ok().and_then(|s| s.punch.offers.into_iter().find(|o| o.addr.starts_with(a)));
    let withheld = |a: &str| n.status().ok().and_then(|s| s.punch.withheld.into_iter().find(|w| w.addr.starts_with(a)));
    assert!(wait_for(Duration::from_secs(10), || offer(&quic).is_some()), "{:?}", n.status().map(|s| s.punch));
    let q = offer(&quic).unwrap();
    assert_eq!((q.class.as_deref(), q.conn_open, q.live, q.source.as_str()), (Some("quic_v4_open"), Some(true), Liveness::Live, "bootstrap"), "{q:?}");
    assert_eq!(q.socket.as_deref(), Some(format!("listening:{qport}").as_str()));
    assert_eq!(q.age_s, Some(0));
    assert_eq!(withheld(&new_port).map(|w| w.why), Some("new_port_socket".into()), "never from a new-port socket");
    assert_eq!(withheld(&lone).map(|w| w.why), Some("single_peer".into()), "never one peer's word alone");
    assert!(offer(&new_port).is_none() && offer(&lone).is_none());

    // A second QUIC address on a test connection of its own.
    let q2port = free_port();
    let quic2 = format!("/ip4/127.0.0.1/udp/{q2port}/quic-v1");
    n.inject_punch_candidate_from_for_tests(&quic2, ObserverKind::Bootstrap, Socket::Listening(q2port)).unwrap();
    assert!(wait_for(Duration::from_secs(10), || offer(&quic2).is_some()));
    // `quic2`'s connection closes after 3 s with nothing seen on it after its start (the one-exchange
    // case: 20 s); `quic`'s after 13 s, past the 2 s + 10 s QUIC idle timeout, so the peer must have
    // answered after its first 2 s (two-way traffic over more than 2 s: 30 s).
    clock.advance_ms(3_000);
    n.close_punch_candidate_for_tests(&quic2).unwrap();
    // A status call goes through the same command queue: the close is done before the clock moves on.
    let _ = n.status();
    clock.advance_ms(10_000);
    n.close_punch_candidate_for_tests(&quic).unwrap();
    assert!(wait_for(Duration::from_secs(5), || offer(&quic).is_some_and(|o| o.class.as_deref() == Some("quic_v4_recent"))), "{:?}", offer(&quic));
    clock.advance_ms(9_000);
    assert!(offer(&quic2).is_some_and(|o| o.conn_open == Some(false)), "19 s after its close: still offered");
    clock.advance_ms(1_000);
    assert!(offer(&quic2).is_none(), "20 s after the close of a connection with no proof of later traffic: gone");
    assert_eq!(withheld(&quic2).map(|w| w.why), Some("stale".into()));
    clock.advance_ms(19_000);
    let q = offer(&quic).expect("29 s after the close of the 13 s connection: still offered");
    assert_eq!((q.conn_open, q.age_s), (Some(false), Some(42)));
    clock.advance_ms(1_000);
    assert!(offer(&quic).is_none(), "30 s after the close it is no longer offered");
    assert_eq!(withheld(&quic).map(|w| w.why), Some("stale".into()));
    // The listening address, live behind its open connection, is still there.
    assert!(offer(&own).is_some());
    let s = n.status().unwrap();
    assert!(s.punch.offers.len() <= 6 && s.punch.offers.iter().all(|o| o.age_s.is_some() && o.live == Liveness::Live), "{:?}", s.punch.offers);
    assert!(s.punch.offers_total >= 5, "{}", s.punch.offers_total);
}
