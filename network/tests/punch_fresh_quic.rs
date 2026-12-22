// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Work item B of the hole-punch plan (phase 1, 20 Dec 2026): a fresh QUIC v4 address before the
//! punch, the observation dial. On loopback, with the real bootstrap binary as relay listening on TCP
//! and QUIC, and nodes listening on TCP and QUIC:
//! - the dial happens (from the listening UDP port, to the bootstrap), feeds the verified address
//!   book (a bootstrap's observation on an open listening-socket connection, class 1), closes 2 s
//!   after the address exchange on the test's clock (owner's decision 8 as revised after the load
//!   run; it was 8 s; a dial made for a punch closes sooner if the punch ends first), and is skipped while the book holds a confirmed
//!   live QUIC v4 address (the owner's skip rule);
//! - a punch through the relay asks for one on both sides (the dialling side before its relayed
//!   dial, the sharing side when the relayed connection arrives), and both outcome lines and status
//!   blocks say what was decided and why;
//! - with `--punch-fresh-quic off` nothing of it runs.
//!
//! Loopback has no NAT, so it shows the sequence, the rules and the bookkeeping, not that the
//! address is the one a router keeps (the router rig's job, tools/punch-rig). The switches are
//! process-wide, so the tests here run one at a time (`SERIAL`) and each sets them first.
//!
//! Run:  cargo test -p openhydra-network --test punch_fresh_quic

mod punch_common;

use openhydra_network::observe_dial::{Decided, Progress, Trigger, Why, CLOSE_AFTER_EXCHANGE_MS};
use openhydra_network::punch::{ManualClock, PunchConfig};
use punch_common::*;
use std::sync::{Arc, Mutex};
use std::time::Duration;

static SERIAL: Mutex<()> = Mutex::new(());

fn fresh(node: &openhydra_network::handle::NetworkHandle) -> openhydra_network::observe_dial::FreshQuicStatus {
    node.status().expect("status").punch.fresh_quic.expect("the fresh_quic block (B on)")
}

#[test]
fn the_observation_dial_happens_feeds_the_book_closes_after_8_s_and_is_skipped_while_held() {
    let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    setup();
    openhydra_network::punch::set_config(PunchConfig::default());
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr, _relay_quic) = start_relay_quic(dir.path());
    let relay_id = relay_addr.rsplit('/').next().unwrap().to_string();
    let (n, quic_port) = node_quic(dir.path(), "n", &relay_addr, false);
    let clock = Arc::new(ManualClock::new(1_766_000_000_000));
    n.set_punch_clock_for_tests(clock.clone()).unwrap();

    // Ask until the node knows the bootstrap's QUIC address (its identify) and dials. Other QUIC
    // connections on the listening socket can hold a confirmed QUIC v4 address of their own (on
    // loopback the bootstrap's address test dials the QUIC listener back, and the bootstrap may connect
    // over QUIC): then the skip rule rightly holds and no dial is made. Such connections are closed
    // here (a test hook) so that the dial can be seen.
    let mut asked = 0;
    assert!(
        wait_for(Duration::from_secs(60), || {
            let s = fresh(&n);
            if s.recent.iter().any(|e| e.result == Decided::Dialled) {
                return true;
            }
            if s.held {
                n.close_quic_v4_connections_for_tests().unwrap();
            } else {
                asked += 1;
                n.want_fresh_quic_for_tests().unwrap();
            }
            std::thread::sleep(Duration::from_millis(300));
            false
        }),
        "no observation dial after {asked} asks: {:?}\noffers {:?}\n{}",
        fresh(&n).recent.first(),
        n.status().map(|s| (s.punch.offers, s.peers)),
        relay.log()
    );
    let before: Vec<_> = fresh(&n).recent.iter().skip_while(|e| e.result != Decided::Dialled).skip(1).map(|e| e.why).collect();
    assert!(
        before.iter().all(|w| matches!(w, Why::NoBootstrapQuicV4 | Why::NoIpv4QuicListener | Why::ConfirmedQuicV4Held)),
        "before the dial: no target yet (the bootstrap's identify), no listener yet, or another open connection held a confirmed address: {before:?}"
    );

    // The answer: the bootstrap saw the listening port; the book holds it as class 1, open.
    assert!(
        wait_for(Duration::from_secs(10), || fresh(&n).recent.iter().any(|e| e.result == Decided::Dialled && e.progress == Some(Progress::Observed))),
        "identify did not answer on the dial: {:?}",
        fresh(&n)
    );
    let s = n.status().unwrap();
    let fq = s.punch.fresh_quic.clone().unwrap();
    let dial = fq.recent.iter().find(|e| e.result == Decided::Dialled).unwrap();
    assert_eq!((dial.trigger, dial.why, dial.target.as_deref()), (Trigger::Procedure, Why::NoConfirmedQuicV4, Some(relay_id.as_str())), "{dial:?}");
    assert!(dial.observed_after_ms.is_some(), "{dial:?}");
    assert!(fq.open && fq.held, "open, and the skip rule holds: {fq:?}");
    assert_eq!((fq.last_minute, fq.last_hour, fq.counters.dialled, fq.counters.observed), (1, 1, 1, 1), "{fq:?}");
    let want = format!("/ip4/127.0.0.1/udp/{quic_port}/quic-v1");
    let offer = s.punch.offers.iter().find(|o| o.addr.starts_with(&want) && o.conn_open == Some(true));
    let offer = offer.unwrap_or_else(|| panic!("the bootstrap's observation of the listening port, offered with its connection open: {:?}", s.punch.offers));
    assert_eq!((offer.socket.as_deref(), offer.class.as_deref()), (Some(format!("listening:{quic_port}").as_str()), Some("quic_v4_open")), "{offer:?}");

    // Skipped while held (the owner's skip rule): no second dial, and it says why.
    n.want_fresh_quic_for_tests().unwrap();
    assert!(
        wait_for(Duration::from_secs(5), || fresh(&n).recent.first().is_some_and(|e| e.result == Decided::Skipped && e.why == Why::ConfirmedQuicV4Held)),
        "{:?}",
        fresh(&n)
    );
    assert_eq!(fresh(&n).last_minute, 1, "a skip is not a dial");

    // The close: still open 1.999 s after the address exchange (the test's clock), closed at 2 s.
    clock.advance_ms(CLOSE_AFTER_EXCHANGE_MS - 1);
    std::thread::sleep(Duration::from_millis(1_200));
    let d = |n: &openhydra_network::handle::NetworkHandle| fresh(n).recent.into_iter().find(|e| e.result == Decided::Dialled).unwrap();
    assert_eq!(d(&n).progress, Some(Progress::Observed), "not closed before 2 s");
    assert!(fresh(&n).open);
    clock.advance_ms(1);
    assert!(wait_for(Duration::from_secs(5), || d(&n).progress == Some(Progress::Closed)), "closed by this node 2 s after the answer: {:?}", fresh(&n));
    let open_ms = d(&n).open_ms.unwrap();
    assert!((CLOSE_AFTER_EXCHANGE_MS..CLOSE_AFTER_EXCHANGE_MS + 100).contains(&open_ms), "open {open_ms} ms on the test's clock");
    assert!(!fresh(&n).open, "no standing QUIC link");
    // The book keeps the address on offer for a while after the close (A's lifetime for a dial
    // whose only answered exchange was identify at its start: 20 s), unless another open connection
    // still reports it (on loopback the bootstrap's address test may have dialled the QUIC port).
    let s = n.status().unwrap();
    assert!(s.punch.offers.iter().any(|o| o.addr.starts_with(&want)), "{:?}", s.punch.offers);
    println!("after the close: held={} offers={:?}", s.punch.fresh_quic.as_ref().unwrap().held, s.punch.offers);
}

#[test]
fn a_punch_through_the_relay_asks_for_a_fresh_address_on_both_sides_and_says_so() {
    let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    setup();
    openhydra_network::punch::set_config(PunchConfig::default());
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr, _) = start_relay_quic(dir.path());
    let (provider, _) = node_quic(dir.path(), "provider", &relay_addr, true);
    let provider = Arc::new(provider);
    let provider_id = provider.libp2p_peer_id().to_string();
    assert!(wait_for(Duration::from_secs(60), || provider.status().is_ok_and(|s| !s.relay_reservations.is_empty())), "no reservation:\n{}", relay.log());
    announce(&provider);
    let _responder = respond_on(provider.clone());
    let (consumer, _) = node_quic(dir.path(), "consumer", &relay_addr, false);
    let consumer_id = consumer.libp2p_peer_id().to_string();

    assert!(request(&consumer, &provider_id).is_ok(), "a request through the relay (log:\n{})", relay.log());
    assert!(
        wait_for(Duration::from_secs(30), || punch_with(&provider, &consumer_id).is_some() && punch_with(&consumer, &provider_id).is_some()),
        "both sides record the punch\n{}",
        log_text()
    );
    // Each side decided about a fresh address for this punch, before it (the dialling side) or
    // when the relayed connection came (the sharing side), and says what and why.
    for (node, peer, trigger) in [(&consumer, &provider_id, Trigger::RelayedDial), (&*provider, &consumer_id, Trigger::RelayedInbound)] {
        let fq = fresh(node);
        // (With work item C on, the dialling side also asks before each request it sends over the
        // relayed-only connection, as C's procedure: `Trigger::Procedure`.)
        let mine: Vec<_> = fq
            .recent
            .iter()
            .filter(|e| e.peer_id.as_deref() == Some(peer.as_str()) && (e.trigger == trigger || e.trigger == Trigger::Procedure))
            .collect();
        assert!(mine.iter().any(|e| e.trigger == trigger), "a {trigger:?} decision for {peer}: {fq:?}");
        // Dialled, or skipped for a reason the rules give (one under way, a confirmed address held,
        // the bootstrap's QUIC address not known yet, the QUIC listener not up yet when a request
        // went out right at the start): never limited here, never without a reason.
        for e in &mine {
            assert!(
                matches!(
                    (e.result, e.why),
                    (Decided::Dialled, Why::NoConfirmedQuicV4)
                        | (Decided::Skipped, Why::InFlight | Why::ConfirmedQuicV4Held | Why::NoBootstrapQuicV4 | Why::NoIpv4QuicListener)
                ),
                "{e:?}"
            );
        }
        assert!(fq.last_minute <= 4 && fq.last_hour <= 24, "{fq:?}");
        let notes: Vec<String> = mine.iter().map(|e| format!("{}:{}", e.result.as_str(), e.why.as_str())).collect();
        let p = punch_with(node, peer).unwrap();
        let note = p.fresh_quic.clone().unwrap_or_else(|| panic!("the punch's entry names the decision: {p:?}"));
        assert!(notes.contains(&note), "{note} among {notes:?}");
        let lines = outcome_lines(peer);
        // (Work item C's fields follow it on the line when C is on.)
        assert!(lines.iter().any(|l| l.ends_with(&format!(" fresh_quic={note}")) || l.contains(&format!(" fresh_quic={note} try="))), "the outcome line names it: {lines:?}");
    }
}

#[test]
fn with_the_switch_off_there_is_no_observation_dial() {
    let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    setup();
    openhydra_network::punch::set_config(PunchConfig { fresh_quic: false, ..PunchConfig::default() });
    let dir = tempfile::tempdir().unwrap();
    let (_relay, relay_addr, _) = start_relay_quic(dir.path());
    let (n, _) = node_quic(dir.path(), "off", &relay_addr, false);
    assert!(wait_for(Duration::from_secs(20), || n.status().is_ok_and(|s| !s.punch.offers.is_empty())), "connected to the bootstrap");
    for _ in 0..5 {
        n.want_fresh_quic_for_tests().unwrap();
        std::thread::sleep(Duration::from_millis(300));
    }
    let s = n.status().unwrap();
    assert!(s.punch.fresh_quic.is_none(), "{:?}", s.punch.fresh_quic);
    assert!(!s.punch.switches.fresh_quic && s.punch.switches.address_book, "{:?}", s.punch.switches);
    assert!(s.punch.switches.built.contains(&"fresh_quic".to_string()), "built, switched off");
    assert!(s.punch.peers.iter().all(|p| p.fresh_quic.is_none()));
    openhydra_network::punch::set_config(PunchConfig::default());
}
