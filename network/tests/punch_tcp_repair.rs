// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Work item D (the TCP repairs, on by default): a node whose connection to its home bootstrap could
//! not leave from its listening port (the address pair busy: macOS and Windows refuse the dial and the
//! node dials from a new port; Linux's libp2p-tcp moves it to a new port by itself) dials the home
//! from the listening port once the pair's lock ends, as the TCP guard's ledger sees it, and not
//! before; once the home answered on it, the new-port duplicate is closed. The test holds the pair
//! busy itself, and lets the bootstrap close it first (so the test leaves no lock of its own and needs
//! no abrupt close); the locks are waited out on the controllable clock.
//!
//! Run:  cargo test -p openhydra-network --test punch_tcp_repair

mod punch_common;

use openhydra_network::handle::NetworkHandle;
use openhydra_network::listen_port::TcpRepairStatus;
use openhydra_network::punch::ManualClock;
use punch_common::*;
use std::sync::Arc;
use std::time::Duration;

fn repair(n: &NetworkHandle) -> Option<TcpRepairStatus> {
    n.status().ok()?.punch.tcp_repair
}

/// This system's figure for a refusal with nothing in the ledger to explain it (M1, DECISIONS.md).
fn refusal_figure_s() -> u64 {
    if cfg!(target_os = "macos") {
        33
    } else if cfg!(target_os = "linux") {
        66
    } else {
        125
    }
}

#[test]
fn the_home_connection_comes_back_to_the_listening_port_when_the_lock_ends() {
    setup();
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr) = start_relay(dir.path());
    let rport = relay_port(&relay_addr);
    wait_listening(rport);
    let port = free_port();
    let mut held = hold_pair(port, ([127, 0, 0, 1], rport).into());
    let node = node_on_port(dir.path(), "node", &relay_addr, port);
    let clock = Arc::new(ManualClock::new(9_000_000));
    node.set_punch_clock_for_tests(clock.clone()).unwrap();

    // The home connection came up from another port; the repair waits for the pair's lock.
    let waiting = |r: &TcpRepairStatus| r.home.as_ref().is_some_and(|h| h.state == "waiting_lock" && !h.listening);
    assert!(wait_for(Duration::from_secs(60), || repair(&node).is_some_and(|r| waiting(&r))), "{:?}\n{}", repair(&node), relay.log());
    let r = repair(&node).unwrap();
    assert_eq!(r.listen_port_v4, Some(port));
    let home = r.home.clone().unwrap();
    let expected_why = if cfg!(target_os = "linux") { "moved_port" } else { "refused" };
    assert_eq!(home.why.as_deref(), Some(expected_why), "{r:?}");
    if cfg!(target_os = "linux") {
        assert!(r.guard.ports_moved >= 1, "libp2p-tcp's move to a new port was seen: {r:?}");
    }
    let wait_s = home.restore_in_s.unwrap();
    let fig = refusal_figure_s();
    assert!(wait_s + 3 >= fig && wait_s <= fig + 62, "the restore at the refusal + {fig} s + 1 s + 0-60 s of jitter: {wait_s} s left");
    assert_eq!(r.counters.restores_started, 0);

    // The far side ends the pair (it closes first: nothing locked on this side).
    assert!(held.release_by_far_side(), "the relay did not close the held connection");

    // 2 s before the lock's end + 1 s: still waiting.
    clock.advance_ms((wait_s - 2) * 1000);
    std::thread::sleep(Duration::from_secs(6));
    let r = repair(&node).unwrap();
    assert_eq!((r.counters.restores_started, r.home.as_ref().unwrap().state.as_str()), (0, "waiting_lock"), "{r:?}");

    // Then the dial from the listening port, and the home connection is from it again. (If the system
    // still refuses the pair, the repair backs off; the test's clock moves it along.)
    clock.advance_ms(3_000);
    let restored = wait_for(Duration::from_secs(180), || {
        let Some(r) = repair(&node) else { return false };
        if r.home.as_ref().is_some_and(|h| h.state == "waiting_lock" || h.state == "retrying") {
            clock.advance_ms(r.home.as_ref().and_then(|h| h.restore_in_s).unwrap_or(1) * 1000);
        }
        r.home.as_ref().is_some_and(|h| h.listening) && r.counters.restores_ok >= 1
    });
    assert!(restored, "{:?}\n{}", repair(&node), relay.log());
    let r = repair(&node).unwrap();
    assert!(r.counters.restores_started >= 1);
    assert!(r.book_listening_tcp_v4.unwrap_or(0) >= 1, "the address book counts a listening-port TCP connection again: {r:?}");

    // Two seconds after identify answered on it, the new-port duplicate goes.
    let closed = wait_for(Duration::from_secs(30), || {
        clock.advance_ms(1_000);
        repair(&node).is_some_and(|r| r.counters.duplicates_closed >= 1 && r.home.as_ref().is_some_and(|h| h.listening && h.state == "ok"))
    });
    assert!(closed, "{:?}", repair(&node));
    let s = node.status().unwrap();
    assert!(s.punch.switches.tcp_repair && s.punch.switches.built.contains(&"tcp_repair".to_string()), "{:?}", s.punch.switches);
    // And it stays so.
    std::thread::sleep(Duration::from_secs(6));
    let r = repair(&node).unwrap();
    assert!(r.home.as_ref().is_some_and(|h| h.listening), "{r:?}");
    assert_eq!(r.counters.restores_ok, 1, "{r:?}");
}

/// The TCP punch order (owner, 21 Dec 2026): a side whose own SYN to the exact pair went unanswered
/// within the window sends its punch dial at once; a side with none waits. Here the answering side
/// (the consumer) is given such a SYN in its ledger (a loopback SYN is always answered, so the test
/// writes it), and each side's outcome line says which order its TCP punch dials took.
#[test]
fn the_tcp_punch_order_is_decided_per_side_and_shown_in_the_outcome_lines() {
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
    let port_of = |n: &NetworkHandle| repair(n).and_then(|r| r.listen_port_v4);
    assert!(wait_for(Duration::from_secs(30), || port_of(&provider).is_some() && port_of(&consumer).is_some()));
    let (pport, cport) = (port_of(&provider).unwrap(), port_of(&consumer).unwrap());
    let guard = openhydra_network::tcp_guard::registered(&consumer_id.parse().unwrap()).expect("the consumer's TCP guard");
    let pair = (cport, std::net::SocketAddr::from(([127, 0, 0, 1], pport)));
    guard.with(|l, now| l.syn_unanswered(pair, now.saturating_sub(8_000), now));

    assert!(request(&consumer, &provider_id).is_ok(), "a request through the relay (log:\n{})", relay.log());
    assert!(
        wait_for(Duration::from_secs(30), || !outcome_lines(&consumer_id).is_empty() && !outcome_lines(&provider_id).is_empty()),
        "both sides' outcome lines:\n{}",
        log_text()
    );
    let on_provider = outcome_lines(&consumer_id)[0].clone();
    let on_consumer = outcome_lines(&provider_id)[0].clone();
    assert!(on_provider.contains("role=started result=direct transport=tcp"), "{on_provider}");
    assert!(on_consumer.contains("role=answered result=direct transport=tcp"), "{on_consumer}");
    // The answering side had one (written above, 0-30 s before its dial): it sent at once.
    assert!(on_consumer.contains(" tcp_order=first:unanswered_syn_"), "{on_consumer}");
    // The starting side had none: it waited, unless the consumer's connection was already up on the
    // pair when its dial came (on one host it can be, within milliseconds): then the ledger refused
    // that dial before any order was decided, and the line has no `tcp_order`. Never "first".
    assert!(!on_provider.contains(" tcp_order=first"), "{on_provider}");
    let (ps, cs) = (repair(&provider).unwrap(), repair(&consumer).unwrap());
    assert_eq!(ps.guard.order_first, 0, "{:?}", ps.guard);
    assert!(on_provider.contains(" tcp_order=waited:no_unanswered_syn") == (ps.guard.order_waited >= 1), "{on_provider}\n{:?}", ps.guard);
    assert!(cs.guard.order_first >= 1, "{:?}", cs.guard);
}
