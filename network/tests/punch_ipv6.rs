// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Work item F (IPv6, on by default; owner's decision 12, amended 20 Dec): of this device's IPv6
//! addresses only preferred global ones are announced, in identify (to every peer and bootstrap) and
//! in a hole punch; with `--ipv6-temporary-only` (the desktop app) only temporary ones.
//!
//! Loopback has one IPv6 address, `::1`, which no system calls temporary: so it is never announced,
//! and the tests mark it temporary with the test hook `mark_temporary_for_tests` (feature
//! `test-hooks`, only this crate's own tests; it stands for the system's flag) to see an announced
//! address and an IPv6 punch. The system queries themselves (Linux address flags, macOS address
//! flags, Windows suffix origin) are unit tests in `src/ipv6_announce.rs`, against recorded flag sets
//! and against each system's own tool.
//!
//! Run:  cargo test -p openhydra-network --test punch_ipv6

mod punch_common;

use futures::StreamExt;
use libp2p::identify;
use libp2p::swarm::SwarmEvent;
use libp2p::Multiaddr;
use openhydra_network::ipv6_announce::{mark_class_for_tests, mark_temporary_for_tests, set_temporary_only, AddrClass, V6Announce};
use openhydra_network::punch::{PunchResult, TriedResult};
use punch_common::*;
use std::net::Ipv6Addr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The tests change one process-wide mark (`::1`): one at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn ipv6_loopback_here() -> bool {
    std::net::TcpListener::bind("[::1]:0").is_ok()
}

fn has_v6(addrs: &[Multiaddr]) -> bool {
    addrs.iter().any(|a| a.to_string().starts_with("/ip6/::1/"))
}

/// A swarm with only identify, behind work item F's filter.
fn identify_swarm() -> libp2p::Swarm<V6Announce<identify::Behaviour>> {
    libp2p::SwarmBuilder::with_new_identity()
        .with_tokio()
        .with_tcp(libp2p::tcp::Config::default(), libp2p::noise::Config::new, libp2p::yamux::Config::default)
        .unwrap()
        .with_behaviour(|key| {
            V6Announce::with_switch(identify::Behaviour::new(identify::Config::new("t/1".into(), key.public()).with_push_listen_addr_updates(true)), true)
        })
        .unwrap()
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(60)))
        .build()
}

/// Decision 12 as amended (20 Dec): a command-line node sends peers its stable global IPv6 address
/// (here a confirmed external address the test gives the class "stable, preferred"); with
/// `--ipv6-temporary-only` (the desktop app) it does not; a deprecated one goes in neither.
#[test]
fn identify_sends_a_stable_global_address_by_default_and_not_with_temporary_only() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let stable: Ipv6Addr = "2001:4860:4860:9e97:5eed::1".parse().unwrap();
    let deprecated: Ipv6Addr = "2001:4860:4860:9e97:5eed::2".parse().unwrap();
    mark_class_for_tests(stable, Some(AddrClass { temporary: false, preferred: true }));
    mark_class_for_tests(deprecated, Some(AddrClass { temporary: true, preferred: false }));
    let rt = tokio::runtime::Runtime::new().unwrap();
    for temporary_only in [false, true] {
        set_temporary_only(temporary_only);
        let sent = rt.block_on(async {
            let mut a = identify_swarm();
            let mut b = identify_swarm();
            a.listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap()).unwrap();
            let a_v4 = loop {
                if let SwarmEvent::NewListenAddr { address, .. } = a.select_next_some().await {
                    break address;
                }
            };
            a.add_external_address(format!("/ip6/{stable}/tcp/4111").parse().unwrap());
            a.add_external_address(format!("/ip6/{deprecated}/tcp/4111").parse().unwrap());
            b.dial(a_v4).unwrap();
            tokio::time::timeout(Duration::from_secs(20), async {
                loop {
                    tokio::select! {
                        e = b.select_next_some() => if let SwarmEvent::Behaviour(identify::Event::Received { info, .. }) = e { return info.listen_addrs },
                        _ = a.select_next_some() => {}
                    }
                }
            })
            .await
            .expect("b identified a")
        });
        let has = |ip: &Ipv6Addr| sent.iter().any(|x| x.to_string().starts_with(&format!("/ip6/{ip}/")));
        assert_eq!(has(&stable), !temporary_only, "temporary_only={temporary_only}: {sent:?}");
        assert!(!has(&deprecated), "a deprecated address never: {sent:?}");
        assert!(sent.iter().any(|x| x.to_string().starts_with("/ip4/127.0.0.1/")), "{sent:?}");
    }
    set_temporary_only(false);
    mark_class_for_tests(stable, None);
    mark_class_for_tests(deprecated, None);
}

/// Identify sends a peer this node's IPv6 listen address only while it may be announced, and takes
/// it back (an identify push) once it may not; IPv4 listen addresses are sent as before.
#[test]
fn identify_sends_only_announceable_ipv6_listen_addresses() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if !ipv6_loopback_here() {
        eprintln!("no IPv6 loopback on this host: skipped");
        return;
    }
    mark_temporary_for_tests(Ipv6Addr::LOCALHOST, false);
    openhydra_network::ipv6_announce::set_recheck_for_tests(Duration::from_millis(200));
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let build = || {
            libp2p::SwarmBuilder::with_new_identity()
                .with_tokio()
                .with_tcp(libp2p::tcp::Config::default(), libp2p::noise::Config::new, libp2p::yamux::Config::default)
                .unwrap()
                .with_behaviour(|key| {
                    V6Announce::with_switch(
                        identify::Behaviour::new(identify::Config::new("t/1".into(), key.public()).with_push_listen_addr_updates(true)),
                        true,
                    )
                })
                .unwrap()
                .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(60)))
                .build()
        };
        let mut a = build();
        let mut b = build();
        a.listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap()).unwrap();
        a.listen_on("/ip6/::1/tcp/0".parse().unwrap()).unwrap();
        let mut a_v4: Option<Multiaddr> = None;
        let mut listening = 0;
        while listening < 2 {
            if let SwarmEvent::NewListenAddr { address, .. } = a.select_next_some().await {
                if address.to_string().starts_with("/ip4/") {
                    a_v4 = Some(address);
                }
                listening += 1;
            }
        }
        b.dial(a_v4.clone().unwrap()).unwrap();
        // b's first identify of a: IPv4 only.
        let first = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                tokio::select! {
                    e = b.select_next_some() => if let SwarmEvent::Behaviour(identify::Event::Received { info, .. }) = e { return info.listen_addrs },
                    _ = a.select_next_some() => {}
                }
            }
        })
        .await
        .expect("b identified a");
        assert!(first.iter().any(|x| Some(x) == a_v4.as_ref()), "{first:?}");
        assert!(!has_v6(&first), "::1 is not temporary: not sent ({first:?})");
        // ::1 becomes "temporary": a pushes it at its next check.
        mark_temporary_for_tests(Ipv6Addr::LOCALHOST, true);
        let pushed = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                tokio::select! {
                    e = b.select_next_some() => if let SwarmEvent::Behaviour(identify::Event::Received { info, .. }) = e { if has_v6(&info.listen_addrs) { return info.listen_addrs } },
                    _ = a.select_next_some() => {}
                }
            }
        })
        .await
        .expect("a pushed its IPv6 address once it may be announced");
        assert!(pushed.iter().any(|x| Some(x) == a_v4.as_ref()), "{pushed:?}");
        // And no longer: taken back by the next push.
        mark_temporary_for_tests(Ipv6Addr::LOCALHOST, false);
        let back = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                tokio::select! {
                    e = b.select_next_some() => if let SwarmEvent::Behaviour(identify::Event::Received { info, .. }) = e { if !has_v6(&info.listen_addrs) { return info.listen_addrs } },
                    _ = a.select_next_some() => {}
                }
            }
        })
        .await
        .expect("a pushed again without it");
        assert!(!back.is_empty());
    });
}

/// Two nodes that listen on IPv6 only (`::1`, TCP), reached through a relay over IPv4: with `::1` not
/// temporary, neither offers it (no IPv6 address in the status's offers, the reason in the status);
/// marked temporary, both offer it and the punch goes direct over IPv6.
#[test]
fn an_ipv6_punch_goes_direct_once_the_address_may_be_announced() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if !ipv6_loopback_here() {
        eprintln!("no IPv6 loopback on this host: skipped");
        return;
    }
    setup();
    mark_temporary_for_tests(Ipv6Addr::LOCALHOST, false);
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr) = start_relay(dir.path());
    let v6_node = |name: &str, provides: bool| {
        openhydra_network::handle::NetworkHandle::start(openhydra_network::node::NodeConfig {
            identity_path: dir.path().join(format!("{name}.key")),
            listen_addrs: vec![format!("/ip6/::1/tcp/{}", free_port())],
            bootstrap_peers: vec![relay_addr.clone()],
            public_relays: openhydra_network::relay::PublicRelays::Off,
            provides,
            consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
            ..openhydra_network::node::NodeConfig::default()
        })
        .unwrap()
    };
    let provider = Arc::new(v6_node("provider", true));
    let provider_id = provider.libp2p_peer_id().to_string();
    assert!(wait_for(Duration::from_secs(60), || provider.status().is_ok_and(|s| !s.relay_reservations.is_empty())), "no reservation:\n{}", relay.log());
    // Not temporary: never offered, and the status says why IPv6 is quiet.
    let s = provider.status().unwrap();
    assert!(s.listen_addrs.iter().any(|a| a.starts_with("/ip6/::1/tcp/")), "{:?}", s.listen_addrs);
    assert!(!s.punch.offers.iter().any(|o| o.addr.starts_with("/ip6/")), "{:?}", s.punch.offers);
    let v6 = s.punch.ipv6.clone().expect("the ipv6 block with F on");
    assert_eq!(v6.state, "not_listening", "loopback aside: {v6:?}");
    assert!(v6.announced.is_empty());
    assert!(s.punch.switches.ipv6 && s.punch.switches.built.contains(&"ipv6".to_string()), "{:?}", s.punch.switches);
    // Marked temporary: offered from now on.
    mark_temporary_for_tests(Ipv6Addr::LOCALHOST, true);
    assert!(
        wait_for(Duration::from_secs(10), || provider.status().is_ok_and(|s| s.punch.offers.iter().any(|o| o.addr.starts_with("/ip6/::1/tcp/")))),
        "{:?}",
        provider.status().map(|s| s.punch.offers)
    );
    announce(&provider);
    let _responder = respond_on(provider.clone());
    let consumer = v6_node("consumer", false);
    let consumer_id = consumer.libp2p_peer_id().to_string();
    assert!(request(&consumer, &provider_id).is_ok(), "a request through the relay (log:\n{})", relay.log());
    assert!(
        wait_for(Duration::from_secs(60), || punch_with(&provider, &consumer_id).is_some_and(|p| p.result == PunchResult::Direct)
            || punch_with(&consumer, &provider_id).is_some_and(|p| p.result == PunchResult::Direct)),
        "direct: provider {:?}, consumer {:?}\n{}",
        punch_with(&provider, &consumer_id),
        punch_with(&consumer, &provider_id),
        log_text()
    );
    for e in [punch_with(&provider, &consumer_id), punch_with(&consumer, &provider_id)].into_iter().flatten() {
        if e.result != PunchResult::Direct {
            continue;
        }
        assert!(e.offered_here.iter().all(|a| a.starts_with("/ip6/::1/tcp/")) && !e.offered_here.is_empty(), "{e:?}");
        assert!(e.tried.iter().any(|t| t.result == TriedResult::Connected && t.addr.starts_with("/ip6/::1/tcp/")), "the punch went over IPv6: {e:?}");
    }
    mark_temporary_for_tests(Ipv6Addr::LOCALHOST, false);
}
