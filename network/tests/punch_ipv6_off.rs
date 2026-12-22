// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Work item F switched off (`--punch-ipv6 off`; a process of its own, the switches are
//! process-wide): every IPv6 address may be announced, as before F. A node listening on `::1` offers
//! it in a hole punch (on loopback, its own listen address), and its status has no `ipv6` block.
//!
//! Run:  cargo test -p openhydra-network --test punch_ipv6_off

mod punch_common;

use openhydra_network::punch::{PunchConfig, PunchSwitches};
use punch_common::*;
use std::time::Duration;

#[test]
fn with_the_switch_off_ipv6_addresses_are_announced_as_before() {
    if std::net::TcpListener::bind("[::1]:0").is_err() {
        eprintln!("no IPv6 loopback on this host: skipped");
        return;
    }
    openhydra_network::punch::set_config(PunchConfig { ipv6: false, ..PunchConfig::default() });
    setup();
    assert!(!openhydra_network::ipv6_announce::switched_on());
    assert!(openhydra_network::ipv6_announce::announceable(&"2001:4860:4860:9e97:a1b2:c3ff:fed4:e5f6".parse().unwrap()), "any address, as before");
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr) = start_relay(dir.path());
    let node = openhydra_network::handle::NetworkHandle::start(openhydra_network::node::NodeConfig {
        identity_path: dir.path().join("n.key"),
        listen_addrs: vec![format!("/ip4/127.0.0.1/tcp/{}", free_port()), format!("/ip6/::1/tcp/{}", free_port())],
        bootstrap_peers: vec![relay_addr.clone()],
        public_relays: openhydra_network::relay::PublicRelays::Off,
        provides: true,
        consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
        ..openhydra_network::node::NodeConfig::default()
    })
    .unwrap();
    assert!(wait_for(Duration::from_secs(60), || node.status().is_ok_and(|s| !s.relay_reservations.is_empty())), "no reservation:\n{}", relay.log());
    // As before F: a host without an IPv6 route listens on no IPv6 address at all, loopback included.
    let routed = std::net::UdpSocket::bind("[::]:0").and_then(|s| s.connect("[2001:db8::1]:9")).is_ok();
    if !routed {
        let s = node.status().unwrap();
        assert!(!s.listen_addrs.iter().any(|a| a.starts_with("/ip6/")), "{:?}", s.listen_addrs);
        assert!(s.punch.ipv6.is_none());
        eprintln!("no IPv6 route on this host: the node skipped its IPv6 listen address, as before F");
        return;
    }
    assert!(
        wait_for(Duration::from_secs(10), || node.status().is_ok_and(|s| s.punch.offers.iter().any(|o| o.addr.starts_with("/ip6/::1/tcp/")))),
        "the IPv6 listen address is offered as before: {:?}",
        node.status().map(|s| s.punch.offers)
    );
    let s = node.status().unwrap();
    assert!(s.punch.ipv6.is_none(), "no ipv6 block with the switch off: {:?}", s.punch.ipv6);
    assert!(!s.punch.switches.ipv6, "{:?}", s.punch.switches);
    assert!(s.punch.switches.built.contains(&"ipv6".to_string()), "built, switched off");
    assert_eq!(s.punch.switches, PunchSwitches::from_config(&PunchConfig { ipv6: false, ..PunchConfig::default() }));
}
