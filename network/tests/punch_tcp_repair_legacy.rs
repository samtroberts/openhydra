// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The kill switch (`--punch-legacy`) and work item D: no TCP guard is built, so the event loop has no
//! restore machine (`HomeRepair`), so nothing can ask the relay client to prefer a connection
//! (`relay::client::Behaviour::prefer_connection` is called only for D's `Act::PreferTcp`) or move a
//! reservation. A sharing node with a reservation, on TCP and QUIC: no guard registered, no
//! `punch.tcp_repair` block, one reservation listener as before. (`--punch-tcp-repair off`:
//! `punch_tcp_repair_off.rs`.) A process of its own: the switches are process-wide.
//!
//! Run:  cargo test -p openhydra-network --test punch_tcp_repair_legacy

mod punch_common;

use openhydra_network::punch::PunchConfig;
use punch_common::*;
use std::time::Duration;

#[test]
fn with_the_kill_switch_there_is_no_tcp_guard_so_no_reservation_move() {
    setup();
    openhydra_network::punch::set_config(PunchConfig { legacy: true, ..PunchConfig::default() });
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr, _quic) = start_relay_quic(dir.path());
    let (node, _q) = node_quic(dir.path(), "node", &relay_addr, true);
    announce(&node);
    assert!(
        wait_for(Duration::from_secs(60), || node.status().is_ok_and(|s| !s.relay_reservations.is_empty())),
        "no reservation:\n{}",
        relay.log()
    );
    // Two heal ticks of D's would have passed.
    std::thread::sleep(Duration::from_secs(11));
    let me: libp2p::PeerId = node.libp2p_peer_id().to_string().parse().unwrap();
    assert!(openhydra_network::tcp_guard::registered(&me).is_none(), "no TCP guard under the kill switch");
    let s = node.status().unwrap();
    assert!(s.punch.tcp_repair.is_none(), "no D block, so no restore machine: {:?}", s.punch.tcp_repair);
    assert!(s.punch.switches.legacy && !s.punch.switches.tcp_repair, "{:?}", s.punch.switches);
    assert!(!s.relay_reservations.is_empty(), "the reservation as before: {:?}", s.relay_reservations);
}
