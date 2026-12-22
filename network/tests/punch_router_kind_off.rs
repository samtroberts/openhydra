// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Work item E switched off (`--punch-router-probe off`): as before it. No companion dial beside work
//! item B's, the status's `router` block is phase 0's (`unknown`, nothing else), and the switch says
//! off while `built` still lists it. A process of its own: the switches are process-wide.
//!
//! Run:  cargo test -p openhydra-network --test punch_router_kind_off

mod punch_common;

use openhydra_network::punch::PunchConfig;
use punch_common::*;
use std::time::Duration;

#[test]
fn with_the_switch_off_nothing_is_measured_and_no_companion_is_dialled() {
    setup();
    openhydra_network::punch::set_config(PunchConfig { router_probe: false, ..PunchConfig::default() });
    let dir = tempfile::tempdir().unwrap();
    let (_r1, a1, _) = start_relay_quic(dir.path());
    let d2 = dir.path().join("r2");
    std::fs::create_dir_all(&d2).unwrap();
    let (_r2, a2, _) = start_relay_quic(&d2);
    let (node, _) = node_relays(dir.path(), "node", &[&a1, &a2], false, true);
    assert!(wait_for(Duration::from_secs(30), || node.status().is_ok_and(|s| s.punch.offers.len() >= 1)), "the node is up");
    node.close_quic_v4_connections_for_tests().unwrap();
    std::thread::sleep(Duration::from_millis(300));
    node.want_fresh_quic_for_tests().unwrap();
    assert!(wait_for(Duration::from_secs(10), || node.status().is_ok_and(|s| s.punch.fresh_quic.is_some_and(|f| f.counters.dialled + f.counters.skipped > 0))), "B decided");
    std::thread::sleep(Duration::from_secs(2));
    let s = node.status().unwrap();
    assert_eq!(s.punch.fresh_quic.unwrap().counters.companions, 0, "no companion");
    let j = serde_json::to_value(&s.punch.router).unwrap();
    assert_eq!(j, serde_json::json!({"udp_mapping": "unknown", "tcp_mapping": "unknown"}), "phase 0's shape");
    assert!(!s.punch.switches.router_probe && s.punch.switches.built.contains(&"router_probe".to_string()), "{:?}", s.punch.switches);
    assert!(!log_text().contains("router kind udp="));
}
