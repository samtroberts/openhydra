// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Work item D switched off (`--punch-tcp-repair off`): as before it. The TCP transport has no guard,
//! a home connection that had to leave from a new port stays there, and there is no
//! `punch.tcp_repair` block. A process of its own: the switches are process-wide.
//!
//! Run:  cargo test -p openhydra-network --test punch_tcp_repair_off

mod punch_common;

use openhydra_network::punch::{ManualClock, PunchConfig};
use punch_common::*;
use std::sync::Arc;
use std::time::Duration;

#[test]
fn with_the_switch_off_the_home_connection_is_left_where_it_is() {
    setup();
    openhydra_network::punch::set_config(PunchConfig { tcp_repair: false, ..PunchConfig::default() });
    let dir = tempfile::tempdir().unwrap();
    let (relay, relay_addr) = start_relay(dir.path());
    let rport = relay_port(&relay_addr);
    wait_listening(rport);
    let port = free_port();
    let mut held = hold_pair(port, ([127, 0, 0, 1], rport).into());
    let node = node_on_port(dir.path(), "node", &relay_addr, port);
    let clock = Arc::new(ManualClock::new(9_000_000));
    node.set_punch_clock_for_tests(clock.clone()).unwrap();
    assert!(wait_for(Duration::from_secs(60), || node.status().is_ok_and(|s| !s.peers.is_empty())), "not connected:\n{}", relay.log());
    assert!(held.release_by_far_side());
    // Well past every system's lock on the clock, and two heal ticks of real time.
    clock.advance_ms(200_000);
    std::thread::sleep(Duration::from_secs(11));
    let s = node.status().unwrap();
    assert!(s.punch.tcp_repair.is_none(), "no block with the switch off: {:?}", s.punch.tcp_repair);
    assert!(!s.punch.switches.tcp_repair && s.punch.switches.built.contains(&"tcp_repair".to_string()), "built, switched off: {:?}", s.punch.switches);
}
