// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Q3a (RESTART-RESTORE-1222, 22 Dec 2026), with work item D on: an on-demand consumer that slept past
//! the 15 s bootstrap retry's deadline wakes with ONE dial to its home and one TCP connection there.
//! (Before: the wake's redial and the retry went out within 2 ms; the second left from a new port and
//! both stayed open.) `wake_home_dial_off.rs` checks that with D off the retry's second dial is still
//! there (today's behaviour, the kill switch's contract).
//!
//! In its own binary: the idle override and the log capture are process-wide.
//!
//! Run:  cargo test -p openhydra-network --test wake_home_dial

mod phase3_common;
mod wake_common;

#[test]
fn a_wake_dials_its_home_once_and_holds_one_tcp_connection_there() {
    let w = wake_common::sleep_then_wake();
    assert!(w.woke, "the wake's line: {}", w.node_log);
    assert_eq!(w.retry_dials, 0, "the retry dialled the home again while the wake's dial ran:\n{}", w.node_log);
    assert_eq!(w.connections, 1, "TCP connections the home saw from the node after the wake:\n{}", w.boot_log);
}
