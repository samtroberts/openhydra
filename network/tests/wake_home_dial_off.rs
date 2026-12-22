// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Q3a with work item D switched off (`--punch-tcp-repair off`, as `--punch-legacy`): today's
//! behaviour, bugs included (the kill switch's contract, owner 22 Dec). A consumer that slept past the
//! 15 s bootstrap retry's deadline still dials its home twice on a wake: the wake's redial and the
//! retry's. (How many of the two connect depends on the system's lock after the idle close.)
//!
//! In its own binary: the switches, the idle override and the log capture are process-wide.
//!
//! Run:  cargo test -p openhydra-network --test wake_home_dial_off

mod phase3_common;
mod wake_common;

use openhydra_network::punch::PunchConfig;

#[test]
fn with_the_switch_off_a_wake_still_dials_its_home_twice() {
    openhydra_network::punch::set_config(PunchConfig { tcp_repair: false, ..PunchConfig::default() });
    let w = wake_common::sleep_then_wake();
    assert!(w.woke, "the wake's line: {}", w.node_log);
    assert!(w.retry_dials >= 1, "today's second dial (the retry's) after the wake:\n{}", w.node_log);
}
