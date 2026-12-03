// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The patched libp2p-gossipsub bounds what ALL gossip send queues hold together, not only each
//! connection's (profile 30 Nov: a saturated bootstrap with 2,500 peers queued 185 MB, each queue
//! within its own 256 KB cap). Forwards past the budget are dropped and counted; control messages
//! get twice the budget, so subscriptions and meshes keep working. Its own binary: the hook sets
//! the process-wide budget while it runs.
//!
//! Run:  cargo test -p openhydra-network --test gossipsub_queue_budget

use libp2p::gossipsub::{openhydra_budget_selftest, openhydra_counters, OPENHYDRA_OVER_CONTROL, OPENHYDRA_OVER_SUBSCRIBE};

fn openhydra_counters_over() -> (usize, usize) {
    (OPENHYDRA_OVER_CONTROL.load(Relaxed), OPENHYDRA_OVER_SUBSCRIBE.load(Relaxed))
}
use std::sync::atomic::Ordering::Relaxed;

#[test]
fn all_queues_together_hold_at_most_the_budget_and_control_still_goes() {
    assert_eq!(openhydra_counters::QUEUE_BUDGET_BYTES.load(Relaxed), 64 * 1024 * 1024, "the default");
    let gauge = openhydra_counters::QUEUED_BYTES.load(Relaxed);

    // 40 peers that never read, 100 forwards of 10 KB each: each queue's own cap (256 KB) would let
    // ~10 MB through; a 1 MB budget holds it to 1 MB.
    let budget = 1024 * 1024;
    let (queued, dropped, control) = openhydra_budget_selftest(40, 100, 10 * 1024, budget);
    assert!(queued <= budget, "{queued} bytes queued, budget {budget}");
    assert!(queued > budget / 2, "the budget is used, not starved: {queued}");
    assert!(dropped > 0, "forwards past the budget are counted");
    assert_eq!(control, 40, "every peer's GRAFT still queued past the forwards' budget (control has twice it)");
    // With control's room spent too: no more GRAFTs, but every SUBSCRIBE still goes (sent once per
    // connection and never again; adversarial review 30 Nov).
    assert_eq!(openhydra_counters_over(), (0, 40), "(GRAFTs, SUBSCRIBEs) queued once control's room was spent");
    assert_eq!(openhydra_counters::QUEUED_BYTES.load(Relaxed), gauge, "the gauge returns when the handlers go");

    // Under the budget nothing is dropped by it.
    let (_, dropped, control) = openhydra_budget_selftest(4, 10, 1024, budget);
    assert_eq!((dropped, control), (0, 4));
    assert_eq!(openhydra_counters::QUEUE_BUDGET_BYTES.load(Relaxed), 64 * 1024 * 1024, "restored");
}
