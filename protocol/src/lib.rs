// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! OpenHydra protocol core — pure & synchronous.
//!
//! This crate holds the protocol's logic, math, cryptography, and persistence with
//! **no async runtime, no libp2p, and no PyO3**. The `network` crate depends on it and
//! wires these into the live async/FFI node. Keeping this boundary pure means the
//! protocol can be unit-tested (and later reused, e.g. in a verifier or a CLI) without
//! standing up a swarm or a Python interpreter.
//!
//! - [`attest`] — device attestation: signed claim + P-256 verify + the A3 lift rule (ATTESTED_ENGINE_TIER_PLAN_v1 Phase 0)
//! - [`crypto_agility`] — algorithm registry: versioned wire discriminants (PQC0.1)
//! - [`model_id`] — canonical model identity & equivalence (protocol.md §4)
//! - [`router`] — provider scoring / ranking + resolve→route orchestration (§5)
//! - [`receipts`] — co-signed inference receipts, nested ed25519 (§6)
//! - [`verify`] — verification policy: reputation feedback + decay (§7)
//! - [`credit`] — give/take credit accounting + rate-cap throttle (§6, M2.3)
//! - [`store`] — persistent ledger over `redb` (§6 credit ledger, M2.3)
//! - [`weight`] — model cost-weight registry: footprint → cost-tier (credit tiering Phase 1)
//! - [`award`] — tier-award policy: max-awardable-tier curve + escrow + graduated failure (Phase 4)
//! - [`logprob`] — teacher-forced log-prob identity check: per-text MAD / honest band, aggregate cut-off (Track A2-Logprob)
//! - [`trust`] — unified trust stack: authenticity/privacy/settlement tiers + buyer policy (UNIFIED_TRUST_STACK_v1)
//! - [`refpool`] — reference registry core: signed round packs + the issue-once pool (Track A2-Logprob)
//! - [`payout`] — payout-layer earn-gate: rail-specific (crypto rate-cap / fiat escrow) + 4% fee (PAYMENTS_PLAN_v1)
//! - [`settlement`] — Solana settlement primitives: Ed25519 payout binding + voucher settlement claim (PAYMENTS_PLAN_v1 step 3)

pub mod quiet_out;
// Printing never panics in this crate (see `protocol/src/quiet_out.rs`): these shadow `std`'s print macros in every
// module declared below. Keep them above the first `mod`; `quiet_out_guard` checks it. Not in test
// builds, so the test harness still captures what tests print.
#[allow(unused_macros)]
#[cfg(not(test))]
macro_rules! print {
    ($($arg:tt)*) => { $crate::quiet_out::out(::std::format_args!($($arg)*)) };
}
#[allow(unused_macros)]
#[cfg(not(test))]
macro_rules! println {
    () => { $crate::quiet_out::out_line(::std::format_args!("")) };
    ($($arg:tt)*) => { $crate::quiet_out::out_line(::std::format_args!($($arg)*)) };
}
#[allow(unused_macros)]
#[cfg(not(test))]
macro_rules! eprint {
    ($($arg:tt)*) => { $crate::quiet_out::err(::std::format_args!($($arg)*)) };
}
#[allow(unused_macros)]
#[cfg(not(test))]
macro_rules! eprintln {
    () => { $crate::quiet_out::err_line(::std::format_args!("")) };
    ($($arg:tt)*) => { $crate::quiet_out::err_line(::std::format_args!($($arg)*)) };
}

pub mod attest;
pub mod award;
pub mod credit;
pub mod crypto_agility;
pub mod logprob;
pub mod model_id;
pub mod payout;
pub mod receipts;
pub mod refpool;
pub mod router;
pub mod settlement;
pub mod store;
pub mod trust;
pub mod verify;
pub mod weight;
