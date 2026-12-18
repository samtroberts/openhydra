//! Paying for inference over a payment channel: x402 `batch-settlement` on Solana.
//!
//! A buyer puts USDC into a channel for one seller, once, on chain. From then on it pays by
//! signing vouchers ("this channel may pay out up to N in all"), with no transaction. The seller
//! claims the newest voucher when it chooses, for many requests at once. The channel is an account
//! of the Solana Foundation's audited payment-channels program; OpenHydra holds no one's money.
//!
//! - [`svm`]: the byte formats (addresses, the channel's address, vouchers, the channel account),
//!   each pinned to the reference implementation by a test.
//! - [`wire`]: the x402 version 2 JSON objects, and the checks that turn a peer's JSON into values
//!   this code will act on (refusals carry the specification's own error codes).
//! - [`ledger`]: keeping count on both sides: a seller accepting vouchers before it serves, a
//!   buyer signing them.
//! - [`tx`]: Solana transactions as bytes: built, signed, and read strictly.
//! - [`program`]: the program's instructions, the buyer's "open" and "top up" transactions, and
//!   the check a seller runs on one before it signs as sponsor.
//! - [`rpc`]: the few calls to a Solana node the flow needs.
//! - [`wallet`]: a Solana keypair file.
//! - [`seller`] and [`buyer`]: each side's desk on its node: opening channels, paying and being
//!   paid after each answer, claiming, closing, and saving what was counted.
//!
//! Built so far: the formats, the counting, and the chain calls, run end to end against the real
//! program on a private test chain (`chain_test`, ignored unless a test node is given). Nothing
//! here is wired into serving yet.

pub mod buyer;
pub mod ledger;
pub mod program;
pub mod rpc;
pub mod seller;
pub mod svm;
pub mod tx;
pub mod wallet;
pub mod wire;

#[cfg(test)]
pub(crate) mod chain_test;
