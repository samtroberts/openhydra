//! Fix round 6 (review 6, R6-1) against a real Solana node running the real payment-channels
//! program, with a buyer's node and a seller's node on this machine (`consumer::chain_pair`).
//!
//! An answer admitted on a channel and billed after its buyer's cooperative close is written off as
//! it is billed: off the key's standing first, the rest counted against the seller's day and that
//! key's and wallet's bar. Here the answer still running at the close is handed over just after it:
//! the test bills it on the seller's desk as the provider bills a hand-over (`bill_handed`), since
//! the pair's engine answers at once. The opens and closes, the vouchers and the money are real.
//!
//! Ignored unless asked for (the ignore text starts `needs a test Solana node`, which is how the
//! rig finds them). Run against the rig's validator:
//! `OPENHYDRA_SVM_TEST_RPC=http://127.0.0.1:8899 cargo test -p openhydra-agent --lib paychan::chain_test_r6 -- --ignored --nocapture`.
//! Every channel a test opens is closed by it.

use std::sync::Arc;
use std::time::Duration;

use super::chain_test_seller::{now_ms, url};
use super::svm::Address;
use crate::consumer::{chain_pair, ChannelOpen, PaidOutcome};

/// Open a channel of `amount` with the pair's seller; its id.
fn open(pair: &chain_pair::Pair, amount: u64) -> Address {
    match pair.consumer.open_channel(&pair.provider_id, amount) {
        Ok(ChannelOpen::Open(view)) => Address::parse(&view.channel).unwrap(),
        Ok(ChannelOpen::Pending(view)) => panic!("not seen on chain yet: {view:?}"),
        Err(e) => panic!("not opened: {}", e.message),
    }
}

/// One answer, paid as the gateway pays it: its charge.
fn paid_answer(pair: &chain_pair::Pair, n: u8) -> u64 {
    match pair.answer(n, "hi", 64) {
        PaidOutcome::Paid(c) => c.charge_micros,
        other => panic!("not paid: {other:?}"),
    }
}

/// R6-1, the cheater: a key that paid one answer (its standing), closes its channel with an answer
/// still running, then does it again on a second channel. The late answers are written off, its
/// standing first; no serve is admitted on the closed channel; and once its write-offs beyond what
/// it paid reach the bar (0.20 USDC a day), the seller opens no third channel for it. The money:
/// payTo has exactly the answer paid, the buyer the rest.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC"]
fn r6_1_answers_billed_after_a_cooperative_close_are_written_off_and_bar_the_key() {
    let Some(url) = url() else { return };
    let _ = tracing_subscriber::fmt().with_max_level(tracing::Level::WARN).with_test_writer().try_init();
    let pair = chain_pair::start(&url, ("50", "50"), Duration::from_secs(3600));
    let buyer = super::chain_test::addr(&pair.w.buyer);
    pair.mint_to_buyer(2_000_000);
    let provider = Arc::clone(pair.provider.as_ref().unwrap());
    let seller = provider.channel_seller().unwrap();
    let me = pair.me();
    let bar = super::seller::DEFAULT_MAX_WRITE_OFF_PER_BUYER;
    // 1. One answer paid in full: its standing.
    let c1 = open(&pair, 1_000_000);
    let charge = paid_answer(&pair, 40);
    pair.wait_spent(charge);
    assert_eq!(seller.standing(&me), charge);
    // 2. The buyer closes c1 on chain while an answer admitted on it still runs; it is handed over
    //    after the close.
    pair.consumer.close_channel(&pair.provider_id).unwrap();
    assert_eq!(seller.written_off_today(now_ms()), 0, "nothing owed at the close");
    let late = 200_000;
    seller.bill_answer(&c1, &[0x61; 16], 1_000_001, late);
    let beyond = late - charge;
    println!("R6-1 | after the close: {late} billed on c1; standing {} (was {charge}); written off today {}", seller.standing(&me), seller.written_off_today(now_ms()));
    assert_eq!(seller.standing(&me), 0, "its standing paid {charge} of it");
    assert_eq!(seller.written_off_today(now_ms()), beyond, "the rest written off");
    // No priced serve is admitted on the closed channel any more.
    assert_eq!(seller.can_pay(&me, 1, now_ms()).unwrap_err(), "open a payment channel with this provider to be served its priced models");
    // 3. A second channel (the bar not reached: {beyond} < {bar}), closed with an answer running too.
    assert!(beyond < bar);
    let c2 = open(&pair, 1_000_000);
    pair.consumer.close_channel(&pair.provider_id).unwrap();
    seller.bill_answer(&c2, &[0x62; 16], 1_000_002, 100_000);
    assert_eq!(seller.written_off_today(now_ms()), beyond + 100_000);
    // 4. Past the bar: no third channel for this key.
    let refused = pair.consumer.open_channel(&pair.provider_id, 1_000_000).err().expect("refused past the bar");
    println!("R6-1 | third open refused: {}", refused.message);
    assert!(refused.message.contains("closed owing this seller") && refused.message.contains("in the last day"), "{}", refused.message);
    // Phase 4, final run: the refused open's record is kept until the chain shows it never landed
    // (B2, as the refusal says): it is the only one left, and nothing of it is on chain.
    let left = pair.consumer.channels().unwrap();
    assert!(left.len() == 1 && left[0].state == "opening", "{left:?}");
    assert!(pair.w.rpc.channel(&Address::parse(&left[0].channel).unwrap()).unwrap().is_none(), "the refused open never landed");
    assert_eq!(pair.tokens(&pair.pay_to), charge, "payTo has the answer paid");
    assert_eq!(pair.tokens(&buyer), 3_000_000 - charge, "the buyer the rest");
    println!("R6-1 | closed: buyer {} | payTo {} | written off {}", pair.tokens(&buyer), pair.tokens(&pair.pay_to), seller.written_off_today(now_ms()));
}

/// R6-1, the honest buyer: one that paid two answers closes its channel while a third runs; the
/// third is handed over after the close. It loses that answer's cost from its standing and nothing
/// more (it keeps standing, nothing is written off), opens again and is served and paid as before.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC"]
fn r6_1_an_honest_buyer_closing_while_an_answer_runs_keeps_its_standing_less_that_answer() {
    let Some(url) = url() else { return };
    let _ = tracing_subscriber::fmt().with_max_level(tracing::Level::WARN).with_test_writer().try_init();
    let pair = chain_pair::start(&url, ("50", "50"), Duration::from_secs(3600));
    let buyer = super::chain_test::addr(&pair.w.buyer);
    pair.mint_to_buyer(2_000_000);
    let provider = Arc::clone(pair.provider.as_ref().unwrap());
    let seller = provider.channel_seller().unwrap();
    let me = pair.me();
    let c1 = open(&pair, 1_000_000);
    let charge = paid_answer(&pair, 40);
    assert_eq!(paid_answer(&pair, 41), charge);
    pair.wait_spent(2 * charge);
    assert_eq!(seller.standing(&me), 2 * charge);
    pair.consumer.close_channel(&pair.provider_id).unwrap();
    seller.bill_answer(&c1, &[0x63; 16], 1_000_003, charge);
    println!("R6-1 honest | after the close: one answer of {charge} billed on c1; standing {}", seller.standing(&me));
    assert_eq!(seller.standing(&me), charge, "less that answer's cost only");
    assert!(seller.has_paid(&me));
    assert_eq!(seller.written_off_today(now_ms()), 0);
    let _c2 = open(&pair, 1_000_000);
    assert_eq!(paid_answer(&pair, 42), charge);
    pair.wait_spent(charge);
    assert_eq!(seller.standing(&me), 2 * charge);
    pair.consumer.close_channel(&pair.provider_id).unwrap();
    assert_eq!(pair.consumer.channels().unwrap(), vec![]);
    assert_eq!(pair.tokens(&pair.pay_to), 3 * charge);
    assert_eq!(pair.tokens(&buyer), 3_000_000 - 3 * charge);
    println!("R6-1 honest | closed: buyer {} | payTo {}", pair.tokens(&buyer), pair.tokens(&pair.pay_to));
}
