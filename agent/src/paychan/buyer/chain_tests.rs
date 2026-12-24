//! The buyer desk's money paths (B2, B3, B4, G6, G7) against a real Solana node running the real
//! payment-channels program, as `chain_test` does. Ignored unless asked for: the ignore text
//! starts `needs a test Solana node`, which is how the rig finds them. Run against the rig's
//! mainnet-clone validator:
//! `OPENHYDRA_SVM_TEST_RPC=http://127.0.0.1:8899 OPENHYDRA_SVM_TEST_USDC_AUTHORITY=<the rig's
//! svm/usdc-authority.json> cargo test -p openhydra-agent --lib paychan::buyer::chain_tests -- --ignored --nocapture`.
//!
//! Every test closes every channel it opens (cooperatively, or by the forced exit). Rent and fees
//! are read from the chain, never assumed. `REFUSAL |` rows print what was refused.

use super::*;
use crate::paychan::chain_test::{addr, fresh_key, world_with, World};
use crate::paychan::chain_test_seller::{now_ms, run, url, world_usdc};
use crate::paychan::seller::{Action, Offer, Seller};
use crate::paychan::tx::{AccountMeta, Instruction};

type Node = Rpc<crate::http::ReqwestClient>;

fn node(url: &str) -> Node {
    Rpc::new(url, crate::http::ReqwestClient::new().unwrap())
}

fn refusal(name: &str, err: &str) {
    println!("REFUSAL | {name} | {err}");
}

fn seller_for(w: &World, url: &str, grace: u64, claim_at: u64, file: Option<PathBuf>) -> Seller<crate::http::ReqwestClient> {
    let offer = Offer { network: svm::NETWORK_MAINNET.into(), asset: w.mint, pay_to: Some(w.pay_to), withdraw_delay: grace, min_deposit: 100_000, claim_at };
    Seller::new(offer, Wallet::from_key(w.fee_payer.clone()), node(url), file).unwrap()
}

fn buyer_for(w: &World, url: &str, file: Option<PathBuf>) -> Buyer<crate::http::ReqwestClient> {
    Buyer::new(Wallet::from_key(w.buyer.clone()), addr(&w.voucher_key), node(url), file, svm::NETWORK_MAINNET.into(), w.mint).unwrap()
}

fn sign_with(key: &ed25519_dalek::SigningKey) -> impl Fn(&[u8]) -> Result<[u8; 64], String> + '_ {
    move |m: &[u8]| Ok(ed25519_dalek::Signer::sign(key, m).to_bytes())
}

/// Pay `charges` on `seller_id`'s channel, each counted by the seller.
fn pay(buyer: &mut Buyer<crate::http::ReqwestClient>, seller: &Seller<crate::http::ReqwestClient>, w: &World, seller_id: &str, charges: &[u64]) {
    let channel = Address::parse(&buyer.view(seller_id).unwrap().channel).unwrap();
    for charge in charges {
        let (_, total, voucher) = buyer.pay(seller_id, *charge, &sign_with(&w.voucher_key)).unwrap();
        let paid = seller.check_paid(&channel, *charge, total, &voucher, now_ms()).unwrap();
        seller.count_paid(paid).unwrap();
        buyer.paid(seller_id, total).unwrap();
    }
}

/// Close `seller_id`'s channel cooperatively.
fn close(buyer: &mut Buyer<crate::http::ReqwestClient>, seller: &Seller<crate::http::ReqwestClient>, w: &World, seller_id: &str) {
    let channel = Address::parse(&buyer.view(seller_id).unwrap().channel).unwrap();
    let answer = seller.refund(&channel, &addr(&w.voucher_key), None, now_ms());
    assert!(answer.success, "{:?}", answer.error_reason);
    buyer.refunded(seller_id, &answer).unwrap();
    assert_eq!(buyer.view(seller_id), None);
}

fn pending_in(file: &std::path::Path) -> usize {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    v["pending"].as_array().map_or(0, Vec::len)
}

/// B2 test 1: the seller lands the open and its answer is lost; the buyer finds the channel on
/// chain from its saved record, and closes it with every micro back.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC"]
fn a_lost_open_reply_is_found_on_chain_and_closed() {
    let Some(url) = url() else { return };
    let w = world_with(&url, false);
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("buyer.json");
    let seller = seller_for(&w, &url, 900, 1, None);
    let mut buyer = buyer_for(&w, &url, Some(file.clone()));
    let pending = buyer.deposit("seller", seller.requirements(), 100_000).unwrap();
    assert_eq!(pending_in(&file), 1, "saved before the payload left");
    let answer = seller.deposit(&pending.payload, now_ms());
    assert!(answer.success, "{:?}", answer.error_reason);
    drop((pending, answer)); // the reply is lost
    let Resolved::Adopted(view) = buyer.resolve("seller").unwrap() else { panic!("found on chain") };
    println!("B2 | a lost reply's channel found on chain: {}", view.channel);
    assert_eq!((view.deposit, view.state), (100_000, "open"));
    assert_eq!(pending_in(&file), 0, "no pending record left");
    pay(&mut buyer, &seller, &w, "seller", &[700]);
    close(&mut buyer, &seller, &w, "seller");
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000 - 700, "the deposit back to the micro");
}

/// B2 test 1, second run: the same lost reply, then the forced exit (no seller after the open).
#[test]
#[ignore = "needs a test Solana node and about 16 minutes: set OPENHYDRA_SVM_TEST_RPC"]
fn a_lost_open_reply_is_found_on_chain_and_left_alone() {
    let Some(url) = url() else { return };
    let w = world_with(&url, false);
    let seller = seller_for(&w, &url, 900, 1, None);
    let mut buyer = buyer_for(&w, &url, None);
    let pending = buyer.deposit("seller", seller.requirements(), 100_000).unwrap();
    let answer = seller.deposit(&pending.payload, now_ms());
    assert!(answer.success, "{:?}", answer.error_reason);
    drop((pending, answer, seller));
    assert!(matches!(buyer.resolve("seller").unwrap(), Resolved::Adopted(_)));
    let id = w.rpc.airdrop(&addr(&w.buyer), 1_000_000).unwrap();
    w.rpc.confirm(&id, std::time::Duration::from_secs(60)).unwrap();
    let sol_before = w.rpc.balance(&addr(&w.buyer)).unwrap();
    let ends = buyer.leave("seller").unwrap();
    println!("B2 | left alone; the rest comes back from {ends}");
    let started = std::time::Instant::now();
    loop {
        std::thread::sleep(std::time::Duration::from_secs(20));
        match buyer.finish_leaving("seller") {
            Ok(()) => break,
            Err(e) if e.starts_with("the grace period ends") => {}
            Err(e) => panic!("{e}"),
        }
        assert!(started.elapsed().as_secs() < 1_500, "the grace period should be over");
    }
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000, "everything back");
    println!("COST | the buyer's forced exit | {} lamports in all", sol_before - w.rpc.balance(&addr(&w.buyer)).unwrap());
}

/// B2 test 2: the buyer's process is gone between the seller's send and its answer; a new desk
/// from the file finds the channel at start.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC"]
fn a_buyer_restarted_with_a_pending_open_recovers_it() {
    let Some(url) = url() else { return };
    let w = world_with(&url, false);
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("buyer.json");
    let seller = seller_for(&w, &url, 900, 1, None);
    let mut buyer = buyer_for(&w, &url, Some(file.clone()));
    let pending = buyer.deposit("seller", seller.requirements(), 100_000).unwrap();
    let payload = pending.payload.clone();
    drop((pending, buyer));
    let answer = seller.deposit(&payload, now_ms());
    assert!(answer.success, "{:?}", answer.error_reason);
    let mut buyer = buyer_for(&w, &url, Some(file.clone()));
    let view = buyer.view("seller").expect("recovered at start");
    assert_eq!((view.deposit, view.state), (100_000, "open"));
    assert_eq!(pending_in(&file), 0);
    close(&mut buyer, &seller, &w, "seller");
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000);
}

/// B2 test 3: the seller never sends; once the blockhash's life is over (about 60–90 s) the
/// pending record is dropped, and nothing is on chain.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC"]
fn a_pending_open_that_never_landed_is_dropped_after_its_blockhash_expires() {
    let Some(url) = url() else { return };
    let w = world_with(&url, false);
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("buyer.json");
    let seller = seller_for(&w, &url, 900, 1, None);
    let mut buyer = buyer_for(&w, &url, Some(file.clone()));
    let pending = buyer.deposit("seller", seller.requirements(), 100_000).unwrap();
    let super::super::wire::Payload::Deposit { channel_config, .. } = &pending.payload.payload else { panic!() };
    let id = channel_config.check(&seller.requirements().check().unwrap()).unwrap().id;
    drop(pending);
    let started = std::time::Instant::now();
    loop {
        match buyer.resolve("seller").unwrap() {
            Resolved::Dropped => break,
            Resolved::Waiting(why) => println!("B2 | waiting: {why}"),
            other => panic!("{other:?}"),
        }
        assert!(started.elapsed().as_secs() < 300, "the blockhash should have expired");
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
    println!("B2 | dropped after {} s", started.elapsed().as_secs());
    assert_eq!(pending_in(&file), 0);
    assert_eq!(w.rpc.account(&id).unwrap(), None, "nothing on chain");
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000, "nothing moved");
}

/// B4: on mainnet (real-mint test USDC), at most 10 USDC per channel and 25 across the wallet's
/// channels; every refusal comes before a payload exists, and nothing moves.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn deposits_over_the_beta_caps_are_refused_and_nothing_moves() {
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 30_000_000) else { return };
    // The seller's own cap of 2 channels a buyer (B5) would refuse the third first: raised here, so
    // the buyer's caps are what this tests (Phase 4 run, 24 Dec).
    let seller = seller_for(&w, &url, 900, 1, None).with_limits(crate::paychan::seller::Limits { max_open_per_peer: 3, ..Default::default() });
    let mut buyer = buyer_for(&w, &url, None);
    let balances = |w: &World| (w.tokens(&addr(&w.buyer)), w.rpc.balance(&addr(&w.buyer)).unwrap(), w.rpc.balance(&addr(&w.fee_payer)).unwrap());
    let open = |buyer: &mut Buyer<crate::http::ReqwestClient>, id: &str, amount: u64| {
        let pending = buyer.deposit(id, seller.requirements(), amount).unwrap();
        let answer = seller.deposit(&pending.payload, now_ms());
        assert!(answer.success, "{:?}", answer.error_reason);
        buyer.deposited(pending, &answer).unwrap();
    };
    open(&mut buyer, "one", 10_000_000);
    let before = balances(&w);
    let err = buyer.deposit("one", seller.requirements(), 1).err().expect("refused");
    refusal("top-up past 10 USDC", &err);
    assert!(err.contains("at most 10.00 USDC"));
    assert_eq!(balances(&w), before, "nothing moved");
    open(&mut buyer, "two", 10_000_000);
    let before = balances(&w);
    let err = buyer.deposit("three", seller.requirements(), 5_000_001).err().expect("refused");
    refusal("a third channel past 25 USDC", &err);
    assert!(err.contains("25.000001"));
    assert_eq!(balances(&w), before, "nothing moved");
    open(&mut buyer, "three", 5_000_000);
    for id in ["one", "two", "three"] {
        close(&mut buyer, &seller, &w, id);
    }
    assert_eq!(w.tokens(&addr(&w.buyer)), 30_000_000, "every micro back");
}

/// Hides one account from `getAccountInfo` (what a node on another network would say of it).
struct Hiding {
    inner: crate::http::ReqwestClient,
    hidden: String,
}
impl Post for Hiding {
    fn post_json(&self, url: &str, body: &str) -> Result<String, String> {
        if body.contains("getAccountInfo") && body.contains(&self.hidden) {
            return Ok(serde_json::json!({ "jsonrpc": "2.0", "id": 1, "result": { "context": { "slot": 1 }, "value": null } }).to_string());
        }
        self.inner.post_json(url, body)
    }
}

/// B3, the buyer's side: an open channel with vouchers; a desk whose node says the channel isn't
/// there keeps the record (one read is no proof); the right node shows it again; a devnet desk on
/// the same file neither sees nor loses it; the seller is then paid in full and the buyer closes.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC"]
fn a_network_switch_with_open_channels_loses_nothing_on_the_buyer_side() {
    let Some(url) = url() else { return };
    let w = world_with(&url, false);
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("buyer.json");
    let seller = seller_for(&w, &url, 900, u64::MAX / 2, None);
    let mut buyer = buyer_for(&w, &url, Some(file.clone()));
    let pending = buyer.deposit("seller", seller.requirements(), 100_000).unwrap();
    let answer = seller.deposit(&pending.payload, now_ms());
    buyer.deposited(pending, &answer).unwrap();
    pay(&mut buyer, &seller, &w, "seller", &[100, 200, 300]);
    let channel = buyer.view("seller").unwrap().channel;
    drop(buyer);
    // A node that answers null for the channel.
    let hiding = Rpc::new(url.clone(), Hiding { inner: crate::http::ReqwestClient::new().unwrap(), hidden: channel.clone() });
    let mut blind = Buyer::new(Wallet::from_key(w.buyer.clone()), addr(&w.voucher_key), hiding, Some(file.clone()), svm::NETWORK_MAINNET.into(), w.mint).unwrap();
    blind.finish_leaving("seller").unwrap();
    blind.look_after();
    assert_eq!(blind.view("seller").map(|v| (v.state, v.spent)), Some(("closing", 600)), "kept, not forgotten");
    drop(blind);
    // The file holds the channel's description (its seeds), not its address (Phase 4 run, 24 Dec:
    // the address check was never true of this format): the record and its 600 signed are there.
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    let kept: Vec<&Value> = saved["channels"].as_array().unwrap().iter().filter(|c| c["seller"] == "seller").collect();
    assert_eq!(kept.len(), 1, "the file still holds it: {saved}");
    assert_eq!((kept[0]["signed"].as_str(), kept[0]["confirmed"].as_str()), (Some("600"), Some("600")), "with its vouchers");
    // A devnet desk on the same file: not shown, not lost.
    {
        let devnet = Rpc::new(url.clone(), crate::http::ReqwestClient::new().unwrap());
        crate::paychan::rpc::test_hooks::accept_genesis(svm::NETWORK_DEVNET, &devnet.genesis_hash().unwrap());
        let dev = Buyer::new(Wallet::from_key(w.buyer.clone()), addr(&w.voucher_key), devnet, Some(file.clone()), svm::NETWORK_DEVNET.into(), w.mint).unwrap();
        assert!(dev.views().is_empty());
        assert_eq!(dev.records_set_aside(), 1);
    }
    // The right node: it shows again.
    let mut buyer = buyer_for(&w, &url, Some(file.clone()));
    buyer.look_after();
    assert_eq!(buyer.view("seller").map(|v| (v.state, v.spent)), Some(("open", 600)));
    let id = Address::parse(&channel).unwrap();
    assert_eq!(seller.claim(&id).map(|c| c.max_claimable), Some(600), "the seller still has all three");
    close(&mut buyer, &seller, &w, "seller");
    assert_eq!(w.tokens(&w.pay_to), 600, "the seller paid in full");
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000 - 600);
}

/// G7: an offer with 48 hours of grace opens, and its channel's grace on chain is 172,800 s; one
/// with a second more is refused before signing.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC"]
fn an_open_with_48_hours_of_grace_lands_and_one_with_more_is_refused() {
    let Some(url) = url() else { return };
    let w = world_with(&url, false);
    // A seller refuses to start with more than 48 hours on mainnet (G7, the seller's side), so the
    // buyer is shown the 48-hour seller's offer with a second more (Phase 4 run, 24 Dec).
    let offer = Offer { network: svm::NETWORK_MAINNET.into(), asset: w.mint, pay_to: Some(w.pay_to), withdraw_delay: 172_801, min_deposit: 100_000, claim_at: 1 };
    let err = Seller::new(offer, Wallet::from_key(w.fee_payer.clone()), node(&url), None).err().expect("the seller refuses too");
    refusal("a seller asking 49 hours of grace", &err);
    let seller = seller_for(&w, &url, 172_800, 1, None);
    let mut long = seller.requirements().clone();
    long.extra.withdraw_delay = 172_801;
    let mut buyer = buyer_for(&w, &url, None);
    let err = buyer.deposit("seller", &long, 100_000).err().expect("refused");
    refusal("49 hours of grace", &err);
    assert!(err.contains("at most 48 hours"), "{err}");
    let pending = buyer.deposit("seller", seller.requirements(), 100_000).unwrap();
    let answer = seller.deposit(&pending.payload, now_ms());
    let view = buyer.deposited(pending, &answer).unwrap();
    let on_chain = w.rpc.channel(&Address::parse(&view.channel).unwrap()).unwrap().unwrap();
    assert_eq!((on_chain.grace_period, view.grace_secs), (172_800, 172_800));
    close(&mut buyer, &seller, &w, "seller");
}

/// G6: after the open, the buyer empties and closes its USDC account; leaving alone, the finish
/// makes it again (idempotently) and refunds with `withdraw_payer` in the same transaction; the
/// treasury gets nothing. Real-mint test USDC.
#[test]
#[ignore = "needs a test Solana node and about 17 minutes: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn a_forced_exit_with_the_buyers_usdc_account_closed_refunds_the_buyer() {
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 3_000_000) else { return };
    let token = Address::parse(svm::TOKEN_PROGRAM).unwrap();
    let treasury_ata = svm::associated_token_account(&Address::parse(program::TREASURY_OWNER_MAINNET).unwrap(), &w.mint, &token);
    let treasury_before = w.rpc.token_account(&treasury_ata).unwrap().map_or(0, |t| t.2);
    let seller = seller_for(&w, &url, 900, 1, None);
    let mut buyer = buyer_for(&w, &url, None);
    let pending = buyer.deposit("seller", seller.requirements(), 1_000_000).unwrap();
    let answer = seller.deposit(&pending.payload, now_ms());
    buyer.deposited(pending, &answer).unwrap();
    pay(&mut buyer, &seller, &w, "seller", &[1_500]);
    assert!(seller.look_after(now_ms()).iter().any(|a| matches!(a, Action::Claimed { .. })), "the seller claims the answer");
    drop(seller); // gone from here on
    let id = w.rpc.airdrop(&addr(&w.buyer), 3_000_000).unwrap();
    w.rpc.confirm(&id, std::time::Duration::from_secs(60)).unwrap();
    // Since M1 (review, 23 Dec) the leave's own transaction makes the account again if it is gone,
    // so the account is closed after the leave: the finish must make it again itself.
    buyer.leave("seller").unwrap();
    // The buyer moves its other 2 USDC away and closes its USDC account.
    let elsewhere = addr(&fresh_key());
    let ata = svm::associated_token_account(&addr(&w.buyer), &w.mint, &token);
    let mut transfer = vec![3u8];
    transfer.extend_from_slice(&2_000_000u64.to_le_bytes());
    run(&w.rpc, &w.buyer, &[], &[
        program::create_token_account(&addr(&w.buyer), &elsewhere, &w.mint, &token),
        Instruction { program: token, accounts: vec![AccountMeta::writable(ata), AccountMeta::writable(svm::associated_token_account(&elsewhere, &w.mint, &token)), AccountMeta::signer(addr(&w.buyer))], data: transfer },
        Instruction { program: token, accounts: vec![AccountMeta::writable(ata), AccountMeta::writable(addr(&w.buyer)), AccountMeta::signer(addr(&w.buyer))], data: vec![9] },
    ])
    .unwrap();
    assert_eq!(w.rpc.account(&ata).unwrap(), None, "the buyer's USDC account is closed");
    let st = buyer.leave_state("seller").unwrap();
    println!("G6 | leaving with the USDC account gone: {st:?}");
    assert_eq!((st.token_account, st.rent_lamports), ("missing", w.rpc.token_account_rent().unwrap()));
    let started = std::time::Instant::now();
    loop {
        std::thread::sleep(std::time::Duration::from_secs(20));
        match buyer.finish_leaving("seller") {
            Ok(()) => break,
            Err(e) if e.starts_with("the grace period ends") => {}
            Err(e) => panic!("{e}"),
        }
        assert!(started.elapsed().as_secs() < 1_500, "the grace period should be over");
    }
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000 - 1_500, "the refund is in the new account");
    assert_eq!(w.rpc.token_account(&treasury_ata).unwrap().map_or(0, |t| t.2), treasury_before, "nothing to the treasury");
    assert_eq!(w.tokens(&w.pay_to), 1_500);
}
