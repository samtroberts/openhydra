//! The seller's limits and the chain plumbing (B5, N1, G1, G2, G3, G8) against a real Solana
//! node running the real payment-channels program, as `chain_test` does.
//!
//! Ignored unless asked for (the ignore text starts `needs a test Solana node`, which is how the
//! rig finds them). Run against the rig's mainnet-clone validator:
//! `OPENHYDRA_SVM_TEST_RPC=http://127.0.0.1:8899 OPENHYDRA_SVM_TEST_USDC_AUTHORITY=<the rig's
//! svm/usdc-authority.json> cargo test -p openhydra-agent --lib paychan::chain_test_seller -- --ignored --nocapture`.
//!
//! [`world_usdc`] builds a world on the real USDC mint (the rig holds its mint authority), so a
//! seller on "mainnet" passes G8; the others use `chain_test::world_with`'s own token. Every test
//! closes every channel it opens. Rent is read from the chain, never assumed.

use ed25519_dalek::SigningKey;

use super::chain_test::{addr, fresh_key, World};
use super::program;
use super::rpc::Rpc;
use super::svm::{self, Address};
use super::tx::{AccountMeta, Instruction, Message, Transaction};
use super::wire::{Extra, Requirements, SCHEME};

const WAIT: std::time::Duration = std::time::Duration::from_secs(60);

fn a(text: &str) -> Address {
    Address::parse(text).unwrap()
}

pub(crate) fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64
}

/// The test node's address, or None (printing why) when none is set.
pub(crate) fn url() -> Option<String> {
    let url = std::env::var("OPENHYDRA_SVM_TEST_RPC").ok();
    if url.is_none() {
        println!("OPENHYDRA_SVM_TEST_RPC isn't set: nothing run");
    }
    url
}

/// Send `ixs` paid by `payer`, signed by it and `signers`, and wait (test plumbing, no limits).
pub(crate) fn run(rpc: &Rpc<crate::http::ReqwestClient>, payer: &SigningKey, signers: &[&SigningKey], ixs: &[Instruction]) -> Result<String, String> {
    let mut tx = Transaction::unsigned(Message::compile(&addr(payer), ixs, rpc.latest_blockhash()?)?);
    tx.sign(payer)?;
    for s in signers {
        tx.sign(s)?;
    }
    let id = rpc.send(&tx)?;
    rpc.confirm(&id, WAIT)?;
    Ok(id)
}

/// A world on the real USDC mint (§3.0 of the Phase 4 test plan): fresh keys; the buyer holds
/// `usdc_micros` of test USDC, minted with the rig's mint authority (the key file named by
/// `OPENHYDRA_SVM_TEST_USDC_AUTHORITY`); the buyer's and payTo's USDC accounts exist (the treasury's
/// is cloned by the rig). The test chain counts as mainnet on this thread (the G1 test hook); the
/// mint needs no hook, being USDC. Prints one `WORLD |` row for the reconcile. None (printing why)
/// when the variable isn't set.
pub(crate) fn world_usdc(url: &str, usdc_micros: u64) -> Option<World> {
    let Ok(path) = std::env::var("OPENHYDRA_SVM_TEST_USDC_AUTHORITY") else {
        println!("OPENHYDRA_SVM_TEST_USDC_AUTHORITY isn't set: nothing run");
        return None;
    };
    let authority = super::wallet::Wallet::load(std::path::Path::new(&path)).expect("the rig's USDC authority key file");
    let rpc = Rpc::new(url, crate::http::ReqwestClient::new().unwrap());
    let (funder, fee_payer, authorizer, buyer, voucher_key) = (fresh_key(), fresh_key(), fresh_key(), fresh_key(), fresh_key());
    let pay_to = addr(&fresh_key());
    for (who, sol) in [(&funder, 10u64), (&fee_payer, 2)] {
        let id = rpc.airdrop(&addr(who), sol * 1_000_000_000).expect("the test node gives SOL");
        rpc.confirm(&id, WAIT).unwrap();
    }
    let (token, mint) = (a(svm::TOKEN_PROGRAM), a(svm::USDC_MAINNET));
    let treasury = a(program::TREASURY_OWNER_MAINNET);
    let mut ixs: Vec<Instruction> = [addr(&buyer), pay_to, treasury].iter().map(|o| program::create_token_account(&addr(&funder), o, &mint, &token)).collect();
    let mut mint_to = vec![7u8];
    mint_to.extend_from_slice(&usdc_micros.to_le_bytes());
    ixs.push(Instruction { program: token, accounts: vec![AccountMeta::writable(mint), AccountMeta::writable(svm::associated_token_account(&addr(&buyer), &mint, &token)), AccountMeta::signer(authority.address())], data: mint_to });
    run(&rpc, &funder, &[authority.key()], &ixs).expect("the USDC accounts and the buyer's test USDC");
    super::rpc::test_hooks::accept_genesis(svm::NETWORK_MAINNET, &rpc.genesis_hash().unwrap());
    // G4 and the stop switch, as `chain_test::world_with` sets them.
    super::pin::testing::use_pin_on_this_thread(Some(super::pin::testing::rig_clone_pin()));
    crate::bootstrap_list::testing::set_verdict_on_this_thread(Some(Ok(())));
    println!("WORLD | {} {} {} {}", addr(&buyer), addr(&fee_payer), pay_to, addr(&voucher_key));
    let offer = Requirements {
        scheme: SCHEME.into(),
        network: svm::NETWORK_MAINNET.into(),
        amount: "1000".into(),
        asset: mint.to_string(),
        pay_to: pay_to.to_string(),
        max_timeout_seconds: 300,
        extra: Extra { fee_payer: addr(&fee_payer).to_string(), receiver_authorizer: addr(&authorizer).to_string(), withdraw_delay: 900, token_program: svm::TOKEN_PROGRAM.into(), min_deposit: Some("1000000".into()), ..Extra::default() },
    };
    let terms = offer.check().unwrap();
    Some(World { rpc, funder, mint, fee_payer, authorizer, pay_to, buyer, voucher_key, terms })
}

// ── test plumbing: desks, a faulty node ──

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use super::buyer::Buyer;
use super::rpc::Post;
use super::seller::{Action, Limits, Offer, Seller};
use super::wallet::Wallet;

type Http = crate::http::ReqwestClient;

/// What [`Faulty`] does with one call.
pub(crate) enum Fault {
    /// Pass it to the node.
    Pass,
    /// Answer it with this JSON-RPC body (`{"result": …}`), not passing it on.
    Answer(Value),
    /// Fail it as the HTTP client would (unreachable, 503, 429 …).
    Fail(String),
}

type Rule = Box<dyn Fn(&str, &str, &Value) -> Fault + Send + Sync>;

/// A node client that can drop, rewrite or fail calls, in process (§3.0 of the test plan):
/// `rule(endpoint, method, params)` decides; every call is logged.
pub(crate) struct Faulty {
    inner: Http,
    rule: Rule,
    pub(crate) log: Mutex<Vec<(String, String, Value)>>,
}

impl Faulty {
    pub(crate) fn new(rule: impl Fn(&str, &str, &Value) -> Fault + Send + Sync + 'static) -> Arc<Faulty> {
        Arc::new(Faulty { inner: Http::new().unwrap(), rule: Box::new(rule), log: Mutex::new(Vec::new()) })
    }
    /// Every transaction sent through it (passed on or not), decoded.
    pub(crate) fn sent(&self) -> Vec<Transaction> {
        self.log.lock().unwrap().iter().filter(|c| c.1 == "sendTransaction").filter_map(|c| Transaction::from_base64(c.2[0].as_str()?).ok()).collect()
    }
}

impl Post for Arc<Faulty> {
    fn post_json(&self, url: &str, body: &str) -> Result<String, String> {
        let v: Value = serde_json::from_str(body).map_err(|e| e.to_string())?;
        let method = v["method"].as_str().unwrap_or_default().to_string();
        self.log.lock().unwrap().push((url.to_string(), method.clone(), v["params"].clone()));
        match (self.rule)(url, &method, &v["params"]) {
            Fault::Pass => self.inner.post_json(url, body),
            Fault::Answer(reply) => Ok(json!({ "jsonrpc": "2.0", "id": 1 }).as_object().cloned().map(|mut o| {
                o.extend(reply.as_object().cloned().unwrap_or_default());
                Value::Object(o).to_string()
            }).unwrap_or_default()),
            Fault::Fail(e) => Err(e),
        }
    }
}

/// A sent transaction's id as the node would answer it, without sending it.
fn dropped(params: &Value) -> Fault {
    let id = params[0].as_str().and_then(|t| Transaction::from_base64(t).ok()).map(|t| t.id()).unwrap_or_default();
    Fault::Answer(json!({ "result": id }))
}

fn offer(w: &World) -> Offer {
    Offer { network: svm::NETWORK_MAINNET.into(), asset: w.mint, pay_to: Some(w.pay_to), withdraw_delay: 900, min_deposit: 1_000_000, claim_at: 1 }
}

fn seller_with<P: Post>(w: &World, rpc: Rpc<P>, limits: Limits) -> Seller<P> {
    Seller::new(offer(w), Wallet::from_key(w.fee_payer.clone()), rpc, None).unwrap().with_limits(limits)
}

fn node(url: &str) -> Rpc<Http> {
    Rpc::new(url, Http::new().unwrap())
}

fn buyer_of(w: &World, url: &str) -> Buyer<Http> {
    Buyer::new(Wallet::from_key(w.buyer.clone()), addr(&w.voucher_key), node(url), None, svm::NETWORK_MAINNET.into(), w.mint).unwrap()
}

/// Open a channel of `amount` with `seller` through the buyer's desk, as `name`.
fn open<P: Post, Q: Post>(seller: &Seller<P>, buyer: &mut Buyer<Q>, name: &str, amount: u64) -> Result<Address, String> {
    let pending = buyer.deposit(name, seller.requirements(), amount)?;
    let answer = seller.deposit(&pending.payload, now_ms());
    let view = buyer.deposited(pending, &answer)?;
    Ok(Address::parse(&view.channel).unwrap())
}

/// Answers paid after the fact, `charges` each, counted by the seller.
fn pay<P: Post, Q: Post>(w: &World, seller: &Seller<P>, buyer: &mut Buyer<Q>, name: &str, channel: &Address, charges: &[u64]) {
    let sign = |m: &[u8]| -> Result<[u8; 64], String> { Ok(ed25519_dalek::Signer::sign(&w.voucher_key, m).to_bytes()) };
    for charge in charges {
        let (_, total, voucher) = buyer.pay(name, *charge, &sign).unwrap();
        let paid = seller.check_paid(channel, *charge, total, &voucher, now_ms()).unwrap();
        seller.count_paid(paid).unwrap();
        buyer.paid(name, total).unwrap();
    }
}

/// The buyer's cooperative close through the seller.
fn close<P: Post, Q: Post>(w: &World, seller: &Seller<P>, buyer: &mut Buyer<Q>, name: &str, channel: &Address) {
    let answer = seller.refund(channel, &addr(&w.voucher_key), None, now_ms());
    assert!(answer.success, "{:?}", answer.error_reason);
    buyer.refunded(name, &answer).unwrap();
}

/// A buyer-written top-up of `amount` on `channel_config`, with these compute-budget instructions.
fn top_up_payload<P: Post>(w: &World, seller: &Seller<P>, channel_config: &super::wire::ChannelConfig, amount: u64, budget: Vec<Instruction>) -> super::wire::PaymentPayload {
    let terms = seller.requirements().check().unwrap();
    let config = channel_config.check(&terms).unwrap();
    let mut ixs = budget;
    ixs.push(program::top_up(&config.seeds, amount, &terms.token_program));
    ixs.push(program::memo(&hex::encode(rand::random::<[u8; 16]>())));
    let mut tx = Transaction::unsigned(Message::compile(&terms.fee_payer, &ixs, w.rpc.latest_blockhash().unwrap()).unwrap());
    tx.sign(&w.buyer).unwrap();
    super::wire::PaymentPayload {
        x402_version: super::wire::X402_VERSION,
        accepted: seller.requirements().clone(),
        payload: super::wire::Payload::Deposit { channel_config: channel_config.clone(), voucher: None, authorization: None, deposit: super::wire::Deposit { amount: amount.to_string(), transaction: tx.to_base64() } },
    }
}

/// The channel description the buyer's desk keeps for `name` (as its refund request carries it).
fn config_of(buyer: &Buyer<Http>, name: &str) -> super::wire::ChannelConfig {
    match buyer.refund_request(name, None).unwrap().payload {
        super::wire::Payload::Refund { channel_config, .. } => channel_config,
        _ => unreachable!(),
    }
}

/// Mint `micros` of test USDC to `owner` (making its account), with the rig's authority.
fn fund_usdc(w: &World, owner: &Address, micros: u64) {
    let authority = super::wallet::Wallet::load(std::path::Path::new(&std::env::var("OPENHYDRA_SVM_TEST_USDC_AUTHORITY").unwrap())).unwrap();
    let token = a(svm::TOKEN_PROGRAM);
    let mut mint_to = vec![7u8];
    mint_to.extend_from_slice(&micros.to_le_bytes());
    let ixs = vec![
        program::create_token_account(&addr(&w.funder), owner, &w.mint, &token),
        Instruction { program: token, accounts: vec![AccountMeta::writable(w.mint), AccountMeta::writable(svm::associated_token_account(owner, &w.mint, &token)), AccountMeta::signer(authority.address())], data: mint_to },
    ];
    run(&w.rpc, &w.funder, &[authority.key()], &ixs).unwrap();
}

fn refusal(name: &str, err: &str) {
    println!("REFUSAL | {name} | {err}");
}

// ── B5: the seller's SOL ──

/// B5: a buyer-written top-up with a compute price over the seller's ceiling, a compute limit
/// over its own, or an amount under the smallest top-up is refused, and costs the seller
/// nothing; one at the ceiling and the minimum lands and costs exactly its fee at that price.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn a_costly_or_tiny_top_up_is_refused_and_the_seller_pays_nothing() {
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 30_000_000) else { return };
    let seller = seller_with(&w, node(&url), Limits::agent());
    let mut buyer = buyer_of(&w, &url);
    let channel = open(&seller, &mut buyer, "seller", 1_000_000).unwrap();
    let cc = config_of(&buyer, "seller");
    let ceiling = program::PRIORITY_FEE_CEILING_MICRO_LAMPORTS;
    let sol = || w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    for (what, amount, budget) in [
        ("a price over the ceiling", 1_000_000u64, vec![program::compute_unit_limit(20_000), program::compute_unit_price(ceiling + 1)]),
        ("a limit over the seller's", 1_000_000, vec![program::compute_unit_limit(program::SPONSORED_MAX_COMPUTE_UNITS + 1)]),
        ("under the smallest top-up", 999_999, vec![program::compute_unit_limit(20_000)]),
        ("a price with no limit", 1_000_000, vec![program::compute_unit_price(1)]),
    ] {
        let before = sol();
        let answer = seller.deposit(&top_up_payload(&w, &seller, &cc, amount, budget), now_ms());
        assert!(!answer.success, "{what}");
        refusal(what, answer.error_reason.as_deref().unwrap_or(""));
        assert_eq!(sol(), before, "{what}: the seller paid nothing");
    }
    assert_eq!(w.rpc.channel(&channel).unwrap().unwrap().deposit, 1_000_000, "no refused top-up landed");
    let before = sol();
    let answer = seller.deposit(&top_up_payload(&w, &seller, &cc, 1_000_000, vec![program::compute_unit_limit(40_000), program::compute_unit_price(ceiling)]), now_ms());
    assert!(answer.success, "{:?}", answer.error_reason);
    let (fee, units) = w.rpc.cost(&answer.transaction).unwrap();
    println!("COST | top-up at the ceiling | fee {fee} lamports | {units} compute units | price {ceiling} µlamports/CU on 40,000");
    assert_eq!(fee, 2 * super::rpc::LAMPORTS_PER_SIGNATURE + 4_000, "two signatures and 40,000 × 0.1 lamports");
    assert_eq!(before - sol(), fee, "the seller paid exactly the fee");
    assert_eq!(w.rpc.channel(&channel).unwrap().unwrap().deposit, 2_000_000);
    // Closed: the buyer has all of it back (the hand-made top-up included).
    let start = w.tokens(&addr(&w.buyer));
    close(&w, &seller, &mut buyer, "seller", &channel);
    assert_eq!(w.tokens(&addr(&w.buyer)), start + 2_000_000);
}

/// Phase 4, final run (fix 1): an open that runs out of compute is refused by the seller's dry run
/// with nothing signed or sent, in the validator's own words, which the buyer reads as "out of
/// compute" (`buyer::refused_for_compute`). Its limit is set low here (60,000; an open uses 70,136
/// at least); this code's own buyer asks 200,000. That open then lands with a new salt.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn an_open_out_of_compute_is_refused_by_the_dry_run_in_words_the_buyer_reads() {
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 5_000_000) else { return };
    let seller = seller_with(&w, node(&url), Limits::agent());
    let mut buyer = buyer_of(&w, &url);
    let sol = || w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    let before = sol();
    buyer.next_open_units = Some(60_000);
    let pending = buyer.deposit("seller", seller.requirements(), 1_000_000).unwrap();
    let first = buyer.built_opens[0].0;
    let answer = seller.deposit(&pending.payload, now_ms());
    let reason = answer.error_reason.clone().unwrap_or_default();
    println!("COMPUTE | the seller's refusal of an open at 60,000 units: {reason}");
    assert!(!answer.success);
    assert!(super::buyer::refused_for_compute(&reason), "read as out of compute: {reason}");
    assert_eq!(sol(), before, "nothing sent: the seller paid nothing");
    assert!(w.rpc.channel(&first).unwrap().is_none());
    assert!(buyer.deposited(pending, &answer).is_err());
    // The same buyer, after its open can't land any more (the consumer's retry waits for that), opens
    // with a new salt at this code's own limit.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(240);
    loop {
        match buyer.resolve("seller") {
            Ok(super::buyer::Resolved::Dropped) => break,
            other => assert!(std::time::Instant::now() < deadline, "the first open never expired: {other:?}"),
        }
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
    let channel = open(&seller, &mut buyer, "seller", 1_000_000).unwrap();
    let (second, units) = buyer.built_opens[1];
    assert_eq!((channel, units), (second, program::OPEN_COMPUTE_UNITS));
    assert_ne!(first, second);
    assert_eq!(w.rpc.channel(&channel).unwrap().unwrap().deposit, 1_000_000);
    close(&w, &seller, &mut buyer, "seller", &channel);
    assert_eq!(w.tokens(&addr(&w.buyer)), 5_000_000);
}

/// B5: a burst of top-ups on one channel: the first ones within the hour land, the next is
/// refused without a send, and one lands again after the window.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn a_burst_of_top_ups_is_rate_limited() {
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 30_000_000) else { return };
    let seller = seller_with(&w, node(&url), Limits { max_deposits_per_hour: 3, ..Limits::agent() });
    let mut buyer = buyer_of(&w, &url);
    let channel = open(&seller, &mut buyer, "seller", 1_000_000).unwrap();
    let t0 = now_ms();
    let top = |buyer: &mut Buyer<Http>, at: u64| {
        let pending = buyer.deposit("seller", seller.requirements(), 1_000_000).unwrap();
        let answer = seller.deposit(&pending.payload, at);
        if answer.success {
            buyer.deposited(pending, &answer).unwrap();
        }
        answer
    };
    assert!(top(&mut buyer, t0).success && top(&mut buyer, t0 + 1).success, "the open and two top-ups: three in the hour");
    let before = w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    let refused = top(&mut buyer, t0 + 2);
    assert!(!refused.success);
    refusal("a fourth deposit within the hour", refused.error_reason.as_deref().unwrap_or(""));
    assert_eq!(w.rpc.balance(&addr(&w.fee_payer)).unwrap(), before, "not sent");
    // The buyer holds a refused top-up (M4: a seller's "failed" doesn't prove it wasn't sent) until
    // its blockhash is past at finalized height; then its round drops it (Phase 4 run, 24 Dec).
    let held = std::time::Instant::now();
    loop {
        match buyer.resolve("seller").unwrap() {
            super::buyer::Resolved::Dropped => break,
            super::buyer::Resolved::Waiting(_) => {}
            other => panic!("the refused top-up was adopted: {other:?}"),
        }
        assert!(held.elapsed().as_secs() < 300, "the refused top-up's blockhash should be past by now");
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
    println!("DESK | the refused top-up's hold dropped after {} s", held.elapsed().as_secs());
    assert!(top(&mut buyer, t0 + 3_600_001).success, "after the window");
    assert_eq!(w.rpc.channel(&channel).unwrap().unwrap().deposit, 4_000_000);
    let start = w.tokens(&addr(&w.buyer));
    close(&w, &seller, &mut buyer, "seller", &channel);
    assert_eq!(w.tokens(&addr(&w.buyer)), start + 4_000_000);
}

/// B5: with a cap of 2 channels a buyer and 3 in all, buyer A's third open is refused, buyer B's
/// second too (the total), and once one closes an open goes through. A refused open costs the
/// seller nothing and puts nothing on chain.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn opens_over_the_per_peer_or_total_channel_caps_are_refused() {
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 10_000_000) else { return };
    let seller = seller_with(&w, node(&url), Limits { max_open: 3, max_open_per_peer: 2, ..Limits::agent() });
    let mut a = buyer_of(&w, &url);
    let (b_wallet, b_voucher) = (fresh_key(), fresh_key());
    fund_usdc(&w, &addr(&b_wallet), 10_000_000);
    let mut b = Buyer::new(Wallet::from_key(b_wallet.clone()), addr(&b_voucher), node(&url), None, svm::NETWORK_MAINNET.into(), w.mint).unwrap();
    let wb = World { rpc: node(&url), funder: w.funder.clone(), mint: w.mint, fee_payer: w.fee_payer.clone(), authorizer: w.authorizer.clone(), pay_to: w.pay_to, buyer: b_wallet.clone(), voucher_key: b_voucher.clone(), terms: w.terms.clone() };
    let sol = || w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    let refused_open = |buyer: &mut Buyer<Http>, name: &str, what: &str| {
        let before = sol();
        let pending = buyer.deposit(name, seller.requirements(), 1_000_000).unwrap();
        let super::wire::Payload::Deposit { channel_config, .. } = &pending.payload.payload else { unreachable!() };
        let id = channel_config.check(&seller.requirements().check().unwrap()).unwrap().id;
        let answer = seller.deposit(&pending.payload, now_ms());
        assert!(!answer.success, "{what}");
        refusal(what, answer.error_reason.as_deref().unwrap_or(""));
        assert_eq!(sol(), before, "{what}: the seller paid nothing");
        assert_eq!(w.rpc.account(&id).unwrap(), None, "{what}: nothing at the channel's address");
    };
    let a1 = open(&seller, &mut a, "s1", 1_000_000).unwrap();
    let a2 = open(&seller, &mut a, "s2", 1_000_000).unwrap();
    refused_open(&mut a, "s3", "buyer A's third");
    let b1 = open(&seller, &mut b, "s1", 1_000_000).unwrap();
    refused_open(&mut b, "s2", "buyer B's second, over the total");
    close(&w, &seller, &mut a, "s1", &a1);
    // B2: a buyer keeps an open the seller refused as pending (a "refused" doesn't prove it wasn't
    // sent) until its blockhash is past at finalized height; then its round drops it, and B may
    // open with that seller again (Phase 4 run, 24 Dec).
    let held = std::time::Instant::now();
    loop {
        match b.resolve("s2").unwrap() {
            super::buyer::Resolved::Dropped => break,
            super::buyer::Resolved::Waiting(_) => {}
            other => panic!("B's refused open was adopted: {other:?}"),
        }
        assert!(held.elapsed().as_secs() < 300, "the refused open's blockhash should be past by now");
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
    println!("DESK | B's refused open dropped after {} s", held.elapsed().as_secs());
    let b2 = open(&seller, &mut b, "s2", 1_000_000).unwrap();
    close(&w, &seller, &mut a, "s2", &a2);
    close(&wb, &seller, &mut b, "s1", &b1);
    close(&wb, &seller, &mut b, "s2", &b2);
    assert_eq!((w.tokens(&addr(&w.buyer)), w.tokens(&addr(&b_wallet))), (10_000_000, 10_000_000), "everything back");
}

/// N1: a channel idle past the seller's limit (seconds here) is closed from Open by the seller's
/// payee `settle_and_seal`, with what it owes claimed and the rest refunded; the escrow's rent
/// comes back at once, the channel account's after the open-slot window (`Reclaimed`). The seller
/// ends down by its fees only. Fix round 5 (rig run 5): its answers are billed before they are
/// paid, and pay 0.0105 in all, so the channel has paid (`MIN_STANDING`) and `idle_close_ms` is the
/// limit; a voucher for nothing billed no longer makes a channel "paying" (R5-2), so with the
/// round-4 vouchers of 300 and 450 alone it was a never-paid channel, idle from its open (R5-8).
#[test]
#[ignore = "needs a test Solana node and about 12 minutes: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn an_idle_channel_is_evicted_with_its_rent_back() {
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 5_000_000) else { return };
    let seller = seller_with(&w, node(&url), Limits { idle_close_ms: 5_000, ..Limits::agent() });
    let mut buyer = buyer_of(&w, &url);
    let sol = || w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    let start = sol();
    let channel = open(&seller, &mut buyer, "seller", 1_000_000).unwrap();
    let (first, second) = (3_000u64, 7_500u64);
    let paid = first + second;
    for (n, charge) in [(1u8, first), (2, second)] {
        seller.bill_answer(&channel, &[n; 16], u64::from(n), charge);
        pay(&w, &seller, &mut buyer, "seller", &channel, &[charge]);
    }
    assert!(paid >= super::seller::MIN_STANDING && seller.has_paid(&addr(&w.voucher_key)), "it has paid");
    assert_eq!(seller.look_after(now_ms()), vec![Action::Claimed { channel, settled: paid }]);
    std::thread::sleep(std::time::Duration::from_secs(6));
    let before = sol();
    let escrow_rent = w.rpc.rent_for(svm::TOKEN_ACCOUNT_LEN).unwrap();
    let actions = seller.look_after(now_ms());
    assert_eq!(actions, vec![Action::Evicted { channel, settled: paid }]);
    let after = sol();
    println!("COST | eviction | the seller's SOL {before} → {after}: the escrow's rent {escrow_rent} back, less the fee");
    assert_eq!(after + super::rpc::LAMPORTS_PER_SIGNATURE, before + escrow_rent, "the escrow's rent back at once (one signature's fee; the test chain's priority fees are 0)");
    assert_eq!(w.tokens(&addr(&w.buyer)), 5_000_000 - paid, "the buyer refunded exactly");
    assert_eq!(w.tokens(&w.pay_to), paid);
    assert_eq!(w.rpc.channel(&channel).unwrap().map(|c| c.status), Some(svm::ChannelStatus::Distributed));
    buyer.finish_leaving("seller").unwrap();
    assert!(buyer.views().is_empty(), "the buyer's desk forgets it too");
    let channel_rent = w.rpc.account(&channel).unwrap().unwrap().lamports;
    let started = std::time::Instant::now();
    loop {
        std::thread::sleep(std::time::Duration::from_secs(20));
        let actions = seller.look_after(now_ms());
        if actions.contains(&Action::Reclaimed { channel }) {
            break;
        }
        assert!(actions.is_empty(), "{actions:?}");
        assert!(started.elapsed().as_secs() < 1_200, "the window should have passed by now");
    }
    let end = sol();
    println!("DESK | the channel's rent {channel_rent} back after {} s; the seller's SOL {start} → {end}", started.elapsed().as_secs());
    // Fees only: the open (2 signatures), the claim (1, plus its voucher's Ed25519 precompile
    // signature, which the chain charges as a signature too: 10,000, read on the rig 24 Dec), the
    // eviction and the reclaim (1 each).
    assert_eq!(start - end, 6 * super::rpc::LAMPORTS_PER_SIGNATURE, "the seller is down by its fees only");
    // Review 7 (R7-1): kept on the desk, missing, until the miss rule forgets it (6 hours).
    assert_eq!(seller.channels().iter().map(|c| c.0).collect::<Vec<_>>(), vec![channel], "kept, missing");
}

// ── G1: the network ──

/// G1: a desk pinned to mainnet refuses the test chain (its genesis isn't mainnet's), naming both,
/// before any key signs anything; with the test chain's genesis accepted (the test hook), it
/// starts. Optionally (`OPENHYDRA_SVM_TEST_PUBLIC_READS=1`, read-only) public devnet as mainnet.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC"]
fn a_desk_refuses_an_rpc_on_another_network() {
    let Some(url) = url() else { return };
    super::rpc::test_hooks::clear();
    let usdc = a(svm::USDC_MAINNET);
    let make = || Seller::new(Offer { network: svm::NETWORK_MAINNET.into(), asset: usdc, pay_to: None, withdraw_delay: 900, min_deposit: 1_000_000, claim_at: 1 }, Wallet::from_key(fresh_key()), node(&url), None);
    let err = make().err().unwrap();
    refusal("a mainnet seller on the test chain", &err);
    assert!(err.contains("another chain") && err.contains("not mainnet"), "{err}");
    let rpc = node(&url);
    assert!(rpc.pin_network(svm::NETWORK_MAINNET).is_err());
    assert!(rpc.slot().unwrap_err().contains("not mainnet"), "nothing more is asked of it");
    super::rpc::test_hooks::accept_genesis(svm::NETWORK_MAINNET, &node(&url).genesis_hash().unwrap());
    assert!(make().is_ok(), "accepted with the test chain's own genesis as the expectation");
    super::rpc::test_hooks::clear();
    if std::env::var("OPENHYDRA_SVM_TEST_PUBLIC_READS").as_deref() == Ok("1") {
        let err = node("https://api.devnet.solana.com").pin_network(svm::NETWORK_MAINNET).unwrap_err();
        assert!(err.contains("is on devnet, not mainnet"), "{err}");
    }
}

// ── G2: landing transactions ──

/// G2: a claim whose transaction is "sent" but never forwarded is sent again while its blockhash
/// lives, reported expired (not failed) after it, and built again on a fresh blockhash, which
/// lands: the claim lands once, settled isn't doubled, and one fee is paid.
#[test]
#[ignore = "needs a test Solana node and about 3 minutes: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn a_dropped_transaction_is_resent_until_its_blockhash_expires_then_rebuilt() {
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 5_000_000) else { return };
    let dropping = Arc::new(AtomicBool::new(false));
    let first: Arc<Mutex<Option<[u8; 32]>>> = Arc::new(Mutex::new(None));
    let (d, f) = (Arc::clone(&dropping), Arc::clone(&first));
    let faulty = Faulty::new(move |_, method, params| {
        if method != "sendTransaction" || !d.load(Ordering::Relaxed) {
            return Fault::Pass;
        }
        let tx = Transaction::from_base64(params[0].as_str().unwrap()).unwrap();
        let mut first = f.lock().unwrap();
        if first.is_none_or(|h| h == tx.message.recent_blockhash) {
            *first = Some(tx.message.recent_blockhash);
            return dropped(params);
        }
        Fault::Pass
    });
    let seller = seller_with(&w, Rpc::new(url.clone(), Arc::clone(&faulty)), Limits::agent());
    let mut buyer = buyer_of(&w, &url);
    let channel = open(&seller, &mut buyer, "seller", 1_000_000).unwrap();
    pay(&w, &seller, &mut buyer, "seller", &channel, &[1_234]);
    dropping.store(true, Ordering::Relaxed);
    let before = w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    let mark = faulty.sent().len();
    let started = std::time::Instant::now();
    assert_eq!(seller.look_after(now_ms()), vec![Action::Claimed { channel, settled: 1_234 }]);
    dropping.store(false, Ordering::Relaxed);
    let sent = faulty.sent();
    let old = first.lock().unwrap().expect("the first build was dropped");
    let (dropped_sends, rebuilt): (Vec<&Transaction>, Vec<&Transaction>) = sent[mark..].iter().partition(|t| t.message.recent_blockhash == old);
    println!("DESK | the claim: {} sends of the first build dropped, then {} of a new one; {} s", dropped_sends.len(), rebuilt.len(), started.elapsed().as_secs());
    assert!(dropped_sends.len() >= 2, "sent again while its blockhash lived");
    let landed = rebuilt.first().expect("built again");
    assert!(rebuilt.iter().all(|t| t.id() == landed.id()), "one new transaction");
    let (fee, _) = w.rpc.cost(&landed.id()).unwrap();
    assert_eq!(before - w.rpc.balance(&addr(&w.fee_payer)).unwrap(), fee, "one fee");
    assert!(w.rpc.cost(&dropped_sends[0].id()).is_err(), "the dropped one never landed");
    assert_eq!(w.rpc.channel(&channel).unwrap().unwrap().settled, 1_234, "settled once");
    assert_eq!(w.tokens(&w.pay_to), 1_234);
    // The same at the lowest level: a transaction never forwarded is Expired, and costs nothing.
    let funder_sol = w.rpc.balance(&addr(&w.funder)).unwrap();
    let drop_all = Faulty::new(|_, method, params| if method == "sendTransaction" { dropped(params) } else { Fault::Pass });
    let rpc = Rpc::new(url.clone(), drop_all);
    let hash = rpc.blockhash().unwrap();
    let mut tx2 = Transaction::unsigned(Message::compile(&addr(&w.funder), &[program::memo("dropped")], hash.hash).unwrap());
    tx2.sign(&w.funder).unwrap();
    assert_eq!(rpc.send_until_landed(&tx2, Some(hash.last_valid_block_height)), super::rpc::Landing::Expired);
    assert_eq!(w.rpc.balance(&addr(&w.funder)).unwrap(), funder_sol);
    close(&w, &seller, &mut buyer, "seller", &channel);
    assert_eq!(w.tokens(&addr(&w.buyer)), 5_000_000 - 1_234);
}

/// G2: an open that lands only after 45 s (past the old fixed 40 s wait) is reported as a
/// success, once: the seller stays with it until it lands or its blockhash expires.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn a_transaction_that_lands_after_the_old_40_s_is_still_seen() {
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 5_000_000) else { return };
    let since: Arc<Mutex<Option<std::time::Instant>>> = Arc::new(Mutex::new(None));
    let s = Arc::clone(&since);
    let faulty = Faulty::new(move |_, method, params| {
        if method != "sendTransaction" {
            return Fault::Pass;
        }
        let mut since = s.lock().unwrap();
        let t = *since.get_or_insert_with(std::time::Instant::now);
        if t.elapsed() < std::time::Duration::from_secs(45) {
            dropped(params)
        } else {
            Fault::Pass
        }
    });
    let seller = seller_with(&w, Rpc::new(url.clone(), Arc::clone(&faulty)), Limits::agent());
    let mut buyer = buyer_of(&w, &url);
    let started = std::time::Instant::now();
    let pending = buyer.deposit("seller", seller.requirements(), 1_000_000).unwrap();
    let answer = seller.deposit(&pending.payload, now_ms());
    println!("DESK | the open, held back 45 s: success {} after {} s", answer.success, started.elapsed().as_secs());
    assert!(answer.success, "{:?}", answer.error_reason);
    assert!(started.elapsed().as_secs() >= 45);
    let channel = Address::parse(&buyer.deposited(pending, &answer).unwrap().channel).unwrap();
    assert_eq!(w.rpc.channel(&channel).unwrap().unwrap().deposit, 1_000_000, "one open");
    assert_eq!(w.tokens(&addr(&w.buyer)), 4_000_000);
    close(&w, &seller, &mut buyer, "seller", &channel);
    assert_eq!(w.tokens(&addr(&w.buyer)), 5_000_000);
}

/// G2: with the market's priority fee at 10,000,000 µlamports a unit, every transaction carries a
/// compute limit, and a price no higher than the shared ceiling (the one buyer-written ones are
/// held to, B5); each paid exactly signatures × 5,000 + limit × price.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn priority_fees_stay_under_the_shared_ceiling() {
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 5_000_000) else { return };
    let faulty = Faulty::new(|_, method, _| if method == "getRecentPrioritizationFees" { Fault::Answer(json!({ "result": [{ "slot": 1, "prioritizationFee": 10_000_000u64 }] })) } else { Fault::Pass });
    let seller = seller_with(&w, Rpc::new(url.clone(), Arc::clone(&faulty)), Limits::agent());
    let mut buyer = buyer_of(&w, &url);
    let channel = open(&seller, &mut buyer, "seller", 1_000_000).unwrap();
    pay(&w, &seller, &mut buyer, "seller", &channel, &[500, 500]);
    assert_eq!(seller.look_after(now_ms()), vec![Action::Claimed { channel, settled: 1_000 }]);
    close(&w, &seller, &mut buyer, "seller", &channel);
    let budget = a(program::COMPUTE_BUDGET_PROGRAM);
    let ceiling = program::PRIORITY_FEE_CEILING_MICRO_LAMPORTS;
    let mut ids = std::collections::BTreeSet::new();
    for tx in faulty.sent() {
        if !ids.insert(tx.id()) {
            continue;
        }
        let ixs: Vec<Instruction> = (0..tx.message.instructions.len()).map(|i| tx.message.instruction(i)).filter(|i| i.program == budget).collect();
        let limit = ixs.iter().find(|i| i.data[0] == 2).map(|i| u32::from_le_bytes(i.data[1..5].try_into().unwrap())).expect("a compute limit on every transaction");
        let price = ixs.iter().find(|i| i.data[0] == 3).map_or(0, |i| u64::from_le_bytes(i.data[1..9].try_into().unwrap()));
        assert!(price <= ceiling, "{price}");
        let own = tx.message.required_signatures == 1;
        if own {
            assert_eq!(price, ceiling, "the seller's own: the market's fee, capped");
        }
        let Ok((fee, units)) = w.rpc.cost(&tx.id()) else { continue };
        // The chain charges each signature an Ed25519 precompile instruction checks (a claim's
        // voucher) as it charges the transaction's own (seen on the rig, 24 Dec).
        let precompiled: u64 = (0..tx.message.instructions.len()).map(|i| tx.message.instruction(i)).filter(|i| i.program == a(program::ED25519_PROGRAM)).map(|i| u64::from(i.data[0])).sum();
        let want = (u64::from(tx.message.required_signatures) + precompiled) * super::rpc::LAMPORTS_PER_SIGNATURE + (u128::from(limit) * u128::from(price)).div_ceil(1_000_000) as u64;
        println!("COST | {} | fee {fee} lamports | {units} of {limit} compute units | price {price}", if own { "seller's own" } else { "buyer-written" });
        assert_eq!(fee, want, "to the lamport");
    }
    assert_eq!(w.tokens(&addr(&w.buyer)), 5_000_000 - 1_000);
}

// ── G3: failover ──

/// G3: with the first endpoint down (refused, 503, or 429), every step of a channel's life goes
/// through the second, with the same exact balances as the happy path.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn the_desks_fail_over_to_the_next_rpc() {
    let Some(url) = url() else { return };
    for failure in ["error sending request: connection refused", "HTTP status server error (503 Service Unavailable)", "HTTP status client error (429 Too Many Requests), Retry-After: 1"] {
        let Some(w) = world_usdc(&url, 5_000_000) else { return };
        let down = "http://down.invalid:8899/?api-key=secret";
        let faulty = Faulty::new(move |endpoint, _, _| if endpoint == down { Fault::Fail(failure.into()) } else { Fault::Pass });
        let seller = seller_with(&w, Rpc::new(format!("{down},{url}"), Arc::clone(&faulty)), Limits::agent());
        let mut buyer = Buyer::new(Wallet::from_key(w.buyer.clone()), addr(&w.voucher_key), Rpc::new(format!("{down},{url}"), Arc::clone(&faulty)), None, svm::NETWORK_MAINNET.into(), w.mint).unwrap();
        let channel = open(&seller, &mut buyer, "seller", 1_000_000).unwrap();
        pay(&w, &seller, &mut buyer, "seller", &channel, &[351, 45, 1_000]);
        assert_eq!(seller.look_after(now_ms()), vec![Action::Claimed { channel, settled: 1_396 }]);
        close(&w, &seller, &mut buyer, "seller", &channel);
        assert_eq!((w.tokens(&w.pay_to), w.tokens(&addr(&w.buyer))), (1_396, 5_000_000 - 1_396), "{failure}");
        let log = faulty.log.lock().unwrap();
        let to_down = log.iter().filter(|c| c.0 == down).count();
        println!("DESK | {failure}: {} calls, {to_down} of them to the endpoint that was down", log.len());
        assert!(to_down >= 1 && to_down < log.len() / 2, "the second endpoint took over");
    }
}

// ── G8: USDC only on mainnet ──

/// G8: a mainnet desk takes USDC and refuses another token, on the test chain (without the
/// mint hook).
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn a_mainnet_desk_takes_only_usdc() {
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 1_000_000) else { return };
    let seller = Seller::new(offer(&w), Wallet::from_key(w.fee_payer.clone()), node(&url), None);
    assert!(seller.is_ok(), "USDC");
    let other = Offer { asset: addr(&fresh_key()), ..offer(&w) };
    let err = Seller::new(other, Wallet::from_key(w.fee_payer.clone()), node(&url), None).err().unwrap();
    refusal("a mainnet desk in another token", &err);
    assert!(err.contains("only USDC"));
}

// ── G6 (seller side): the refund isn't forfeited ──

/// G6 test 2 (test plan §3.8; Cantina 3.1.4): a `distribute` on a sealed channel whose buyer
/// account can't take the refund sends that refund to the treasury, and anyone may send one. So
/// the seller's round must hold it back.
/// - Frozen (the rig holds USDC's freeze authority; on mainnet only Circle could): the buyer
///   leaves alone; the seller's round claims and seals (both safe) and holds the `distribute`,
///   round after round, with the refund still in escrow and the treasury unchanged. The buyer's
///   own finish is refused while frozen, with nothing sent; once thawed it takes the refund back
///   with `withdraw_payer`, and the seller is paid.
/// - Closed (emptied and closed by the buyer): the seller's round makes the account again in its
///   pay-out (M2), and the refund lands there.
/// Every channel is closed; the buyer's moved USDC comes back to it, so the world's holders add
/// up to what was minted.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn the_sellers_round_does_not_forfeit_a_buyers_refund() {
    use super::rpc::TokenAccountHealth;
    use super::svm::ChannelStatus;
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 3_000_000) else { return };
    let authority = Wallet::load(std::path::Path::new(&std::env::var("OPENHYDRA_SVM_TEST_USDC_AUTHORITY").unwrap())).unwrap();
    let token = a(svm::TOKEN_PROGRAM);
    let buyer_ata = svm::associated_token_account(&addr(&w.buyer), &w.mint, &token);
    let treasury_ata = svm::associated_token_account(&a(program::TREASURY_OWNER_MAINNET), &w.mint, &token);
    let treasury = || w.rpc.token_account(&treasury_ata).unwrap().map_or(0, |t| t.2);
    let treasury_before = treasury();
    let held_in = |channel: &Address| w.rpc.token_account(&svm::associated_token_account(channel, &w.mint, &token)).unwrap().map_or(0, |t| t.2);
    let health = || w.rpc.token_account_health(&buyer_ata, &addr(&w.buyer), &w.mint, &token).unwrap();
    let freeze = |code: u8| Instruction { program: token, accounts: vec![AccountMeta::writable(buyer_ata), AccountMeta::readonly(w.mint), AccountMeta::signer(authority.address())], data: vec![code] };
    let seller = seller_with(&w, node(&url), Limits::default());
    let mut buyer = buyer_of(&w, &url);
    let id = w.rpc.airdrop(&addr(&w.buyer), 100_000_000).unwrap(); // the buyer pays its own leave
    w.rpc.confirm(&id, WAIT).unwrap();

    // 1. Frozen.
    let channel = open(&seller, &mut buyer, "seller", 1_000_000).unwrap();
    pay(&w, &seller, &mut buyer, "seller", &channel, &[1_500]);
    buyer.leave("seller").unwrap();
    assert_eq!(w.rpc.channel(&channel).unwrap().map(|c| c.status), Some(ChannelStatus::Closing));
    run(&w.rpc, &w.funder, &[authority.key()], &[freeze(10)]).unwrap(); // SPL FreezeAccount
    assert_eq!(health(), TokenAccountHealth::Frozen);
    let actions = seller.look_after(now_ms());
    println!("HOLD | the seller's round on a closing channel, the buyer's account frozen: {actions:?}");
    assert!(matches!(actions.as_slice(), [Action::Held { channel: c, reason }] if *c == channel && reason.contains("sealed with 1500 claimed")), "{actions:?}");
    let sealed = w.rpc.channel(&channel).unwrap().unwrap();
    assert_eq!((sealed.status, sealed.settled, sealed.payer_withdrawn_at), (ChannelStatus::Sealed, 1_500, 0), "claimed and sealed, the refund not taken");
    assert_eq!(held_in(&channel), 1_000_000, "everything still in escrow: nothing was distributed");
    for round in 0..2 {
        std::thread::sleep(std::time::Duration::from_secs(3));
        let actions = seller.look_after(now_ms());
        println!("HOLD | round {round} after the seal: {actions:?}");
        assert!(matches!(actions.as_slice(), [Action::Held { channel: c, .. }] if *c == channel), "{actions:?}");
        assert_eq!((held_in(&channel), treasury()), (1_000_000, treasury_before), "held: the escrow keeps the refund, the treasury gets nothing");
    }
    let sol = w.rpc.balance(&addr(&w.buyer)).unwrap();
    let err = buyer.finish_leaving("seller").unwrap_err();
    refusal("the buyer's finish with its account frozen", &err);
    assert!(err.contains("frozen") && err.contains("nothing was sent"), "{err}");
    assert_eq!(w.rpc.balance(&addr(&w.buyer)).unwrap(), sol, "nothing sent, no fee");
    run(&w.rpc, &w.funder, &[authority.key()], &[freeze(11)]).unwrap(); // SPL ThawAccount
    assert_eq!(health(), TokenAccountHealth::Usable);
    buyer.finish_leaving("seller").unwrap();
    assert_eq!(w.tokens(&addr(&w.buyer)), 3_000_000 - 1_500, "every unclaimed micro-USDC back with withdraw_payer");
    let after = seller.look_after(now_ms());
    println!("HOLD | the seller's round after the buyer's withdraw: {after:?}");
    assert_eq!(w.tokens(&w.pay_to), 1_500, "the seller is paid what it claimed");
    assert_eq!(w.rpc.channel(&channel).unwrap().map(|c| c.status), Some(ChannelStatus::Distributed));
    assert_eq!((held_in(&channel), treasury()), (0, treasury_before));

    // 2. Closed: the buyer leaves, then empties and closes its account. Fix round 4 (N6): the seller
    // makes it again only for a channel that paid it at least 0.50 (rig run 4: at 700 micro it was
    // held, "paid this seller too little"), so this channel pays 0.50.
    let earned = super::seller::REMAKE_MIN_EARNED;
    let second = open(&seller, &mut buyer, "seller", 1_000_000).unwrap();
    pay(&w, &seller, &mut buyer, "seller", &second, &[earned]);
    buyer.leave("seller").unwrap();
    let stash = fresh_key();
    let stash_ata = svm::associated_token_account(&addr(&stash), &w.mint, &token);
    let rest = w.tokens(&addr(&w.buyer));
    assert_eq!(rest, 3_000_000 - 1_500 - 1_000_000);
    let transfer = |from: Address, to: Address, owner: &SigningKey, amount: u64| {
        let mut data = vec![3u8];
        data.extend_from_slice(&amount.to_le_bytes());
        Instruction { program: token, accounts: vec![AccountMeta::writable(from), AccountMeta::writable(to), AccountMeta::signer(addr(owner))], data }
    };
    run(&w.rpc, &w.funder, &[&w.buyer], &[
        program::create_token_account(&addr(&w.funder), &addr(&stash), &w.mint, &token),
        transfer(buyer_ata, stash_ata, &w.buyer, rest),
        Instruction { program: token, accounts: vec![AccountMeta::writable(buyer_ata), AccountMeta::writable(addr(&w.buyer)), AccountMeta::signer(addr(&w.buyer))], data: vec![9] }, // CloseAccount
    ])
    .unwrap();
    assert_eq!(health(), TokenAccountHealth::Missing);
    let actions = seller.look_after(now_ms());
    println!("HOLD | the seller's round on a closing channel, the buyer's account closed: {actions:?}");
    assert_eq!(actions, vec![Action::Closed { channel: second, settled: earned }], "made again and paid out (M2)");
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000 - earned, "the refund is in the account the seller made again");
    assert_eq!((held_in(&second), treasury()), (0, treasury_before), "nothing to the treasury");
    assert_eq!(w.tokens(&w.pay_to), 1_500 + earned);
    buyer.finish_leaving("seller").unwrap();
    assert!(buyer.views().is_empty(), "the buyer's desk forgets both");
    // The moved USDC back to the buyer, so the world's holders add up to what was minted.
    run(&w.rpc, &w.funder, &[&stash], &[transfer(stash_ata, buyer_ata, &stash, rest)]).unwrap();
    assert_eq!(w.tokens(&addr(&w.buyer)), 3_000_000 - 1_500 - earned);
    assert_eq!(treasury(), treasury_before, "the treasury is unchanged");
    println!("HOLD | buyer {} · payTo {} · treasury {} (unchanged)", w.tokens(&addr(&w.buyer)), w.tokens(&w.pay_to), treasury());
}

// ── Fix round 3 on the rig (run 3, 24 Dec) ──

/// F5 (fix round 3): the seller makes a buyer's USDC account again, in its own round, at most once
/// per channel and only for a channel that held at least the smallest top-up (`Limits::agent`:
/// 1.00 USDC). Fix round 4 (N6): and only for a channel that paid it at least 0.50 USDC
/// (`REMAKE_MIN_EARNED`), so channel 1 pays 0.50 (the rig's run had 700 micro). Every transaction
/// the seller sends is logged and read for an Associated Token create of the buyer's account.
/// - A channel of 1.00 that paid 0.50: the buyer leaves and closes its account; the seller's round makes it again
///   in the pay-out (one create) and the refund lands. Closed again afterwards: no second create.
/// - A channel of 0.50: the same, but nothing is made: the pay-out is held (sealed, claimed), and
///   the buyer's own `withdraw_payer` makes its account and takes the refund; the seller's next
///   round pays itself out. Nothing to the treasury; the world's holders add up.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn the_seller_makes_a_buyers_account_again_at_most_once_a_channel_and_only_for_a_real_deposit() {
    use super::rpc::TokenAccountHealth;
    use super::svm::ChannelStatus;
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 2_000_000) else { return };
    let token = a(svm::TOKEN_PROGRAM);
    let ata_program = a(svm::ASSOCIATED_TOKEN_PROGRAM);
    let buyer_ata = svm::associated_token_account(&addr(&w.buyer), &w.mint, &token);
    let treasury_ata = svm::associated_token_account(&a(program::TREASURY_OWNER_MAINNET), &w.mint, &token);
    let treasury = || w.rpc.token_account(&treasury_ata).unwrap().map_or(0, |t| t.2);
    let treasury_before = treasury();
    let health = || w.rpc.token_account_health(&buyer_ata, &addr(&w.buyer), &w.mint, &token).unwrap();
    let log = Faulty::new(|_, _, _| Fault::Pass);
    let seller = Seller::new(Offer { min_deposit: 100_000, ..offer(&w) }, Wallet::from_key(w.fee_payer.clone()), Rpc::new(url.clone(), Arc::clone(&log)), None).unwrap().with_limits(Limits::agent());
    assert_eq!(seller.limits().min_top_up, super::seller::DEFAULT_MIN_TOP_UP);
    let made = || {
        log.sent()
            .iter()
            .filter(|t| *t.message.fee_payer() == addr(&w.fee_payer))
            .filter(|t| (0..t.message.instructions.len()).map(|i| t.message.instruction(i)).any(|ix| ix.program == ata_program && ix.accounts.get(1).is_some_and(|m| m.key == buyer_ata)))
            .map(|t| t.id())
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    };
    let mut buyer = buyer_of(&w, &url);
    let id = w.rpc.airdrop(&addr(&w.buyer), 100_000_000).unwrap(); // the buyer pays its own leave
    w.rpc.confirm(&id, WAIT).unwrap();
    // The buyer's USDC goes to a stash and its account is closed; and back.
    let stash = fresh_key();
    let stash_ata = svm::associated_token_account(&addr(&stash), &w.mint, &token);
    run(&w.rpc, &w.funder, &[], &[program::create_token_account(&addr(&w.funder), &addr(&stash), &w.mint, &token)]).unwrap();
    let transfer = |from: Address, to: Address, owner: &SigningKey, amount: u64| {
        let mut data = vec![3u8];
        data.extend_from_slice(&amount.to_le_bytes());
        Instruction { program: token, accounts: vec![AccountMeta::writable(from), AccountMeta::writable(to), AccountMeta::signer(addr(owner))], data }
    };
    let close_buyer_account = || {
        let rest = w.tokens(&addr(&w.buyer));
        let mut ixs = Vec::new();
        if rest > 0 {
            ixs.push(transfer(buyer_ata, stash_ata, &w.buyer, rest));
        }
        ixs.push(Instruction { program: token, accounts: vec![AccountMeta::writable(buyer_ata), AccountMeta::writable(addr(&w.buyer)), AccountMeta::signer(addr(&w.buyer))], data: vec![9] }); // CloseAccount
        run(&w.rpc, &w.funder, &[&w.buyer], &ixs).unwrap();
        assert_eq!(health(), TokenAccountHealth::Missing);
    };
    let from_stash = |amount: u64| {
        run(&w.rpc, &w.funder, &[&stash], &[program::create_token_account(&addr(&w.funder), &addr(&w.buyer), &w.mint, &token), transfer(stash_ata, buyer_ata, &stash, amount)]).unwrap();
    };

    // 1. A channel that held 1.00 USDC.
    let first = open(&seller, &mut buyer, "s1", 1_000_000).unwrap();
    pay(&w, &seller, &mut buyer, "s1", &first, &[super::seller::REMAKE_MIN_EARNED]);
    buyer.leave("s1").unwrap();
    close_buyer_account();
    let actions = seller.look_after(now_ms());
    println!("REMADE | the seller's round, a 1.00 channel, the buyer's account closed: {actions:?}");
    assert_eq!(actions, vec![Action::Closed { channel: first, settled: 500_000 }], "made again and paid out");
    assert_eq!(made(), 1, "one create of the buyer's account");
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000 - 500_000, "the refund is in the account the seller made again");
    buyer.finish_leaving("s1").unwrap();
    // Closed again: nothing more of this channel is the seller's to pay, and no second create.
    close_buyer_account();
    for round in 0..2 {
        let actions = seller.look_after(now_ms());
        println!("REMADE | round {round} after the account was closed again: {actions:?}");
    }
    assert_eq!(made(), 1, "not made twice");
    assert_eq!(w.rpc.channel(&first).unwrap().map(|c| c.status), Some(ChannelStatus::Distributed));

    // 2. A channel that held 0.50 USDC, under the smallest top-up.
    from_stash(1_000_000);
    let second = open(&seller, &mut buyer, "s2", 500_000).unwrap();
    pay(&w, &seller, &mut buyer, "s2", &second, &[300]);
    buyer.leave("s2").unwrap();
    close_buyer_account();
    let actions = seller.look_after(now_ms());
    println!("REMADE | the seller's round, a 0.50 channel, the buyer's account closed: {actions:?}");
    assert!(matches!(actions.as_slice(), [Action::Held { channel, reason }] if *channel == second && reason.contains("less than the smallest top-up")), "{actions:?}");
    assert_eq!(made(), 1, "not made for a 0.50 channel");
    let sealed = w.rpc.channel(&second).unwrap().unwrap();
    assert_eq!((sealed.status, sealed.settled), (ChannelStatus::Sealed, 300), "claimed and sealed, the refund waiting");
    assert_eq!(treasury(), treasury_before);
    buyer.finish_leaving("s2").unwrap();
    assert_eq!(w.tokens(&addr(&w.buyer)), 500_000 - 300, "the buyer's own withdraw_payer made its account and took the refund");
    let after = seller.look_after(now_ms());
    println!("REMADE | the seller's round after the buyer's withdraw: {after:?}");
    assert_eq!(w.tokens(&w.pay_to), 500_000 + 300);
    assert_eq!(w.rpc.channel(&second).unwrap().map(|c| c.status), Some(ChannelStatus::Distributed));
    assert_eq!(made(), 1);
    // Every moved micro back to the buyer.
    let stashed = w.tokens(&addr(&stash));
    run(&w.rpc, &w.funder, &[&stash], &[transfer(stash_ata, buyer_ata, &stash, stashed)]).unwrap();
    assert_eq!(w.tokens(&addr(&w.buyer)), 2_000_000 - 500_300);
    assert_eq!(treasury(), treasury_before, "nothing to the treasury");
    println!("REMADE | buyer {} · payTo {} · treasury {} (unchanged) · buyer accounts made again by the seller: {}", w.tokens(&addr(&w.buyer)), w.tokens(&w.pay_to), treasury(), made());
}

/// F5 (fix round 3), `--channel-sol-reserve`: a seller whose wallet holds less than its SOL reserve
/// (0.05 SOL by default) plus an open's rent opens no new channel, with nothing sent; given more,
/// it opens; drained below the reserve again, it still takes a top-up, and the close goes.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn a_seller_below_its_sol_reserve_opens_no_channel_but_takes_top_ups_and_closes() {
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 3_000_000) else { return };
    // The seller's wallet: a fresh key with 0.03 SOL.
    let low = fresh_key();
    let sol = || w.rpc.balance(&addr(&low)).unwrap();
    let id = w.rpc.airdrop(&addr(&low), 30_000_000).unwrap();
    w.rpc.confirm(&id, WAIT).unwrap();
    let seller = Seller::new(offer(&w), Wallet::from_key(low.clone()), node(&url), None).unwrap().with_limits(Limits::agent());
    let reserve = seller.limits().sol_reserve;
    assert_eq!(reserve, super::seller::DEFAULT_SOL_RESERVE_LAMPORTS);
    let rent = w.rpc.open_rent().unwrap();
    println!("RESERVE | reserve {reserve} lamports, an open's rent {rent}, the wallet {}", sol());
    let mut buyer = buyer_of(&w, &url);
    // 1. Below the reserve: refused, nothing sent, nothing at the channel's address.
    let before = sol();
    let pending = buyer.deposit("s1", seller.requirements(), 1_000_000).unwrap();
    let super::wire::Payload::Deposit { channel_config, .. } = &pending.payload.payload else { unreachable!() };
    let refused_id = channel_config.check(&seller.requirements().check().unwrap()).unwrap().id;
    let answer = seller.deposit(&pending.payload, now_ms());
    let why = answer.error_reason.clone().unwrap_or_default();
    refusal("an open with the seller below its SOL reserve", &why);
    assert!(!answer.success && why.contains("low on the SOL it keeps for closing its channels"), "{why}");
    assert_eq!(sol(), before, "the seller paid nothing");
    assert_eq!(w.rpc.account(&refused_id).unwrap(), None, "nothing at the channel's address");
    // 2. Given enough (the reserve plus the rent and its fee): the open lands.
    let id = w.rpc.airdrop(&addr(&low), reserve + rent).unwrap();
    w.rpc.confirm(&id, WAIT).unwrap();
    let funded = sol();
    assert!(funded >= reserve + rent);
    let channel = open(&seller, &mut buyer, "s2", 1_000_000).unwrap();
    println!("RESERVE | opened with {funded} lamports in the wallet; {} after", sol());
    // 3. Drained to 0.01 SOL, under the reserve: a top-up still goes.
    let keep = 10_000_000u64;
    let mut data = vec![2u8, 0, 0, 0];
    data.extend_from_slice(&(sol() - keep - super::rpc::LAMPORTS_PER_SIGNATURE).to_le_bytes());
    run(&w.rpc, &low, &[], &[Instruction { program: a(program::SYSTEM_PROGRAM), accounts: vec![AccountMeta::writable_signer(addr(&low)), AccountMeta::writable(addr(&w.funder))], data }]).unwrap();
    assert_eq!(sol(), keep);
    let pending = buyer.deposit("s2", seller.requirements(), 1_000_000).unwrap();
    let answer = seller.deposit(&pending.payload, now_ms());
    assert!(answer.success, "a top-up below the reserve: {:?}", answer.error_reason);
    buyer.deposited(pending, &answer).unwrap();
    assert_eq!(w.rpc.channel(&channel).unwrap().unwrap().deposit, 2_000_000);
    // 4. The cooperative close goes too, and every micro comes back.
    let start = w.tokens(&addr(&w.buyer));
    close(&w, &seller, &mut buyer, "s2", &channel);
    assert_eq!(w.tokens(&addr(&w.buyer)), start + 2_000_000);
    assert_eq!(w.tokens(&addr(&w.buyer)), 3_000_000);
    println!("RESERVE | refused at {before} lamports, opened, topped up and closed at {keep}; the wallet now {}", sol());
}

// ── Fix round 4: the loss bound on chain (rig run 4, 24 Dec) ──

/// A world for a buyer of `wallet` and voucher `key` (the seller's as in `w`), and its desk.
fn with_keys(w: &World, url: &str, wallet: SigningKey, key: SigningKey) -> (World, Buyer<Http>) {
    let buyer = Buyer::new(Wallet::from_key(wallet.clone()), addr(&key), node(url), None, svm::NETWORK_MAINNET.into(), w.mint).unwrap();
    let world = World { rpc: node(url), funder: w.funder.clone(), mint: w.mint, fee_payer: w.fee_payer.clone(), authorizer: w.authorizer.clone(), pay_to: w.pay_to, buyer: wallet, voucher_key: key, terms: w.terms.clone() };
    (world, buyer)
}

/// A buyer of its own (a fresh wallet and voucher key) holding `usdc` of test USDC in its account.
fn stranger(w: &World, url: &str, usdc: u64) -> (World, Buyer<Http>) {
    let wallet = fresh_key();
    fund_usdc(w, &addr(&wallet), usdc);
    with_keys(w, url, wallet, fresh_key())
}

/// An open of 1.00 by `buyer` that `seller` refuses: nothing signed or sent (the seller's SOL
/// unchanged, nothing at the channel's address). The refusal's words.
fn refused_open<P: Post>(w: &World, seller: &Seller<P>, buyer: &mut Buyer<Http>, name: &str, what: &str) -> String {
    let sol = || w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    let before = sol();
    let pending = buyer.deposit(name, seller.requirements(), 1_000_000).unwrap();
    let super::wire::Payload::Deposit { channel_config, .. } = &pending.payload.payload else { unreachable!() };
    let id = channel_config.check(&seller.requirements().check().unwrap()).unwrap().id;
    let answer = seller.deposit(&pending.payload, now_ms());
    let why = answer.error_reason.clone().unwrap_or_default();
    refusal(what, &why);
    assert!(!answer.success, "{what}");
    assert_eq!(sol(), before, "{what}: the seller paid nothing");
    assert_eq!(w.rpc.account(&id).unwrap(), None, "{what}: nothing at the channel's address");
    why
}

/// Wait until `buyer`'s desk drops the open the seller refused (it holds it until its blockhash is
/// past at finalized height, B2).
fn until_dropped(buyer: &mut Buyer<Http>, name: &str) {
    let held = std::time::Instant::now();
    loop {
        match buyer.resolve(name).unwrap() {
            super::buyer::Resolved::Dropped => break,
            super::buyer::Resolved::Waiting(_) => {}
            other => panic!("the refused open was adopted: {other:?}"),
        }
        assert!(held.elapsed().as_secs() < 300, "the refused open's blockhash should be past by now");
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
    println!("DESK | the refused open's hold dropped after {} s", held.elapsed().as_secs());
}

/// Fix round 5 (R5-3, R5-9), `--channel-max-write-off-per-day` (2.00 USDC by default): past the
/// day's budget no open is refused (round 4 refused buyers that hadn't paid before); every key's
/// allowance is lowered to `--channel-max-unpaid-new` / 20 plus its standing, so a buyer keeps what
/// it paid. Only the part of a write-off past its key's standing counts. A wallet or key whose
/// channels closed owing 0.20 beyond what it had paid in a day (`max_write_off_per_buyer`) opens no
/// channel at this seller, alone. All of it kept over a restart.
/// 1. P is billed 0.025, pays 0.02 and closes owing 0.005: its standing 0.02 becomes 0.015, and
///    nothing counts against the budget (R5-9).
/// 2. X closes owing 0.15 (beyond its standing of 0), opens again, closes owing 0.05: at 0.20 its
///    wallet, its key with another wallet, and its wallet with another key are refused.
/// 3. Fresh buyers each close owing 0.45 until the day's sum reaches 2.00; a channel still open
///    counts before it closes.
/// 4. Past it: a fresh wallet and key opens, at 0.005; P's allowance is 0.005 + 0.015; a buyer
///    that closed owing 0.45 is refused.
/// 5. Restarted: the same; P's wallet with a key it never used opens at a new key's 0.005.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn past_the_days_write_off_budget_new_keys_are_served_less_and_a_buyer_owing_a_fifth_opens_no_more() {
    use super::seller::{earned_allowance, DEFAULT_MAX_UNPAID, DEFAULT_MAX_UNPAID_NEW, DEFAULT_MAX_WRITE_OFF_PER_BUYER, DEFAULT_MAX_WRITE_OFF_PER_DAY, DEGRADED_DIVISOR};
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 3_000_000) else { return };
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("seller.json");
    let start_seller = || Seller::new(offer(&w), Wallet::from_key(w.fee_payer.clone()), node(&url), Some(state.clone())).unwrap().with_limits(Limits::agent());
    let seller = start_seller();
    assert_eq!((seller.limits().max_write_off_per_day, seller.limits().max_write_off_per_buyer), (DEFAULT_MAX_WRITE_OFF_PER_DAY, DEFAULT_MAX_WRITE_OFF_PER_BUYER));
    assert_eq!(DEFAULT_MAX_WRITE_OFF_PER_BUYER, 200_000);
    // What a key may owe at the agent's defaults (1.00, 0.10), and its parts.
    let allowance = |s: &Seller<Http>, key: &Address| {
        let a = s.allowance(key, DEFAULT_MAX_UNPAID, Some(DEFAULT_MAX_UNPAID_NEW), now_ms());
        (a.amount, a.standing, a.lowered)
    };
    let low = DEFAULT_MAX_UNPAID_NEW / DEGRADED_DIVISOR;
    let probe = addr(&fresh_key()); // a key this seller has never seen
    assert_eq!(allowance(&seller, &probe), (DEFAULT_MAX_UNPAID_NEW, 0, false));

    // 1. P: billed 25,000, pays 20,000, closes owing 5,000.
    let pk = addr(&w.voucher_key);
    let mut p = buyer_of(&w, &url);
    let p1 = open(&seller, &mut p, "p1", 1_000_000).unwrap();
    seller.bill_answer(&p1, &[1; 16], 1, 25_000);
    pay(&w, &seller, &mut p, "p1", &p1, &[20_000]);
    assert_eq!((seller.standing(&pk), seller.standing(&addr(&w.buyer))), (20_000, 20_000), "standing: what vouchers paid of what was billed");
    close(&w, &seller, &mut p, "p1", &p1);
    assert_eq!((seller.standing(&pk), seller.standing(&addr(&w.buyer))), (15_000, 15_000), "a close owing 5,000 takes 5,000 off what it paid (R5-9)");
    assert_eq!(seller.written_off_today(now_ms()), 0, "within its standing: nothing against the day's budget");
    assert!(seller.has_paid(&pk));
    assert_eq!(allowance(&seller, &pk), (earned_allowance(DEFAULT_MAX_UNPAID, DEFAULT_MAX_UNPAID_NEW, 15_000), 15_000, false));
    println!("WRITEOFF | P billed 25000, paid 20000, closed owing 5000: standing 15000, written off in the day 0, allowance {:?}", allowance(&seller, &pk));

    // 2. X: closes owing 0.15, opens again, closes owing 0.05: barred at 0.20.
    let (wx, mut x) = stranger(&w, &url, 1_000_000);
    let x1 = open(&seller, &mut x, "x1", 1_000_000).unwrap();
    seller.bill_answer(&x1, &[0x21; 16], 2, 150_000);
    close(&wx, &seller, &mut x, "x1", &x1);
    assert_eq!(seller.written_off_today(now_ms()), 150_000);
    let x2 = open(&seller, &mut x, "x2", 1_000_000).expect("0.15 beyond what it paid is under the 0.20 bar");
    seller.bill_answer(&x2, &[0x22; 16], 3, 50_000);
    close(&wx, &seller, &mut x, "x2", &x2);
    assert_eq!(seller.written_off_today(now_ms()), 200_000);
    assert_eq!(wx.tokens(&addr(&wx.buyer)), 1_000_000, "refunded in full both times: the loss is the seller's");
    let why = refused_open(&wx, &seller, &mut x, "x3", "a wallet and key whose channels closed owing 0.20 beyond what they paid");
    assert!(why.contains("channels of this wallet closed owing this seller 0.20 USDC in the last day, more than it had paid it, so this seller opens no channel for it until a day after; try another provider"), "{why}");
    let other = fresh_key();
    fund_usdc(&w, &addr(&other), 1_000_000);
    let (wxk, mut x_key) = with_keys(&w, &url, other.clone(), wx.voucher_key.clone());
    let why = refused_open(&wxk, &seller, &mut x_key, "xk", "X's key with a wallet it never used");
    assert!(why.contains("channels of this node key closed owing this seller 0.20 USDC in the last day"), "{why}");
    let (wxw, mut x_wallet) = with_keys(&w, &url, wx.buyer.clone(), fresh_key());
    let why = refused_open(&wxw, &seller, &mut x_wallet, "xw", "X's wallet with a key it never used");
    assert!(why.contains("channels of this wallet closed owing this seller 0.20 USDC in the last day"), "{why}");

    // 3. Fresh buyers: each opens 1.00, is billed 0.45 it never pays, and closes.
    let owed = 450_000u64;
    let mut strangers = Vec::new();
    while seller.written_off_today(now_ms()) < DEFAULT_MAX_WRITE_OFF_PER_DAY {
        let (ws, mut b) = stranger(&w, &url, 1_000_000);
        let ch = open(&seller, &mut b, "s", 1_000_000).expect("a fresh buyer opens");
        let before = seller.written_off_today(now_ms());
        seller.bill_answer(&ch, &[0x40 + strangers.len() as u8; 16], 10 + strangers.len() as u64, owed);
        assert_eq!(seller.billed_and_paid(&ch), (owed, 0));
        // R5-3: what a key owes now past its standing counts before its channel closes.
        assert_eq!(allowance(&seller, &probe).2, before + owed >= DEFAULT_MAX_WRITE_OFF_PER_DAY, "open channels count: {before} + {owed}");
        close(&ws, &seller, &mut b, "s", &ch);
        assert_eq!(ws.tokens(&addr(&ws.buyer)), 1_000_000, "refunded in full");
        strangers.push(ws);
        println!("WRITEOFF | fresh buyer {} closed owing {owed} ({ch}): written off in the day {}", strangers.len(), seller.written_off_today(now_ms()));
        assert!(strangers.len() < 10);
    }
    let lost = seller.written_off_today(now_ms());
    assert_eq!((strangers.len(), lost), (4, 200_000 + 4 * owed), "X's 0.20 and four closes of 0.45 reach 2.00");

    // 4. Past the budget: opens go on, at lowered allowances.
    assert_eq!(allowance(&seller, &probe), (low, 0, true), "a new key: 0.10 / 20");
    assert_eq!(allowance(&seller, &pk), (low + 15_000, 15_000, true), "P keeps what it paid");
    let (wf, mut fresh) = stranger(&w, &url, 1_000_000);
    let f = open(&seller, &mut fresh, "f", 1_000_000).expect("past the day's budget an open isn't refused (round 4 refused it)");
    assert_eq!(allowance(&seller, &addr(&wf.voucher_key)), (low, 0, true));
    close(&wf, &seller, &mut fresh, "f", &f);
    let (ws0, mut s0) = with_keys(&w, &url, strangers[0].buyer.clone(), strangers[0].voucher_key.clone());
    let why = refused_open(&ws0, &seller, &mut s0, "s-again", "a buyer that closed owing 0.45 beyond what it paid");
    assert!(why.contains("channels of this wallet closed owing this seller 0.45 USDC in the last day"), "{why}");
    println!("WRITEOFF | past the budget ({lost}): a fresh buyer opened {f} at {low}; P's allowance {:?}", allowance(&seller, &pk));

    // 5. The seller restarts: the same.
    drop(seller);
    let seller = start_seller();
    assert_eq!(seller.written_off_today(now_ms()), lost, "kept over a restart");
    assert_eq!(seller.standing(&pk), 15_000);
    // The agent's first round after a restart (every minute) reads each channel again. Before it, a
    // channel closed before the restart counts as open (`open_counts` takes a channel not read yet as
    // live): rig run 5 found X refused for "2 channels open" here, a product finding of its own.
    let round = seller.look_after(now_ms());
    println!("WRITEOFF | the restarted seller's first round: {round:?}");
    assert_eq!(allowance(&seller, &probe), (low, 0, true));
    let (wx2, mut x_again) = with_keys(&w, &url, wx.buyer.clone(), wx.voucher_key.clone());
    let why = refused_open(&wx2, &seller, &mut x_again, "x4", "X after the seller's restart");
    assert!(why.contains("channels of this wallet closed owing this seller 0.20 USDC"), "{why}");
    let (wp, mut p_wallet) = with_keys(&w, &url, w.buyer.clone(), fresh_key());
    let c1 = open(&seller, &mut p_wallet, "pw", 1_000_000).expect("P's wallet with a key it never used opens");
    assert_eq!(allowance(&seller, &addr(&wp.voucher_key)), (low, 0, true), "a wallet's standing doesn't lend to a new key");
    close(&wp, &seller, &mut p_wallet, "pw", &c1);
    assert_eq!(seller.written_off_today(now_ms()), lost, "that one closed owing nothing");
    assert_eq!((w.tokens(&addr(&w.buyer)), w.tokens(&addr(&other)), w.tokens(&w.pay_to), wx.tokens(&addr(&wx.buyer)), wf.tokens(&addr(&wf.buyer))), (3_000_000 - 20_000, 1_000_000, 20_000, 1_000_000, 1_000_000));
    for ws in &strangers {
        assert_eq!(ws.tokens(&addr(&ws.buyer)), 1_000_000);
    }
    println!("WRITEOFF | P {} · payTo {} · X {} · four fresh buyers 1,000,000 each · the buyer past the budget {} · written off {lost}", w.tokens(&addr(&w.buyer)), w.tokens(&w.pay_to), wx.tokens(&addr(&wx.buyer)), wf.tokens(&addr(&wf.buyer)));
}

/// Fix round 5 (R5-8), `--channel-idle-close-unpaid-secs` (3,600 by default): a channel that never
/// paid is closed an hour after its last priced answer asked or billed (round 4: after it opened).
/// U is billed 2,000 twenty minutes after it opened (the bill's time is given and the round's clock
/// moved; the chain is real), pays 1 micro (a voucher short of the bill: it never paid), and tops up
/// half an hour in; neither moves its clock. P is billed 0.02 and pays it (it has paid). An hour
/// after U opened the round closes nothing (round 4 closed U there); 3,599 s after U's bill nothing
/// either; 3,600 s after, it closes U, refunding all but the micro, the escrow's rent back at once,
/// and leaves P. The write-off is the 1,999 owed less the 1 U paid (R5-3). With the flag at 30 s (a
/// second seller), a channel with nothing asked is closed 30 s after it opened, in real time. Both
/// channels' rent comes back after the open-slot window.
#[test]
#[ignore = "needs a test Solana node and about 12 minutes: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn a_channel_that_never_paid_is_closed_by_its_seller_an_hour_after_its_last_answer_with_its_rent_back() {
    use super::svm::ChannelStatus;
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 3_000_000) else { return };
    let seller = seller_with(&w, node(&url), Limits::agent());
    assert_eq!(seller.limits().idle_close_unpaid_ms, super::seller::DEFAULT_IDLE_CLOSE_UNPAID_MS);
    let sol = || w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    let start_sol = sol();
    let evicted = |actions: &[Action]| actions.iter().any(|a| matches!(a, Action::Evicted { .. }));
    // U: billed 2,000 twenty minutes in, a voucher of 1 micro, a top-up "half an hour" in.
    let mut u = buyer_of(&w, &url);
    let before_open = now_ms();
    let cu = open(&seller, &mut u, "u", 1_000_000).unwrap();
    let after_open = now_ms();
    let billed_at = before_open + 1_200_000;
    seller.bill_answer_at(&cu, &[7; 16], 1, 2_000, billed_at);
    pay(&w, &seller, &mut u, "u", &cu, &[1]);
    assert_eq!(seller.billed_and_paid(&cu), (2_000, 1));
    assert_eq!(seller.standing(&addr(&w.voucher_key)), 1, "1 micro paid of what was billed");
    let pending = u.deposit("u", seller.requirements(), 1_000_000).unwrap();
    let answer = seller.deposit(&pending.payload, before_open + 1_800_000);
    assert!(answer.success, "{:?}", answer.error_reason);
    u.deposited(pending, &answer).unwrap();
    // P: billed 0.02, paid 0.02.
    let paid = 2 * super::seller::MIN_STANDING;
    let (wp, mut p) = stranger(&w, &url, 1_000_000);
    let cp = open(&seller, &mut p, "p", 1_000_000).unwrap();
    seller.bill_answer(&cp, &[8; 16], 2, paid);
    pay(&wp, &seller, &mut p, "p", &cp, &[paid]);
    assert!(seller.has_paid(&addr(&wp.voucher_key)));
    // An hour after U opened: nothing (its last answer was billed 40 minutes before).
    let actions = seller.look_after(after_open + 3_600_000);
    println!("IDLE | round an hour after U opened, 40 minutes after its bill: {actions:?}");
    assert!(!evicted(&actions), "R5-8: counted from the last answer, not the open: {actions:?}");
    // Just under an hour after U's bill: claims only.
    let actions = seller.look_after(billed_at + 3_599_000);
    println!("IDLE | round 3,599 s after U's bill: {actions:?}");
    assert!(!evicted(&actions), "{actions:?}");
    // An hour after: U is closed by the seller, P isn't.
    let at = billed_at + 3_600_000;
    let escrow_rent = w.rpc.rent_for(svm::TOKEN_ACCOUNT_LEN).unwrap();
    let before = sol();
    let actions = seller.look_after(at);
    let after = sol();
    println!("IDLE | round an hour after U's bill: {actions:?}");
    assert_eq!(actions, vec![Action::Evicted { channel: cu, settled: 1 }]);
    println!("COST | U's close by its seller | the seller's SOL {before} → {after}: the escrow's rent {escrow_rent} back, less the fee");
    assert_eq!(after + super::rpc::LAMPORTS_PER_SIGNATURE, before + escrow_rent, "the escrow's rent back at once");
    assert_eq!(w.tokens(&addr(&w.buyer)), 3_000_000 - 1, "U has all of its deposit (and top-up) back but the micro it paid");
    assert_eq!(w.rpc.channel(&cu).unwrap().map(|c| c.status), Some(ChannelStatus::Distributed));
    assert_eq!(seller.written_off_today(at), 1_998, "billed beyond its newest voucher (1,999), less the 1 it had paid: written off");
    assert_eq!(seller.standing(&addr(&w.voucher_key)), 0, "its standing went to its write-off");
    assert_eq!(w.rpc.channel(&cp).unwrap().map(|c| c.status), Some(ChannelStatus::Open), "P, which paid, is left open");
    u.finish_leaving("u").unwrap();
    // P closes now (cooperatively), so nothing is left open whatever follows.
    close(&wp, &seller, &mut p, "p", &cp);
    assert_eq!((w.tokens(&addr(&wp.buyer)), w.tokens(&w.pay_to)), (1_000_000 - paid, paid + 1));
    // The flag at 30 s, a second seller: closed 30 s after it opened (an open takes some seconds to
    // land: the rig's first run had 9 s, past a 5 s flag).
    let Some(w2) = world_usdc(&url, 1_000_000) else { return };
    let quick = seller_with(&w2, node(&url), Limits { idle_close_unpaid_ms: 30_000, ..Limits::agent() });
    let mut v = buyer_of(&w2, &url);
    let asked = now_ms();
    let cv = open(&quick, &mut v, "v", 1_000_000).unwrap();
    let opened = now_ms();
    let landed = opened - asked;
    assert!(landed < 25_000, "the open took {landed} ms");
    assert_eq!(quick.look_after(now_ms()), vec![], "not yet");
    // The seller's clock for the channel starts when its desk took the deposit, after the buyer's
    // desk built it (rig run 4's second run: 31 s after the buyer asked was too soon), so the
    // round is 31 s after the open returned.
    std::thread::sleep(std::time::Duration::from_millis(opened + 31_000 - now_ms()));
    let actions = quick.look_after(now_ms());
    println!("IDLE | --channel-idle-close-unpaid-secs 30: the open took {landed} ms; round 31 s after it returned: {actions:?}");
    if actions != vec![Action::Evicted { channel: cv, settled: 0 }] {
        close(&w2, &quick, &mut v, "v", &cv);
        panic!("not closed by its seller 31 s after it opened: {actions:?}");
    }
    assert_eq!(w2.tokens(&addr(&w2.buyer)), 1_000_000);
    v.finish_leaving("v").unwrap();
    // Both channels' rent, once past the open-slot window.
    let (rent_u, rent_v) = (w.rpc.account(&cu).unwrap().unwrap().lamports, w.rpc.account(&cv).unwrap().unwrap().lamports);
    let (mut back_u, mut back_v) = (false, false);
    let started = std::time::Instant::now();
    while !(back_u && back_v) {
        std::thread::sleep(std::time::Duration::from_secs(20));
        let elapsed = started.elapsed().as_millis() as u64;
        for a in seller.look_after(at + elapsed) {
            if a == (Action::Reclaimed { channel: cu }) {
                back_u = true;
            }
        }
        for a in quick.look_after(now_ms()) {
            if a == (Action::Reclaimed { channel: cv }) {
                back_v = true;
            }
        }
        assert!(started.elapsed().as_secs() < 900, "the rent should be back by now");
    }
    println!("IDLE | the channels' rent back ({rent_u} and {rent_v} lamports) {} s after the closes", started.elapsed().as_secs());
    assert_eq!((w.rpc.account(&cu).unwrap(), w.rpc.account(&cv).unwrap()), (None, None));
    println!("IDLE | U {} · P {} · payTo {} · V {} · the first seller's SOL {start_sol} → {}", w.tokens(&addr(&w.buyer)), w.tokens(&addr(&wp.buyer)), w.tokens(&w.pay_to), w2.tokens(&addr(&w2.buyer)), sol());
}

/// Fix round 4, `--channel-max-open-unpaid` (20 by default), with round 5's rules: "paid" is a
/// key's standing of 0.01 earned on billed answers (`MIN_STANDING`; round 4 took any voucher), and
/// while the slots are all taken a round closes the channels that never paid once idle 10 minutes
/// (`PRESSURE_IDLE_CLOSE_MS`, R5-3), not an hour. P opens and pays 0.01 of 0.01 billed; ten fresh
/// buyers open two channels each and never pay. A fresh buyer's 21st is refused (nothing sent);
/// P still opens one (its standing), and pays 0.01 on it too. One of the 20 closes: with 19 open a
/// round 10 minutes on closes none (the hour applies), and the fresh buyer opens. With 20 again, a
/// round just under 10 minutes after the first of them opened closes none, and one 10 minutes after
/// the last closes all 20, refunding each in full, and leaves P's two. Every micro accounted.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn channels_that_never_paid_are_held_to_twenty_open_and_a_buyer_that_paid_still_opens() {
    use super::seller::{MIN_STANDING, PRESSURE_IDLE_CLOSE_MS};
    use super::svm::ChannelStatus;
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 3_000_000) else { return };
    let seller = seller_with(&w, node(&url), Limits::agent());
    let cap = seller.limits().max_open_unpaid;
    assert_eq!(cap, super::seller::DEFAULT_MAX_OPEN_UNPAID);
    let evicted = |actions: &[Action]| actions.iter().filter_map(|a| if let Action::Evicted { channel, .. } = a { Some(*channel) } else { None }).collect::<std::collections::BTreeSet<_>>();
    let mut p = buyer_of(&w, &url);
    let p1 = open(&seller, &mut p, "p1", 1_000_000).unwrap();
    seller.bill_answer(&p1, &[1; 16], 1, MIN_STANDING);
    pay(&w, &seller, &mut p, "p1", &p1, &[MIN_STANDING]);
    assert!(seller.has_paid(&addr(&w.voucher_key)), "0.01 paid of what was billed: standing");
    // Twenty channels that never pay: two each from ten fresh buyers.
    let first = now_ms();
    let mut strangers = Vec::new();
    let mut count = 0;
    for _ in 0..cap / 2 {
        let (ws, mut b) = stranger(&w, &url, 2_000_000);
        let mut theirs = Vec::new();
        for name in ["s1", "s2"] {
            count += 1;
            let ch = open(&seller, &mut b, name, 1_000_000).unwrap_or_else(|e| panic!("never-paid channel {count}: {e}"));
            theirs.push((ch, name));
        }
        strangers.push((ws, b, theirs));
    }
    println!("OPENCAP | {count} channels open that never paid, and P's that paid");
    // The 21st, from a fresh buyer: refused.
    let (wf, mut fresh) = stranger(&w, &url, 1_000_000);
    let why = refused_open(&wf, &seller, &mut fresh, "f", "a fresh buyer's open with 20 channels open that never paid");
    assert!(why.contains(&format!("this seller has {cap} channels open that haven't paid it yet, the most it takes from new buyers")), "{why}");
    // P, which has standing, opens past the cap; its new channel pays 0.01 too.
    let p2 = open(&seller, &mut p, "p2", 1_000_000).expect("a buyer that paid opens past the cap");
    seller.bill_answer(&p2, &[2; 16], 2, MIN_STANDING);
    pay(&w, &seller, &mut p, "p2", &p2, &[MIN_STANDING]);
    // One of the twenty closes.
    {
        let (ws, b, theirs) = &mut strangers[0];
        let (ch, name) = theirs.remove(0);
        close(ws, &seller, b, name, &ch);
    }
    // 19 open: the slots aren't all taken, so a round 10 minutes on closes none (the hour applies).
    let actions = seller.look_after(now_ms() + PRESSURE_IDLE_CLOSE_MS);
    println!("OPENCAP | 19 open that never paid, a round 10 minutes on: {actions:?}");
    assert!(evicted(&actions).is_empty(), "{actions:?}");
    // The fresh buyer opens: 20 again.
    until_dropped(&mut fresh, "f");
    let f = open(&seller, &mut fresh, "f", 1_000_000).expect("under the cap again");
    let last = now_ms();
    println!("OPENCAP | one closed: the fresh buyer opened {f}");
    // All taken: a round just under 10 minutes after the first of the 20 opened closes none...
    let actions = seller.look_after(first + PRESSURE_IDLE_CLOSE_MS - 1_000);
    println!("OPENCAP | 20 open, a round under 10 minutes after the first: {actions:?}");
    assert!(evicted(&actions).is_empty(), "{actions:?}");
    // ...and one 10 minutes after the last closes all 20, each refunded in full; P's are left.
    let actions = seller.look_after(last + PRESSURE_IDLE_CLOSE_MS);
    println!("OPENCAP | 20 open, a round 10 minutes after the last: {actions:?}");
    let mut never_paid: std::collections::BTreeSet<Address> = strangers.iter().flat_map(|(_, _, t)| t.iter().map(|(c, _)| *c)).collect();
    never_paid.insert(f);
    assert_eq!(never_paid.len(), cap);
    assert_eq!(evicted(&actions), never_paid, "every channel that never paid, and nothing else: {actions:?}");
    assert!(actions.iter().all(|a| !matches!(a, Action::Evicted { settled, .. } if *settled != 0)), "{actions:?}");
    for ch in [p1, p2] {
        assert_eq!(w.rpc.channel(&ch).unwrap().map(|c| c.status), Some(ChannelStatus::Open), "P's channels, which paid, are left open");
    }
    for ch in &never_paid {
        assert_eq!(w.rpc.channel(ch).unwrap().map(|c| c.status), Some(ChannelStatus::Distributed));
    }
    for (ws, _, _) in &strangers {
        assert_eq!(ws.tokens(&addr(&ws.buyer)), 2_000_000, "every micro back");
    }
    close(&w, &seller, &mut p, "p1", &p1);
    close(&w, &seller, &mut p, "p2", &p2);
    assert_eq!((w.tokens(&addr(&w.buyer)), w.tokens(&w.pay_to), wf.tokens(&addr(&wf.buyer))), (3_000_000 - 2 * MIN_STANDING, 2 * MIN_STANDING, 1_000_000));
    println!("OPENCAP | closed all {} channels (20 by the seller's round): P {} · payTo {} · ten buyers 2,000,000 each · the fresh one {}", count + 3, w.tokens(&addr(&w.buyer)), w.tokens(&w.pay_to), wf.tokens(&addr(&wf.buyer)));
}

/// Fix round 4 (N6): in its own round the seller makes a buyer's closed USDC account again only for
/// a channel that paid it at least 0.50 USDC (`REMAKE_MIN_EARNED`), and at most 2 an hour. Four
/// 1.00 channels, each a fresh buyer that leaves and closes its (empty) account: one paid 499,999
/// (held: the buyer's own `withdraw_payer` takes the refund), two paid 500,000 (made again, the
/// refund in it), and a fourth that paid 500,000 (held: two made this hour already). Fix round 5:
/// each answer is billed before it is paid, so the channels have standing (R5-2), except the third,
/// whose 0.50 voucher pays nothing billed: no standing, yet made again, since the rule counts what
/// the seller can claim (its newest voucher), which round 5 left as it was.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_USDC_AUTHORITY"]
fn the_seller_makes_a_buyers_account_again_only_for_a_channel_that_paid_half_a_usdc_and_two_an_hour() {
    use super::rpc::TokenAccountHealth;
    use super::seller::{MAX_REMADE_PER_HOUR, REMAKE_MIN_EARNED};
    use super::svm::ChannelStatus;
    let Some(url) = url() else { return };
    let Some(w) = world_usdc(&url, 1_000_000) else { return };
    let token = a(svm::TOKEN_PROGRAM);
    let ata_program = a(svm::ASSOCIATED_TOKEN_PROGRAM);
    let treasury_ata = svm::associated_token_account(&a(program::TREASURY_OWNER_MAINNET), &w.mint, &token);
    let treasury = || w.rpc.token_account(&treasury_ata).unwrap().map_or(0, |t| t.2);
    let treasury_before = treasury();
    let log = Faulty::new(|_, _, _| Fault::Pass);
    let seller = Seller::new(offer(&w), Wallet::from_key(w.fee_payer.clone()), Rpc::new(url.clone(), Arc::clone(&log)), None).unwrap().with_limits(Limits::agent());
    assert_eq!(MAX_REMADE_PER_HOUR, 2);
    // The seller-paid transactions that create `ata`.
    let made = |ata: &Address| {
        log.sent()
            .iter()
            .filter(|t| *t.message.fee_payer() == addr(&w.fee_payer))
            .filter(|t| (0..t.message.instructions.len()).map(|i| t.message.instruction(i)).any(|ix| ix.program == ata_program && ix.accounts.get(1).is_some_and(|m| m.key == *ata)))
            .map(|t| t.id())
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    };
    // (paid, billed, made again, why not)
    let cases: [(u64, u64, bool, &str); 4] = [
        (REMAKE_MIN_EARNED - 1, REMAKE_MIN_EARNED - 1, false, "the channel paid this seller too little to make it again"),
        (REMAKE_MIN_EARNED, REMAKE_MIN_EARNED, true, ""),
        (REMAKE_MIN_EARNED, 0, true, ""),
        (REMAKE_MIN_EARNED, REMAKE_MIN_EARNED, false, "this seller has made as many buyer accounts again this hour as it does"),
    ];
    let mut paid_out = 0;
    for (i, (paid, billed, remade, why)) in cases.into_iter().enumerate() {
        let (wb, mut b) = stranger(&w, &url, 1_000_000);
        let owner = addr(&wb.buyer);
        let ata = svm::associated_token_account(&owner, &w.mint, &token);
        let id = w.rpc.airdrop(&owner, 100_000_000).unwrap(); // the buyer pays its own leave
        w.rpc.confirm(&id, WAIT).unwrap();
        let ch = open(&seller, &mut b, "s", 1_000_000).unwrap();
        if billed > 0 {
            seller.bill_answer(&ch, &[0x50 + i as u8; 16], 1 + i as u64, billed);
        }
        pay(&wb, &seller, &mut b, "s", &ch, &[paid]);
        assert_eq!(seller.standing(&addr(&wb.voucher_key)), paid.min(billed), "standing: what the voucher paid of what was billed");
        b.leave("s").unwrap();
        assert_eq!(wb.tokens(&owner), 0, "all of it in the channel");
        run(&w.rpc, &w.funder, &[&wb.buyer], &[Instruction { program: token, accounts: vec![AccountMeta::writable(ata), AccountMeta::writable(owner), AccountMeta::signer(owner)], data: vec![9] }]).unwrap(); // CloseAccount
        assert_eq!(w.rpc.token_account_health(&ata, &owner, &w.mint, &token).unwrap(), TokenAccountHealth::Missing);
        let actions = seller.look_after(now_ms());
        println!("REMADE | channel {} paid {paid} of {billed} billed (standing {}), the buyer's account closed: {actions:?}", i + 1, paid.min(billed));
        if remade {
            assert_eq!(actions, vec![Action::Closed { channel: ch, settled: paid }], "made again and paid out");
            assert_eq!(made(&ata), 1, "one create");
            assert_eq!(wb.tokens(&owner), 1_000_000 - paid, "the refund is in the account the seller made again");
            b.finish_leaving("s").unwrap();
        } else {
            assert!(matches!(actions.as_slice(), [Action::Held { channel, reason }] if *channel == ch && reason.contains(why)), "{actions:?}");
            assert_eq!(made(&ata), 0, "not made again");
            let sealed = w.rpc.channel(&ch).unwrap().unwrap();
            assert_eq!((sealed.status, sealed.settled), (ChannelStatus::Sealed, paid), "claimed and sealed, the refund waiting");
            b.finish_leaving("s").unwrap();
            assert_eq!(wb.tokens(&owner), 1_000_000 - paid, "the buyer's own withdraw_payer made its account and took the refund");
            let after = seller.look_after(now_ms());
            println!("REMADE | the seller's round after the buyer's withdraw: {after:?}");
        }
        paid_out += paid;
        assert_eq!(w.rpc.channel(&ch).unwrap().map(|c| c.status), Some(ChannelStatus::Distributed));
        assert_eq!(w.tokens(&w.pay_to), paid_out);
        assert_eq!(seller.standing(&addr(&wb.voucher_key)), paid.min(billed), "closed owing nothing: standing kept");
    }
    assert_eq!(treasury(), treasury_before, "nothing to the treasury");
    println!("REMADE | payTo {} · treasury {} (unchanged) · two buyer accounts made again (one for a channel with no standing), two held", w.tokens(&w.pay_to), treasury());
}
