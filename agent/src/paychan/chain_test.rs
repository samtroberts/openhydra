//! The whole life of a channel against a real Solana node running the real payment-channels
//! program: open, pay by voucher, claim, pay out, close both ways, and what the chain refuses.
//!
//! Ignored unless asked for: it needs a test node (a private `solana-test-validator` with the
//! program cloned from mainnet, which also answers `requestAirdrop`). Run it with
//! `OPENHYDRA_SVM_TEST_RPC=http://127.0.0.1:8899 cargo test -p openhydra-agent --lib paychan::chain_test -- --ignored --nocapture`.
//! It uses a token it mints itself in place of USDC, and fresh keys every run. No real money.

use ed25519_dalek::SigningKey;

use super::ledger::{BuyerChannel, SellerBook};
use super::program::{self, Setup};
use super::rpc::Rpc;
use super::svm::{self, Address, ChannelStatus};
use super::tx::{AccountMeta, Instruction, Message, Transaction};
use super::wire::{ChannelConfig, Extra, Requirements, Terms, SCHEME};

pub(crate) type Node = Rpc<crate::http::ReqwestClient>;
const WAIT: std::time::Duration = std::time::Duration::from_secs(40);

pub(crate) fn fresh_key() -> SigningKey {
    SigningKey::from_bytes(&rand::random::<[u8; 32]>())
}
pub(crate) fn addr(key: &SigningKey) -> Address {
    Address::from_key(&key.verifying_key())
}
fn a(text: &str) -> Address {
    Address::parse(text).unwrap()
}
fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64
}

/// What a confirmed transaction cost.
#[derive(Debug, Clone, Copy)]
struct Sent {
    fee: u64,
    units: u64,
    bytes: usize,
}

/// Send instructions paid for by `payer`, signed by `signers`; wait for it; return what it cost.
fn run(rpc: &Node, payer: &SigningKey, signers: &[&SigningKey], ixs: &[Instruction]) -> Result<Sent, String> {
    let message = Message::compile(&addr(payer), ixs, rpc.latest_blockhash()?)?;
    let mut tx = Transaction::unsigned(message);
    tx.sign(payer)?;
    for s in signers {
        tx.sign(s)?;
    }
    send(rpc, &tx)
}

fn send(rpc: &Node, tx: &Transaction) -> Result<Sent, String> {
    let id = rpc.send(tx)?;
    rpc.confirm(&id, WAIT)?;
    let (fee, units) = rpc.cost(&id)?;
    Ok(Sent { fee, units, bytes: tx.serialize().len() })
}

/// The table the report is made from: one row per kind of transaction.
fn row(name: &str, s: Sent, note: &str) {
    println!("COST | {name} | fee {} lamports | {} compute units | {} bytes | {note}", s.fee, s.units, s.bytes);
}

fn create_token_account(funder: &Address, owner: &Address, mint: &Address) -> Instruction {
    program::create_token_account(funder, owner, mint, &a(svm::TOKEN_PROGRAM))
}

pub(crate) struct World {
    pub(crate) rpc: Node,
    pub(crate) funder: SigningKey,
    pub(crate) mint: Address,
    /// The seller: the key that sponsors and settles, its close-authorizer key, and where it is paid.
    pub(crate) fee_payer: SigningKey,
    pub(crate) authorizer: SigningKey,
    pub(crate) pay_to: Address,
    /// The buyer: its wallet (which holds tokens and no SOL at all) and its voucher key.
    pub(crate) buyer: SigningKey,
    pub(crate) voucher_key: SigningKey,
    pub(crate) terms: Terms,
}

impl World {
    pub(crate) fn tokens(&self, owner: &Address) -> u64 {
        self.rpc.token_account(&svm::associated_token_account(owner, &self.mint, &a(svm::TOKEN_PROGRAM))).unwrap().map(|t| t.2).unwrap_or(0)
    }
    fn treasury(&self) -> Address {
        a(program::TREASURY_OWNER_MAINNET)
    }
}

fn world(url: &str) -> World {
    world_with(url, true)
}

/// `all_accounts`: also make token accounts for the sponsor key and the program's treasury (the
/// accounts `distribute` names but pays nothing into here). Without them, the test sees whether
/// the program needs them to exist.
pub(crate) fn world_with(url: &str, all_accounts: bool) -> World {
    let rpc = Rpc::new(url, crate::http::ReqwestClient::new().unwrap());
    let (funder, fee_payer, authorizer, buyer, voucher_key, mint_key) = (fresh_key(), fresh_key(), fresh_key(), fresh_key(), fresh_key(), fresh_key());
    let pay_to = addr(&fresh_key());
    for (who, sol) in [(&funder, 10u64), (&fee_payer, 2)] {
        let id = rpc.airdrop(&addr(who), sol * 1_000_000_000).expect("the test node gives SOL");
        rpc.confirm(&id, WAIT).unwrap();
    }
    // A token with 6 decimals, as USDC has, minted by the funder.
    let (token, mint) = (a(svm::TOKEN_PROGRAM), addr(&mint_key));
    let mut create = vec![0u8; 4];
    create.extend_from_slice(&rpc.rent_for(82).unwrap().to_le_bytes());
    create.extend_from_slice(&82u64.to_le_bytes());
    create.extend_from_slice(&token.0);
    let mut init = vec![20u8, 6];
    init.extend_from_slice(&addr(&funder).0);
    init.push(0);
    run(&rpc, &funder, &[&mint_key], &[
        Instruction { program: a(program::SYSTEM_PROGRAM), accounts: vec![AccountMeta::writable_signer(addr(&funder)), AccountMeta::writable_signer(mint)], data: create },
        Instruction { program: token, accounts: vec![AccountMeta::writable(mint)], data: init },
    ])
    .expect("create the test token");
    // Token accounts: the buyer's, the seller's payTo, the seller's sponsor key (it has no share;
    // the program names its account but doesn't need it to exist), and the program's treasury
    // (which must exist: see `which_token_accounts_distribute_needs`). Then 1.000000 to the buyer.
    let treasury = a(program::TREASURY_OWNER_MAINNET);
    let mut mint_to = vec![7u8];
    mint_to.extend_from_slice(&1_000_000u64.to_le_bytes());
    let owners = if all_accounts { vec![addr(&buyer), pay_to, addr(&fee_payer), treasury] } else { vec![addr(&buyer), pay_to] };
    let mut ixs: Vec<Instruction> = owners.iter().map(|o| create_token_account(&addr(&funder), o, &mint)).collect();
    ixs.push(Instruction { program: token, accounts: vec![AccountMeta::writable(mint), AccountMeta::writable(svm::associated_token_account(&addr(&buyer), &mint, &token)), AccountMeta::signer(addr(&funder))], data: mint_to });
    run(&rpc, &funder, &[], &ixs).expect("token accounts and the buyer's tokens");

    super::rpc::test_hooks::accept_test_chain(&rpc, svm::NETWORK_MAINNET, mint); // G1/G8: this test chain and its token count as mainnet and USDC, on this thread
    // G4 and the stop switch, on this thread (and for the desks made on it): the rig's clone of
    // mainnet's program passes (its bytes and authority; the clone's deploy slot is 0), and the
    // signed list allows. A test of a refusal sets its own.
    super::pin::testing::use_pin_on_this_thread(Some(super::pin::testing::rig_clone_pin()));
    crate::bootstrap_list::testing::set_verdict_on_this_thread(Some(Ok(())));
    let offer = Requirements {
        scheme: SCHEME.into(),
        network: svm::NETWORK_MAINNET.into(), // the node runs the mainnet program
        amount: "1000".into(),
        asset: mint.to_string(),
        pay_to: pay_to.to_string(),
        max_timeout_seconds: 300,
        extra: Extra { fee_payer: addr(&fee_payer).to_string(), receiver_authorizer: addr(&authorizer).to_string(), withdraw_delay: 900, token_program: svm::TOKEN_PROGRAM.into(), min_deposit: Some("100000".into()), ..Extra::default() },
    };
    let terms = offer.check().unwrap();
    World { rpc, funder, mint, fee_payer, authorizer, pay_to, buyer, voucher_key, terms }
}

/// The buyer's side of a setup: build the canonical transaction and sign it as payer. Base64,
/// as it travels to the seller.
fn buyer_setup(w: &World, config: &super::wire::Config, setup: Setup) -> String {
    let nonce = hex::encode(rand::random::<[u8; 16]>());
    let mut tx = Transaction::unsigned(program::setup_message(&w.terms, config, setup, &nonce, w.rpc.latest_blockhash().unwrap()).unwrap());
    tx.sign(&w.buyer).unwrap();
    tx.to_base64()
}

/// Open a channel with `deposit` in it: the buyer builds and signs, the seller checks, dry-runs,
/// signs and sends. Returns both sides' records.
fn open_channel(w: &World, salt: u64, deposit: u64, book: &mut SellerBook) -> (BuyerChannel, super::wire::Config) {
    let slot = w.rpc.slot().unwrap();
    let config = ChannelConfig::for_terms(&w.terms, &addr(&w.buyer), &addr(&w.voucher_key), salt, slot);
    let checked = config.check(&w.terms).unwrap();
    // Buyer: build, sign as payer. It holds no SOL: the seller's key pays the fee and the rent.
    let sent = buyer_setup(w, &checked, Setup::Open { deposit });
    // Seller: the static check, a dry run, then its own signature.
    let accepted = program::check_setup(&sent, &w.terms, &checked, deposit, None, w.rpc.slot().unwrap()).expect("the canonical open passes");
    let sim = w.rpc.simulate(&accepted.transaction).unwrap();
    assert_eq!(sim.error, None, "the open would succeed: {:?}", sim.logs);
    let mut tx = accepted.transaction;
    tx.sign(&w.fee_payer).unwrap();
    let before = w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    let cost = send(&w.rpc, &tx).unwrap();
    let spent = before - w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    row("open (seller-sponsored)", cost, &format!("the seller's SOL went down by {spent}: fee + rent {} (dry run: {} units)", spent - cost.fee, sim.units_consumed));
    // The chain now holds the channel exactly as described, and the seller's book takes it in.
    let account = w.rpc.channel(&checked.id).unwrap().expect("the channel exists");
    assert_eq!((account.status, account.deposit, account.settled), (ChannelStatus::Open, deposit, 0));
    assert_eq!(account.seeds(), checked.seeds, "the address this code derived is the one the program used");
    assert_eq!((account.rent_payer, account.payee, account.grace_period), (addr(&w.fee_payer), addr(&w.fee_payer), 900));
    assert_eq!(account.distribution_hash, svm::whole_to(&w.pay_to), "everything is to go to payTo");
    book.observe(&w.terms, &checked, &account, now_ms()).expect("the channel is set up as the terms require");
    (BuyerChannel::new(&w.terms, config, deposit).unwrap(), checked)
}

/// `n` requests at the terms' price, each paid by voucher and counted by the seller.
fn pay(w: &World, buyer: &mut BuyerChannel, book: &mut SellerBook, n: u64) {
    for _ in 0..n {
        let voucher = buyer.pay(&w.voucher_key, w.terms.amount).unwrap();
        let held = book.reserve(&w.terms, &buyer.config, &voucher, now_ms()).unwrap();
        buyer.confirm(&voucher, w.terms.amount, &book.commit(held)).unwrap();
    }
}

fn refusal(name: &str, err: &str) {
    println!("REFUSAL | {name} | {err}");
}

fn url() -> Option<String> {
    let url = std::env::var("OPENHYDRA_SVM_TEST_RPC").ok();
    if url.is_none() {
        println!("OPENHYDRA_SVM_TEST_RPC isn't set: nothing run");
    }
    url
}

#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC"]
fn the_whole_life_of_a_channel_on_a_test_chain() {
    let Some(url) = url() else { return };
    let w = world(&url);
    let token = a(svm::TOKEN_PROGRAM);
    let mut book = SellerBook::default();
    assert_eq!(w.rpc.balance(&addr(&w.buyer)).unwrap(), 0, "the buyer has no SOL at all");
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000);
    let seller_at_start = w.rpc.balance(&addr(&w.fee_payer)).unwrap();

    // ── 1. Open, pay three requests, claim them in one transaction, pay out. ──
    let (mut buyer, c) = open_channel(&w, 1, 100_000, &mut book);
    assert_eq!(w.tokens(&addr(&w.buyer)), 900_000, "the deposit left the buyer's account");
    assert_eq!(w.tokens(&c.id), 100_000, "and sits in the channel's own account, not the seller's");
    let channel_rent = w.rpc.account(&c.id).unwrap().unwrap().lamports;
    let escrow_rent = w.rpc.account(&svm::associated_token_account(&c.id, &w.mint, &token)).unwrap().unwrap().lamports;
    println!("RENT | the channel account holds {channel_rent} lamports, its token account {escrow_rent}");
    pay(&w, &mut buyer, &mut book, 3);
    let claim = book.claim(&c.id).unwrap();
    assert_eq!(claim.max_claimable, 3_000);
    let ixs = program::settle(&c.id, &addr(&w.voucher_key), claim.max_claimable, &claim.signature).unwrap();
    row("claim (settle, 3 requests in one voucher)", run(&w.rpc, &w.fee_payer, &[], &ixs).expect("the chain accepts the buyer's voucher"), "Ed25519 check + settle");
    let account = w.rpc.channel(&c.id).unwrap().unwrap();
    assert_eq!((account.settled, account.payout_watermark), (3_000, 0), "claimed, not yet paid out");
    assert_eq!(w.tokens(&w.pay_to), 0);
    let pay_out = program::distribute(&c.seeds, &w.pay_to, &token, &w.treasury());
    row("pay out (distribute on an open channel)", run(&w.rpc, &w.fee_payer, &[], std::slice::from_ref(&pay_out)).expect("pay out"), "");
    assert_eq!(w.tokens(&w.pay_to), 3_000, "the seller's wallet has exactly what was claimed");
    assert_eq!(w.tokens(&addr(&w.fee_payer)), 0, "the sponsor key got nothing: it has no share");
    assert_eq!(w.tokens(&w.treasury()), 0, "and no fee went to anyone");
    let account = w.rpc.channel(&c.id).unwrap().unwrap();
    assert_eq!((account.status, account.settled, account.payout_watermark), (ChannelStatus::Open, 3_000, 3_000));
    book.observe(&w.terms, &c, &account, now_ms()).unwrap();
    assert_eq!(book.claim(&c.id), None, "nothing more to claim until the next voucher");
    // A second pay-out with nothing new to pay is refused, not a no-op.
    refusal("pay out with nothing new settled", &run(&w.rpc, &w.fee_payer, &[], std::slice::from_ref(&pay_out)).unwrap_err());

    // ── 2. What the chain itself refuses. ──
    // A voucher signed by another key (here, the buyer's wallet key instead of its voucher key).
    let forged = svm::sign_voucher(&w.buyer, &c.id, 50_000, 0);
    refusal("a voucher from the wrong key", &run(&w.rpc, &w.fee_payer, &[], &program::settle(&c.id, &addr(&w.buyer), 50_000, &forged).unwrap()).unwrap_err());
    // A voucher for more than the channel holds.
    let over = svm::sign_voucher(&w.voucher_key, &c.id, 100_001, 0);
    refusal("a voucher above the deposit", &run(&w.rpc, &w.fee_payer, &[], &program::settle(&c.id, &addr(&w.voucher_key), 100_001, &over).unwrap()).unwrap_err());
    // An old voucher again (below what is already settled), and the same one again.
    let old = svm::sign_voucher(&w.voucher_key, &c.id, 2_000, 0);
    refusal("an old voucher replayed", &run(&w.rpc, &w.fee_payer, &[], &program::settle(&c.id, &addr(&w.voucher_key), 2_000, &old).unwrap()).unwrap_err());
    refusal("the claimed voucher again", &run(&w.rpc, &w.fee_payer, &[], &program::settle(&c.id, &addr(&w.voucher_key), claim.max_claimable, &claim.signature).unwrap()).unwrap_err());
    // A voucher with an expiry in the past (this scheme never signs one; the program honours it).
    let expired = svm::sign_voucher(&w.voucher_key, &c.id, 4_000, 1);
    let mut ixs = program::settle(&c.id, &addr(&w.voucher_key), 4_000, &expired).unwrap();
    ixs[0] = program::ed25519_verify(&addr(&w.voucher_key), &bs58::decode(&expired).into_vec().unwrap().try_into().unwrap(), &svm::voucher_message(&c.id, 4_000, 1));
    refusal("an expired voucher", &run(&w.rpc, &w.fee_payer, &[], &ixs).unwrap_err());
    // A settle with no Ed25519 check before it.
    refusal("a claim without the signature check", &run(&w.rpc, &w.fee_payer, &[], &program::settle(&c.id, &addr(&w.voucher_key), 3_000, &claim.signature).unwrap()[1..]).unwrap_err());
    // Someone else in the payee seat.
    let stranger = fresh_key();
    let id = w.rpc.airdrop(&addr(&stranger), 1_000_000_000).unwrap();
    w.rpc.confirm(&id, WAIT).unwrap();
    refusal("a stranger sealing the channel", &run(&w.rpc, &stranger, &[], &program::settle_and_seal(&addr(&stranger), &c.id, None).unwrap()).unwrap_err());
    // A stranger asking to close in the buyer's place.
    refusal("a stranger asking to close", &run(&w.rpc, &stranger, &[], &[program::request_close(&addr(&stranger), &c.id)]).unwrap_err());
    assert_eq!(w.rpc.channel(&c.id).unwrap().unwrap().settled, 3_000, "none of that moved anything");

    // ── 3. A top-up, two more requests, then a cooperative close with the last voucher. ──
    let sent = buyer_setup(&w, &c, Setup::TopUp { amount: 50_000 });
    let accepted = program::check_setup(&sent, &w.terms, &c, 50_000, None, w.rpc.slot().unwrap()).expect("the canonical top-up passes");
    assert_eq!(w.rpc.simulate(&accepted.transaction).unwrap().error, None);
    let mut tx = accepted.transaction;
    tx.sign(&w.fee_payer).unwrap();
    row("top-up (seller-sponsored)", send(&w.rpc, &tx).unwrap(), "");
    buyer.topped_up(50_000);
    let account = w.rpc.channel(&c.id).unwrap().unwrap();
    assert_eq!(account.deposit, 150_000);
    book.observe(&w.terms, &c, &account, now_ms()).unwrap();
    pay(&w, &mut buyer, &mut book, 2);
    let last = book.claim(&c.id).unwrap();
    assert_eq!(last.max_claimable, 5_000);
    let mut ixs = program::settle_and_seal(&addr(&w.fee_payer), &c.id, Some((&addr(&w.voucher_key), last.max_claimable, &last.signature))).unwrap();
    ixs.push(pay_out);
    let seller_sol = w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    let cost = run(&w.rpc, &w.fee_payer, &[], &ixs).expect("close with the last voucher and pay everyone");
    let back = w.rpc.balance(&addr(&w.fee_payer)).unwrap() + cost.fee - seller_sol;
    row("cooperative close (claim + seal + pay out + refund)", cost, &format!("rent back to the seller at once: {back}"));
    assert_eq!(back, escrow_rent, "the token account's rent comes back at once");
    assert_eq!(w.tokens(&w.pay_to), 5_000, "the seller was paid for all five requests");
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000 - 5_000, "the buyer got back everything it didn't spend");
    assert_eq!(w.rpc.account(&svm::associated_token_account(&c.id, &w.mint, &token)).unwrap(), None, "the channel's token account is closed");
    // Opened moments ago: the channel account stays, marked distributed, with its rent in it,
    // until 1,500 slots after its open slot. Reclaiming earlier is refused.
    let after = w.rpc.channel(&c.id).unwrap().expect("the channel account is still there");
    assert_eq!((after.status, w.rpc.account(&c.id).unwrap().unwrap().lamports), (ChannelStatus::Distributed, channel_rent));
    refusal("reclaim right after a cooperative close", &run(&w.rpc, &w.fee_payer, &[], &[program::reclaim(&c.id, &addr(&w.fee_payer))]).unwrap_err());
    refusal("a top-up of a distributed channel", &run(&w.rpc, &w.fee_payer, &[&w.buyer], &[program::top_up(&c.seeds, 1_000, &token)]).unwrap_err());

    // ── 4. A second channel the buyer closes on its own; the seller claims inside the grace period. ──
    let (mut buyer2, c2) = open_channel(&w, 2, 100_000, &mut book);
    pay(&w, &mut buyer2, &mut book, 4);
    // The buyer asks to close (the seller's key still only pays the fee).
    row("request close (fee paid by the seller here)", run(&w.rpc, &w.fee_payer, &[&w.buyer], &[program::request_close(&addr(&w.buyer), &c2.id)]).expect("the buyer asks to close"), "");
    let account = w.rpc.channel(&c2.id).unwrap().unwrap();
    assert_eq!(account.status, ChannelStatus::Closing);
    assert!(account.closure_started_at > 0);
    book.observe(&w.terms, &c2, &account, now_ms()).unwrap();
    // From now the seller takes no more vouchers on it...
    let more = buyer2.pay(&w.voucher_key, w.terms.amount).unwrap();
    assert_eq!(book.reserve(&w.terms, &buyer2.config, &more, now_ms()).unwrap_err().code, super::wire::code::CHANNEL_CLOSING);
    // ...and a plain claim no longer works on chain, but closing from the sponsor's seat with the
    // newest counted voucher does. The buyer cannot take the seller's 4,000 with it.
    let owed = book.claim(&c2.id).unwrap();
    assert_eq!(owed.max_claimable, 4_000);
    refusal("a plain claim on a closing channel", &run(&w.rpc, &w.fee_payer, &[], &program::settle(&c2.id, &addr(&w.voucher_key), owed.max_claimable, &owed.signature).unwrap()).unwrap_err());
    refusal("the buyer withdrawing before the channel is sealed", &run(&w.rpc, &w.fee_payer, &[&w.buyer], &[program::withdraw_payer(&c2.seeds, &token)]).unwrap_err());
    refusal("anyone sealing before the grace period ends", &run(&w.rpc, &w.fee_payer, &[], &[program::seal(&c2.id)]).unwrap_err());
    let mut ixs = program::settle_and_seal(&addr(&w.fee_payer), &c2.id, Some((&addr(&w.voucher_key), owed.max_claimable, &owed.signature))).unwrap();
    ixs.push(program::distribute(&c2.seeds, &w.pay_to, &token, &w.treasury()));
    row("the seller's close of a closing channel (claim + seal + pay out + refund)", run(&w.rpc, &w.fee_payer, &[], &ixs).expect("the seller claims and closes inside the grace period"), "");
    assert_eq!(w.tokens(&w.pay_to), 9_000, "5,000 from the first channel and 4,000 from the second");
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000 - 9_000, "the buyer has everything else back");
    assert_eq!(w.tokens(&w.treasury()), 0);
    assert_eq!(w.rpc.balance(&addr(&w.buyer)).unwrap(), 0, "and never needed any SOL");

    // ── 5. An open the seller's static check approves but the chain would refuse: the buyer
    //       hasn't the tokens. The dry run catches it before the seller signs or pays. ──
    let config = ChannelConfig::for_terms(&w.terms, &addr(&w.buyer), &addr(&w.voucher_key), 3, w.rpc.slot().unwrap());
    let checked = config.check(&w.terms).unwrap();
    let too_much = w.tokens(&addr(&w.buyer)) + 1;
    let sent = buyer_setup(&w, &checked, Setup::Open { deposit: too_much });
    let accepted = program::check_setup(&sent, &w.terms, &checked, too_much, None, w.rpc.slot().unwrap()).expect("the static check can't see balances");
    let sim = w.rpc.simulate(&accepted.transaction).unwrap();
    let error = sim.error.clone().expect("the dry run fails");
    refusal("dry run of an open for more than the buyer holds", &format!("{error} [{}]", sim.logs.iter().rev().take(4).rev().cloned().collect::<Vec<_>>().join(" | ")));
    assert!(sim.logs.iter().any(|l| l.contains("insufficient funds")), "{:?}", sim.logs);
    assert_eq!(w.rpc.channel(&checked.id).unwrap(), None);

    let _ = (&w.authorizer, &w.funder);
    let spent = seller_at_start - w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    println!("SELLER | spent {spent} lamports in all; {} of it is the two channel accounts' rent, still locked until reclaimed", 2 * channel_rent);
}

/// The buyer leaves on its own: it asks to close, waits out the grace period on the chain's
/// clock, seals and takes its money back, with no help from the seller. Meanwhile the 1,500-slot
/// window passes, so a cooperatively closed channel's rent can be reclaimed. Also finds out which
/// token accounts `distribute` needs to exist. Takes about 16 minutes.
#[test]
#[ignore = "needs a test Solana node and about 16 minutes: set OPENHYDRA_SVM_TEST_RPC"]
fn a_buyer_leaves_on_its_own_and_the_rent_comes_back() {
    let Some(url) = url() else { return };
    // No token accounts for the sponsor key or the treasury, to see whether distribute needs them.
    let w = world_with(&url, false);
    let token = a(svm::TOKEN_PROGRAM);
    let mut book = SellerBook::default();

    // Channel A: the buyer pays for two requests; the seller never claims them.
    let (mut buyer_a, ca) = open_channel(&w, 1, 100_000, &mut book);
    pay(&w, &mut buyer_a, &mut book, 2);
    // Channel B: one request, then a cooperative close at once.
    let (mut buyer_b, cb) = open_channel(&w, 2, 100_000, &mut book);
    pay(&w, &mut buyer_b, &mut book, 1);
    let last = book.claim(&cb.id).unwrap();
    let mut ixs = program::settle_and_seal(&addr(&w.fee_payer), &cb.id, Some((&addr(&w.voucher_key), last.max_claimable, &last.signature))).unwrap();
    ixs.push(program::distribute(&cb.seeds, &w.pay_to, &token, &w.treasury()));
    let mut missing = vec![("the treasury's", w.treasury()), ("the sponsor key's", addr(&w.fee_payer))];
    loop {
        match run(&w.rpc, &w.fee_payer, &[], &ixs) {
            Ok(cost) => {
                row("cooperative close (claim + seal + pay out + refund)", cost, &format!("token accounts still missing: {:?}", missing.iter().map(|m| m.0).collect::<Vec<_>>()));
                break;
            }
            Err(e) => {
                assert!(!missing.is_empty(), "{e}");
                refusal(&format!("a close while these token accounts don't exist: {:?}", missing.iter().map(|m| m.0).collect::<Vec<_>>()), &e);
                let (_, owner) = missing.remove(0);
                run(&w.rpc, &w.funder, &[], &[create_token_account(&addr(&w.funder), &owner, &w.mint)]).unwrap();
            }
        }
    }
    assert_eq!(w.tokens(&w.pay_to), 1_000);
    let b_rent = w.rpc.account(&cb.id).unwrap().unwrap().lamports;
    refusal("reclaim right after a cooperative close", &run(&w.rpc, &w.fee_payer, &[], &[program::reclaim(&cb.id, &addr(&w.fee_payer))]).unwrap_err());

    // The buyer alone. It needs SOL of its own now: a fee payer, and an account that exists.
    let id = w.rpc.airdrop(&addr(&w.buyer), 1_000_000).unwrap();
    w.rpc.confirm(&id, WAIT).unwrap();
    let buyer_sol = w.rpc.balance(&addr(&w.buyer)).unwrap();
    row("request close (the buyer pays)", run(&w.rpc, &w.buyer, &[], &[program::request_close(&addr(&w.buyer), &ca.id)]).expect("the buyer asks to close"), "");
    let account = w.rpc.channel(&ca.id).unwrap().unwrap();
    assert_eq!(account.status, ChannelStatus::Closing);
    refusal("seal before the grace period ends", &run(&w.rpc, &w.buyer, &[], &[program::seal(&ca.id)]).unwrap_err());
    let due = account.closure_started_at + i64::from(account.grace_period);
    let (slot, now) = w.rpc.clock().unwrap();
    println!("WAIT | closure started at {} (chain clock {now}, slot {slot}); the seal is possible from {due}, in {} s; the open slot was {}, the reclaim window ends at slot {}", account.closure_started_at, due - now, ca.seeds.open_slot, ca.seeds.open_slot + svm::OPEN_SLOT_WINDOW);
    let started = std::time::Instant::now();
    loop {
        let (slot, now) = w.rpc.clock().unwrap();
        if now >= due {
            println!("WAIT | chain clock {now} at slot {slot}, after {} s of waiting", started.elapsed().as_secs());
            break;
        }
        assert!(started.elapsed().as_secs() < 1_500, "the chain clock should have reached {due} by now (it says {now})");
        std::thread::sleep(std::time::Duration::from_secs(if due - now > 30 { 20 } else { 2 }));
    }
    // Seal (anyone may) and distribute (anyone may) in one transaction the buyer pays for.
    let seller_sol = w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    let ixs = [program::seal(&ca.id), program::distribute(&ca.seeds, &w.pay_to, &token, &w.treasury())];
    let mut tries = 0;
    let cost = loop {
        match run(&w.rpc, &w.buyer, &[], &ixs) {
            Ok(cost) => break cost,
            Err(e) if tries < 10 => {
                println!("WAIT | not yet: {e}");
                tries += 1;
                std::thread::sleep(std::time::Duration::from_secs(3));
            }
            Err(e) => panic!("{e}"),
        }
    };
    let (slot, _) = w.rpc.clock().unwrap();
    let rent_back = w.rpc.balance(&addr(&w.fee_payer)).unwrap() - seller_sol;
    row("forced close, last step (seal + distribute, the buyer pays)", cost, &format!("rent back to the seller: {rent_back}; slot {slot}"));
    let buyer_spent = buyer_sol - w.rpc.balance(&addr(&w.buyer)).unwrap();
    println!("BUYER | the forced close cost the buyer {buyer_spent} lamports in fees");
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000 - 1_000, "all of A's deposit is back: the seller never claimed its 2,000");
    assert_eq!(w.tokens(&w.pay_to), 1_000, "the seller has only what it claimed (from B)");
    if slot > ca.seeds.open_slot + svm::OPEN_SLOT_WINDOW {
        assert_eq!(w.rpc.account(&ca.id).unwrap(), None, "past the window, distribute deletes the channel account at once");
    }
    // B's rent, waiting since its cooperative close: past the window now.
    if slot > cb.seeds.open_slot + svm::OPEN_SLOT_WINDOW {
        let seller_sol = w.rpc.balance(&addr(&w.fee_payer)).unwrap();
        let cost = run(&w.rpc, &w.fee_payer, &[], &[program::reclaim(&cb.id, &addr(&w.fee_payer))]).expect("reclaim after the window");
        let back = w.rpc.balance(&addr(&w.fee_payer)).unwrap() + cost.fee - seller_sol;
        row("reclaim (after the 1,500-slot window)", cost, &format!("rent back to the seller: {back}"));
        assert_eq!(back, b_rent);
        assert_eq!(w.rpc.account(&cb.id).unwrap(), None, "the channel account is gone");
    } else {
        println!("WAIT | the window hasn't passed for B (slot {slot}): reclaim not tried");
    }
}

/// Try `ixs` (paid by the seller); while the chain refuses, make the next of `missing` token
/// accounts and try again. Returns which were still missing when it went through.
fn until_accepted(w: &World, what: &str, ixs: &[Instruction], missing: &mut Vec<(&'static str, Address)>) -> Vec<&'static str> {
    loop {
        let names: Vec<&str> = missing.iter().map(|m| m.0).collect();
        match run(&w.rpc, &w.fee_payer, &[], ixs) {
            Ok(cost) => {
                row(what, cost, &format!("went through with these token accounts missing: {names:?}"));
                return names;
            }
            Err(e) => {
                assert!(!missing.is_empty(), "{e}");
                refusal(&format!("{what} while these token accounts don't exist: {names:?}"), &e);
                let (_, owner) = missing.remove(0);
                run(&w.rpc, &w.funder, &[], &[create_token_account(&addr(&w.funder), &owner, &w.mint)]).unwrap();
            }
        }
    }
}

/// Which token accounts `distribute` needs to exist, beyond the channel's, the buyer's and
/// payTo's: the program's treasury's (for the mint) and the payee's (the sponsor key's), both of
/// which it names but, in this scheme, never pays anything into.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC"]
fn which_token_accounts_distribute_needs() {
    let Some(url) = url() else { return };
    let w = world_with(&url, false);
    let token = a(svm::TOKEN_PROGRAM);
    let mut book = SellerBook::default();
    let (mut buyer, c) = open_channel(&w, 1, 100_000, &mut book);
    pay(&w, &mut buyer, &mut book, 1);
    let claim = book.claim(&c.id).unwrap();
    run(&w.rpc, &w.fee_payer, &[], &program::settle(&c.id, &addr(&w.voucher_key), claim.max_claimable, &claim.signature).unwrap()).unwrap();
    // Pay out from an open channel, with neither account there; the treasury's is made first.
    let mut missing = vec![("the treasury's", w.treasury()), ("the sponsor key's", addr(&w.fee_payer))];
    let pay_out = program::distribute(&c.seeds, &w.pay_to, &token, &w.treasury());
    let left = until_accepted(&w, "pay out (open channel)", std::slice::from_ref(&pay_out), &mut missing);
    assert_eq!(w.tokens(&w.pay_to), 1_000);
    // Then a cooperative close with whatever is still missing.
    let account = w.rpc.channel(&c.id).unwrap().unwrap();
    book.observe(&w.terms, &c, &account, now_ms()).unwrap();
    pay(&w, &mut buyer, &mut book, 1);
    let last = book.claim(&c.id).unwrap();
    let mut ixs = program::settle_and_seal(&addr(&w.fee_payer), &c.id, Some((&addr(&w.voucher_key), last.max_claimable, &last.signature))).unwrap();
    ixs.push(pay_out);
    let still = until_accepted(&w, "cooperative close", &ixs, &mut missing);
    println!("NEEDS | pay out went through missing {left:?}; the close went through missing {still:?}");
    // The treasury's account must exist (error 2402 otherwise); the payee's need not.
    assert_eq!((left, still), (vec!["the sponsor key's"], vec!["the sponsor key's"]));
    assert_eq!(w.tokens(&w.pay_to), 2_000);
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000 - 2_000);
}

/// The two desks on a real chain, as the provider's and the buyer's nodes run them: the buyer opens
/// a channel (the seller checks, co-signs and sends it), pays three answers after the fact, the
/// seller restarts from its saved file and still claims all three (making the treasury's and
/// payTo's token accounts on the way), the buyer tops up, pays two more and asks for a
/// cooperative close; then a second channel the buyer leaves on its own, which the seller notices
/// and closes inside the grace period, claiming its due.
#[test]
#[ignore = "needs a test Solana node: set OPENHYDRA_SVM_TEST_RPC"]
fn the_desks_open_pay_claim_and_close_on_a_test_chain() {
    use super::buyer::Buyer;
    use super::seller::{Action, Offer, Seller};
    use super::wallet::Wallet;
    let Some(url) = url() else { return };
    let w = world_with(&url, false);
    let node = |u: &str| Rpc::new(u, crate::http::ReqwestClient::new().unwrap());
    let dir = tempfile::tempdir().unwrap();
    let (seller_file, buyer_file) = (dir.path().join("seller.json"), dir.path().join("buyer.json"));
    let pay_to = addr(&fresh_key()); // no token account yet: the seller's desk makes it
    let offer = Offer { network: svm::NETWORK_MAINNET.into(), asset: w.mint, pay_to: Some(pay_to), withdraw_delay: 900, min_deposit: 100_000, claim_at: 1 };
    let seller = Seller::new(offer.clone(), Wallet::from_key(w.fee_payer.clone()), node(&url), Some(seller_file.clone())).unwrap();
    let mut buyer = Buyer::new(Wallet::from_key(w.buyer.clone()), addr(&w.voucher_key), node(&url), Some(buyer_file.clone()), svm::NETWORK_MAINNET.into(), w.mint).unwrap();
    let sign = |m: &[u8]| -> Result<[u8; 64], String> { Ok(ed25519_dalek::Signer::sign(&w.voucher_key, m).to_bytes()) };
    let token = a(svm::TOKEN_PROGRAM);
    let pay_to_tokens = || w.rpc.token_account(&svm::associated_token_account(&pay_to, &w.mint, &token)).unwrap().map_or(0, |t| t.2);

    // Open, with too little first.
    let requirements = seller.requirements().clone();
    assert!(buyer.deposit("seller", &requirements, 99_999).err().unwrap().contains("at least 100000"));
    let pending = buyer.deposit("seller", &requirements, 100_000).unwrap();
    let answer = seller.deposit(&pending.payload, now_ms());
    assert!(answer.success, "{:?}", answer.error_reason);
    println!("DESK | open sent: {}", answer.transaction);
    let view = buyer.deposited(pending, &answer).unwrap();
    assert_eq!((view.deposit, view.spent, view.remaining), (100_000, 0, 100_000));
    assert_eq!(w.tokens(&addr(&w.buyer)), 900_000);
    let channel = Address::parse(&view.channel).unwrap();

    // Three answers, paid after the fact: 351, 45 and 1,000.
    let mut total = 0;
    for charge in [351u64, 45, 1_000] {
        let (id, t, voucher) = buyer.pay("seller", charge, &sign).unwrap();
        assert_eq!(id, channel.0);
        let paid = seller.check_paid(&channel, charge, t, &voucher, now_ms()).unwrap();
        seller.count_paid(paid).unwrap();
        buyer.paid("seller", t).unwrap();
        total = t;
    }
    assert_eq!(total, 1_396);
    // A voucher for the wrong total, or signed by another key, is refused.
    let wrong: [u8; 64] = ed25519_dalek::Signer::sign(&w.buyer, &svm::voucher_message(&channel, 1_400, 0)).to_bytes();
    assert!(seller.check_paid(&channel, 4, 1_400, &wrong, now_ms()).unwrap_err().reason.contains("voucher_signature"));

    // The seller restarts: what it counted comes back from its file, and it claims all of it.
    drop(seller);
    let seller = Seller::new(offer.clone(), Wallet::from_key(w.fee_payer.clone()), node(&url), Some(seller_file.clone())).unwrap();
    assert_eq!(seller.claim(&channel).map(|c| c.max_claimable), Some(1_396), "the count survived the restart");
    let actions = seller.look_after(now_ms());
    println!("DESK | look after: {actions:?}");
    assert_eq!(actions, vec![Action::Claimed { channel, settled: 1_396 }]);
    assert_eq!(pay_to_tokens(), 1_396, "claimed and paid out to payTo, whose token account the desk made");
    assert_eq!(seller.look_after(now_ms()), vec![], "nothing more to do");

    // The buyer restarts too, then tops up and pays two more answers.
    drop(buyer);
    let mut buyer = Buyer::new(Wallet::from_key(w.buyer.clone()), addr(&w.voucher_key), node(&url), Some(buyer_file.clone()), svm::NETWORK_MAINNET.into(), w.mint).unwrap();
    assert_eq!(buyer.view("seller").map(|v| (v.spent, v.remaining)), Some((1_396, 98_604)));
    let pending = buyer.deposit("seller", &requirements, 50_000).unwrap();
    let answer = seller.deposit(&pending.payload, now_ms());
    assert!(answer.success, "{:?}", answer.error_reason);
    assert_eq!(buyer.deposited(pending, &answer).unwrap().deposit, 150_000);
    for charge in [2_000u64, 604] {
        let (_, t, voucher) = buyer.pay("seller", charge, &sign).unwrap();
        let paid = seller.check_paid(&channel, charge, t, &voucher, now_ms()).unwrap();
        seller.count_paid(paid).unwrap();
        buyer.paid("seller", t).unwrap();
    }

    // A cooperative close: only its buyer may ask; then everything is settled at once.
    let request = buyer.refund_request("seller", None).unwrap();
    assert!(matches!(request.payload, super::wire::Payload::Refund { .. }));
    let refused = seller.refund(&channel, &addr(&w.buyer), None, now_ms());
    assert!(!refused.success && refused.error_reason.unwrap().contains("only the channel's buyer"));
    let answer = seller.refund(&channel, &addr(&w.voucher_key), None, now_ms());
    assert!(answer.success, "{:?}", answer.error_reason);
    buyer.refunded("seller", &answer).unwrap();
    assert_eq!(buyer.view("seller"), None);
    assert_eq!(pay_to_tokens(), 4_000, "every answer paid: 1,396 + 2,604");
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000 - 4_000, "and the rest back to the buyer");
    assert_eq!(w.rpc.channel(&channel).unwrap().map(|c| c.status), Some(ChannelStatus::Distributed), "rent comes back after the window");

    // A second channel, which the buyer leaves on its own after two answers.
    let pending = buyer.deposit("seller", &requirements, 100_000).unwrap();
    let answer = seller.deposit(&pending.payload, now_ms());
    assert!(answer.success, "{:?}", answer.error_reason);
    let second = Address::parse(&buyer.deposited(pending, &answer).unwrap().channel).unwrap();
    assert_ne!(second, channel);
    for charge in [700u64, 300] {
        let (_, t, voucher) = buyer.pay("seller", charge, &sign).unwrap();
        let paid = seller.check_paid(&second, charge, t, &voucher, now_ms()).unwrap();
        seller.count_paid(paid).unwrap();
        buyer.paid("seller", t).unwrap();
    }
    let id = w.rpc.airdrop(&addr(&w.buyer), 1_000_000).unwrap();
    w.rpc.confirm(&id, WAIT).unwrap();
    let due = buyer.leave("seller").unwrap();
    println!("DESK | the buyer left; it can take its money back from {due}");
    assert!(buyer.finish_leaving("seller").unwrap_err().contains("grace period ends"));
    // The seller's next round sees it closing and claims what it is owed before the grace period ends.
    let actions = seller.look_after(now_ms());
    println!("DESK | look after: {actions:?}");
    assert!(actions.contains(&Action::Closed { channel: second, settled: 1_000 }), "{actions:?}");
    assert_eq!(pay_to_tokens(), 5_000);
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000 - 5_000, "the buyer has the rest back without waiting");
    buyer.finish_leaving("seller").unwrap();
    assert_eq!(buyer.views(), vec![]);
    let saved = std::fs::read_to_string(&seller_file).unwrap();
    println!("DESK | the seller's file: {} bytes", saved.len());
}

/// A closed channel's account rent comes back through the seller's desk once the 1,500-slot
/// window after its open has passed (about 11 minutes): its rounds before then leave it, the
/// first after takes it back. Long: run on its own.
#[test]
#[ignore = "needs a test Solana node and about 12 minutes: set OPENHYDRA_SVM_TEST_RPC"]
fn the_desk_takes_the_rent_back_after_the_window() {
    use super::buyer::Buyer;
    use super::seller::{Action, Offer, Seller};
    use super::wallet::Wallet;
    let Some(url) = url() else { return };
    let w = world_with(&url, false);
    let node = |u: &str| Rpc::new(u, crate::http::ReqwestClient::new().unwrap());
    let offer = Offer { network: svm::NETWORK_MAINNET.into(), asset: w.mint, pay_to: Some(w.pay_to), withdraw_delay: 900, min_deposit: 100_000, claim_at: 1 };
    let seller = Seller::new(offer, Wallet::from_key(w.fee_payer.clone()), node(&url), None).unwrap();
    let mut buyer = Buyer::new(Wallet::from_key(w.buyer.clone()), addr(&w.voucher_key), node(&url), None, svm::NETWORK_MAINNET.into(), w.mint).unwrap();
    let pending = buyer.deposit("seller", seller.requirements(), 100_000).unwrap();
    let answer = seller.deposit(&pending.payload, now_ms());
    let channel = Address::parse(&buyer.deposited(pending, &answer).unwrap().channel).unwrap();
    let rent = w.rpc.account(&channel).unwrap().unwrap().lamports;
    let answer = seller.refund(&channel, &addr(&w.voucher_key), None, now_ms());
    assert!(answer.success, "{:?}", answer.error_reason);
    assert_eq!(w.rpc.channel(&channel).unwrap().map(|c| c.status), Some(ChannelStatus::Distributed));
    assert_eq!(seller.look_after(now_ms()), vec![], "too early: nothing to do");
    let started = std::time::Instant::now();
    loop {
        std::thread::sleep(std::time::Duration::from_secs(20));
        let before = w.rpc.balance(&addr(&w.fee_payer)).unwrap();
        let actions = seller.look_after(now_ms());
        if actions.contains(&Action::Reclaimed { channel }) {
            let back = w.rpc.balance(&addr(&w.fee_payer)).unwrap() + 5_000 - before;
            println!("DESK | rent taken back after {} s: {back} lamports", started.elapsed().as_secs());
            assert_eq!(back, rent);
            break;
        }
        assert!(actions.is_empty(), "{actions:?}");
        assert!(started.elapsed().as_secs() < 1_200, "the window should have passed by now");
    }
    assert_eq!(w.rpc.account(&channel).unwrap(), None, "the channel account is gone");
    // Review 7 (R7-1): kept on the desk, missing, until the miss rule forgets it (3 reads over 6
    // hours), so a bill that comes after its close is still counted; nothing more is sent for it.
    assert_eq!(seller.channels().iter().map(|c| c.0).collect::<Vec<_>>(), vec![channel], "kept, missing");
    let before = w.rpc.balance(&addr(&w.fee_payer)).unwrap();
    assert_eq!(seller.look_after(now_ms()), vec![Action::NotFound { channel, misses: 2 }]);
    assert_eq!(w.rpc.balance(&addr(&w.fee_payer)).unwrap(), before, "nothing sent for it");
}

/// Cross-test with the x402 reference code (`x402-foundation/x402`, Go,
/// `mechanisms/svm/paymentchannels`), run by `OPENHYDRA_INTEROP_RUN <in.json> <out.json>`:
/// - the reference seller's acceptance checks pass this buyer's open and top-up transactions and
///   its vouchers;
/// - this seller takes the reference buyer's open and top-up to the chain, and its vouchers.
#[test]
#[ignore = "needs a test Solana node and the reference cross-test program: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_INTEROP_RUN"]
fn our_code_and_the_x402_reference_code_take_each_others_transactions() {
    use super::buyer::Buyer;
    use super::seller::{Action, Offer, Seller};
    use super::wallet::Wallet;
    use super::wire::{ChannelConfig, Deposit, Payload, PaymentPayload, X402_VERSION};
    let Some(url) = url() else { return };
    let Ok(runner) = std::env::var("OPENHYDRA_INTEROP_RUN") else {
        println!("OPENHYDRA_INTEROP_RUN isn't set: nothing run");
        return;
    };
    let w = world_with(&url, false);
    let node = |u: &str| Rpc::new(u, crate::http::ReqwestClient::new().unwrap());
    let offer = Offer { network: svm::NETWORK_MAINNET.into(), asset: w.mint, pay_to: Some(w.pay_to), withdraw_delay: 900, min_deposit: 100_000, claim_at: 1 };
    let seller = Seller::new(offer, Wallet::from_key(w.fee_payer.clone()), node(&url), None).unwrap();
    let requirements = seller.requirements().clone();
    let terms = requirements.check().unwrap();
    let mut buyer = Buyer::new(Wallet::from_key(w.buyer.clone()), addr(&w.voucher_key), node(&url), None, svm::NETWORK_MAINNET.into(), w.mint).unwrap();

    // Ours: an open (not sent yet), a top-up of that channel, two vouchers on it.
    let pending = buyer.deposit("seller", &requirements, 100_000).unwrap();
    let Payload::Deposit { channel_config, deposit, .. } = &pending.payload.payload else { panic!("a deposit") };
    let ours = channel_config.check(&terms).unwrap();
    let memos = |b64: &str| -> Vec<String> {
        let tx = Transaction::from_base64(b64).unwrap();
        (0..tx.message.instructions.len()).map(|i| tx.message.instruction(i)).filter(|ix| ix.program == a(program::MEMO_PROGRAM)).map(|ix| String::from_utf8(ix.data).unwrap()).collect()
    };
    let binding = svm::binding_memo(&terms.receiver_authorizer);
    let open_memo = memos(&deposit.transaction).into_iter().find(|m| *m != binding).unwrap();
    let top_up_memo = hex::encode(rand::random::<[u8; 16]>());
    let mut top_up = Transaction::unsigned(program::setup_message(&terms, &ours, Setup::TopUp { amount: 50_000 }, &top_up_memo, w.rpc.latest_blockhash().unwrap()).unwrap());
    top_up.sign(&w.buyer).unwrap();
    let vouchers: Vec<_> = [1_000u64, 2_500].iter().map(|n| serde_json::json!({ "amount": n, "signature": svm::sign_voucher(&w.voucher_key, &ours.id, *n, 0) })).collect();

    // What the reference buyer is to build: its own channel (another voucher key), fresh.
    let ref_signer = fresh_key();
    let input = serde_json::json!({
        "mint": w.mint.to_string(), "payTo": w.pay_to.to_string(), "feePayer": addr(&w.fee_payer).to_string(),
        "tokenProgram": svm::TOKEN_PROGRAM, "bindingMemo": binding, "withdrawDelay": 900,
        "ours": {
            "openTx": deposit.transaction, "payer": addr(&w.buyer).to_string(), "authorizedSigner": addr(&w.voucher_key).to_string(),
            "memo": open_memo, "channel": ours.id.to_string(), "topUpTx": top_up.to_base64(), "topUpMemo": top_up_memo,
            "deposit": 100_000, "openSlot": ours.seeds.open_slot, "topUpAmount": 50_000, "vouchers": vouchers,
        },
        "ref": {
            "payerSecret": hex::encode(w.buyer.to_keypair_bytes()), "signerSecret": hex::encode(ref_signer.to_keypair_bytes()),
            "blockhash": bs58::encode(w.rpc.latest_blockhash().unwrap()).into_string(), "deposit": 100_000,
            "openSlot": w.rpc.slot().unwrap(), "topUpAmount": 50_000, "voucherAmounts": [300, 800],
        },
    });
    let dir = tempfile::tempdir().unwrap();
    let (inp, outp) = (dir.path().join("in.json"), dir.path().join("out.json"));
    std::fs::write(&inp, serde_json::to_vec_pretty(&input).unwrap()).unwrap();
    let status = std::process::Command::new(&runner).arg(&inp).arg(&outp).status().unwrap();
    assert!(status.success(), "the reference program failed");
    let out: serde_json::Value = serde_json::from_slice(&std::fs::read(&outp).unwrap()).unwrap();
    println!("INTEROP | the reference's verdicts on ours: open {}, top-up {}, vouchers {}", out["oursOpen"], out["oursTopUp"], out["oursVouchers"]);

    // The reference seller takes ours, and reads the same channel out of it.
    assert_eq!(out["oursOpen"], "ok");
    assert_eq!(out["oursOpenChannel"], ours.id.to_string());
    assert_eq!(out["oursOpenSalt"], ours.seeds.salt);
    assert_eq!(out["oursTopUp"], "ok");
    assert_eq!(out["oursVouchers"], serde_json::json!(["ok", "ok"]));

    // This seller takes the reference buyer's open and top-up to the chain, and its vouchers.
    let r = &out["ref"];
    let ref_config = ChannelConfig::for_terms(&terms, &addr(&w.buyer), &addr(&ref_signer), r["salt"].as_u64().unwrap(), r["openSlot"].as_u64().unwrap());
    let ref_channel = ref_config.check(&terms).unwrap().id;
    assert_eq!(r["channel"], ref_channel.to_string(), "the same channel address both ways");
    let payload = |tx: &serde_json::Value, amount: u64| PaymentPayload {
        x402_version: X402_VERSION,
        accepted: requirements.clone(),
        payload: Payload::Deposit { channel_config: ref_config.clone(), voucher: None, authorization: None, deposit: Deposit { amount: amount.to_string(), transaction: tx.as_str().unwrap().into() } },
    };
    let answer = seller.deposit(&payload(&r["openTx"], 100_000), now_ms());
    assert!(answer.success, "the reference open: {:?}", answer.error_reason);
    let answer = seller.deposit(&payload(&r["topUpTx"], 50_000), now_ms());
    assert!(answer.success, "the reference top-up: {:?}", answer.error_reason);
    assert_eq!(w.rpc.channel(&ref_channel).unwrap().unwrap().deposit, 150_000);
    let mut total = 0;
    for v in r["vouchers"].as_array().unwrap() {
        let amount = v["amount"].as_u64().unwrap();
        let sig: [u8; 64] = bs58::decode(v["signature"].as_str().unwrap()).into_vec().unwrap().try_into().unwrap();
        let paid = seller.check_paid(&ref_channel, amount - total, amount, &sig, now_ms()).unwrap();
        seller.count_paid(paid).unwrap();
        total = amount;
    }
    // Ours goes to the chain through this seller too, and is paid.
    let answer = seller.deposit(&pending.payload, now_ms());
    assert!(answer.success, "{:?}", answer.error_reason);
    buyer.deposited(pending, &answer).unwrap();
    let actions = seller.look_after(now_ms());
    assert!(actions.contains(&Action::Claimed { channel: ref_channel, settled: 800 }), "{actions:?}");
    println!("INTEROP | the reference buyer's open, top-up and vouchers were taken and claimed: {actions:?}");

    // Both channels closed, so nothing is left in escrow (PHASE4-TEST-PLAN §6): ours cooperatively
    // at our buyer's request (nothing was claimed on it: the vouchers above were for the reference's
    // check only); the reference buyer's from the seller's side, `settle_and_seal` + `distribute`
    // in one transaction, asked with its voucher key.
    let token = a(svm::TOKEN_PROGRAM);
    let request = buyer.refund_request("seller", None).unwrap();
    assert!(matches!(request.payload, Payload::Refund { .. }));
    let answer = seller.refund(&ours.id, &addr(&w.voucher_key), None, now_ms());
    assert!(answer.success, "our channel's cooperative close: {:?}", answer.error_reason);
    buyer.refunded("seller", &answer).unwrap();
    assert_eq!(buyer.view("seller"), None);
    let answer = seller.refund(&ref_channel, &addr(&ref_signer), None, now_ms());
    assert!(answer.success, "the reference channel's close: {:?}", answer.error_reason);
    assert_eq!(answer.amount.as_deref(), Some("800"), "the seller keeps exactly what it claimed");
    for (name, channel) in [("ours", ours.id), ("the reference's", ref_channel)] {
        assert_eq!(w.rpc.channel(&channel).unwrap().map(|c| c.status), Some(ChannelStatus::Distributed), "{name}");
        let escrow = w.rpc.token_account(&svm::associated_token_account(&channel, &w.mint, &token)).unwrap();
        assert!(escrow.map_or(true, |t| t.2 == 0), "{name}: nothing left in escrow ({escrow:?})");
    }
    assert_eq!(w.tokens(&addr(&w.buyer)), 1_000_000 - 800, "the buyer has every unclaimed micro-unit back: 100,000 and 149,200");
    assert_eq!(w.tokens(&w.pay_to), 800, "payTo has the reference buyer's two vouchers, no more");
    println!("INTEROP | both channels closed: buyer {} · payTo {}", w.tokens(&addr(&w.buyer)), w.tokens(&w.pay_to));
}
