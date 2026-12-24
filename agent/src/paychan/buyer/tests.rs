//! The buyer desk's own tests, against a pretend node ([`super::fake_chain`]).

use std::cell::Cell;
use std::sync::Arc;

use super::fake_chain::{rent, FakeChain};
use super::*;
use crate::paychan::wire::tests::{key, offer, who};

thread_local!(static NOW: Cell<u64> = const { Cell::new(1_800_000_000_000) });
fn now() -> u64 {
    NOW.with(|n| n.get())
}
fn set_now(ms: u64) {
    NOW.with(|n| n.set(ms));
}

const START_SLOT: u64 = 400_000_000;
const START_UNIX: i64 = 1_800_000_000;

fn per_token(network: &str, grace: u64) -> Requirements {
    let mut o = offer(0);
    o.extra.pricing = Some(crate::paychan::wire::PRICING_PER_TOKEN.into());
    o.network = network.into();
    o.asset = if network == svm::NETWORK_MAINNET { svm::USDC_MAINNET.into() } else { svm::USDC_DEVNET.into() };
    o.extra.withdraw_delay = grace;
    o
}

fn usdc_of(network: &str) -> Address {
    Address::parse(if network == svm::NETWORK_MAINNET { svm::USDC_MAINNET } else { svm::USDC_DEVNET }).unwrap()
}

struct Desk {
    chain: Arc<FakeChain>,
    buyer: Buyer<Arc<FakeChain>>,
    file: PathBuf,
    network: String,
    _dir: tempfile::TempDir,
}

impl Desk {
    fn new(network: &str) -> Desk {
        let chain = FakeChain::new(START_SLOT, START_UNIX);
        chain.set_network(network);
        if network == svm::NETWORK_MAINNET {
            // G4 and the stop switch: this chain's program passes the test pin; the list allows.
            chain.put_fake_program();
            crate::paychan::pin::testing::allow_fake_mainnet_on_this_thread();
        }
        let mint = usdc_of(network);
        chain.mint(&mint);
        chain.tokens_to(&who(1), &mint, 100_000_000);
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("buyer.json");
        let buyer = Desk::open(&chain, &file, network);
        Desk { chain, buyer, file, network: network.into(), _dir: dir }
    }
    fn open(chain: &Arc<FakeChain>, file: &std::path::Path, network: &str) -> Buyer<Arc<FakeChain>> {
        let mut b = Buyer::new(Wallet::from_key(key(1)), who(2), Rpc::new("http://fake", Arc::clone(chain)), Some(file.to_path_buf()), network.into(), usdc_of(network)).unwrap();
        b.clock = now;
        b
    }
    fn restart(&mut self) {
        self.buyer = Desk::open(&self.chain, &self.file, &self.network);
    }
    fn offer(&self) -> Requirements {
        per_token(&self.network, 3_600)
    }
    fn land(&self, pending: &PendingDeposit) -> Address {
        self.chain.land(pending)
    }
    fn saved(&self) -> Value {
        serde_json::from_str(&std::fs::read_to_string(&self.file).unwrap()).unwrap()
    }
    /// An open of `amount`, landed and confirmed.
    fn opened(&mut self, seller: &str, amount: u64) -> Address {
        let pending = self.buyer.deposit(seller, &self.offer(), amount).unwrap();
        let id = self.land(&pending);
        self.buyer.deposited(pending, &ok()).unwrap();
        id
    }
}

fn ok() -> SettlementResponse {
    SettlementResponse { success: true, error_reason: None, payer: None, transaction: String::new(), network: String::new(), amount: None, extra: None }
}
fn failed(why: &str) -> SettlementResponse {
    SettlementResponse { success: false, error_reason: Some(why.into()), ..ok() }
}
fn sign(m: &[u8]) -> Result<[u8; 64], String> {
    Ok(ed25519_dalek::Signer::sign(&key(2), m).to_bytes())
}

/// U7: the close question says what the seller has already claimed, read from the chain; the
/// plain list reads nothing and says nothing of it; a channel the chain can't be asked about
/// has no figure (never a made-up 0).
#[test]
fn a_channels_claimed_figure_is_read_from_the_chain_only_when_asked() {
    use base64::Engine;
    struct Node(std::sync::Mutex<Vec<serde_json::Value>>, std::sync::atomic::AtomicUsize);
    impl Post for &Node {
        fn post_json(&self, _: &str, body: &str) -> Result<String, String> {
            if body.contains("getGenesisHash") {
                return Ok(serde_json::json!({ "result": "EtWTRABZaYq6iMfeYKouRu166VU2xqa1wcaWoxPkrZBG" }).to_string());
            }
            self.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut r = self.0.lock().unwrap();
            if r.is_empty() { Err("connection refused".into()) } else { Ok(r.remove(0).to_string()) }
        }
    }
    let mut o = offer(0);
    o.extra.pricing = Some(super::super::wire::PRICING_PER_TOKEN.into());
    let terms = o.check().unwrap();
    let config = ChannelConfig::for_terms(&terms, &Address::from_key(&key(1).verifying_key()), &Address::from_key(&key(2).verifying_key()), 7, 100);
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("buyer.json");
    let saved = serde_json::json!({ "version": 1, "channels": [{ "seller": "S", "requirements": o, "channelConfig": config, "deposit": "1000000", "confirmed": "4100", "signed": "4100" }] });
    std::fs::write(&file, saved.to_string()).unwrap();
    let mut account = vec![0u8; svm::CHANNEL_ACCOUNT_LEN];
    account[0] = svm::ACCOUNT_CHANNEL;
    account[12..20].copy_from_slice(&1_000_000u64.to_le_bytes());
    account[20..28].copy_from_slice(&4_100u64.to_le_bytes());
    let reply = serde_json::json!({ "result": { "value": { "owner": svm::PROGRAM_ID, "lamports": 988_800, "data": [base64::engine::general_purpose::STANDARD.encode(&account), "base64"] } } });
    let node = Node(std::sync::Mutex::new(vec![reply]), Default::default());
    let usdc = Address::parse(svm::USDC_DEVNET).unwrap();
    let mut buyer = Buyer::new(Wallet::from_key(key(1)), Address::from_key(&key(2).verifying_key()), Rpc::new("http://node", &node), Some(file), svm::NETWORK_DEVNET.into(), usdc).unwrap();
    let plain = buyer.views();
    assert_eq!((plain.len(), plain[0].spent, plain[0].claimed), (1, 4_100, None));
    assert!(serde_json::to_value(&plain[0]).unwrap().get("claimed").is_none(), "left out when not read");
    assert_eq!(node.1.load(std::sync::atomic::Ordering::SeqCst), 0, "the plain list asks the chain nothing");
    assert_eq!(buyer.views_with_claims()[0].claimed, Some(4_100), "the seller has claimed what was spent");
    assert_eq!(buyer.views_with_claims()[0].claimed, None, "the chain couldn't be asked");
}

#[test]
fn a_buyer_opens_channels_only_under_an_offer_it_can_pay_per_token() {
    let rpc = Rpc::new("http://127.0.0.1:9", crate::http::ReqwestClient::new().unwrap());
    let usdc = Address::parse(svm::USDC_DEVNET).unwrap();
    let mut buyer = Buyer::new(Wallet::from_key(key(1)), Address::from_key(&key(2).verifying_key()), rpc, None, svm::NETWORK_DEVNET.into(), usdc).unwrap();
    let marked = |amount: u64| {
        let mut o = offer(amount);
        o.extra.pricing = Some(super::super::wire::PRICING_PER_TOKEN.into());
        o
    };
    let mut refused = |o: &Requirements| buyer.deposit("s", o, 100_000).err().expect("refused");
    assert!(refused(&offer(0)).contains("doesn't say how it prices"), "nothing per request, unmarked: it would read as free");
    assert!(refused(&offer(1_000)).contains("fixed amount before each request"));
    let mut mainnet = marked(0);
    mainnet.network = svm::NETWORK_MAINNET.into();
    assert!(refused(&mainnet).contains("this node pays in"), "another network");
    let mut other_token = marked(0);
    other_token.asset = svm::USDC_MAINNET.into();
    assert!(refused(&other_token).contains("this node pays in"), "another token");
    // The right offer gets as far as reading the wallet's balance (no chain here).
    assert!(!refused(&marked(0)).contains("this node pays in"));
}

// ── B2: a lost open ──

/// The open's record, with the salt and slot that find its channel again, is in the file before
/// the signed deposit is handed back; a reply that never comes is settled from the chain alone.
#[test]
fn an_open_is_saved_before_its_deposit_is_returned_and_a_lost_reply_is_found_on_chain() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let pending = d.buyer.deposit("S", &d.offer(), 2_000_000).unwrap();
    let saved = d.saved();
    let rec = &saved["pending"][0];
    let Payload::Deposit { channel_config, .. } = &pending.payload.payload else { panic!() };
    assert_eq!((rec["seller"].as_str(), rec["amount"].as_str()), (Some("S"), Some("2000000")));
    assert_eq!(rec["channelConfig"]["salt"], channel_config.salt.as_str(), "the salt is on disk");
    assert_eq!(rec["channelConfig"]["openSlot"], START_SLOT, "and the open slot");
    assert_eq!(d.buyer.views()[0].state, "opening", "listed while it is confirmed");
    // The seller lands it; its answer is lost.
    let id = d.land(&pending);
    drop(pending);
    assert!(matches!(d.buyer.resolve("S").unwrap(), Resolved::Adopted(v) if v.channel == id.to_string() && v.deposit == 2_000_000 && v.state == "open"));
    assert_eq!(d.saved()["pending"].as_array().unwrap().len(), 0, "no pending record left");
    assert_eq!(d.buyer.view("S").unwrap().remaining, 2_000_000);
}

/// A seller that lands the open and answers "failed" (or a reply cut short): the open stays
/// pending, is waited on while the chain could still take it, and is dropped only after that, on
/// a node that shows this network's token.
#[test]
fn a_failed_answer_keeps_the_open_pending_until_the_chain_settles_it() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let pending = d.buyer.deposit("S", &d.offer(), 2_000_000).unwrap();
    assert!(d.buyer.deposited(pending, &failed("confirmation timed out")).unwrap_err().contains("timed out"));
    assert_eq!(d.saved()["pending"].as_array().unwrap().len(), 1, "kept: a 'failed' doesn't mean it wasn't sent");
    assert!(matches!(d.buyer.resolve("S").unwrap(), Resolved::Waiting(w) if w.contains("block height")), "the chain could still take it");
    // Its blockhash lives 150 blocks (the fake's lastValidBlockHeight); at that height it still could.
    d.chain.advance(150, 60);
    assert!(matches!(d.buyer.resolve("S").unwrap(), Resolved::Waiting(_)), "at the last valid height");
    d.chain.advance(1, 1);
    // A node that doesn't show this network's token: nothing is dropped on its word.
    d.chain.0.lock().unwrap().hidden.push(usdc_of(svm::NETWORK_DEVNET).to_string());
    assert!(matches!(d.buyer.resolve("S").unwrap(), Resolved::Waiting(w) if w.contains("doesn't show this network")));
    d.chain.0.lock().unwrap().hidden.clear();
    assert_eq!(d.buyer.resolve("S").unwrap(), Resolved::Dropped);
    assert!(d.buyer.views().is_empty());
    assert_eq!(d.saved()["pending"].as_array().unwrap().len(), 0);
    // The wallet can open again.
    assert!(d.buyer.deposit("S", &d.offer(), 2_000_000).is_ok());
}

/// Review 8 (R8-3): a node catching up between two reads must not make an open that landed look
/// dropped (the compute retry then signs a second deposit). The finalized height is read before the
/// channel, as the top-up path does: a channel read after the height can't be older than it.
#[test]
fn r8_3_an_open_that_landed_isnt_dropped_on_a_node_catching_up_between_reads() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let pending = d.buyer.deposit("S", &d.offer(), 2_000_000).unwrap();
    let id = d.land(&pending);
    assert!(d.buyer.deposited(pending, &failed("confirmation timed out")).unwrap_err().contains("timed out"));
    // Past its blockhash's life (150 blocks here): had it not landed, it couldn't any more.
    d.chain.advance(151, 61);
    // The node answers its next call from before the open landed, then has caught up.
    {
        let mut s = d.chain.0.lock().unwrap();
        s.behind = 1;
        s.behind_height = START_SLOT;
        s.behind_hidden = vec![id.to_string()];
    }
    let resolved = d.buyer.resolve("S").unwrap();
    assert!(matches!(&resolved, Resolved::Adopted(v) if v.channel == id.to_string() && v.deposit == 2_000_000), "a landed open taken for dropped: {resolved:?}");
    assert_eq!(d.buyer.view("S").unwrap().remaining, 2_000_000, "on record, so it can be closed");
    // With the node in step, the same reads take it as they did.
    assert!(matches!(d.buyer.resolve("S").unwrap(), Resolved::Adopted(_)));
}

/// A pending record from before blockhash heights were kept: the program's open-slot window
/// decides when it can't land any more.
#[test]
fn a_pending_open_without_its_blockhash_height_waits_for_the_open_slot_window() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let pending = d.buyer.deposit("S", &d.offer(), 2_000_000).unwrap();
    drop(pending);
    let mut saved = d.saved();
    saved["pending"][0].as_object_mut().unwrap().remove("lastValidBlockHeight");
    std::fs::write(&d.file, saved.to_string()).unwrap();
    d.restart();
    d.chain.advance(1_000, 400);
    assert!(matches!(d.buyer.resolve("S").unwrap(), Resolved::Waiting(w) if w.contains("slot")));
    d.chain.advance(svm::OPEN_SLOT_WINDOW, 600);
    assert_eq!(d.buyer.resolve("S").unwrap(), Resolved::Dropped);
}

/// The chain read that confirms an open can lag the seller's: the open isn't lost, it waits.
#[test]
fn an_open_the_chain_doesnt_show_yet_stays_pending_and_one_open_at_a_time() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let pending = d.buyer.deposit("S", &d.offer(), 2_000_000).unwrap();
    assert!(d.buyer.deposited(pending, &ok()).unwrap_err().contains("isn't on chain"));
    assert!(d.buyer.deposit("S", &d.offer(), 1_000_000).err().unwrap().contains("still being confirmed"), "no second open beside a pending one");
    assert_eq!(d.buyer.views().len(), 1);
}

/// B2 test 2 (desk level): a buyer restarted with a pending open finds it at start.
#[test]
fn a_buyer_restarted_with_a_pending_open_recovers_it_at_start() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let pending = d.buyer.deposit("S", &d.offer(), 2_000_000).unwrap();
    let id = d.land(&pending);
    drop(pending);
    d.restart();
    let v = d.buyer.view("S").expect("recovered at start");
    assert_eq!((v.channel, v.deposit, v.state), (id.to_string(), 2_000_000, "open"));
}

/// A top-up whose answer was lost is taken when the chain shows it.
#[test]
fn a_lost_top_up_is_adopted_from_the_chain() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    d.opened("S", 1_000_000);
    let pending = d.buyer.deposit("S", &d.offer(), 500_000).unwrap();
    d.land(&pending);
    assert!(d.buyer.deposited(pending, &failed("cut short")).is_err());
    assert_eq!(d.buyer.view("S").unwrap().deposit, 1_000_000, "not counted on the seller's word");
    let acts = d.buyer.look_after();
    assert!(acts.iter().any(|a| matches!(a, BuyerAction::Resolved { outcome: Resolved::Adopted(_), .. })), "{acts:?}");
    assert_eq!(d.buyer.view("S").unwrap().deposit, 1_500_000);
}

// ── B3: one network's state ──

/// `buyer::tests::load_drops_channels_of_another_network`: a mainnet record in the file is never
/// used by a devnet desk, and never lost by it: it is written back as it was.
#[test]
fn load_drops_channels_of_another_network() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    d.opened("S", 1_000_000);
    let mut text: Value = d.saved();
    let mut mainnet = text["channels"][0].clone();
    mainnet["seller"] = "M".into();
    mainnet["requirements"]["network"] = svm::NETWORK_MAINNET.into();
    mainnet["requirements"]["asset"] = svm::USDC_MAINNET.into();
    mainnet["channelConfig"]["token"] = svm::USDC_MAINNET.into();
    text["channels"].as_array_mut().unwrap().push(mainnet.clone());
    let mut pending_mainnet = mainnet.clone();
    pending_mainnet["amount"] = "5".into();
    pending_mainnet["createdMs"] = 1.into();
    text["pending"].as_array_mut().unwrap().push(pending_mainnet.clone());
    std::fs::write(&d.file, text.to_string()).unwrap();
    d.restart();
    assert_eq!(d.buyer.views().iter().map(|v| v.seller.as_str()).collect::<Vec<_>>(), vec!["S"], "only this network's");
    assert_eq!(d.buyer.records_set_aside(), 2);
    // A change rewrites the file: the other network's records are still in it, unchanged.
    d.buyer.pay("S", 1_000, &sign).unwrap();
    let after = d.saved();
    assert!(after["channels"].as_array().unwrap().contains(&mainnet));
    assert!(after["pending"].as_array().unwrap().contains(&pending_mainnet));
    // And a mainnet desk on the same file sees only those.
    let chain = FakeChain::new(START_SLOT, START_UNIX);
    chain.set_network(svm::NETWORK_MAINNET);
    let main = Desk::open(&chain, &d.file, svm::NETWORK_MAINNET);
    assert_eq!(main.views().iter().map(|v| v.seller.as_str()).collect::<Vec<_>>(), vec!["M"], "{:?}", main.views());
}

/// `buyer::tests::a_single_not_found_read_doesnt_forget_a_channel`: a channel the node says isn't
/// there is kept (shown as closing) until reads over time agree, from a node on this network.
#[test]
fn a_single_not_found_read_doesnt_forget_a_channel() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let id = d.opened("S", 1_000_000);
    d.chain.0.lock().unwrap().hidden.push(id.to_string());
    // The seller says it closed it, but its transaction isn't one the node knows.
    d.buyer.refunded("S", &ok()).unwrap();
    assert_eq!(d.buyer.view("S").map(|v| v.state), Some("closing"), "kept after one read");
    assert!(!d.buyer.pays("S", &d.offer()), "not paid from meanwhile");
    // Another network's node (its token isn't there) adds no evidence, however often it is asked.
    d.chain.0.lock().unwrap().hidden.push(usdc_of(svm::NETWORK_DEVNET).to_string());
    for i in 0..5 {
        set_now(now() + 20 * 60 * 1_000);
        assert!(d.buyer.look_after().contains(&BuyerAction::Checked { seller: "S".into(), forgotten: false }), "read {i}");
    }
    d.chain.0.lock().unwrap().hidden.retain(|h| *h == id.to_string());
    // On this network: reads count only six hours apart; the third forgets it.
    let checked = |b: &mut Buyer<Arc<FakeChain>>| b.look_after().into_iter().find_map(|a| match a {
        BuyerAction::Checked { forgotten, .. } => Some(forgotten),
        _ => None,
    });
    assert_eq!((checked(&mut d.buyer), checked(&mut d.buyer)), (Some(false), Some(false)), "reads within six hours of the first don't count");
    set_now(now() + MISSING_SPAN_MS);
    assert_eq!(checked(&mut d.buyer), Some(false), "the second, six hours on: not yet");
    set_now(now() + MISSING_SPAN_MS - 1);
    assert_eq!(checked(&mut d.buyer), Some(false), "a moment short of six hours more: not counted");
    set_now(now() + 1);
    assert_eq!(checked(&mut d.buyer), Some(true), "the third, six hours after the second");
    assert_eq!(d.buyer.view("S"), None);
}

/// A node that lagged shows the channel again: it isn't missing any more.
#[test]
fn a_channel_that_shows_again_is_not_missing() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let id = d.opened("S", 1_000_000);
    d.chain.0.lock().unwrap().hidden.push(id.to_string());
    let _ = d.buyer.refunded("S", &ok());
    assert_eq!(d.buyer.view("S").unwrap().state, "closing");
    d.chain.0.lock().unwrap().hidden.clear();
    d.buyer.look_after();
    assert_eq!(d.buyer.view("S").unwrap().state, "open");
}

/// A close the chain itself reports (Distributed) is believed at once.
#[test]
fn a_channel_the_chain_shows_closed_is_forgotten_at_once() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let id = d.opened("S", 1_000_000);
    let c = d.chain.decoded(&id).unwrap();
    d.chain.put(&id, svm::PROGRAM_ID, rent(256), super::fake_chain::channel_data(&c.seeds(), 3, c.deposit, 0, 0, 0, 0, c.grace_period, &c.rent_payer));
    d.buyer.refunded("S", &ok()).unwrap();
    assert_eq!(d.buyer.view("S"), None);
}

// ── B4: deposit caps ──

#[test]
fn a_mainnet_open_over_the_channel_cap_is_refused_before_signing() {
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    // The program check comes first (G4) and a pass is kept two minutes; past it, nothing is read.
    assert!(crate::paychan::pin::deposits_allowed(d.buyer.rpc.as_ref(), &d.network).is_allowed());
    let before = d.chain.0.lock().unwrap().calls.len();
    let err = d.buyer.deposit("S", &d.offer(), 10_000_001).err().expect("refused");
    assert_eq!(err, "a channel may hold at most 10.00 USDC on mainnet while payment channels are experimental; this deposit is 10.000001", "owner, 25 Dec: the words say experimental");
    assert_eq!(d.chain.0.lock().unwrap().calls.len(), before, "refused before anything is read, let alone signed");
    assert!(!d.file.exists() || d.saved()["pending"].as_array().unwrap().is_empty(), "no record of it");
    assert!(d.buyer.deposit("S", &d.offer(), 10_000_000).is_ok(), "exactly the cap is fine");
}

#[test]
fn a_mainnet_top_up_that_takes_a_channel_over_the_cap_is_refused_before_signing() {
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    d.opened("S", 10_000_000);
    let before = d.chain.0.lock().unwrap().calls.len();
    let err = d.buyer.deposit("S", &d.offer(), 1).err().expect("refused");
    assert!(err.contains("holds 10.00") && err.contains("10.000001"), "{err}");
    assert_eq!(d.chain.0.lock().unwrap().calls.len(), before);
}

#[test]
fn the_wallet_cap_counts_every_open_channel() {
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    d.opened("A", 10_000_000);
    d.opened("B", 10_000_000);
    let err = d.buyer.deposit("C", &d.offer(), 5_000_001).err().expect("refused");
    assert!(err.contains("at most 25.00 USDC together on mainnet while payment channels are experimental;") && err.contains("25.000001"), "{err}");
    // A pending open counts too.
    let _pending = d.buyer.deposit("C", &d.offer(), 4_000_000).unwrap();
    assert!(d.buyer.deposit("D", &d.offer(), 1_000_001).err().unwrap().contains("together"));
    assert!(d.buyer.deposit("D", &d.offer(), 1_000_000).is_ok());
}

#[test]
fn devnet_has_no_cap_unless_set() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    assert_eq!(d.buyer.limits(), Limits::default());
    d.opened("S", 50_000_000);
    assert!(d.buyer.deposit("S", &d.offer(), 40_000_000).is_ok(), "devnet: no cap by default");
    // Set (the --channel-max-deposit settings): the same refusals as mainnet's.
    let limits = Limits { max_channel_deposit: Some(1_000_000), max_wallet_deposit: Some(2_000_000), ..Limits::default() };
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    d.buyer = Desk::open(&d.chain, &d.file, svm::NETWORK_DEVNET).with_limits(limits);
    assert_eq!(d.buyer.deposit("S", &d.offer(), 1_000_001).err().unwrap(), "a channel may hold at most 1.00 USDC; this deposit is 1.000001", "a limit set on devnet is this node's own: nothing said of mainnet");
    // Mainnet's figures, made smaller or larger by the setting.
    let main = Limits::for_network(svm::NETWORK_MAINNET);
    assert_eq!((main.max_channel_deposit, main.max_wallet_deposit, main.max_answer_charge, main.max_price_per_mtok, main.max_grace_secs), (Some(10_000_000), Some(25_000_000), Some(500_000), Some(50_000_000), Some(172_800)));
}

// ── G7: the grace period ──

#[test]
fn a_mainnet_offer_with_more_than_48_hours_of_grace_is_refused() {
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    assert!(d.buyer.deposit("S", &per_token(svm::NETWORK_MAINNET, 172_800), 1_000_000).is_ok());
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    let err = d.buyer.deposit("S", &per_token(svm::NETWORK_MAINNET, 172_801), 1_000_000).err().expect("refused");
    assert!(err.contains("49 hours") && err.contains("at most 48"), "{err}");
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    assert!(d.buyer.deposit("S", &per_token(svm::NETWORK_DEVNET, 2_592_000), 1_000_000).is_ok(), "devnet unaffected");
    // The grace period is in the channel's view.
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    d.opened("S", 1_000_000);
    assert_eq!(d.buyer.view("S").unwrap().grace_secs, 3_600);
}

// ── B6: what one answer can charge ──

fn price(i: u64, o: u64) -> PinnedPrice {
    PinnedPrice { input_micros: i, output_micros: o }
}

#[test]
fn a_channel_keeps_the_price_it_opened_at_and_a_rise_needs_consent() {
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    let pins = BTreeMap::from([("m".to_string(), price(100_000, 400_000))]);
    let pending = d.buyer.deposit_pinned("S", &d.offer(), 1_000_000, Some(pins)).unwrap();
    d.land(&pending);
    d.buyer.deposited(pending, &ok()).unwrap();
    assert_eq!(d.buyer.view("S").unwrap().pinned_prices["m"], price(100_000, 400_000));
    assert_eq!(d.buyer.price_refusal("S", "m", price(100_000, 400_000)), None);
    assert_eq!(d.buyer.price_refusal("S", "m", price(50_000, 400_000)), None, "a lower price is paid");
    let raised = d.buyer.price_refusal("S", "m", price(200_000, 800_000)).expect("refused");
    assert!(raised.contains("rose to 0.20 in, 0.80 out") && raised.contains("accept the new price"), "{raised}");
    assert!(d.buyer.price_refusal("S", "other", price(1, 1)).unwrap().contains("had no price when the channel opened"));
    // The buyer accepts the re-quote: that is the price now, and it survives a restart.
    d.buyer.accept_price("S", "m", price(200_000, 800_000)).unwrap();
    d.restart();
    assert_eq!(d.buyer.price_refusal("S", "m", price(200_000, 800_000)), None);
    assert!(d.buyer.price_refusal("S", "m", price(200_001, 800_000)).is_some());
}

#[test]
fn a_mainnet_price_over_50_usdc_per_million_tokens_is_refused() {
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    let over = BTreeMap::from([("m".to_string(), price(50_000_001, 1))]);
    assert!(d.buyer.deposit_pinned("S", &d.offer(), 1_000_000, Some(over)).err().unwrap().contains("above the cap of 50.00 USDC per million tokens on mainnet while payment channels are experimental"));
    d.opened("S", 1_000_000);
    assert_eq!(d.buyer.price_refusal("S", "m", price(1, 50_000_001)).unwrap(), "m's price (0.000001 in, 50.000001 out USDC per million tokens) is above the cap of 50.00 USDC on mainnet while payment channels are experimental");
    assert!(d.buyer.accept_price("S", "m", price(50_000_001, 1)).is_err());
    assert_eq!(d.buyer.price_refusal("S", "m", price(50_000_000, 50_000_000)), None, "the cap itself is fine (a channel saved without pins)");
    let mut dev = Desk::new(svm::NETWORK_DEVNET);
    dev.opened("S", 1_000_000);
    assert_eq!(dev.buyer.price_refusal("S", "m", price(900_000_000, 1)), None, "devnet: no cap");
}

/// A channel saved before prices were pinned takes the first price it pays at as its pin.
#[test]
fn a_channel_saved_before_pins_pins_its_first_price() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    d.opened("S", 1_000_000);
    d.buyer.pin_if_unpinned("S", "m", price(10, 20)).unwrap();
    assert!(d.buyer.price_refusal("S", "m", price(11, 20)).is_some());
    assert!(d.buyer.price_refusal("S", "n", price(1, 1)).is_some(), "pinned now: another model needs acceptance");
}

#[test]
fn an_answer_over_the_ceiling_is_refused_and_not_signed() {
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    d.opened("S", 1_000_000);
    let err = d.buyer.pay("S", 500_001, &sign).unwrap_err();
    assert!(err.contains("at most 0.50 USDC"), "{err}");
    assert_eq!(d.buyer.view("S").unwrap().at_risk, 0, "nothing signed");
    assert!(d.buyer.pay("S", 500_000, &sign).is_ok());
}

// ── B1 + G6: leaving on one's own ──

/// The whole leave against the pretend node: the SOL check, request_close, the countdown kept
/// over a restart, then `withdraw_payer` (never a refund through `distribute`) after making the
/// wallet's token account idempotently, in one transaction.
#[test]
fn leaving_alone_asks_to_close_then_takes_the_rest_back_with_withdraw_payer() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let id = d.opened("S", 1_000_000);
    d.buyer.pay("S", 300, &sign).unwrap();
    d.buyer.paid("S", 300).unwrap();
    // The seller claimed the 300.
    let c = d.chain.decoded(&id).unwrap();
    d.chain.put(&id, svm::PROGRAM_ID, rent(256), super::fake_chain::channel_data(&c.seeds(), 0, 1_000_000, 300, 300, 0, 0, c.grace_period, &c.rent_payer));
    d.chain.tokens_to(&id, &usdc_of(&d.network), 1_000_000 - 300);
    // No SOL: refused with the figures.
    let err = d.buyer.leave("S").unwrap_err();
    assert!(err.starts_with(NEEDS_SOL), "{err}");
    let st = d.buyer.leave_state("S").unwrap();
    let two = crate::paychan::rpc::fee_allowance(2, LEAVE_COMPUTE_UNITS, crate::paychan::program::PRIORITY_FEE_CEILING_MICRO_LAMPORTS);
    assert_eq!(two, 2 * (5_000 + 8_000), "two transactions' fees at the priority fee ceiling");
    assert_eq!((st.phase, st.wallet_minimum_lamports, st.fees_lamports, st.rent_lamports, st.account_rent_lamports, st.token_account), ("open", rent(0), two, 0, 754_475, "usable"));
    assert_eq!((st.sol_needed_lamports, st.sol_short_lamports), (rent(0) + two, rent(0) + two));
    // P3-4 (devnet run, 24 Dec): what the open dialog shows is what a leave needs: no rent while the
    // wallet's USDC account is there.
    assert_eq!(d.buyer.sol_to_leave().unwrap(), rent(0) + two, "what the open dialog shows");
    assert_eq!(d.buyer.sol_to_leave().unwrap(), st.sol_needed_lamports, "the same figure as the leave's");
    assert!(d.chain.sent().is_empty(), "nothing sent");
    d.chain.fund(&who(1), 1_000_000);
    let ends = d.buyer.leave("S").unwrap();
    assert_eq!(ends, START_UNIX + 3_600);
    assert_eq!(d.buyer.view("S").map(|v| (v.state, v.leave_ends_at)), Some(("leaving", Some(START_UNIX + 3_600))));
    assert!(!d.buyer.pays("S", &d.offer()), "no more answers from it");
    assert!(d.buyer.pay("S", 1, &sign).is_err());
    // A restart mid-grace keeps the countdown, and nothing finishes early.
    d.restart();
    assert_eq!(d.buyer.view("S").unwrap().leave_ends_at, Some(START_UNIX + 3_600));
    let st = d.buyer.leave_state("S").unwrap();
    assert_eq!((st.phase, st.seconds_left, st.refund_at_least_micros), ("waiting", Some(3_600), 999_700));
    assert!(d.buyer.finish_leaving("S").unwrap_err().contains("grace period ends in 3600 s"));
    assert!(matches!(&d.buyer.look_after()[..], [BuyerAction::StillLeaving { .. }]));
    // After the grace period, the round finishes it.
    d.chain.advance(9_000, 3_600);
    assert_eq!(d.buyer.leave_state("S").unwrap().phase, "ready");
    let before = d.chain.tokens_of(&who(1), &usdc_of(&d.network)).unwrap();
    assert_eq!(d.buyer.look_after(), vec![BuyerAction::Left { seller: "S".into() }]);
    assert_eq!(d.chain.tokens_of(&who(1), &usdc_of(&d.network)).unwrap() - before, 999_700, "everything not claimed is back");
    assert_eq!(d.buyer.view("S"), None);
    // What went on chain: request_close alone; then the account create, seal, withdraw_payer and
    // the seller's payout, which has nothing of the buyer's left to send anywhere.
    let sent = d.chain.sent();
    let kinds = |tx: &Transaction| {
        (0..tx.message.instructions.len())
            .map(|i| tx.message.instruction(i))
            .filter(|ix| ix.program.to_string() != crate::paychan::program::COMPUTE_BUDGET_PROGRAM)
            .map(|ix| if ix.program.to_string() == svm::PROGRAM_ID { ix.data[0] } else if ix.program.to_string() == svm::ASSOCIATED_TOKEN_PROGRAM { 100 } else { 200 })
            .collect::<Vec<u8>>()
    };
    assert_eq!(sent.len(), 2);
    assert_eq!(kinds(&sent[0]), vec![100, 5], "the wallet's token account kept (idempotent, M1), then request_close");
    assert_eq!(kinds(&sent[1]), vec![100, 6, 8, 7], "create (idempotent), seal, withdraw_payer, then distribute");
    assert_eq!(d.chain.lamports(&who(1)), 1_000_000 - 2 * super::fake_chain::FEE_PER_SIGNATURE, "the buyer paid two fees, nothing else");
    assert!(sent[1].serialize().len() <= crate::paychan::tx::MAX_TRANSACTION_BYTES);
}

/// G6: the wallet's USDC account was closed after the open: it is made again (rent read from the
/// chain, shown before) in the same transaction as the refund.
#[test]
fn a_leave_with_the_wallets_token_account_gone_makes_it_again_and_says_what_it_costs() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let _id = d.opened("S", 1_000_000);
    d.chain.fund(&who(1), 2_000_000);
    d.buyer.leave("S").unwrap();
    let ata = svm::associated_token_account(&who(1), &usdc_of(&d.network), &Address::parse(svm::TOKEN_PROGRAM).unwrap());
    d.chain.remove(&ata);
    d.chain.advance(9_000, 3_601);
    let st = d.buyer.leave_state("S").unwrap();
    assert_eq!((st.phase, st.rent_lamports), ("ready", 754_475), "165 bytes at today's mainnet rate: 0.00075 SOL");
    assert_eq!((st.sol_needed_lamports, st.token_account), (rent(0) + 13_000 + 754_475, "missing"));
    d.buyer.finish_leaving("S").unwrap();
    assert_eq!(d.chain.tokens_of(&who(1), &usdc_of(&d.network)), Some(1_000_000), "the refund is in the new account");
    // Too little SOL for that rent: refused before anything is sent, saying so.
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    d.opened("S", 1_000_000);
    d.chain.fund(&who(1), rent(0) + 30_000);
    d.buyer.leave("S").unwrap();
    d.chain.remove(&ata);
    d.chain.advance(9_000, 3_601);
    let sent = d.chain.sent().len();
    let err = d.buyer.finish_leaving("S").unwrap_err();
    assert!(err.starts_with(NEEDS_SOL) && err.contains("0.000754475 SOL of rent"), "{err}");
    assert_eq!(d.chain.sent().len(), sent);
}

/// The seller is owed a claim but its account can't take it: the buyer takes its refund and
/// leaves the payout to the seller (a payout to a missing account would go to the treasury).
#[test]
fn a_leave_doesnt_pay_out_to_a_seller_account_that_isnt_there() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let id = d.opened("S", 1_000_000);
    d.chain.fund(&who(1), 2_000_000);
    d.buyer.leave("S").unwrap();
    let c = d.chain.decoded(&id).unwrap();
    // The seller claimed 400 during the grace period (settled, not yet paid out).
    d.chain.put(&id, svm::PROGRAM_ID, rent(256), super::fake_chain::channel_data(&c.seeds(), 2, 1_000_000, 400, 0, START_UNIX, 0, c.grace_period, &c.rent_payer));
    d.chain.advance(9_000, 3_601);
    d.buyer.finish_leaving("S").unwrap();
    let last = d.chain.sent().pop().unwrap();
    let kinds: Vec<u8> = (0..last.message.instructions.len()).map(|i| last.message.instruction(i)).filter(|ix| ix.program.to_string() == svm::PROGRAM_ID).map(|ix| ix.data[0]).collect();
    assert_eq!(kinds, vec![6, 8], "seal and withdraw_payer only");
    assert!(d.chain.sent().iter().all(|tx| (0..tx.message.instructions.len()).all(|i| tx.message.instruction(i).data.first() != Some(&7) || tx.message.instruction(i).program.to_string() != svm::PROGRAM_ID)), "no distribute was ever sent");
    assert_eq!(d.chain.tokens_of(&who(1), &usdc_of(&d.network)).unwrap(), 100_000_000 - 1_000_000 + 999_600);
    assert_eq!(d.buyer.view("S"), None, "the refund is back: nothing left of the buyer's");
}

/// An open found sealed (its seller closed it) is left by taking the refund at once.
#[test]
fn a_sealed_channel_found_on_chain_is_left_at_once() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let pending = d.buyer.deposit("S", &d.offer(), 1_000_000).unwrap();
    let id = d.land(&pending);
    let c = d.chain.decoded(&id).unwrap();
    d.chain.put(&id, svm::PROGRAM_ID, rent(256), super::fake_chain::channel_data(&c.seeds(), 1, 1_000_000, 0, 0, 0, 0, c.grace_period, &c.rent_payer));
    drop(pending);
    assert!(matches!(d.buyer.resolve("S").unwrap(), Resolved::Adopted(v) if v.state == "leaving" && v.leave_ends_at == Some(0)));
    d.chain.fund(&who(1), 2_000_000);
    assert!(d.buyer.look_after().contains(&BuyerAction::Left { seller: "S".into() }));
}

/// The payout's dry run fails (a treasury account missing, say): the refund goes alone.
#[test]
fn a_leave_whose_payout_the_chain_would_refuse_takes_the_refund_alone() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    d.opened("S", 1_000_000);
    d.chain.fund(&who(1), 2_000_000);
    d.buyer.leave("S").unwrap();
    d.chain.advance(9_000, 3_601);
    d.chain.0.lock().unwrap().refuse_in_dry_run = Some((svm::PROGRAM_ID.into(), 7));
    d.buyer.finish_leaving("S").unwrap();
    assert_eq!(d.chain.tokens_of(&who(1), &usdc_of(&d.network)), Some(100_000_000));
    assert_eq!(d.buyer.view("S"), None);
}

/// G6: a frozen USDC account would lose the refund to a distribute and fail a withdraw: nothing is
/// sent until it is thawed.
#[test]
fn a_leave_into_a_frozen_token_account_sends_nothing() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    d.opened("S", 1_000_000);
    d.chain.fund(&who(1), 2_000_000);
    d.buyer.leave("S").unwrap();
    d.chain.advance(9_000, 3_601);
    let ata = svm::associated_token_account(&who(1), &usdc_of(&d.network), &Address::parse(svm::TOKEN_PROGRAM).unwrap());
    let mut acct = d.chain.get(&ata).unwrap();
    acct.data[108] = 2;
    d.chain.put(&ata, &acct.owner, acct.lamports, acct.data.clone());
    let sent = d.chain.sent().len();
    assert!(d.buyer.finish_leaving("S").unwrap_err().contains("frozen"));
    assert_eq!(d.chain.sent().len(), sent);
    assert_eq!(d.buyer.leave_state("S").unwrap().token_account, "frozen");
    acct.data[108] = 1;
    d.chain.put(&ata, &acct.owner, acct.lamports, acct.data);
    d.buyer.finish_leaving("S").unwrap();
}

/// G1: a desk won't run on a client pinned to another network.
#[test]
fn a_desk_refuses_a_client_pinned_to_another_network() {
    let chain = FakeChain::new(START_SLOT, START_UNIX);
    chain.set_network(svm::NETWORK_MAINNET);
    let rpc = Rpc::new("http://fake", Arc::clone(&chain));
    let err = Buyer::new(Wallet::from_key(key(1)), who(2), rpc, None, svm::NETWORK_DEVNET.into(), usdc_of(svm::NETWORK_DEVNET)).err().expect("refused");
    assert!(err.contains("not devnet") || err.contains("not Devnet") || err.to_lowercase().contains("devnet"), "{err}");
}

// ── G4 and the stop switch: new deposits refused, exits not ──

/// The program pin says no (its upgrade key changed): an open and a top-up are refused before
/// anything is read past the check or signed, in plain words; paying on the channel there is, and
/// leaving it, still work.
#[test]
fn a_deposit_is_refused_and_an_exit_allowed_when_the_pin_says_no() {
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    let id = d.opened("S", 2_000_000);
    let (program_data, owner, data) = crate::paychan::pin::testing::fake_program_data_with_authority(&who(99));
    d.chain.put(&program_data, &owner.to_string(), 1_000_000, data);
    // A pass kept from the open would hide the change for up to two minutes: start afresh, as a
    // deposit two minutes later would.
    crate::paychan::pin::testing::allow_fake_mainnet_on_this_thread();
    let (sent, calls) = (d.chain.sent().len(), d.chain.0.lock().unwrap().calls.len());
    for (seller, what) in [("S", "a top-up"), ("T", "an open")] {
        let err = d.buyer.deposit(seller, &d.offer(), 1_000_000).err().unwrap_or_else(|| panic!("{what} allowed"));
        assert!(crate::paychan::pin::is_pause(&err) && err.contains("the key that may change it is different") && err.ends_with("can still be paid out, closed and left."), "{what}: {err}");
        assert!(!err.contains("://") && !err.contains(crate::paychan::pin::MAINNET_AUTHORITY), "no address in it: {err}");
    }
    let asked: Vec<String> = d.chain.0.lock().unwrap().calls[calls..].to_vec();
    assert!(asked.iter().all(|m| m == "getAccountInfo") && asked.len() <= 4, "only the program was read: {asked:?}");
    assert_eq!(d.chain.sent().len(), sent, "nothing sent");
    assert!(d.buyer.pending.is_empty(), "no open on record");
    assert_eq!(d.buyer.view("S").unwrap().deposit, 2_000_000);
    // Paying on the channel there is: a voucher, as before.
    d.buyer.pay("S", 400, &sign).unwrap();
    d.buyer.paid("S", 400).unwrap();
    // Leaving it: asked, then finished after the grace period, the rest back.
    d.chain.fund(&who(1), 2_000_000);
    let before = d.chain.tokens_of(&who(1), &usdc_of(&d.network)).unwrap();
    d.buyer.leave("S").unwrap();
    d.chain.advance(9_000, 3_601);
    d.buyer.finish_leaving("S").unwrap();
    assert_eq!(d.chain.tokens_of(&who(1), &usdc_of(&d.network)).unwrap() - before, 2_000_000, "all of it back (nothing was claimed on chain)");
    assert_eq!(d.buyer.view("S"), None);
    assert!(d.chain.decoded(&id).is_some_and(|c| c.status == svm::ChannelStatus::Distributed));
}

/// The signed list says no (the stop switch; not checked lately; a process that doesn't fetch it):
/// the same refusals, before the program is even read; closing and leaving still work.
#[test]
fn a_deposit_is_refused_and_an_exit_allowed_when_the_list_says_no() {
    use crate::bootstrap_list::{testing::set_verdict_on_this_thread, ListRefusal};
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    d.opened("S", 1_000_000);
    d.opened("U", 1_000_000);
    for (refusal, words) in [
        (ListRefusal::Stopped, "OpenHydra has switched new deposits off for now"),
        (ListRefusal::Stale { checked_ago: std::time::Duration::from_secs(25 * 3_600) }, "last checked 25 hours ago"),
        (ListRefusal::NotWatched, "this device doesn't fetch OpenHydra's signed network list"),
    ] {
        set_verdict_on_this_thread(Some(Err(refusal)));
        let calls = d.chain.0.lock().unwrap().calls.len();
        let err = d.buyer.deposit("S", &d.offer(), 1_000_000).err().expect("refused");
        assert!(crate::paychan::pin::is_pause(&err) && err.contains(words), "{err}");
        assert_eq!(d.chain.0.lock().unwrap().calls.len(), calls, "the list refuses before the chain is asked anything");
    }
    // Devnet deposits answer to the devnet flag only.
    set_verdict_on_this_thread(None);
    let mut dev = Desk::new(svm::NETWORK_DEVNET);
    set_verdict_on_this_thread(Some(Err(ListRefusal::Stopped)));
    assert!(crate::paychan::pin::is_pause(&dev.buyer.deposit("S", &dev.offer(), 1_000_000).err().expect("stopped")));
    set_verdict_on_this_thread(None);
    assert!(dev.buyer.deposit("S", &dev.offer(), 1_000_000).is_ok());
    // Exits: a cooperative close is asked for and taken (the seller's answer), and a leave is
    // finished, with the list still saying no.
    set_verdict_on_this_thread(Some(Err(ListRefusal::Stopped)));
    let request = d.buyer.refund_request("U", None).unwrap();
    assert!(matches!(request.payload, Payload::Refund { .. }));
    d.chain.fund(&who(1), 2_000_000);
    d.buyer.leave("S").unwrap();
    d.chain.advance(9_000, 3_601);
    assert!(d.buyer.look_after().contains(&BuyerAction::Left { seller: "S".into() }));
    assert_eq!(d.buyer.view("S"), None);
}

/// Cantina 3.1.4 with N1: the seller closed an idle channel itself but held the payout back, as
/// the wallet's USDC account is gone (a `distribute` would send the refund to the treasury). The
/// buyer's round finds it sealed, makes the account again and takes the refund with
/// `withdraw_payer`, without being asked to leave.
#[test]
fn a_channel_its_seller_sealed_with_the_refund_held_back_is_taken_back_by_the_round() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let id = d.opened("S", 1_000_000);
    d.buyer.pay("S", 300, &sign).unwrap();
    d.buyer.paid("S", 300).unwrap();
    // The first round reads the chain once: still open, nothing done.
    assert!(d.buyer.look_after().is_empty());
    // The seller's eviction: settle_and_seal claimed 300, the distribute was held.
    let c = d.chain.decoded(&id).unwrap();
    d.chain.put(&id, svm::PROGRAM_ID, rent(256), super::fake_chain::channel_data(&c.seeds(), 1, 1_000_000, 300, 0, 0, 0, c.grace_period, &c.rent_payer));
    let ata = svm::associated_token_account(&who(1), &usdc_of(&d.network), &Address::parse(svm::TOKEN_PROGRAM).unwrap());
    let held = d.chain.tokens_of(&who(1), &usdc_of(&d.network)).unwrap();
    d.chain.remove(&ata);
    d.chain.fund(&who(1), 2_000_000);
    // The next round within ten minutes doesn't read it again; the one after does.
    assert!(d.buyer.look_after().is_empty());
    assert_eq!(d.buyer.view("S").unwrap().state, "open");
    set_now(now() + 10 * 60 * 1_000);
    assert_eq!(d.buyer.look_after(), vec![BuyerAction::Left { seller: "S".into() }]);
    assert_eq!(d.chain.tokens_of(&who(1), &usdc_of(&d.network)), Some(1_000_000 - 300), "the refund, in the account made again ({held} were left in the old one)");
    assert_eq!(d.buyer.view("S"), None);
    // A channel the seller closed and refunded itself is forgotten by the next sweep.
    let id = d.opened("P", 500_000);
    let c = d.chain.decoded(&id).unwrap();
    d.chain.put(&id, svm::PROGRAM_ID, rent(256), super::fake_chain::channel_data(&c.seeds(), 3, 500_000, 0, 0, 0, 1, c.grace_period, &c.rent_payer));
    // N9 (review 24 Dec): on the B3 rule, not on one read: three reads six hours apart.
    set_now(now() + 10 * 60 * 1_000);
    assert_eq!(d.buyer.look_after(), vec![BuyerAction::Checked { seller: "P".into(), forgotten: false }]);
    for forgotten in [false, true] {
        set_now(now() + 6 * 60 * 60 * 1_000);
        assert_eq!(d.buyer.look_after(), vec![BuyerAction::Checked { seller: "P".into(), forgotten }]);
    }
    assert_eq!(d.buyer.view("P"), None);
}

/// N9 (review 24 Dec): the sweep reads every channel unasked, so one wrong read (a lagging or lying
/// node) can't lose a live channel or leave it for good: a channel read once as paid out is kept
/// (and its salt) until reads over time agree, and is used again when the chain shows it open; a
/// leave the sweep marked from one read is undone when the chain shows it open; and a finish that
/// keeps failing is tried less and less often.
#[test]
fn the_sweep_neither_forgets_nor_leaves_a_live_channel_on_one_read() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    let id = d.opened("S", 1_000_000);
    assert!(d.buyer.look_after().is_empty(), "the first sweep: open");
    let c = d.chain.decoded(&id).unwrap();
    let live = d.chain.get(&id).unwrap();
    let put = |status: u8, closure: i64| d.chain.put(&id, svm::PROGRAM_ID, rent(256), super::fake_chain::channel_data(&c.seeds(), status, 1_000_000, 0, 0, closure, 0, c.grace_period, &c.rent_payer));
    // One read says paid out: kept.
    put(3, 0);
    set_now(now() + 10 * 60 * 1_000);
    assert_eq!(d.buyer.look_after(), vec![BuyerAction::Checked { seller: "S".into(), forgotten: false }]);
    assert!(d.buyer.view("S").is_some(), "kept, with its salt");
    // The chain shows it open again: back in use.
    d.chain.put(&id, &live.owner, live.lamports, live.data.clone());
    set_now(now() + 15_000);
    d.buyer.look_after();
    assert_eq!(d.buyer.view("S").unwrap().state, "open");
    assert!(d.buyer.pay("S", 10, &sign).is_ok(), "pays again");
    d.buyer.paid("S", 10).unwrap();
    // One read says closing (asked elsewhere): marked leaving; the chain shows it open after all:
    // the mark is undone, and the channel pays again.
    put(2, START_UNIX);
    set_now(now() + 10 * 60 * 1_000);
    d.buyer.look_after();
    assert_eq!(d.buyer.view("S").unwrap().state, "leaving");
    d.chain.put(&id, &live.owner, live.lamports, live.data.clone());
    set_now(now() + 15_000);
    assert_eq!(d.buyer.look_after(), vec![BuyerAction::Checked { seller: "S".into(), forgotten: false }]);
    assert_eq!(d.buyer.view("S").unwrap().state, "open");
    assert!(d.buyer.pay("S", 10, &sign).is_ok());
    d.buyer.paid("S", 20).unwrap();
    // A leave whose finish keeps failing (the wallet's USDC address holds something else): tried at
    // once, then after 15 s, then 30 s, not every round.
    put(1, 0);
    let ata = svm::associated_token_account(&who(1), &usdc_of(&d.network), &Address::parse(svm::TOKEN_PROGRAM).unwrap());
    d.chain.put(&ata, "11111111111111111111111111111111", rent(0), Vec::new());
    set_now(now() + 10 * 60 * 1_000);
    let tried = |actions: Vec<BuyerAction>| actions.iter().any(|a| matches!(a, BuyerAction::Failed { seller, .. } if seller == "S"));
    assert!(tried(d.buyer.look_after()), "the sweep's leave, tried at once");
    set_now(now() + 5_000);
    assert!(!tried(d.buyer.look_after()), "not again within 15 s");
    set_now(now() + 11_000);
    assert!(tried(d.buyer.look_after()), "after 15 s");
    set_now(now() + 16_000);
    assert!(!tried(d.buyer.look_after()), "then not within 30 s");
    set_now(now() + 15_000);
    assert!(tried(d.buyer.look_after()), "after 30 s");
}

/// M4 (review 23 Dec): a top-up waiting on its answer holds its amount: a second deposit into
/// that channel is refused until it is settled, and the amount counts against the wallet's cap
/// (the consumer drops the desk's lock while the provider answers, so both can be asked at once).
#[test]
fn a_top_up_waiting_on_its_answer_holds_its_amount_against_the_caps() {
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    d.opened("S", 6_000_000);
    d.opened("U", 10_000_000);
    let first = d.buyer.deposit("S", &d.offer(), 4_000_000).unwrap();
    let second = d.buyer.deposit("S", &d.offer(), 4_000_000);
    assert!(second.as_ref().is_err_and(|e| e.contains("still being confirmed")), "a second top-up of the channel while one is in flight: {:?}", second.as_ref().err());
    // The wallet cap counts it: 6 + 4 (in flight) + 10 = 20 held; an open of 6 would make it 26.
    let err = d.buyer.deposit("T", &d.offer(), 6_000_000).err().expect("over the wallet cap");
    assert!(err.contains("at most 25.00 USDC together") && err.contains("they hold 20.00"), "{err}");
    // Its answer confirms it: the hold becomes the deposit.
    d.land(&first);
    d.buyer.deposited(first, &ok()).unwrap();
    assert_eq!(d.buyer.view("S").unwrap().deposit, 10_000_000);
    assert!(d.buyer.deposit("S", &d.offer(), 1).err().unwrap().contains("at most 10.00 USDC"));
    // A top-up whose sending failed (it may have reached the chain) holds its amount until the chain
    // shows it can't land: its blockhash past, read from the finalized height.
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    d.opened("S", 2_000_000);
    let refused = d.buyer.deposit("S", &d.offer(), 1_000_000).unwrap();
    assert!(d.buyer.deposited(refused, &failed("invalid_batch_settlement_svm_settlement_simulation: sending it failed: connection reset")).is_err());
    assert!(d.buyer.deposit("S", &d.offer(), 1_000_000).is_err(), "held while it could still land");
    d.chain.advance(200, 80);
    assert!(matches!(d.buyer.resolve("S"), Ok(Resolved::Dropped)), "released once it can't land");
    assert!(d.buyer.deposit("S", &d.offer(), 1_000_000).is_ok());
}

/// P3-3 (devnet run, 24 Dec): a top-up the seller refused before signing it (under its smallest
/// top-up, deposits paused, a cap) releases its hold at once, so the next, valid top-up isn't
/// refused as "still being confirmed"; one sent and not confirmed keeps it.
#[test]
fn a_top_up_the_seller_refused_before_signing_releases_its_hold() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    d.opened("S", 1_000_000);
    for refusal in ["below_min_top_up: a top-up is at least 1.00 USDC", "deposits_paused: new deposits are paused at this provider", "invalid_payload: this channel has had 6 deposits in the last hour, the most this seller takes; try again later"] {
        let small = d.buyer.deposit("S", &d.offer(), 100_000).unwrap();
        assert!(d.buyer.deposited(small, &failed(refusal)).is_err());
        assert!(d.buyer.view("S").is_some());
    }
    let valid = d.buyer.deposit("S", &d.offer(), 1_000_000);
    assert!(valid.is_ok(), "{:?}", valid.err());
    let valid = valid.unwrap();
    assert!(d.buyer.deposited(valid, &failed("deposit_sent_unconfirmed: sent (x), but the channel can't be read now: timeout; it is read again")).is_err());
    assert!(d.buyer.deposit("S", &d.offer(), 1_000_000).err().unwrap().contains("still being confirmed"), "sent and unconfirmed: still held");
}

/// The instructions of a sent transaction, as in the leave test: the channel program's by their
/// first byte, the associated-token create as 100, anything else (compute budget aside) as 200.
fn kinds_of(tx: &Transaction) -> Vec<u8> {
    (0..tx.message.instructions.len())
        .map(|i| tx.message.instruction(i))
        .filter(|ix| ix.program.to_string() != crate::paychan::program::COMPUTE_BUDGET_PROGRAM)
        .map(|ix| if ix.program.to_string() == svm::PROGRAM_ID { ix.data[0] } else if ix.program.to_string() == svm::ASSOCIATED_TOKEN_PROGRAM { 100 } else { 200 })
        .collect()
}

/// M1 (review 23 Dec): while a channel holds a refund for it, the wallet keeps its USDC account
/// in place, since a `distribute` (anyone may send one once the channel is sealed) sends the
/// refund to the treasury when that account is gone. The round makes it again, and a leave's
/// first transaction makes it too.
#[test]
fn the_wallet_keeps_its_usdc_account_while_a_channel_holds_its_refund() {
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    d.opened("S", 1_000_000);
    let ata = svm::associated_token_account(&who(1), &usdc_of(&d.network), &Address::parse(svm::TOKEN_PROGRAM).unwrap());
    d.chain.remove(&ata);
    d.chain.fund(&who(1), 2_000_000);
    d.buyer.look_after();
    assert!(d.chain.get(&ata).is_some(), "the round made the account again");
    assert_eq!(d.chain.sent().iter().map(kinds_of).collect::<Vec<_>>(), vec![vec![100]]);
    // A leave with the account gone: made again in the same transaction as request_close.
    d.chain.remove(&ata);
    d.buyer.leave("S").unwrap();
    assert_eq!(kinds_of(d.chain.sent().last().unwrap()), vec![100, 5]);
    assert!(d.chain.get(&ata).is_some());
}

/// M6 (review 23 Dec): a channel gone from the chain (its seller closed it and took the rent back)
/// is confirmed by the B3 rule and then forgotten, so it stops counting against the wallet's cap;
/// leaving a channel the chain shows closed forgets it rather than failing.
#[test]
fn a_channel_gone_from_the_chain_is_forgotten_by_the_b3_rule_and_frees_the_cap() {
    let mut d = Desk::new(svm::NETWORK_MAINNET);
    let a = d.opened("A", 10_000_000);
    d.opened("B", 10_000_000);
    d.chain.remove(&a);
    for _ in 0..3 {
        set_now(now() + 6 * 60 * 60 * 1_000);
        d.buyer.look_after();
    }
    assert_eq!(d.buyer.view("A"), None, "forgotten after three reads six hours apart");
    assert!(d.buyer.deposit("C", &d.offer(), 10_000_000).is_ok(), "its 10 USDC no longer counted");
    // Leaving one the chain shows paid out and refunded already: forgotten, not an error forever.
    let b = d.buyer.view("B").unwrap().channel;
    let b = Address::parse(&b).unwrap();
    let c = d.chain.decoded(&b).unwrap();
    d.chain.put(&b, svm::PROGRAM_ID, rent(256), super::fake_chain::channel_data(&c.seeds(), 3, 10_000_000, 0, 0, 0, 1, c.grace_period, &c.rent_payer));
    assert!(d.buyer.leave("B").unwrap_err().contains("already closed"));
    assert_eq!(d.buyer.view("B"), None);
}

/// L6 (review 23 Dec): `with_limits` replaces only the limits it is given; on mainnet none may be
/// above the beta's.
#[test]
fn with_limits_keeps_the_network_defaults_and_mainnet_caps() {
    let d = Desk::new(svm::NETWORK_MAINNET);
    let main = Limits::for_network(svm::NETWORK_MAINNET);
    let b = Desk::open(&d.chain, &d.file, svm::NETWORK_MAINNET).with_limits(Limits { max_answer_charge: Some(100_000), ..Limits::default() });
    assert_eq!(b.limits(), Limits { max_answer_charge: Some(100_000), ..main });
    let b = Desk::open(&d.chain, &d.file, svm::NETWORK_MAINNET).with_limits(Limits { max_channel_deposit: Some(20_000_000), max_price_per_mtok: Some(1), ..Limits::default() });
    assert_eq!((b.limits().max_channel_deposit, b.limits().max_price_per_mtok, b.limits().max_wallet_deposit), (Some(10_000_000), Some(1), Some(25_000_000)), "raised past the beta's: its cap");
    let dev = Desk::new(svm::NETWORK_DEVNET);
    let b = Desk::open(&dev.chain, &dev.file, svm::NETWORK_DEVNET).with_limits(Limits { max_channel_deposit: Some(20_000_000), ..Limits::default() });
    assert_eq!(b.limits(), Limits { max_channel_deposit: Some(20_000_000), ..Limits::default() }, "devnet: as given");
}

/// L5 (review 23 Dec): every write of the buyer's state file is flushed to disk before it is renamed
/// into place (and its folder after), so a power loss can't bring back an older count.
#[test]
fn the_buyers_state_file_is_flushed_before_it_is_renamed() {
    let _ = crate::paychan::testing::take_synced();
    let mut d = Desk::new(svm::NETWORK_DEVNET);
    d.opened("S", 1_000_000);
    let synced = crate::paychan::testing::take_synced();
    assert!(!synced.is_empty() && synced.iter().all(|p| p == &d.file), "{synced:?}");
    assert!(!d.file.with_extension("tmp").exists(), "no part file left");
}
