//! Tests only: a pretend Solana node holding a few accounts, enough for the buyer's desk to run its
//! whole life against: reads (accounts, slot, clock, balance, rent), and sends whose effect on the
//! channel and token accounts it applies the way the program would (request_close, seal,
//! withdraw_payer, distribute, the associated-token create). Rent is 2,575 lamports a byte with the
//! 128-byte overhead, as mainnet's on 23 Dec 2026. Served in-process ([`Post`]) or over HTTP
//! ([`FakeChain::serve_http`]) for desks built on the real HTTP client.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use base64::Engine;
use serde_json::{json, Value};

use crate::paychan::rpc::Post;
use crate::paychan::svm::{self, Address, ChannelSeeds};
use crate::paychan::tx::Transaction;

pub(crate) const RENT_PER_BYTE: u64 = 2_575;
pub(crate) const FEE_PER_SIGNATURE: u64 = 5_000;
const CLOCK: &str = "SysvarC1ock11111111111111111111111111111111";

#[derive(Clone, Debug)]
pub(crate) struct Acct {
    pub owner: String,
    pub lamports: u64,
    pub data: Vec<u8>,
}

#[derive(Default)]
pub(crate) struct State {
    pub accounts: HashMap<String, Acct>,
    pub slot: u64,
    pub unix: i64,
    /// Transactions sent, as decoded.
    pub sent: Vec<Transaction>,
    /// Methods called, in order.
    pub calls: Vec<String>,
    /// Methods that fail (as a node that is down for them would).
    pub failing: Vec<String>,
    /// Account addresses `getAccountInfo` answers null for (a node on another network, say).
    pub hidden: Vec<String>,
    /// When set, a send fails on chain with this error.
    pub fail_sends: Option<String>,
    /// What `getGenesisHash` answers.
    pub genesis: String,
    /// Sends whose dry run fails when they hold an instruction of this program and first data byte.
    pub refuse_in_dry_run: Option<(String, u8)>,
    /// Review 8 (R8-3): a node catching up. The next `behind` calls are answered from before: block
    /// height and slot `behind_height`, and no account at the addresses in `behind_hidden`.
    pub behind: u32,
    pub behind_height: u64,
    pub behind_hidden: Vec<String>,
}

#[derive(Default)]
pub(crate) struct FakeChain(pub Mutex<State>);

pub(crate) fn rent(len: usize) -> u64 {
    (len as u64 + 128) * RENT_PER_BYTE
}

/// A channel account's bytes, in the program's layout (`svm::Channel::decode`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn channel_data(seeds: &ChannelSeeds, status: u8, deposit: u64, settled: u64, watermark: u64, closure_started_at: i64, payer_withdrawn_at: i64, grace: u32, rent_payer: &Address) -> Vec<u8> {
    let mut d = vec![0u8; svm::CHANNEL_ACCOUNT_LEN];
    d[0] = svm::ACCOUNT_CHANNEL;
    d[3] = status;
    d[4..12].copy_from_slice(&seeds.salt.to_le_bytes());
    d[12..20].copy_from_slice(&deposit.to_le_bytes());
    d[20..28].copy_from_slice(&settled.to_le_bytes());
    d[28..36].copy_from_slice(&watermark.to_le_bytes());
    d[36..44].copy_from_slice(&closure_started_at.to_le_bytes());
    d[44..52].copy_from_slice(&payer_withdrawn_at.to_le_bytes());
    d[52..56].copy_from_slice(&grace.to_le_bytes());
    d[88..120].copy_from_slice(&seeds.payer.0);
    d[120..152].copy_from_slice(&seeds.fee_payer.0);
    d[152..184].copy_from_slice(&seeds.payer_authorizer.0);
    d[184..216].copy_from_slice(&seeds.mint.0);
    d[216..248].copy_from_slice(&rent_payer.0);
    d[248..256].copy_from_slice(&seeds.open_slot.to_le_bytes());
    d
}

pub(crate) fn token_data(mint: &Address, owner: &Address, amount: u64) -> Vec<u8> {
    let mut d = vec![0u8; svm::TOKEN_ACCOUNT_LEN];
    d[0..32].copy_from_slice(&mint.0);
    d[32..64].copy_from_slice(&owner.0);
    d[64..72].copy_from_slice(&amount.to_le_bytes());
    d[108] = 1; // initialized
    d
}

fn amount_of(data: &[u8]) -> u64 {
    u64::from_le_bytes(data[64..72].try_into().unwrap())
}

impl FakeChain {
    pub(crate) fn new(slot: u64, unix: i64) -> Arc<FakeChain> {
        let chain = Arc::new(FakeChain::default());
        {
            let mut s = chain.0.lock().unwrap();
            s.slot = slot;
            s.unix = unix;
            // Mainnet's genesis hash (a desk on devnet sets its own: `set_network`).
            s.genesis = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuqCCNmL7dW".into();
        }
        chain
    }

    /// This node is on `network` (its genesis hash starts with the network id's).
    pub(crate) fn set_network(&self, network: &str) {
        let prefix = network.strip_prefix("solana:").unwrap_or(network);
        self.0.lock().unwrap().genesis = format!("{prefix}XXXXXXXXXXXX");
    }
    pub(crate) fn put(&self, address: &Address, owner: &str, lamports: u64, data: Vec<u8>) {
        self.0.lock().unwrap().accounts.insert(address.to_string(), Acct { owner: owner.into(), lamports, data });
    }
    pub(crate) fn remove(&self, address: &Address) {
        self.0.lock().unwrap().accounts.remove(&address.to_string());
    }
    pub(crate) fn get(&self, address: &Address) -> Option<Acct> {
        self.0.lock().unwrap().accounts.get(&address.to_string()).cloned()
    }
    pub(crate) fn lamports(&self, address: &Address) -> u64 {
        self.get(address).map_or(0, |a| a.lamports)
    }
    /// A system account (a wallet) holding `lamports`.
    pub(crate) fn fund(&self, address: &Address, lamports: u64) {
        self.put(address, crate::paychan::program::SYSTEM_PROGRAM, lamports, Vec::new());
    }
    /// A token account at `owner`'s associated address for `mint`.
    pub(crate) fn tokens_to(&self, owner: &Address, mint: &Address, amount: u64) {
        let ata = svm::associated_token_account(owner, mint, &Address::parse(svm::TOKEN_PROGRAM).unwrap());
        self.put(&ata, svm::TOKEN_PROGRAM, rent(svm::TOKEN_ACCOUNT_LEN), token_data(mint, owner, amount));
    }
    pub(crate) fn tokens_of(&self, owner: &Address, mint: &Address) -> Option<u64> {
        let ata = svm::associated_token_account(owner, mint, &Address::parse(svm::TOKEN_PROGRAM).unwrap());
        self.get(&ata).map(|a| amount_of(&a.data))
    }
    /// The pretend mainnet program (`pin::testing::fake_program`), which `pin::testing::fake_pin`
    /// passes: for desks that deposit on "mainnet" here.
    pub(crate) fn put_fake_program(&self) {
        for (address, owner, data) in crate::paychan::pin::testing::fake_program() {
            self.put(&address, &owner.to_string(), 1_000_000, data);
        }
    }
    /// A mint account for `mint` (so a desk sees its network's token on this node).
    pub(crate) fn mint(&self, mint: &Address) {
        self.put(mint, svm::TOKEN_PROGRAM, rent(82), vec![0u8; 82]);
    }
    /// A channel account for `seeds`, with its escrow holding what is unpaid.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn channel(&self, seeds: &ChannelSeeds, status: u8, deposit: u64, settled: u64, watermark: u64, closure_started_at: i64, grace: u32, rent_payer: &Address) -> Address {
        let id = svm::channel_id(seeds);
        self.put(&id, svm::PROGRAM_ID, rent(svm::CHANNEL_ACCOUNT_LEN), channel_data(seeds, status, deposit, settled, watermark, closure_started_at, 0, grace, rent_payer));
        self.tokens_to(&id, &seeds.mint, deposit - watermark);
        id
    }
    /// The seller lands `pending` (the buyer's signed open or top-up): the channel account and its
    /// escrow, and the tokens out of the buyer's account.
    pub(crate) fn land(&self, pending: &crate::paychan::buyer::PendingDeposit) -> Address {
        self.land_payload(&pending.payload)
    }
    /// [`Self::land`], from the deposit as the seller is sent it.
    pub(crate) fn land_payload(&self, payload: &crate::paychan::wire::PaymentPayload) -> Address {
        use crate::paychan::wire::Payload;
        let Payload::Deposit { channel_config, deposit, .. } = &payload.payload else { panic!("a deposit") };
        let terms = payload.accepted.check().unwrap();
        let seeds = channel_config.check(&terms).unwrap().seeds;
        let amount: u64 = deposit.amount.parse().unwrap();
        let id = svm::channel_id(&seeds);
        let held = self.tokens_of(&seeds.payer, &seeds.mint).unwrap();
        self.tokens_to(&seeds.payer, &seeds.mint, held - amount);
        match self.decoded(&id) {
            None => {
                self.channel(&seeds, 0, amount, 0, 0, 0, terms.withdraw_delay, &terms.fee_payer);
            }
            Some(c) => {
                self.put(&id, svm::PROGRAM_ID, rent(256), channel_data(&seeds, 0, c.deposit + amount, c.settled, c.payout_watermark, 0, 0, c.grace_period, &c.rent_payer));
                self.tokens_to(&id, &seeds.mint, c.deposit + amount - c.payout_watermark);
            }
        }
        id
    }
    pub(crate) fn decoded(&self, id: &Address) -> Option<svm::Channel> {
        self.get(id).map(|a| svm::Channel::decode(&a.data).unwrap())
    }
    pub(crate) fn advance(&self, slots: u64, secs: i64) {
        let mut s = self.0.lock().unwrap();
        s.slot += slots;
        s.unix += secs;
    }
    pub(crate) fn sent(&self) -> Vec<Transaction> {
        self.0.lock().unwrap().sent.clone()
    }

    fn reply(&self, body: &str) -> Result<String, String> {
        let req: Value = serde_json::from_str(body).map_err(|e| e.to_string())?;
        let method = req["method"].as_str().unwrap_or("").to_string();
        let params = &req["params"];
        let mut s = self.0.lock().unwrap();
        s.calls.push(method.clone());
        if s.failing.contains(&method) {
            return Err("connection refused".into());
        }
        let lagging = s.behind > 0;
        if lagging {
            s.behind -= 1;
        }
        let b64 = |d: &[u8]| base64::engine::general_purpose::STANDARD.encode(d);
        let result = match method.as_str() {
            "getAccountInfo" => {
                let address = params[0].as_str().unwrap_or("").to_string();
                if address == CLOCK {
                    let mut d = vec![0u8; 40];
                    d[0..8].copy_from_slice(&s.slot.to_le_bytes());
                    d[32..40].copy_from_slice(&s.unix.to_le_bytes());
                    json!({ "value": { "owner": "Sysvar1111111111111111111111111111111111111", "lamports": 1, "data": [b64(&d), "base64"] } })
                } else if s.hidden.contains(&address) || (lagging && s.behind_hidden.contains(&address)) {
                    json!({ "value": null })
                } else {
                    match s.accounts.get(&address) {
                        Some(a) => json!({ "value": { "owner": a.owner, "lamports": a.lamports, "data": [b64(&a.data), "base64"] } }),
                        None => json!({ "value": null }),
                    }
                }
            }
            "getSlot" | "getBlockHeight" if lagging => json!(s.behind_height),
            "getSlot" => json!(s.slot),
            "getGenesisHash" => json!(s.genesis),
            // Block heights run with slots here.
            "getBlockHeight" => json!(s.slot),
            "isBlockhashValid" => json!({ "value": true }),
            "getRecentPrioritizationFees" => json!([]),
            "getLatestBlockhash" => json!({ "value": { "blockhash": Address([7u8; 32]).to_string(), "lastValidBlockHeight": s.slot + 150 } }),
            "getBalance" => json!({ "value": s.accounts.get(params[0].as_str().unwrap_or("")).map_or(0, |a| a.lamports) }),
            "getMinimumBalanceForRentExemption" => json!(rent(params[0].as_u64().unwrap_or(0) as usize)),
            "simulateTransaction" => {
                let tx = Transaction::from_base64(params[0].as_str().unwrap_or("")).map_err(|e| e.to_string())?;
                let refused = s.refuse_in_dry_run.as_ref().is_some_and(|(program, byte)| {
                    (0..tx.message.instructions.len()).map(|i| tx.message.instruction(i)).any(|ix| ix.program.to_string() == *program && ix.data.first() == Some(byte))
                });
                if refused {
                    json!({ "value": { "err": { "InstructionError": [3, { "Custom": 2402 }] }, "logs": ["refused"], "unitsConsumed": 1_000 } })
                } else {
                    json!({ "value": { "err": null, "logs": [], "unitsConsumed": 1_000 } })
                }
            }
            "getSignatureStatuses" => json!({ "value": [{ "err": null, "confirmationStatus": "confirmed" }] }),
            "getTransaction" => json!({ "meta": { "fee": FEE_PER_SIGNATURE, "computeUnitsConsumed": 1_000 } }),
            "sendTransaction" => {
                let tx = Transaction::from_base64(params[0].as_str().unwrap_or("")).map_err(|e| e.to_string())?;
                if let Some(e) = s.fail_sends.clone() {
                    return Ok(json!({ "jsonrpc": "2.0", "id": 1, "error": { "message": e } }).to_string());
                }
                apply(&mut s, &tx);
                let id = bs58::encode(tx.signatures.first().copied().unwrap_or([0u8; 64])).into_string();
                s.sent.push(tx);
                json!(id)
            }
            other => return Err(format!("the fake chain doesn't know {other}")),
        };
        Ok(json!({ "jsonrpc": "2.0", "id": 1, "result": result }).to_string())
    }

    /// Serve this chain as JSON-RPC over HTTP on a loopback port, for a desk on the real HTTP
    /// client. Returns the URL. The server thread lives as long as the test process.
    pub(crate) fn serve_http(self: &Arc<Self>) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let chain = Arc::clone(self);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let body = loop {
                    let Ok(n) = stream.read(&mut chunk) else { break None };
                    if n == 0 {
                        break None;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    let text = String::from_utf8_lossy(&buf).to_string();
                    if let Some(end) = text.find("\r\n\r\n") {
                        let len = text[..end].lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap_or(0))).unwrap_or(0);
                        if buf.len() >= end + 4 + len {
                            break Some(String::from_utf8_lossy(&buf[end + 4..end + 4 + len]).to_string());
                        }
                    }
                };
                let Some(body) = body else { continue };
                let (status, text) = match chain.reply(&body) {
                    Ok(t) => ("200 OK", t),
                    Err(e) => ("503 Service Unavailable", json!({ "error": e }).to_string()),
                };
                let _ = stream.write_all(format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}", text.len()).as_bytes());
            }
        });
        url
    }
}

impl Post for &FakeChain {
    fn post_json(&self, _url: &str, body: &str) -> Result<String, String> {
        self.reply(body)
    }
}
impl Post for Arc<FakeChain> {
    fn post_json(&self, _url: &str, body: &str) -> Result<String, String> {
        self.reply(body)
    }
}

/// What a sent transaction does to the accounts, for the instructions the buyer sends.
fn apply(s: &mut State, tx: &Transaction) {
    let payer = tx.message.fee_payer().to_string();
    if let Some(a) = s.accounts.get_mut(&payer) {
        a.lamports = a.lamports.saturating_sub(FEE_PER_SIGNATURE * tx.signatures.len() as u64);
    }
    let now = s.unix;
    for i in 0..tx.message.instructions.len() {
        let ix = tx.message.instruction(i);
        let key = |n: usize| ix.accounts.get(n).map(|m| m.key.to_string()).unwrap_or_default();
        if ix.program.to_string() == svm::ASSOCIATED_TOKEN_PROGRAM {
            // CreateIdempotent: funder, the account, owner, mint.
            let (funder, ata) = (key(0), key(1));
            if !s.accounts.contains_key(&ata) {
                let (owner, mint) = (Address::parse(&key(2)).unwrap(), Address::parse(&key(3)).unwrap());
                if let Some(f) = s.accounts.get_mut(&funder) {
                    f.lamports -= rent(svm::TOKEN_ACCOUNT_LEN);
                }
                s.accounts.insert(ata, Acct { owner: svm::TOKEN_PROGRAM.into(), lamports: rent(svm::TOKEN_ACCOUNT_LEN), data: token_data(&mint, &owner, 0) });
            }
            continue;
        }
        if ix.program.to_string() != svm::PROGRAM_ID {
            continue;
        }
        let edit = |s: &mut State, at: &str, f: &mut dyn FnMut(&mut Vec<u8>)| {
            if let Some(a) = s.accounts.get_mut(at) {
                f(&mut a.data);
            }
        };
        match ix.data.first().copied() {
            // request_close: payer, channel.
            Some(5) => edit(s, &key(1), &mut |d| {
                d[3] = 2;
                d[36..44].copy_from_slice(&now.to_le_bytes());
            }),
            // seal: channel.
            Some(6) => edit(s, &key(0), &mut |d| d[3] = 1),
            // withdraw_payer: payer, channel, escrow, payer's account.
            Some(8) => {
                let (channel, escrow, to) = (key(1), key(2), key(3));
                let Some(ch) = s.accounts.get(&channel).map(|a| svm::Channel::decode(&a.data).unwrap()) else { continue };
                let refund = ch.deposit - ch.settled;
                edit(s, &channel, &mut |d| d[44..52].copy_from_slice(&now.to_le_bytes()));
                edit(s, &escrow, &mut |d| {
                    let left = amount_of(d) - refund;
                    d[64..72].copy_from_slice(&left.to_le_bytes());
                });
                edit(s, &to, &mut |d| {
                    let more = amount_of(d) + refund;
                    d[64..72].copy_from_slice(&more.to_le_bytes());
                });
            }
            // distribute: …, the channel's account is at 0 or 1 depending on the layout: find it.
            Some(7) => {
                let Some(channel) = ix.accounts.iter().map(|m| m.key.to_string()).find(|k| s.accounts.get(k).is_some_and(|a| a.owner == svm::PROGRAM_ID)) else { continue };
                edit(s, &channel, &mut |d| d[3] = 3);
                let ch = svm::Channel::decode(&s.accounts[&channel].data).unwrap();
                let escrow = svm::associated_token_account(&Address::parse(&channel).unwrap(), &ch.mint, &Address::parse(svm::TOKEN_PROGRAM).unwrap()).to_string();
                s.accounts.remove(&escrow);
            }
            _ => {}
        }
    }
}
