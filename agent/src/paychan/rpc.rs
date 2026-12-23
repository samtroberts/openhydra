//! Talking to a Solana node: the few JSON-RPC calls the payment-channel flow needs.
//!
//! Nothing here decides anything about money: it reads accounts and slots, and sends transactions
//! that were built and checked elsewhere. The node is whichever the user configured; a node can
//! lie about what it read, which is why a seller reads channel state from a node it trusts (its
//! own, or one it pays for), never from the buyer.

use serde_json::{json, Value};

use super::svm::{Address, Channel};
use super::tx::Transaction;

const CLOCK_SYSVAR: &str = "SysvarC1ock11111111111111111111111111111111";

/// How a request reaches the node. The agent's HTTP client implements it; tests use their own.
pub trait Post {
    fn post_json(&self, url: &str, body: &str) -> Result<String, String>;
}

impl Post for crate::http::ReqwestClient {
    fn post_json(&self, url: &str, body: &str) -> Result<String, String> {
        crate::adapter::HttpClient::post_json(self, url, body).map_err(|e| e.to_string())
    }
}

/// An account as the node returned it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Account {
    pub owner: Address,
    pub lamports: u64,
    pub data: Vec<u8>,
}

/// What a dry run of a transaction did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Simulation {
    /// Why it would fail, or None when it would succeed.
    pub error: Option<String>,
    pub logs: Vec<String>,
    pub units_consumed: u64,
}

pub struct Rpc<P: Post> {
    url: String,
    http: P,
}

fn base64_decode(text: &str) -> Result<Vec<u8>, String> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.decode(text).map_err(|_| "the node returned data that isn't base64".to_string())
}

impl<P: Post> Rpc<P> {
    pub fn new(url: impl Into<String>, http: P) -> Rpc<P> {
        Rpc { url: url.into(), http }
    }

    fn call(&self, method: &str, params: Value) -> Result<Value, String> {
        let body = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params }).to_string();
        let text = self.http.post_json(&self.url, &body).map_err(|e| format!("{method}: {e}"))?;
        let mut reply: Value = serde_json::from_str(&text).map_err(|_| format!("{method}: the node's reply isn't JSON"))?;
        if let Some(err) = reply.get("error") {
            let message = err.get("message").and_then(Value::as_str).unwrap_or("an error");
            // A failed preflight carries the program's logs: the last lines say why.
            let logs: Vec<&str> = err.pointer("/data/logs").and_then(Value::as_array).map(|l| l.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
            let tail = logs.iter().rev().take(4).rev().copied().collect::<Vec<_>>().join(" | ");
            return Err(if tail.is_empty() { format!("{method}: {message}") } else { format!("{method}: {message} [{tail}]") });
        }
        Ok(reply.get_mut("result").map(Value::take).unwrap_or(Value::Null))
    }

    /// A recent blockhash (confirmed), for a transaction's lifetime.
    pub fn latest_blockhash(&self) -> Result<[u8; 32], String> {
        let r = self.call("getLatestBlockhash", json!([{ "commitment": "confirmed" }]))?;
        let text = r.pointer("/value/blockhash").and_then(Value::as_str).ok_or("getLatestBlockhash: no blockhash")?;
        Ok(Address::parse(text).map_err(|_| "getLatestBlockhash: not a blockhash")?.0)
    }

    /// The chain's clock as programs see it: (slot, Unix seconds). The grace period of a forced
    /// close runs on this clock, not on anyone's wall clock.
    pub fn clock(&self) -> Result<(u64, i64), String> {
        let account = self.account(&Address::parse(CLOCK_SYSVAR).expect("a constant address"))?.ok_or("getAccountInfo: no clock")?;
        // slot u64, epoch_start_timestamp i64, epoch u64, leader_schedule_epoch u64, unix_timestamp i64.
        if account.data.len() < 40 {
            return Err("the clock account is too short".into());
        }
        let slot = u64::from_le_bytes(account.data[0..8].try_into().expect("8 bytes"));
        Ok((slot, i64::from_le_bytes(account.data[32..40].try_into().expect("8 bytes"))))
    }

    pub fn slot(&self) -> Result<u64, String> {
        self.call("getSlot", json!([{ "commitment": "confirmed" }]))?.as_u64().ok_or_else(|| "getSlot: no slot".into())
    }

    /// An account, or None when there is none at that address.
    pub fn account(&self, address: &Address) -> Result<Option<Account>, String> {
        let r = self.call("getAccountInfo", json!([address.to_string(), { "encoding": "base64", "commitment": "confirmed" }]))?;
        let Some(v) = r.get("value").filter(|v| !v.is_null()) else { return Ok(None) };
        let owner = Address::parse(v.get("owner").and_then(Value::as_str).unwrap_or("")).map_err(|_| "getAccountInfo: no owner")?;
        let data = base64_decode(v.pointer("/data/0").and_then(Value::as_str).ok_or("getAccountInfo: no data")?)?;
        Ok(Some(Account { owner, lamports: v.get("lamports").and_then(Value::as_u64).unwrap_or(0), data }))
    }

    /// A channel account, decoded; None when it doesn't exist. An account at that address owned
    /// by anything but the payment-channels program is an error, not a channel.
    pub fn channel(&self, id: &Address) -> Result<Option<Channel>, String> {
        let Some(account) = self.account(id)? else { return Ok(None) };
        if account.owner.to_string() != super::svm::PROGRAM_ID {
            return Err("that account isn't owned by the payment-channels program".into());
        }
        // A deleted channel is simply gone (as seen on a test chain, after `distribute` past the
        // open-slot window and after `reclaim`). The program's closed-channel marker, should an
        // account ever carry one, reads as no channel too.
        if account.data.len() < super::svm::CHANNEL_ACCOUNT_LEN || account.data[0] == super::svm::ACCOUNT_CLOSED_CHANNEL {
            return Ok(None);
        }
        Channel::decode(&account.data).map(Some)
    }

    /// How many of a token an SPL token account holds, with its mint and owner; None when the
    /// account doesn't exist.
    pub fn token_account(&self, address: &Address) -> Result<Option<(Address, Address, u64)>, String> {
        let Some(account) = self.account(address)? else { return Ok(None) };
        if account.data.len() < 72 {
            return Err("that isn't a token account".into());
        }
        let mint = Address(account.data[0..32].try_into().expect("32 bytes"));
        let owner = Address(account.data[32..64].try_into().expect("32 bytes"));
        Ok(Some((mint, owner, u64::from_le_bytes(account.data[64..72].try_into().expect("8 bytes")))))
    }

    pub fn balance(&self, address: &Address) -> Result<u64, String> {
        self.call("getBalance", json!([address.to_string(), { "commitment": "confirmed" }]))?.get("value").and_then(Value::as_u64).ok_or_else(|| "getBalance: no value".into())
    }

    /// Dry-run a transaction as it stands (signatures not checked: the seller simulates before it signs).
    pub fn simulate(&self, tx: &Transaction) -> Result<Simulation, String> {
        let r = self.call("simulateTransaction", json!([tx.to_base64(), { "encoding": "base64", "sigVerify": false, "replaceRecentBlockhash": false, "commitment": "confirmed" }]))?;
        let v = r.get("value").ok_or("simulateTransaction: no value")?;
        Ok(Simulation {
            error: v.get("err").filter(|e| !e.is_null()).map(Value::to_string),
            logs: v.get("logs").and_then(Value::as_array).map(|l| l.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default(),
            units_consumed: v.get("unitsConsumed").and_then(Value::as_u64).unwrap_or(0),
        })
    }

    /// Send a fully signed transaction. Returns its id.
    pub fn send(&self, tx: &Transaction) -> Result<String, String> {
        if !tx.fully_signed() {
            return Err("the transaction isn't fully signed".into());
        }
        let r = self.call("sendTransaction", json!([tx.to_base64(), { "encoding": "base64", "preflightCommitment": "confirmed" }]))?;
        r.as_str().map(str::to_string).ok_or_else(|| "sendTransaction: no id".into())
    }

    /// Wait until the transaction is confirmed. An error when it failed on chain or didn't confirm
    /// within `timeout`. Returns the fee it paid, in lamports, when the node says.
    pub fn confirm(&self, id: &str, timeout: std::time::Duration) -> Result<(), String> {
        let started = std::time::Instant::now();
        loop {
            let r = self.call("getSignatureStatuses", json!([[id]]))?;
            if let Some(status) = r.pointer("/value/0").filter(|s| !s.is_null()) {
                if let Some(err) = status.get("err").filter(|e| !e.is_null()) {
                    return Err(format!("the transaction failed on chain: {err}"));
                }
                if matches!(status.get("confirmationStatus").and_then(Value::as_str), Some("confirmed" | "finalized")) {
                    return Ok(());
                }
            }
            if started.elapsed() > timeout {
                return Err("the transaction wasn't confirmed in time".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(400));
        }
    }

    /// What a confirmed transaction paid and used: (fee in lamports, compute units).
    pub fn cost(&self, id: &str) -> Result<(u64, u64), String> {
        let r = self.call("getTransaction", json!([id, { "encoding": "base64", "commitment": "confirmed", "maxSupportedTransactionVersion": 0 }]))?;
        let meta = r.get("meta").ok_or("getTransaction: not found")?;
        Ok((meta.get("fee").and_then(Value::as_u64).unwrap_or(0), meta.get("computeUnitsConsumed").and_then(Value::as_u64).unwrap_or(0)))
    }

    /// Ask a test node for free SOL. Only test nodes answer this.
    pub fn airdrop(&self, to: &Address, lamports: u64) -> Result<String, String> {
        self.call("requestAirdrop", json!([to.to_string(), lamports]))?.as_str().map(str::to_string).ok_or_else(|| "requestAirdrop: no id".into())
    }

    /// The rent deposit an account of `len` bytes needs.
    pub fn rent_for(&self, len: usize) -> Result<u64, String> {
        self.call("getMinimumBalanceForRentExemption", json!([len]))?.as_u64().ok_or_else(|| "getMinimumBalanceForRentExemption: no value".into())
    }

    /// The rent a channel's open locks on this node's chain: that of the accounts it creates
    /// ([`super::svm::OPEN_ACCOUNT_LENS`]), read now.
    pub fn open_rent(&self) -> Result<u64, String> {
        super::svm::OPEN_ACCOUNT_LENS.iter().try_fold(0u64, |sum, len| Ok(sum.saturating_add(self.rent_for(*len)?)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// A node that answers each call from a script and records what it was asked.
    struct Scripted {
        replies: Mutex<Vec<Value>>,
        asked: Mutex<Vec<Value>>,
    }
    impl Post for &Scripted {
        fn post_json(&self, _: &str, body: &str) -> Result<String, String> {
            self.asked.lock().unwrap().push(serde_json::from_str(body).unwrap());
            let mut r = self.replies.lock().unwrap();
            if r.is_empty() {
                return Err("connection refused".into());
            }
            Ok(r.remove(0).to_string())
        }
    }
    fn node(replies: Vec<Value>) -> Scripted {
        Scripted { replies: Mutex::new(replies), asked: Mutex::new(Vec::new()) }
    }

    #[test]
    fn accounts_and_channels_are_read_as_the_node_returns_them() {
        use base64::Engine;
        let b64 = |d: &[u8]| base64::engine::general_purpose::STANDARD.encode(d);
        let mut channel = vec![0u8; 256];
        channel[0] = super::super::svm::ACCOUNT_CHANNEL;
        channel[12..20].copy_from_slice(&100_000u64.to_le_bytes());
        let mut closed = channel.clone();
        closed[0] = super::super::svm::ACCOUNT_CLOSED_CHANNEL;
        let mut token = vec![0u8; 165];
        token[0..32].copy_from_slice(&[4u8; 32]);
        token[32..64].copy_from_slice(&[5u8; 32]);
        token[64..72].copy_from_slice(&777u64.to_le_bytes());
        let id = Address([9; 32]);
        let account = |owner: &str, data: &[u8]| json!({ "result": { "value": { "owner": owner, "lamports": 2_000_000, "data": [b64(data), "base64"] } } });
        let n = node(vec![
            account(super::super::svm::PROGRAM_ID, &channel),
            json!({ "result": { "value": null } }),
            account(super::super::svm::TOKEN_PROGRAM, &channel),
            account(super::super::svm::PROGRAM_ID, &[super::super::svm::ACCOUNT_CLOSED_CHANNEL]),
            account(super::super::svm::PROGRAM_ID, &closed),
            account(super::super::svm::TOKEN_PROGRAM, &token),
            json!({ "result": { "value": { "blockhash": Address([3; 32]).to_string(), "lastValidBlockHeight": 5 } } }),
            json!({ "result": 341_000_000u64 }),
            json!({ "error": { "code": -32002, "message": "Transaction simulation failed", "data": { "logs": ["a", "b", "Program log: custom program error: 0x1771"] } } }),
        ]);
        let rpc = Rpc::new("http://node", &n);
        assert_eq!(rpc.channel(&id).unwrap().unwrap().deposit, 100_000);
        assert_eq!(rpc.channel(&id).unwrap(), None, "no account");
        assert!(rpc.channel(&id).unwrap_err().contains("isn't owned by"), "an account of another program at that address is not a channel");
        assert_eq!(rpc.channel(&id).unwrap(), None, "a closed channel's marker");
        assert_eq!(rpc.channel(&id).unwrap(), None, "a closed channel's marker, full length");
        assert_eq!(rpc.token_account(&id).unwrap(), Some((Address([4; 32]), Address([5; 32]), 777)));
        assert_eq!(rpc.latest_blockhash().unwrap(), [3; 32]);
        assert_eq!(rpc.slot().unwrap(), 341_000_000);
        // A node's error is passed on with the end of the program's log, which says why.
        let err = rpc.slot().unwrap_err();
        assert!(err.contains("Transaction simulation failed") && err.contains("0x1771"), "{err}");
        // The node gone: an error, not a panic.
        assert!(rpc.slot().unwrap_err().contains("connection refused"));
        let asked = n.asked.lock().unwrap();
        assert_eq!(asked[0]["method"], "getAccountInfo");
        assert_eq!(asked[0]["params"][0], id.to_string());
        assert_eq!(asked[0]["params"][1]["commitment"], "confirmed", "a fresh open must be visible");
    }

    #[test]
    fn the_clock_is_read_from_the_clock_sysvar() {
        use base64::Engine;
        // The Clock sysvar's layout: slot, epoch_start_timestamp, epoch, leader_schedule_epoch, unix_timestamp.
        let mut clock = Vec::new();
        for v in [5_000u64, 1_796_000_000, 11, 12, 1_796_593_341] {
            clock.extend_from_slice(&v.to_le_bytes());
        }
        let n = node(vec![json!({ "result": { "value": { "owner": "Sysvar1111111111111111111111111111111111111", "lamports": 1, "data": [base64::engine::general_purpose::STANDARD.encode(&clock), "base64"] } } })]);
        let rpc = Rpc::new("http://node", &n);
        assert_eq!(rpc.clock().unwrap(), (5_000, 1_796_593_341));
        assert_eq!(n.asked.lock().unwrap()[0]["params"][0], CLOCK_SYSVAR);
    }

    /// U5: an open's rent is that of the two accounts it creates, read from the chain; the figure to
    /// fall back on is what devnet and mainnet charged for them on 23 Dec (the 7 Dec test chain's
    /// 0.0047 SOL was an older rate).
    #[test]
    fn an_opens_rent_is_read_for_the_accounts_it_creates() {
        use super::super::svm::{OPEN_ACCOUNT_LENS, OPEN_RENT_FALLBACK_LAMPORTS};
        let n = node(vec![json!({ "result": 988_800u64 }), json!({ "result": 754_475u64 })]);
        let rpc = Rpc::new("http://node", &n);
        assert_eq!(rpc.open_rent().unwrap(), 1_743_275);
        let asked = n.asked.lock().unwrap();
        assert_eq!((asked[0]["method"].as_str(), asked[0]["params"][0].as_u64(), asked[1]["params"][0].as_u64()), (Some("getMinimumBalanceForRentExemption"), Some(256), Some(165)));
        drop(asked);
        // The node gone: an error (the caller falls back), never a made-up figure.
        assert!(rpc.open_rent().is_err());
        // The fallback is today's rate: 2,575 lamports a byte, with 128 bytes of account overhead.
        assert_eq!(OPEN_ACCOUNT_LENS.iter().map(|l| (*l as u64 + 128) * 2_575).sum::<u64>(), OPEN_RENT_FALLBACK_LAMPORTS);
        assert!((OPEN_RENT_FALLBACK_LAMPORTS as f64 / 1e9 - 0.0017).abs() < 0.0001, "about 0.0017 SOL");
    }

    #[test]
    fn an_unsigned_transaction_is_never_sent() {
        let n = node(vec![]);
        let rpc = Rpc::new("http://node", &n);
        let message = super::super::tx::Message::compile(&Address([1; 32]), &[], [0; 32]).unwrap();
        assert!(rpc.send(&Transaction::unsigned(message)).unwrap_err().contains("fully signed"));
        assert!(n.asked.lock().unwrap().is_empty(), "the node was not asked");
    }
}
