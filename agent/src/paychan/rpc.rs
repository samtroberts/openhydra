//! Talking to a Solana node: the few JSON-RPC calls the payment-channel flow needs.
//!
//! Nothing here decides anything about money: it reads accounts and slots, and sends transactions
//! that were built and checked elsewhere. The node is whichever the user configured; a node can
//! lie about what it read, which is why a seller reads channel state from a node it trusts (its
//! own, or one it pays for), never from the buyer.
//!
//! Three things guard the calls themselves:
//! - **Failover (G3).** An [`Rpc`] holds a list of endpoints, tried in turn when one can't be
//!   reached or answers with an HTTP error; the one that answered last is asked first next time.
//!   An endpoint's own JSON-RPC error (a refused transaction, say) is its answer, not a failure.
//! - **The network (G1).** Once [`Rpc::pin_network`] names the network, every endpoint must report
//!   that network's genesis hash before it is used; one on another network is never asked again.
//! - **Landing a transaction (G2).** [`Rpc::send_until_landed`] resends the same signed transaction
//!   until it is confirmed, fails on chain, or its blockhash expires, and says which
//!   ([`Landing`]); [`Rpc::submit`] builds, prices (a priority fee under a ceiling) and limits a
//!   transaction this node pays for, and builds it again when its blockhash expired.
//!
//! Endpoint addresses can carry a paid key (in the path or the query), so they are never written
//! out whole: logs and errors show the scheme and host only ([`shown_url`]).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use ed25519_dalek::SigningKey;
use serde_json::{json, Value};

use super::svm::{self, Address, Channel};
use super::tx::{Instruction, Message, Transaction};

const CLOCK_SYSVAR: &str = "SysvarC1ock11111111111111111111111111111111";
/// What one signature costs, in lamports (the base fee).
pub const LAMPORTS_PER_SIGNATURE: u64 = 5_000;
/// The public mainnet endpoint: rate-limited, shared, and not for a service ([`is_public_mainnet`]).
pub const PUBLIC_MAINNET_HOST: &str = "api.mainnet-beta.solana.com";
/// The compute limit a transaction is dry-run with before its real limit is set: the most this
/// code's own transactions may use (L7, [`super::program::OWN_MAX_COMPUTE_UNITS`]; it was the
/// runtime's most, 1,400,000).
const SIMULATION_UNITS: u32 = super::program::OWN_MAX_COMPUTE_UNITS;
/// How many times [`Rpc::submit`] builds a transaction again after its blockhash expired.
const SUBMIT_ATTEMPTS: usize = 3;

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

/// A recent blockhash and the last block height at which a transaction made with it can land.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Blockhash {
    pub hash: [u8; 32],
    pub last_valid_block_height: u64,
}

/// How a sent transaction ended ([`Rpc::send_until_landed`]). Only `Confirmed` moved anything.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Landing {
    /// Confirmed on chain, without error.
    Confirmed,
    /// It landed and failed: its fee was paid, nothing else happened. Don't send it again.
    FailedOnChain(String),
    /// Its blockhash expired (and that is final) before it landed: it never will. Build it again
    /// with a fresh blockhash; the old one can't land after this.
    Expired,
    /// The node refused it before sending (its dry run failed, or it isn't fully signed): it is
    /// not on chain.
    Refused(String),
    /// The chain couldn't be asked long enough to tell. It may or may not land: read the chain
    /// (the account it changes) before doing anything again.
    Unknown(String),
}

/// How [`Rpc::send_until_landed`] paces itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pace {
    /// How often it asks whether the transaction landed.
    pub poll: Duration,
    /// How often it sends the same transaction again while its blockhash is still valid.
    pub resend: Duration,
    /// How long the chain may go unanswered before the outcome is [`Landing::Unknown`].
    pub give_up: Duration,
    /// The longest it waits in all (a node that never says "expired"): then [`Landing::Unknown`].
    pub longest: Duration,
}

impl Default for Pace {
    fn default() -> Pace {
        Pace { poll: Duration::from_millis(500), resend: Duration::from_secs(2), give_up: Duration::from_secs(120), longest: Duration::from_secs(300) }
    }
}

/// A token account's fitness to be paid into ([`Rpc::token_account_health`]). The program sends a
/// payment due to an account that isn't [`TokenAccountHealth::Usable`] to its treasury, for good
/// (Cantina 3.1.4), so nothing is paid to one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenAccountHealth {
    Usable,
    /// No account there (never made, or closed).
    Missing,
    /// Frozen by the mint's freeze authority.
    Frozen,
    /// Something else is there: not initialized, another owner or mint, another program's
    /// account, or a token account with extensions.
    NotUsable,
}

/// Where an endpoint stands with the pinned network.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Check {
    Unchecked,
    Good,
    /// On another network: never used. The message says which.
    Wrong(String),
}

struct Pin {
    network: String,
    /// Genesis hashes (or the network id's 32-character prefix of one) this network is.
    accepted: Vec<String>,
    checks: Vec<Check>,
}

struct Endpoint {
    url: String,
    shown: String,
}

/// A call's failure: the node's own answer, or the node not reached.
enum CallError {
    /// The node answered with a JSON-RPC error: final, the same on any node.
    Reply(String),
    /// Not reached, an HTTP error, or not JSON: another endpoint may do.
    Transport(String),
}

impl CallError {
    fn text(self) -> String {
        match self {
            CallError::Reply(e) | CallError::Transport(e) => e,
        }
    }
}

pub struct Rpc<P: Post> {
    endpoints: Vec<Endpoint>,
    http: P,
    /// The endpoint asked first: the one that answered last.
    current: AtomicUsize,
    pin: Mutex<Option<Pin>>,
    pace: Pace,
}

fn base64_decode(text: &str) -> Result<Vec<u8>, String> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.decode(text).map_err(|_| "the node returned data that isn't base64".to_string())
}

/// Whether an endpoint `url` is on this machine: its host, as a WHATWG URL parser reads it (the
/// one the HTTP client sends to), is `localhost` or a loopback address. `http://localhost.example.com`
/// and `http://127.0.0.1.example.com` aren't (N11, review 24 Dec); nor is
/// `http://evil.com\@localhost/`, whose host is `evil.com` (R6, review 24 Dec, third: a backslash
/// ends the host as a slash does). Anything that doesn't parse isn't.
pub fn is_on_this_machine(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url.trim()) else { return false };
    // An IPv6 host comes in brackets; a name comes lower-cased.
    let Some(host) = parsed.host_str() else { return false };
    let host = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(host);
    host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|a| a.is_loopback())
}

/// Whether an endpoint `url` may be used for payment channels: https, or plain http on this machine
/// ([`is_on_this_machine`]), by its parsed scheme.
pub fn is_https_or_local(url: &str) -> bool {
    match reqwest::Url::parse(url.trim()) {
        Ok(u) => u.scheme() == "https" || (u.scheme() == "http" && is_on_this_machine(url)),
        Err(_) => false,
    }
}

/// An endpoint address as it may be written in a log or an error: its scheme and host, never its
/// path, query or user (where providers put keys).
pub fn shown_url(url: &str) -> String {
    let (scheme, rest) = url.split_once("://").unwrap_or(("", url));
    let host_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let host = &rest[..host_end];
    let host = host.rsplit_once('@').map_or(host, |(_, h)| h);
    let more = if rest.len() > host_end && &rest[host_end..] != "/" { "/…" } else { "" };
    if scheme.is_empty() {
        format!("{host}{more}")
    } else {
        format!("{scheme}://{host}{more}")
    }
}

fn host_of(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let host = &rest[..rest.find(['/', '?', '#']).unwrap_or(rest.len())];
    host.rsplit_once('@').map_or(host, |(_, h)| h)
}

/// Whether `url` is the public mainnet endpoint, which is rate-limited and shared: fine to try
/// things, not to run a service on (G3).
pub fn is_public_mainnet(url: &str) -> bool {
    host_of(url.trim()).split(':').next().is_some_and(|h| h.eq_ignore_ascii_case(PUBLIC_MAINNET_HOST))
}

/// The endpoints written in one setting: a comma- or space-separated list, in the order tried.
pub fn endpoint_list(text: &str) -> Vec<String> {
    text.split([',', ' ', '\n', '\t']).map(str::trim).filter(|u| !u.is_empty()).map(str::to_string).collect()
}

/// A text with `url` written out (as an HTTP error names it) shown as [`shown_url`] instead.
fn scrub(text: &str, url: &str, shown: &str) -> String {
    let host = host_of(url);
    if host.is_empty() {
        return text.to_string();
    }
    text.split(' ')
        .map(|word| {
            if word.contains(host) {
                let lead: String = word.chars().take_while(|c| matches!(c, '(' | '"' | '\'' | '<' | '[')).collect();
                let tail: String = word.chars().rev().take_while(|c| matches!(c, ')' | '"' | '\'' | '>' | ']' | ',' | ':')).collect::<Vec<_>>().into_iter().rev().collect();
                format!("{lead}{shown}{tail}")
            } else {
                word.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// The most a transaction may cost this node in fees beyond the base fee, at `ceiling`
/// micro-lamports a compute unit for `compute_units`, plus the base fee of one signature: for
/// showing what leaving or closing needs ([`fee_allowance`]).
pub fn fee_allowance(transactions: u64, compute_units: u32, ceiling_micro_lamports: u64) -> u64 {
    let priority = (u128::from(compute_units) * u128::from(ceiling_micro_lamports)).div_ceil(1_000_000);
    transactions.saturating_mul(LAMPORTS_PER_SIGNATURE.saturating_add(u64::try_from(priority).unwrap_or(u64::MAX)))
}

/// The compute limit to set for a transaction that used `units` in its dry run: a fifth more and
/// a little, as a dry run can differ from the landing by a few hundred units; never above
/// [`super::program::OWN_MAX_COMPUTE_UNITS`] (L7).
pub fn compute_limit_for(units: u64) -> u32 {
    let want = units.saturating_add(units / 5).saturating_add(2_000).max(5_000);
    u32::try_from(want.min(u64::from(SIMULATION_UNITS))).unwrap_or(SIMULATION_UNITS)
}

impl<P: Post> Rpc<P> {
    /// A client for the endpoints in `urls` (one address, or a comma-separated list tried in
    /// turn: [`endpoint_list`]). Not pinned to a network: see [`Self::pin_network`].
    pub fn new(urls: impl Into<String>, http: P) -> Rpc<P> {
        let text = urls.into();
        let mut list = endpoint_list(&text);
        if list.is_empty() {
            list.push(text);
        }
        Rpc::with_endpoints(list, http)
    }

    /// A client for these endpoints, tried in this order.
    pub fn with_endpoints(urls: Vec<String>, http: P) -> Rpc<P> {
        let endpoints = urls.into_iter().map(|url| Endpoint { shown: shown_url(&url), url }).collect();
        Rpc { endpoints, http, current: AtomicUsize::new(0), pin: Mutex::new(None), pace: Pace::default() }
    }

    /// The same client, landing transactions at another pace.
    pub fn with_pace(mut self, pace: Pace) -> Rpc<P> {
        self.pace = pace;
        self
    }

    /// The endpoints, as they may be shown ([`shown_url`]).
    pub fn shown_endpoints(&self) -> Vec<String> {
        self.endpoints.iter().map(|e| e.shown.clone()).collect()
    }

    /// The endpoint addresses as configured (with any key in them): for passing on, never for showing.
    pub fn endpoint_urls(&self) -> Vec<String> {
        self.endpoints.iter().map(|e| e.url.clone()).collect()
    }

    fn pin_lock(&self) -> std::sync::MutexGuard<'_, Option<Pin>> {
        self.pin.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// From now on use only endpoints on `network` (a CAIP-2 id): each must report that network's
    /// genesis hash (`getGenesisHash`) before it is asked anything else (G1). Every endpoint is
    /// asked now; one on another network is an error naming both. One that can't be reached now is
    /// asked before its first use.
    pub fn pin_network(&self, network: &str) -> Result<(), String> {
        let Some(prefix) = network.strip_prefix("solana:").filter(|p| p.len() == 32) else {
            return Err(format!("{network} isn't a Solana network this build knows"));
        };
        #[allow(unused_mut)]
        let mut accepted = vec![prefix.to_string()];
        #[cfg(test)]
        accepted.extend(test_hooks::accepted_genesis(network));
        *self.pin_lock() = Some(Pin { network: network.to_string(), accepted, checks: vec![Check::Unchecked; self.endpoints.len()] });
        let mut wrong = Vec::new();
        for i in 0..self.endpoints.len() {
            if let Err(CallError::Reply(e)) = self.ready(i) {
                wrong.push(e);
            }
        }
        if wrong.is_empty() {
            Ok(())
        } else {
            Err(wrong.join("; "))
        }
    }

    /// The network this client is pinned to, if any.
    pub fn network(&self) -> Option<String> {
        self.pin_lock().as_ref().map(|p| p.network.clone())
    }

    /// Whether this client is pinned to `network` and an endpoint has shown it is on it: so a read
    /// that finds nothing is that network's answer.
    pub fn on_network(&self, network: &str) -> bool {
        self.pin_lock().as_ref().is_some_and(|p| p.network == network && p.checks.contains(&Check::Good))
    }

    /// Whether endpoint `i` may be used: unpinned, or shown to be on the pinned network (asked
    /// now if it hasn't been). `Reply` when it is on another network, `Transport` when it can't be
    /// asked.
    fn ready(&self, i: usize) -> Result<(), CallError> {
        let accepted = {
            let pin = self.pin_lock();
            let Some(pin) = pin.as_ref() else { return Ok(()) };
            match &pin.checks[i] {
                Check::Good => return Ok(()),
                Check::Wrong(e) => return Err(CallError::Reply(e.clone())),
                Check::Unchecked => (pin.network.clone(), pin.accepted.clone()),
            }
        };
        let (network, accepted) = accepted;
        let genesis = self.call_at(i, "getGenesisHash", json!([]))?;
        let genesis = genesis.as_str().unwrap_or_default().to_string();
        let check = if !genesis.is_empty() && accepted.iter().any(|a| genesis.starts_with(a.as_str())) {
            Check::Good
        } else {
            let found = svm::network_of_genesis(&genesis).map_or_else(|| format!("another chain (genesis {genesis})"), |n| svm::network_name(n).to_string());
            Check::Wrong(format!("the Solana RPC {} is on {found}, not {}: it isn't used", self.endpoints[i].shown, svm::network_name(&network)))
        };
        let mut pin = self.pin_lock();
        if let Some(pin) = pin.as_mut().filter(|p| p.network == network) {
            pin.checks[i] = check.clone();
        }
        match check {
            Check::Wrong(e) => {
                eprintln!("openhydra-agent: {e}");
                Err(CallError::Reply(e))
            }
            _ => Ok(()),
        }
    }

    /// One call to endpoint `i`.
    fn call_at(&self, i: usize, method: &str, params: Value) -> Result<Value, CallError> {
        let e = &self.endpoints[i];
        let body = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params }).to_string();
        let text = self.http.post_json(&e.url, &body).map_err(|err| CallError::Transport(format!("{method}: {}", scrub(&err, &e.url, &e.shown))))?;
        let mut reply: Value = serde_json::from_str(&text).map_err(|_| CallError::Transport(format!("{method}: the node's reply isn't JSON")))?;
        if let Some(err) = reply.get("error") {
            let message = err.get("message").and_then(Value::as_str).unwrap_or("an error");
            // A failed preflight carries the program's logs: the last lines say why.
            let logs: Vec<&str> = err.pointer("/data/logs").and_then(Value::as_array).map(|l| l.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
            let tail = logs.iter().rev().take(4).rev().copied().collect::<Vec<_>>().join(" | ");
            let text = if tail.is_empty() { format!("{method}: {message}") } else { format!("{method}: {message} [{tail}]") };
            // "Node is unhealthy / behind" is about this node, not the request.
            return Err(if err.get("code").and_then(Value::as_i64) == Some(-32005) { CallError::Transport(text) } else { CallError::Reply(text) });
        }
        Ok(reply.get_mut("result").map(Value::take).unwrap_or(Value::Null))
    }

    /// A call, to the first endpoint that answers (starting with the one that answered last).
    fn call_inner(&self, method: &str, params: Value) -> Result<Value, CallError> {
        let n = self.endpoints.len();
        let start = self.current.load(Ordering::Relaxed) % n.max(1);
        let mut last = CallError::Transport(format!("{method}: no RPC endpoint is set"));
        let mut usable = 0;
        for k in 0..n {
            let i = (start + k) % n;
            let outcome = self.ready(i).and_then(|()| {
                usable += 1;
                self.call_at(i, method, params.clone())
            });
            match outcome {
                Ok(v) => {
                    if i != start {
                        self.current.store(i, Ordering::Relaxed);
                        eprintln!("openhydra-agent: Solana RPC: now using {}", self.endpoints[i].shown);
                    }
                    return Ok(v);
                }
                // The node's own answer to the request: the same anywhere.
                Err(CallError::Reply(e)) if self.pin_lock().as_ref().is_none_or(|p| p.checks[i] == Check::Good) => return Err(CallError::Reply(e)),
                Err(e) => {
                    if n > 1 {
                        let why = match &e {
                            CallError::Reply(t) | CallError::Transport(t) => t.clone(),
                        };
                        eprintln!("openhydra-agent: Solana RPC {} failed ({why}); trying the next", self.endpoints[i].shown);
                    }
                    last = e;
                }
            }
        }
        if usable == 0 && n > 0 {
            if let CallError::Reply(e) = last {
                return Err(CallError::Reply(format!("no RPC endpoint on this network: {e}")));
            }
        }
        Err(match last {
            CallError::Transport(e) if n > 1 => CallError::Transport(format!("every RPC endpoint failed; the last: {e}")),
            other => other,
        })
    }

    fn call(&self, method: &str, params: Value) -> Result<Value, String> {
        self.call_inner(method, params).map_err(CallError::text)
    }

    /// The chain's genesis hash, from the first endpoint that answers (no network check).
    pub fn genesis_hash(&self) -> Result<String, String> {
        for i in 0..self.endpoints.len() {
            if let Ok(v) = self.call_at(i, "getGenesisHash", json!([])) {
                return v.as_str().map(str::to_string).ok_or_else(|| "getGenesisHash: no hash".into());
            }
        }
        Err("getGenesisHash: no endpoint answered".into())
    }

    /// A recent blockhash (confirmed), for a transaction's lifetime.
    pub fn latest_blockhash(&self) -> Result<[u8; 32], String> {
        Ok(self.blockhash()?.hash)
    }

    /// A recent blockhash (confirmed) and the last block height a transaction made with it can
    /// land at ([`Self::send_until_landed`]).
    pub fn blockhash(&self) -> Result<Blockhash, String> {
        let r = self.call("getLatestBlockhash", json!([{ "commitment": "confirmed" }]))?;
        let text = r.pointer("/value/blockhash").and_then(Value::as_str).ok_or("getLatestBlockhash: no blockhash")?;
        let last_valid_block_height = r.pointer("/value/lastValidBlockHeight").and_then(Value::as_u64).ok_or("getLatestBlockhash: no lastValidBlockHeight")?;
        Ok(Blockhash { hash: Address::parse(text).map_err(|_| "getLatestBlockhash: not a blockhash")?.0, last_valid_block_height })
    }

    /// The chain's block height, at `commitment` ("processed", "confirmed" or "finalized").
    pub fn block_height(&self, commitment: &str) -> Result<u64, String> {
        self.call("getBlockHeight", json!([{ "commitment": commitment }]))?.as_u64().ok_or_else(|| "getBlockHeight: no height".into())
    }

    /// Whether a transaction made with `hash` can still land (the node's newest view).
    pub fn is_blockhash_valid(&self, hash: &[u8; 32]) -> Result<bool, String> {
        self.call("isBlockhashValid", json!([bs58::encode(hash).into_string(), { "commitment": "processed" }]))?.get("value").and_then(Value::as_bool).ok_or_else(|| "isBlockhashValid: no value".into())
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
        self.slot_at("confirmed")
    }

    /// The slot at `commitment`.
    pub fn slot_at(&self, commitment: &str) -> Result<u64, String> {
        self.call("getSlot", json!([{ "commitment": commitment }]))?.as_u64().ok_or_else(|| "getSlot: no slot".into())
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

    /// Whether the token account at `address` can be paid into as `owner`'s account for `mint`
    /// under `token_program` (G6, Cantina 3.1.4): it exists, is that program's, initialized and not
    /// frozen, of that mint and owner, and a plain token account (no extensions).
    pub fn token_account_health(&self, address: &Address, owner: &Address, mint: &Address, token_program: &Address) -> Result<TokenAccountHealth, String> {
        let Some(account) = self.account(address)? else { return Ok(TokenAccountHealth::Missing) };
        Ok(token_account_health_of(&account, owner, mint, token_program))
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

    /// Send a fully signed transaction, once. Returns its id. Prefer [`Self::send_until_landed`].
    pub fn send(&self, tx: &Transaction) -> Result<String, String> {
        if !tx.fully_signed() {
            return Err("the transaction isn't fully signed".into());
        }
        let r = self.call("sendTransaction", json!([tx.to_base64(), { "encoding": "base64", "preflightCommitment": "confirmed" }]))?;
        r.as_str().map(str::to_string).ok_or_else(|| "sendTransaction: no id".into())
    }

    /// Wait until the transaction is confirmed. An error when it failed on chain or didn't confirm
    /// within `timeout`. Kept for callers not yet on [`Self::send_until_landed`], which knows
    /// "expired" from "not yet".
    pub fn confirm(&self, id: &str, timeout: std::time::Duration) -> Result<(), String> {
        let started = std::time::Instant::now();
        loop {
            match self.status(id, false)? {
                Some(Status::Failed(err)) => return Err(format!("the transaction failed on chain: {err}")),
                Some(Status::Confirmed) => return Ok(()),
                _ => {}
            }
            if started.elapsed() > timeout {
                return Err("the transaction wasn't confirmed in time".into());
            }
            std::thread::sleep(self.pace.poll.min(Duration::from_millis(400)));
        }
    }

    /// A transaction's status: None when the node has no record of it.
    fn status(&self, id: &str, history: bool) -> Result<Option<Status>, String> {
        let r = self.call("getSignatureStatuses", json!([[id], { "searchTransactionHistory": history }]))?;
        let Some(status) = r.pointer("/value/0").filter(|s| !s.is_null()) else { return Ok(None) };
        if let Some(err) = status.get("err").filter(|e| !e.is_null()) {
            return Ok(Some(Status::Failed(err.to_string())));
        }
        Ok(Some(if matches!(status.get("confirmationStatus").and_then(Value::as_str), Some("confirmed" | "finalized")) { Status::Confirmed } else { Status::Processed }))
    }

    /// Send a fully signed transaction and stay with it until it lands or can't any more (G2): it
    /// is sent again every [`Pace::resend`] while its blockhash is valid; once the chain's newest
    /// block is past the blockhash's life (`last_valid_block_height`, or, when that isn't known —
    /// a transaction someone else built — the node's `isBlockhashValid`) and that block is
    /// finalized with no sign of it, it has [`Landing::Expired`]. Never sends anything but `tx`.
    pub fn send_until_landed(&self, tx: &Transaction, last_valid_block_height: Option<u64>) -> Landing {
        if !tx.fully_signed() {
            return Landing::Refused("the transaction isn't fully signed".into());
        }
        let id = tx.id();
        let b64 = tx.to_base64();
        match self.call_inner("sendTransaction", json!([b64, { "encoding": "base64", "preflightCommitment": "confirmed" }])) {
            Ok(_) => {}
            Err(CallError::Reply(e)) if e.contains("already been processed") => {}
            Err(CallError::Reply(e)) => return Landing::Refused(e),
            // Not known to have reached a node: sent again below.
            Err(CallError::Transport(_)) => {}
        }
        let pace = self.pace;
        let started = Instant::now();
        let (mut last_send, mut last_answer) = (started, started);
        // The slot at which the blockhash was seen expired: once it is final, a last look.
        let mut expired_at: Option<u64> = None;
        loop {
            match self.status(&id, expired_at.is_some()) {
                Ok(Some(Status::Confirmed)) => return Landing::Confirmed,
                Ok(Some(Status::Failed(e))) => return Landing::FailedOnChain(e),
                Ok(_) => last_answer = Instant::now(),
                Err(_) => {}
            }
            match expired_at {
                Some(slot) => {
                    if self.slot_at("finalized").is_ok_and(|f| f >= slot) {
                        match self.status(&id, true) {
                            Ok(Some(Status::Confirmed)) => return Landing::Confirmed,
                            Ok(Some(Status::Failed(e))) => return Landing::FailedOnChain(e),
                            Ok(None) => return Landing::Expired,
                            // Processed but not yet confirmed: wait for it.
                            Ok(Some(Status::Processed)) | Err(_) => {}
                        }
                    }
                }
                None => {
                    let alive = match last_valid_block_height {
                        Some(h) => self.block_height("processed").map(|b| b <= h),
                        None => self.is_blockhash_valid(&tx.message.recent_blockhash),
                    };
                    match alive {
                        Ok(true) => {
                            last_answer = Instant::now();
                            if last_send.elapsed() >= pace.resend {
                                let _ = self.call_inner("sendTransaction", json!([b64, { "encoding": "base64", "skipPreflight": true, "maxRetries": 0 }]));
                                last_send = Instant::now();
                            }
                        }
                        Ok(false) => expired_at = self.slot_at("processed").ok(),
                        Err(_) => {}
                    }
                }
            }
            if last_answer.elapsed() > pace.give_up {
                return Landing::Unknown(format!("the chain couldn't be asked for {} s: whether {id} landed isn't known", pace.give_up.as_secs()));
            }
            if started.elapsed() > pace.longest {
                return Landing::Unknown(format!("{id} neither landed nor expired in {} s", pace.longest.as_secs()));
            }
            std::thread::sleep(pace.poll);
        }
    }

    /// The priority fee to offer now, in micro-lamports a compute unit, for a transaction writing
    /// `writable`: the 75th percentile of the node's recent fees for those accounts
    /// (`getRecentPrioritizationFees`), never above `ceiling`. 0 when the node can't say.
    pub fn priority_fee(&self, writable: &[Address], ceiling: u64) -> u64 {
        let keys: Vec<String> = writable.iter().take(128).map(Address::to_string).collect();
        let Ok(r) = self.call("getRecentPrioritizationFees", json!([keys])) else { return 0 };
        let mut fees: Vec<u64> = r.as_array().map(|a| a.iter().filter_map(|f| f.get("prioritizationFee").and_then(Value::as_u64)).collect()).unwrap_or_default();
        if fees.is_empty() {
            return 0;
        }
        fees.sort_unstable();
        fees[(fees.len() * 3 / 4).min(fees.len() - 1)].min(ceiling)
    }

    /// Send `ixs`, paid for by `payer` and signed by it and `signers`, and wait until it lands
    /// (G2): a fresh blockhash; a priority fee ([`Self::priority_fee`], at most `ceiling`
    /// micro-lamports a compute unit); a dry run, which also sets the compute limit
    /// ([`compute_limit_for`] of what it used); then [`Self::send_until_landed`], building it
    /// again (new blockhash and fee) when it expired. `ixs` carry no compute-budget instructions of
    /// their own (any are dropped). Returns the transaction's id once confirmed; an error when the
    /// dry run fails (nothing sent), it failed on chain, or the outcome is unknown.
    pub fn submit(&self, payer: &SigningKey, signers: &[&SigningKey], ixs: &[Instruction], ceiling: u64) -> Result<String, String> {
        let budget = Address::parse(super::program::COMPUTE_BUDGET_PROGRAM).expect("a constant address");
        let ixs: Vec<Instruction> = ixs.iter().filter(|ix| ix.program != budget).cloned().collect();
        let payer_address = Address::from_key(&payer.verifying_key());
        let mut writable: Vec<Address> = vec![payer_address];
        for a in ixs.iter().flat_map(|ix| ix.accounts.iter()).filter(|a| a.writable) {
            if !writable.contains(&a.key) {
                writable.push(a.key);
            }
        }
        let build = |limit: u32, price: u64, hash: [u8; 32]| -> Result<Message, String> {
            let mut all = vec![super::program::compute_unit_limit(limit), super::program::compute_unit_price(price)];
            all.extend(ixs.iter().cloned());
            Message::compile(&payer_address, &all, hash)
        };
        for _ in 0..SUBMIT_ATTEMPTS {
            let hash = self.blockhash()?;
            let price = self.priority_fee(&writable, ceiling);
            let sim = self.simulate(&Transaction::unsigned(build(SIMULATION_UNITS, price, hash.hash)?))?;
            if let Some(e) = sim.error {
                return Err(format!("the chain would refuse it: {e} [{}]", sim.logs.iter().rev().take(3).rev().cloned().collect::<Vec<_>>().join(" | ")));
            }
            // L7: a dry run that used more than this code's own ceiling isn't sent (nothing is).
            if sim.units_consumed > u64::from(SIMULATION_UNITS) {
                return Err(format!("its dry run used {} compute units, more than the {SIMULATION_UNITS} this node's own transactions may; nothing was sent", sim.units_consumed));
            }
            let mut tx = Transaction::unsigned(build(compute_limit_for(sim.units_consumed), price, hash.hash)?);
            tx.sign(payer)?;
            for s in signers {
                tx.sign(s)?;
            }
            match self.send_until_landed(&tx, Some(hash.last_valid_block_height)) {
                Landing::Confirmed => return Ok(tx.id()),
                Landing::Expired => continue,
                Landing::FailedOnChain(e) => return Err(format!("the transaction {} failed on chain: {e}", tx.id())),
                Landing::Refused(e) => return Err(e),
                Landing::Unknown(e) => return Err(e),
            }
        }
        Err(format!("the transaction expired {SUBMIT_ATTEMPTS} times without landing"))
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

    /// The rent of one token account (a buyer's USDC account made again before a refund, say).
    pub fn token_account_rent(&self) -> Result<u64, String> {
        self.rent_for(svm::TOKEN_ACCOUNT_LEN)
    }

    /// The rent a channel's open locks on this node's chain: that of the accounts it creates
    /// ([`super::svm::OPEN_ACCOUNT_LENS`]), read now.
    pub fn open_rent(&self) -> Result<u64, String> {
        super::svm::OPEN_ACCOUNT_LENS.iter().try_fold(0u64, |sum, len| Ok(sum.saturating_add(self.rent_for(*len)?)))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Status {
    Processed,
    Confirmed,
    Failed(String),
}

/// [`Rpc::token_account_health`] of an account already read.
pub fn token_account_health_of(account: &Account, owner: &Address, mint: &Address, token_program: &Address) -> TokenAccountHealth {
    // The SPL token account: mint 0..32, owner 32..64, amount 64..72, delegate 72..108, state 108.
    if account.owner != *token_program || account.data.len() != svm::TOKEN_ACCOUNT_LEN {
        return TokenAccountHealth::NotUsable;
    }
    if account.data[0..32] != mint.0 || account.data[32..64] != owner.0 {
        return TokenAccountHealth::NotUsable;
    }
    match account.data[108] {
        1 => TokenAccountHealth::Usable,
        2 => TokenAccountHealth::Frozen,
        _ => TokenAccountHealth::NotUsable,
    }
}

/// Test-only ways to point the checks at a private test chain (never in a release build): its
/// genesis changes on every start, and it carries the test's own token.
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::RefCell;

    use super::super::svm::Address;
    use super::{Post, Rpc};

    thread_local! {
        static GENESIS: RefCell<Vec<(String, String)>> = const { RefCell::new(Vec::new()) };
        static MINTS: RefCell<Vec<(String, Address)>> = const { RefCell::new(Vec::new()) };
    }

    /// On this thread, a chain with `genesis` counts as `network` for clients pinned from now on.
    pub(crate) fn accept_genesis(network: &str, genesis: &str) {
        GENESIS.with(|g| g.borrow_mut().push((network.to_string(), genesis.to_string())));
    }

    /// On this thread, `mint` counts as `network`'s USDC for sellers made from now on.
    pub(crate) fn accept_mint(network: &str, mint: Address) {
        MINTS.with(|m| m.borrow_mut().push((network.to_string(), mint)));
    }

    /// Forget both on this thread.
    pub(crate) fn clear() {
        GENESIS.with(|g| g.borrow_mut().clear());
        MINTS.with(|m| m.borrow_mut().clear());
    }

    pub(crate) fn accepted_genesis(network: &str) -> Vec<String> {
        GENESIS.with(|g| g.borrow().iter().filter(|(n, _)| n == network).map(|(_, h)| h.clone()).collect())
    }

    pub(crate) fn mint_accepted(network: &str, mint: &Address) -> bool {
        MINTS.with(|m| m.borrow().iter().any(|(n, a)| n == network && a == mint))
    }

    /// The chain `rpc` reaches counts as `network`, and `mint` as its USDC, on this thread.
    pub(crate) fn accept_test_chain<P: Post>(rpc: &Rpc<P>, network: &str, mint: Address) {
        accept_genesis(network, &rpc.genesis_hash().expect("the test node gives its genesis hash"));
        accept_mint(network, mint);
    }
}

/// A node for tests: each call answered by a function of (endpoint, method, params).
#[cfg(test)]
pub(crate) mod fake {
    use std::sync::{Arc, Mutex};

    use serde_json::{json, Value};

    use super::Post;

    /// `Ok(body)`: the reply (`{"result": …}` or `{"error": …}`); `Err`: the endpoint can't be reached.
    pub(crate) type Answer = Box<dyn Fn(&str, &str, &Value) -> Result<Value, String> + Send + Sync>;

    pub(crate) struct FakeNode {
        answer: Answer,
        /// (endpoint, method, params) of every call, in order.
        pub(crate) asked: Mutex<Vec<(String, String, Value)>>,
    }

    impl FakeNode {
        pub(crate) fn new(answer: impl Fn(&str, &str, &Value) -> Result<Value, String> + Send + Sync + 'static) -> Arc<FakeNode> {
            Arc::new(FakeNode { answer: Box::new(answer), asked: Mutex::new(Vec::new()) })
        }
        pub(crate) fn count(&self, method: &str) -> usize {
            self.asked.lock().unwrap().iter().filter(|a| a.1 == method).count()
        }
    }

    impl Post for Arc<FakeNode> {
        fn post_json(&self, url: &str, body: &str) -> Result<String, String> {
            let v: Value = serde_json::from_str(body).unwrap();
            let method = v["method"].as_str().unwrap().to_string();
            self.asked.lock().unwrap().push((url.to_string(), method.clone(), v["params"].clone()));
            (self.answer)(url, &method, &v["params"]).map(|r| r.to_string())
        }
    }

    pub(crate) fn ok(v: Value) -> Result<Value, String> {
        Ok(json!({ "result": v }))
    }
    pub(crate) fn rpc_error(code: i64, message: &str) -> Result<Value, String> {
        Ok(json!({ "error": { "code": code, "message": message } }))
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

    // ── G1, G2, G3 ──

    use super::fake::{ok, rpc_error, FakeNode};
    use std::sync::atomic::AtomicU64;
    use std::sync::Arc;

    const MAINNET_GENESIS: &str = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d";
    const DEVNET_GENESIS: &str = "EtWTRABZaYq6iMfeYKouRu166VU2xqa1wcaWoxPkrZBG";

    fn quick() -> Pace {
        Pace { poll: Duration::from_millis(1), resend: Duration::from_millis(0), give_up: Duration::from_millis(300), longest: Duration::from_secs(5) }
    }

    /// G1: a client pinned to a network asks each endpoint its genesis hash first; one on another
    /// network is refused at the pin, naming both, and is never asked anything else.
    #[test]
    fn the_genesis_hash_must_match_the_network() {
        let n = FakeNode::new(|_, method, _| match method {
            "getGenesisHash" => ok(json!(DEVNET_GENESIS)),
            "getSlot" => ok(json!(7)),
            _ => Err("unexpected".into()),
        });
        let rpc = Rpc::new("https://api.devnet.solana.com", Arc::clone(&n));
        let err = rpc.pin_network(svm::NETWORK_MAINNET).unwrap_err();
        assert!(err.contains("is on devnet, not mainnet") && err.contains("https://api.devnet.solana.com"), "{err}");
        assert!(!rpc.on_network(svm::NETWORK_MAINNET));
        let err = rpc.slot().unwrap_err();
        assert!(err.contains("not mainnet"), "{err}");
        assert_eq!(n.count("getSlot"), 0, "nothing else is asked of a node on another network");
        assert_eq!(n.count("getGenesisHash"), 1, "and it isn't asked again");
        // Pinned to the network it is on: used.
        rpc.pin_network(svm::NETWORK_DEVNET).unwrap();
        assert!(rpc.on_network(svm::NETWORK_DEVNET) && !rpc.on_network(svm::NETWORK_MAINNET));
        assert_eq!(rpc.slot().unwrap(), 7);
        assert_eq!(rpc.network().as_deref(), Some(svm::NETWORK_DEVNET));
        // A test chain's genesis is another chain; an unknown network id is refused outright.
        let t = FakeNode::new(|_, _, _| ok(json!("F9K7UijTq9b8Gq3FDZPVpBBUnN2oN4GWuXNZhuUoK3Wg")));
        let err = Rpc::new("http://127.0.0.1:8899", Arc::clone(&t)).pin_network(svm::NETWORK_MAINNET).unwrap_err();
        assert!(err.contains("another chain (genesis F9K7UijT"), "{err}");
        assert!(Rpc::new("http://x", Arc::clone(&t)).pin_network("solana:short").is_err());
        // A client never pinned asks no genesis (the app's read-only views).
        let free = Rpc::new("http://x", Arc::clone(&n));
        assert_eq!(free.slot().unwrap(), 7);
        assert!(free.network().is_none());
    }

    /// G1: an endpoint that can't be reached at the pin is checked before its first use.
    #[test]
    fn an_endpoint_unreachable_at_the_pin_is_checked_before_it_is_used() {
        let up = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let up2 = Arc::clone(&up);
        let n = FakeNode::new(move |_, method, _| {
            if !up2.load(Ordering::Relaxed) {
                return Err("connection refused".into());
            }
            match method {
                "getGenesisHash" => ok(json!(DEVNET_GENESIS)),
                _ => ok(json!(9)),
            }
        });
        let rpc = Rpc::new("http://node", Arc::clone(&n));
        rpc.pin_network(svm::NETWORK_MAINNET).unwrap();
        assert!(!rpc.on_network(svm::NETWORK_MAINNET), "not shown yet");
        up.store(true, Ordering::Relaxed);
        assert!(rpc.slot().unwrap_err().contains("not mainnet"));
        assert_eq!(n.count("getSlot"), 0);
    }

    /// G3: endpoints are tried in turn when one can't be reached (or answers 5xx / 429, which the
    /// client reports as errors); the one that answered is asked first next time; a node's own
    /// JSON-RPC error is its answer and isn't taken elsewhere.
    #[test]
    fn the_next_endpoint_is_tried_when_one_fails() {
        let n = FakeNode::new(|url, method, _| match (url, method) {
            ("https://primary.example/?api-key=SECRET", _) => Err("error sending request for url (https://primary.example/?api-key=SECRET): connection refused".into()),
            (_, "getGenesisHash") => ok(json!(MAINNET_GENESIS)),
            (_, "getSlot") => ok(json!(11)),
            (_, "getBalance") => rpc_error(-32602, "Invalid param"),
            (_, "getBlockHeight") => rpc_error(-32005, "Node is behind by 40 slots"),
            _ => Err("unexpected".into()),
        });
        let rpc = Rpc::new("https://primary.example/?api-key=SECRET, https://second.example/v2/KEY", Arc::clone(&n));
        assert_eq!(rpc.shown_endpoints(), vec!["https://primary.example/…".to_string(), "https://second.example/…".to_string()]);
        rpc.pin_network(svm::NETWORK_MAINNET).unwrap();
        assert!(rpc.on_network(svm::NETWORK_MAINNET), "the second is shown to be on mainnet");
        assert_eq!(rpc.slot().unwrap(), 11);
        let asked: Vec<(String, String)> = n.asked.lock().unwrap().iter().map(|a| (a.0.clone(), a.1.clone())).collect();
        assert!(asked.contains(&("https://second.example/v2/KEY".into(), "getSlot".into())));
        // Next time the second is asked first.
        let before = n.asked.lock().unwrap().len();
        assert_eq!(rpc.slot().unwrap(), 11);
        assert_eq!(n.asked.lock().unwrap()[before].0, "https://second.example/v2/KEY");
        // The node's own error stays its answer.
        let err = rpc.balance(&Address([1; 32])).unwrap_err();
        assert!(err.contains("Invalid param"), "{err}");
        // A node that says it is behind is a failure of that node: every endpoint tried, and no key in the error.
        let err = rpc.block_height("processed").unwrap_err();
        assert!(err.contains("every RPC endpoint failed") && !err.contains("SECRET") && !err.contains("KEY"), "{err}");
        // An error naming the endpoint's address shows its host only.
        let one = Rpc::new("https://primary.example/?api-key=SECRET", Arc::clone(&n));
        let err = one.slot().unwrap_err();
        assert!(err.contains("https://primary.example/…") && !err.contains("SECRET"), "{err}");
        // One of the list on another network: refused at the pin.
        let mixed = FakeNode::new(|url, _, _| ok(json!(if url.contains("devnet") { DEVNET_GENESIS } else { MAINNET_GENESIS })));
        let err = Rpc::new("https://a.example, https://api.devnet.solana.com", Arc::clone(&mixed)).pin_network(svm::NETWORK_MAINNET).unwrap_err();
        assert!(err.contains("api.devnet.solana.com is on devnet"), "{err}");
    }

    #[test]
    fn endpoint_lists_addresses_shown_and_the_public_endpoint() {
        assert_eq!(endpoint_list(" https://a.example/x?k=1,https://b.example  https://c.example\n"), vec!["https://a.example/x?k=1", "https://b.example", "https://c.example"]);
        assert_eq!(shown_url("https://mainnet.helius-rpc.com/?api-key=abc"), "https://mainnet.helius-rpc.com/…");
        assert_eq!(shown_url("https://solana-mainnet.g.alchemy.com/v2/abc"), "https://solana-mainnet.g.alchemy.com/…");
        assert_eq!(shown_url("https://user:pw@node.example:8899/"), "https://node.example:8899");
        assert_eq!(shown_url("http://127.0.0.1:8899"), "http://127.0.0.1:8899");
        assert!(is_public_mainnet("https://api.mainnet-beta.solana.com"));
        assert!(is_public_mainnet(" https://API.mainnet-beta.solana.com:443/ "));
        assert!(!is_public_mainnet("https://mainnet.helius-rpc.com/?api-key=x"));
        assert!(!is_public_mainnet("https://api.devnet.solana.com"));
        assert_eq!(scrub("error sending request for url (https://h.example/?api-key=S): refused", "https://h.example/?api-key=S", "https://h.example/…"), "error sending request for url (https://h.example/…): refused");
    }

    /// A node for landing tests: block height and slots advance with each poll; `sent` counts the
    /// transaction's sends; `lands_after` sends make it confirmed (0: never).
    fn chain(lands_after: u64, fails: bool, refuse_first: bool, last_valid: u64) -> (Arc<FakeNode>, Arc<AtomicU64>) {
        let sent = Arc::new(AtomicU64::new(0));
        let height = Arc::new(AtomicU64::new(100));
        let s = Arc::clone(&sent);
        let n = FakeNode::new(move |_, method, params| match method {
            "sendTransaction" => {
                if refuse_first && s.load(Ordering::Relaxed) == 0 {
                    return Ok(json!({ "error": { "code": -32002, "message": "Transaction simulation failed: Blockhash not found" } }));
                }
                s.fetch_add(1, Ordering::Relaxed);
                ok(json!("id"))
            }
            "getSignatureStatuses" => {
                let landed = lands_after > 0 && s.load(Ordering::Relaxed) >= lands_after;
                if !landed {
                    return ok(json!({ "value": [null] }));
                }
                ok(json!({ "value": [{ "err": if fails { json!({ "InstructionError": [0, "Custom"] }) } else { Value::Null }, "confirmationStatus": "confirmed" }] }))
            }
            "getBlockHeight" => ok(json!(height.fetch_add(1, Ordering::Relaxed))),
            "getSlot" => ok(json!(if params[0]["commitment"] == "finalized" { 10_000 } else { 500 })),
            "isBlockhashValid" => ok(json!({ "value": height.fetch_add(1, Ordering::Relaxed) <= last_valid })),
            _ => Err(format!("unexpected {method}")),
        });
        (n, sent)
    }

    fn signed_tx() -> Transaction {
        let key = SigningKey::from_bytes(&[3; 32]);
        let mut tx = Transaction::unsigned(Message::compile(&Address::from_key(&key.verifying_key()), &[super::super::program::memo("x")], [5; 32]).unwrap());
        tx.sign(&key).unwrap();
        tx
    }

    /// G2: the same transaction is sent again until it lands; one that never lands is "expired"
    /// once the chain is past its blockhash's life and that is final; one that fails on chain is
    /// "failed"; one the node refuses is "refused"; a node gone is "unknown".
    #[test]
    fn a_transaction_is_resent_until_it_lands_or_its_blockhash_expires() {
        let tx = signed_tx();
        let (n, sent) = chain(3, false, false, 1_000);
        assert_eq!(Rpc::new("http://n", Arc::clone(&n)).with_pace(quick()).send_until_landed(&tx, Some(1_000)), Landing::Confirmed);
        assert_eq!(sent.load(Ordering::Relaxed), 3, "sent, then again twice");
        let txs: Vec<Value> = n.asked.lock().unwrap().iter().filter(|a| a.1 == "sendTransaction").map(|a| a.2.clone()).collect();
        assert!(txs.iter().all(|p| p[0] == json!(tx.to_base64())), "the same bytes every time");
        assert_eq!((txs[0][1].get("skipPreflight"), txs[1][1]["skipPreflight"].as_bool()), (None, Some(true)), "a dry run on the first send only");

        let (n, sent) = chain(0, false, false, 110);
        assert_eq!(Rpc::new("http://n", Arc::clone(&n)).with_pace(quick()).send_until_landed(&tx, Some(110)), Landing::Expired);
        let resends = sent.load(Ordering::Relaxed);
        assert!(resends >= 5, "{resends}");
        assert!(n.asked.lock().unwrap().iter().any(|a| a.1 == "getSignatureStatuses" && a.2[1]["searchTransactionHistory"] == json!(true)), "a last look through the history");
        // The node's own view of the blockhash, when its life isn't known (a transaction someone else built).
        let (n, _) = chain(0, false, false, 105);
        assert_eq!(Rpc::new("http://n", Arc::clone(&n)).with_pace(quick()).send_until_landed(&tx, None), Landing::Expired);
        assert!(n.count("isBlockhashValid") > 0 && n.count("getBlockHeight") == 0);

        let (n, _) = chain(1, true, false, 1_000);
        assert!(matches!(Rpc::new("http://n", Arc::clone(&n)).with_pace(quick()).send_until_landed(&tx, Some(1_000)), Landing::FailedOnChain(e) if e.contains("InstructionError")));
        let (n, sent) = chain(1, false, true, 1_000);
        assert!(matches!(Rpc::new("http://n", Arc::clone(&n)).with_pace(quick()).send_until_landed(&tx, Some(1_000)), Landing::Refused(e) if e.contains("Blockhash not found")));
        assert_eq!(sent.load(Ordering::Relaxed), 0);
        let gone = FakeNode::new(|_, _, _| Err("connection refused".into()));
        assert!(matches!(Rpc::new("http://n", Arc::clone(&gone)).with_pace(quick()).send_until_landed(&tx, Some(1_000)), Landing::Unknown(_)));
        assert!(matches!(Rpc::new("http://n", Arc::clone(&gone)).send_until_landed(&Transaction::unsigned(tx.message.clone()), None), Landing::Refused(_)));
    }

    #[test]
    fn the_priority_fee_is_the_recent_75th_percentile_under_the_ceiling() {
        let fees = |v: Vec<u64>| FakeNode::new(move |_, _, _| ok(json!(v.iter().map(|f| json!({ "slot": 1, "prioritizationFee": f })).collect::<Vec<_>>())));
        let n = fees(vec![0, 0, 0, 10, 20, 30, 40, 50]);
        let rpc = Rpc::new("http://n", Arc::clone(&n));
        assert_eq!(rpc.priority_fee(&[Address([1; 32])], 1_000), 40);
        assert_eq!(n.asked.lock().unwrap()[0].2, json!([[Address([1; 32]).to_string()]]));
        assert_eq!(Rpc::new("http://n", fees(vec![10_000_000])).priority_fee(&[], 100_000), 100_000, "never above the ceiling");
        assert_eq!(Rpc::new("http://n", fees(vec![])).priority_fee(&[], 100_000), 0);
        assert_eq!(Rpc::new("http://n", FakeNode::new(|_, _, _| Err("down".into()))).priority_fee(&[], 100_000), 0, "the node can't say: none");
    }

    /// G2: what this node pays for itself carries a compute limit set from its dry run and a
    /// priority fee under the ceiling; an expired one is built again with a new blockhash; a dry
    /// run that fails sends nothing.
    #[test]
    fn a_submitted_transaction_is_limited_priced_and_built_again_when_it_expires() {
        let key = SigningKey::from_bytes(&[4; 32]);
        let hashes = Arc::new(AtomicU64::new(0));
        let h = Arc::clone(&hashes);
        let sent = Arc::new(Mutex::new(Vec::<Transaction>::new()));
        let s = Arc::clone(&sent);
        let height = Arc::new(AtomicU64::new(0));
        let n = FakeNode::new(move |_, method, params| match method {
            "getLatestBlockhash" => {
                let i = h.fetch_add(1, Ordering::Relaxed) as u8;
                ok(json!({ "value": { "blockhash": Address([i + 1; 32]).to_string(), "lastValidBlockHeight": if i == 0 { 5 } else { 1_000 } } }))
            }
            "getRecentPrioritizationFees" => ok(json!([{ "slot": 1, "prioritizationFee": 9_000_000 }])),
            "simulateTransaction" => ok(json!({ "value": { "err": null, "logs": [], "unitsConsumed": 30_000 } })),
            "sendTransaction" => {
                let tx = Transaction::from_base64(params[0].as_str().unwrap()).unwrap();
                s.lock().unwrap().push(tx);
                ok(json!("id"))
            }
            // The first blockhash's transaction never lands; the second's does.
            "getSignatureStatuses" => ok(json!({ "value": [if s.lock().unwrap().last().is_some_and(|t| t.message.recent_blockhash == [2; 32]) { json!({ "err": null, "confirmationStatus": "confirmed" }) } else { Value::Null }] })),
            "getBlockHeight" => ok(json!(height.fetch_add(1, Ordering::Relaxed))),
            "getSlot" => ok(json!(10)),
            _ => Err(format!("unexpected {method}")),
        });
        let rpc = Rpc::new("http://n", Arc::clone(&n)).with_pace(quick());
        let ix = super::super::program::reclaim(&Address([7; 32]), &Address::from_key(&key.verifying_key()));
        let id = rpc.submit(&key, &[], &[super::super::program::compute_unit_limit(1), ix], 100_000).unwrap();
        let sent = sent.lock().unwrap();
        let last = sent.last().unwrap();
        assert_eq!(id, last.id());
        assert_eq!(last.message.recent_blockhash, [2; 32], "built again on a new blockhash");
        assert!(sent.iter().any(|t| t.message.recent_blockhash == [1; 32]), "after the first expired");
        let budget = Address::parse(super::super::program::COMPUTE_BUDGET_PROGRAM).unwrap();
        let ixs: Vec<Instruction> = (0..last.message.instructions.len()).map(|i| last.message.instruction(i)).collect();
        assert_eq!(ixs.iter().filter(|i| i.program == budget).count(), 2, "one limit and one price, the caller's own dropped");
        assert_eq!(ixs[0].data, super::super::program::compute_unit_limit(compute_limit_for(30_000)).data);
        assert_eq!(ixs[1].data, super::super::program::compute_unit_price(100_000).data, "the market's 9,000,000 capped at the ceiling");
        assert_eq!(compute_limit_for(30_000), 38_000);
        drop(sent);
        // A dry run that fails: nothing sent.
        let refuse = FakeNode::new(|_, method, _| match method {
            "getLatestBlockhash" => ok(json!({ "value": { "blockhash": Address([1; 32]).to_string(), "lastValidBlockHeight": 5 } })),
            "simulateTransaction" => ok(json!({ "value": { "err": { "InstructionError": [2, { "Custom": 6 }] }, "logs": ["Program log: no"], "unitsConsumed": 0 } })),
            _ => ok(json!([])),
        });
        let err = Rpc::new("http://n", Arc::clone(&refuse)).submit(&key, &[], &[super::super::program::seal(&Address([7; 32]))], 100_000).unwrap_err();
        assert!(err.contains("would refuse") && err.contains("no"), "{err}");
        assert_eq!(refuse.count("sendTransaction"), 0);
    }

    #[test]
    fn fees_allowed_and_compute_limits() {
        assert_eq!(fee_allowance(2, 200_000, 100_000), 2 * (5_000 + 20_000));
        assert_eq!(fee_allowance(1, 1, 1), 5_001, "a part of a lamport is a lamport");
        assert_eq!(fee_allowance(1, 0, 0), LAMPORTS_PER_SIGNATURE);
        assert_eq!((compute_limit_for(0), compute_limit_for(317), compute_limit_for(10_000_000)), (5_000, 5_000, 120_000));
        assert_eq!(compute_limit_for(58_591), 72_309, "the rig's largest own transaction, a fifth more");
    }

    /// L7 (fix round 3): this node's own transactions are dry-run at its ceiling (120,000 units, not
    /// the runtime's 1,400,000), and one whose dry run reports more isn't sent.
    #[test]
    fn an_own_transaction_over_the_compute_ceiling_is_refused_with_nothing_sent() {
        let n = FakeNode::new(|_, method, _| match method {
            "getLatestBlockhash" => ok(json!({ "value": { "blockhash": Address([8; 32]).to_string(), "lastValidBlockHeight": 100 } })),
            "getRecentPrioritizationFees" => ok(json!([])),
            "simulateTransaction" => ok(json!({ "value": { "err": null, "logs": [], "unitsConsumed": 1_400_000 } })),
            "sendTransaction" => ok(json!("sig")),
            _ => Err("unexpected".into()),
        });
        let rpc = Rpc::new("http://node", Arc::clone(&n));
        let payer = ed25519_dalek::SigningKey::from_bytes(&[3; 32]);
        let err = rpc.submit(&payer, &[], &[super::super::program::memo("x")], 1_000).unwrap_err();
        assert_eq!(err, "its dry run used 1400000 compute units, more than the 120000 this node's own transactions may; nothing was sent");
        assert_eq!(n.count("sendTransaction"), 0);
        // The dry run itself asked the ceiling: its first instruction sets the compute limit.
        let asked = n.asked.lock().unwrap();
        let sim = asked.iter().find(|a| a.1 == "simulateTransaction").unwrap();
        let tx = Transaction::from_base64(sim.2[0].as_str().unwrap()).unwrap();
        assert_eq!(tx.message.instruction(0).data, super::super::program::compute_unit_limit(super::super::program::OWN_MAX_COMPUTE_UNITS).data);
    }

    /// G6 / Cantina 3.1.4: what a payment may go into.
    #[test]
    fn a_token_account_is_usable_only_when_it_is_healthy() {
        let (owner, mint, token) = (Address([1; 32]), Address([2; 32]), Address::parse(svm::TOKEN_PROGRAM).unwrap());
        let account = |state: u8| {
            let mut data = vec![0u8; 165];
            data[0..32].copy_from_slice(&mint.0);
            data[32..64].copy_from_slice(&owner.0);
            data[108] = state;
            Account { owner: token, lamports: 1, data }
        };
        assert_eq!(token_account_health_of(&account(1), &owner, &mint, &token), TokenAccountHealth::Usable);
        assert_eq!(token_account_health_of(&account(2), &owner, &mint, &token), TokenAccountHealth::Frozen);
        assert_eq!(token_account_health_of(&account(0), &owner, &mint, &token), TokenAccountHealth::NotUsable);
        assert_eq!(token_account_health_of(&account(1), &Address([9; 32]), &mint, &token), TokenAccountHealth::NotUsable, "reassigned");
        assert_eq!(token_account_health_of(&account(1), &owner, &Address([9; 32]), &token), TokenAccountHealth::NotUsable, "another mint");
        let mut other = account(1);
        other.owner = Address([0; 32]);
        assert_eq!(token_account_health_of(&other, &owner, &mint, &token), TokenAccountHealth::NotUsable, "not a token account");
        let mut longer = account(1);
        longer.data.push(2);
        assert_eq!(token_account_health_of(&longer, &owner, &mint, &token), TokenAccountHealth::NotUsable, "extensions");
        let n = FakeNode::new(|_, _, _| ok(json!({ "value": null })));
        assert_eq!(Rpc::new("http://n", Arc::clone(&n)).token_account_health(&Address([3; 32]), &owner, &mint, &token).unwrap(), TokenAccountHealth::Missing);
    }

    /// R6 (review 24 Dec, third): the local-endpoint check reads the host as a WHATWG parser (and the
    /// HTTP client) does, so a backslash before the `@` doesn't make a remote host look local.
    #[test]
    fn a_local_endpoint_is_judged_by_the_host_the_client_sends_to() {
        for remote in ["http://evil.com\\@localhost/", "http://evil.com\\@127.0.0.1:8899", "http://localhost.evil.com/x", "http://127.0.0.1.evil.com", "http://user@evil.com/@localhost", "localhost:8899", "not a url"] {
            assert!(!is_on_this_machine(remote), "{remote}");
            assert!(!is_https_or_local(remote), "{remote}");
        }
        for local in ["http://localhost:8899", "http://LOCALHOST/", "http://127.0.0.1:8899/path?k=v", "http://[::1]:8899", "http://user:key@localhost:8899/"] {
            assert!(is_on_this_machine(local), "{local}");
            assert!(is_https_or_local(local), "{local}");
        }
        assert!(is_https_or_local("https://api.mainnet-beta.solana.com"));
        assert!(!is_https_or_local("http://api.mainnet-beta.solana.com"));
    }
}
