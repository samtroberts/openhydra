//! The buyer's side of payment channels on its node: a channel per seller it pays, opened (and
//! topped up) by a deposit from its wallet that the seller co-signs and sends, then paid after
//! each answer by a voucher for exactly what that answer cost, which travels in the answer's
//! co-signed receipt. What it has signed and had confirmed is saved to a file after every change.
//!
//! The vouchers are signed by the node's identity key (the channel's voucher key), through a
//! signing function, so that key never leaves the network layer; the wallet key only signs the
//! deposits and, when the buyer leaves on its own, the close.
//!
//! What protects the buyer's money here (Mainnet Beta plan, Phase 1):
//! - **A record before the money moves (B2).** An open is saved, with everything needed to find
//!   the channel again (its salt and open slot), before the deposit goes to the seller. A lost or
//!   false reply is settled from the chain: the channel is adopted when it is there, and the record
//!   is dropped only once the chain can no longer take that open ([`Buyer::resolve`]).
//! - **One network (B3).** Records of another network are kept in the file as they are and never
//!   acted on, and a record is never forgotten on one "not found" read: only on the chain's own
//!   word that the channel is closed, or on repeated reads over time from a node shown to be on
//!   this network.
//! - **Caps (B4, B6, G7).** On mainnet, [`Limits::for_network`]: deposits per channel and per
//!   wallet, the price per million tokens, the charge of one answer and the grace period. All are
//!   refused before anything is signed.
//! - **The price a channel opened at (B6).** Each model's price is pinned at open; a higher one is
//!   paid only after the buyer accepts it ([`Buyer::accept_price`]).
//! - **Leaving alone (B1, G6).** Ask to close on chain, wait out the grace period, then take back
//!   what wasn't claimed with `withdraw_payer` (never through a `distribute` that could send the
//!   refund to the program's treasury), after making the wallet's token account if it is gone.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::ledger::BuyerChannel;
use super::program::{self, Setup};
use super::rpc::{fee_allowance, Post, Rpc, TokenAccountHealth};
use super::svm::{self, Address, ChannelStatus};
use super::tx::Transaction;
use super::wallet::Wallet;
use super::wire::{code, parse_amount, ChannelConfig, Deposit, Payload, PaymentPayload, Requirements, SettlementResponse, Terms, X402_VERSION};

/// The state file's version. Version 1 (before 23 Dec 2026) is read too; an older build refuses a
/// version 2 file rather than drop the records it doesn't know (pending opens, other networks').
const STATE_VERSION: u32 = 2;

// ── the Mainnet Beta's caps (D2, D3, D4; plan of 23 Dec 2026) ──

/// The most one channel may hold on mainnet during the beta: 10 USDC (top-ups count).
pub const MAINNET_MAX_CHANNEL_DEPOSIT: u64 = 10_000_000;
/// The most all of a wallet's channels may hold together on mainnet during the beta: 25 USDC.
pub const MAINNET_MAX_WALLET_DEPOSIT: u64 = 25_000_000;
/// The most one answer may be charged on mainnet by default: 0.50 USDC.
pub const MAINNET_MAX_ANSWER_CHARGE: u64 = 500_000;
/// The highest price, in or out, on mainnet: 50 USDC per million tokens.
pub const MAINNET_MAX_PRICE_PER_MTOK: u64 = 50_000_000;
/// The longest grace period a mainnet channel may have during the beta: 48 hours. It is how long
/// a buyer waits to leave on its own.
pub const MAINNET_MAX_GRACE_SECS: u64 = svm::MAINNET_BETA_MAX_GRACE_SECS;

/// What a fresh pending open is given before its record may be dropped, past the program's own
/// limit ([`svm::OPEN_SLOT_WINDOW`]: an open whose slot is older than that is refused on chain).
/// A margin for a node that lags a little.
const OPEN_EXPIRY_MARGIN_SLOTS: u64 = 64;
/// A channel the node says isn't there is forgotten only after this many reads saying so…
const MISSING_READS: u32 = 3;
/// …each at least this long after the one before, from a node pinned to this network and showing
/// its token (the seller's desk uses the same rule).
const MISSING_SPAN_MS: u64 = 6 * 60 * 60 * 1_000;
/// A top-up whose answer was lost is looked for on chain this long, then given up (its blockhash
/// expires after about 150 blocks, a minute or so; a deposit found later is adopted anyway).
const TOP_UP_LOOK_MS: u64 = 10 * 60 * 1_000;
/// How often [`Buyer::look_after`] reads the chain for the channels it isn't leaving: a seller may
/// close one itself (an idle channel, N1) and hold back the refund for this wallet's own
/// `withdraw_payer` when the wallet's token account can't take a `distribute` (Cantina 3.1.4).
const SWEEP_EVERY_MS: u64 = 10 * 60 * 1_000;

/// The compute a leave's transactions are budgeted for when their fee is shown: `request_close`
/// used 271 units on the rig and the finish (account create, seal, withdraw_payer, distribute) is
/// under 50,000; [`fee_allowance`](super::rpc::fee_allowance) prices this at the shared priority
/// fee ceiling, so the figure is a most, not a guess.
pub const LEAVE_COMPUTE_UNITS: u32 = 80_000;

/// Starts the refusal of a leave or its finish when the wallet lacks SOL (the gateway answers it
/// with the figures).
pub const NEEDS_SOL: &str = "leaving on your own needs a little SOL";

/// Signs a voucher message with the channel's voucher key (the node's identity).
pub type VoucherSigner<'a> = &'a dyn Fn(&[u8]) -> Result<[u8; 64], String>;

/// What this buyer refuses, in the token's smallest unit and in seconds. `None` is no limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct Limits {
    /// The most one channel may hold (deposit plus top-ups).
    pub max_channel_deposit: Option<u64>,
    /// The most all of this wallet's channels may hold together, pending opens included.
    pub max_wallet_deposit: Option<u64>,
    /// The most one answer may be charged.
    pub max_answer_charge: Option<u64>,
    /// The highest price, in or out, in micro-USDC per million tokens.
    pub max_price_per_mtok: Option<u64>,
    /// The longest grace period a channel may be opened with.
    pub max_grace_secs: Option<u64>,
}

impl Limits {
    /// The defaults for `network`: the Mainnet Beta's caps on mainnet; none on devnet (test money,
    /// and the devnet tests of 23 Dec used larger figures).
    pub fn for_network(network: &str) -> Limits {
        if network == svm::NETWORK_MAINNET {
            Limits {
                max_channel_deposit: Some(MAINNET_MAX_CHANNEL_DEPOSIT),
                max_wallet_deposit: Some(MAINNET_MAX_WALLET_DEPOSIT),
                max_answer_charge: Some(MAINNET_MAX_ANSWER_CHARGE),
                max_price_per_mtok: Some(MAINNET_MAX_PRICE_PER_MTOK),
                max_grace_secs: Some(MAINNET_MAX_GRACE_SECS),
            }
        } else {
            Limits::default()
        }
    }
}

/// A model's price as the buyer agreed to it: micro-USDC per million tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedPrice {
    pub input_micros: u64,
    pub output_micros: u64,
}

/// [`Buyer::finish_leaving`]'s answer when the chain shows open a channel the sweep took for closed
/// (N9): it is no longer being left.
const REOPENED: &str = "the chain shows the channel open: it is no longer being left";
/// The first wait before a failed finish of a leave is tried again, doubled each time it fails
/// again up to [`FINISH_BACKOFF_MAX_MS`] (N9: a send that fails on chain still costs its fee).
const FINISH_BACKOFF_MS: u64 = 15_000;
const FINISH_BACKOFF_MAX_MS: u64 = 3_600_000;

/// The buyer asked to close the channel on chain and is waiting out the grace period.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Leaving {
    /// When it asked (this node's clock, Unix ms).
    requested_ms: u64,
    /// When the rest may be taken back: Unix seconds on the chain's clock (0: at once).
    ends_at: i64,
    /// Set by the sweep from a read of the chain, not by this wallet asking to close (N9): undone
    /// if the chain shows the channel open after all.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    seen: bool,
}

/// Reads of a node that said the channel isn't there (a record isn't forgotten on one, B3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Missing {
    first_ms: u64,
    /// When the last read that counted was.
    #[serde(default)]
    last_ms: u64,
    reads: u32,
}

/// A top-up signed and not yet confirmed (M4: set before it leaves, so its amount is held against
/// the caps and no second deposit goes into the channel meanwhile), or whose answer didn't confirm
/// it: looked for on chain until it is there or can no longer land.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UnsureTopUp {
    amount: u64,
    since_ms: u64,
    /// Its blockhash's `lastValidBlockHeight`: past it (finalized), it can't land.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_valid_block_height: Option<u64>,
}

struct Open {
    requirements: Requirements,
    terms: Terms,
    channel: BuyerChannel,
    /// Model → the price agreed to. `None`: a channel saved before prices were pinned (its first
    /// price paid becomes its pin).
    pins: Option<BTreeMap<String, PinnedPrice>>,
    leaving: Option<Leaving>,
    missing: Option<Missing>,
    unsure_top_up: Option<UnsureTopUp>,
}

/// An open sent (or about to be) whose channel isn't confirmed yet.
struct PendingOpen {
    requirements: Requirements,
    terms: Terms,
    config: ChannelConfig,
    amount: u64,
    created_ms: u64,
    pins: Option<BTreeMap<String, PinnedPrice>>,
    /// The last block height the open's blockhash can land at: past it (and final) the open can't
    /// land. None in a record from before it was kept: the open-slot window decides then.
    last_valid_block_height: Option<u64>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SavedChannel {
    seller: String,
    requirements: Requirements,
    channel_config: ChannelConfig,
    deposit: String,
    confirmed: String,
    signed: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pins: Option<BTreeMap<String, PinnedPrice>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    leaving: Option<Leaving>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    missing: Option<Missing>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unsure_top_up: Option<UnsureTopUp>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SavedPending {
    seller: String,
    requirements: Requirements,
    channel_config: ChannelConfig,
    amount: String,
    created_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pins: Option<BTreeMap<String, PinnedPrice>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_valid_block_height: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct SavedState {
    version: u32,
    /// The network the desk that last wrote the file pays on (informative: each record names its own).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    network: Option<String>,
    channels: Vec<Value>,
    #[serde(default)]
    pending: Vec<Value>,
}

/// A deposit the buyer has built and signed, for the seller to co-sign and send.
pub struct PendingDeposit {
    pub seller: String,
    pub payload: PaymentPayload,
    amount: u64,
    opening: Option<(Requirements, Terms, ChannelConfig)>,
}

impl PendingDeposit {
    /// Whether it opens a channel (else it tops one up).
    pub fn is_open(&self) -> bool {
        self.opening.is_some()
    }
}

/// One channel, as the buyer sees it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChannelView {
    pub seller: String,
    pub channel: String,
    pub deposit: u64,
    /// What the seller has been confirmed to have charged.
    pub spent: u64,
    pub remaining: u64,
    /// Signed beyond what is confirmed: what a dishonest seller could still claim.
    pub at_risk: u64,
    /// What the seller has claimed on chain so far (the channel's `settled`), when it was read
    /// ([`Buyer::views_with_claims`]); left out otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub claimed: Option<u64>,
    /// `opening` (its open isn't confirmed on chain yet), `open`, `leaving` (the buyer asked to
    /// close on chain; see `leaveEndsAt`) or `closing` (the chain no longer shows it; being
    /// confirmed before it is forgotten).
    pub state: &'static str,
    pub network: String,
    /// How long leaving on one's own takes (the channel's grace period), in seconds.
    pub grace_secs: u64,
    /// While leaving: when the rest can be taken back (Unix seconds, chain clock; 0 at once).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub leave_ends_at: Option<i64>,
    /// The price agreed to for each model (micro-USDC per million tokens), pinned at open.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub pinned_prices: BTreeMap<String, PinnedPrice>,
}

/// Whether a seller's refusal of a deposit (`code: detail`, as its settlement response gives it)
/// says its dry run ran out of compute (Phase 4, final run): the code `settlement_simulation` and
/// the runtime's words for it. An open's units depend on its address derivations, so an open with
/// a new salt (a new channel address) may fit where this one didn't.
pub fn refused_for_compute(reason: &str) -> bool {
    let Some((code, detail)) = reason.split_once(':') else { return false };
    if code.trim() != code::SETTLEMENT_SIMULATION {
        return false;
    }
    let detail = detail.to_ascii_lowercase();
    ["exceeded cus meter", "computationalbudgetexceeded", "computational budget exceeded"].iter().any(|w| detail.contains(w))
}

/// How a pending deposit came out ([`Buyer::resolve`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Resolved {
    /// The chain has the channel (or the top-up): it is counted now.
    Adopted(ChannelView),
    /// The chain can no longer take it and doesn't have it: the record is dropped.
    Dropped,
    /// Not known yet: the record is kept and looked at again.
    Waiting(String),
}

/// Where leaving a channel on one's own stands, and what the wallet needs for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LeaveState {
    pub provider: String,
    pub channel: String,
    /// `open` (not asked yet), `waiting` (the grace period runs), `ready` (the rest can be taken
    /// back now) or `closed` (nothing left to do).
    pub phase: &'static str,
    pub grace_secs: u64,
    /// When the rest can be taken back: Unix seconds on the chain's clock (while leaving).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ends_at: Option<i64>,
    /// The chain's clock now (Unix seconds).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chain_now: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds_left: Option<i64>,
    /// What comes back to the wallet: the deposit less what the provider has claimed or may still
    /// claim with the vouchers it holds (it can claim them during the grace period).
    pub refund_at_least_micros: u64,
    /// The SOL the wallet must hold for what is left to do: the minimum a wallet account holds
    /// (`wallet_minimum_lamports`, read from the chain), the fees, and the rent of its token
    /// account when that must be made again.
    pub sol_needed_lamports: u64,
    pub sol_balance_lamports: u64,
    pub sol_short_lamports: u64,
    pub fees_lamports: u64,
    /// The rent of the wallet's token account (165 bytes, read from the chain), when it is gone
    /// and must be made before the refund can land; 0 when it exists.
    pub rent_lamports: u64,
    /// What making that account would cost, whether or not it is needed now (`rent_for(165)`).
    pub account_rent_lamports: u64,
    pub wallet_minimum_lamports: u64,
    /// The wallet's token account: `usable`, `missing` (made again when leaving), `frozen` or
    /// `not_usable` (the refund can't be taken back to it).
    pub token_account: &'static str,
}

/// What [`Buyer::look_after`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuyerAction {
    Resolved { seller: String, outcome: Resolved },
    /// A leave was finished: the rest is back.
    Left { seller: String },
    /// A leave isn't done yet (the grace period runs, or the wallet lacks SOL).
    StillLeaving { seller: String, why: String },
    /// A record the chain no longer shows, read again.
    Checked { seller: String, forgotten: bool },
    Failed { seller: String, error: String },
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

fn usdc(micros: u64) -> String {
    let (whole, frac) = (micros / 1_000_000, micros % 1_000_000);
    let mut f = format!("{frac:06}");
    while f.len() > 2 && f.ends_with('0') {
        f.pop();
    }
    format!("{whole}.{f}")
}

fn sol(lamports: u64) -> String {
    let text = format!("{}.{:09}", lamports / 1_000_000_000, lamports % 1_000_000_000);
    let trimmed = text.trim_end_matches('0');
    trimmed.strip_suffix('.').map(|t| format!("{t}.0")).unwrap_or_else(|| trimmed.to_string())
}

/// A buyer desk's deposit gate, asked without the desk ([`Buyer::deposit_gate`]).
pub struct DepositGate<P: Post> {
    rpc: std::sync::Arc<Rpc<P>>,
    network: String,
    #[cfg(test)]
    hooks: super::pin::testing::Hooks,
}

impl<P: Post> DepositGate<P> {
    /// [`super::pin::deposits_allowed`] for the desk's network, warming its caches.
    pub fn check(&self) -> super::pin::Deposits {
        #[cfg(test)]
        return self.hooks.around(|| super::pin::deposits_allowed(self.rpc.as_ref(), &self.network));
        #[cfg(not(test))]
        super::pin::deposits_allowed(self.rpc.as_ref(), &self.network)
    }
}

/// The buyer's payment-channel desk.
pub struct Buyer<P: Post> {
    wallet: Wallet,
    /// The network and token this buyer pays in: an offer for any other is refused.
    network: String,
    asset: Address,
    voucher_signer: Address,
    /// Shared with [`DepositGate`]s, which ask the deposit gate without this desk's lock (N14).
    rpc: std::sync::Arc<Rpc<P>>,
    /// Seller (its libp2p id) → its channel.
    channels: BTreeMap<String, Open>,
    /// Seller → an open not yet confirmed on chain.
    pending: BTreeMap<String, PendingOpen>,
    /// Records this desk doesn't act on (another network's, or unreadable), written back as read.
    aside_channels: Vec<Value>,
    aside_pending: Vec<Value>,
    state: Option<PathBuf>,
    limits: Limits,
    /// This node's clock (Unix ms); a test sets its own.
    pub(crate) clock: fn() -> u64,
    /// When [`Self::look_after`] last read the chain for channels this desk isn't leaving (Unix ms).
    swept_ms: u64,
    /// Leaves whose finish failed: (how many times running, not before) (N9), by seller.
    finish_backoff: BTreeMap<String, (u32, u64)>,
    /// The stable code of the last deposit refused by the program pin or the signed list
    /// ([`super::pin::Refusal::code`]), for the gateway's answer.
    last_pause: Option<&'static str>,
    /// Tests: the pin and list hooks of the thread this desk was made on.
    #[cfg(test)]
    gate_hooks: super::pin::testing::Hooks,
    /// Tests: the compute limit the next open asks, once (to have it run out on a test chain).
    #[cfg(test)]
    pub(crate) next_open_units: Option<u32>,
    /// Tests: every open this desk built (its channel, the compute limit it asked), in order.
    #[cfg(test)]
    pub(crate) built_opens: Vec<(Address, u32)>,
    /// Tests: how many slots before now the next open names, once.
    #[cfg(test)]
    pub(crate) next_open_slot_back: u64,
}

impl<P: Post> Buyer<P> {
    /// A buyer desk paying from `wallet`, its vouchers signed by `voucher_signer`'s key (the node
    /// identity), reading the chain through `rpc`, saving to `state` (and taking back what is there).
    /// It pays only in `asset` on `network` (the network its RPC endpoint is on), under that
    /// network's [`Limits`] (see [`Self::with_limits`]). Opens left pending by an earlier run are
    /// looked for on chain at once ([`Self::resolve`]); one that can't be decided yet stays pending.
    ///
    /// The RPC client is pinned to `network` (G1) unless it already is; pinned to another, or an
    /// endpoint on another network, is an error.
    pub fn new(wallet: Wallet, voucher_signer: Address, rpc: Rpc<P>, state: Option<PathBuf>, network: String, asset: Address) -> Result<Buyer<P>, String> {
        match rpc.network() {
            None => rpc.pin_network(&network)?,
            Some(n) if n != network => return Err(format!("the RPC client is pinned to {}, not {}", svm::network_name(&n), svm::network_name(&network))),
            Some(_) => {}
        }
        let limits = Limits::for_network(&network);
        let mut buyer = Buyer {
            wallet,
            network,
            asset,
            voucher_signer,
            rpc: std::sync::Arc::new(rpc),
            channels: BTreeMap::new(),
            pending: BTreeMap::new(),
            aside_channels: Vec::new(),
            aside_pending: Vec::new(),
            state,
            limits,
            clock: now_unix_ms,
            swept_ms: 0,
            finish_backoff: BTreeMap::new(),
            last_pause: None,
            #[cfg(test)]
            gate_hooks: super::pin::testing::Hooks::of_this_thread(),
            #[cfg(test)]
            next_open_units: None,
            #[cfg(test)]
            built_opens: Vec::new(),
            #[cfg(test)]
            next_open_slot_back: 0,
        };
        buyer.load()?;
        let pending: Vec<String> = buyer.pending.keys().cloned().collect();
        for seller in pending {
            match buyer.resolve(&seller) {
                Ok(outcome) => tracing::info!(seller = %seller, ?outcome, "an open left pending by the last run, looked for on chain"),
                Err(e) => tracing::warn!(seller = %seller, error = %e, "an open left pending by the last run couldn't be looked for yet; kept"),
            }
        }
        Ok(buyer)
    }

    /// Set the limits given in `limits` (the `--channel-max-deposit` style settings); each left
    /// `None` keeps the network's default (L6, review 23 Dec). On mainnet none may be above the
    /// beta's ([`Limits::for_network`]): a larger one is that.
    pub fn with_limits(mut self, limits: Limits) -> Self {
        let beta = Limits::for_network(&self.network);
        let pick = |given: Option<u64>, default: Option<u64>| match (given, default) {
            (Some(g), Some(cap)) if self.network == svm::NETWORK_MAINNET => Some(g.min(cap)),
            (Some(g), _) => Some(g),
            (None, d) => d,
        };
        self.limits = Limits {
            max_channel_deposit: pick(limits.max_channel_deposit, beta.max_channel_deposit),
            max_wallet_deposit: pick(limits.max_wallet_deposit, beta.max_wallet_deposit),
            max_answer_charge: pick(limits.max_answer_charge, beta.max_answer_charge),
            max_price_per_mtok: pick(limits.max_price_per_mtok, beta.max_price_per_mtok),
            max_grace_secs: pick(limits.max_grace_secs, beta.max_grace_secs),
        };
        self
    }

    pub fn limits(&self) -> Limits {
        self.limits
    }

    pub fn network(&self) -> &str {
        &self.network
    }

    pub fn wallet(&self) -> Address {
        self.wallet.address()
    }

    /// How many records in the state file belong to another network (or couldn't be read): kept
    /// as they are, never acted on here.
    pub fn records_set_aside(&self) -> usize {
        self.aside_channels.len() + self.aside_pending.len()
    }

    fn load(&mut self) -> Result<(), String> {
        let Some(path) = &self.state else { return Ok(()) };
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(format!("can't read {}: {e}", path.display())),
        };
        let saved: SavedState = serde_json::from_str(&text).map_err(|e| format!("{} isn't a payment-channel state file: {e}", path.display()))?;
        if saved.version != STATE_VERSION && saved.version != 1 {
            return Err(format!("{} is of a version this build doesn't read ({})", path.display(), saved.version));
        }
        let network_of = |v: &Value| v.pointer("/requirements/network").and_then(Value::as_str).map(str::to_string);
        for raw in saved.channels {
            if network_of(&raw).as_deref() != Some(self.network.as_str()) {
                self.aside_channels.push(raw);
                continue;
            }
            let restored = serde_json::from_value::<SavedChannel>(raw.clone()).ok().and_then(|c| {
                let terms = c.requirements.check().ok()?;
                let n = |t: &str| parse_amount(t).unwrap_or(0);
                let channel = BuyerChannel::restore(&terms, c.channel_config, n(&c.deposit), n(&c.confirmed), n(&c.signed)).ok()?;
                Some((c.seller, Open { requirements: c.requirements, terms, channel, pins: c.pins, leaving: c.leaving, missing: c.missing, unsure_top_up: c.unsure_top_up }))
            });
            match restored {
                Some((seller, open)) if !self.channels.contains_key(&seller) => {
                    self.channels.insert(seller, open);
                }
                _ => self.aside_channels.push(raw),
            }
        }
        for raw in saved.pending {
            if network_of(&raw).as_deref() != Some(self.network.as_str()) {
                self.aside_pending.push(raw);
                continue;
            }
            let restored = serde_json::from_value::<SavedPending>(raw.clone()).ok().and_then(|p| {
                let terms = p.requirements.check().ok()?;
                p.channel_config.check(&terms).ok()?;
                let amount = parse_amount(&p.amount)?;
                Some((p.seller, PendingOpen { requirements: p.requirements, terms, config: p.channel_config, amount, created_ms: p.created_ms, pins: p.pins, last_valid_block_height: p.last_valid_block_height }))
            });
            match restored {
                Some((seller, p)) if !self.pending.contains_key(&seller) => {
                    self.pending.insert(seller, p);
                }
                _ => self.aside_pending.push(raw),
            }
        }
        if self.records_set_aside() > 0 {
            tracing::warn!(file = %path.display(), kept = self.records_set_aside(), network = %self.network,
                "the payment-channel state file holds records of another network (or unreadable ones): kept as they are, not used here");
        }
        Ok(())
    }

    fn save(&self) -> Result<(), String> {
        let Some(path) = &self.state else { return Ok(()) };
        let mut channels: Vec<Value> = self
            .channels
            .iter()
            .map(|(seller, o)| {
                let (confirmed, signed) = o.channel.counts();
                serde_json::to_value(SavedChannel {
                    seller: seller.clone(),
                    requirements: o.requirements.clone(),
                    channel_config: o.channel.config.clone(),
                    deposit: o.channel.deposit.to_string(),
                    confirmed: confirmed.to_string(),
                    signed: signed.to_string(),
                    pins: o.pins.clone(),
                    leaving: o.leaving,
                    missing: o.missing,
                    unsure_top_up: o.unsure_top_up,
                })
                .expect("serializable")
            })
            .collect();
        channels.extend(self.aside_channels.iter().cloned());
        let mut pending: Vec<Value> = self
            .pending
            .iter()
            .map(|(seller, p)| {
                serde_json::to_value(SavedPending {
                    seller: seller.clone(),
                    requirements: p.requirements.clone(),
                    channel_config: p.config.clone(),
                    amount: p.amount.to_string(),
                    created_ms: p.created_ms,
                    pins: p.pins.clone(),
                    last_valid_block_height: p.last_valid_block_height,
                })
                    .expect("serializable")
            })
            .collect();
        pending.extend(self.aside_pending.iter().cloned());
        let text = serde_json::to_string_pretty(&SavedState { version: STATE_VERSION, network: Some(self.network.clone()), channels, pending }).expect("serializable");
        super::write_state_file(path, &text).map_err(|e| format!("can't save {}: {e}", path.display()))
    }

    fn view_of(&self, seller: &str, o: &Open) -> ChannelView {
        let state = if o.missing.is_some() {
            "closing"
        } else if o.leaving.is_some() {
            "leaving"
        } else {
            "open"
        };
        ChannelView {
            seller: seller.into(),
            channel: o.channel.id.to_string(),
            deposit: o.channel.deposit,
            spent: o.channel.confirmed(),
            remaining: o.channel.remaining(),
            at_risk: o.channel.at_risk(),
            claimed: None,
            state,
            network: self.network.clone(),
            grace_secs: u64::from(o.terms.withdraw_delay),
            leave_ends_at: o.leaving.map(|l| l.ends_at),
            pinned_prices: o.pins.clone().unwrap_or_default(),
        }
    }

    fn pending_view(&self, seller: &str, p: &PendingOpen) -> ChannelView {
        ChannelView {
            seller: seller.into(),
            channel: p.config.check(&p.terms).map(|c| c.id.to_string()).unwrap_or_default(),
            deposit: p.amount,
            spent: 0,
            remaining: p.amount,
            at_risk: 0,
            claimed: None,
            state: "opening",
            network: self.network.clone(),
            grace_secs: u64::from(p.terms.withdraw_delay),
            leave_ends_at: None,
            pinned_prices: p.pins.clone().unwrap_or_default(),
        }
    }

    /// The channel with `seller`, if there is one (an open still pending isn't one yet).
    pub fn view(&self, seller: &str) -> Option<ChannelView> {
        Some(self.view_of(seller, self.channels.get(seller)?))
    }

    /// Every channel, and every open still pending (`state: "opening"`).
    pub fn views(&self) -> Vec<ChannelView> {
        let mut all: Vec<ChannelView> = self.channels.iter().map(|(s, o)| self.view_of(s, o)).collect();
        all.extend(self.pending.iter().filter(|(s, _)| !self.channels.contains_key(*s)).map(|(s, p)| self.pending_view(s, p)));
        all
    }

    /// [`Self::views`], each with what its seller has claimed on chain so far, read now (`None` for
    /// a channel that couldn't be read). One chain read per channel. A deposit the chain shows
    /// larger than the record (a top-up whose answer was lost) is adopted.
    pub fn views_with_claims(&mut self) -> Vec<ChannelView> {
        let sellers: Vec<String> = self.channels.keys().cloned().collect();
        let mut out = Vec::new();
        let mut changed = false;
        for seller in sellers {
            let id = self.channels[&seller].channel.id;
            let read = self.rpc.channel(&id).ok().flatten();
            if let Some(account) = read {
                changed |= self.adopt_larger_deposit(&seller, &account);
            }
            let mut v = self.view(&seller).expect("listed");
            v.claimed = read.map(|c| c.settled);
            out.push(v);
        }
        if changed {
            let _ = self.save();
        }
        out.extend(self.pending.iter().filter(|(s, _)| !self.channels.contains_key(*s)).map(|(s, p)| self.pending_view(s, p)));
        out
    }

    /// The chain holds more in `seller`'s open channel than the record: the buyer's own top-up,
    /// whose answer was lost. Only the buyer can add to its channel, so the chain's figure is taken.
    fn adopt_larger_deposit(&mut self, seller: &str, account: &svm::Channel) -> bool {
        let Some(o) = self.channels.get_mut(seller) else { return false };
        if account.status != ChannelStatus::Open || account.deposit <= o.channel.deposit || account.seeds().payer != self.wallet.address() {
            return false;
        }
        let more = account.deposit - o.channel.deposit;
        tracing::info!(seller = %seller, more, "the chain holds more in the channel than counted (a top-up whose answer was lost): taken");
        o.channel.topped_up(more);
        o.unsure_top_up = None;
        true
    }

    /// Whether this buyer pays `seller` under `requirements` from a channel (its channel was opened
    /// under that offer, and isn't being left or closed).
    pub fn pays(&self, seller: &str, requirements: &Requirements) -> bool {
        self.channels.get(seller).is_some_and(|o| o.requirements == *requirements && o.leaving.is_none() && o.missing.is_none())
    }

    /// What all of this wallet's channels hold, with its pending opens.
    fn held_in_all(&self) -> u64 {
        self.channels
            .values()
            .map(|o| o.channel.deposit.saturating_add(o.unsure_top_up.map_or(0, |u| u.amount)))
            .chain(self.pending.values().map(|p| p.amount))
            .fold(0u64, u64::saturating_add)
    }

    /// What a refusal over a cap adds about it: on mainnet the caps are the network's own, while
    /// payment channels are experimental (owner, 25 Dec); elsewhere a limit is this node's own
    /// setting, and nothing is added.
    fn cap_scope(&self) -> &'static str {
        if self.network == svm::NETWORK_MAINNET {
            " on mainnet while payment channels are experimental"
        } else {
            ""
        }
    }

    /// B4: the caps on what a channel, and all of them, may hold.
    fn check_caps(&self, already_in_channel: u64, amount: u64) -> Result<(), String> {
        if let Some(max) = self.limits.max_channel_deposit {
            let after = already_in_channel.saturating_add(amount);
            if after > max {
                return Err(if already_in_channel == 0 {
                    format!("a channel may hold at most {} USDC{}; this deposit is {}", usdc(max), self.cap_scope(), usdc(amount))
                } else {
                    format!("a channel may hold at most {} USDC{}; it holds {} and this top-up would make it {}", usdc(max), self.cap_scope(), usdc(already_in_channel), usdc(after))
                });
            }
        }
        if let Some(max) = self.limits.max_wallet_deposit {
            let held = self.held_in_all();
            let after = held.saturating_add(amount);
            if after > max {
                return Err(format!("this wallet's channels may hold at most {} USDC together{}; they hold {} and this deposit would make it {}", usdc(max), self.cap_scope(), usdc(held), usdc(after)));
            }
        }
        Ok(())
    }

    /// Whether this desk's network takes new deposits now ([`super::pin::deposits_allowed`]). Only
    /// deposits ask it: claims, closes, leaving and refunds never do.
    fn deposits_allowed(&mut self) -> Result<(), String> {
        #[cfg(test)]
        let answer = self.gate_hooks.around(|| super::pin::deposits_allowed(self.rpc.as_ref(), &self.network));
        #[cfg(not(test))]
        let answer = super::pin::deposits_allowed(self.rpc.as_ref(), &self.network);
        match answer {
            super::pin::Deposits::Allowed => Ok(()),
            super::pin::Deposits::Refused(r) => {
                self.last_pause = Some(r.code());
                Err(r.to_string())
            }
        }
    }

    /// What asks this desk's deposit gate without holding the desk (N14, review 24 Dec): the
    /// consumer asks it once before taking the buyer's lock, so a slow list fetch or pin read (up
    /// to about 5 s) doesn't hold up the answers being paid meanwhile. The check made under the
    /// lock ([`Self::deposit_pinned`]) stays the one that counts; after this one it is a cache hit.
    pub fn deposit_gate(&self) -> DepositGate<P> {
        DepositGate {
            rpc: std::sync::Arc::clone(&self.rpc),
            network: self.network.clone(),
            #[cfg(test)]
            hooks: self.gate_hooks.clone(),
        }
    }

    /// The slot an open names: the chain's now (a test may name an older one, to have its channel
    /// pass the program's open-slot window sooner).
    fn open_slot(&mut self) -> Result<u64, String> {
        let slot = self.rpc.slot()?;
        #[cfg(test)]
        let slot = slot.saturating_sub(std::mem::take(&mut self.next_open_slot_back));
        Ok(slot)
    }

    /// The compute limit an open (`open`) or top-up this desk builds asks.
    #[cfg(not(test))]
    fn setup_units(&mut self, _open: bool) -> u32 {
        program::OPEN_COMPUTE_UNITS
    }
    #[cfg(test)]
    fn setup_units(&mut self, open: bool) -> u32 {
        open.then(|| self.next_open_units.take()).flatten().unwrap_or(program::OPEN_COMPUTE_UNITS)
    }

    /// The stable code of the last deposit the program pin or the signed list refused (for example
    /// `program_changed:authority`, `list_stale`, `deposits_stopped`), taken once.
    pub fn take_pause_code(&mut self) -> Option<&'static str> {
        self.last_pause.take()
    }

    /// Build and sign a deposit into a channel with `seller` under its offer `requirements`: an
    /// open with `amount` in it when there is no channel yet, else a top-up of `amount`. Its
    /// prices aren't pinned: see [`Self::deposit_pinned`].
    pub fn deposit(&mut self, seller: &str, requirements: &Requirements, amount: u64) -> Result<PendingDeposit, String> {
        self.deposit_pinned(seller, requirements, amount, None)
    }

    /// [`Self::deposit`], pinning each model's price in `pins` (as the seller quotes it now) to the
    /// channel if this is an open. Checked first, before anything is read or signed: the offer is
    /// one this build takes (buyer-signed vouchers, this network and token), the caps ([`Limits`]:
    /// what a channel and all of them may hold, the grace period, the prices). Then that the amount
    /// is at least the seller's minimum for an open and the wallet holds it. An open is saved
    /// (pending) before it is returned, so the channel can be found again whatever the seller says.
    pub fn deposit_pinned(&mut self, seller: &str, requirements: &Requirements, amount: u64, pins: Option<BTreeMap<String, PinnedPrice>>) -> Result<PendingDeposit, String> {
        // G4 and the stop switch, first: the signed list, then (mainnet) the program pin. A refusal
        // is [`super::pin::PAUSED`]'s sentence; nothing past it is read or signed.
        self.deposits_allowed()?;
        let terms = requirements.check().map_err(|r| r.to_string())?;
        if terms.server_signs {
            return Err("that seller wants to sign the vouchers itself; this build doesn't allow it".into());
        }
        if terms.amount == 0 && requirements.extra.pricing.as_deref() != Some(super::wire::PRICING_PER_TOKEN) {
            return Err("that offer asks nothing per request and doesn't say how it prices: not one this node pays from a channel".into());
        }
        if terms.amount != 0 {
            return Err("that seller is paid a fixed amount before each request; this node pays per token after each answer".into());
        }
        if requirements.network != self.network || terms.asset != self.asset {
            return Err(format!("that seller is paid in {} on {}; this node pays in {} on {}", terms.asset, requirements.network, self.asset, self.network));
        }
        if amount == 0 {
            return Err("a deposit of nothing".into());
        }
        if self.pending.contains_key(seller) {
            return Err("an open with that seller is still being confirmed on chain: wait for it".into());
        }
        let existing = match self.channels.get(seller) {
            Some(o) if o.requirements == *requirements => {
                if o.leaving.is_some() || o.missing.is_some() {
                    return Err("that channel is being closed: it takes no more deposits".into());
                }
                if o.unsure_top_up.is_some() {
                    return Err("a top-up of that channel is still being confirmed on chain: wait for it".into());
                }
                Some(o.channel.deposit)
            }
            Some(_) => return Err("the channel with that seller was opened under another offer: close it first".into()),
            None => None,
        };
        self.check_caps(existing.unwrap_or(0), amount)?;
        let pins = match existing {
            Some(_) => None,
            None => {
                if let Some(max) = self.limits.max_grace_secs {
                    if u64::from(terms.withdraw_delay) > max {
                        return Err(format!(
                            "that provider asks a grace period of {} hours before a buyer can leave on its own; at most {} hours is allowed{}",
                            u64::from(terms.withdraw_delay).div_ceil(3_600),
                            max / 3_600,
                            self.cap_scope()
                        ));
                    }
                }
                match (pins, self.limits.max_price_per_mtok) {
                    (Some(p), Some(max)) if !p.is_empty() => {
                        let within: BTreeMap<String, PinnedPrice> = p.into_iter().filter(|(_, v)| v.input_micros <= max && v.output_micros <= max).collect();
                        if within.is_empty() {
                            return Err(format!("that provider's prices are above the cap of {} USDC per million tokens{}", usdc(max), self.cap_scope()));
                        }
                        Some(within)
                    }
                    (p, _) => p,
                }
            }
        };
        let balance = self.rpc.token_account(&svm::associated_token_account(&self.wallet.address(), &terms.asset, &terms.token_program))?.map_or(0, |t| t.2);
        if balance < amount {
            return Err(format!("the wallet holds {balance} of that token; the deposit is {amount}"));
        }
        let nonce = hex::encode(rand::random::<[u8; 16]>());
        let blockhash = self.rpc.blockhash()?;
        let (config, setup, opening) = match existing {
            Some(_) => (self.channels[seller].channel.config.clone(), Setup::TopUp { amount }, None),
            None => {
                if terms.min_deposit.is_some_and(|m| amount < m) {
                    let least = terms.min_deposit.unwrap_or(0);
                    let is_usdc = [svm::USDC_MAINNET, svm::USDC_DEVNET].iter().any(|u| Address::parse(u).is_ok_and(|a| a == terms.asset));
                    return Err(if is_usdc { format!("that seller opens channels with at least {} USDC", usdc(least)) } else { format!("that seller opens channels with at least {least} of the token's smallest unit") });
                }
                let open_slot = self.open_slot()?;
                let config = ChannelConfig::for_terms(&terms, &self.wallet.address(), &self.voucher_signer, rand::random(), open_slot);
                (config.clone(), Setup::Open { deposit: amount }, Some((requirements.clone(), terms.clone(), config)))
            }
        };
        let checked = config.check(&terms).map_err(|r| r.to_string())?;
        let units = self.setup_units(opening.is_some());
        #[cfg(test)]
        if opening.is_some() {
            self.built_opens.push((checked.id, units));
        }
        let mut tx = Transaction::unsigned(program::setup_message_with(&terms, &checked, setup, &nonce, blockhash.hash, units)?);
        // B2: the open's record (its salt and slot find the channel again) is on disk before the
        // signed deposit exists.
        if let Some((requirements, terms, config)) = &opening {
            self.pending.insert(seller.into(), PendingOpen { requirements: requirements.clone(), terms: terms.clone(), config: config.clone(), amount, created_ms: (self.clock)(), pins, last_valid_block_height: Some(blockhash.last_valid_block_height) });
            if let Err(e) = self.save() {
                self.pending.remove(seller);
                return Err(e);
            }
        }
        // M4: a top-up's amount is held (and the channel takes no other deposit) from before it is
        // signed until the chain settles it.
        if opening.is_none() {
            let held = UnsureTopUp { amount, since_ms: (self.clock)(), last_valid_block_height: Some(blockhash.last_valid_block_height) };
            self.channels.get_mut(seller).expect("an existing channel").unsure_top_up = Some(held);
            if let Err(e) = self.save() {
                self.channels.get_mut(seller).expect("an existing channel").unsure_top_up = None;
                return Err(e);
            }
        }
        tx.sign(self.wallet.key())?;
        let payload = PaymentPayload {
            x402_version: X402_VERSION,
            accepted: requirements.clone(),
            payload: Payload::Deposit { channel_config: config, voucher: None, authorization: None, deposit: Deposit { amount: amount.to_string(), transaction: tx.to_base64() } },
        };
        Ok(PendingDeposit { seller: seller.into(), payload, amount, opening })
    }

    /// The seller's answer to a deposit. On success the chain is read to confirm it: the channel
    /// holds what this buyer thinks, and is open. Anything else is an error, and the deposit is
    /// still looked for: an open stays pending ([`Self::resolve`]), and a top-up is watched for
    /// ([`Self::look_after`]); a seller's "failed" doesn't mean it wasn't sent.
    pub fn deposited(&mut self, pending: PendingDeposit, answer: &SettlementResponse) -> Result<ChannelView, String> {
        // A top-up that isn't confirmed keeps its hold (set when it was signed) until the chain
        // settles it ([`Self::resolve`]).
        self.confirm_deposit(&pending, answer)
    }

    fn confirm_deposit(&mut self, pending: &PendingDeposit, answer: &SettlementResponse) -> Result<ChannelView, String> {
        if !answer.success {
            // P3-3 (devnet run, 24 Dec): a top-up the seller refused before it signed or sent
            // anything (its code says so: not a failed send, `settlement_simulation`, nor one sent and
            // unconfirmed) releases its hold now, so the next top-up isn't refused as "still being
            // confirmed". A seller that lied about it could at most land one top-up past the caps,
            // into the buyer's own channel, which the buyer takes back by closing it.
            let refused_as = answer.error_reason.as_deref().and_then(|r| r.split_once(':')).map(|(c, _)| c.trim());
            let before_sending = refused_as.is_some_and(|c| c != code::SETTLEMENT_SIMULATION && c != code::DEPOSIT_SENT_UNCONFIRMED);
            if pending.opening.is_none() && before_sending {
                if let Some(o) = self.channels.get_mut(&pending.seller) {
                    if o.unsure_top_up.is_some_and(|u| u.amount == pending.amount) {
                        o.unsure_top_up = None;
                        self.save()?;
                    }
                }
            }
            return Err(answer.error_reason.clone().unwrap_or_else(|| "the seller refused the deposit".into()));
        }
        let seller = pending.seller.clone();
        // A top-up the round already found on chain (its hold gone, the deposit taken) is that deposit.
        let adopted = pending.opening.is_none() && self.channels.get(&seller).is_some_and(|o| o.unsure_top_up.is_none());
        let expected = match &pending.opening {
            Some(_) => pending.amount,
            None if adopted => self.channels[&seller].channel.deposit,
            None => self.channels.get(&seller).ok_or("no channel with that seller")?.channel.deposit + pending.amount,
        };
        let config = match &pending.opening {
            Some((_, terms, config)) => config.check(terms).map_err(|r| r.to_string())?,
            None => {
                let o = &self.channels[&seller];
                o.channel.config.check(&o.terms).map_err(|r| r.to_string())?
            }
        };
        let account = self.rpc.channel(&config.id)?.ok_or("the seller says it sent the deposit, but the channel isn't on chain")?;
        if account.status != ChannelStatus::Open || account.deposit != expected || account.seeds() != config.seeds {
            return Err(format!("the chain shows the channel with {} in it, not {expected}", account.deposit));
        }
        match &pending.opening {
            Some((requirements, terms, config)) => {
                let channel = BuyerChannel::new(terms, config.clone(), pending.amount).map_err(|r| r.to_string())?;
                let pins = self.pending.remove(&seller).and_then(|p| p.pins);
                self.channels.insert(seller.clone(), Open { requirements: requirements.clone(), terms: terms.clone(), channel, pins, leaving: None, missing: None, unsure_top_up: None });
            }
            None => {
                let o = self.channels.get_mut(&seller).expect("checked above");
                if !adopted {
                    o.channel.topped_up(pending.amount);
                }
                o.unsure_top_up = None;
            }
        }
        self.save()?;
        Ok(self.view(&seller).expect("just added"))
    }

    /// Settle what isn't known of a deposit with `seller` from the chain alone (B2): an open still
    /// pending is adopted when its channel is there (whatever state it is in, so its money can be
    /// taken back), and dropped only once the chain can no longer take it (its open slot is past
    /// the program's window) and still doesn't have it, read from a node shown to be on this
    /// network. A top-up whose answer was lost is adopted when the chain shows it.
    pub fn resolve(&mut self, seller: &str) -> Result<Resolved, String> {
        if let Some(p) = self.pending.get(seller) {
            let config = p.config.check(&p.terms).map_err(|r| r.to_string())?;
            // Review 8 (R8-3): the finalized height and the slot first, then the channel, as the
            // top-up path does: a channel read after them can't be older than they are, so a node
            // catching up between the reads can't make an open that landed look dropped (the
            // compute retry would then sign a second deposit). Their errors count only where they
            // are used.
            let height = p.last_valid_block_height.map(|_| self.rpc.block_height("finalized"));
            let slot = self.rpc.slot();
            return match self.rpc.channel(&config.id)? {
                Some(account) if account.seeds() == config.seeds => {
                    let p = self.pending.remove(seller).expect("read above");
                    if account.status == ChannelStatus::Distributed {
                        // Closed and refunded already (by its seller): nothing of the buyer's is in it.
                        self.save()?;
                        return Ok(Resolved::Dropped);
                    }
                    // Nothing was paid from it yet (it wasn't on record); what its seller has settled,
                    // if anything, counts as spent.
                    let channel = BuyerChannel::restore(&p.terms, p.config.clone(), account.deposit, account.settled, account.settled).map_err(|r| r.to_string())?;
                    let leaving = match account.status {
                        ChannelStatus::Closing => Some(Leaving { requested_ms: (self.clock)(), ends_at: account.closure_started_at + i64::from(account.grace_period), seen: false }),
                        ChannelStatus::Sealed => Some(Leaving { requested_ms: (self.clock)(), ends_at: 0, seen: false }),
                        _ => None,
                    };
                    self.channels.insert(seller.into(), Open { requirements: p.requirements, terms: p.terms, channel, pins: p.pins, leaving, missing: None, unsure_top_up: None });
                    self.save()?;
                    tracing::info!(seller = %seller, channel = %config.id, deposit = account.deposit, "found on chain an open whose answer was lost: taken");
                    Ok(Resolved::Adopted(self.view(seller).expect("just added")))
                }
                Some(_) => Err("an account at the channel's address isn't the channel this buyer described".into()),
                None => {
                    // It can't land once its blockhash's life is over for good (the finalized block
                    // height past it), nor, whatever the blockhash, once its open slot is past the
                    // program's window.
                    let blockhash_over = match (p.last_valid_block_height, height) {
                        (Some(h), Some(read)) => read? > h,
                        _ => false,
                    };
                    let slot = slot?;
                    let last = p.config.open_slot.saturating_add(svm::OPEN_SLOT_WINDOW).saturating_add(OPEN_EXPIRY_MARGIN_SLOTS);
                    if !blockhash_over && slot <= last {
                        let until = p.last_valid_block_height.map_or_else(|| format!("slot {last}"), |h| format!("block height {h}"));
                        return Ok(Resolved::Waiting(format!("the open can still land until {until}")));
                    }
                    if !self.network_matches()? {
                        return Ok(Resolved::Waiting("the chain node doesn't show this network's token: not dropping anything on its word".into()));
                    }
                    self.pending.remove(seller);
                    self.save()?;
                    tracing::info!(seller = %seller, channel = %config.id, "an open that never landed, past the slot the chain could take it: dropped");
                    Ok(Resolved::Dropped)
                }
            };
        }
        let o = self.channels.get(seller).ok_or("no channel with that seller")?;
        let Some(unsure) = o.unsure_top_up else { return Ok(Resolved::Adopted(self.view(seller).expect("there"))) };
        let id = o.channel.id;
        // The height first, then the channel: a channel read after the height can't be older than it.
        let expired = match unsure.last_valid_block_height {
            Some(h) => self.rpc.block_height("finalized")? > h,
            None => false,
        };
        let account = self.rpc.channel(&id)?;
        if let Some(account) = account {
            if self.adopt_larger_deposit(seller, &account) {
                self.save()?;
                return Ok(Resolved::Adopted(self.view(seller).expect("there")));
            }
        }
        if (expired && self.network_matches()?) || (self.clock)().saturating_sub(unsure.since_ms) > TOP_UP_LOOK_MS {
            self.channels.get_mut(seller).expect("there").unsure_top_up = None;
            self.save()?;
            return Ok(Resolved::Dropped);
        }
        Ok(Resolved::Waiting("the top-up isn't on chain (yet)".into()))
    }

    /// Whether the chain node is on this buyer's network, as far as can be told: its token's mint
    /// is there, owned by a token program (devnet's USDC isn't on mainnet, nor mainnet's on devnet).
    /// Nothing is forgotten or dropped on a node's "not found" unless this holds.
    fn network_matches(&self) -> Result<bool, String> {
        let mint_here = self.rpc.account(&self.asset)?.is_some_and(|a| a.owner.to_string() == svm::TOKEN_PROGRAM || a.owner.to_string() == svm::TOKEN_2022_PROGRAM);
        // G1: the client is pinned to this network and a node has shown its genesis hash.
        Ok(mint_here && self.rpc.on_network(&self.network))
    }

    /// Pay for an answer from `seller` that cost `charge`: sign the voucher for everything this
    /// buyer has accepted on the channel plus it (fix round 3: so it also pays any earlier answer
    /// whose receipt was lost). Returns (the channel, the new total, the voucher's signature).
    /// Refused when there is no channel, it is being left, it doesn't hold enough, or the charge is
    /// over the answer ceiling.
    pub fn pay(&mut self, seller: &str, charge: u64, sign: VoucherSigner<'_>) -> Result<([u8; 32], u64, [u8; 64]), String> {
        let base = self.signed_of(seller).ok_or("no channel with that seller")?;
        self.pay_on(seller, base, charge, sign)
    }

    /// [`Self::pay`] on `base`, a total this buyer signed before this answer (at most its newest):
    /// for paying the same answer again after catching up with the seller's count.
    pub fn pay_on(&mut self, seller: &str, base: u64, charge: u64, sign: VoucherSigner<'_>) -> Result<([u8; 32], u64, [u8; 64]), String> {
        self.check_charge(charge)?;
        let o = self.channels.get_mut(seller).ok_or("no channel with that seller")?;
        if o.leaving.is_some() || o.missing.is_some() {
            return Err("that channel is being closed: it pays for nothing more".into());
        }
        let voucher = o.channel.pay_after(sign, base, charge)?;
        let total = parse_amount(&voucher.max_claimable_amount).ok_or("a voucher without an amount")?;
        let signature: [u8; 64] = bs58::decode(&voucher.signature).into_vec().ok().and_then(|v| v.try_into().ok()).ok_or("a voucher signature of the wrong size")?;
        let id = o.channel.id.0;
        self.save()?;
        Ok((id, total, signature))
    }

    /// B6: an answer's charge is within the ceiling for one answer.
    pub fn check_charge(&self, charge: u64) -> Result<(), String> {
        match self.limits.max_answer_charge {
            Some(max) if charge > max => Err(format!("that answer would cost {} USDC; one answer may cost at most {} USDC", usdc(charge), usdc(max))),
            _ => Ok(()),
        }
    }

    /// B6: why an answer from `seller` for `model` at `price` isn't paid (None: it may be). The
    /// price must be within the cap, and no higher than the one pinned for the model when the
    /// channel opened (or accepted since: [`Self::accept_price`]); a model with no pinned price is
    /// paid only once its price is accepted. A channel saved before prices were pinned has its
    /// first price paid as its pin ([`Self::pin_if_unpinned`]).
    pub fn price_refusal(&self, seller: &str, model: &str, price: PinnedPrice) -> Option<String> {
        if let Some(max) = self.limits.max_price_per_mtok {
            if price.input_micros > max || price.output_micros > max {
                return Some(format!("{model}'s price ({} in, {} out USDC per million tokens) is above the cap of {} USDC{}", usdc(price.input_micros), usdc(price.output_micros), usdc(max), self.cap_scope()));
            }
        }
        let o = self.channels.get(seller)?;
        let pins = o.pins.as_ref()?;
        match pins.get(model) {
            None => Some(format!("{model} had no price when the channel opened: accept its price ({} in, {} out USDC per million tokens) first", usdc(price.input_micros), usdc(price.output_micros))),
            Some(pin) if price.input_micros > pin.input_micros || price.output_micros > pin.output_micros => Some(format!(
                "{model}'s price rose to {} in, {} out USDC per million tokens since the channel opened at {} in, {} out: accept the new price first",
                usdc(price.input_micros),
                usdc(price.output_micros),
                usdc(pin.input_micros),
                usdc(pin.output_micros)
            )),
            Some(_) => None,
        }
    }

    /// A channel saved before prices were pinned takes `price` as `model`'s pin (its first price
    /// paid), within the cap.
    pub fn pin_if_unpinned(&mut self, seller: &str, model: &str, price: PinnedPrice) -> Result<(), String> {
        if let Some(why) = self.price_refusal(seller, model, price) {
            return Err(why);
        }
        let Some(o) = self.channels.get_mut(seller) else { return Ok(()) };
        if o.pins.is_none() {
            o.pins = Some(BTreeMap::from([(model.to_string(), price)]));
            self.save()?;
        }
        Ok(())
    }

    /// The buyer accepts `seller`'s price for `model` (a re-quote it was shown): it is the pin now.
    /// Within the cap only.
    pub fn accept_price(&mut self, seller: &str, model: &str, price: PinnedPrice) -> Result<ChannelView, String> {
        if let Some(max) = self.limits.max_price_per_mtok {
            if price.input_micros > max || price.output_micros > max {
                return Err(format!("that price is above the cap of {} USDC per million tokens{}", usdc(max), self.cap_scope()));
            }
        }
        let o = self.channels.get_mut(seller).ok_or("no channel with that seller")?;
        o.pins.get_or_insert_with(BTreeMap::new).insert(model.to_string(), price);
        self.save()?;
        Ok(self.view(seller).expect("there"))
    }

    /// The seller co-signed the receipt carrying the voucher for `total`: it is confirmed.
    pub fn paid(&mut self, seller: &str, total: u64) -> Result<(), String> {
        self.channels.get_mut(seller).ok_or("no channel with that seller")?.channel.confirm_paid(total)?;
        self.save()
    }

    /// The sellers whose channel holds a voucher this buyer signed and the seller hasn't
    /// acknowledged (fix round 3): a receipt that was lost, or a reply that never came.
    pub fn unacknowledged(&self) -> Vec<String> {
        self.channels.iter().filter(|(_, o)| o.leaving.is_none() && o.missing.is_none()).filter(|(_, o)| {
            let (confirmed, signed) = o.channel.counts();
            signed > confirmed
        }).map(|(s, _)| s.clone()).collect()
    }

    /// The x402 `voucher` message carrying this buyer's newest voucher on `seller`'s channel, when the
    /// seller hasn't acknowledged it (fix round 3): sent at start, on reconnecting and when a
    /// request is refused for the unpaid limit, until it is. None when there is nothing to send.
    pub fn voucher_request(&self, seller: &str, sign: VoucherSigner<'_>) -> Result<Option<PaymentPayload>, String> {
        let o = self.channels.get(seller).ok_or("no channel with that seller")?;
        Ok(o.channel.unacknowledged(sign)?.map(|voucher| PaymentPayload { x402_version: X402_VERSION, accepted: o.requirements.clone(), payload: Payload::Voucher { channel_config: o.channel.config.clone(), voucher } }))
    }

    /// The seller's answer to a voucher sent on its own: its count of the channel is confirmed up to
    /// this buyer's newest voucher; a count above it is taken only with this buyer's own voucher as
    /// proof ([`BuyerChannel::adopt`], N13).
    pub fn acknowledged(&mut self, seller: &str, answer: &SettlementResponse) -> Result<(), String> {
        if !answer.success {
            return Err(answer.error_reason.clone().unwrap_or_else(|| "the seller didn't take the voucher".into()));
        }
        let extra = answer.extra.as_ref().ok_or("the seller's answer has no count of the channel")?;
        let state = extra.channel_state.as_ref().ok_or("the seller's answer has no count of the channel")?;
        let charged = state.charged_cumulative_amount.as_deref().and_then(parse_amount).ok_or("the seller's answer has no count of the channel")?;
        let o = self.channels.get_mut(seller).ok_or("no channel with that seller")?;
        if state.channel_id != o.channel.id.to_string() {
            return Err("that answer is for another channel".into());
        }
        let signed = o.channel.counts().1;
        if charged > signed {
            let shown = extra.voucher.as_ref().ok_or("the seller counts more than this buyer signed, and shows no voucher for it")?;
            if shown.channel_id != state.channel_id {
                return Err("the voucher shown is for another channel".into());
            }
            let proof = super::wire::VoucherState { signed_max_claimable: shown.max_claimable_amount.clone(), expires_at: shown.expires_at, signature: shown.signature.clone() };
            o.channel.adopt(state, Some(&proof), None)?;
        } else {
            o.channel.confirm_paid(charged)?;
        }
        self.save()
    }

    /// What `seller` has confirmed in all on this buyer's channel with it (N2, fix round 4: what a
    /// v0.4.0 seller builds the next voucher on).
    pub fn confirmed_of(&self, seller: &str) -> Option<u64> {
        self.channels.get(seller).map(|o| o.channel.counts().0)
    }

    /// What this buyer has signed in all on `seller`'s channel (its newest voucher's total).
    pub fn signed_of(&self, seller: &str) -> Option<u64> {
        self.channels.get(seller).map(|o| o.channel.counts().1)
    }

    /// The seller says it has counted more on the channel than this buyer has confirmed (it
    /// co-signed a receipt whose reply never came back). Its figure is taken only up to a voucher
    /// this buyer signed, shown as proof ([`BuyerChannel::adopt`]).
    pub fn adopt(&mut self, seller: &str, state: &super::wire::ChannelState, proof: &super::wire::VoucherState) -> Result<(), String> {
        self.channels.get_mut(seller).ok_or("no channel with that seller")?.channel.adopt(state, Some(proof), None)?;
        self.save()
    }

    /// The x402 `refund` asking `seller` to close the channel now and return the rest. With `sign`
    /// (fix round 3), it carries this buyer's newest voucher when the seller hasn't acknowledged it,
    /// so the close claims every answer this buyer accepted.
    pub fn refund_request(&self, seller: &str, sign: Option<VoucherSigner<'_>>) -> Result<PaymentPayload, String> {
        let o = self.channels.get(seller).ok_or("no channel with that seller")?;
        let voucher = match sign {
            Some(sign) => o.channel.unacknowledged(sign)?,
            None => None,
        };
        Ok(PaymentPayload {
            x402_version: X402_VERSION,
            accepted: o.requirements.clone(),
            payload: Payload::Refund { channel_config: o.channel.config.clone(), voucher, authorization: None, transaction: None, amount: None },
        })
    }

    /// The seller's answer to a refund: on success, the channel is closed (checked on chain) and
    /// forgotten. Its transaction is confirmed first, so a node that no longer shows the channel
    /// is believed; otherwise the record is kept until reads over time agree ([`Self::look_after`]).
    pub fn refunded(&mut self, seller: &str, answer: &SettlementResponse) -> Result<(), String> {
        if !answer.success {
            return Err(answer.error_reason.clone().unwrap_or_else(|| "the seller refused to close".into()));
        }
        let landed = !answer.transaction.is_empty() && self.rpc.confirm(&answer.transaction, std::time::Duration::from_secs(5)).is_ok();
        self.forget_if_closed(seller, landed).map(|_| ())
    }

    /// Forget `seller`'s channel when the chain says it is closed: its account reads `Distributed`,
    /// or `Sealed` with the buyer's refund already taken, or it is gone right after a close this
    /// desk saw land (`closed_now`). Gone otherwise: counted as a "not found" read, and forgotten
    /// only after [`MISSING_READS`] of them, each [`MISSING_SPAN_MS`] after the one before, from a
    /// node on this network (B3). Returns whether it was forgotten.
    fn forget_if_closed(&mut self, seller: &str, closed_now: bool) -> Result<bool, String> {
        self.forget_if_closed_by(seller, closed_now, false)
    }

    /// [`Self::forget_if_closed`]; with `reads_agree`, a channel the chain shows paid out is forgotten
    /// only on the B3 rule too (N9, review 24 Dec: the sweep reads every channel unasked, so one
    /// read of a wrong or lying node mustn't lose the only copy of a live channel's salt). Its
    /// reads are kept like a "not there" read's ([`Missing`]); the channel pays nothing meanwhile.
    fn forget_if_closed_by(&mut self, seller: &str, closed_now: bool, reads_agree: bool) -> Result<bool, String> {
        let id = self.channels.get(seller).ok_or("no channel with that seller")?.channel.id;
        let forget = match self.rpc.channel(&id)? {
            Some(a) if matches!(a.status, ChannelStatus::Open | ChannelStatus::Closing) => return Err("the channel is still open on chain".into()),
            Some(a) if a.status == ChannelStatus::Sealed && a.payer_withdrawn_at == 0 && a.deposit > a.settled => return Err("the channel is sealed with the buyer's refund still in it".into()),
            Some(_) if !reads_agree || closed_now => true,
            None if closed_now => true,
            _ => {
                let now = (self.clock)();
                let matches = self.network_matches()?;
                let o = self.channels.get_mut(seller).expect("read above");
                let m = o.missing.get_or_insert(Missing { first_ms: now, last_ms: 0, reads: 0 });
                // A node on another network says nothing about this one; nor do reads in quick
                // succession (a node that lags says the same thing twice).
                if matches && (m.reads == 0 || now.saturating_sub(m.last_ms) >= MISSING_SPAN_MS) {
                    m.reads = m.reads.saturating_add(1);
                    m.last_ms = now;
                }
                let confirmed = matches && m.reads >= MISSING_READS;
                if !confirmed {
                    self.save()?;
                    return Ok(false);
                }
                true
            }
        };
        if forget {
            self.channels.remove(seller);
            self.save()?;
        }
        Ok(forget)
    }

    /// Send the buyer's own transaction (it pays alone): a fresh blockhash, a priority fee under the
    /// shared ceiling, a compute limit from a dry run, resent until it lands or its blockhash
    /// expires, rebuilt then (G2: [`Rpc::submit`]).
    fn send(&self, ixs: &[super::tx::Instruction]) -> Result<String, String> {
        self.rpc.submit(self.wallet.key(), &[], ixs, program::PRIORITY_FEE_CEILING_MICRO_LAMPORTS)
    }

    /// The SOL a wallet needs to leave a channel on its own, shown before it opens one (U8): the
    /// minimum a wallet account holds, two transactions' fees at the priority fee ceiling, and, when
    /// its USDC account is gone, that account's rent to make it again: the figure a leave itself
    /// counts ([`Self::leave_state`]; P3-4, devnet run 24 Dec: the rent was counted with the account
    /// there, 1,110,075 lamports shown against 355,600 needed). Read from the chain.
    pub fn sol_to_leave(&self) -> Result<u64, String> {
        let me = self.wallet.address();
        let token_program = match self.rpc.account(&self.asset)? {
            Some(a) => a.owner,
            None => Address::parse(svm::TOKEN_PROGRAM).expect("a constant address"),
        };
        let ata = svm::associated_token_account(&me, &self.asset, &token_program);
        let rent = match self.rpc.token_account_health(&ata, &me, &self.asset, &token_program)? {
            TokenAccountHealth::Missing => self.rpc.token_account_rent()?,
            _ => 0,
        };
        Ok(self.rpc.rent_for(0)? + rent + fee_allowance(2, LEAVE_COMPUTE_UNITS, program::PRIORITY_FEE_CEILING_MICRO_LAMPORTS))
    }

    /// Where leaving `seller`'s channel on one's own stands, read from the chain now, with the SOL
    /// the wallet needs for the steps left (B1, U8).
    pub fn leave_state(&self, seller: &str) -> Result<LeaveState, String> {
        let o = self.channels.get(seller).ok_or("no channel with that seller")?;
        let grace = u64::from(o.terms.withdraw_delay);
        let account = self.rpc.channel(&o.channel.id)?;
        let (_, now) = self.rpc.clock()?;
        let (phase, ends_at, steps) = match account {
            None => ("closed", None, 0),
            Some(a) => match a.status {
                ChannelStatus::Open => ("open", None, 2),
                ChannelStatus::Closing => {
                    let ends = a.closure_started_at + i64::from(a.grace_period);
                    (if now >= ends { "ready" } else { "waiting" }, Some(ends), 1)
                }
                ChannelStatus::Sealed if a.payer_withdrawn_at == 0 && a.deposit > a.settled => ("ready", Some(0), 1),
                _ => ("closed", None, 0),
            },
        };
        let refund = account.map_or(0, |a| a.deposit.saturating_sub(a.settled.max(o.channel.counts().1)));
        let (needed, fees, rent, minimum) = if steps == 0 { (0, 0, 0, 0) } else { self.sol_needed(&o.terms, steps)? };
        let balance = self.rpc.balance(&self.wallet.address())?;
        let token_account = match self.token_account_health(&o.terms)? {
            TokenAccountHealth::Usable => "usable",
            TokenAccountHealth::Missing => "missing",
            TokenAccountHealth::Frozen => "frozen",
            TokenAccountHealth::NotUsable => "not_usable",
        };
        Ok(LeaveState {
            provider: seller.into(),
            channel: o.channel.id.to_string(),
            phase,
            grace_secs: grace,
            ends_at,
            chain_now: Some(now),
            seconds_left: ends_at.map(|e| (e - now).max(0)),
            refund_at_least_micros: refund,
            sol_needed_lamports: needed,
            sol_balance_lamports: balance,
            sol_short_lamports: needed.saturating_sub(balance),
            fees_lamports: fees,
            rent_lamports: rent,
            account_rent_lamports: self.rpc.token_account_rent()?,
            wallet_minimum_lamports: minimum,
            token_account,
        })
    }

    /// The SOL the wallet must hold for `steps` transactions of its own: (in all, fees, the rent of
    /// its token account if that must be made, the minimum a wallet account holds). Rent is read
    /// from the chain, never assumed (it has changed: 23 Dec 2026 audit §2.5).
    ///
    /// The wallet minimum: a fee payer may not be left holding less than an empty account's rent
    /// (the runtime refuses a transaction that would leave it below that but above 0).
    fn sol_needed(&self, terms: &Terms, steps: u64) -> Result<(u64, u64, u64, u64), String> {
        let rent = match self.token_account_health(terms)? {
            TokenAccountHealth::Missing => self.rpc.token_account_rent()?,
            _ => 0,
        };
        let minimum = self.rpc.rent_for(0)?;
        let fees = fee_allowance(steps, LEAVE_COMPUTE_UNITS, program::PRIORITY_FEE_CEILING_MICRO_LAMPORTS);
        Ok((minimum + fees + rent, fees, rent, minimum))
    }

    /// The wallet's own token account for the channel's token (G6: where the refund goes).
    fn token_account_health(&self, terms: &Terms) -> Result<TokenAccountHealth, String> {
        let ata = svm::associated_token_account(&self.wallet.address(), &terms.asset, &terms.token_program);
        self.rpc.token_account_health(&ata, &self.wallet.address(), &terms.asset, &terms.token_program)
    }

    fn check_sol(&self, terms: &Terms, steps: u64) -> Result<(), String> {
        let (needed, _, rent, _) = self.sol_needed(terms, steps)?;
        let balance = self.rpc.balance(&self.wallet.address())?;
        if balance < needed {
            let rent_note = if rent > 0 { format!(", with {} SOL of rent to make its USDC account again", sol(rent)) } else { String::new() };
            return Err(format!("{NEEDS_SOL}: the wallet {} needs {} SOL{rent_note}; it holds {} SOL", self.wallet.address(), sol(needed), sol(balance)));
        }
        Ok(())
    }

    /// Leave a channel without the seller (it is gone, or won't close): ask to close on chain. The
    /// wallet pays the fee, so it needs a little SOL (checked first: [`NEEDS_SOL`]). The seller then
    /// has the grace period to claim what it is owed; after it, [`Self::finish_leaving`] takes the
    /// rest back. The leave is saved, so a restart carries on with it. Returns when that can be
    /// done (Unix seconds, on the chain's clock).
    pub fn leave(&mut self, seller: &str) -> Result<i64, String> {
        let o = self.channels.get(seller).ok_or("no channel with that seller")?;
        let (id, terms) = (o.channel.id, o.terms.clone());
        // M6: a channel the chain no longer has, or shows paid out and refunded, is forgotten (the
        // B3 rule when it is gone) rather than refused forever.
        let Some(account) = self.rpc.channel(&id)? else {
            self.forget_if_closed(seller, false)?;
            return Err("the channel isn't on chain (any more): it is forgotten once the chain confirms it is gone".into());
        };
        let ends_at = match account.status {
            ChannelStatus::Open => {
                self.check_sol(&terms, 2)?;
                // M1: the wallet's token account (where the refund goes) made again if it is gone.
                self.send(&[program::create_token_account(&self.wallet.address(), &self.wallet.address(), &terms.asset, &terms.token_program), program::request_close(&self.wallet.address(), &id)])?;
                let account = self.rpc.channel(&id)?.ok_or("the channel isn't on chain")?;
                if account.status != ChannelStatus::Closing {
                    return Err("the channel isn't closing".into());
                }
                account.closure_started_at + i64::from(account.grace_period)
            }
            ChannelStatus::Closing => account.closure_started_at + i64::from(account.grace_period),
            ChannelStatus::Sealed => 0,
            ChannelStatus::Distributed => {
                self.forget_if_closed(seller, false)?;
                return Err("the channel is already closed".into());
            }
        };
        let now = (self.clock)();
        let o = self.channels.get_mut(seller).expect("read above");
        o.leaving = Some(Leaving { requested_ms: o.leaving.map_or(now, |l| l.requested_ms), ends_at, seen: false });
        self.save()?;
        Ok(ends_at)
    }

    /// After the grace period: seal the channel and take back what wasn't claimed, with
    /// `withdraw_payer` (G6: never through a `distribute` that would send the refund to the
    /// program's treasury when the wallet's token account is gone), after making that account
    /// again if it is gone. The same transaction pays the seller what it claimed and closes the
    /// channel's token account (`distribute`, with nothing of the buyer's left in it), unless the
    /// seller's account can't take it. Anyone may send these; the wallet pays. Then the channel is
    /// forgotten.
    pub fn finish_leaving(&mut self, seller: &str) -> Result<(), String> {
        let o = self.channels.get(seller).ok_or("no channel with that seller")?;
        let (id, seeds, terms) = (o.channel.id, o.channel.config.check(&o.terms).map_err(|r| r.to_string())?.seeds, o.terms.clone());
        let Some(account) = self.rpc.channel(&id)? else { return self.forget_if_closed(seller, false).map(|_| ()) };
        // N9: a leave the sweep marked from one read, with the chain showing the channel open now,
        // is undone (this wallet never asked to close it).
        if account.status == ChannelStatus::Open && o.leaving.is_some_and(|l| l.seen) {
            if let Some(o) = self.channels.get_mut(seller) {
                o.leaving = None;
            }
            self.save()?;
            return Err(REOPENED.into());
        }
        let (_, now) = self.rpc.clock()?;
        let mut ixs = vec![program::create_token_account(&self.wallet.address(), &self.wallet.address(), &terms.asset, &terms.token_program)];
        match account.status {
            ChannelStatus::Closing if now >= account.closure_started_at + i64::from(account.grace_period) => ixs.push(program::seal(&id)),
            ChannelStatus::Closing => return Err(format!("the grace period ends in {} s", account.closure_started_at + i64::from(account.grace_period) - now)),
            ChannelStatus::Sealed if account.payer_withdrawn_at == 0 && account.deposit > account.settled => {}
            _ => return self.forget_if_closed(seller, false).map(|_| ()),
        }
        // G6: the refund goes to the wallet's token account. Gone: made again in this transaction
        // (above). Frozen, or not a plain token account of the wallet's: withdraw_payer would fail,
        // and a distribute would send the refund to the treasury; so nothing is sent until it is.
        match self.token_account_health(&terms)? {
            TokenAccountHealth::Usable | TokenAccountHealth::Missing => {}
            TokenAccountHealth::Frozen => return Err("the wallet's USDC account is frozen: the refund can't be taken back until it is thawed (nothing was sent)".into()),
            TokenAccountHealth::NotUsable => return Err("the wallet's USDC address holds something that isn't its token account: the refund can't be taken back to it (nothing was sent)".into()),
        }
        self.check_sol(&terms, 1)?;
        ixs.push(program::withdraw_payer(&seeds, &terms.token_program));
        // The seller's share, when its account can take it (else it would go to the treasury).
        let seller_owed = account.settled > account.payout_watermark;
        let pay_to_ready = !seller_owed || {
            let ata = svm::associated_token_account(&terms.pay_to, &terms.asset, &terms.token_program);
            self.rpc.token_account_health(&ata, &terms.pay_to, &terms.asset, &terms.token_program)? == TokenAccountHealth::Usable
        };
        let treasury = Address::parse(if terms.network == svm::NETWORK_DEVNET { program::TREASURY_OWNER_DEVNET } else { program::TREASURY_OWNER_MAINNET }).expect("a constant address");
        let mut with_payout = ixs.clone();
        with_payout.push(program::distribute(&seeds, &terms.pay_to, &terms.token_program, &treasury));
        // The payout rides along only if the chain would take it: its dry run (in `submit`) failing
        // leaves the refund to go alone, so nothing of the seller's can hold the buyer's money back.
        let sent = if pay_to_ready { self.send(&with_payout) } else { Err("the chain would refuse it: the seller's account can't take its payout".into()) };
        match sent {
            Ok(_) => {}
            Err(e) if e.starts_with("the chain would refuse it") => {
                self.send(&ixs)?;
            }
            Err(e) => return Err(e),
        }
        if let Some(o) = self.channels.get_mut(seller) {
            o.leaving.get_or_insert(Leaving { requested_ms: (self.clock)(), ends_at: 0, seen: false });
        }
        match self.forget_if_closed(seller, true) {
            Ok(_) => Ok(()),
            // The refund is back; only the seller's payout is left on chain (its own round does it).
            Err(_) => {
                self.channels.remove(seller);
                self.save()
            }
        }
    }

    /// Read the chain for every channel this desk isn't leaving: one its seller closed (sealed with
    /// the buyer's refund in it, which the seller holds back when this wallet's token account can't
    /// take a `distribute`) is left at once, so this round's leave step takes the refund back with
    /// `withdraw_payer`; one closing (asked from this wallet elsewhere) is left after its grace
    /// period; one paid out and refunded already is forgotten.
    fn sweep(&mut self, actions: &mut Vec<BuyerAction>) {
        let open: Vec<(String, Address)> = self.channels.iter().filter(|(_, o)| o.leaving.is_none() && o.missing.is_none()).map(|(s, o)| (s.clone(), o.channel.id)).collect();
        for (seller, id) in open {
            let account = match self.rpc.channel(&id) {
                Ok(Some(a)) => a,
                // Not there (its seller closed it and took its rent back, M6): the B3 rule confirms
                // it over three reads at least six hours apart before it is forgotten.
                Ok(None) => {
                    actions.push(match self.forget_if_closed(&seller, false) {
                        Ok(forgotten) => BuyerAction::Checked { seller, forgotten },
                        Err(error) => BuyerAction::Failed { seller, error },
                    });
                    continue;
                }
                Err(error) => {
                    actions.push(BuyerAction::Failed { seller, error });
                    continue;
                }
            };
            let ends_at = match account.status {
                ChannelStatus::Open => continue,
                ChannelStatus::Sealed if account.payer_withdrawn_at == 0 && account.deposit > account.settled => 0,
                ChannelStatus::Closing => account.closure_started_at + i64::from(account.grace_period),
                ChannelStatus::Sealed | ChannelStatus::Distributed => {
                    actions.push(match self.forget_if_closed_by(&seller, false, true) {
                        Ok(forgotten) => BuyerAction::Checked { seller, forgotten },
                        Err(error) => BuyerAction::Failed { seller, error },
                    });
                    continue;
                }
            };
            tracing::info!(provider = %seller, channel = %id, status = ?account.status, "a payment channel was closed on chain without this node leaving it: taking the rest back");
            let now = (self.clock)();
            if let Some(o) = self.channels.get_mut(&seller) {
                o.leaving = Some(Leaving { requested_ms: now, ends_at, seen: true });
            }
            if let Err(error) = self.save() {
                actions.push(BuyerAction::Failed { seller, error });
            }
        }
        self.keep_token_accounts(actions);
    }

    /// M1 (review 23 Dec): while a channel may still pay this wallet back, its token account for the
    /// channel's token stays in place. A `distribute` (which anyone may send once a channel is
    /// sealed) sends the refund to the program's treasury when that account is gone; the wallet
    /// makes it again (it pays the rent, which comes back if it closes the account later).
    fn keep_token_accounts(&mut self, actions: &mut Vec<BuyerAction>) {
        let mut kinds: Vec<(String, Terms)> = Vec::new();
        for (seller, o) in &self.channels {
            if o.missing.is_none() && !kinds.iter().any(|(_, t)| t.asset == o.terms.asset && t.token_program == o.terms.token_program) {
                kinds.push((seller.clone(), o.terms.clone()));
            }
        }
        for (seller, terms) in kinds {
            let made = match self.token_account_health(&terms) {
                Ok(TokenAccountHealth::Missing) => self.check_sol(&terms, 1).and_then(|()| self.send(&[program::create_token_account(&self.wallet.address(), &self.wallet.address(), &terms.asset, &terms.token_program)])).map(|_| ()),
                Ok(TokenAccountHealth::Usable) => continue,
                Ok(other) => Err(format!("the wallet's token account for its channels is {other:?}: a refund into it can't be paid until that is fixed")),
                Err(e) => Err(e),
            };
            match made {
                Ok(()) => tracing::info!(provider = %seller, "the wallet's token account was gone while a channel could still pay it back: made again"),
                Err(error) => actions.push(BuyerAction::Failed { seller, error }),
            }
        }
    }

    /// One round of looking after this buyer's channels from the chain, at start and every so
    /// often after (the gateway runs it): opens left pending are settled ([`Self::resolve`]), lost
    /// top-ups looked for, leaves whose grace period is over finished, and records the chain no
    /// longer shows read again before they are forgotten.
    pub fn look_after(&mut self) -> Vec<BuyerAction> {
        let mut actions = Vec::new();
        let pending: Vec<String> = self.pending.keys().cloned().collect();
        for seller in pending {
            actions.push(match self.resolve(&seller) {
                Ok(outcome) => BuyerAction::Resolved { seller, outcome },
                Err(error) => BuyerAction::Failed { seller, error },
            });
        }
        let unsure: Vec<String> = self.channels.iter().filter(|(_, o)| o.unsure_top_up.is_some()).map(|(s, _)| s.clone()).collect();
        for seller in unsure {
            actions.push(match self.resolve(&seller) {
                Ok(outcome) => BuyerAction::Resolved { seller, outcome },
                Err(error) => BuyerAction::Failed { seller, error },
            });
        }
        let now = (self.clock)();
        // Read again below: those the chain didn't show (or showed paid out) before this round. One
        // the sweep marks now has had its read for this round.
        let missing: Vec<String> = self.channels.iter().filter(|(_, o)| o.missing.is_some()).map(|(s, _)| s.clone()).collect();
        if self.swept_ms == 0 || now.saturating_sub(self.swept_ms) >= SWEEP_EVERY_MS {
            self.swept_ms = now.max(1);
            self.sweep(&mut actions);
        }
        let leaving: Vec<String> = self.channels.iter().filter(|(_, o)| o.leaving.is_some() && o.missing.is_none()).map(|(s, _)| s.clone()).collect();
        self.finish_backoff.retain(|s, _| self.channels.contains_key(s));
        for seller in leaving {
            // N9: a finish that failed waits, longer each time, before it is tried (and paid for) again.
            if self.finish_backoff.get(&seller).is_some_and(|(_, not_before)| now < *not_before) {
                continue;
            }
            let result = self.finish_leaving(&seller);
            match &result {
                Err(why) if !(why.starts_with("the grace period ends") || why.starts_with(NEEDS_SOL) || why == REOPENED) => {
                    let (n, _) = self.finish_backoff.get(&seller).copied().unwrap_or((0, 0));
                    let wait = FINISH_BACKOFF_MS.saturating_mul(1u64 << n.min(20)).min(FINISH_BACKOFF_MAX_MS);
                    self.finish_backoff.insert(seller.clone(), (n.saturating_add(1), now.saturating_add(wait)));
                }
                _ => {
                    self.finish_backoff.remove(&seller);
                }
            }
            actions.push(match result {
                Ok(()) if !self.channels.contains_key(&seller) => BuyerAction::Left { seller },
                Ok(()) => BuyerAction::StillLeaving { seller, why: "the chain no longer shows the channel; confirming".into() },
                Err(why) if why.starts_with("the grace period ends") || why.starts_with(NEEDS_SOL) => BuyerAction::StillLeaving { seller, why },
                Err(why) if why == REOPENED => BuyerAction::Checked { seller, forgotten: false },
                Err(error) => BuyerAction::Failed { seller, error },
            });
        }
        for seller in missing {
            actions.push(match self.forget_if_closed_by(&seller, false, true) {
                Ok(forgotten) => BuyerAction::Checked { seller, forgotten },
                // It is back (a node that lagged): not missing after all.
                Err(_) => {
                    if let Some(o) = self.channels.get_mut(&seller) {
                        o.missing = None;
                    }
                    let _ = self.save();
                    BuyerAction::Checked { seller, forgotten: false }
                }
            });
        }
        actions
    }
}

#[cfg(test)]
pub(crate) mod fake_chain;

#[cfg(test)]
mod chain_tests;

#[cfg(test)]
mod tests;
