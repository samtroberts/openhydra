//! The seller's side of payment channels on its node: opening the channels buyers ask for (it
//! checks, co-signs and sends their transaction, paying its fee and rent), taking each answer's
//! voucher against what the chain says, claiming what it is owed, closing channels when buyers
//! leave, and getting its rent back. What it has counted is saved to a file after every change, so
//! a restart loses nothing it can claim.
//!
//! The money stays in the channel's own account on chain until claimed; nothing here holds a
//! buyer's funds. The seller's wallet ([`Wallet`]) pays fees and rent and sits in the channel's
//! payee seat; everything a channel pays out goes to `payTo`.
//!
//! A [`Seller`] is shared by every thread of the provider. Its book is behind a lock held only
//! while it is read or changed: every call to the chain (a dry run, a send and its confirmation,
//! a read) is made outside it, so a slow chain never holds up the answers being paid meanwhile.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::ledger::{Paid, SellerBook};
use super::program::{self, Setup, Sponsoring};
use super::rpc::{Landing, Post, Rpc, TokenAccountHealth};
use super::svm::{self, Address, ChannelStatus};
use super::tx::Instruction;
use super::wallet::Wallet;
use super::wire::{code, parse_amount, ChannelConfig, ChannelState, Config, Extra, Payload, PaymentPayload, Refusal, Requirements, ResponseExtra, SettlementResponse, Terms, VoucherState, SCHEME};

/// A channel a seller knows: its id, its chain status as last read (status, deposit, settled), and
/// what the seller has counted.
pub type KnownChannel = (Address, Option<(ChannelStatus, u64, u64)>, u64);

/// The state file's format.
const STATE_VERSION: u32 = 1;
/// A channel the chain says isn't there is forgotten only after this many such reads (B3)…
pub const MISSES_TO_FORGET: u32 = 3;
/// …the first and the last at least this far apart (6 hours), and only while the RPC is shown to
/// be on this seller's network.
pub const MISS_SPAN_MS: u64 = 6 * 3_600_000;
/// Review 8 (R8-2): a channel this seller closed itself that the chain no longer shows, read twice
/// already (after its close and in the next round), is read again only this often (2 hours), and
/// once [`MISS_SPAN_MS`] has passed since it went missing: 3 reads over 6 hours suffice for the
/// miss rule, so a round's reads stay near the live channels'.
pub const KEPT_READ_EVERY_MS: u64 = 2 * 3_600_000;
/// The window the deposit rate limit counts in (B5).
const DEPOSIT_WINDOW_MS: u64 = 3_600_000;
/// The most deposits that land a seller sponsors in an hour by default (M5, N3,
/// `--channel-max-sponsored-per-hour`). Fix round 3: 60 (round 2 had 600). At most 30,000 lamports
/// of fee each (the B5 ceilings), so at most about 0.0018 SOL an hour; 1,440 deposits a day is far
/// more than a beta's buyers make (each opens once and tops up now and then, at most 6 an hour per
/// channel). It also bounds how fast fresh channels can be opened here, and so what buyers that
/// never pay can take (at most the allowance a channel, [`DEFAULT_MAX_UNPAID`]). Only deposits that
/// land (or may have) count: failed ones are limited per wallet and per buyer
/// ([`MAX_FAILED_PER_HOUR`]) and in all ([`MAX_FAILED_IN_ALL_PER_HOUR`]).
pub const DEFAULT_MAX_SPONSORED_PER_HOUR: u32 = 60;
/// Sponsored deposits that may fail after this seller signed them, an hour, from one payer wallet or
/// one buyer (voucher key) (N3, review 24 Dec): past it that wallet or buyer is refused for the rest
/// of the hour. A failed deposit cost this seller its fee.
pub const MAX_FAILED_PER_HOUR: usize = 2;
/// …and from everyone: past it, only wallets with a channel at this seller already are taken for
/// the rest of the hour, so a flood of failing deposits can't refuse this seller's own buyers.
/// Fix round 3 (F6): 600 (it was 120), so that tripping it takes 300 fresh wallet-and-key pairs an
/// hour, each with a funded USDC account at the dry run and a drain racing the send. Only deposits
/// that failed on chain after this seller signed them count (canonical, signed by their wallet:
/// [`program::check_setup_with`] passed), each wallet and key first throttled by
/// [`MAX_FAILED_PER_HOUR`]. What the cap bounds: at most 600 × 30,000 lamports, 0.018 SOL an hour of
/// fees lost to failing deposits.
pub const MAX_FAILED_IN_ALL_PER_HOUR: usize = 600;
/// The most buyer token accounts this seller makes again in its own pay-outs in an hour, in all
/// (fix round 3, F5): about 0.002 SOL each (its rent, which the buyer gets back if it closes it).
/// Fix round 4 (N6): 2 (it was 10), each only for a channel that paid this seller at least
/// [`REMAKE_MIN_EARNED`], and only while the wallet keeps its SOL reserve after the account's rent.
pub const MAX_REMADE_PER_HOUR: usize = 2;
/// What a channel must have paid this seller (its counted voucher) before this seller makes its
/// buyer's token account again in a pay-out (fix round 4, N6): 0.50 USDC, more than the account's
/// rent (about 0.002 SOL) is worth, so a drain costs its maker more than it takes.
pub const REMAKE_MIN_EARNED: u64 = 500_000;
/// The rent of a token account this seller makes, in lamports, when the chain can't be asked: 165
/// bytes at the rent-exempt minimum (Dec 2026).
pub const TOKEN_ACCOUNT_RENT_FALLBACK_LAMPORTS: u64 = 2_039_280;
/// The default early close of a channel that never paid (fix round 4, N5,
/// `--channel-idle-close-unpaid-secs`): one no voucher has paid in full, an hour after it opened, is
/// closed by this seller (its deposit back to its buyer, less any voucher it signed) and its rent comes back, instead of
/// after [`Limits::idle_close_ms`] (7 days).
pub const DEFAULT_IDLE_CLOSE_UNPAID_MS: u64 = 3_600_000;
/// The default cap on channels open that have never paid this seller (fix round 4, N5,
/// `--channel-max-open-unpaid`): 20 of [`Limits::max_open`]'s 100. Past it only buyers (wallets or
/// keys) that have paid this seller before may open one, so channels that pay always find a slot.
pub const DEFAULT_MAX_OPEN_UNPAID: usize = 20;
/// The default seller-wide write-off budget (fix round 4, `--channel-max-write-off-per-day`): 2.00
/// USDC. Fix round 5 (R5-3): what it counts is what buyers cost this seller beyond what they had
/// paid it: the part of each write-off past its key's standing, in a rolling 24 hours, plus what
/// keys owe now past their standing. A buyer's own losses up to what it paid come off its standing
/// instead, so one cheater's large write-off counts only for what it hadn't paid. Past the budget
/// no open is refused: every key's allowance is a [`DEGRADED_DIVISOR`]th of
/// `--channel-max-unpaid-new` plus its standing (a buyer keeps what it earned; new and low-history
/// buyers are served smaller answers) until the day's sum comes down.
pub const DEFAULT_MAX_WRITE_OFF_PER_DAY: u64 = 2_000_000;
/// Fix round 5 (R5-3): past the day's write-off budget, a key may owe `--channel-max-unpaid-new` / 20
/// (0.005 USDC at the default) plus its standing.
pub const DEGRADED_DIVISOR: u64 = 20;
/// Fix round 5 (R5-3): what a wallet's or a key's channels may close owing this seller in a rolling
/// 24 hours, beyond what it had paid, before this seller opens no channel for it for the rest of
/// that day: twice the default `--channel-max-unpaid-new`, so that one channel, whose key can't owe
/// more than that beyond its standing, never bars it on its own.
pub const DEFAULT_MAX_WRITE_OFF_PER_BUYER: u64 = 2 * DEFAULT_MAX_UNPAID_NEW;
/// Fix round 5 (R5-2): what a voucher key must have paid this seller (vouchers covering answers it
/// was billed, less what it closed owing) to have *standing*: it may then open channels past the cap
/// on channels that never paid ([`Limits::max_open_unpaid`]). A channel that earned this much has
/// paid (its slot, its idle clock). 0.01 USDC: more than an open's fees.
pub const MIN_STANDING: u64 = 10_000;
/// Fix round 5 (R5-3): with the slots for channels that never paid all taken, those idle this long
/// (no priced answer asked or billed) are closed in the next round, so the slots free up.
pub const PRESSURE_IDLE_CLOSE_MS: u64 = 600_000;
/// The window [`DEFAULT_MAX_WRITE_OFF_PER_DAY`] counts in.
const WRITE_OFF_WINDOW_MS: u64 = 86_400_000;
/// How many answers on one channel may be forgiven a shortfall within [`crate::prices::Price::forgiven`]
/// (fix round 4, N3): what a buyer gains from the tolerance is at most this many times it, per
/// channel (at the Mainnet Beta's price cap, 16 × 0.000802 = 0.0128 USDC). Honest pairs compute the
/// same charge from the same frames, so they differ rarely, if ever; past it a shortfall stays owed.
pub const MAX_FORGIVEN_PER_CHANNEL: u32 = 16;
/// Wallets and keys that paid this seller, kept at most (the oldest go first).
const MAX_PAID_HISTORY: usize = 20_000;
/// Answers whose bill this seller keeps apart, at most; one untouched for [`ANSWER_BILL_TTL_MS`] is
/// final (its bill stays on its channel, it just can't be re-billed).
const MAX_ANSWER_BILLS: usize = 65_536;
const ANSWER_BILL_TTL_MS: u64 = 3_600_000;
/// The most often billing alone saves the state file (fix round 4, N7): a bill within this of the
/// last save is saved by the next one, or by [`Seller::flush`] (every few seconds, and at exit).
pub const BILL_SAVE_EVERY_MS: u64 = 5_000;
/// The SOL a seller keeps for its own exits by default (fix round 3, `--channel-sol-reserve`): below
/// it, plus an open's rent, it opens no new channel (top-ups, claims and closes go on). 0.05 SOL:
/// closing each of the 100 channels it holds at most (`--channel-max-open`) is a seal-and-pay-out
/// and a reclaim, a few transactions of at most about 35,000 lamports each with the B5 priority
/// ceiling, about 0.01 SOL in all; plus [`MAX_REMADE_PER_HOUR`] buyer accounts made again, about
/// 0.02 SOL; with room to spare. The rent each open channel locks comes back at its close.
pub const DEFAULT_SOL_RESERVE_LAMPORTS: u64 = 50_000_000;
/// The default allowance (fix round 3, `--channel-max-unpaid`): the most a buyer's channel may owe
/// this seller for priced answers billed and not yet paid by a voucher, with its answers in flight
/// at their worst and the next request's worst case: 1.00 USDC (in the token's smallest unit). An
/// honest buyer pays each answer within seconds, so this is what a buyer that never pays can take
/// from one channel at most; two answers at the Mainnet Beta's per-answer cap (0.50 USDC) fit.
pub const DEFAULT_MAX_UNPAID: u64 = 1_000_000;
/// The new buyer's allowance (fix round 5, R5-2, `--channel-max-unpaid-new`): what a voucher key that
/// has paid this seller nothing may owe it, its answers in flight at their worst and the next
/// request's worst case counted: 0.10 USDC. It grows with what the key pays ([`earned_allowance`]):
/// `min(--channel-max-unpaid, this + what it paid)`, so a buyer may owe at most this plus what it has
/// paid, and a buyer that never pays takes at most this. 0.10 serves a first request of a 32,000-token
/// prompt (counted at its bound) and an 8,192-token answer at 1 USDC in and 8 USDC out per million
/// tokens; a dearer first request is refused with "lower max_tokens, or shorten the prompt", and the
/// next ones fit as the buyer pays. (Fix round 4: 0.50, one answer at a time, the full allowance after
/// one voucher of any size: review 5 found a voucher of 1 micro-USDC with nothing billed got it.)
pub const DEFAULT_MAX_UNPAID_NEW: u64 = 100_000;

/// What a voucher key with `standing` (what it has paid this seller: [`Seller::standing`]) may owe
/// this seller (fix round 5, R5-2): `min(max_unpaid, new + standing)`, each micro-USDC paid adding one
/// to what may be left unpaid. A buyer can then take at most `new` more than it ever paid.
pub fn earned_allowance(max_unpaid: u64, new: u64, standing: u64) -> u64 {
    max_unpaid.min(new.saturating_add(standing))
}

/// A key's allowance as [`Seller::allowance`] works it out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Allowance {
    /// What its channels may owe, its answers in flight at their worst and the next request's.
    pub amount: u64,
    /// What it has paid this seller ([`Seller::standing`]).
    pub standing: u64,
    /// Below `--channel-max-unpaid` (it hasn't paid enough for the whole of it yet).
    pub earned: bool,
    /// Lowered for the day's write-off budget ([`DEGRADED_DIVISOR`]).
    pub lowered: bool,
}
/// Keys a per-hour table (failures, signed deposits) keeps at most; idle ones go first.
const MAX_TRACKED_HOURLY: usize = 4_096;
/// The agent's default smallest top-up: 1 USDC (B5, `--channel-min-top-up`).
pub const DEFAULT_MIN_TOP_UP: u64 = 1_000_000;

/// Why a voucher on a channel closed or being closed is refused (fix round 6, R6-1): its close
/// claims what was counted before it, so a later one couldn't be claimed.
const CLOSED_TO_VOUCHERS: &str = "the channel is closed or being closed: a voucher on it can't be claimed any more; open a new channel to pay this provider";

/// What a seller limits, so that a buyer can't spend its SOL (B5) or its rent (N1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// The most compute and priority fee a buyer-written open or top-up may make this seller pay;
    /// its `max_micro_lamports` is also the ceiling on this seller's own priority fees (G2).
    pub sponsoring: Sponsoring,
    /// The smallest top-up taken (an open's smallest is the offer's `min_deposit`).
    pub min_top_up: u64,
    /// The most deposits (an open and its top-ups) one channel may make in an hour; each costs
    /// this seller a fee.
    pub max_deposits_per_hour: u32,
    /// The most channels open with this seller at once, each locking its rent, and the most for
    /// one buyer (its voucher key, which is its node).
    pub max_open: usize,
    pub max_open_per_peer: usize,
    /// A channel with no deposit and no paid answer for this long is closed by this seller (its
    /// payee `settle_and_seal`, then a pay-out and refund), and its rent comes back (N1). 0: never.
    pub idle_close_ms: u64,
    /// The most deposits (opens and top-ups) that land this seller sponsors in an hour, in all (M5,
    /// N3). Failed ones are limited apart ([`MAX_FAILED_PER_HOUR`], [`MAX_FAILED_IN_ALL_PER_HOUR`]).
    pub max_sponsored_per_hour: u32,
    /// Lamports this seller's wallet keeps for its own exits: no new open below it plus the open's
    /// rent ([`DEFAULT_SOL_RESERVE_LAMPORTS`]). 0: no reserve.
    pub sol_reserve: u64,
    /// A channel no voucher has paid in full (it never paid), this long after it opened, is closed by
    /// this seller, its whole deposit refunded and its rent back (fix round 4, N5,
    /// [`DEFAULT_IDLE_CLOSE_UNPAID_MS`]). 0: only [`Self::idle_close_ms`] applies.
    pub idle_close_unpaid_ms: u64,
    /// The most channels open at once that have never paid this seller (fix round 4, N5,
    /// [`DEFAULT_MAX_OPEN_UNPAID`]): past it only wallets and keys that paid before may open one.
    pub max_open_unpaid: usize,
    /// What buyers without standing may cost this seller in a rolling day before keys without
    /// standing are served at a lowered allowance (fix round 4; fix round 5, R5-3:
    /// [`DEFAULT_MAX_WRITE_OFF_PER_DAY`]). 0: no budget.
    pub max_write_off_per_day: u64,
    /// What one wallet's or key's channels may close owing beyond what it had paid, in a rolling day,
    /// before this seller opens no channel for it (fix round 5, R5-3:
    /// [`DEFAULT_MAX_WRITE_OFF_PER_BUYER`]). 0: no such limit.
    pub max_write_off_per_buyer: u64,
}

impl Default for Limits {
    /// The limits of [`Seller::new`]: those of the agent's flags ([`Limits::agent`]) but with no
    /// smallest top-up, which the agent sets to [`DEFAULT_MIN_TOP_UP`].
    fn default() -> Limits {
        Limits {
            sponsoring: Sponsoring::default(),
            min_top_up: 0,
            max_deposits_per_hour: 6,
            max_open: 100,
            max_open_per_peer: 2,
            idle_close_ms: 7 * 86_400_000,
            max_sponsored_per_hour: DEFAULT_MAX_SPONSORED_PER_HOUR,
            sol_reserve: DEFAULT_SOL_RESERVE_LAMPORTS,
            idle_close_unpaid_ms: DEFAULT_IDLE_CLOSE_UNPAID_MS,
            max_open_unpaid: DEFAULT_MAX_OPEN_UNPAID,
            max_write_off_per_day: DEFAULT_MAX_WRITE_OFF_PER_DAY,
            max_write_off_per_buyer: DEFAULT_MAX_WRITE_OFF_PER_BUYER,
        }
    }
}

impl Limits {
    /// The agent's defaults (its flags'): [`Limits::default`] with a 1 USDC smallest top-up.
    pub fn agent() -> Limits {
        Limits { min_top_up: DEFAULT_MIN_TOP_UP, ..Limits::default() }
    }
}

/// "0.05" → 50,000,000 lamports: plain decimal SOL, at most nine places after the point, at most
/// 1,000 SOL (`--channel-sol-reserve`).
pub fn parse_sol(text: &str) -> Result<u64, String> {
    let t = text.trim();
    let bad = || format!("'{}' isn't an amount of SOL: write it as plain SOL, such as 0.05", t.chars().take(24).collect::<String>());
    let (whole, frac) = t.split_once('.').unwrap_or((t, ""));
    if (whole.is_empty() && frac.is_empty()) || whole.len() > 4 || frac.len() > 9 || !whole.chars().all(|c| c.is_ascii_digit()) || !frac.chars().all(|c| c.is_ascii_digit()) {
        return Err(bad());
    }
    let whole: u64 = if whole.is_empty() { 0 } else { whole.parse().map_err(|_| bad())? };
    let frac: u64 = format!("{frac:0<9}").parse().map_err(|_| bad())?;
    let lamports = whole * 1_000_000_000 + frac;
    if lamports > 1_000 * 1_000_000_000 {
        return Err(format!("'{t}' is more than 1,000 SOL"));
    }
    Ok(lamports)
}

fn wall_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// Whether `asset` may be paid in on `network`: on mainnet only USDC (G8); elsewhere any token.
pub fn asset_allowed(network: &str, asset: &Address) -> bool {
    if network != svm::NETWORK_MAINNET {
        return true;
    }
    #[cfg(test)]
    if super::rpc::test_hooks::mint_accepted(network, asset) {
        return true;
    }
    asset.to_string() == svm::USDC_MAINNET
}

/// Why a provider's offer can't be made on its network, if it can't: on mainnet during the beta,
/// a grace period over 48 hours (G7) or a token other than USDC (G8).
pub fn offer_refusal(offer: &Offer) -> Option<String> {
    if offer.network == svm::NETWORK_MAINNET && offer.withdraw_delay > svm::MAINNET_BETA_MAX_GRACE_SECS {
        return Some(format!("on mainnet a buyer's wait to leave on its own is at most {} hours during the beta; this provider asks {} s", svm::MAINNET_BETA_MAX_GRACE_SECS / 3_600, offer.withdraw_delay));
    }
    if !asset_allowed(&offer.network, &offer.asset) {
        return Some(format!("on mainnet only USDC ({}) is taken; {} isn't it", svm::USDC_MAINNET, offer.asset));
    }
    None
}

/// What a seller offers: the offer's settings it chooses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Offer {
    /// The CAIP-2 network ([`svm::NETWORK_MAINNET`] or [`svm::NETWORK_DEVNET`]).
    pub network: String,
    /// The token paid in (USDC's mint, or a test token's).
    pub asset: Address,
    /// Where every payout goes; the wallet's own address when not given.
    pub pay_to: Option<Address>,
    /// How long a buyer that leaves on its own waits for its refund, which is how long this seller
    /// has to claim (seconds; x402 allows 900 to 30 days).
    pub withdraw_delay: u64,
    /// The smallest deposit a channel is opened with. Each open locks this seller's rent for the
    /// accounts it creates ([`svm::OPEN_ACCOUNT_LENS`]: about 0.0017 SOL on devnet and mainnet in Dec
    /// 2026, [`svm::OPEN_RENT_FALLBACK_LAMPORTS`]; [`super::rpc::Rpc::open_rent`] reads it) until the
    /// channel closes, when it comes back, so tiny channels cost the seller more than they bring.
    pub min_deposit: u64,
    /// Claim on chain once this much is owed on a channel (claims cost fees; a closing channel is
    /// claimed whatever it holds).
    pub claim_at: u64,
}

impl Offer {
    /// The x402 requirements this offer is advertised as. `amount` is 0: answers are priced per
    /// token (the `openhydra-pricing` extension of the quote) and paid after each one, by a voucher
    /// in its co-signed receipt; `extra.pricing` says so ([`super::wire::PRICING_PER_TOKEN`]).
    pub fn requirements(&self, wallet: &Address) -> Requirements {
        Requirements {
            scheme: SCHEME.into(),
            network: self.network.clone(),
            amount: "0".into(),
            asset: self.asset.to_string(),
            pay_to: self.pay_to.unwrap_or(*wallet).to_string(),
            max_timeout_seconds: 300,
            extra: Extra {
                fee_payer: wallet.to_string(),
                receiver_authorizer: wallet.to_string(),
                withdraw_delay: self.withdraw_delay,
                token_program: svm::TOKEN_PROGRAM.into(),
                min_deposit: Some(self.min_deposit.to_string()),
                pricing: Some(super::wire::PRICING_PER_TOKEN.into()),
                ..Extra::default()
            },
        }
    }
}

/// One channel paying this seller: the offer it was opened under, and its description.
#[derive(Debug, Clone)]
struct Entry {
    requirements: Requirements,
    terms: Terms,
    channel_config: ChannelConfig,
    config: Config,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SavedChannel {
    requirements: Requirements,
    channel_config: ChannelConfig,
    charged: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    signature: Option<String>,
    /// When the channel last had a deposit or a paid answer (Unix ms), for idle eviction (N1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_active_ms: Option<u64>,
    /// What its priced answers were billed in all (fix round 3), as last saved: written with every
    /// save, so a restart forgets at most what was billed since the last one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    billed: Option<String>,
    /// Answers forgiven a shortfall on it so far (fix round 4, N3; at most
    /// [`MAX_FORGIVEN_PER_CHANNEL`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    forgiven: Option<u32>,
    /// This seller made its buyer's token account again once already (fix round 4, N6: kept over a
    /// restart).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    remade: bool,
    /// What it owed when it closed was written off already (fix round 4).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    written_off: bool,
    /// It has paid (fix round 4; fix round 5: it earned [`MIN_STANDING`]). Written for older readers;
    /// read from `earned` now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    paid: Option<bool>,
    /// What its vouchers paid of what it was billed, at the most (fix round 5, R5-2): credited to its
    /// key's and wallet's standing once. Absent in an older file: its counts then (and credited, when
    /// the file keeps no standing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    earned: Option<String>,
    /// Review 8 (R8-1): when the chain first didn't show it (Unix ms) and the reads running that
    /// haven't (the miss rule, [`MISSES_TO_FORGET`] over [`MISS_SPAN_MS`]), so a restart doesn't
    /// start the 6 hours again. Absent for a channel the chain shows, and in an older file (counted
    /// from the first read after the restart then). An older build ignores both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    missing_since_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    missing_reads: Option<u32>,
}

/// The state file. Its channels are kept as JSON so that a record this seller doesn't take (of
/// another network, or one it can't read) is written back as it was, never dropped (B3).
#[derive(Serialize, Deserialize)]
struct SavedState {
    version: u32,
    /// The network every channel in the file is on (written once the file holds no other's). A
    /// file of another network is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    network: Option<String>,
    channels: Vec<Value>,
    /// The hourly and daily counters, and who has paid (fix round 4, N6, N7): kept over a restart,
    /// so a restart resets no limit. Absent in an older file (counted from nothing then).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    counters: Option<SavedCounters>,
}

/// [`SavedState::counters`]: times are Unix ms; addresses base58.
#[derive(Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct SavedCounters {
    #[serde(default)]
    sponsored: Vec<u64>,
    #[serde(default)]
    failed_all: Vec<u64>,
    #[serde(default)]
    remade_at: Vec<u64>,
    #[serde(default)]
    failed: std::collections::BTreeMap<String, Vec<u64>>,
    #[serde(default)]
    signed_by: std::collections::BTreeMap<String, Vec<u64>>,
    #[serde(default)]
    deposits: std::collections::BTreeMap<String, Vec<u64>>,
    /// (when, how much) written off at closes in the last day.
    #[serde(default)]
    written_off: Vec<(u64, u64)>,
    /// Fix round 4's wallets and keys that "paid" (a voucher of any size): read and dropped (fix
    /// round 5, R5-2: standing is earned again from the channels' counts).
    #[serde(default, skip_serializing)]
    #[allow(dead_code)]
    paid_by: std::collections::BTreeMap<String, u64>,
    /// Fix round 5 (R5-2): wallets and voucher keys with standing: (what they paid this seller less
    /// what they closed owing, when last changed). Absent in an older file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    standing: Option<std::collections::BTreeMap<String, (u64, u64)>>,
    /// Fix round 5 (R5-3): per wallet and key, (when, how much) its channels closed owing beyond its
    /// standing, in the last day.
    #[serde(default)]
    written_by: std::collections::BTreeMap<String, Vec<(u64, u64)>>,
}

/// What a claim round did on one channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Claimed the newest voucher and paid it out to `payTo`: the new settled total.
    Claimed { channel: Address, settled: u64 },
    /// Paid out what was already claimed.
    PaidOut { channel: Address },
    /// The buyer asked to close: claimed what it owes, sealed, paid out, refunded the rest.
    Closed { channel: Address, settled: u64 },
    /// Idle too long (N1): claimed, sealed, paid out and refunded by this seller; its rent back.
    Evicted { channel: Address, settled: u64 },
    /// The channel's rent came back.
    Reclaimed { channel: Address },
    /// The chain didn't show the channel (`misses` times running); kept until that is sure (B3).
    NotFound { channel: Address, misses: u32 },
    /// The channel is gone from the chain, and from the book.
    Forgotten { channel: Address },
    /// A pay-out was held back: it would have sent money to the treasury (a token account that
    /// can't be paid into, Cantina 3.1.4). Anything that could be done safely (a claim, a seal)
    /// was. Tried again next round.
    Held { channel: Address, reason: String },
    /// Something failed; tried again next round.
    Failed { channel: Address, error: String },
}

/// Why an answer's voucher was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaidRefusal {
    pub reason: String,
    /// The buyer is behind this seller's count (a co-signed receipt whose answer it never got):
    /// this seller's view of the channel and, as proof, the newest voucher the buyer signed on it.
    /// The buyer takes the count up to its own signature ([`super::ledger::BuyerChannel::adopt`])
    /// and pays again on top of it.
    pub behind: Option<(ChannelState, VoucherState)>,
}

/// One channel in a seller's saved state, as an app shows it without running the seller.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SavedView {
    pub channel: String,
    /// The buyer's wallet (it deposited) and voucher key (its node).
    pub payer: String,
    pub voucher_signer: String,
    /// What this seller has counted on the channel (the newest voucher's total).
    pub charged: u64,
    /// The channel's network (CAIP-2).
    pub network: String,
}

/// What a seller's state file holds, per channel (empty when there is no file). For showing the
/// channels to the seller's owner; the chain says what is deposited and settled.
pub fn read_saved(path: &std::path::Path) -> Result<Vec<SavedView>, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("can't read {}: {e}", path.display())),
    };
    let saved: SavedState = serde_json::from_str(&text).map_err(|e| format!("{} isn't a payment-channel state file: {e}", path.display()))?;
    Ok(saved
        .channels
        .into_iter()
        .filter_map(|v| {
            let c: SavedChannel = serde_json::from_value(v).ok()?;
            let config = c.channel_config.check(&c.requirements.check().ok()?).ok()?;
            Some(SavedView { channel: config.id.to_string(), payer: config.seeds.payer.to_string(), voucher_signer: config.seeds.payer_authorizer.to_string(), charged: parse_amount(&c.charged).unwrap_or(0), network: c.requirements.network })
        })
        .collect())
}

/// [`read_saved`], only the channels on `network` (B3: an app shows one network's at a time).
pub fn read_saved_on(path: &std::path::Path, network: &str) -> Result<Vec<SavedView>, String> {
    Ok(read_saved(path)?.into_iter().filter(|v| v.network == network).collect())
}

/// Why a state file at `path` isn't for `network` by its name: one named for the other network
/// (`…mainnet…` or `…devnet…`) is refused (B3).
pub fn state_path_refusal(path: &std::path::Path, network: &str) -> Option<String> {
    let name = path.file_name()?.to_string_lossy().to_lowercase();
    for (label, net) in [("mainnet", svm::NETWORK_MAINNET), ("devnet", svm::NETWORK_DEVNET)] {
        if name.contains(label) && net != network {
            return Some(format!("{} is named for {label}; this node is on {}: give each network its own state file", path.display(), svm::network_name(network)));
        }
    }
    None
}

/// The book and what goes with it: everything a [`Seller`] changes.
struct Desk {
    book: SellerBook,
    channels: HashMap<Address, Entry>,
    state: Option<PathBuf>,
    /// The offer's network: only its channels are taken from the state file.
    network: String,
    /// The state file's records this seller doesn't take, written back as they were.
    foreign: Vec<Value>,
    /// Token accounts known to exist (the treasury's, for each mint), so pay-outs work.
    accounts_ready: HashSet<Address>,
    /// When each channel last had a deposit or a paid answer (N1).
    last_active: HashMap<Address, u64>,
    /// Channels the chain didn't show: (first such read, reads running, last such read) (B3). The
    /// first two are saved (review 8, R8-1); the last isn't (a restart reads each at its first round).
    misses: HashMap<Address, (u64, u32, u64)>,
    /// When each channel's recent deposits were sent (B5).
    deposits: HashMap<Address, Vec<u64>>,
    /// Opens under way, with their buyer's voucher key: they count against the caps (B5).
    opening: HashMap<Address, Address>,
    /// Payer wallets with a deposit under way: one at a time each (M5).
    paying: HashSet<Address>,
    /// When this seller's recent sponsored deposits that landed (or may have) were sent, in all (M5).
    sponsored: Vec<u64>,
    /// When sponsored deposits were signed, by payer wallet and by voucher key (N3): each at most
    /// the per-channel hourly limit.
    signed_by: HashMap<Address, Vec<u64>>,
    /// When sponsored deposits failed after signing, by payer wallet and by voucher key (N3)…
    failed: HashMap<Address, Vec<u64>>,
    /// …and in all.
    failed_all: Vec<u64>,
    /// What each channel's priced answers were billed in all, by this seller's provider (fix round
    /// 3). What is owed is this less what the newest voucher pays (`book`'s count); never pruned by
    /// time. Gone with the channel: what was still owed then is the seller's loss.
    billed: HashMap<Address, u64>,
    /// Channels whose buyer's token account this seller made again in a pay-out (F5): once each…
    remade: HashSet<Address>,
    /// …and when, in all, at most [`MAX_REMADE_PER_HOUR`] an hour.
    remade_at: Vec<u64>,
    /// Each answer's bill as this seller added it to its channel (fix round 4, N1): by the answer's
    /// nonce, (the provider's serve it came from, its channel, what it is billed in all, when last
    /// billed). Re-billing an answer replaces its own amount only, so one answer can never take away
    /// more than it added. Fix round 5 (R5-1): only a re-bill from the same serve replaces it; one
    /// from another serve under a reused nonce leaves it final and adds its own.
    answers: HashMap<[u8; 16], (u64, Address, u64, u64)>,
    /// Answers forgiven a shortfall, by channel (fix round 4, N3).
    forgiven: HashMap<Address, u32>,
    /// Fix round 5 (R5-2): what each wallet and voucher key has paid this seller (vouchers covering
    /// answers it was billed: a voucher beyond its bill adds nothing until answers are billed under
    /// it) less what its channels closed owing, with when last changed. Kept at most
    /// [`MAX_PAID_HISTORY`] (the longest unchanged go first).
    standing: HashMap<Address, (u64, u64)>,
    /// Fix round 5 (R5-2): per channel, what its vouchers paid of what it was billed, at the most
    /// (`min(voucher, billed)`, never lowered): what was credited to its key and wallet.
    earned: HashMap<Address, u64>,
    /// (when, how much) channels closed owing in the last day beyond their buyer's standing (fix
    /// round 4; fix round 5: only that part)…
    written_off: Vec<(u64, u64)>,
    /// …and per wallet and key (fix round 5, R5-3).
    written_by: HashMap<Address, Vec<(u64, u64)>>,
    /// …and the channels whose loss is counted there already.
    written: HashSet<Address>,
    /// Fix round 6 (R6-1): what each channel in `written` was written off for in all: at its close,
    /// and for answers billed on it after (always what it was billed less its newest voucher, which
    /// is how it is taken back from the state file)…
    written_owed: HashMap<Address, u64>,
    /// …and the parts of that counted beyond its buyer's standing, (when, how much), so a bill moved
    /// off it later is taken back out of the day's counts (R6-6). Not saved: after a restart such a
    /// bill stays counted as lost (the safe side).
    written_beyond: HashMap<Address, Vec<(u64, u64)>>,
    /// Fix round 6 (R6-1): channels being closed now (by their buyer's close or this seller's own):
    /// no new priced serve is admitted on one and no voucher counted, so nothing is paid on it past
    /// the claim its close sends.
    closing: HashSet<Address>,
    /// Review 7 (R7-3): channels whose close was sent but may or may not have landed (the send's
    /// outcome unknown, and the chain unreadable since): no voucher counted and no serve admitted on
    /// one until a read shows it open (it didn't land) or not (it did: written off).
    close_unsure: HashSet<Address>,
    /// Billing changed since the last save (N7), and when the last save was.
    dirty: bool,
    saved_at: u64,
}

/// Times within the last hour.
fn in_hour(times: Option<&Vec<u64>>, now_ms: u64) -> usize {
    times.map_or(0, |t| t.iter().filter(|t| now_ms.saturating_sub(**t) < DEPOSIT_WINDOW_MS).count())
}

/// Note `now_ms` under `key`, dropping times older than an hour, in a map kept to `MAX_TRACKED_HOURLY`
/// keys (idle ones go first).
fn note_hourly(map: &mut HashMap<Address, Vec<u64>>, key: Address, now_ms: u64) {
    if !map.contains_key(&key) && map.len() >= MAX_TRACKED_HOURLY {
        map.retain(|_, t| t.iter().any(|t| now_ms.saturating_sub(*t) < DEPOSIT_WINDOW_MS));
    }
    let t = map.entry(key).or_default();
    t.retain(|t| now_ms.saturating_sub(*t) < DEPOSIT_WINDOW_MS);
    t.push(now_ms);
}

impl Desk {
    fn charged(&self, channel: &Address) -> u64 {
        self.book.saved().into_iter().find(|(id, _, _)| id == channel).map_or(0, |c| c.1)
    }

    fn save(&mut self) -> Result<(), String> {
        self.dirty = false;
        self.saved_at = wall_ms();
        let Some(path) = &self.state else { return Ok(()) };
        let mut channels: Vec<Value> = self
            .book
            .saved()
            .into_iter()
            .filter_map(|(id, charged, signature)| {
                let e = self.channels.get(&id)?;
                let billed = self.billed.get(&id).map(u64::to_string);
                let saved = SavedChannel {
                    requirements: e.requirements.clone(),
                    channel_config: e.channel_config.clone(),
                    charged: charged.to_string(),
                    signature,
                    last_active_ms: self.last_active.get(&id).copied(),
                    billed,
                    forgiven: self.forgiven.get(&id).copied().filter(|n| *n > 0),
                    remade: self.remade.contains(&id),
                    written_off: self.written.contains(&id),
                    paid: Some(self.paying(&id)),
                    earned: Some(self.earned.get(&id).copied().unwrap_or(0).to_string()),
                    missing_since_ms: self.misses.get(&id).map(|m| m.0),
                    missing_reads: self.misses.get(&id).map(|m| m.1),
                };
                serde_json::to_value(saved).ok()
            })
            .collect();
        channels.extend(self.foreign.iter().cloned());
        let network = self.foreign.is_empty().then(|| self.network.clone());
        let counters = Some(self.counters());
        let text = serde_json::to_string_pretty(&SavedState { version: STATE_VERSION, network, channels, counters }).expect("serializable");
        super::write_state_file(path, &text).map_err(|e| format!("can't save {}: {e}", path.display()))
    }

    /// The counters as saved (N6, N7). Each list is kept short where it is used (an hour's or a day's
    /// times; at most [`MAX_TRACKED_HOURLY`] keys), so it is saved as it is.
    fn counters(&self) -> SavedCounters {
        let map = |m: &HashMap<Address, Vec<u64>>| -> std::collections::BTreeMap<String, Vec<u64>> { m.iter().filter(|(_, t)| !t.is_empty()).map(|(k, t)| (k.to_string(), t.clone())).collect() };
        SavedCounters {
            sponsored: self.sponsored.clone(),
            failed_all: self.failed_all.clone(),
            remade_at: self.remade_at.clone(),
            failed: map(&self.failed),
            signed_by: map(&self.signed_by),
            deposits: map(&self.deposits),
            written_off: self.written_off.clone(),
            paid_by: Default::default(),
            standing: Some(self.standing.iter().map(|(k, v)| (k.to_string(), *v)).collect()),
            written_by: self.written_by.iter().filter(|(_, t)| !t.is_empty()).map(|(k, t)| (k.to_string(), t.clone())).collect(),
        }
    }

    /// Take the counters back from a saved file (N6, N7).
    fn restore_counters(&mut self, c: SavedCounters) {
        let addr = |k: &String| Address::parse(k).ok();
        let map = |m: std::collections::BTreeMap<String, Vec<u64>>| -> HashMap<Address, Vec<u64>> { m.into_iter().filter_map(|(k, t)| Some((addr(&k)?, t))).take(MAX_TRACKED_HOURLY).collect() };
        self.sponsored = c.sponsored;
        self.failed_all = c.failed_all;
        self.remade_at = c.remade_at;
        self.failed = map(c.failed);
        self.signed_by = map(c.signed_by);
        self.deposits = map(c.deposits);
        self.written_off = c.written_off;
        // Fix round 5 (R5-2): round 4's `paid_by` is dropped (a voucher of 1 micro-USDC got a key
        // there); standing is read from a file that keeps it, else earned again from the channels'
        // counts as they are taken (`load`).
        for (k, v) in c.standing.into_iter().flatten() {
            if let Some(a) = addr(&k) {
                self.standing.insert(a, v);
            }
        }
        for (k, t) in c.written_by {
            if let Some(a) = addr(&k) {
                self.written_by.insert(a, t);
            }
        }
        self.written_by.retain(|_, t| !t.is_empty());
        self.trim_standing();
    }

    fn trim_standing(&mut self) {
        while self.standing.len() > MAX_PAID_HISTORY {
            let Some(oldest) = self.standing.iter().min_by_key(|(_, (_, t))| *t).map(|(k, _)| *k) else { break };
            self.standing.remove(&oldest);
        }
        if self.written_by.len() > MAX_TRACKED_HOURLY {
            let now = wall_ms();
            self.written_by.retain(|_, t| t.iter().any(|(at, _)| now.saturating_sub(*at) < WRITE_OFF_WINDOW_MS));
        }
    }

    /// Billing changed (N7): saved now when the last save is [`BILL_SAVE_EVERY_MS`] old, else by the
    /// next save or flush.
    fn note_billed(&mut self) {
        self.dirty = true;
        if wall_ms().saturating_sub(self.saved_at) >= BILL_SAVE_EVERY_MS {
            if let Err(e) = self.save() {
                tracing::warn!(error = %e, "payment channels: billing not saved");
            }
        }
    }

    /// What `who` (a wallet or a voucher key) has paid this seller, less what its channels closed
    /// owing (fix round 5, R5-2).
    fn standing_of(&self, who: &Address) -> u64 {
        self.standing.get(who).map_or(0, |s| s.0)
    }

    /// Whether `who` has standing: it paid this seller at least [`MIN_STANDING`] more than its
    /// channels closed owing (fix round 5; round 4 took any counted voucher, 1 micro-USDC on
    /// nothing billed included).
    fn has_paid(&self, who: &Address) -> bool {
        self.standing_of(who) >= MIN_STANDING
    }

    /// Whether `channel` has paid this seller: its vouchers paid at least [`MIN_STANDING`] of what it
    /// was billed (fix round 5). Until then it "never paid": its own cap, its early close.
    fn paying(&self, channel: &Address) -> bool {
        self.earned.get(channel).copied().unwrap_or(0) >= MIN_STANDING
    }

    /// Fix round 5 (R5-2): after `channel`'s voucher or bill changed, what its vouchers pay of what it
    /// was billed (`min(voucher, billed)`) beyond what was credited before is credited to its key's
    /// and wallet's standing. A voucher beyond the bill adds nothing until answers are billed under
    /// it; a bill that comes down takes nothing back (what was credited was paid, and is claimable).
    fn credit(&mut self, channel: &Address, now_ms: u64) {
        let covered = self.charged(channel).min(self.billed.get(channel).copied().unwrap_or(0));
        let was = self.earned.get(channel).copied().unwrap_or(0);
        if covered <= was {
            return;
        }
        self.earned.insert(*channel, covered);
        if let Some(e) = self.channels.get(channel) {
            let (key, wallet) = (e.config.seeds.payer_authorizer, e.config.seeds.payer);
            for who in [key, wallet] {
                let s = self.standing.entry(who).or_insert((0, now_ms));
                s.0 = s.0.saturating_add(covered - was);
                s.1 = now_ms;
            }
            self.trim_standing();
        }
        self.dirty = true;
    }

    /// A voucher on `channel` was counted (or an answer on it settled): credited ([`Self::credit`]);
    /// a channel that has paid is active now (its idle clock runs from its last payment). One that
    /// never paid keeps its clock (R5-3: a voucher of 1 micro-USDC doesn't hold its slot).
    fn paid_now(&mut self, channel: &Address, now_ms: u64) {
        self.credit(channel, now_ms);
        if self.paying(channel) {
            self.last_active.insert(*channel, now_ms);
        }
    }

    /// What buyers without standing wrote off in the day to `now_ms`, beyond what they had paid (fix
    /// round 5: the part of each write-off past its buyer's standing).
    fn written_off_today(&self, now_ms: u64) -> u64 {
        self.written_off.iter().filter(|(t, _)| now_ms.saturating_sub(*t) < WRITE_OFF_WINDOW_MS).fold(0, |a, (_, v)| a.saturating_add(*v))
    }

    /// What `who`'s channels closed owing beyond its standing in the day to `now_ms` (fix round 5).
    fn written_by_today(&self, who: &Address, now_ms: u64) -> u64 {
        self.written_by.get(who).map_or(0, |t| t.iter().filter(|(at, _)| now_ms.saturating_sub(*at) < WRITE_OFF_WINDOW_MS).fold(0, |a, (_, v)| a.saturating_add(*v)))
    }

    /// Fix round 5 (R5-3): what buyers cost this seller in the day beyond what they had paid it:
    /// their write-offs past their standing ([`Self::written_off_today`]) and what each key's open
    /// channels owe now past its standing (before they close).
    fn unpaid_cost_today(&self, now_ms: u64) -> u64 {
        let charged: HashMap<Address, u64> = self.book.saved().into_iter().map(|(id, c, _)| (id, c)).collect();
        let mut owed: HashMap<Address, u64> = HashMap::new();
        for (id, e) in self.channels.iter().filter(|(id, _)| !self.written.contains(*id)) {
            let o = self.billed.get(id).copied().unwrap_or(0).saturating_sub(charged.get(id).copied().unwrap_or(0));
            let k = owed.entry(e.config.seeds.payer_authorizer).or_insert(0);
            *k = k.saturating_add(o);
        }
        let beyond = owed.iter().map(|(key, o)| o.saturating_sub(self.standing_of(key))).fold(0, u64::saturating_add);
        self.written_off_today(now_ms).saturating_add(beyond)
    }

    /// Whether `channel` may still be paid on: it isn't closed (written off) or being closed (fix
    /// round 6, R6-1). A voucher on one couldn't be claimed any more, and a serve on one couldn't be
    /// paid.
    fn takes_vouchers(&self, channel: &Address) -> bool {
        !self.written.contains(channel) && !self.closing.contains(channel) && !self.close_unsure.contains(channel)
    }

    /// `channel` takes no more vouchers (it closed, or is gone): what it was billed beyond its newest
    /// voucher is this seller's loss, counted once and logged. Returns it.
    ///
    /// Fix round 5 (R5-2, R5-3, R5-9): it comes off its key's and wallet's standing (what they paid),
    /// so a buyer that paid P and closes owing W keeps P − W, and a tiny residue takes a tiny part.
    /// Only what is beyond the key's standing counts against the day's budget and against the wallet
    /// and the key themselves.
    ///
    /// Fix round 6 (R6-1): an answer billed on it afterwards (one admitted before the close, handed
    /// over or polled after it) is written off the same way as it is billed ([`Self::count_written`]).
    fn write_off(&mut self, channel: &Address, now_ms: u64) -> u64 {
        if !self.channels.contains_key(channel) || self.written.contains(channel) {
            return 0;
        }
        self.written.insert(*channel);
        self.written_owed.insert(*channel, 0);
        self.dirty = true;
        self.count_written(channel, now_ms, false)
    }

    /// Fix round 6 (R6-1, R6-6): what the closed (written-off) `channel` owes now, billed less its
    /// newest voucher, against what was written off for it so far. More (an answer billed on it after
    /// its close): the difference is written off now ([`Self::lose`]). Less (a bill moved off it, its
    /// answer paid on the buyer's other channel): the difference is taken back out of the day's counts
    /// ([`Self::unlose`]). Returns what was written off now.
    fn count_written(&mut self, channel: &Address, now_ms: u64, late: bool) -> u64 {
        let owed = self.billed.get(channel).copied().unwrap_or(0).saturating_sub(self.charged(channel));
        let was = self.written_owed.insert(*channel, owed).unwrap_or(0);
        if owed > was {
            self.lose(channel, owed - was, now_ms, late);
            owed - was
        } else {
            if owed < was {
                self.unlose(channel, was - owed);
            }
            0
        }
    }

    /// `unpaid` of `channel`'s bill is lost: off its key's and wallet's standing first, the part
    /// beyond the key's standing counted against the day's budget and the wallet and key themselves.
    fn lose(&mut self, channel: &Address, unpaid: u64, now_ms: u64, late: bool) {
        let Some((key, wallet)) = self.channels.get(channel).map(|e| (e.config.seeds.payer_authorizer, e.config.seeds.payer)) else { return };
        let beyond = unpaid.saturating_sub(self.standing_of(&key));
        for who in [key, wallet] {
            if let Some(s) = self.standing.get_mut(&who) {
                s.0 = s.0.saturating_sub(unpaid);
                s.1 = now_ms;
            }
        }
        if beyond > 0 {
            self.written_off.retain(|(t, _)| now_ms.saturating_sub(*t) < WRITE_OFF_WINDOW_MS);
            self.written_off.push((now_ms, beyond));
            for who in [key, wallet] {
                let t = self.written_by.entry(who).or_default();
                t.retain(|(at, _)| now_ms.saturating_sub(*at) < WRITE_OFF_WINDOW_MS);
                t.push((now_ms, beyond));
            }
            self.written_beyond.entry(*channel).or_default().push((now_ms, beyond));
            self.trim_standing();
        }
        self.dirty = true;
        if late {
            tracing::warn!(channel = %channel, unpaid, beyond_standing = beyond, "payment channels: a priced answer was billed on a channel after it closed; that much is lost");
        } else {
            tracing::warn!(channel = %channel, unpaid, beyond_standing = beyond, "payment channels: a channel closed with priced answers billed beyond its newest voucher; that much is lost");
        }
    }

    /// Fix round 6 (R6-6): `amount` of what `channel` was written off for was paid after all (its
    /// bill moved to the buyer's other channel, whose voucher pays it): taken back out of the day's
    /// counts and its wallet's and key's, the newest part first. Standing isn't given back (the
    /// voucher that paid it credits its own channel).
    fn unlose(&mut self, channel: &Address, amount: u64) {
        let Some((key, wallet)) = self.channels.get(channel).map(|e| (e.config.seeds.payer_authorizer, e.config.seeds.payer)) else { return };
        let mut left = amount;
        let mut parts = self.written_beyond.remove(channel).unwrap_or_default();
        while left > 0 {
            let Some(part) = parts.last_mut() else { break };
            let back = left.min(part.1);
            let at = part.0;
            part.1 -= back;
            left -= back;
            if part.1 == 0 {
                parts.pop();
            }
            let take = |list: &mut Vec<(u64, u64)>| {
                let mut rest = back;
                for e in list.iter_mut().filter(|e| e.0 == at) {
                    let x = rest.min(e.1);
                    e.1 -= x;
                    rest -= x;
                }
                list.retain(|e| e.1 > 0);
            };
            take(&mut self.written_off);
            for who in [key, wallet] {
                if let Some(t) = self.written_by.get_mut(&who) {
                    take(t);
                }
            }
        }
        self.written_by.retain(|_, t| !t.is_empty());
        if !parts.is_empty() {
            self.written_beyond.insert(*channel, parts);
        }
        self.dirty = true;
    }

    /// Phase 4, final run (rig run 5, finding 2): a channel this seller closed itself (written off)
    /// and hasn't read from the chain since a restart is taken as closed by the caps, not as the
    /// `Open` a restored channel shows until its first read: else, for the minute until the first
    /// round, a buyer that closed its channels was refused as having them open, and the never-paid
    /// cap read high. Once read, the chain's status counts (a seal whose pay-out is held still
    /// holds rent).
    fn closed_unread(&self, id: &Address) -> bool {
        self.written.contains(id) && !self.book.read_since_restore(id)
    }

    /// Review 8 (R8-2): `id` is a channel this seller closed (written off) and the chain no longer
    /// shows, read twice already, that isn't due a read yet: [`KEPT_READ_EVERY_MS`] after its last,
    /// or [`MISS_SPAN_MS`] after it went missing, whichever is first.
    fn kept_not_due(&self, id: &Address, now_ms: u64) -> bool {
        let Some(&(since, reads, last)) = self.misses.get(id) else { return false };
        self.written.contains(id) && reads >= 2 && now_ms < last.saturating_add(KEPT_READ_EVERY_MS) && now_ms < since.saturating_add(MISS_SPAN_MS)
    }

    /// Channels (and opens under way) that have never paid (fix round 4, N5; fix round 5: whose
    /// vouchers paid less than [`MIN_STANDING`] of what they were billed).
    fn open_unpaid(&self) -> usize {
        let live = |id: &Address| !self.misses.contains_key(id) && !self.closed_unread(id) && self.book.seen(id).is_none_or(|s| matches!(s.0, ChannelStatus::Open | ChannelStatus::Closing));
        let channels = self.channels.keys().filter(|id| live(id) && !self.paying(id)).count();
        channels + self.opening.keys().filter(|id| !self.channels.contains_key(*id)).count()
    }

    /// Bill `answer` of the provider's serve `serve` on `channel` at `amount` in all (fix round 4,
    /// N1): what this seller added for it before (on whichever channel) is taken off first, so a
    /// re-bill moves only its own amount. Fix round 5 (R5-1): only a re-bill from the same serve: a
    /// nonce reused by another serve leaves the earlier answer's bill where it is (final) and adds
    /// its own, so reusing a nonce never takes an unpaid bill away. The channel was active now (R5-8).
    fn bill_answer(&mut self, channel: &Address, answer: [u8; 16], serve: u64, amount: u64, now_ms: u64) -> bool {
        if !self.channels.contains_key(channel) {
            return false;
        }
        let mut moved_off = None;
        if let Some((was_serve, was_on, was, _)) = self.answers.remove(&answer) {
            if was_serve == serve {
                if let Some(b) = self.billed.get_mut(&was_on) {
                    *b = b.saturating_sub(was);
                }
                moved_off = Some(was_on).filter(|on| on != channel);
            }
        }
        let b = self.billed.entry(*channel).or_insert(0);
        *b = b.saturating_add(amount);
        if self.answers.len() >= MAX_ANSWER_BILLS {
            self.answers.retain(|_, (_, _, _, at)| now_ms.saturating_sub(*at) < ANSWER_BILL_TTL_MS);
            while self.answers.len() >= MAX_ANSWER_BILLS {
                let Some(oldest) = self.answers.iter().min_by_key(|(_, (_, _, _, at))| *at).map(|(n, _)| *n) else { break };
                self.answers.remove(&oldest);
            }
        }
        self.answers.insert(answer, (serve, *channel, amount, now_ms));
        self.last_active.insert(*channel, now_ms);
        // A voucher beyond the bill before (paid ahead) now pays this answer: credited (R5-2).
        self.credit(channel, now_ms);
        // Fix round 6 (R6-1, R6-6): on a channel already closed, what it owes now beyond what was
        // written off for it is written off now (an answer admitted before its close, billed after
        // it); a bill moved off a closed channel is taken back out of what was.
        if let Some(from) = moved_off.filter(|c| self.written.contains(c)) {
            self.count_written(&from, now_ms, true);
        }
        if self.written.contains(channel) {
            self.count_written(channel, now_ms, true);
        }
        true
    }

    fn load(&mut self, now_ms: u64) -> Result<(), String> {
        let Some(path) = self.state.clone() else { return Ok(()) };
        if let Some(why) = state_path_refusal(&path, &self.network) {
            return Err(why);
        }
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(format!("can't read {}: {e}", path.display())),
        };
        let saved: SavedState = serde_json::from_str(&text).map_err(|e| format!("{} isn't a payment-channel state file: {e}", path.display()))?;
        if saved.version != STATE_VERSION {
            return Err(format!("{} is of a version this build doesn't read ({})", path.display(), saved.version));
        }
        if let Some(other) = saved.network.as_deref().filter(|n| *n != self.network) {
            return Err(format!("{} holds {}'s channels; this provider is on {}: give each network its own state file", path.display(), svm::network_name(other), svm::network_name(&self.network)));
        }
        // Fix round 5 (R5-2): a file that keeps no standing (older than this round) has it earned
        // again from each channel's counts below.
        let keeps_standing = saved.counters.as_ref().is_some_and(|c| c.standing.is_some());
        if let Some(c) = saved.counters {
            self.restore_counters(c);
        }
        for v in saved.channels {
            let taken = serde_json::from_value::<SavedChannel>(v.clone()).ok().filter(|c| c.requirements.network == self.network).and_then(|c| {
                let terms = c.requirements.check().ok()?;
                let config = c.channel_config.check(&terms).ok()?;
                Some((c, terms, config))
            });
            match taken {
                Some((c, terms, config)) => {
                    self.book.restore(&config, parse_amount(&c.charged).unwrap_or(0), c.signature);
                    let charged = self.charged(&config.id);
                    // Fix round 5 (R5-2): what it earned, as saved; in an older file what its counted
                    // voucher pays of its bill, credited to its key and wallet when the file keeps no
                    // standing (round 4's `paid`, which 1 micro-USDC could set, isn't taken).
                    let billed = c.billed.as_deref().and_then(parse_amount).unwrap_or(0);
                    let earned = match c.earned.as_deref().and_then(parse_amount) {
                        Some(e) => e,
                        None => {
                            let e = charged.min(billed);
                            // Fix round 6 (R6-5): less what a channel already closed (written off)
                            // owed then, which round 4 took off no standing.
                            let credited = if c.written_off { e.saturating_sub(billed.saturating_sub(charged)) } else { e };
                            if !keeps_standing && credited > 0 {
                                for who in [config.seeds.payer_authorizer, config.seeds.payer] {
                                    let s = self.standing.entry(who).or_insert((0, now_ms));
                                    s.0 = s.0.saturating_add(credited);
                                }
                            }
                            e
                        }
                    };
                    if earned > 0 {
                        self.earned.insert(config.id, earned);
                    }
                    // Unknown in an older file: counted from now, so nothing is evicted at once.
                    self.last_active.insert(config.id, c.last_active_ms.unwrap_or(now_ms));
                    if let Some(billed) = c.billed.as_deref().and_then(parse_amount) {
                        self.billed.insert(config.id, billed);
                    }
                    if let Some(n) = c.forgiven {
                        self.forgiven.insert(config.id, n);
                    }
                    if c.remade {
                        self.remade.insert(config.id);
                    }
                    // Review 8 (R8-1): the miss rule goes on from where it was; read at the first round.
                    if let Some(since) = c.missing_since_ms {
                        self.misses.insert(config.id, (since, c.missing_reads.unwrap_or(1).max(1), 0));
                    }
                    if c.written_off {
                        self.written.insert(config.id);
                        // Fix round 6 (R6-1): what it was written off for in all is what it owes.
                        self.written_owed.insert(config.id, billed.saturating_sub(charged));
                    }
                    self.channels.insert(config.id, Entry { requirements: c.requirements, terms, channel_config: c.channel_config, config });
                }
                None => self.foreign.push(v),
            }
        }
        self.trim_standing();
        Ok(())
    }

    /// Channels holding this seller's rent now (open, closing or sealed, or not yet read, and
    /// opens under way), in all and for the buyer whose voucher key is `peer`.
    fn open_counts(&self, peer: &Address) -> (usize, usize) {
        let live = |id: &Address| !self.misses.contains_key(id) && !self.closed_unread(id) && self.book.seen(id).is_none_or(|s| s.0 != ChannelStatus::Distributed);
        let mut all = 0;
        let mut theirs = 0;
        for (id, e) in &self.channels {
            if live(id) {
                all += 1;
                theirs += usize::from(e.config.seeds.payer_authorizer == *peer);
            }
        }
        for (id, who) in &self.opening {
            if !self.channels.contains_key(id) {
                all += 1;
                theirs += usize::from(who == peer);
            }
        }
        (all, theirs)
    }

    /// What `key`'s channels owe this seller for priced answers (fix round 3): what each was billed
    /// less what its newest voucher pays, added up. Fix round 5 (R5-4): a channel closed and written
    /// off owes nothing more (its loss was counted then), so "close this channel and open a new one"
    /// frees a key a residue it couldn't pay held back.
    fn outstanding_of(&self, key: &Address) -> u64 {
        self.channels
            .iter()
            .filter(|(id, e)| e.config.seeds.payer_authorizer == *key && !self.written.contains(*id))
            .map(|(id, _)| self.billed.get(id).copied().unwrap_or(0).saturating_sub(self.charged(id)))
            .fold(0, u64::saturating_add)
    }

    fn forget(&mut self, channel: &Address) -> Result<(), String> {
        self.write_off(channel, wall_ms());
        self.answers.retain(|_, (_, on, _, _)| on != channel);
        self.forgiven.remove(channel);
        self.written.remove(channel);
        self.written_owed.remove(channel);
        self.written_beyond.remove(channel);
        self.closing.remove(channel);
        self.close_unsure.remove(channel);
        self.earned.remove(channel);
        self.book.forget(channel);
        self.channels.remove(channel);
        self.last_active.remove(channel);
        self.misses.remove(channel);
        self.deposits.remove(channel);
        self.billed.remove(channel);
        self.remade.remove(channel);
        self.save()
    }
}

/// An open under way, counted against the caps until it is done.
struct Opening<'a> {
    desk: &'a Mutex<Desk>,
    id: Address,
}

impl Drop for Opening<'_> {
    fn drop(&mut self) {
        self.desk.lock().unwrap_or_else(|e| e.into_inner()).opening.remove(&self.id);
    }
}

/// A payer wallet's deposit under way (M5), released when it is done.
struct Paying<'a> {
    desk: &'a Mutex<Desk>,
    payer: Address,
}

impl Drop for Paying<'_> {
    fn drop(&mut self) {
        self.desk.lock().unwrap_or_else(|e| e.into_inner()).paying.remove(&self.payer);
    }
}

/// A close under way (fix round 6, R6-1): while it runs, no voucher is counted on the channel and
/// no priced serve admitted on it. Released when the close is done (a sealed channel takes neither
/// after, being written off).
struct CloseUnderWay<'a> {
    desk: &'a Mutex<Desk>,
    id: Address,
}

impl Drop for CloseUnderWay<'_> {
    fn drop(&mut self) {
        self.desk.lock().unwrap_or_else(|e| e.into_inner()).closing.remove(&self.id);
    }
}

/// What a pay-out did.
enum PayOut {
    /// Sent with the `distribute`.
    Sent(String),
    /// The `distribute` held back (why); what came before it (a claim, a seal) sent alone.
    BeforeOnly(String, String),
    /// Nothing sent (why).
    Held(String),
}

/// The seller's payment-channel desk, shared by the provider's threads.
pub struct Seller<P: Post> {
    offer: Offer,
    requirements: Requirements,
    terms: Terms,
    wallet: Wallet,
    rpc: Rpc<P>,
    limits: Limits,
    desk: Mutex<Desk>,
    /// One claim round at a time.
    round: Mutex<()>,
    /// Tests: the pin and list hooks of the thread this desk was made on (a provider's requests
    /// are answered on its own threads).
    #[cfg(test)]
    gate_hooks: super::pin::testing::Hooks,
}

fn fail(code: &'static str, detail: impl Into<String>, network: &str) -> SettlementResponse {
    let r = Refusal::new(code, detail);
    SettlementResponse { success: false, error_reason: Some(r.to_string()), payer: None, transaction: String::new(), network: network.into(), amount: None, extra: None }
}

/// A refusal for a deposit under this seller's smallest amount (N5): its stable code
/// ([`code::BELOW_MIN_DEPOSIT`] or [`code::BELOW_MIN_TOP_UP`]), and the smallest amount itself in the
/// response's `amount` (the token's smallest units), so a buyer's app needn't read it from the words.
fn fail_min(code: &'static str, detail: impl Into<String>, least: u64, network: &str) -> SettlementResponse {
    SettlementResponse { amount: Some(least.to_string()), ..fail(code, detail, network) }
}

impl<P: Post> Seller<P> {
    /// A seller desk for `offer`, paid through `wallet`, reading and writing the chain through
    /// `rpc`, saving what it counts to `state` (and taking back what is there), under
    /// [`Limits::default`] (see [`Self::with_limits`]).
    ///
    /// Refused when the offer can't be made on its network ([`offer_refusal`]: G7, G8), when an
    /// endpoint of `rpc` is on another network (G1: `rpc` is pinned to the offer's), or when the
    /// state file is another network's (B3).
    pub fn new(offer: Offer, wallet: Wallet, rpc: Rpc<P>, state: Option<PathBuf>) -> Result<Seller<P>, String> {
        if let Some(why) = offer_refusal(&offer) {
            return Err(why);
        }
        rpc.pin_network(&offer.network)?;
        let requirements = offer.requirements(&wallet.address());
        let terms = requirements.check().map_err(|r| r.to_string())?;
        let mut desk = Desk {
            book: SellerBook::default(),
            channels: HashMap::new(),
            state,
            network: offer.network.clone(),
            foreign: Vec::new(),
            accounts_ready: HashSet::new(),
            last_active: HashMap::new(),
            misses: HashMap::new(),
            deposits: HashMap::new(),
            opening: HashMap::new(),
            paying: HashSet::new(),
            sponsored: Vec::new(),
            signed_by: HashMap::new(),
            failed: HashMap::new(),
            failed_all: Vec::new(),
            billed: HashMap::new(),
            remade: HashSet::new(),
            remade_at: Vec::new(),
            answers: HashMap::new(),
            forgiven: HashMap::new(),
            standing: HashMap::new(),
            earned: HashMap::new(),
            written_off: Vec::new(),
            written_by: HashMap::new(),
            written: HashSet::new(),
            written_owed: HashMap::new(),
            written_beyond: HashMap::new(),
            closing: HashSet::new(),
            close_unsure: HashSet::new(),
            dirty: false,
            saved_at: 0,
        };
        desk.load(wall_ms())?;
        Ok(Seller {
            offer,
            requirements,
            terms,
            wallet,
            rpc,
            limits: Limits::default(),
            desk: Mutex::new(desk),
            round: Mutex::new(()),
            #[cfg(test)]
            gate_hooks: super::pin::testing::Hooks::of_this_thread(),
        })
    }

    /// The same desk under `limits`.
    pub fn with_limits(mut self, limits: Limits) -> Seller<P> {
        self.limits = limits;
        self
    }

    pub fn limits(&self) -> &Limits {
        &self.limits
    }

    fn desk(&self) -> MutexGuard<'_, Desk> {
        self.desk.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The x402 requirements buyers open channels under.
    pub fn requirements(&self) -> &Requirements {
        &self.requirements
    }

    pub fn wallet(&self) -> Address {
        self.wallet.address()
    }

    /// The rent each open locks of this seller's wallet until the channel closes, in lamports: read
    /// from its chain, or [`svm::OPEN_RENT_FALLBACK_LAMPORTS`] when the chain can't be asked (`false`).
    pub fn open_rent(&self) -> (u64, bool) {
        match self.rpc.open_rent() {
            Ok(r) => (r, true),
            Err(_) => (svm::OPEN_RENT_FALLBACK_LAMPORTS, false),
        }
    }

    /// Whether this seller sponsors new deposits now ([`super::pin::deposits_allowed`]: the signed
    /// list, then on mainnet the program pin). The seller co-signs and pays for deposits, so a
    /// changed program or a stop is refused here too, whatever the buyer's build checked. Claims,
    /// payouts and closes never ask it.
    fn deposits_allowed(&self) -> super::pin::Deposits {
        #[cfg(test)]
        return self.gate_hooks.around(|| super::pin::deposits_allowed(&self.rpc, &self.requirements.network));
        #[cfg(not(test))]
        super::pin::deposits_allowed(&self.rpc, &self.requirements.network)
    }

    /// `amount` of this offer's token for a buyer to read: "1.00 USDC", or the token's smallest
    /// units for another token (devnet).
    fn amount_text(&self, amount: u64) -> String {
        let usdc = [svm::USDC_MAINNET, svm::USDC_DEVNET].iter().any(|u| Address::parse(u).is_ok_and(|a| a == self.terms.asset));
        if usdc {
            format!("{} USDC", crate::prices::format_usdc(amount))
        } else {
            format!("{amount} of the token's smallest unit")
        }
    }

    /// Why an open of `id` by the buyer whose voucher key is `peer` isn't taken now (B5): it is being
    /// opened already, or the channels open in all or for that buyer are at their caps.
    ///
    /// Fix round 4 (N5, the loss bound): a buyer that has never paid this seller is refused too while
    /// [`Limits::max_open_unpaid`] channels that never paid are open. Fix round 5: "paid" is the key's
    /// standing ([`MIN_STANDING`], R5-2; a wallet's doesn't lend it to new keys); the day's write-off
    /// budget refuses no open any more (it lowers allowances, R5-3); a wallet or key whose channels
    /// closed owing [`Limits::max_write_off_per_buyer`] beyond what it had paid in the last day is
    /// refused, alone, until that day has passed (paying again doesn't lift it).
    fn open_refusal(&self, desk: &Desk, id: &Address, peer: &Address, payer: &Address, network: &str, now_ms: u64) -> Option<SettlementResponse> {
        if desk.opening.contains_key(id) {
            return Some(fail(code::INVALID_PAYLOAD, "that channel is being opened already", network));
        }
        let (all, theirs) = desk.open_counts(peer);
        if all >= self.limits.max_open {
            return Some(fail(code::INVALID_PAYLOAD, format!("this seller has {all} channels open, the most it takes now; try another provider or later"), network));
        }
        if theirs >= self.limits.max_open_per_peer {
            return Some(fail(code::INVALID_PAYLOAD, format!("this buyer has {theirs} channels open with this seller, the most it takes; close one first"), network));
        }
        if !desk.has_paid(peer) {
            let unpaid = desk.open_unpaid();
            if self.limits.max_open_unpaid > 0 && unpaid >= self.limits.max_open_unpaid {
                return Some(fail(code::INVALID_PAYLOAD, format!("this seller has {unpaid} channels open that haven't paid it yet, the most it takes from new buyers; try another provider or later"), network));
            }
        }
        if self.limits.max_write_off_per_buyer > 0 {
            for (who, what) in [(payer, "wallet"), (peer, "node key")] {
                let lost = desk.written_by_today(who, now_ms);
                if lost >= self.limits.max_write_off_per_buyer {
                    return Some(fail(code::INVALID_PAYLOAD, format!("channels of this {what} closed owing this seller {} in the last day, more than it had paid it, so this seller opens no channel for it until a day after; try another provider", self.amount_text(lost)), network));
                }
            }
        }
        None
    }

    /// The program's treasury owner on this offer's network.
    fn treasury_owner(network: &str) -> Address {
        let owner = if network == svm::NETWORK_DEVNET { program::TREASURY_OWNER_DEVNET } else { program::TREASURY_OWNER_MAINNET };
        Address::parse(owner).expect("a constant address")
    }

    /// A buyer's request to open or top up a channel (an x402 `deposit` payload carrying its
    /// signed transaction): checked to be exactly the canonical setup for this seller's offer and
    /// within its [`Limits`] (B5: the compute and priority fee it would pay, the smallest top-up,
    /// the deposits a channel may make an hour, the channels open in all and per buyer), dry-run,
    /// co-signed by this seller's wallet (which pays its fee and, for an open, the rent), sent
    /// until it lands or its blockhash expires (G2), and read back from the chain. Answered with
    /// the specification's settlement response. Nothing is signed or sent for a refused one.
    pub fn deposit(&self, payload: &PaymentPayload, now_ms: u64) -> SettlementResponse {
        let network = self.requirements.network.clone();
        if payload.accepted != self.requirements {
            return fail(code::INVALID_PAYLOAD, "that isn't this seller's current offer; ask for its quote again", &network);
        }
        let Payload::Deposit { channel_config, voucher, authorization, deposit } = &payload.payload else {
            return fail(code::PAYLOAD_TYPE, "only a deposit opens or tops up a channel", &network);
        };
        if voucher.is_some() || authorization.is_some() {
            return fail(code::INVALID_PAYLOAD, "this seller is paid after each answer: a deposit carries no voucher", &network);
        }
        let config = match channel_config.check(&self.terms) {
            Ok(c) => c,
            Err(r) => return fail(r.code, r.detail, &network),
        };
        let Some(amount) = parse_amount(&deposit.amount).filter(|a| *a > 0) else {
            return fail(code::INVALID_PAYLOAD, "the deposit's amount isn't a positive whole number", &network);
        };
        let peer = config.seeds.payer_authorizer;
        let payer = config.seeds.payer;
        // The limits, all before the chain is asked anything (B5).
        let opening = {
            let mut desk = self.desk();
            // N3 (review 24 Dec): sponsored deposits that failed on chain cost this seller their fee,
            // so a wallet or buyer whose deposits keep failing is refused for the hour, and past
            // a limit in all only wallets already paying a channel here are taken.
            let failed = in_hour(desk.failed.get(&payer), now_ms).max(in_hour(desk.failed.get(&peer), now_ms));
            if failed >= MAX_FAILED_PER_HOUR {
                return fail(code::INVALID_PAYLOAD, format!("{failed} deposits from that wallet or buyer failed on chain in the last hour, the most this seller sponsors; try again later"), &network);
            }
            let known = desk.channels.values().any(|e| e.config.seeds.payer == payer);
            desk.failed_all.retain(|t| now_ms.saturating_sub(*t) < DEPOSIT_WINDOW_MS);
            if !known && desk.failed_all.len() >= MAX_FAILED_IN_ALL_PER_HOUR {
                return fail(code::INVALID_PAYLOAD, format!("this seller has had {} deposits fail on chain this hour; it takes deposits from new wallets again later", desk.failed_all.len()), &network);
            }
            desk.sponsored.retain(|t| now_ms.saturating_sub(*t) < DEPOSIT_WINDOW_MS);
            if desk.sponsored.len() >= self.limits.max_sponsored_per_hour as usize {
                return fail(code::INVALID_PAYLOAD, format!("this seller has sponsored {} deposits this hour, the most it does; try again later", desk.sponsored.len()), &network);
            }
            let opening = !desk.channels.contains_key(&config.id);
            if opening && amount < self.offer.min_deposit {
                return fail_min(code::BELOW_MIN_DEPOSIT, format!("a channel opens with at least {}", self.amount_text(self.offer.min_deposit)), self.offer.min_deposit, &network);
            }
            if !opening && amount < self.limits.min_top_up {
                return fail_min(code::BELOW_MIN_TOP_UP, format!("a top-up is at least {}", self.amount_text(self.limits.min_top_up)), self.limits.min_top_up, &network);
            }
            let recent = in_hour(desk.deposits.get(&config.id), now_ms);
            if recent >= self.limits.max_deposits_per_hour as usize {
                return fail(code::INVALID_PAYLOAD, format!("this channel has had {recent} deposits in the last hour, the most this seller takes; try again later"), &network);
            }
            // N3: the same limit for one payer wallet, and for one buyer, across their channels.
            let theirs = in_hour(desk.signed_by.get(&payer), now_ms).max(in_hour(desk.signed_by.get(&peer), now_ms));
            if theirs >= self.limits.max_deposits_per_hour as usize {
                return fail(code::INVALID_PAYLOAD, format!("that wallet or buyer has made {theirs} deposits at this seller in the last hour, the most it takes; try again later"), &network);
            }
            if opening {
                if let Some(refusal) = self.open_refusal(&desk, &config.id, &peer, &payer, &network, now_ms) {
                    return refusal;
                }
            }
            opening
        };
        // G4 and the stop switch: after the cheap checks, before any chain read, dry run or
        // signature. The reason goes to the buyer in its words (`deposits_paused`).
        if let super::pin::Deposits::Refused(r) = self.deposits_allowed() {
            tracing::warn!(code = r.code(), "payment channels: a buyer's deposit refused: {r}");
            return fail(code::DEPOSITS_PAUSED, r.to_buyer(), &network);
        }
        // From here to the commit, the chain is called with the book unlocked.
        let slot = match self.rpc.slot() {
            Ok(s) => s,
            Err(e) => return fail(code::SETTLEMENT_SIMULATION, format!("the chain can't be read: {e}"), &network),
        };
        let checked = match program::check_setup_with(&deposit.transaction, &self.terms, &config, amount, None, slot, &self.limits.sponsoring) {
            Ok(c) => c,
            Err(r) => return fail(r.code, r.detail, &network),
        };
        if matches!(checked.setup, Setup::Open { .. }) != opening {
            return fail(code::SETUP_TRANSACTION, if opening { "this channel isn't open yet: open it first" } else { "this channel is open already: top it up" }, &network);
        }
        // Fix round 3 (F5): no new channel while this seller's SOL is below what it keeps for its own
        // exits, plus the open's rent. Read only now, for a transaction its wallet signed.
        if opening && self.limits.sol_reserve > 0 {
            let (rent, _) = self.open_rent();
            match self.rpc.balance(&self.wallet.address()) {
                Ok(lamports) if lamports >= self.limits.sol_reserve.saturating_add(rent) => {}
                Ok(lamports) => {
                    tracing::warn!(lamports, reserve = self.limits.sol_reserve, rent, "payment channels: this seller's SOL is below its reserve; it opens no new channel");
                    return fail(code::INVALID_PAYLOAD, "this seller is low on the SOL it keeps for closing its channels, so it opens no new channel now; try another provider or later", &network);
                }
                Err(e) => return fail(code::SETTLEMENT_SIMULATION, format!("the chain can't be read: {e}"), &network),
            }
        }
        // R1 (review 24 Dec, third): an open counts against the caps only from here, once it is the
        // canonical transaction its wallet signed: unsigned payloads hold no slot while the chain is
        // asked. The caps are checked again as the slot is taken.
        let _opening = if opening {
            let mut desk = self.desk();
            if let Some(refusal) = self.open_refusal(&desk, &config.id, &peer, &payer, &network, now_ms) {
                return refusal;
            }
            desk.opening.insert(config.id, peer);
            Some(Opening { desk: &self.desk, id: config.id })
        } else {
            None
        };
        // M5: one sponsored deposit under way per payer wallet. Taken only now (N3, review 24 Dec),
        // once the transaction is the canonical one and signed by that wallet: anyone naming a
        // stranger's wallet is refused above without holding it.
        let _paying = {
            let mut desk = self.desk();
            if !desk.paying.insert(payer) {
                return fail(code::INVALID_PAYLOAD, "a deposit from that wallet is being sent already; wait for it", &network);
            }
            Paying { desk: &self.desk, payer }
        };
        match self.rpc.simulate(&checked.transaction) {
            Ok(sim) if sim.error.is_none() => {}
            Ok(sim) => return fail(code::SETTLEMENT_SIMULATION, format!("the chain would refuse it: {} [{}]", sim.error.unwrap_or_default(), sim.logs.iter().rev().take(3).rev().cloned().collect::<Vec<_>>().join(" | ")), &network),
            Err(e) => return fail(code::SETTLEMENT_SIMULATION, e, &network),
        }
        let mut tx = checked.transaction;
        if let Err(e) = tx.sign(self.wallet.key()) {
            return fail(code::SETUP_TRANSACTION, e, &network);
        }
        {
            let mut desk = self.desk();
            note_hourly(&mut desk.deposits, config.id, now_ms);
            note_hourly(&mut desk.signed_by, payer, now_ms);
            note_hourly(&mut desk.signed_by, peer, now_ms);
        }
        let id = tx.id();
        let landing = self.rpc.send_until_landed(&tx, None);
        {
            let mut desk = self.desk();
            match &landing {
                // It landed, or may have: counted against the hourly cap in all (M5, N3).
                Landing::Confirmed | Landing::Unknown(_) => desk.sponsored.push(now_ms),
                // It failed on chain: its fee is spent (N3).
                Landing::FailedOnChain(_) => {
                    note_hourly(&mut desk.failed, payer, now_ms);
                    note_hourly(&mut desk.failed, peer, now_ms);
                    desk.failed_all.push(now_ms);
                }
                Landing::Expired | Landing::Refused(_) => {}
            }
        }
        match landing {
            Landing::Confirmed => {}
            Landing::Expired => return fail(code::SETTLEMENT_SIMULATION, format!("its blockhash expired before it landed ({id}): build it again"), &network),
            Landing::FailedOnChain(e) => return fail(code::SETTLEMENT_SIMULATION, format!("it failed on chain ({id}): {e}"), &network),
            Landing::Refused(e) => return fail(code::SETTLEMENT_SIMULATION, format!("sending it failed: {e}"), &network),
            Landing::Unknown(e) => {
                // It may still land: an open is kept in the book unread, so the next round takes
                // it in if it did (its rent is this seller's), or forgets it once surely absent.
                if opening {
                    let mut desk = self.desk();
                    if !desk.channels.contains_key(&config.id) {
                        desk.book.restore(&config, 0, None);
                        desk.channels.insert(config.id, Entry { requirements: self.requirements.clone(), terms: self.terms.clone(), channel_config: channel_config.clone(), config });
                        desk.last_active.insert(config.id, now_ms);
                        let _ = desk.save();
                    }
                }
                // N6 (review 24 Dec): not a refusal: the buyer looks for it on chain.
                return fail(code::DEPOSIT_SENT_UNCONFIRMED, format!("whether it landed isn't known ({id}): {e}; read the channel before trying again"), &network);
            }
        }
        // M7 (review 23 Dec): a confirmed open is this seller's channel (its rent is in it) whether or
        // not the read just after succeeds: kept in the book first, read again by the next round.
        if opening {
            let mut desk = self.desk();
            if !desk.channels.contains_key(&config.id) {
                desk.book.restore(&config, 0, None);
                desk.channels.insert(config.id, Entry { requirements: self.requirements.clone(), terms: self.terms.clone(), channel_config: channel_config.clone(), config });
                desk.last_active.insert(config.id, now_ms);
                let _ = desk.save();
            }
        }
        // N6: from here the deposit has landed: a failed read is "sent, not confirmed yet", which
        // the buyer resolves from the chain, never a refusal (a retry would be a second deposit).
        let account = match self.rpc.channel(&config.id) {
            Ok(Some(a)) => a,
            Ok(None) => return fail(code::DEPOSIT_SENT_UNCONFIRMED, format!("sent ({id}), but the channel isn't on chain yet; it is read again"), &network),
            Err(e) => return fail(code::DEPOSIT_SENT_UNCONFIRMED, format!("sent ({id}), but the channel can't be read now: {e}; it is read again"), &network),
        };
        let mut desk = self.desk();
        if let Err(r) = desk.book.observe(&self.terms, &config, &account, now_ms) {
            return fail(code::DEPOSIT_SENT_UNCONFIRMED, format!("sent ({id}), but the channel as read doesn't check out: {r}; it is read again"), &network);
        }
        desk.channels.entry(config.id).or_insert_with(|| Entry { requirements: self.requirements.clone(), terms: self.terms.clone(), channel_config: channel_config.clone(), config });
        // Fix round 4 (N5): a top-up keeps a channel that paid from idling out; one that never paid
        // keeps its clock (a top-up, refunded at the close, doesn't hold its slot).
        if opening || desk.paying(&config.id) {
            desk.last_active.insert(config.id, now_ms);
        }
        desk.misses.remove(&config.id);
        let saved = desk.save();
        let extra = ResponseExtra { commitment_id: None, charged_amount: "0".into(), channel_state: desk.book.state(&config.id), voucher: None };
        SettlementResponse { success: true, error_reason: saved.err(), payer: Some(config.seeds.payer.to_string()), transaction: id, network, amount: Some(amount.to_string()), extra: Some(extra) }
    }

    /// Take in a channel under this seller's current offer, as the chain shows it (`account`, read
    /// at `now_ms`): for a channel opened other than through [`Self::deposit`]. Refused unless it is
    /// set up as the offer requires.
    pub fn observe(&self, channel_config: &ChannelConfig, account: &svm::Channel, now_ms: u64) -> Result<(), String> {
        let config = channel_config.check(&self.terms).map_err(|r| r.to_string())?;
        let mut desk = self.desk();
        desk.book.observe(&self.terms, &config, account, now_ms).map_err(|r| r.to_string())?;
        desk.channels.entry(config.id).or_insert_with(|| Entry { requirements: self.requirements.clone(), terms: self.terms.clone(), channel_config: channel_config.clone(), config });
        desk.last_active.entry(config.id).or_insert(now_ms);
        desk.save()
    }

    /// Read a channel from the chain again, into the book. Returns the account, None when the
    /// chain doesn't show it. A channel not shown is NOT forgotten on that read (B3): it is
    /// counted as a miss, takes no voucher meanwhile, and is forgotten only when
    /// [`MISSES_TO_FORGET`] reads at least [`MISS_SPAN_MS`] apart agree, on an RPC shown to be on
    /// this seller's network ([`Self::look_after`]), or at once after this seller's own confirmed
    /// transaction closed it.
    pub fn refresh(&self, channel: &Address, now_ms: u64) -> Result<Option<svm::Channel>, String> {
        let entry = self.desk().channels.get(channel).ok_or("this seller doesn't know that channel")?.clone();
        let read = self.rpc.channel(channel)?;
        let mut desk = self.desk();
        match read {
            Some(account) => {
                desk.book.observe(&entry.terms, &entry.config, &account, now_ms).map_err(|r| r.to_string())?;
                if desk.misses.remove(channel).is_some() {
                    desk.dirty = true;
                }
                // R7-3: a close that may have landed is decided by the first read: still open, it
                // didn't (it takes vouchers again); anything else, it did.
                if desk.close_unsure.remove(channel) && !matches!(account.status, ChannelStatus::Open | ChannelStatus::Closing) {
                    desk.write_off(channel, now_ms);
                    let _ = desk.save();
                }
                Ok(Some(account))
            }
            None => {
                let miss = desk.misses.entry(*channel).or_insert((now_ms, 0, now_ms));
                miss.1 += 1;
                miss.2 = now_ms;
                // R8-1: saved (by the round's end, or the next flush), so a restart keeps the count.
                desk.dirty = true;
                Ok(None)
            }
        }
    }

    /// Forget a channel the chain hasn't shown for long enough (B3): see [`Self::refresh`].
    fn forget_if_long_gone(&self, channel: &Address, now_ms: u64) -> Result<bool, String> {
        let Some((first, count, _)) = self.desk().misses.get(channel).copied() else { return Ok(false) };
        if count < MISSES_TO_FORGET || now_ms.saturating_sub(first) < MISS_SPAN_MS || !self.rpc.on_network(&self.offer.network) {
            return Ok(false);
        }
        self.desk().forget(channel)?;
        Ok(true)
    }

    /// After this seller's own confirmed transaction that may have closed `channel` (a close's
    /// pay-out, which past the open-slot window deletes the account, or a reclaim): read it.
    /// Review 7 (R7-1): one gone is kept on the desk, written off and marked missing (the read
    /// counted a miss), until the miss rule forgets it ([`Self::forget_if_long_gone`]: 3 reads over
    /// 6 hours). An answer handed over after the close is then still billed on it, and written off
    /// standing first; missing, it counts for no cap, and nothing more is sent for it.
    fn read_after_own_close(&self, channel: &Address, now_ms: u64) -> Result<(), String> {
        if self.refresh(channel, now_ms)?.is_none() {
            let mut desk = self.desk();
            desk.write_off(channel, now_ms);
            let _ = desk.save();
        }
        Ok(())
    }

    /// Review 7 (R7-3): a close whose send failed may still have landed (its outcome unknown).
    /// Before its guard is let go the chain is read: sealed or paid out, it closed (written off);
    /// open or closing, it didn't, and takes vouchers again; gone or unreadable, it takes none until
    /// a read shows which ([`Self::refresh`]), or the miss rule forgets it (written off then).
    fn after_failed_close(&self, channel: &Address, now_ms: u64) {
        match self.refresh(channel, now_ms) {
            Ok(Some(a)) if matches!(a.status, ChannelStatus::Open | ChannelStatus::Closing) => {}
            Ok(Some(_)) => self.sealed_now(channel, now_ms),
            Ok(None) | Err(_) => {
                self.desk().close_unsure.insert(*channel);
            }
        }
    }

    /// An answer's voucher, checked ([`SellerBook::check_paid`]), reading the channel from the
    /// chain first when this seller's copy is over a minute old. A buyer behind this seller's
    /// count is told where it stands ([`PaidRefusal::behind`]).
    #[allow(clippy::result_large_err)] // boxing the refusal would change this public signature and its callers; not a hot path
    pub fn check_paid(&self, channel: &Address, amount: u64, total: u64, signature: &[u8; 64], now_ms: u64) -> Result<Paid, PaidRefusal> {
        let plain = |reason: String| PaidRefusal { reason, behind: None };
        let stale = {
            let desk = self.desk();
            desk.channels.contains_key(channel) && (desk.book.needs_fresh_read(channel, now_ms) || desk.misses.contains_key(channel))
        };
        if stale && self.refresh(channel, now_ms).map_err(plain)?.is_none() {
            return Err(plain("the channel isn't on chain (as this seller's node reads it now)".into()));
        }
        let desk = self.desk();
        if !desk.takes_vouchers(channel) {
            return Err(plain(Refusal::new(code::CLOSE_STATE, CLOSED_TO_VOUCHERS).to_string()));
        }
        desk.book.check_paid(channel, amount, total, signature, now_ms).map_err(|r| {
            // Fix round 3: a voucher at or below the one held is the buyer behind (a co-signed reply
            // it never got, or its own count gone back).
            let behind = (r.code == code::CUMULATIVE_AMOUNT_MISMATCH && total <= desk.charged(channel))
                .then(|| Some((desk.book.state(channel)?, desk.book.voucher_state(channel)?)))
                .flatten();
            PaidRefusal { reason: r.to_string(), behind }
        })
    }

    /// Count a checked voucher and save. An error when saving failed (the count stands). What
    /// it pays of what the channel was billed is credited to its buyer's standing (fix round 5, R5-2:
    /// a voucher beyond the bill adds nothing).
    ///
    /// Fix round 6 (R6-1): not counted on a channel closed or being closed since it was checked (its
    /// close claims what was counted before): an error saying so.
    pub fn count_paid(&self, paid: Paid) -> Result<ResponseExtra, String> {
        let mut desk = self.desk();
        let now = wall_ms();
        let channel = paid.channel;
        if !desk.takes_vouchers(&channel) {
            return Err(format!("{CLOSED_TO_VOUCHERS}; the voucher wasn't counted"));
        }
        let reply = desk.book.count_paid(paid);
        desk.paid_now(&channel, now);
        desk.save().map(|()| reply)
    }

    /// Fix round 4 (N1): bill the priced answer under nonce `answer`, which its provider delivered
    /// from its serve `serve` (fix round 5, R5-1: an id the provider gives each serve it admits), at
    /// `amount` in all on `channel` (a stream as its polls return frames; a buffered answer as it is
    /// handed over). Whatever this seller billed the same answer of the same serve before, on any
    /// channel, is replaced, never anything else: one answer can't take away more than it added, and
    /// a nonce used again by another serve adds its own bill. Nothing for a channel this seller
    /// doesn't know. Saved within [`BILL_SAVE_EVERY_MS`] (N7).
    pub fn bill_answer(&self, channel: &Address, answer: &[u8; 16], serve: u64, amount: u64) {
        self.bill_answer_at(channel, answer, serve, amount, wall_ms());
    }

    /// [`Self::bill_answer`] at `now_ms`.
    pub(crate) fn bill_answer_at(&self, channel: &Address, answer: &[u8; 16], serve: u64, amount: u64, now_ms: u64) {
        let mut desk = self.desk();
        if desk.bill_answer(channel, *answer, serve, amount, now_ms) {
            desk.note_billed();
        }
    }

    /// Whether this seller holds an answer's bill under `nonce` that no voucher has settled yet (fix
    /// round 5, R5-1): its provider refuses a new serve under that nonce.
    pub fn holds_answer(&self, nonce: &[u8; 16]) -> bool {
        self.desk().answers.contains_key(nonce)
    }

    /// A priced answer was admitted on `channel` now (fix round 5, R5-8): the channel is active (a
    /// channel that never paid is closed an hour after its last activity, not its open).
    pub fn touch(&self, channel: &Address) {
        let mut desk = self.desk();
        if desk.channels.contains_key(channel) {
            desk.last_active.insert(*channel, wall_ms());
        }
    }

    /// What the buyer whose voucher key is `key` has paid this seller, less what its channels closed
    /// owing (fix round 5, R5-2): vouchers count only for what they pay of answers billed.
    pub fn standing(&self, key: &Address) -> u64 {
        self.desk().standing_of(key)
    }

    /// What the channels of the buyer whose voucher key is `key` may owe this seller (fix round 5,
    /// R5-2, R5-3): [`earned_allowance`] of `max_unpaid` (`--channel-max-unpaid`), `new`
    /// (`--channel-max-unpaid-new`; None: the whole of `max_unpaid` at once) and its standing. While
    /// buyers cost this seller [`Limits::max_write_off_per_day`] or more in the day beyond what they
    /// had paid, `new` / [`DEGRADED_DIVISOR`] instead of `new` (what the key earned is kept).
    pub fn allowance(&self, key: &Address, max_unpaid: u64, new: Option<u64>, now_ms: u64) -> Allowance {
        let desk = self.desk();
        let standing = desk.standing_of(key);
        let Some(new) = new else { return Allowance { amount: max_unpaid, standing, earned: false, lowered: false } };
        let full = earned_allowance(max_unpaid, new, standing);
        let spent = full < max_unpaid && self.limits.max_write_off_per_day > 0 && desk.unpaid_cost_today(now_ms) >= self.limits.max_write_off_per_day;
        let amount = if spent { earned_allowance(max_unpaid, new / DEGRADED_DIVISOR, standing) } else { full };
        Allowance { amount, standing, earned: amount < max_unpaid, lowered: amount < full }
    }

    /// Fix round 4: the priced answer under `answer` was paid by a voucher on channel `on` for
    /// `charge` (its receipt co-signed; the voucher counted before this). Its bill moves to `on` if
    /// it was billed on another of the buyer's channels. A charge below its bill by at most
    /// `tolerance` ([`crate::prices::Price::forgiven`]) is taken as the bill, at most
    /// [`MAX_FORGIVEN_PER_CHANNEL`] times on a channel (N3); a larger shortfall, or one past that,
    /// stays owed. Returns (what the answer was billed, what it is billed now).
    pub fn settle_answer(&self, answer: &[u8; 16], serve: u64, on: &Address, charge: u64, tolerance: u64) -> (u64, u64) {
        let mut desk = self.desk();
        let now = wall_ms();
        // Fix round 5 (R5-1): only the answer of that serve.
        let Some((_, was_on, billed, _)) = desk.answers.get(answer).copied().filter(|a| a.0 == serve) else { return (0, 0) };
        // Fix round 6 (R6-1): its voucher wasn't counted on a channel closed or being closed, so it
        // isn't paid: its bill stays where it is.
        if !desk.takes_vouchers(on) {
            return (billed, billed);
        }
        if was_on != *on && !desk.bill_answer(on, *answer, serve, billed, now) {
            return (billed, billed);
        }
        let mut now_billed = billed;
        let short = billed.saturating_sub(charge);
        let forgiven = desk.forgiven.get(on).copied().unwrap_or(0);
        if short > 0 && short <= tolerance && forgiven < MAX_FORGIVEN_PER_CHANNEL {
            desk.bill_answer(on, *answer, serve, charge, now);
            desk.forgiven.insert(*on, forgiven + 1);
            now_billed = charge;
        }
        // Paid: its bill is final.
        desk.answers.remove(answer);
        desk.paid_now(on, now);
        desk.note_billed();
        (billed, now_billed)
    }

    /// Save what changed since the last save (N7): billing within [`BILL_SAVE_EVERY_MS`] of a save
    /// waits for this. Called every few seconds and at exit.
    pub fn flush(&self) {
        let mut desk = self.desk();
        if desk.dirty {
            if let Err(e) = desk.save() {
                tracing::warn!(error = %e, "payment channels: state not saved");
            }
        }
    }

    /// Whether the buyer whose voucher key (or wallet) is `key` has standing at this seller: it paid
    /// at least [`MIN_STANDING`] of answers it was billed, beyond what it closed owing (fix round 4;
    /// fix round 5, R5-2).
    pub fn has_paid(&self, key: &Address) -> bool {
        self.desk().has_paid(key)
    }

    /// What closes wrote off in the last day beyond their buyers' standing (fix round 4; fix round
    /// 5: only that part).
    pub fn written_off_today(&self, now_ms: u64) -> u64 {
        self.desk().written_off_today(now_ms)
    }

    /// What the channels of the buyer whose voucher key is `buyer` owe this seller now (fix round 3):
    /// billed, less what their newest vouchers pay.
    pub fn outstanding(&self, buyer: &Address) -> u64 {
        self.desk().outstanding_of(buyer)
    }

    /// What `channel` was billed in all, and what its newest voucher pays (fix round 3).
    pub fn billed_and_paid(&self, channel: &Address) -> (u64, u64) {
        let desk = self.desk();
        (desk.billed.get(channel).copied().unwrap_or(0), desk.charged(channel))
    }

    /// Whether the buyer whose voucher key is `buyer` has a channel this seller knows (R2: its
    /// payment-channel messages aren't shed for strangers').
    pub fn knows_buyer(&self, buyer: &Address) -> bool {
        self.desk().channels.values().any(|e| e.config.seeds.payer_authorizer == *buyer)
    }

    /// A buyer's newest voucher, sent on its own (fix round 3: until this seller acknowledges it, at
    /// its start, on reconnecting, before it closes). Counted when it is above the one held; the
    /// answer carries this seller's count either way (`channelState`, and with a higher count than
    /// the buyer's the voucher it rests on, `voucher`), so the buyer can confirm or catch up. Only the
    /// channel's buyer (`asker`, authenticated by the caller) may send one.
    pub fn take_voucher(&self, channel: &Address, asker: &Address, total: u64, signature: &[u8; 64], now_ms: u64) -> SettlementResponse {
        let network = self.requirements.network.clone();
        match self.voucher_signer(channel) {
            None => return fail(code::CHANNEL_STATE, "this seller doesn't know that channel", &network),
            Some(signer) if signer != *asker => return fail(code::VOUCHER_SIGNATURE, "only the channel's buyer can pay on it", &network),
            Some(_) => {}
        }
        let (state, voucher, saved) = match self.check_paid_voucher(channel, total, signature, now_ms) {
            Ok(Some(paid)) => {
                let saved = match self.count_paid(paid) {
                    // R6-1: a close began since it was checked: not counted.
                    Err(e) if e.starts_with(CLOSED_TO_VOUCHERS) => return fail(code::CLOSE_STATE, CLOSED_TO_VOUCHERS, &network),
                    r => r.err(),
                };
                let desk = self.desk();
                (desk.book.state(channel), None, saved)
            }
            Ok(None) => {
                // Behind: the voucher the count rests on, as proof the buyer signed it (N13).
                let desk = self.desk();
                let proof = desk.book.voucher_state(channel).filter(|_| desk.charged(channel) > total).map(|v| super::wire::BatchVoucher { channel_id: channel.to_string(), max_claimable_amount: v.signed_max_claimable, expires_at: v.expires_at, signature: v.signature });
                (desk.book.state(channel), proof, None)
            }
            Err(r) => return fail(r.code, r.detail, &network),
        };
        let extra = ResponseExtra { commitment_id: None, charged_amount: "0".into(), channel_state: state, voucher };
        SettlementResponse { success: true, error_reason: saved, payer: None, transaction: String::new(), network, amount: Some(total.to_string()), extra: Some(extra) }
    }

    /// [`SellerBook::check_voucher`], reading the channel first when this seller's copy is old.
    /// `Ok(None)`: the voucher pays nothing more than the one held.
    fn check_paid_voucher(&self, channel: &Address, total: u64, signature: &[u8; 64], now_ms: u64) -> Result<Option<Paid>, Refusal> {
        let stale = {
            let desk = self.desk();
            desk.book.needs_fresh_read(channel, now_ms) || desk.misses.contains_key(channel)
        };
        if stale {
            match self.refresh(channel, now_ms) {
                Ok(Some(_)) => {}
                Ok(None) => return Err(Refusal::new(code::CHANNEL_STATE, "the channel isn't on chain (as this seller's node reads it now)")),
                Err(e) => return Err(Refusal::new(code::CHANNEL_STATE, e)),
            }
        }
        let desk = self.desk();
        if !desk.takes_vouchers(channel) {
            return Err(Refusal::new(code::CLOSE_STATE, CLOSED_TO_VOUCHERS));
        }
        if total <= desk.charged(channel) {
            return Ok(None);
        }
        desk.book.check_voucher(channel, total, signature, now_ms).map(Some)
    }

    /// The voucher key (the buyer's) of a channel this seller knows.
    pub fn voucher_signer(&self, channel: &Address) -> Option<Address> {
        self.desk().channels.get(channel).map(|e| e.config.seeds.payer_authorizer)
    }

    /// The voucher key of the buyer whose open of `channel` this seller is still sending or
    /// confirming (fix round 10); None when no open of it is under way.
    pub fn opening_signer(&self, channel: &Address) -> Option<Address> {
        self.desk().opening.get(channel).copied()
    }

    /// The channel's buyer as far as this seller knows: its voucher key once the channel is on its
    /// desk ([`Self::voucher_signer`]), or while its open is still being confirmed
    /// ([`Self::opening_signer`]), so that buyer's close is answered "ask again", not refused as a
    /// stranger's.
    pub fn buyer_of(&self, channel: &Address) -> Option<Address> {
        self.voucher_signer(channel).or_else(|| self.opening_signer(channel))
    }

    /// Whether the buyer whose voucher key is `buyer` can pay `needed` more from a channel with
    /// this seller: one that is open, with at least that much left beyond what it has been charged
    /// or billed (fix round 3: what its answers were billed and isn't paid yet is held in it too).
    /// Reads the channel from the chain when this seller's copy is over a minute old. Returns the
    /// channel, or why not.
    pub fn can_pay(&self, buyer: &Address, needed: u64, now_ms: u64) -> Result<Address, String> {
        let mine: Vec<(Address, bool)> = {
            let desk = self.desk();
            // Fix round 6 (R6-1): not one closed or being closed (an answer on it couldn't be paid).
            desk.channels.iter().filter(|(id, e)| e.config.seeds.payer_authorizer == *buyer && desk.takes_vouchers(id)).map(|(id, _)| (*id, desk.book.needs_fresh_read(id, now_ms) || desk.misses.contains_key(id))).collect()
        };
        if mine.is_empty() {
            return Err("open a payment channel with this provider to be served its priced models".into());
        }
        let mut best = 0;
        for (id, stale) in mine {
            if stale && self.refresh(&id, now_ms)?.is_none() {
                continue;
            }
            let desk = self.desk();
            if let Some((ChannelStatus::Open, deposit, _)) = desk.book.seen(&id) {
                let left = deposit.saturating_sub(desk.charged(&id).max(desk.billed.get(&id).copied().unwrap_or(0)));
                if left >= needed {
                    return Ok(id);
                }
                best = best.max(left);
            }
        }
        Err(format!("the payment channel with this provider has {best} left; this request may cost up to {needed}: top it up"))
    }

    /// What can be claimed on a channel now.
    pub fn claim(&self, channel: &Address) -> Option<super::ledger::Claim> {
        self.desk().book.claim(channel)
    }

    /// Every channel this seller knows, with its chain status as last read (deposit, settled) and
    /// what it has counted.
    pub fn channels(&self) -> Vec<KnownChannel> {
        let desk = self.desk();
        desk.book.saved().into_iter().map(|(id, charged, _)| (id, desk.book.seen(&id), charged)).collect()
    }

    /// Send `ixs` paid by this seller's wallet and wait until they land (no lock held): a compute
    /// limit and a priority fee under this seller's ceiling on every one (G2, [`Rpc::submit`]).
    fn send(&self, ixs: &[Instruction]) -> Result<String, String> {
        self.rpc.submit(self.wallet.key(), &[], ixs, self.limits.sponsoring.max_micro_lamports)
    }

    /// Whether a `distribute` of `entry`'s channel now would send any money to the treasury
    /// (Cantina 3.1.4): `Some(why)` when payTo's token account can't be paid into, or, with a
    /// refund due (`refund_due`), the buyer's can't. A missing treasury or payTo account is made
    /// (its instruction added to `creates`); a missing buyer's account is not: the buyer makes it
    /// in its own `withdraw_payer`, which never forfeits.
    fn payout_blocker(&self, entry: &Entry, refund_due: bool, fund_buyer: bool, creates: &mut Vec<Instruction>) -> Result<Option<String>, String> {
        let (asset, token) = (entry.terms.asset, entry.terms.token_program);
        let treasury = Self::treasury_owner(&entry.terms.network);
        let treasury_ata = svm::associated_token_account(&treasury, &asset, &token);
        if !self.desk().accounts_ready.contains(&treasury_ata) {
            if self.rpc.account(&treasury_ata)?.is_some() {
                self.desk().accounts_ready.insert(treasury_ata);
            } else {
                creates.push(program::create_token_account(&self.wallet.address(), &treasury, &asset, &token));
            }
        }
        let pay_to = entry.terms.pay_to;
        match self.rpc.token_account_health(&svm::associated_token_account(&pay_to, &asset, &token), &pay_to, &asset, &token)? {
            TokenAccountHealth::Usable => {}
            TokenAccountHealth::Missing => creates.push(program::create_token_account(&self.wallet.address(), &pay_to, &asset, &token)),
            other => return Ok(Some(format!("payTo's token account is {other:?}: a pay-out would go to the treasury"))),
        }
        if refund_due {
            let payer = entry.config.seeds.payer;
            match self.rpc.token_account_health(&svm::associated_token_account(&payer, &asset, &token), &payer, &asset, &token)? {
                TokenAccountHealth::Usable => {}
                // M2 (review 23 Dec): only gone (closed when empty): made again by this seller in the
                // pay-out's transaction, so the refund lands in it and the earnings aren't held.
                // N2 (review 24 Dec): only in a round this seller starts; a buyer that asks to close
                // (`refund`) makes its own account first.
                // F5 (fix round 3): at most once per channel, only for a channel that held a real
                // deposit (at least the smallest top-up), and at most MAX_REMADE_PER_HOUR an hour in
                // all. Otherwise the refund waits for the buyer's own withdraw_payer, which makes the
                // account itself and never forfeits.
                TokenAccountHealth::Missing => {
                    if !fund_buyer {
                        return Ok(Some("the buyer's USDC account is gone: make it again (its rent is the buyer's), then ask to close again".to_string()));
                    }
                    let now = wall_ms();
                    let id = entry.config.id;
                    let held = {
                        let mut desk = self.desk();
                        desk.remade_at.retain(|t| now.saturating_sub(*t) < DEPOSIT_WINDOW_MS);
                        let deposit = desk.book.seen(&id).map_or(0, |s| s.1);
                        // N6 (fix round 4): only for a channel that paid this seller more than the
                        // account's rent is worth, and at most MAX_REMADE_PER_HOUR (2) an hour.
                        if desk.remade.contains(&id) {
                            Some("the buyer's token account is gone, and this seller made it again once already for this channel")
                        } else if deposit < self.limits.min_top_up.max(1) {
                            Some("the buyer's token account is gone, and the channel held less than the smallest top-up")
                        } else if desk.charged(&id) < REMAKE_MIN_EARNED {
                            Some("the buyer's token account is gone, and the channel paid this seller too little to make it again")
                        } else if desk.remade_at.len() >= MAX_REMADE_PER_HOUR {
                            Some("the buyer's token account is gone, and this seller has made as many buyer accounts again this hour as it does")
                        } else {
                            None
                        }
                    };
                    // …and only while its wallet keeps its SOL reserve after the account's rent.
                    let held = held.or_else(|| {
                        let rent = self.rpc.token_account_rent().unwrap_or(TOKEN_ACCOUNT_RENT_FALLBACK_LAMPORTS);
                        match self.rpc.balance(&self.wallet.address()) {
                            Ok(l) if l >= self.limits.sol_reserve.saturating_add(rent) => None,
                            Ok(_) => Some("the buyer's token account is gone, and this seller is low on the SOL it keeps for its closes"),
                            Err(_) => Some("the buyer's token account is gone, and this seller's SOL can't be read now"),
                        }
                    });
                    if let Some(why) = held {
                        return Ok(Some(format!("{why}: the refund waits for the buyer's own withdraw_payer")));
                    }
                    // Noted as made once the pay-out that makes it is sent (`pay_out_with`).
                    creates.push(program::create_token_account(&self.wallet.address(), &payer, &asset, &token));
                }
                other => return Ok(Some(format!("the buyer's token account is {other:?}: a distribute would send its refund to the treasury, so the refund waits for the buyer's own withdraw_payer"))),
            }
        }
        Ok(None)
    }

    /// Send a pay-out (with `before` it), making the token accounts it needs first, unless it
    /// would forfeit money ([`Self::payout_blocker`]): then `before` alone, if anything. For a
    /// round this seller starts: it may make a missing buyer account again (M2, N2).
    fn pay_out(&self, entry: &Entry, before: Vec<Instruction>, refund_due: bool) -> Result<PayOut, String> {
        self.pay_out_with(entry, before, refund_due, true)
    }

    /// [`Self::pay_out`] for a close its buyer asked for: never makes the buyer's account (N2).
    fn pay_out_for_buyer(&self, entry: &Entry, before: Vec<Instruction>, refund_due: bool) -> Result<PayOut, String> {
        self.pay_out_with(entry, before, refund_due, false)
    }

    fn pay_out_with(&self, entry: &Entry, before: Vec<Instruction>, refund_due: bool, fund_buyer: bool) -> Result<PayOut, String> {
        let mut ixs = Vec::new();
        let blocker = self.payout_blocker(entry, refund_due, fund_buyer, &mut ixs)?;
        // N2, F5: a buyer account made in this pay-out is noted once it is sent.
        let payer = entry.config.seeds.payer;
        let makes_buyer = ixs.contains(&program::create_token_account(&self.wallet.address(), &payer, &entry.terms.asset, &entry.terms.token_program));
        let note_made = || {
            if makes_buyer {
                let mut desk = self.desk();
                desk.remade.insert(entry.config.id);
                desk.remade_at.push(wall_ms());
                // Kept over a restart (N6).
                let _ = desk.save();
            }
        };
        if let Some(why) = blocker {
            // M2: payTo's and the treasury's accounts are made all the same, so no later
            // `distribute` (anyone may send one) can send this seller's share to the treasury.
            ixs.extend(before);
            if ixs.is_empty() {
                return Ok(PayOut::Held(why));
            }
            let id = self.send(&ixs)?;
            note_made();
            return Ok(PayOut::BeforeOnly(id, why));
        }
        ixs.extend(before);
        ixs.push(program::distribute(&entry.config.seeds, &entry.terms.pay_to, &entry.terms.token_program, &Self::treasury_owner(&entry.terms.network)));
        let id = self.send(&ixs)?;
        note_made();
        let treasury_ata = svm::associated_token_account(&Self::treasury_owner(&entry.terms.network), &entry.terms.asset, &entry.terms.token_program);
        self.desk().accounts_ready.insert(treasury_ata);
        Ok(PayOut::Sent(id))
    }

    /// Close `id` from this seller's seat now (its payee `settle_and_seal`, claiming the newest
    /// voucher first), then pay out and refund, or hold the pay-out ([`Self::pay_out`]). Returns
    /// (the settled total, why the pay-out was held).
    fn close_now(&self, id: &Address, entry: &Entry, account: &svm::Channel, now_ms: u64) -> Result<(u64, Option<String>), String> {
        // R6-1: nothing counted on it from here, so the claim below is all it pays.
        let _closing = self.begin_close(id).map_err(String::from)?;
        let last = self.desk().book.claim(id).filter(|c| c.max_claimable > account.settled);
        let final_total = last.as_ref().map_or(account.settled, |c| c.max_claimable);
        let refund_due = account.payer_withdrawn_at == 0 && account.deposit > final_total;
        let signer = entry.config.seeds.payer_authorizer;
        let seal = program::settle_and_seal(&self.wallet.address(), id, last.as_ref().map(|c| (&signer, c.max_claimable, c.signature.as_str())))?;
        let paid_out = match self.pay_out(entry, seal, refund_due) {
            Ok(p) => p,
            Err(e) => {
                self.after_failed_close(id, now_ms);
                return Err(e);
            }
        };
        let held = match paid_out {
            PayOut::Sent(_) => None,
            PayOut::BeforeOnly(_, why) | PayOut::Held(why) => Some(why),
        };
        self.sealed_now(id, now_ms);
        self.read_after_own_close(id, now_ms)?;
        Ok((final_total, held))
    }

    /// Fix round 6 (R6-1): mark `channel` as being closed, so no voucher is counted and no priced
    /// serve admitted on it until the close is done (and none after, once it is written off). Why
    /// not, when another close of it is under way. (One written off whose seal the chain doesn't
    /// show yet may be closed again: the same claim.)
    fn begin_close(&self, channel: &Address) -> Result<CloseUnderWay<'_>, &'static str> {
        let mut desk = self.desk();
        if !desk.closing.insert(*channel) {
            return Err("the channel is being closed already");
        }
        Ok(CloseUnderWay { desk: &self.desk, id: *channel })
    }

    /// `channel` was sealed now (its buyer's close, or this seller's own): it takes no more vouchers,
    /// so what it was billed beyond the newest one is written off (fix round 4), and saved.
    pub(crate) fn sealed_now(&self, channel: &Address, now_ms: u64) {
        let mut desk = self.desk();
        desk.write_off(channel, now_ms);
        let _ = desk.save();
    }

    /// One round of looking after every channel: claim and pay out what is owed (once it is
    /// `claim_at` or more), close a channel its buyer asked to close (claiming first: after the
    /// grace period the buyer could take it all back), close one idle too long (N1), pay out a
    /// sealed one, take back the rent of a finished one, and forget one long gone from the chain
    /// (B3). No pay-out that would forfeit money to the treasury is sent (Cantina 3.1.4). Returns
    /// what it did.
    pub fn look_after(&self, now_ms: u64) -> Vec<Action> {
        let _round = self.round.lock().unwrap_or_else(|e| e.into_inner());
        let mut done = Vec::new();
        let slot = self.rpc.slot().ok();
        let (ids, pressed): (Vec<Address>, bool) = {
            let desk = self.desk();
            (desk.channels.keys().copied().collect(), self.limits.max_open_unpaid > 0 && desk.open_unpaid() >= self.limits.max_open_unpaid)
        };
        for id in ids {
            match self.look_after_one(&id, slot, pressed, now_ms) {
                Ok(Some(action)) => done.push(action),
                Ok(None) => {}
                Err(error) => done.push(Action::Failed { channel: id, error }),
            }
        }
        // Review 8 (R8-1): what the round counted (misses among it) is saved once, at its end.
        self.flush();
        done
    }

    /// `pressed`: the slots for channels that never paid were all taken at the round's start (R5-3).
    fn look_after_one(&self, id: &Address, slot: Option<u64>, pressed: bool, now_ms: u64) -> Result<Option<Action>, String> {
        // Review 8 (R8-2): a kept, closed channel is read only at the miss rule's pace.
        let not_due = {
            let desk = self.desk();
            desk.kept_not_due(id, now_ms).then(|| desk.misses.get(id).map_or(0, |m| m.1))
        };
        if let Some(misses) = not_due {
            return Ok(Some(Action::NotFound { channel: *id, misses }));
        }
        let Some(account) = self.refresh(id, now_ms)? else {
            if self.forget_if_long_gone(id, now_ms)? {
                return Ok(Some(Action::Forgotten { channel: *id }));
            }
            let misses = self.desk().misses.get(id).map_or(0, |m| m.1);
            return Ok(Some(Action::NotFound { channel: *id, misses }));
        };
        let settled = account.settled;
        let (entry, voucher, last_active) = {
            let desk = self.desk();
            (desk.channels.get(id).cloned().ok_or("the channel left the book")?, desk.book.claim(id), desk.last_active.get(id).copied().unwrap_or(now_ms))
        };
        let me = self.wallet.address();
        let signer = entry.config.seeds.payer_authorizer;
        match account.status {
            ChannelStatus::Open => {
                // Fix round 4 (N5): a channel that never paid is closed once idle for
                // `idle_close_unpaid_ms` (an hour), not a week: its buyer gets its deposit back (less
                // any voucher it signed), and this seller its rent and its open slot. Fix round 5:
                // idle from its last priced answer asked or billed (R5-8), and for ten minutes only
                // while the slots for such channels are all taken (R5-3).
                let never_paid = !self.desk().paying(id);
                let unpaid_after = match self.limits.idle_close_unpaid_ms {
                    0 => 0,
                    u if pressed => u.min(PRESSURE_IDLE_CLOSE_MS),
                    u => u,
                };
                let idle_after = match (never_paid, unpaid_after, self.limits.idle_close_ms) {
                    (true, u, 0) if u > 0 => u,
                    (true, u, i) if u > 0 => u.min(i),
                    (_, _, i) => i,
                };
                if idle_after > 0 && now_ms.saturating_sub(last_active) >= idle_after {
                    // M2: a buyer's account that can't take its refund (frozen, not its own) would
                    // hold a sealed channel's pay-out: an idle one is left open instead.
                    let payer = entry.config.seeds.payer;
                    let (asset, token) = (entry.terms.asset, entry.terms.token_program);
                    match self.rpc.token_account_health(&svm::associated_token_account(&payer, &asset, &token), &payer, &asset, &token)? {
                        TokenAccountHealth::Usable | TokenAccountHealth::Missing => {}
                        other => return Ok(Some(Action::Held { channel: *id, reason: format!("idle, but left open: the buyer's token account is {other:?}, so its refund couldn't be paid") })),
                    }
                    let (settled, held) = self.close_now(id, &entry, &account, now_ms)?;
                    eprintln!("openhydra-agent: payment channel {id}: idle since {} s ago, closed by this provider ({settled} claimed)", now_ms.saturating_sub(last_active) / 1_000);
                    return Ok(Some(match held {
                        None => Action::Evicted { channel: *id, settled },
                        Some(why) => Action::Held { channel: *id, reason: format!("idle: sealed with {settled} claimed; {why}") },
                    }));
                }
                let owed = voucher.as_ref().map_or(0, |c| c.max_claimable.saturating_sub(settled));
                if owed > 0 && owed >= self.offer.claim_at {
                    let c = voucher.expect("owed means a voucher");
                    let result = self.pay_out(&entry, program::settle(id, &signer, c.max_claimable, &c.signature)?, false)?;
                    self.refresh(id, now_ms)?;
                    return Ok(Some(match result {
                        PayOut::Sent(_) => Action::Claimed { channel: *id, settled: c.max_claimable },
                        PayOut::BeforeOnly(_, why) | PayOut::Held(why) => Action::Held { channel: *id, reason: format!("claimed {}; {why}", c.max_claimable) },
                    }));
                }
                if account.settled > account.payout_watermark {
                    return Ok(Some(match self.pay_out(&entry, Vec::new(), false)? {
                        PayOut::Sent(_) => Action::PaidOut { channel: *id },
                        PayOut::BeforeOnly(_, why) | PayOut::Held(why) => Action::Held { channel: *id, reason: why },
                    }));
                }
                Ok(None)
            }
            ChannelStatus::Closing => {
                let (settled, held) = self.close_now(id, &entry, &account, now_ms)?;
                Ok(Some(match held {
                    None => Action::Closed { channel: *id, settled },
                    Some(why) => Action::Held { channel: *id, reason: format!("closing: sealed with {settled} claimed; {why}") },
                }))
            }
            ChannelStatus::Sealed => {
                let refund_due = account.payer_withdrawn_at == 0 && account.deposit > account.settled;
                match self.pay_out(&entry, Vec::new(), refund_due)? {
                    PayOut::Sent(_) => {
                        self.read_after_own_close(id, now_ms)?;
                        Ok(Some(Action::PaidOut { channel: *id }))
                    }
                    PayOut::BeforeOnly(_, why) | PayOut::Held(why) => Ok(Some(Action::Held { channel: *id, reason: why })),
                }
            }
            ChannelStatus::Distributed => {
                if slot.is_some_and(|s| s > account.open_slot + svm::OPEN_SLOT_WINDOW) {
                    self.send(&[program::reclaim(id, &me)])?;
                    self.read_after_own_close(id, now_ms)?;
                    return Ok(Some(Action::Reclaimed { channel: *id }));
                }
                Ok(None)
            }
        }
    }

    /// The buyer of a channel asks to close it now (x402 `refund`): this seller claims the newest
    /// voucher, seals, pays out and refunds the rest, in one transaction; no grace period. Only the
    /// channel's own voucher key may ask (`asker`, authenticated by the caller). Refused, with
    /// nothing sent, when the pay-out would forfeit money to the treasury (the buyer's or payTo's
    /// token account can't be paid into): the buyer can make its account usable and ask again.
    ///
    /// Fix round 3: always taken otherwise, whatever the channel still owes. The buyer's newest
    /// voucher, when the request carries it (`voucher`: its total and signature), is counted first,
    /// so the claim pays every answer the buyer accepted; what was billed beyond the highest voucher
    /// held is this seller's loss (at most its allowance, `--channel-max-unpaid`), and is logged.
    pub fn refund(&self, channel: &Address, asker: &Address, voucher: Option<(u64, [u8; 64])>, now_ms: u64) -> SettlementResponse {
        let network = self.requirements.network.clone();
        match self.voucher_signer(channel) {
            // Fix round 10: its open, sponsored by this seller, is still being confirmed (the chain
            // may show it already, and a buyer whose open reply was lost closes at once): ask again.
            None if self.opening_signer(channel) == Some(*asker) => {
                return fail(code::CHANNEL_CONFIRMING, "this seller is still confirming that channel's open; ask again shortly", &network)
            }
            None => return fail(code::CHANNEL_STATE, "this seller doesn't know that channel", &network),
            Some(signer) if signer != *asker => return fail(code::VOUCHER_SIGNATURE, "only the channel's buyer can close it", &network),
            Some(_) => {}
        }
        if let Some((total, signature)) = voucher {
            if let Ok(Some(paid)) = self.check_paid_voucher(channel, total, &signature, now_ms) {
                if let Err(e) = self.count_paid(paid) {
                    tracing::warn!(channel = %channel, error = %e, "payment channels: a closing buyer's voucher was counted, but not saved");
                }
            }
        }
        // Fix round 6 (R6-1): from here no other voucher is counted on it and no priced serve
        // admitted on it, so the claim this close sends is all it is paid.
        let _closing = match self.begin_close(channel) {
            Ok(c) => c,
            Err(why) => return fail(code::CLOSE_STATE, why, &network),
        };
        let account = match self.refresh(channel, now_ms) {
            Ok(Some(a)) if matches!(a.status, ChannelStatus::Open | ChannelStatus::Closing) => a,
            Ok(Some(_)) => return fail(code::CLOSE_STATE, "the channel is closed already", &network),
            Ok(None) => return fail(code::CHANNEL_STATE, "the channel isn't on chain (as this seller's node reads it now)", &network),
            Err(e) => return fail(code::CHANNEL_STATE, e, &network),
        };
        let (entry, last) = {
            let desk = self.desk();
            (desk.channels.get(channel).cloned().expect("known"), desk.book.claim(channel).filter(|c| c.max_claimable > account.settled))
        };
        let charged = last.as_ref().map_or(account.settled, |c| c.max_claimable);
        let refund_due = account.payer_withdrawn_at == 0 && account.deposit > charged;
        // N2: the buyer asked, so a missing account of its own is its to make (`false`).
        match self.payout_blocker(&entry, refund_due, false, &mut Vec::new()) {
            Ok(None) => {}
            Ok(Some(why)) => return fail(code::CLOSE_STATE, format!("{why}; nothing was sent"), &network),
            Err(e) => return fail(code::CHANNEL_STATE, e, &network),
        }
        let me = self.wallet.address();
        let signer = entry.config.seeds.payer_authorizer;
        let result = program::settle_and_seal(&me, channel, last.as_ref().map(|c| (&signer, c.max_claimable, c.signature.as_str()))).and_then(|ixs| self.pay_out_for_buyer(&entry, ixs, refund_due));
        // Sealed (with or without its pay-out): it takes no more vouchers, so what it was billed
        // beyond the newest one is written off now (fix round 4).
        if matches!(result, Ok(PayOut::Sent(_) | PayOut::BeforeOnly(..))) {
            self.sealed_now(channel, now_ms);
        }
        match result {
            Ok(PayOut::Sent(id)) => {
                let _ = self.read_after_own_close(channel, now_ms);
                SettlementResponse { success: true, error_reason: None, payer: Some(entry.config.seeds.payer.to_string()), transaction: id, network, amount: Some(charged.to_string()), extra: None }
            }
            Ok(PayOut::BeforeOnly(id, why)) => {
                let _ = self.refresh(channel, now_ms);
                fail(code::CLOSE_STATE, format!("sealed with {charged} claimed ({id}), but {why}"), &network)
            }
            Ok(PayOut::Held(why)) => fail(code::CLOSE_STATE, why, &network),
            Err(e) => {
                self.after_failed_close(channel, now_ms);
                fail(code::SETTLEMENT_SIMULATION, e, &network)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use serde_json::{json, Value};

    use super::super::program::{self, Setup};
    use super::super::rpc::fake::{ok, FakeNode};
    use super::super::rpc::Rpc;
    use super::super::svm::{self, Address, ChannelStatus};
    use super::super::tx::{Instruction, Message, Transaction};
    use super::super::wallet::Wallet;
    use super::super::wire::tests::{key, who};
    use super::super::wire::{ChannelConfig, Config, Deposit, Payload, PaymentPayload, X402_VERSION};
    use super::*;

    const DEVNET_GENESIS: &str = "EtWTRABZaYq6iMfeYKouRu166VU2xqa1wcaWoxPkrZBG";
    const MAINNET_GENESIS: &str = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d";
    const SLOT: u64 = 341_000_100;
    const NONCE: &str = "000102030405060708090a0b0c0d0e0f";
    const HOUR: u64 = 3_600_000;

    /// A chain for the seller's tests: accounts by address (owner, data), every transaction sent,
    /// and which network it is on. Sends always confirm; nothing on chain changes unless the test
    /// changes it.
    struct Chain {
        genesis: String,
        accounts: Mutex<HashMap<String, (String, Vec<u8>)>>,
        sent: Mutex<Vec<Transaction>>,
        simulated: Mutex<u32>,
        /// Set: every call fails, as if the node were gone; `vanish_after_send`: set by the next send.
        down: std::sync::atomic::AtomicBool,
        vanish_after_send: std::sync::atomic::AtomicBool,
        /// Each send takes this long (a deposit in flight meanwhile).
        send_delay_ms: std::sync::atomic::AtomicU64,
        /// Each slot read takes this long (a check under way meanwhile).
        slot_delay_ms: std::sync::atomic::AtomicU64,
        /// Set: every transaction sent fails on chain (its fee spent).
        fail_on_chain: std::sync::atomic::AtomicBool,
        /// The seller wallet's SOL, in lamports (10 SOL unless a test sets it).
        balance: std::sync::atomic::AtomicU64,
        /// Accounts a sent transaction that names them changes, as a close landing would: deleted
        /// (None: a pay-out past the open-slot window, review 7 R7-1) or given this status.
        on_send: Mutex<HashMap<String, Option<ChannelStatus>>>,
        /// Set: the node knows no transaction's status (a send whose landing can't be told, R7-3).
        no_status: std::sync::atomic::AtomicBool,
        /// `getAccountInfo` calls, by address (review 8, R8-2).
        reads: Mutex<HashMap<String, u32>>,
    }

    impl Chain {
        fn new(genesis: &str) -> Arc<Chain> {
            Arc::new(Chain { genesis: genesis.into(), accounts: Mutex::new(HashMap::new()), sent: Mutex::new(Vec::new()), simulated: Mutex::new(0), down: Default::default(), vanish_after_send: Default::default(), send_delay_ms: Default::default(), slot_delay_ms: Default::default(), fail_on_chain: Default::default(), balance: std::sync::atomic::AtomicU64::new(10_000_000_000), on_send: Default::default(), no_status: Default::default(), reads: Default::default() })
        }
        fn put(&self, address: &Address, owner: &str, data: Vec<u8>) {
            self.accounts.lock().unwrap().insert(address.to_string(), (owner.into(), data));
        }
        fn remove(&self, address: &Address) {
            self.accounts.lock().unwrap().remove(&address.to_string());
        }
        fn sent(&self) -> Vec<Transaction> {
            self.sent.lock().unwrap().clone()
        }
        /// How often `address` was read (`getAccountInfo`).
        fn reads_of(&self, address: &Address) -> u32 {
            self.reads.lock().unwrap().get(&address.to_string()).copied().unwrap_or(0)
        }
        /// The payment-channel instructions (their discriminators) of every transaction sent.
        fn sent_channel_ixs(&self) -> Vec<Vec<u8>> {
            let program = Address::parse(svm::PROGRAM_ID).unwrap();
            self.sent().iter().map(|t| (0..t.message.instructions.len()).map(|i| t.message.instruction(i)).filter(|ix| ix.program == program).map(|ix| ix.data[0]).collect()).collect()
        }
        fn node(self: &Arc<Chain>) -> Arc<FakeNode> {
            let c = Arc::clone(self);
            FakeNode::new(move |_, method, params| match method {
                _ if c.down.load(std::sync::atomic::Ordering::Relaxed) => Err("connection refused".into()),
                "getGenesisHash" => ok(json!(c.genesis)),
                "getSlot" => {
                    std::thread::sleep(std::time::Duration::from_millis(c.slot_delay_ms.load(std::sync::atomic::Ordering::SeqCst)));
                    ok(json!(SLOT))
                }
                "getBlockHeight" => ok(json!(10)),
                "getBalance" => ok(json!({ "value": c.balance.load(std::sync::atomic::Ordering::SeqCst) })),
                "getMinimumBalanceForRentExemption" => ok(json!(2_000_000)), // each of the two accounts an open makes
                "getLatestBlockhash" => ok(json!({ "value": { "blockhash": Address([8; 32]).to_string(), "lastValidBlockHeight": 1_000 } })),
                "isBlockhashValid" => ok(json!({ "value": true })),
                "getRecentPrioritizationFees" => ok(json!([])),
                "simulateTransaction" => {
                    *c.simulated.lock().unwrap() += 1;
                    ok(json!({ "value": { "err": null, "logs": [], "unitsConsumed": 20_000 } }))
                }
                "sendTransaction" => {
                    std::thread::sleep(std::time::Duration::from_millis(c.send_delay_ms.load(std::sync::atomic::Ordering::SeqCst)));
                    let tx = Transaction::from_base64(params[0].as_str().unwrap()).unwrap();
                    for (address, then) in c.on_send.lock().unwrap().iter() {
                        if tx.message.keys.iter().any(|k| k.to_string() == *address) {
                            let mut accounts = c.accounts.lock().unwrap();
                            match then {
                                None => {
                                    accounts.remove(address);
                                }
                                Some(status) => {
                                    if let Some((_, data)) = accounts.get_mut(address) {
                                        let mut channel = svm::Channel::decode(data).unwrap();
                                        channel.status = *status;
                                        *data = channel.encode();
                                    }
                                }
                            }
                        }
                    }
                    c.sent.lock().unwrap().push(tx);
                    if c.vanish_after_send.load(std::sync::atomic::Ordering::Relaxed) {
                        c.down.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    ok(json!("sig"))
                }
                "getSignatureStatuses" if c.no_status.load(std::sync::atomic::Ordering::SeqCst) => ok(json!({ "value": [null] })),
                "getSignatureStatuses" if c.fail_on_chain.load(std::sync::atomic::Ordering::SeqCst) => ok(json!({ "value": [{ "err": { "InstructionError": [2, { "Custom": 1 }] }, "confirmationStatus": "confirmed" }] })),
                "getSignatureStatuses" => ok(json!({ "value": [{ "err": null, "confirmationStatus": "confirmed" }] })),
                "getAccountInfo" => {
                    use base64::Engine;
                    *c.reads.lock().unwrap().entry(params[0].as_str().unwrap().to_string()).or_insert(0) += 1;
                    let accounts = c.accounts.lock().unwrap();
                    match accounts.get(params[0].as_str().unwrap()) {
                        None => ok(json!({ "value": null })),
                        Some((owner, data)) => ok(json!({ "value": { "owner": owner, "lamports": 1_000_000, "data": [base64::engine::general_purpose::STANDARD.encode(data), "base64"] } })),
                    }
                }
                other => Err(format!("unexpected {other}")),
            })
        }
    }

    fn usdc() -> Address {
        Address::parse(svm::USDC_DEVNET).unwrap()
    }
    fn token() -> Address {
        Address::parse(svm::TOKEN_PROGRAM).unwrap()
    }
    fn offer(network: &str, asset: Address) -> Offer {
        Offer { network: network.into(), asset, pay_to: Some(who(10)), withdraw_delay: 3_600, min_deposit: 1_000_000, claim_at: 1 }
    }
    fn seller_on(chain: &Arc<Chain>, state: Option<PathBuf>) -> Seller<Arc<FakeNode>> {
        Seller::new(offer(svm::NETWORK_DEVNET, usdc()), Wallet::from_key(key(11)), Rpc::new("http://node", chain.node()), state).unwrap()
    }
    fn token_account(mint: &Address, owner: &Address, state: u8) -> Vec<u8> {
        let mut data = vec![0u8; 165];
        data[0..32].copy_from_slice(&mint.0);
        data[32..64].copy_from_slice(&owner.0);
        data[108] = state;
        data
    }
    /// The treasury's and payTo's token accounts, and the buyer's (`buyer`) in `state`.
    fn accounts(chain: &Chain, buyer: u8, state: Option<u8>) {
        let treasury = Address::parse(program::TREASURY_OWNER_DEVNET).unwrap();
        for owner in [treasury, who(10)] {
            chain.put(&svm::associated_token_account(&owner, &usdc(), &token()), svm::TOKEN_PROGRAM, token_account(&usdc(), &owner, 1));
        }
        let ata = svm::associated_token_account(&who(buyer), &usdc(), &token());
        match state {
            Some(s) => chain.put(&ata, svm::TOKEN_PROGRAM, token_account(&usdc(), &who(buyer), s)),
            None => chain.remove(&ata),
        }
    }
    /// The channel of buyer `buyer` (voucher key `signer`, salt `salt`) on chain as `status`.
    #[allow(clippy::too_many_arguments)]
    fn channel_on_chain(chain: &Chain, seller: &Seller<Arc<FakeNode>>, buyer: u8, signer: u8, salt: u64, status: ChannelStatus, deposit: u64, settled: u64) -> (ChannelConfig, Config) {
        let terms = seller.requirements().check().unwrap();
        let cc = ChannelConfig::for_terms(&terms, &who(buyer), &who(signer), salt, SLOT - 100);
        let config = cc.check(&terms).unwrap();
        let s = config.seeds;
        let account = svm::Channel { status, salt, deposit, settled, payout_watermark: settled, closure_started_at: 0, payer_withdrawn_at: 0, grace_period: 3_600, distribution_hash: svm::whole_to(&who(10)), payer: s.payer, payee: s.fee_payer, authorized_signer: s.payer_authorizer, mint: s.mint, rent_payer: s.fee_payer, open_slot: s.open_slot };
        chain.put(&config.id, svm::PROGRAM_ID, account.encode());
        (cc, config)
    }
    fn set_status(chain: &Chain, config: &Config, f: impl FnOnce(&mut svm::Channel)) {
        let (_, data) = chain.accounts.lock().unwrap()[&config.id.to_string()].clone();
        let mut c = svm::Channel::decode(&data).unwrap();
        f(&mut c);
        chain.put(&config.id, svm::PROGRAM_ID, c.encode());
    }
    /// A buyer-written deposit of `amount` on `cc` (an open or a top-up), with these compute-budget
    /// instructions first.
    fn deposit(seller: &Seller<Arc<FakeNode>>, cc: &ChannelConfig, buyer: u8, setup: Setup, budget: Vec<Instruction>) -> PaymentPayload {
        let terms = seller.requirements().check().unwrap();
        let config = cc.check(&terms).unwrap();
        let mut ixs = budget;
        let amount = match setup {
            Setup::Open { deposit } => {
                ixs.push(program::open(&config.seeds, &terms.pay_to, deposit, terms.withdraw_delay, &terms.token_program));
                ixs.push(program::memo(NONCE));
                ixs.push(program::memo(&svm::binding_memo(&terms.receiver_authorizer)));
                deposit
            }
            Setup::TopUp { amount } => {
                ixs.push(program::top_up(&config.seeds, amount, &terms.token_program));
                ixs.push(program::memo(NONCE));
                amount
            }
        };
        let mut tx = Transaction::unsigned(Message::compile(&terms.fee_payer, &ixs, [7; 32]).unwrap());
        tx.sign(&key(buyer)).unwrap();
        PaymentPayload { x402_version: X402_VERSION, accepted: seller.requirements().clone(), payload: Payload::Deposit { channel_config: cc.clone(), voucher: None, authorization: None, deposit: Deposit { amount: amount.to_string(), transaction: tx.to_base64() } } }
    }
    fn limit() -> Vec<Instruction> {
        vec![program::compute_unit_limit(program::OPEN_COMPUTE_UNITS)]
    }

    /// G8 and G7: on mainnet a seller takes only USDC, and offers at most 48 hours of grace.
    #[test]
    fn a_mainnet_offer_in_another_token_is_refused() {
        let chain = Chain::new(MAINNET_GENESIS);
        let make = |o: Offer| Seller::new(o, Wallet::from_key(key(11)), Rpc::new("http://node", chain.node()), None).map(|_| ());
        let mainnet_usdc = Address::parse(svm::USDC_MAINNET).unwrap();
        let err = make(offer(svm::NETWORK_MAINNET, usdc())).unwrap_err();
        assert!(err.contains("only USDC"), "{err}");
        assert!(make(offer(svm::NETWORK_MAINNET, who(40))).is_err());
        make(offer(svm::NETWORK_MAINNET, mainnet_usdc)).unwrap();
        // 48 hours of grace, and not a second more.
        make(Offer { withdraw_delay: 172_800, ..offer(svm::NETWORK_MAINNET, mainnet_usdc) }).unwrap();
        let err = make(Offer { withdraw_delay: 172_801, ..offer(svm::NETWORK_MAINNET, mainnet_usdc) }).unwrap_err();
        assert!(err.contains("at most 48 hours"), "{err}");
        // Devnet: any token, any grace the scheme allows.
        let devnet = Chain::new(DEVNET_GENESIS);
        Seller::new(Offer { withdraw_delay: 2_592_000, ..offer(svm::NETWORK_DEVNET, who(40)) }, Wallet::from_key(key(11)), Rpc::new("http://node", devnet.node()), None).unwrap();
    }

    /// G1: a seller won't start on an RPC of another network, and says which.
    #[test]
    fn a_seller_refuses_an_rpc_on_another_network() {
        let chain = Chain::new(MAINNET_GENESIS);
        let err = Seller::new(offer(svm::NETWORK_DEVNET, usdc()), Wallet::from_key(key(11)), Rpc::new("https://api.mainnet-beta.solana.com", chain.node()), None).err().unwrap();
        assert!(err.contains("is on mainnet, not devnet"), "{err}");
        let test_chain = Chain::new("F9K7UijTq9b8Gq3FDZPVpBBUnN2oN4GWuXNZhuUoK3Wg");
        assert!(Seller::new(offer(svm::NETWORK_DEVNET, usdc()), Wallet::from_key(key(11)), Rpc::new("http://127.0.0.1:8899", test_chain.node()), None).err().unwrap().contains("another chain"));
        // The test hook (test code only) makes a test chain count as a network, on this thread.
        super::super::rpc::test_hooks::accept_genesis(svm::NETWORK_DEVNET, "F9K7UijTq9b8Gq3FDZPVpBBUnN2oN4GWuXNZhuUoK3Wg");
        let ok = Seller::new(offer(svm::NETWORK_DEVNET, usdc()), Wallet::from_key(key(11)), Rpc::new("http://127.0.0.1:8899", test_chain.node()), None);
        super::super::rpc::test_hooks::clear();
        ok.unwrap();
    }

    /// B3: each network's channels in their own file; a file of the other network refused; an
    /// older file holding both networks' channels gives each network its own, and keeps the
    /// other's records as they were.
    #[test]
    fn state_files_are_per_network_and_role() {
        let dir = tempfile::tempdir().unwrap();
        let chain = Chain::new(DEVNET_GENESIS);
        let file = dir.path().join("channels-provider.json");
        let seller = seller_on(&chain, Some(file.clone()));
        let (cc, _) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        let account = svm::Channel::decode(&chain.accounts.lock().unwrap()[&cc.check(&seller.terms).unwrap().id.to_string()].1).unwrap();
        seller.observe(&cc, &account, 1).unwrap();
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(saved["network"], svm::NETWORK_DEVNET, "a file of one network says so");
        drop(seller);
        // A mainnet seller won't take it.
        let mainnet = Chain::new(MAINNET_GENESIS);
        let usdc_main = Address::parse(svm::USDC_MAINNET).unwrap();
        let err = Seller::new(offer(svm::NETWORK_MAINNET, usdc_main), Wallet::from_key(key(11)), Rpc::new("http://node", mainnet.node()), Some(file.clone())).err().unwrap();
        assert!(err.contains("holds devnet's channels") && err.contains("on mainnet"), "{err}");
        // Nor one named for devnet.
        let named = dir.path().join("channels-provider-devnet.json");
        assert!(Seller::new(offer(svm::NETWORK_MAINNET, usdc_main), Wallet::from_key(key(11)), Rpc::new("http://node", mainnet.node()), Some(named)).err().unwrap().contains("named for devnet"));
        // An older file (no network) with a channel of each: each network takes its own; the other's record stays, byte for byte.
        let mut old: Value = saved.clone();
        old.as_object_mut().unwrap().remove("network");
        let mut theirs = old["channels"][0].clone();
        theirs["requirements"]["network"] = json!(svm::NETWORK_MAINNET);
        theirs["charged"] = json!("777");
        old["channels"].as_array_mut().unwrap().push(theirs.clone());
        std::fs::write(&file, serde_json::to_string(&old).unwrap()).unwrap();
        let seller = seller_on(&chain, Some(file.clone()));
        assert_eq!(seller.channels().len(), 1, "only devnet's");
        seller.desk().save().unwrap();
        let back: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert!(back.get("network").is_none(), "still holding another network's record, the file isn't labelled");
        assert!(back["channels"].as_array().unwrap().contains(&theirs), "the other network's record, as it was");
        assert_eq!(read_saved_on(&file, svm::NETWORK_MAINNET).unwrap().iter().map(|v| v.charged).collect::<Vec<_>>(), vec![777]);
        assert_eq!(read_saved_on(&file, svm::NETWORK_DEVNET).unwrap().len(), 1);
        assert_eq!(read_saved(&file).unwrap().len(), 2);
    }

    /// B3: a channel the chain doesn't show isn't forgotten on one read: it takes no voucher, stays
    /// in the file, and is forgotten only after three reads six hours apart; a read that finds it
    /// again resets the count.
    #[test]
    fn a_single_not_found_read_doesnt_forget_a_channel() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("channels.json");
        let chain = Chain::new(DEVNET_GENESIS);
        // (The early close of channels that never paid, fix round 4, is off here: B3 alone.)
        let seller = seller_on(&chain, Some(file.clone())).with_limits(Limits { idle_close_unpaid_ms: 0, ..Limits::default() });
        accounts(&chain, 1, Some(1));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        let account = svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap();
        seller.observe(&cc, &account, 0).unwrap();
        chain.remove(&config.id);
        let t0 = 10 * HOUR;
        assert_eq!(seller.look_after(t0), vec![Action::NotFound { channel: config.id, misses: 1 }]);
        assert_eq!(seller.channels().len(), 1);
        assert_eq!(read_saved(&file).unwrap().len(), 1, "still in the file");
        let voucher = ed25519_dalek::Signer::sign(&key(2), &svm::voucher_message(&config.id, 10, 0)).to_bytes();
        assert!(seller.check_paid(&config.id, 10, 10, &voucher, t0).unwrap_err().reason.contains("isn't on chain"), "no voucher meanwhile");
        assert!(seller.can_pay(&who(2), 1, t0).is_err());
        assert_eq!(seller.look_after(t0 + HOUR), vec![Action::NotFound { channel: config.id, misses: 4 }], "four reads (check_paid and can_pay read too), but within the hour");
        // Found again: the count starts over.
        chain.put(&config.id, svm::PROGRAM_ID, account.encode());
        assert_eq!(seller.look_after(t0 + 2 * HOUR), vec![]);
        chain.remove(&config.id);
        for (i, at) in [t0 + 3 * HOUR, t0 + 6 * HOUR, t0 + 8 * HOUR].into_iter().enumerate() {
            assert_eq!(seller.look_after(at), vec![Action::NotFound { channel: config.id, misses: i as u32 + 1 }]);
        }
        assert_eq!(seller.channels().len(), 1, "three misses, but only 5 hours apart");
        assert_eq!(seller.look_after(t0 + 9 * HOUR), vec![Action::Forgotten { channel: config.id }]);
        assert!(seller.channels().is_empty() && read_saved(&file).unwrap().is_empty());
        assert!(chain.sent().is_empty(), "nothing was sent all along");
    }

    /// B5: what a buyer-written deposit may make this seller pay. A refused one is never
    /// signed, dry-run or sent.
    #[test]
    fn a_costly_or_tiny_top_up_is_refused_before_anything_is_signed() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits::agent());
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        let account = svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap();
        seller.observe(&cc, &account, 0).unwrap();
        let top = |amount: u64, budget: Vec<Instruction>| seller.deposit(&deposit(&seller, &cc, 1, Setup::TopUp { amount }, budget), 1);
        let ceiling = program::PRIORITY_FEE_CEILING_MICRO_LAMPORTS;
        for (what, answer) in [
            ("below the smallest top-up", top(999_999, limit())),
            ("a price above the ceiling", top(1_000_000, vec![program::compute_unit_limit(20_000), program::compute_unit_price(ceiling + 1)])),
            ("a limit above the seller's", top(1_000_000, vec![program::compute_unit_limit(program::SPONSORED_MAX_COMPUTE_UNITS + 1)])),
            ("a price with no limit", top(1_000_000, vec![program::compute_unit_price(1)])),
        ] {
            assert!(!answer.success, "{what}");
            println!("{what}: {:?}", answer.error_reason);
        }
        assert!(top(999_999, limit()).error_reason.unwrap().contains("at least 1.00 USDC"));
        assert_eq!((chain.sent().len(), *chain.simulated.lock().unwrap()), (0, 0), "nothing dry-run or sent");
        // At the ceiling and the minimum: taken.
        let answer = top(1_000_000, vec![program::compute_unit_limit(20_000), program::compute_unit_price(ceiling)]);
        assert!(answer.success, "{:?}", answer.error_reason);
        assert_eq!(chain.sent().len(), 1);
    }

    /// B5: a burst of top-ups on one channel is limited per hour.
    #[test]
    fn a_burst_of_top_ups_is_rate_limited() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_deposits_per_hour: 2, ..Limits::agent() });
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        let account = svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap();
        seller.observe(&cc, &account, 0).unwrap();
        let at = |t: u64| {
            set_status(&chain, &config, |c| c.deposit += 0);
            seller.deposit(&deposit(&seller, &cc, 1, Setup::TopUp { amount: 1_000_000 }, limit()), t)
        };
        assert!(at(HOUR).success && at(HOUR + 1).success);
        let refused = at(HOUR + 2);
        assert!(!refused.success && refused.error_reason.unwrap().contains("2 deposits in the last hour"));
        assert_eq!(chain.sent().len(), 2, "the refused one wasn't sent");
        assert!(at(2 * HOUR + 1).success, "the window passed");
    }

    /// B5: opens over the per-buyer or total channel caps are refused, and an open goes through
    /// again once one closes.
    #[test]
    fn opens_over_the_per_peer_or_total_channel_caps_are_refused() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open: 3, max_open_per_peer: 2, ..Limits::agent() });
        let open = |buyer: u8, signer: u8, salt: u64| {
            let (cc, config) = channel_on_chain(&chain, &seller, buyer, signer, salt, ChannelStatus::Open, 1_000_000, 0);
            let answer = seller.deposit(&deposit(&seller, &cc, buyer, Setup::Open { deposit: 1_000_000 }, limit()), 1);
            (answer, config)
        };
        let (a1, first) = open(1, 2, 1);
        let (a2, _) = open(1, 2, 2);
        assert!(a1.success && a2.success, "{:?} {:?}", a1.error_reason, a2.error_reason);
        let (a3, _) = open(1, 2, 3);
        assert!(!a3.success && a3.error_reason.unwrap().contains("this buyer has 2 channels open"), "the third of one buyer");
        let (b1, _) = open(3, 4, 1);
        assert!(b1.success);
        let (b2, _) = open(3, 4, 2);
        assert!(!b2.success && b2.error_reason.unwrap().contains("has 3 channels open"), "the total reached");
        assert_eq!(chain.sent().len(), 3, "refused opens weren't sent");
        // One closes (distributed): a new open goes through.
        set_status(&chain, &first, |c| c.status = ChannelStatus::Distributed);
        seller.refresh(&first.id, 2).unwrap();
        let (b2, _) = open(3, 4, 2);
        assert!(b2.success, "{:?}", b2.error_reason);
    }

    /// N1: an idle channel is closed by this seller from Open (its payee `settle_and_seal`) and
    /// paid out and refunded at once; an active one isn't.
    #[test]
    fn an_idle_channel_is_closed_by_its_seller() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { idle_close_ms: 24 * HOUR, idle_close_unpaid_ms: 0, ..Limits::agent() });
        accounts(&chain, 1, Some(1));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        let account = svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap();
        seller.observe(&cc, &account, 0).unwrap();
        assert_eq!(seller.look_after(24 * HOUR - 1), vec![]);
        assert!(chain.sent().is_empty());
        assert_eq!(seller.look_after(24 * HOUR), vec![Action::Evicted { channel: config.id, settled: 0 }]);
        assert_eq!(chain.sent_channel_ixs(), vec![vec![4, 7]], "settle_and_seal then distribute, in one transaction");
        let sent = &chain.sent()[0];
        assert_eq!(sent.message.fee_payer(), &Address::from_key(&key(11).verifying_key()), "paid by this seller");
        let budget = Address::parse(program::COMPUTE_BUDGET_PROGRAM).unwrap();
        assert_eq!((0..sent.message.instructions.len()).filter(|i| sent.message.instruction(*i).program == budget).count(), 2, "with a compute limit and a price (G2)");
        // Off: never.
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { idle_close_ms: 0, idle_close_unpaid_ms: 0, ..Limits::agent() });
        accounts(&chain, 1, Some(1));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        assert_eq!(seller.look_after(1_000 * HOUR), vec![]);
    }

    /// Cantina 3.1.4: a sealed `distribute` sends the buyer's refund to the treasury when its token
    /// account is closed or frozen, so this seller's round never sends one then: the buyer's own
    /// `withdraw_payer` takes it. Once the buyer has withdrawn, the pay-out goes.
    #[test]
    fn the_sellers_round_does_not_forfeit_a_buyers_refund() {
        // Frozen (2) or not a usable account (0); one that is only missing is made again (M2).
        for buyer_account in [Some(0u8), Some(2u8)] {
            let chain = Chain::new(DEVNET_GENESIS);
            let seller = seller_on(&chain, None);
            accounts(&chain, 1, buyer_account);
            let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Sealed, 2_000_000, 500);
            seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
            let actions = seller.look_after(1);
            assert!(matches!(&actions[..], [Action::Held { reason, .. }] if reason.contains("withdraw_payer")), "{buyer_account:?}: {actions:?}");
            assert!(chain.sent().is_empty(), "{buyer_account:?}: no distribute");
            // The buyer withdrew its refund: no refund leg is left, so the pay-out is safe.
            set_status(&chain, &config, |c| c.payer_withdrawn_at = 99);
            assert_eq!(seller.look_after(2), vec![Action::PaidOut { channel: config.id }]);
            assert_eq!(chain.sent_channel_ixs(), vec![vec![7]]);
        }
        // Closing (the buyer left on its own) with its account frozen: the claim and seal go, the
        // distribute waits.
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None);
        accounts(&chain, 1, Some(2));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Closing, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        let actions = seller.look_after(1);
        assert!(matches!(&actions[..], [Action::Held { reason, .. }] if reason.contains("closing: sealed")), "{actions:?}");
        assert_eq!(chain.sent_channel_ixs(), vec![vec![4]], "settle_and_seal alone");
        // A cooperative close asked while the buyer's account is frozen: refused, nothing sent.
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None);
        accounts(&chain, 1, Some(2));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        let answer = seller.refund(&config.id, &who(2), None, 1);
        assert!(!answer.success && answer.error_reason.unwrap().contains("Frozen"));
        assert!(chain.sent().is_empty());
        // With it usable: closed in one transaction.
        accounts(&chain, 1, Some(1));
        assert!(seller.refund(&config.id, &who(2), None, 2).success);
        assert_eq!(chain.sent_channel_ixs(), vec![vec![4, 7]]);
        // payTo's account frozen: no pay-out at all (it would go to the treasury).
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None);
        accounts(&chain, 1, Some(1));
        chain.put(&svm::associated_token_account(&who(10), &usdc(), &token()), svm::TOKEN_PROGRAM, token_account(&usdc(), &who(10), 2));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 700);
        set_status(&chain, &config, |c| c.payout_watermark = 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        let actions = seller.look_after(1);
        assert!(matches!(&actions[..], [Action::Held { reason, .. }] if reason.contains("payTo")), "{actions:?}");
        assert!(chain.sent().is_empty());
    }

    /// G4 at the seller: once the program differs from the pin (its upgrade key changed), a buyer's
    /// top-up is refused before anything is dry-run, signed or sent, in the buyer's words; the
    /// cooperative close of the same channel still goes through.
    #[test]
    fn a_deposit_is_refused_and_an_exit_allowed_when_the_pin_says_no() {
        use crate::paychan::pin::testing::{allow_fake_mainnet_on_this_thread, fake_program, fake_program_data_with_authority};
        let usdc_main = Address::parse(svm::USDC_MAINNET).unwrap();
        let chain = Chain::new(MAINNET_GENESIS);
        for (address, owner, data) in fake_program() {
            chain.put(&address, &owner.to_string(), data);
        }
        allow_fake_mainnet_on_this_thread();
        let seller = Seller::new(offer(svm::NETWORK_MAINNET, usdc_main), Wallet::from_key(key(11)), Rpc::new("http://node", chain.node()), None).unwrap();
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        let top = || seller.deposit(&deposit(&seller, &cc, 1, Setup::TopUp { amount: 1_000_000 }, limit()), 1);
        let answer = top();
        assert!(answer.success, "the pin holds: {:?}", answer.error_reason);
        let (program_data, owner, data) = fake_program_data_with_authority(&who(99));
        chain.put(&program_data, &owner.to_string(), data);
        allow_fake_mainnet_on_this_thread(); // a fresh cache, as a deposit two minutes later
        let (sent, simulated) = (chain.sent().len(), *chain.simulated.lock().unwrap());
        let answer = top();
        let reason = answer.error_reason.unwrap();
        assert!(!answer.success && reason.starts_with("deposits_paused: new deposits are paused at this provider: the payment-channels program on Solana mainnet has changed"), "{reason}");
        assert!(reason.contains("the key that may change it is different") && reason.ends_with("Channels you already have with it can still be paid out, closed and left."), "{reason}");
        assert!(!reason.contains("://") && !reason.contains(crate::paychan::pin::MAINNET_AUTHORITY), "{reason}");
        assert_eq!((chain.sent().len(), *chain.simulated.lock().unwrap()), (sent, simulated), "nothing dry-run or sent");
        // The cooperative close: claimed and refunded in one transaction.
        let treasury = Address::parse(program::TREASURY_OWNER_MAINNET).unwrap();
        for owner in [treasury, who(10), who(1)] {
            chain.put(&svm::associated_token_account(&owner, &usdc_main, &token()), svm::TOKEN_PROGRAM, token_account(&usdc_main, &owner, 1));
        }
        let answer = seller.refund(&config.id, &who(2), None, 2);
        assert!(answer.success, "{:?}", answer.error_reason);
        assert_eq!(chain.sent_channel_ixs().last(), Some(&vec![4, 7]), "settle_and_seal, then distribute");
    }

    /// The stop switch at the seller: with the signed list saying no, a buyer's open is refused
    /// before anything is read from the chain, even when the desk answers on another thread (as a
    /// provider does); its round still pays out. A mainnet desk in a process that doesn't fetch
    /// the list at all (a private network's) refuses, saying so.
    #[test]
    fn a_deposit_is_refused_and_an_exit_allowed_when_the_list_says_no() {
        use crate::bootstrap_list::{testing::set_verdict_on_this_thread, ListRefusal};
        let chain = Chain::new(DEVNET_GENESIS);
        set_verdict_on_this_thread(Some(Err(ListRefusal::Stopped)));
        let seller = seller_on(&chain, None);
        set_verdict_on_this_thread(None);
        accounts(&chain, 1, Some(1));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Sealed, 2_000_000, 500);
        set_status(&chain, &config, |c| c.payer_withdrawn_at = 99);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        let (open_cc, _) = channel_on_chain(&chain, &seller, 3, 4, 6, ChannelStatus::Open, 1_000_000, 0);
        chain.remove(&svm::channel_id(&open_cc.check(&seller.requirements().check().unwrap()).unwrap().seeds));
        std::thread::scope(|s| {
            s.spawn(|| {
                let answer = seller.deposit(&deposit(&seller, &open_cc, 3, Setup::Open { deposit: 1_000_000 }, limit()), 1);
                let reason = answer.error_reason.unwrap();
                assert!(!answer.success && reason == "deposits_paused: new deposits are paused at this provider: OpenHydra has switched new deposits off for now. Channels you already have with it can still be paid out, closed and left.", "{reason}");
                assert_eq!((chain.sent().len(), *chain.simulated.lock().unwrap()), (0, 0));
                assert_eq!(seller.look_after(2), vec![Action::PaidOut { channel: config.id }]);
            });
        });
        // No hook at all, on a thread of its own, for a mainnet desk: this test process never
        // fetches the list, as a private deployment doesn't.
        let usdc_main = Address::parse(svm::USDC_MAINNET).unwrap();
        let main = Chain::new(MAINNET_GENESIS);
        let reason = std::thread::spawn(move || {
            let seller = Seller::new(offer(svm::NETWORK_MAINNET, usdc_main), Wallet::from_key(key(11)), Rpc::new("http://node", main.node()), None).unwrap();
            let (cc, _) = channel_on_chain(&main, &seller, 1, 2, 5, ChannelStatus::Open, 1_000_000, 0);
            let config = cc.check(&seller.requirements().check().unwrap()).unwrap();
            main.remove(&config.id);
            seller.deposit(&deposit(&seller, &cc, 1, Setup::Open { deposit: 1_000_000 }, limit()), 1).error_reason.unwrap()
        })
        .join()
        .unwrap();
        assert!(reason.starts_with("deposits_paused: ") && reason.contains("it doesn't fetch OpenHydra's signed network list, which new mainnet deposits need"), "{reason}");
    }

    /// Whether `tx` makes `owner`'s token account for the test token (an associated-token create).
    fn makes_account(tx: &Transaction, owner: &Address) -> bool {
        let ata = svm::associated_token_account(owner, &usdc(), &token());
        let program = Address::parse(svm::ASSOCIATED_TOKEN_PROGRAM).unwrap();
        (0..tx.message.instructions.len()).map(|i| tx.message.instruction(i)).any(|ix| ix.program == program && ix.accounts.get(1).is_some_and(|m| m.key == ata))
    }

    /// M2 (review 23 Dec), (a): a buyer's token account that is only missing (closed when empty)
    /// doesn't hold the seller's earnings forever: the seller makes it again in the pay-out's
    /// transaction, so the refund lands in it. Only a frozen or foreign account holds the pay-out.
    #[test]
    fn a_missing_buyer_account_is_made_by_the_seller_and_the_payout_goes() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None);
        accounts(&chain, 1, None);
        // N6 (fix round 4): for a channel that paid this seller more than the account's rent is worth.
        let config = sealed_after_paying(&chain, &seller, 1, 2, 5, REMAKE_MIN_EARNED);
        assert_eq!(seller.look_after(1), vec![Action::PaidOut { channel: config.id }]);
        let sent = chain.sent();
        assert!(makes_account(&sent[0], &who(1)), "the buyer's account made in the pay-out");
        assert_eq!(chain.sent_channel_ixs(), vec![vec![7]]);
    }

    /// M2 (b): a pay-out held for a frozen buyer account still makes payTo's account (and the
    /// treasury's) with the claim or seal it sends, so no later `distribute` (anyone's) can send the
    /// seller's share to the treasury.
    #[test]
    fn a_held_payout_still_makes_paytos_account() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None);
        accounts(&chain, 1, Some(2));
        chain.remove(&svm::associated_token_account(&who(10), &usdc(), &token()));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Closing, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        let actions = seller.look_after(1);
        assert!(matches!(&actions[..], [Action::Held { reason, .. }] if reason.contains("Frozen")), "{actions:?}");
        assert_eq!(chain.sent_channel_ixs(), vec![vec![4]], "settle_and_seal alone");
        assert!(makes_account(&chain.sent()[0], &who(10)), "payTo's account made with it");
    }

    /// M2 (c): an idle channel whose buyer's account is frozen is left open rather than sealed with
    /// a pay-out that couldn't go.
    #[test]
    fn an_idle_channel_whose_buyer_account_is_frozen_is_left_open() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { idle_close_ms: HOUR, ..Limits::agent() });
        accounts(&chain, 1, Some(2));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        let actions = seller.look_after(2 * HOUR);
        assert!(matches!(&actions[..], [Action::Held { reason, .. }] if reason.contains("left open")), "{actions:?}");
        assert!(chain.sent().is_empty(), "not sealed");
    }

    /// M7 (review 23 Dec): an open this seller saw confirmed is kept in its book even when the
    /// read right after fails (a rate-limited or lagging node), so the buyer's answers are served
    /// once the next round reads it.
    #[test]
    fn a_confirmed_open_the_next_read_misses_is_kept() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None);
        accounts(&chain, 1, Some(1));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 7, ChannelStatus::Open, 1_000_000, 0);
        let account = chain.accounts.lock().unwrap()[&config.id.to_string()].clone();
        chain.remove(&config.id);
        let answer = seller.deposit(&deposit(&seller, &cc, 1, Setup::Open { deposit: 1_000_000 }, limit()), 1);
        assert!(!answer.success, "it couldn't be read back");
        // N6 (review 24 Dec): said as sent and not confirmed yet, not as a refusal.
        assert!(answer.error_reason.as_deref().unwrap_or("").starts_with("deposit_sent_unconfirmed: sent ("), "{:?}", answer.error_reason);
        assert_eq!(seller.voucher_signer(&config.id), Some(who(2)), "kept in the book");
        chain.put(&config.id, &account.0, account.1);
        assert_eq!(seller.look_after(2), vec![]);
        assert!(seller.can_pay(&who(2), 1_000, 3).is_ok(), "its answers are served");
    }

    /// Fix round 10 (PHASE4-RIG-RESULTS-6, the close right after an open): a buyer's close that
    /// reaches the seller while the seller's own sponsored open of that channel is still being
    /// confirmed (the chain already shows it) is answered "still being confirmed: ask again", with a
    /// code the buyer retries on, not "this seller doesn't know that channel" (nor, at the provider,
    /// "only the channel's buyer can close it"). Anyone else is told as before. Once the open has
    /// returned the same close is taken.
    #[test]
    fn a_close_during_the_opens_confirmation_is_told_to_ask_again() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = Arc::new(seller_on(&chain, None));
        accounts(&chain, 1, Some(1));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 7, ChannelStatus::Open, 1_000_000, 0);
        chain.send_delay_ms.store(1_500, std::sync::atomic::Ordering::SeqCst);
        let open = {
            let (seller, p) = (Arc::clone(&seller), deposit(&seller, &cc, 1, Setup::Open { deposit: 1_000_000 }, limit()));
            std::thread::spawn(move || seller.deposit(&p, 1))
        };
        std::thread::sleep(std::time::Duration::from_millis(500));
        let (during_buyer, during_signer) = (seller.buyer_of(&config.id), seller.voucher_signer(&config.id));
        let during = seller.refund(&config.id, &who(2), None, 2);
        let stranger = seller.refund(&config.id, &who(9), None, 2);
        let opened = open.join().unwrap();
        chain.send_delay_ms.store(0, std::sync::atomic::Ordering::SeqCst);
        assert!(opened.success, "{:?}", opened.error_reason);
        assert!(!during.success);
        assert_eq!((during_buyer, during_signer), (Some(who(2)), None), "its buyer is known while its open is confirmed; the channel isn't on the desk yet");
        assert_eq!(during.error_reason.as_deref(), Some(format!("{}: this seller is still confirming that channel's open; ask again shortly", code::CHANNEL_CONFIRMING).as_str()));
        assert_eq!(stranger.error_reason.as_deref(), Some(format!("{}: this seller doesn't know that channel", code::CHANNEL_STATE).as_str()), "anyone else, as before");
        assert_eq!(seller.buyer_of(&config.id), Some(who(2)));
        let after = seller.refund(&config.id, &who(2), None, 3);
        assert!(after.success, "{:?}", after.error_reason);
    }

    /// M5 (review 23 Dec): one payer wallet has at most one sponsored deposit in flight, whatever
    /// voucher keys (node identities, which cost nothing) it opens under; and a seller sponsors at
    /// most so many deposits an hour in all.
    #[test]
    fn sponsored_deposits_are_one_at_a_time_per_wallet_and_capped_an_hour() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = Arc::new(seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() }));
        accounts(&chain, 1, Some(1));
        chain.send_delay_ms.store(600, std::sync::atomic::Ordering::SeqCst);
        // Wallet 1 opens under voucher keys 2 and 3 at once.
        let (a, _) = channel_on_chain(&chain, &seller, 1, 2, 21, ChannelStatus::Open, 1_000_000, 0);
        let (b, _) = channel_on_chain(&chain, &seller, 1, 3, 22, ChannelStatus::Open, 1_000_000, 0);
        let first = {
            let (seller, p) = (Arc::clone(&seller), deposit(&seller, &a, 1, Setup::Open { deposit: 1_000_000 }, limit()));
            std::thread::spawn(move || seller.deposit(&p, 1))
        };
        std::thread::sleep(std::time::Duration::from_millis(200));
        let second = seller.deposit(&deposit(&seller, &b, 1, Setup::Open { deposit: 1_000_000 }, limit()), 1);
        assert!(!second.success && second.error_reason.as_deref().unwrap_or("").contains("being sent already"), "{:?}", second.error_reason);
        assert!(first.join().unwrap().success);
        assert_eq!(chain.sent().len(), 1);
        // The hourly cap in all.
        chain.send_delay_ms.store(0, std::sync::atomic::Ordering::SeqCst);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, max_sponsored_per_hour: 2, ..Limits::agent() });
        for (n, salt) in [(4u8, 31u64), (5, 32), (6, 33)] {
            let (cc, _) = channel_on_chain(&chain, &seller, 1, n, salt, ChannelStatus::Open, 1_000_000, 0);
            let answer = seller.deposit(&deposit(&seller, &cc, 1, Setup::Open { deposit: 1_000_000 }, limit()), 10 + u64::from(n));
            assert_eq!(answer.success, n < 6, "{n}: {:?}", answer.error_reason);
            if n == 6 {
                assert!(answer.error_reason.unwrap().contains("this hour"));
            }
        }
    }

    /// G2 / B2 (seller side): an open whose landing can't be told (the node gone after the send)
    /// is answered as unknown, and kept in the book unread, so the next round takes it in if it
    /// landed (its rent is this seller's) instead of losing track of it.
    #[test]
    fn an_open_whose_landing_is_unknown_is_kept_to_be_read_again() {
        use std::sync::atomic::Ordering;
        let chain = Chain::new(DEVNET_GENESIS);
        let pace = super::super::rpc::Pace { poll: std::time::Duration::from_millis(1), resend: std::time::Duration::from_millis(1), give_up: std::time::Duration::from_millis(50), longest: std::time::Duration::from_secs(5) };
        let seller = Seller::new(offer(svm::NETWORK_DEVNET, usdc()), Wallet::from_key(key(11)), Rpc::new("http://node", chain.node()).with_pace(pace), None).unwrap();
        let terms = seller.requirements().check().unwrap();
        let cc = ChannelConfig::for_terms(&terms, &who(1), &who(2), 9, SLOT - 100);
        let config = cc.check(&terms).unwrap();
        chain.vanish_after_send.store(true, Ordering::Relaxed);
        let answer = seller.deposit(&deposit(&seller, &cc, 1, Setup::Open { deposit: 1_000_000 }, limit()), 1);
        assert!(!answer.success && answer.error_reason.as_deref().unwrap_or("").starts_with("deposit_sent_unconfirmed: whether it landed isn't known"), "{:?}", answer.error_reason);
        assert_eq!(seller.channels().iter().map(|c| c.0).collect::<Vec<_>>(), vec![config.id], "kept, unread");
        // The node is back, and the open had landed: the round takes it in.
        chain.vanish_after_send.store(false, Ordering::Relaxed);
        chain.down.store(false, Ordering::Relaxed);
        channel_on_chain(&chain, &seller, 1, 2, 9, ChannelStatus::Open, 1_000_000, 0);
        accounts(&chain, 1, Some(1));
        assert_eq!(seller.look_after(2), vec![]);
        assert_eq!(seller.channels()[0].1, Some((ChannelStatus::Open, 1_000_000, 0)));
        assert!(seller.can_pay(&who(2), 1_000, 3).is_ok());
    }

    /// Fix round 3 (F1–F4, the seller's side): a channel is billed for its priced answers and paid by
    /// the highest voucher held, and nothing is pruned by time. A voucher sent on its own (the buyer's
    /// newest, resent until acknowledged) pays what earlier receipts lost; the cooperative close is
    /// always taken, counting the voucher it carries first; and a buyer whose channel closed short is
    /// refused nothing afterwards.
    #[test]
    fn a_channel_owes_what_was_billed_less_its_newest_voucher_and_closes_cooperatively_always() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        accounts(&chain, 1, Some(1));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        // Two answers billed (one a stream, billed as it was read); no voucher came for either.
        seller.bill_answer(&config.id, &[1; 16], 0, 1_500);
        seller.bill_answer(&config.id, &[2; 16], 0, 200);
        seller.bill_answer(&config.id, &[2; 16], 0, 500);
        assert_eq!(seller.outstanding(&who(2)), 2_000);
        assert!(seller.can_pay(&who(2), 1, 1).is_ok());
        assert_eq!(seller.can_pay(&who(2), 1_999_000, 1).unwrap_err(), "the payment channel with this provider has 1998000 left; this request may cost up to 1999000: top it up", "what was billed is held in the channel");
        // Its newest voucher, on its own: counted; one that pays nothing more is answered with the count.
        let voucher = |total: u64| -> [u8; 64] { bs58::decode(svm::sign_voucher(&key(2), &config.id, total, 0)).into_vec().unwrap().try_into().unwrap() };
        assert!(!seller.take_voucher(&config.id, &who(3), 1_200, &voucher(1_200), 1).success, "only its buyer");
        let answer = seller.take_voucher(&config.id, &who(2), 1_200, &voucher(1_200), 1);
        assert!(answer.success, "{:?}", answer.error_reason);
        assert_eq!(answer.extra.unwrap().channel_state.unwrap().charged_cumulative_amount.as_deref(), Some("1200"));
        assert_eq!(seller.outstanding(&who(2)), 800);
        let again = seller.take_voucher(&config.id, &who(2), 1_000, &voucher(1_000), 1);
        assert!(again.success && again.extra.as_ref().unwrap().voucher.is_some(), "behind: shown the voucher the count rests on");
        assert_eq!(seller.claim(&config.id).unwrap().max_claimable, 1_200);
        assert!(!seller.take_voucher(&config.id, &who(2), 1_300, &voucher(1_400), 1).success, "a voucher for another total");
        // The cooperative close, with the buyer's newest voucher in it: counted first, then claimed.
        let answer = seller.refund(&config.id, &who(2), Some((1_900, voucher(1_900))), 2);
        assert!(answer.success, "{:?}", answer.error_reason);
        assert_eq!(answer.amount.as_deref(), Some("1900"), "claimed in the close");
        assert_eq!(chain.sent_channel_ixs(), vec![vec![4, 7]]);
        // 100 was billed beyond it: the seller's loss, and nothing held against the buyer or its wallet.
        set_status(&chain, &config, |c| c.status = ChannelStatus::Distributed);
        let _ = seller.look_after(3);
        let (fresh, fresh_config) = channel_on_chain(&chain, &seller, 1, 2, 7, ChannelStatus::Open, 1_000_000, 0);
        chain.remove(&fresh_config.id);
        let answer = seller.deposit(&deposit(&seller, &fresh, 1, Setup::Open { deposit: 1_000_000 }, limit()), 4);
        assert!(answer.error_reason.as_deref().is_none_or(|r| !r.contains("unpaid")), "{:?}", answer.error_reason);
        // What was billed is saved with the count, and taken back after a restart.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("seller.json");
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, Some(file.clone()));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        seller.bill_answer(&config.id, &[3; 16], 0, 700);
        let _ = seller.take_voucher(&config.id, &who(2), 300, &voucher_on(&config, 300), 1);
        let restarted = seller_on(&chain, Some(file));
        assert_eq!(restarted.billed_and_paid(&config.id), (700, 300));
    }

    fn voucher_on(config: &Config, total: u64) -> [u8; 64] {
        bs58::decode(svm::sign_voucher(&key(2), &config.id, total, 0)).into_vec().unwrap().try_into().unwrap()
    }

    /// Count `total` paid on `config`'s channel (voucher key `signer`), as an answer's voucher is.
    fn pay(seller: &Seller<Arc<FakeNode>>, config: &Config, signer: u8, total: u64, now: u64) {
        let sig: [u8; 64] = bs58::decode(svm::sign_voucher(&key(signer), &config.id, total, 0)).into_vec().unwrap().try_into().unwrap();
        let answer = seller.take_voucher(&config.id, &who(signer), total, &sig, now);
        assert!(answer.success, "{:?}", answer.error_reason);
    }

    /// A channel of `buyer` (key `signer`, salt `salt`) that paid `paid` and is then sealed with 500
    /// settled, as the seller's round finds it.
    fn sealed_after_paying(chain: &Arc<Chain>, seller: &Seller<Arc<FakeNode>>, buyer: u8, signer: u8, salt: u64, paid: u64) -> Config {
        let (cc, config) = channel_on_chain(chain, seller, buyer, signer, salt, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        if paid > 0 {
            pay(seller, &config, signer, paid, 0);
        }
        set_status(chain, &config, |c| {
            c.status = ChannelStatus::Sealed;
            c.settled = 500;
            c.payout_watermark = 500;
        });
        config
    }

    /// N2 (review 24 Dec), F5 (fix round 3), N6 (fix round 4): the seller never pays to make a
    /// buyer's token account again in a close the buyer asked for. In its own rounds it does, at most
    /// once per channel (kept over a restart), only for a channel that held at least the smallest
    /// top-up and paid this seller at least 0.50 USDC (more than the account's rent is worth), only
    /// while its wallet keeps its SOL reserve after the rent, and at most two an hour in all (kept
    /// over a restart); otherwise the refund waits for the buyer's own `withdraw_payer`.
    #[test]
    fn the_seller_makes_a_buyers_account_again_only_for_a_channel_that_paid_and_two_an_hour() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("seller.json");
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, Some(file.clone())).with_limits(Limits::agent());
        accounts(&chain, 1, None);
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        let answer = seller.refund(&config.id, &who(2), None, 1);
        let reason = answer.error_reason.unwrap_or_default();
        assert!(!answer.success && reason.contains("the buyer's USDC account is gone: make it again") && reason.ends_with("nothing was sent"), "{reason}");
        assert!(chain.sent().is_empty(), "nothing sent, no rent paid");
        // A sealed channel that paid 0.60 USDC: made once in the seller's own round, and the pay-out goes.
        let sealed = sealed_after_paying(&chain, &seller, 1, 3, 6, 600_000);
        let actions = seller.look_after(2);
        assert!(actions.contains(&Action::PaidOut { channel: sealed.id }), "{actions:?}");
        assert!(chain.sent().iter().any(|t| makes_account(t, &who(1))));
        // The same channel sealed again with the account closed again, after a restart: not made twice.
        let seller = seller_on(&chain, Some(file)).with_limits(Limits::agent());
        let _ = seller.refresh(&sealed.id, 3);
        set_status(&chain, &sealed, |c| c.status = ChannelStatus::Sealed);
        accounts(&chain, 1, None);
        let sent = chain.sent().len();
        let actions = seller.look_after(3);
        assert!(actions.iter().any(|a| matches!(a, Action::Held { channel, reason } if *channel == sealed.id && reason.contains("once already for this channel"))), "{actions:?}");
        assert!(chain.sent()[sent..].iter().all(|t| !makes_account(t, &who(1))), "no second account");
        assert_eq!(seller.desk().remade_at.len(), 1, "the hour's count kept over the restart");
        // Five sealed channels that paid, from five wallets: two made again this hour, three wait.
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits::agent());
        for n in 0..5u8 {
            accounts(&chain, 100 + n, None);
            sealed_after_paying(&chain, &seller, 100 + n, 150 + n, 60 + u64::from(n), 600_000);
        }
        let actions = seller.look_after(1);
        let made = chain.sent().iter().filter(|t| (100..105u8).any(|n| makes_account(t, &who(n)))).count();
        assert_eq!((made, MAX_REMADE_PER_HOUR), (2, 2));
        assert_eq!(actions.iter().filter(|a| matches!(a, Action::Held { reason, .. } if reason.contains("this hour"))).count(), 3, "{actions:?}");
        // One that paid too little (0.10 USDC), or nothing: not made again.
        for paid in [100_000, 0] {
            let chain = Chain::new(DEVNET_GENESIS);
            let seller = seller_on(&chain, None).with_limits(Limits::agent());
            accounts(&chain, 1, None);
            sealed_after_paying(&chain, &seller, 1, 2, 5, paid);
            let actions = seller.look_after(1);
            assert!(chain.sent().iter().all(|t| !makes_account(t, &who(1))), "made again for a channel that paid {paid}");
            assert!(matches!(&actions[..], [Action::Held { reason, .. }] if reason.contains("paid this seller too little")), "{actions:?}");
        }
        // Below its SOL reserve with the rent: not made again.
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits::agent());
        accounts(&chain, 1, None);
        sealed_after_paying(&chain, &seller, 1, 2, 5, 600_000);
        chain.balance.store(DEFAULT_SOL_RESERVE_LAMPORTS + 1_999_999, std::sync::atomic::Ordering::SeqCst);
        let actions = seller.look_after(1);
        assert!(chain.sent().iter().all(|t| !makes_account(t, &who(1))));
        assert!(matches!(&actions[..], [Action::Held { reason, .. }] if reason.contains("low on the SOL")), "{actions:?}");
        // A channel holding less than the smallest top-up: not made again.
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits::agent());
        accounts(&chain, 1, None);
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Sealed, 500_000, 500);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        let actions = seller.look_after(1);
        assert!(chain.sent().iter().all(|t| !makes_account(t, &who(1))), "made again for a 0.50 USDC channel");
        assert!(matches!(&actions[..], [Action::Held { reason, .. }] if reason.contains("less than the smallest top-up")), "{actions:?}");
    }

    /// N1 (fix round 4): an answer billed again replaces its own bill only: it can never take away
    /// what other answers were billed, on its channel or another.
    #[test]
    fn re_billing_an_answer_moves_only_its_own_amount() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        let (cc, a) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&a.id.to_string()].1).unwrap(), 0).unwrap();
        let (cc, b) = channel_on_chain(&chain, &seller, 1, 2, 6, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&b.id.to_string()].1).unwrap(), 0).unwrap();
        seller.bill_answer(&a.id, &[1; 16], 0, 900);
        seller.bill_answer(&a.id, &[2; 16], 0, 2_070);
        assert_eq!(seller.billed_and_paid(&a.id).0, 2_970);
        // The second answer's `Done` brings it down: only its own amount changes.
        seller.bill_answer(&a.id, &[2; 16], 0, 29);
        assert_eq!(seller.billed_and_paid(&a.id).0, 929);
        // An answer never billed before, "re-billed" lower: nothing is taken off the others.
        seller.bill_answer(&a.id, &[3; 16], 0, 0);
        assert_eq!(seller.billed_and_paid(&a.id).0, 929);
        // Its voucher came on the other channel: the bill moves there.
        assert_eq!(seller.settle_answer(&[2; 16], 0, &b.id, 29, 0), (29, 29));
        assert_eq!((seller.billed_and_paid(&a.id).0, seller.billed_and_paid(&b.id).0), (900, 29));
        // Settled, it is final: billed again by mistake, it adds anew (never subtracts).
        seller.bill_answer(&b.id, &[2; 16], 0, 0);
        assert_eq!(seller.billed_and_paid(&b.id).0, 29);
        assert_eq!(seller.outstanding(&who(2)), 929);
        // Fix round 5 (R5-1): the nonce of an unpaid answer used again by another serve: the unpaid
        // bill stays, the new one adds; and a voucher for the new serve's answer settles only it.
        assert!(seller.holds_answer(&[1; 16]));
        seller.bill_answer(&a.id, &[1; 16], 5, 10);
        assert_eq!(seller.billed_and_paid(&a.id).0, 910, "900 + 10, not 10");
        assert_eq!(seller.settle_answer(&[1; 16], 0, &a.id, 900, 0), (0, 0), "the old serve's answer is final, not this one");
        assert_eq!(seller.settle_answer(&[1; 16], 5, &a.id, 10, 0), (10, 10));
        assert!(!seller.holds_answer(&[1; 16]));
    }

    /// N7 (fix round 4): billing is saved within seconds (at once when the last save is 5 s old, else
    /// by the next flush, which the agent runs every 5 s and at exit), and so are the hourly and daily
    /// counters and who has paid: a restart forgives no buyer and resets no limit.
    #[test]
    fn billing_and_the_counters_are_saved_and_a_restart_forgets_none_of_them() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("seller.json");
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, Some(file.clone())).with_limits(Limits::agent());
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        // Just after a save: held for the next flush.
        seller.bill_answer(&config.id, &[1; 16], 0, 700);
        assert_eq!(seller_on(&chain, Some(file.clone())).billed_and_paid(&config.id), (0, 0), "not on disk yet");
        seller.flush();
        assert_eq!(seller_on(&chain, Some(file.clone())).billed_and_paid(&config.id), (700, 0), "flushed");
        // The last save 5 s old: saved at once.
        seller.desk().saved_at = 0;
        seller.bill_answer(&config.id, &[2; 16], 0, 300);
        assert_eq!(seller_on(&chain, Some(file.clone())).billed_and_paid(&config.id), (1_000, 0));
        // The counters: sponsored deposits, failures, accounts made again, write-offs, who paid.
        let now = wall_ms();
        {
            let mut d = seller.desk();
            d.sponsored.push(now);
            d.failed_all.push(now);
            note_hourly(&mut d.failed, who(9), now);
            note_hourly(&mut d.signed_by, who(9), now);
            note_hourly(&mut d.deposits, config.id, now);
            d.remade_at.push(now);
            d.written_off.push((now, 1_234));
            d.standing.insert(who(9), (MIN_STANDING, now));
            d.written_by.insert(who(8), vec![(now, 4_321)]);
            d.dirty = true;
        }
        seller.flush();
        let back = seller_on(&chain, Some(file));
        let d = back.desk();
        assert_eq!((d.sponsored.len(), d.failed_all.len(), d.remade_at.len()), (1, 1, 1));
        assert_eq!((in_hour(d.failed.get(&who(9)), now), in_hour(d.signed_by.get(&who(9)), now), in_hour(d.deposits.get(&config.id), now)), (1, 1, 1));
        assert_eq!(d.written_off_today(now), 1_234);
        assert!(d.has_paid(&who(9)));
        assert_eq!(d.written_by_today(&who(8), now), 4_321);
    }

    /// N5 (fix round 4): a channel that never paid (no voucher paid its bill in full) is closed by its seller after
    /// an hour with no deposit, its whole deposit refunded and the rent back; one that paid keeps the
    /// week. What the closed one was billed beyond its vouchers is written off once.
    #[test]
    fn a_channel_that_never_paid_is_closed_after_an_hour_idle() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        accounts(&chain, 1, Some(1));
        let (cc, never) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&never.id.to_string()].1).unwrap(), 0).unwrap();
        let (cc, paid) = channel_on_chain(&chain, &seller, 1, 3, 6, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&paid.id.to_string()].1).unwrap(), 0).unwrap();
        // Fix round 5: paying is paying for answers billed (R5-2), and the idle clock runs from the
        // last answer (R5-8).
        seller.bill_answer_at(&paid.id, &[2; 16], 0, 20_000, 0);
        pay(&seller, &paid, 3, 20_000, 0);
        seller.desk().last_active.insert(paid.id, 0);
        seller.bill_answer_at(&never.id, &[1; 16], 0, 250_000, 0);
        let evicted = |actions: &[Action]| actions.iter().filter(|a| matches!(a, Action::Evicted { .. })).cloned().collect::<Vec<_>>();
        assert_eq!(evicted(&seller.look_after(HOUR - 1)), vec![], "the paid one's voucher claimed, nothing closed");
        let claims = chain.sent().len();
        let actions = seller.look_after(HOUR);
        assert_eq!(evicted(&actions), vec![Action::Evicted { channel: never.id, settled: 0 }], "only the one that never paid");
        assert!(chain.sent_channel_ixs()[claims..].contains(&vec![4, 7]), "sealed and paid out: its whole deposit back: {:?}", chain.sent_channel_ixs());
        assert_eq!(seller.written_off_today(HOUR), 250_000, "its unpaid bill written off");
        // Forgotten later, it isn't counted twice.
        seller.desk().forget(&never.id).unwrap();
        assert_eq!(seller.written_off_today(HOUR), 250_000);
        // Off: the week's rule only.
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { idle_close_unpaid_ms: 0, ..Limits::agent() });
        accounts(&chain, 1, Some(1));
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        assert_eq!(seller.look_after(48 * HOUR), vec![]);
    }

    /// N5 (fix round 4): channels that never paid have a cap of their own (20 of the 100 by
    /// default): past it a new buyer can't open one, while a wallet or key that paid before can, so
    /// channels that pay always find a slot.
    #[test]
    fn channels_that_never_paid_have_a_cap_of_their_own() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_unpaid: 3, ..Limits::agent() });
        for n in 0..3u8 {
            accounts(&chain, 30 + n, Some(1));
            let (cc, c) = channel_on_chain(&chain, &seller, 30 + n, 60 + n, 5, ChannelStatus::Open, 2_000_000, 0);
            seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&c.id.to_string()].1).unwrap(), 0).unwrap();
        }
        // A buyer that paid before (key 2, on a channel of its own).
        accounts(&chain, 1, Some(1));
        let (cc, mine) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&mine.id.to_string()].1).unwrap(), 0).unwrap();
        seller.bill_answer(&mine.id, &[1; 16], 0, MIN_STANDING);
        pay(&seller, &mine, 2, MIN_STANDING, 0);
        let open = |buyer: u8, signer: u8, salt: u64| {
            accounts(&chain, buyer, Some(1));
            let (cc, _) = channel_on_chain(&chain, &seller, buyer, signer, salt, ChannelStatus::Open, 1_000_000, 0);
            seller.deposit(&deposit(&seller, &cc, buyer, Setup::Open { deposit: 1_000_000 }, limit()), 1)
        };
        let refused = open(40, 70, 7);
        assert!(refused.error_reason.as_deref().is_some_and(|r| r.contains("3 channels open that haven't paid it yet")), "{:?}", refused.error_reason);
        assert!(chain.sent().is_empty(), "nothing sent");
        assert!(!seller.channels().iter().any(|c| c.0 == channel_on_chain(&chain, &seller, 40, 70, 7, ChannelStatus::Open, 1_000_000, 0).1.id), "not taken");
        let taken = open(1, 2, 8);
        assert!(taken.success, "a buyer that paid before: {:?}", taken.error_reason);
    }

    /// The loss bound (fix round 4; fix round 5, R5-2, R5-3, R5-9): what buyers without standing cost
    /// this seller in the last day (written off beyond what they had paid, kept over a restart) is
    /// summed; past `--channel-max-write-off-per-day` (2.00 USDC) every key may owe a twentieth of the
    /// new buyer's allowance plus what it earned, and no open is refused for it. The wallets and keys
    /// that closed owing are refused alone. A buyer with standing pays for its own loss: its standing
    /// goes down by it, and the day's sum doesn't move.
    #[test]
    fn past_the_days_write_off_new_keys_are_served_less_and_a_restart_forgets_none_of_it() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("seller.json");
        let chain = Chain::new(DEVNET_GENESIS);
        let limits = Limits { max_open_per_peer: 10, ..Limits::agent() };
        let seller = seller_on(&chain, Some(file.clone())).with_limits(limits);
        let now = wall_ms();
        // A buyer that paid 0.02 USDC for its answers (wallet 1, key 2) …
        let mine = open_channel(&chain, &seller, 1, 2, 5, 0);
        seller.bill_answer(&mine.id, &[7; 16], 0, 20_000);
        pay(&seller, &mine, 2, 20_000, 0);
        // … and two that never paid and close owing 1.10 USDC each.
        for n in 0..2u8 {
            let c = open_channel(&chain, &seller, 20 + n, 50 + n, 5, 0);
            seller.bill_answer(&c.id, &[n; 16], 0, 1_100_000);
            assert!(seller.refund(&c.id, &who(50 + n), None, now).success);
        }
        assert_eq!(seller.written_off_today(now), 2_200_000);
        let new = Some(DEFAULT_MAX_UNPAID_NEW);
        let fresh = seller.allowance(&who(70), DEFAULT_MAX_UNPAID, new, now);
        assert_eq!((fresh.amount, fresh.lowered), (DEFAULT_MAX_UNPAID_NEW / DEGRADED_DIVISOR, true), "a new key is served less");
        let earned = seller.allowance(&who(2), DEFAULT_MAX_UNPAID, new, now);
        assert_eq!((earned.amount, earned.lowered), (DEFAULT_MAX_UNPAID_NEW / DEGRADED_DIVISOR + 20_000, true), "a key with standing keeps what it earned");
        // A restart forgets none of it.
        drop(seller);
        let seller = seller_on(&chain, Some(file)).with_limits(limits);
        assert!(seller.allowance(&who(70), DEFAULT_MAX_UNPAID, new, now).lowered);
        assert!(try_open(&chain, &seller, 40, 70, 7).success, "a new buyer still opens");
        assert!(!try_open(&chain, &seller, 20, 71, 7).success, "the wallet that closed owing doesn't, under a new key either");
        assert!(!try_open(&chain, &seller, 42, 50, 7).success, "nor the key, with a new wallet");
        // The buyer with standing closes a channel owing 0.005: it keeps 0.015, the day's sum stays.
        let other = open_channel(&chain, &seller, 1, 2, 9, 0);
        seller.bill_answer(&other.id, &[9; 16], 0, 5_000);
        assert!(seller.refund(&other.id, &who(2), None, now).success);
        assert_eq!((seller.standing(&who(2)), seller.standing(&who(1))), (15_000, 15_000));
        assert!(seller.has_paid(&who(2)));
        assert_eq!(seller.written_off_today(now), 2_200_000);
        // Closing owing 0.02 more than that: no standing left, and the 0.005 beyond it counted.
        let last = open_channel(&chain, &seller, 1, 2, 11, 0);
        seller.bill_answer(&last.id, &[11; 16], 0, 20_000);
        assert!(seller.refund(&last.id, &who(2), None, now).success);
        assert_eq!((seller.standing(&who(2)), seller.has_paid(&who(2))), (0, false));
        assert_eq!(seller.written_off_today(now), 2_205_000);
    }

    // ---- Fix round 5 (review 5): the red tests, first run against the round-4 code ----

    /// A channel of wallet `buyer` and key `signer` (salt `salt`), open with 2 USDC, taken in at `now`.
    fn open_channel(chain: &Arc<Chain>, seller: &Seller<Arc<FakeNode>>, buyer: u8, signer: u8, salt: u64, now: u64) -> Config {
        accounts(chain, buyer, Some(1));
        let (cc, c) = channel_on_chain(chain, seller, buyer, signer, salt, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&c.id.to_string()].1).unwrap(), now).unwrap();
        c
    }

    /// A buyer's open (wallet `buyer`, key `signer`) as it reaches the seller.
    fn try_open(chain: &Arc<Chain>, seller: &Seller<Arc<FakeNode>>, buyer: u8, signer: u8, salt: u64) -> SettlementResponse {
        accounts(chain, buyer, Some(1));
        let (cc, _) = channel_on_chain(chain, seller, buyer, signer, salt, ChannelStatus::Open, 1_000_000, 0);
        seller.deposit(&deposit(seller, &cc, buyer, Setup::Open { deposit: 1_000_000 }, limit()), 2)
    }

    /// R5-2 (review 5): a voucher with nothing billed pays nothing: it earns no standing, its channel
    /// still counts as never paid (its cap, its early close).
    #[test]
    fn r5_2_a_voucher_with_nothing_billed_earns_no_standing() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_unpaid: 1, max_open_per_peer: 10, ..Limits::agent() });
        let c = open_channel(&chain, &seller, 1, 2, 5, 0);
        pay(&seller, &c, 2, 1, 0);
        assert!(!seller.has_paid(&who(2)) && !seller.has_paid(&who(1)), "1 micro-USDC on nothing billed isn't paying");
        let refused = try_open(&chain, &seller, 1, 2, 8);
        assert!(refused.error_reason.as_deref().is_some_and(|r| r.contains("haven't paid it yet")), "{:?}", refused.error_reason);
        let actions = seller.look_after(HOUR);
        assert!(actions.contains(&Action::Evicted { channel: c.id, settled: 1 }), "closed as never paid: {actions:?}");
    }

    /// R5-3 (review 5): past the day's write-off budget, a new buyer still opens a channel (it is
    /// served smaller answers instead); the wallets and keys that closed owing are refused alone.
    #[test]
    fn r5_3_past_the_days_write_off_a_new_buyer_still_opens_and_the_defaulters_dont() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        for n in 0..2u8 {
            let c = open_channel(&chain, &seller, 20 + n, 50 + n, 5, 0);
            seller.bill_answer(&c.id, &[n; 16], 0, 1_100_000);
            assert!(seller.refund(&c.id, &who(50 + n), None, 1).success);
        }
        let taken = try_open(&chain, &seller, 40, 70, 7);
        assert!(taken.success, "a new buyer: {:?}", taken.error_reason);
        for (buyer, signer) in [(20, 80), (41, 50)] {
            let refused = try_open(&chain, &seller, buyer, signer, 9);
            assert!(refused.error_reason.as_deref().is_some_and(|r| r.contains("closed owing this seller 1.10 USDC in the last day, more than it had paid it")), "wallet {buyer} or key {signer}: {:?}", refused.error_reason);
        }
        // Paying 0.02 on a channel of its own doesn't lift it for the day (fix round 5).
        let c = open_channel(&chain, &seller, 43, 50, 11, 0);
        seller.bill_answer(&c.id, &[43; 16], 0, 20_000);
        pay(&seller, &c, 50, 20_000, 0);
        assert!(seller.has_paid(&who(50)));
        assert!(!try_open(&chain, &seller, 44, 50, 12).success);
    }

    /// R5-3 (review 5): with the slots for channels that never paid all taken, those idle for ten
    /// minutes are closed, so the slots free up; below the cap they keep their hour.
    #[test]
    fn r5_3_idle_channels_that_never_paid_free_their_slots_when_the_cap_is_reached() {
        let minutes = |m: u64| m * 60_000;
        for (cap, closed) in [(2, true), (3, false)] {
            let chain = Chain::new(DEVNET_GENESIS);
            let seller = seller_on(&chain, None).with_limits(Limits { max_open_unpaid: cap, ..Limits::agent() });
            let a = open_channel(&chain, &seller, 1, 2, 5, 0);
            let b = open_channel(&chain, &seller, 3, 4, 5, 0);
            let evicted: Vec<Address> = seller.look_after(minutes(11)).into_iter().filter_map(|x| if let Action::Evicted { channel, .. } = x { Some(channel) } else { None }).collect();
            assert_eq!(evicted.len() == 2 && evicted.contains(&a.id) && evicted.contains(&b.id), closed, "cap {cap}: {evicted:?}");
        }
    }

    /// R5-2 (review 5): standing counts what vouchers pay of answers billed: a voucher ahead of the
    /// bill counts once answers are billed under it; a bill that comes down takes nothing back; a
    /// file from before this round earns standing again from its channels' counts, and round 4's
    /// "paid" list (a voucher of any size) isn't taken.
    #[test]
    fn standing_is_what_vouchers_paid_of_answers_billed() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("seller.json");
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, Some(file.clone())).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        let a = open_channel(&chain, &seller, 1, 2, 5, 0);
        pay(&seller, &a, 2, 50_000, 0);
        assert_eq!(seller.standing(&who(2)), 0, "paid ahead, nothing billed");
        seller.bill_answer(&a.id, &[1; 16], 0, 30_000);
        assert_eq!((seller.standing(&who(2)), seller.standing(&who(1))), (30_000, 30_000), "an answer billed under the voucher ahead");
        seller.bill_answer(&a.id, &[1; 16], 0, 20_000);
        assert_eq!(seller.standing(&who(2)), 30_000, "its bill came down: nothing taken back");
        seller.bill_answer(&a.id, &[2; 16], 0, 40_000);
        assert_eq!(seller.standing(&who(2)), 50_000, "no more than the voucher");
        // Another channel, its buyer's voucher of 1 micro-USDC on nothing billed (round 4's "paid").
        let b = open_channel(&chain, &seller, 3, 4, 5, 0);
        pay(&seller, &b, 4, 1, 0);
        seller.flush();
        // The file as round 4 wrote it: no standing, no `earned`, its `paid_by` list.
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        v["counters"].as_object_mut().unwrap().remove("standing");
        v["counters"]["paidBy"] = json!({ who(4).to_string(): 1, who(3).to_string(): 1 });
        for c in v["channels"].as_array_mut().unwrap() {
            c.as_object_mut().unwrap().remove("earned");
            c["paid"] = json!(true);
        }
        std::fs::write(&file, serde_json::to_string(&v).unwrap()).unwrap();
        let back = seller_on(&chain, Some(file));
        assert_eq!(back.standing(&who(2)), 50_000, "earned again from its counts: min(50,000, 60,000)");
        assert!(!back.has_paid(&who(4)) && !back.has_paid(&who(3)), "1 micro-USDC on nothing billed");
    }

    /// R5-4 (review 5): a key left owing a residue it can't pay is told to close the channel and open
    /// a new one; once closed, the channel's loss is written off and the key owes nothing there, so
    /// that is true. A key whose channel never paid closing owing less than twice the new buyer's
    /// allowance may open again.
    #[test]
    fn a_residue_written_off_at_its_close_is_owed_no_more() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        let a = open_channel(&chain, &seller, 1, 2, 5, 0);
        seller.bill_answer(&a.id, &[1; 16], 0, 90_000);
        pay(&seller, &a, 2, 4_000, 0);
        assert_eq!(seller.outstanding(&who(2)), 86_000);
        assert!(seller.refund(&a.id, &who(2), None, 1).success);
        assert_eq!(seller.outstanding(&who(2)), 0, "written off at its close");
        assert!(try_open(&chain, &seller, 1, 2, 8).success, "82,000 beyond what it had paid (4,000), under the 200,000 a day");
    }

    /// R5-8 (review 5): a channel that never paid is closed an hour after its last answer, not its
    /// open: one whose first answer came at minute 59 isn't sealed at minute 61.
    #[test]
    fn r5_8_a_channel_that_never_paid_is_closed_an_hour_after_its_last_answer() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits::agent());
        let now = wall_ms();
        let c = open_channel(&chain, &seller, 1, 2, 5, now - 59 * 60_000);
        seller.bill_answer(&c.id, &[1; 16], 0, 1_000);
        assert!(!seller.look_after(now + 2 * 60_000).iter().any(|a| matches!(a, Action::Evicted { .. })), "billed 2 minutes ago");
        assert!(seller.look_after(wall_ms() + HOUR).iter().any(|a| matches!(a, Action::Evicted { .. })), "an hour after its answer");
    }

    /// R5-9 (review 5): a write-off of 1 micro-USDC at a close doesn't take away an honest buyer's
    /// standing.
    #[test]
    fn r5_9_a_tiny_write_off_doesnt_take_an_honest_buyers_standing() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        let a = open_channel(&chain, &seller, 1, 2, 5, 0);
        seller.bill_answer(&a.id, &[1; 16], 0, 50_000);
        pay(&seller, &a, 2, 50_000, 0);
        assert!(seller.has_paid(&who(2)));
        let b = open_channel(&chain, &seller, 1, 2, 6, 0);
        seller.bill_answer(&b.id, &[2; 16], 0, 1_000);
        pay(&seller, &b, 2, 999, 0);
        assert!(seller.refund(&b.id, &who(2), None, 1).success);
        assert!(seller.has_paid(&who(2)) && seller.has_paid(&who(1)), "1 micro-USDC written off");
    }

    /// F5 (fix round 3): below its SOL reserve (plus an open's rent) a seller opens no new channel,
    /// with nothing sent; a top-up still goes.
    #[test]
    fn a_seller_low_on_sol_opens_no_new_channel_and_still_takes_top_ups() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits::agent());
        accounts(&chain, 1, Some(1));
        chain.balance.store(DEFAULT_SOL_RESERVE_LAMPORTS + 3_999_999, std::sync::atomic::Ordering::SeqCst);
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 1_000_000, 0);
        let account = chain.accounts.lock().unwrap()[&config.id.to_string()].clone();
        chain.remove(&config.id);
        let answer = seller.deposit(&deposit(&seller, &cc, 1, Setup::Open { deposit: 1_000_000 }, limit()), 1);
        assert!(answer.error_reason.as_deref().unwrap_or("").contains("low on the SOL it keeps for closing its channels"), "{:?}", answer.error_reason);
        assert!(chain.sent().is_empty() && *chain.simulated.lock().unwrap() == 0, "nothing tried");
        chain.balance.store(DEFAULT_SOL_RESERVE_LAMPORTS + 4_000_000, std::sync::atomic::Ordering::SeqCst);
        chain.put(&config.id, &account.0, account.1);
        let answer = seller.deposit(&deposit(&seller, &cc, 1, Setup::Open { deposit: 1_000_000 }, limit()), 2);
        assert!(answer.success, "{:?}", answer.error_reason);
        // Low again: a top-up of the open channel is still taken.
        chain.balance.store(0, std::sync::atomic::Ordering::SeqCst);
        let answer = seller.deposit(&deposit(&seller, &cc, 1, Setup::TopUp { amount: 1_000_000 }, limit()), 3);
        assert!(answer.error_reason.as_deref().is_none_or(|r| !r.contains("SOL")), "{:?}", answer.error_reason);
    }

    /// N3 (b) (review 24 Dec): the one-at-a-time hold on a payer wallet is taken only once the
    /// deposit is that wallet's own signed canonical transaction: a stranger naming the wallet,
    /// while its check waits on the chain, doesn't make the wallet's own deposit wait.
    #[test]
    fn a_deposit_naming_a_strangers_wallet_doesnt_hold_it() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = Arc::new(seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() }));
        accounts(&chain, 1, Some(1));
        let (victim, _) = channel_on_chain(&chain, &seller, 1, 2, 21, ChannelStatus::Open, 1_000_000, 0);
        let (forged_cc, _) = channel_on_chain(&chain, &seller, 1, 3, 22, ChannelStatus::Open, 1_000_000, 0);
        // Wallet 1's deposit with its signature spoilt: not the wallet's own.
        let mut forged = deposit(&seller, &forged_cc, 1, Setup::Open { deposit: 1_000_000 }, limit());
        if let Payload::Deposit { deposit: d, .. } = &mut forged.payload {
            let mut tx = Transaction::from_base64(&d.transaction).unwrap();
            for sig in tx.signatures.iter_mut() {
                sig[0] ^= 0xff;
            }
            d.transaction = tx.to_base64();
        }
        chain.slot_delay_ms.store(600, std::sync::atomic::Ordering::SeqCst);
        let stranger = {
            let seller = Arc::clone(&seller);
            std::thread::spawn(move || seller.deposit(&forged, 1))
        };
        std::thread::sleep(std::time::Duration::from_millis(200));
        chain.slot_delay_ms.store(0, std::sync::atomic::Ordering::SeqCst);
        let own = seller.deposit(&deposit(&seller, &victim, 1, Setup::Open { deposit: 1_000_000 }, limit()), 1);
        assert!(own.success, "{:?}", own.error_reason);
        let refused = stranger.join().unwrap();
        assert!(!refused.success && refused.error_reason.unwrap_or_default().contains("buyer hasn't signed"));
    }

    /// N3 (a): deposits that fail on chain (their fee spent) are counted per payer wallet and per
    /// buyer: past [`MAX_FAILED_PER_HOUR`] that wallet is refused for the hour, and others aren't;
    /// the hourly cap in all counts only deposits that landed.
    #[test]
    fn failing_deposits_are_limited_per_wallet_and_dont_use_up_the_hourly_cap() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, max_sponsored_per_hour: 1, ..Limits::agent() });
        accounts(&chain, 1, Some(1));
        accounts(&chain, 3, Some(1));
        chain.fail_on_chain.store(true, std::sync::atomic::Ordering::SeqCst);
        for salt in 0..MAX_FAILED_PER_HOUR as u64 {
            let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 40 + salt, ChannelStatus::Open, 1_000_000, 0);
            chain.remove(&config.id);
            let answer = seller.deposit(&deposit(&seller, &cc, 1, Setup::Open { deposit: 1_000_000 }, limit()), 10 + salt);
            assert!(answer.error_reason.unwrap_or_default().contains("failed on chain"));
        }
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 49, ChannelStatus::Open, 1_000_000, 0);
        chain.remove(&config.id);
        let sent = chain.sent().len();
        let answer = seller.deposit(&deposit(&seller, &cc, 1, Setup::Open { deposit: 1_000_000 }, limit()), 20);
        assert!(answer.error_reason.unwrap_or_default().contains("deposits from that wallet or buyer failed on chain in the last hour"));
        assert_eq!(chain.sent().len(), sent, "nothing sent");
        // Another buyer, another wallet: taken, and it lands; the cap in all (1) wasn't used by
        // the failed ones.
        chain.fail_on_chain.store(false, std::sync::atomic::Ordering::SeqCst);
        let (cc, _) = channel_on_chain(&chain, &seller, 3, 4, 50, ChannelStatus::Open, 1_000_000, 0);
        let answer = seller.deposit(&deposit(&seller, &cc, 3, Setup::Open { deposit: 1_000_000 }, limit()), 21);
        assert!(answer.success, "{:?}", answer.error_reason);
    }

    /// L5 (review 23 Dec): every write of the seller's state file is flushed to disk before it is
    /// renamed into place.
    #[test]
    fn the_sellers_state_file_is_flushed_before_it_is_renamed() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("seller.json");
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, Some(file.clone()));
        let _ = crate::paychan::testing::take_synced();
        let (cc, config) = channel_on_chain(&chain, &seller, 1, 2, 5, ChannelStatus::Open, 2_000_000, 0);
        seller.observe(&cc, &svm::Channel::decode(&chain.accounts.lock().unwrap()[&config.id.to_string()].1).unwrap(), 0).unwrap();
        assert_eq!(crate::paychan::testing::take_synced(), vec![file.clone()]);
        assert!(file.exists() && !file.with_extension("tmp").exists());
    }

    /// F6 (fix round 3): failing deposits from many fresh wallet-and-key pairs, each throttled on its
    /// own, don't refuse every new wallet: the cap in all is high ([`MAX_FAILED_IN_ALL_PER_HOUR`]).
    #[test]
    fn failing_deposits_from_fresh_pairs_dont_refuse_every_new_wallet() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, max_open: 1_000, ..Limits::agent() });
        chain.fail_on_chain.store(true, std::sync::atomic::Ordering::SeqCst);
        for i in 0..60u8 {
            accounts(&chain, 100 + i, Some(1));
            for j in 0..2u64 {
                let (cc, config) = channel_on_chain(&chain, &seller, 100 + i, 170 + i, 1_000 + u64::from(i) * 2 + j, ChannelStatus::Open, 1_000_000, 0);
                chain.remove(&config.id);
                let answer = seller.deposit(&deposit(&seller, &cc, 100 + i, Setup::Open { deposit: 1_000_000 }, limit()), 10);
                assert!(answer.error_reason.unwrap_or_default().contains("failed on chain ("));
            }
        }
        chain.fail_on_chain.store(false, std::sync::atomic::Ordering::SeqCst);
        accounts(&chain, 240, Some(1));
        let (cc, _) = channel_on_chain(&chain, &seller, 240, 241, 9, ChannelStatus::Open, 1_000_000, 0);
        let answer = seller.deposit(&deposit(&seller, &cc, 240, Setup::Open { deposit: 1_000_000 }, limit()), 20);
        assert!(answer.success, "a new honest wallet refused: {:?}", answer.error_reason);
    }

    /// R1 (review 24 Dec, third): an open holds a slot against the caps only once its transaction is
    /// its wallet's own canonical one, so payloads with a spoilt signature, waiting on the chain,
    /// can't take the slots honest opens need.
    #[test]
    fn an_unsigned_open_holds_no_open_slot() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = Arc::new(seller_on(&chain, None).with_limits(Limits { max_open: 1, max_open_per_peer: 10, ..Limits::agent() }));
        accounts(&chain, 1, Some(1));
        accounts(&chain, 3, Some(1));
        let (forged_cc, _) = channel_on_chain(&chain, &seller, 1, 2, 21, ChannelStatus::Open, 1_000_000, 0);
        let mut forged = deposit(&seller, &forged_cc, 1, Setup::Open { deposit: 1_000_000 }, limit());
        if let Payload::Deposit { deposit: d, .. } = &mut forged.payload {
            let mut tx = Transaction::from_base64(&d.transaction).unwrap();
            for sig in tx.signatures.iter_mut() {
                sig[0] ^= 0xff;
            }
            d.transaction = tx.to_base64();
        }
        let (honest, _) = channel_on_chain(&chain, &seller, 3, 4, 22, ChannelStatus::Open, 1_000_000, 0);
        chain.slot_delay_ms.store(600, std::sync::atomic::Ordering::SeqCst);
        let stranger = {
            let seller = Arc::clone(&seller);
            std::thread::spawn(move || seller.deposit(&forged, 1))
        };
        std::thread::sleep(std::time::Duration::from_millis(200));
        let own = seller.deposit(&deposit(&seller, &honest, 3, Setup::Open { deposit: 1_000_000 }, limit()), 1);
        assert!(!stranger.join().unwrap().success);
        assert!(own.success, "{:?}", own.error_reason);
    }

    // ---- Fix round 6 (review 6): the red tests, first run against the round-5 code ----

    /// R6-1 (review 6), the cheater: answers admitted on a channel and billed after its buyer closed
    /// it are written off as they are billed: off the key's and wallet's standing first, the rest
    /// counted against the day's budget and that buyer's bar. So a key with standing loses it, and
    /// a fresh key closing during answers twice is barred for the day.
    #[test]
    fn r6_1_an_answer_billed_after_its_channels_close_is_written_off_standing_first() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        let now = wall_ms();
        let new = Some(DEFAULT_MAX_UNPAID_NEW);
        // A key that paid 0.90 for its answers (wallet 1, key 2) may owe the whole 1.00.
        let paid = open_channel(&chain, &seller, 1, 2, 5, 0);
        seller.bill_answer_at(&paid.id, &[1; 16], 1, 900_000, now);
        pay(&seller, &paid, 2, 900_000, now);
        assert_eq!(seller.allowance(&who(2), DEFAULT_MAX_UNPAID, new, now).amount, DEFAULT_MAX_UNPAID);
        // It has 1.00 of answers admitted on another channel, and closes that one before they are billed.
        let c = open_channel(&chain, &seller, 1, 2, 6, 0);
        assert!(seller.refund(&c.id, &who(2), None, now).success);
        assert_eq!(seller.written_off_today(now), 0, "nothing billed at the close");
        // They finish, and are billed on the closed channel.
        seller.bill_answer_at(&c.id, &[2; 16], 2, 500_000, now);
        seller.bill_answer_at(&c.id, &[3; 16], 3, 500_000, now);
        assert_eq!((seller.standing(&who(2)), seller.standing(&who(1))), (0, 0), "its standing paid for 0.90 of them");
        assert_eq!(seller.written_off_today(now), 100_000, "the 0.10 beyond it counted");
        assert_eq!(seller.allowance(&who(2), DEFAULT_MAX_UNPAID, new, now).amount, DEFAULT_MAX_UNPAID_NEW, "a new key's allowance again");
        // A fresh key (wallet 3, key 4) doing it twice, 0.10 each time: barred for the day.
        for salt in [7u8, 8] {
            let c = open_channel(&chain, &seller, 3, 4, u64::from(salt), 0);
            assert!(seller.refund(&c.id, &who(4), None, now).success);
            seller.bill_answer_at(&c.id, &[salt; 16], u64::from(salt), 100_000, now);
        }
        assert_eq!(seller.written_off_today(now), 300_000);
        let refused = try_open(&chain, &seller, 3, 4, 9);
        assert!(refused.error_reason.as_deref().is_some_and(|r| r.contains("closed owing this seller 0.20 USDC in the last day")), "{:?}", refused.error_reason);
    }

    /// R6-1 (review 6), the honest buyer: one that closes (with its newest voucher) while an answer
    /// runs loses that answer's cost from its standing, and nothing more: it still has standing, the
    /// day's budget doesn't move, and it opens again. One whose voucher at the close covered the
    /// answer still running loses nothing.
    #[test]
    fn r6_1_an_honest_buyer_closing_while_an_answer_runs_loses_only_that_answers_cost() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        let now = wall_ms();
        let c = open_channel(&chain, &seller, 1, 2, 5, 0);
        seller.bill_answer_at(&c.id, &[1; 16], 1, 30_000, now);
        seller.bill_answer_at(&c.id, &[2; 16], 2, 20_000, now);
        assert!(seller.refund(&c.id, &who(2), Some((50_000, voucher_on(&c, 50_000))), now).success);
        assert_eq!(seller.standing(&who(2)), 50_000);
        seller.bill_answer_at(&c.id, &[3; 16], 3, 20_000, now);
        assert_eq!((seller.standing(&who(2)), seller.standing(&who(1))), (30_000, 30_000), "less that answer's cost only");
        assert!(seller.has_paid(&who(2)));
        assert_eq!(seller.written_off_today(now), 0, "within what it paid");
        let d = open_channel(&chain, &seller, 1, 2, 6, 0);
        seller.bill_answer_at(&d.id, &[4; 16], 4, 10_000, now);
        assert!(seller.refund(&d.id, &who(2), Some((25_000, voucher_on(&d, 25_000))), now).success);
        seller.bill_answer_at(&d.id, &[5; 16], 5, 15_000, now);
        assert_eq!(seller.standing(&who(2)), 55_000, "paid by the voucher it closed with");
        assert_eq!(seller.written_off_today(now), 0);
        assert!(try_open(&chain, &seller, 1, 2, 7).success, "it opens again");
    }

    /// R6-1 (review 6): a channel once closed takes no new priced serve and no voucher (one couldn't
    /// be claimed on it any more): the buyer is told to open a new channel.
    #[test]
    fn r6_1_a_closed_channel_takes_no_new_serve_or_voucher() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        let now = wall_ms();
        let c = open_channel(&chain, &seller, 1, 2, 5, 0);
        seller.bill_answer_at(&c.id, &[1; 16], 1, 30_000, now);
        assert!(seller.can_pay(&who(2), 1_000, now).is_ok());
        assert!(seller.refund(&c.id, &who(2), None, now).success);
        assert_eq!(seller.can_pay(&who(2), 1_000, now).unwrap_err(), "open a payment channel with this provider to be served its priced models");
        let late = seller.take_voucher(&c.id, &who(2), 30_000, &voucher_on(&c, 30_000), now);
        assert!(!late.success, "a voucher after the close");
        assert_eq!(seller.standing(&who(2)), 0, "and no standing from it");
    }

    /// R6-6 (review 6): an answer billed on a channel that was then closed (so written off), whose
    /// receipt is then paid on the buyer's other channel, is no longer counted as lost.
    #[test]
    fn r6_6_a_bill_moved_off_a_closed_channel_is_no_longer_counted_lost() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        let now = wall_ms();
        let c1 = open_channel(&chain, &seller, 3, 4, 5, 0);
        let c2 = open_channel(&chain, &seller, 3, 4, 6, 0);
        seller.bill_answer_at(&c1.id, &[1; 16], 1, 50_000, now);
        assert!(seller.refund(&c1.id, &who(4), None, now).success);
        assert_eq!(seller.written_off_today(now), 50_000);
        // Its receipt is co-signed with a voucher on c2: the voucher counted, then the bill follows it.
        pay(&seller, &c2, 4, 50_000, now);
        assert_eq!(seller.settle_answer(&[1; 16], 1, &c2.id, 50_000, 0), (50_000, 50_000));
        assert_eq!(seller.billed_and_paid(&c2.id), (50_000, 50_000));
        assert_eq!(seller.written_off_today(now), 0, "paid: not lost");
        assert_eq!(seller.standing(&who(4)), 50_000);
    }

    /// R6-5 (review 6): a file from round 4 (no standing kept) earns standing again from its
    /// channels' counts, less what a channel already closed and written off owed.
    #[test]
    fn r6_5_a_round_4_file_credits_no_standing_for_what_its_closed_channels_owed() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("seller.json");
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, Some(file.clone())).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        let now = wall_ms();
        let a = open_channel(&chain, &seller, 1, 2, 5, 0);
        seller.bill_answer_at(&a.id, &[1; 16], 1, 100_000, now);
        pay(&seller, &a, 2, 60_000, now);
        assert!(seller.refund(&a.id, &who(2), None, now).success);
        assert_eq!(seller.standing(&who(2)), 20_000, "paid 60,000, closed owing 40,000");
        let b = open_channel(&chain, &seller, 3, 4, 5, 0);
        seller.bill_answer_at(&b.id, &[2; 16], 2, 50_000, now);
        pay(&seller, &b, 4, 50_000, now);
        seller.flush();
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        v["counters"].as_object_mut().unwrap().remove("standing");
        for c in v["channels"].as_array_mut().unwrap() {
            c.as_object_mut().unwrap().remove("earned");
        }
        std::fs::write(&file, serde_json::to_string(&v).unwrap()).unwrap();
        let back = seller_on(&chain, Some(file));
        assert_eq!((back.standing(&who(2)), back.standing(&who(1))), (20_000, 20_000), "its write-off taken off");
        assert_eq!(back.standing(&who(4)), 50_000);
    }

    /// R6-1 (review 6): while a close of a channel is under way (the claim it sends already read), no
    /// voucher is counted on it, no priced serve admitted on it, no answer's bill settled on it, and
    /// a second close is refused; once it is done (here, refused by the chain), all go again.
    #[test]
    fn r6_1_nothing_is_counted_on_a_channel_while_its_close_is_under_way() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        let now = wall_ms();
        let c = open_channel(&chain, &seller, 1, 2, 5, 0);
        seller.bill_answer_at(&c.id, &[1; 16], 1, 30_000, now);
        {
            let closing = seller.begin_close(&c.id).unwrap();
            assert!(seller.begin_close(&c.id).is_err(), "one close at a time");
            let r = seller.refund(&c.id, &who(2), None, now);
            assert!(r.error_reason.as_deref().is_some_and(|e| e.contains("being closed already")), "{:?}", r.error_reason);
            assert!(!seller.take_voucher(&c.id, &who(2), 30_000, &voucher_on(&c, 30_000), now).success);
            assert_eq!(seller.can_pay(&who(2), 1_000, now).unwrap_err(), "open a payment channel with this provider to be served its priced models");
            assert_eq!(seller.settle_answer(&[1; 16], 1, &c.id, 30_000, 0), (30_000, 30_000));
            assert_eq!((seller.standing(&who(2)), seller.outstanding(&who(2))), (0, 30_000), "nothing paid");
            drop(closing);
        }
        assert!(seller.take_voucher(&c.id, &who(2), 30_000, &voucher_on(&c, 30_000), now).success);
        assert_eq!(seller.standing(&who(2)), 30_000);
        assert!(seller.can_pay(&who(2), 1_000, now).is_ok());
    }

    // ---- Phase 4, final run: the restart defect of rig run 5 (§6, finding 2), red first ----

    /// Rig run 5, finding 2: after a restart, channels this seller closed (written off) before it
    /// count as open until its first round reads them from the chain (a minute after start in the
    /// agent), so a buyer that closed both its channels was refused for having two open, and the
    /// never-paid cap read high. Channels known closed don't count from the start; once read, the
    /// chain's status does.
    #[test]
    fn fin_2_channels_closed_before_a_restart_dont_count_as_open_after_it() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("seller.json");
        let chain = Chain::new(DEVNET_GENESIS);
        let limits = Limits { max_open_per_peer: 2, max_open_unpaid: 2, ..Limits::agent() };
        let seller = seller_on(&chain, Some(file.clone())).with_limits(limits);
        let now = wall_ms();
        // A buyer (wallet 1, key 2) opens its two channels, never pays, and closes both.
        let mut closed = Vec::new();
        for salt in [5, 6] {
            let c = open_channel(&chain, &seller, 1, 2, salt, 0);
            assert!(seller.refund(&c.id, &who(2), None, now).success);
            set_status(&chain, &c, |a| a.status = ChannelStatus::Distributed);
            closed.push(c);
        }
        let _ = seller.look_after(now);
        drop(seller);
        let refusal = |r: &SettlementResponse| r.error_reason.clone().unwrap_or_default();
        // Just after the restart, before any round: a new buyer isn't refused for the two closed
        // never-paid channels, nor the buyer that closed them for having two open.
        let restarted = seller_on(&chain, Some(file.clone())).with_limits(limits);
        let a = try_open(&chain, &restarted, 3, 4, 8);
        let b = try_open(&chain, &restarted, 1, 2, 9);
        assert!(a.success && b.success, "a new buyer: {}; the buyer that closed both: {}", refusal(&a), refusal(&b));
        // A channel written off but not closed on chain (sealed, its pay-out held: its rent still
        // held) counts again once the chain is read: the buyer then has two that hold rent.
        drop(restarted);
        set_status(&chain, &closed[0], |a| a.status = ChannelStatus::Sealed);
        let again = seller_on(&chain, Some(file)).with_limits(limits);
        again.refresh(&closed[0].id, now).unwrap();
        let d = try_open(&chain, &again, 1, 2, 11);
        assert!(refusal(&d).contains("this buyer has 2 channels open with this seller"), "a sealed channel counts once read: {}", refusal(&d));
    }

    // ---- Review 7 (R7-1, R7-3): the red tests, first run against the round-6 code ----

    /// R7-1 (review 7): past its open-slot window, a close's pay-out deletes the channel account. The
    /// seller keeps a channel it closed itself, written off and marked missing, until the miss rule
    /// forgets it (3 reads over 6 hours), so an answer billed after the close is still written off,
    /// standing first. Missing, it counts for no cap; the same for the seller's own closes.
    #[test]
    fn r7_1_a_channel_its_close_deleted_is_kept_so_a_late_bill_is_written_off_standing_first() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { max_open_per_peer: 2, ..Limits::agent() });
        let now = wall_ms();
        // Key 2 has 50,000 of standing (a paid answer).
        let paid = open_channel(&chain, &seller, 1, 2, 5, 0);
        seller.bill_answer_at(&paid.id, &[1; 16], 1, 50_000, now);
        pay(&seller, &paid, 2, 50_000, 0);
        assert_eq!(seller.standing(&who(2)), 50_000);
        // Its second channel is closed by its buyer with an answer still running; the pay-out
        // deletes the account.
        let c = open_channel(&chain, &seller, 1, 2, 6, 0);
        chain.on_send.lock().unwrap().insert(c.id.to_string(), None);
        assert!(seller.refund(&c.id, &who(2), None, now).success);
        assert!(!chain.accounts.lock().unwrap().contains_key(&c.id.to_string()), "deleted on chain");
        // The answer is billed after the close: 80,000, of which 50,000 off standing, 30,000 lost.
        seller.bill_answer_at(&c.id, &[2; 16], 2, 80_000, now);
        assert_eq!((seller.standing(&who(2)), seller.written_off_today(now)), (0, 30_000), "the late bill counted, standing first");
        // The deleted channel holds no slot: key 2 opens again (2 at most; `paid` is one).
        let (fresh, fresh_config) = channel_on_chain(&chain, &seller, 1, 2, 8, ChannelStatus::Open, 1_000_000, 0);
        chain.remove(&fresh_config.id);
        let again = seller.deposit(&deposit(&seller, &fresh, 1, Setup::Open { deposit: 1_000_000 }, limit()), 3);
        assert!(again.error_reason.as_deref().is_none_or(|r| !r.contains("channels open with this seller")), "{:?}", again.error_reason);
        // The seller's own close (an idle never-paid channel evicted), deleted the same way.
        let e = open_channel(&chain, &seller, 3, 4, 7, 0);
        chain.on_send.lock().unwrap().insert(e.id.to_string(), None);
        assert!(seller.look_after(now).contains(&Action::Evicted { channel: e.id, settled: 0 }));
        seller.bill_answer_at(&e.id, &[3; 16], 3, 40_000, now);
        assert_eq!(seller.written_off_today(now), 70_000, "key 4 has no standing: all of it");
        // Both are forgotten by the miss rule, not before.
        let known = |id: &Address| seller.channels().iter().any(|k| k.0 == *id);
        assert!(known(&c.id) && known(&e.id));
        let _ = seller.look_after(now + 60_000);
        let gone = seller.look_after(now + MISS_SPAN_MS + 120_000);
        assert!(gone.contains(&Action::Forgotten { channel: c.id }) && gone.contains(&Action::Forgotten { channel: e.id }), "{gone:?}");
        assert_eq!(seller.written_off_today(now), 70_000, "forgetting them counts nothing twice");
    }

    /// R7-3 (review 7): a close whose send can't be told to have landed (the node says nothing of
    /// it) but did: no voucher is counted and no serve admitted on the channel until the chain is
    /// read; read sealed (or gone), it is written off.
    #[test]
    fn r7_3_a_close_whose_landing_is_unknown_takes_no_voucher_until_the_chain_is_read() {
        let chain = Chain::new(DEVNET_GENESIS);
        let pace = super::super::rpc::Pace { poll: std::time::Duration::from_millis(1), resend: std::time::Duration::from_millis(1), give_up: std::time::Duration::from_millis(50), longest: std::time::Duration::from_millis(300) };
        let seller = Seller::new(offer(svm::NETWORK_DEVNET, usdc()), Wallet::from_key(key(11)), Rpc::new("http://node", chain.node()).with_pace(pace), None).unwrap().with_limits(Limits { max_open_per_peer: 10, ..Limits::agent() });
        let now = wall_ms();
        let c = open_channel(&chain, &seller, 1, 2, 5, 0);
        seller.bill_answer_at(&c.id, &[1; 16], 1, 30_000, now);
        // The close is sent and lands (sealed and paid out), but the node never says so.
        chain.on_send.lock().unwrap().insert(c.id.to_string(), Some(ChannelStatus::Distributed));
        chain.no_status.store(true, std::sync::atomic::Ordering::SeqCst);
        let closed = seller.refund(&c.id, &who(2), None, now);
        chain.no_status.store(false, std::sync::atomic::Ordering::SeqCst);
        assert!(!closed.success, "its landing isn't known: {:?}", closed.error_reason);
        // A voucher now can't be claimed (the channel is sealed): not counted, no standing from it.
        let v = seller.take_voucher(&c.id, &who(2), 30_000, &voucher_on(&c, 30_000), now);
        assert!(!v.success, "a voucher counted on a sealed channel: {:?}", v.extra);
        assert_eq!(seller.standing(&who(2)), 0);
        assert!(seller.can_pay(&who(2), 1_000, now).is_err(), "no serve on it");
        assert_eq!(seller.written_off_today(now), 30_000, "read sealed: written off");
    }

    // ---- Review 8 (R8-1, R8-2): the red tests, first run against the final-round code ----

    /// A channel of buyer 1 (key 2, salt `salt`) opened, then closed by its buyer at `at`, its account
    /// deleted by the close's pay-out (R7-1): kept on the desk, written off and missing.
    fn closed_and_deleted(chain: &Arc<Chain>, seller: &Seller<Arc<FakeNode>>, salt: u64, at: u64) -> Config {
        let c = open_channel(chain, seller, 1, 2, salt, at);
        chain.on_send.lock().unwrap().insert(c.id.to_string(), None);
        assert!(seller.refund(&c.id, &who(2), None, at).success);
        assert!(!chain.accounts.lock().unwrap().contains_key(&c.id.to_string()), "deleted on chain");
        c
    }

    /// R8-1 (review 8): the miss rule's first miss is saved, so a channel kept after its close (R7-1)
    /// is forgotten 6 hours after it went missing though the seller restarts every 100 minutes; until
    /// then, after a restart too, a late bill on it is still written off.
    #[test]
    fn r8_1_a_kept_channel_is_forgotten_though_the_seller_restarts_every_few_hours() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("seller.json");
        let chain = Chain::new(DEVNET_GENESIS);
        let limits = Limits { max_open_per_peer: 10, ..Limits::agent() };
        let mut seller = seller_on(&chain, Some(file.clone())).with_limits(limits);
        let start = wall_ms();
        let c = closed_and_deleted(&chain, &seller, 5, start);
        let (mut t, mut restarted, mut billed, mut forgotten) = (start, start, false, None);
        while t <= start + 7 * HOUR {
            if t - restarted >= 100 * 60_000 {
                drop(seller);
                seller = seller_on(&chain, Some(file.clone())).with_limits(limits);
                restarted = t;
            }
            if !billed && t >= start + 5 * HOUR {
                // An answer billed on it after a restart, within the 6 hours: written off (key 2 has no standing).
                seller.bill_answer_at(&c.id, &[2; 16], 2, 40_000, t);
                assert_eq!(seller.written_off_today(t), 40_000, "a late bill within the window, after restarts");
                billed = true;
            }
            if seller.look_after(t).contains(&Action::Forgotten { channel: c.id }) {
                forgotten = Some(t);
                break;
            }
            t += 20 * 60_000;
        }
        let at = forgotten.expect("forgotten within 7 hours, though restarted every 100 minutes");
        assert!(at - start >= MISS_SPAN_MS && at - start <= MISS_SPAN_MS + 20 * 60_000, "forgotten {} min after its close", (at - start) / 60_000);
        assert!(seller.channels().is_empty() && read_saved(&file).unwrap().is_empty());
        assert_eq!(seller.written_off_today(at), 40_000, "forgetting it counts nothing twice");
    }

    /// R8-1 (review 8): a state file of the final round (no miss saved) is read, its kept channel's
    /// miss counted from its first read after the upgrade and saved from then on, so the 6 hours
    /// run from then across a restart.
    #[test]
    fn r8_1_a_state_file_without_saved_misses_is_read_and_upgraded() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("seller.json");
        let chain = Chain::new(DEVNET_GENESIS);
        let limits = Limits { max_open_per_peer: 10, ..Limits::agent() };
        let seller = seller_on(&chain, Some(file.clone())).with_limits(limits);
        let start = wall_ms();
        let c = closed_and_deleted(&chain, &seller, 5, start);
        drop(seller);
        // As the final round wrote it: no miss fields.
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        for r in v["channels"].as_array_mut().unwrap() {
            r.as_object_mut().unwrap().retain(|k, _| !k.starts_with("missing"));
        }
        std::fs::write(&file, serde_json::to_string(&v).unwrap()).unwrap();
        assert_eq!(v["channels"][0]["writtenOff"], json!(true));
        let up = start + HOUR;
        let seller = seller_on(&chain, Some(file.clone())).with_limits(limits);
        assert_eq!(seller.channels().len(), 1, "taken");
        assert_eq!(seller.look_after(up), vec![Action::NotFound { channel: c.id, misses: 1 }], "missing from its first read after the upgrade");
        seller.flush();
        let new: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!((new["channels"][0]["missingSinceMs"].as_u64(), new["channels"][0]["missingReads"].as_u64()), (Some(up), Some(1)), "saved from then on");
        // The 6 hours run from then, across a restart.
        drop(seller);
        let seller = seller_on(&chain, Some(file.clone())).with_limits(limits);
        assert!(!seller.look_after(up + MISS_SPAN_MS - 60_000).contains(&Action::Forgotten { channel: c.id }));
        assert!(seller.look_after(up + MISS_SPAN_MS).contains(&Action::Forgotten { channel: c.id }));
        assert!(read_saved(&file).unwrap().is_empty());
    }

    /// R8-1 (review 8): a buyer opening and closing two channels an hour, with the seller restarted
    /// every 90 minutes for 30 hours: the kept set never holds more than the channels closed in the
    /// last 7 hours, and empties once the closes stop.
    #[test]
    fn r8_1_the_kept_set_stays_bounded_across_repeated_restarts() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("seller.json");
        let chain = Chain::new(DEVNET_GENESIS);
        let limits = Limits { max_open_per_peer: 100, ..Limits::agent() };
        let mut seller = seller_on(&chain, Some(file.clone())).with_limits(limits);
        let start = wall_ms();
        let (mut restarted, mut most, mut salt) = (start, 0, 100);
        for step in 0..(37 * 3) {
            let t = start + step * 20 * 60_000;
            if t - restarted >= 90 * 60_000 {
                drop(seller);
                seller = seller_on(&chain, Some(file.clone())).with_limits(limits);
                restarted = t;
            }
            if step % 3 == 0 && step < 30 * 3 {
                for _ in 0..2 {
                    closed_and_deleted(&chain, &seller, salt, t);
                    salt += 1;
                }
            }
            let _ = seller.look_after(t);
            most = most.max(seller.channels().len());
        }
        assert!(most <= 2 * 7, "at most the last 7 hours' closes kept: {most} (60 closed in all)");
        assert!(seller.channels().is_empty(), "{} kept 7 hours after the last close", seller.channels().len());
        assert!(read_saved(&file).unwrap().is_empty());
    }

    /// R8-2 (review 8): a kept, closed channel is read after its close and in the next round, then
    /// every 2 hours, not every round, so a round's reads stay near the live channels'; the 6-hour
    /// rule still forgets it at the first round past 6 hours, not before.
    #[test]
    fn r8_2_kept_closed_channels_are_read_every_two_hours_not_every_round() {
        let chain = Chain::new(DEVNET_GENESIS);
        let seller = seller_on(&chain, None).with_limits(Limits { idle_close_unpaid_ms: 0, idle_close_ms: 0, max_open_per_peer: 100, ..Limits::agent() });
        let start = wall_ms();
        let live = open_channel(&chain, &seller, 3, 4, 1, start);
        let kept: Vec<Config> = (0..5).map(|i| closed_and_deleted(&chain, &seller, 10 + i, start)).collect();
        chain.reads.lock().unwrap().clear();
        let total = || chain.reads.lock().unwrap().values().sum::<u32>();
        // A round a minute for 3 hours.
        let mut quiet = 0;
        for m in 1..=180 {
            let before = total();
            let actions = seller.look_after(start + m * 60_000);
            assert_eq!(actions.len(), 5, "each kept one still reported: {actions:?}");
            quiet += usize::from(total() - before == 1);
        }
        assert_eq!(chain.reads_of(&live.id), 180, "the live channel read every round");
        for c in &kept {
            assert_eq!(chain.reads_of(&c.id), 2, "a kept one: the next round, then 2 hours on");
        }
        assert_eq!(quiet, 178, "rounds reading the live channel only");
        // Then a round every 10 minutes: forgotten at the first round 6 hours after the close.
        let mut forgotten = None;
        for m in (190..=420).step_by(10) {
            let actions = seller.look_after(start + m * 60_000);
            if kept.iter().all(|c| actions.contains(&Action::Forgotten { channel: c.id })) {
                forgotten = Some(m);
                break;
            }
            assert!(!actions.iter().any(|a| matches!(a, Action::Forgotten { .. })), "at {m} min: {actions:?}");
        }
        assert_eq!(forgotten, Some(360), "forgotten 6 hours after the close, not before");
        assert_eq!(seller.channels().len(), 1, "the live one stays");
        assert!(chain.sent().len() == 5, "nothing sent for the kept ones: {} sent", chain.sent().len());
    }
}
