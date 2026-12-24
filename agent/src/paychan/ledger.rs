//! Keeping count on both sides of a channel: the seller accepting vouchers before it serves, and
//! the buyer signing them.
//!
//! No chain access here: the seller's book is given what the chain says about a channel
//! ([`SellerBook::observe`]) and works from that copy. The rules are Phase 2, 3 and section 4.6 of
//! the specification, for buyer-signed vouchers:
//!
//! - A voucher must be for exactly what was charged so far plus this request's price.
//! - It is checked and held before the work starts, counted only when the work succeeded
//!   ([`SellerBook::reserve`], [`SellerBook::commit`], [`SellerBook::release`]): a failed request
//!   charges nothing and its voucher is thrown away.
//! - The seller never counts more than the newest voucher the buyer signed, and never more than
//!   the deposit on chain.
//! - A buyer that has lost count takes the seller's figure only with the buyer's own signature on
//!   it as proof ([`BuyerChannel::adopt`]).
//!
//! Paying **after** each answer, at a per-token price (the voucher comes with the answer's
//! co-signed receipt, for what that answer cost): [`SellerBook::check_paid`], then
//! [`SellerBook::count_paid`] once the receipt is co-signed. The same rules, with the amount the
//! answer's charge instead of a fixed price.

use std::collections::HashMap;

use ed25519_dalek::SigningKey;

use super::svm::{self, Address, Channel, ChannelStatus};
use super::wire::{code, parse_amount, BatchVoucher, ChannelConfig, ChannelState, Config, Refusal, ResponseExtra, Terms, VoucherState};

/// How old the seller's copy of a channel's chain state may be before a voucher must wait for a
/// fresh read (the specification's "bounded freshness interval").
pub const FRESH_FOR_MS: u64 = 60_000;

/// What the chain said about a channel, and when it was read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Seen {
    deposit: u64,
    settled: u64,
    status: ChannelStatus,
    closure_started_at: i64,
    at_ms: u64,
    /// Read from the chain since this book was made (not only restored from a file).
    read: bool,
}

/// One channel in the seller's book.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Kept {
    seen: Seen,
    /// What has been charged in all: the amount of the newest counted voucher.
    charged: u64,
    /// The newest counted voucher's signature (none before the first).
    signature: Option<String>,
    /// A voucher checked and held while its request runs.
    held: Option<(u64, String)>,
    /// The channel's voucher key: every voucher on it must be signed by it.
    signer: Address,
}

/// A voucher held for a request that is about to run. Hand it back to [`SellerBook::commit`] when
/// the request succeeded, or to [`SellerBook::release`] when it didn't.
#[derive(Debug, PartialEq, Eq)]
#[must_use = "a held voucher must be committed or released"]
pub struct Held {
    pub channel: Address,
    /// The new total, once committed.
    pub max_claimable: u64,
    /// What this request costs.
    pub amount: u64,
}

/// A voucher for an answer already given, checked by [`SellerBook::check_paid`] and waiting to be
/// counted by [`SellerBook::count_paid`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use = "a checked payment is counted once the receipt is co-signed"]
pub struct Paid {
    pub channel: Address,
    /// The new total, once counted.
    pub max_claimable: u64,
    /// What the answer cost.
    pub amount: u64,
    signature: String,
}

/// What a seller can take to the chain for a channel: the newest counted voucher, when it is
/// above what the chain has already settled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Claim {
    pub channel: Address,
    pub max_claimable: u64,
    pub signature: String,
}

/// The seller's count of every channel paying it.
#[derive(Debug, Default)]
pub struct SellerBook {
    channels: HashMap<Address, Kept>,
}

impl SellerBook {
    /// Take in what the chain says about a channel (its account, read at `now_ms`). The account
    /// must be the channel `config` describes, set up as the terms require: this seller's fee
    /// payer in both sponsor seats, the buyer's voucher signer, the right token and grace period,
    /// and every payout going to `payTo`. A first sight adds the channel; a later one refreshes it.
    pub fn observe(&mut self, terms: &Terms, config: &Config, account: &Channel, now_ms: u64) -> Result<(), Refusal> {
        if account.seeds() != config.seeds {
            // Which seed differs decides the code another implementation would give.
            if account.payee != terms.fee_payer || account.rent_payer != terms.fee_payer {
                return Err(Refusal::new(code::FEE_PAYER_MISMATCH, "the channel's sponsor isn't this seller's fee payer"));
            }
            if account.authorized_signer != config.seeds.payer_authorizer {
                return Err(Refusal::new(code::VOUCHER_SIGNATURE, "the channel's voucher signer isn't the one described"));
            }
            return Err(Refusal::new(code::CHANNEL_STATE, "the account isn't the channel described"));
        }
        if account.rent_payer != terms.fee_payer {
            return Err(Refusal::new(code::FEE_PAYER_MISMATCH, "the channel's rent payer isn't this seller's fee payer"));
        }
        if account.grace_period != terms.withdraw_delay {
            return Err(Refusal::new(code::WITHDRAW_DELAY_MISMATCH, "the channel's grace period isn't the withdrawDelay offered"));
        }
        if account.distribution_hash != svm::whole_to(&terms.pay_to) {
            return Err(Refusal::new(code::CHANNEL_STATE, "the channel doesn't pay everything to payTo"));
        }
        if account.settled > account.deposit {
            return Err(Refusal::new(code::CHANNEL_STATE, "the channel has settled more than its deposit"));
        }
        let seen = Seen { deposit: account.deposit, settled: account.settled, status: account.status, closure_started_at: account.closure_started_at, at_ms: now_ms, read: true };
        match self.channels.get_mut(&config.id) {
            Some(kept) => {
                kept.seen = seen;
                // A claim this seller didn't count (made from another copy of its book) still happened.
                kept.charged = kept.charged.max(account.settled);
            }
            None => {
                // Whatever is settled on chain was charged before this book knew the channel.
                self.channels.insert(config.id, Kept { seen, charged: account.settled, signature: None, held: None, signer: account.authorized_signer });
            }
        }
        Ok(())
    }

    /// Whether the channel must be read from the chain again before a voucher on it can be taken.
    pub fn needs_fresh_read(&self, channel: &Address, now_ms: u64) -> bool {
        self.channels.get(channel).is_none_or(|k| now_ms.saturating_sub(k.seen.at_ms) > FRESH_FOR_MS)
    }

    /// Check a voucher for a request priced at `terms.amount` and hold it while the request runs.
    /// Refused (with the specification's code) when the channel is unknown or not open, the
    /// voucher is not for exactly "charged so far plus this price", it exceeds the deposit, or
    /// another request on the channel is still running.
    pub fn reserve(&mut self, terms: &Terms, config: &ChannelConfig, voucher: &BatchVoucher, now_ms: u64) -> Result<Held, Refusal> {
        let config = config.check(terms)?;
        let voucher = voucher.check(&config)?;
        if terms.amount == 0 {
            return Err(Refusal::new(code::INVALID_PAYLOAD, "a request with no price takes no voucher"));
        }
        let Some(kept) = self.channels.get_mut(&config.id) else {
            return Err(Refusal::new(code::CHANNEL_STATE, "this seller doesn't know that channel yet"));
        };
        if now_ms.saturating_sub(kept.seen.at_ms) > FRESH_FOR_MS {
            return Err(Refusal::new(code::CHANNEL_STATE, "the channel must be read from the chain again first"));
        }
        match kept.seen.status {
            ChannelStatus::Open => {}
            ChannelStatus::Closing => return Err(Refusal::new(code::CHANNEL_CLOSING, "the buyer has asked to close this channel")),
            _ => return Err(Refusal::new(code::CHANNEL_STATE, "the channel is closed")),
        }
        if kept.held.is_some() {
            return Err(Refusal::new(code::DUPLICATE, "another request on this channel is still running"));
        }
        let expected = kept.charged.checked_add(terms.amount).ok_or_else(|| Refusal::new(code::CUMULATIVE_EXCEEDS_DEPOSIT, "the total would overflow"))?;
        if voucher.max_claimable != expected {
            return Err(Refusal::new(code::CUMULATIVE_AMOUNT_MISMATCH, format!("the voucher is for {} in all; this seller has charged {} and this request costs {}", voucher.max_claimable, kept.charged, terms.amount)));
        }
        if voucher.max_claimable > kept.seen.deposit {
            return Err(Refusal::new(code::CUMULATIVE_EXCEEDS_DEPOSIT, format!("the voucher is for {} in all; the channel holds {}", voucher.max_claimable, kept.seen.deposit)));
        }
        kept.held = Some((voucher.max_claimable, voucher.signature));
        Ok(Held { channel: config.id, max_claimable: voucher.max_claimable, amount: terms.amount })
    }

    /// The request succeeded: count its voucher. Returns what to tell the buyer.
    pub fn commit(&mut self, held: Held) -> ResponseExtra {
        let kept = self.channels.get_mut(&held.channel).expect("a held voucher's channel is in the book");
        if let Some((max, signature)) = kept.held.take().filter(|(max, _)| *max == held.max_claimable) {
            kept.charged = max;
            kept.signature = Some(signature);
        }
        ResponseExtra { commitment_id: Some(format!("{}:{}", held.channel, held.max_claimable)), charged_amount: held.amount.to_string(), channel_state: self.state(&held.channel), voucher: None }
    }

    /// The request failed or was cancelled: charge nothing and forget its voucher.
    pub fn release(&mut self, held: Held) {
        if let Some(kept) = self.channels.get_mut(&held.channel) {
            if kept.held.as_ref().is_some_and(|(max, _)| *max == held.max_claimable) {
                kept.held = None;
            }
        }
    }

    /// Check a voucher that pays for an answer already given (post-pay): `amount` is what the
    /// answer cost (its receipt's charge, for the reply), `max_claimable` the total the voucher is
    /// for, and `signature` the buyer's over it. Nothing is counted yet; hand the result to
    /// [`Self::count_paid`] once the answer's receipt is co-signed.
    ///
    /// Fix round 3: vouchers are cumulative, so any voucher above what this seller holds pays (it
    /// covers this answer and any earlier one whose receipt was lost); it needn't be exactly "charged
    /// so far plus this amount". What it pays against what was billed is the provider's to count.
    /// Refused (with the specification's code) when the amount is nothing, the channel is unknown,
    /// stale or closed, a pre-paid request on it is still running, the voucher isn't above the one
    /// held (`cumulative_amount_mismatch`: the buyer is behind) or exceeds the deposit, or isn't
    /// signed by the channel's voucher key. A channel the buyer has asked to close still takes
    /// payment for answers given: the seller can claim it inside the grace period.
    pub fn check_paid(&self, channel: &Address, amount: u64, max_claimable: u64, signature: &[u8; 64], now_ms: u64) -> Result<Paid, Refusal> {
        if amount == 0 {
            return Err(Refusal::new(code::INVALID_PAYLOAD, "an answer that cost nothing takes no voucher"));
        }
        let signature = self.check_raise(channel, max_claimable, signature, now_ms)?;
        Ok(Paid { channel: *channel, max_claimable, amount, signature })
    }

    /// A voucher sent on its own (fix round 3: the buyer's newest, sent again until acknowledged):
    /// checked as [`Self::check_paid`] checks one, for no answer in particular.
    pub fn check_voucher(&self, channel: &Address, max_claimable: u64, signature: &[u8; 64], now_ms: u64) -> Result<Paid, Refusal> {
        let signature = self.check_raise(channel, max_claimable, signature, now_ms)?;
        let amount = max_claimable.saturating_sub(self.channels.get(channel).map_or(0, |k| k.charged));
        Ok(Paid { channel: *channel, max_claimable, amount, signature })
    }

    /// The checks of [`Self::check_paid`] but the amount's; the signature in base58 when it passes.
    fn check_raise(&self, channel: &Address, max_claimable: u64, signature: &[u8; 64], now_ms: u64) -> Result<String, Refusal> {
        let Some(kept) = self.channels.get(channel) else {
            return Err(Refusal::new(code::CHANNEL_STATE, "this seller doesn't know that channel yet"));
        };
        if now_ms.saturating_sub(kept.seen.at_ms) > FRESH_FOR_MS {
            return Err(Refusal::new(code::CHANNEL_STATE, "the channel must be read from the chain again first"));
        }
        if !matches!(kept.seen.status, ChannelStatus::Open | ChannelStatus::Closing) {
            return Err(Refusal::new(code::CHANNEL_STATE, "the channel is closed"));
        }
        if kept.held.is_some() {
            return Err(Refusal::new(code::DUPLICATE, "another request on this channel is still running"));
        }
        if max_claimable <= kept.charged {
            return Err(Refusal::new(code::CUMULATIVE_AMOUNT_MISMATCH, format!("the voucher is for {max_claimable} in all; this seller holds one for {} already", kept.charged)));
        }
        if max_claimable > kept.seen.deposit {
            return Err(Refusal::new(code::CUMULATIVE_EXCEEDS_DEPOSIT, format!("the voucher is for {max_claimable} in all; the channel holds {}", kept.seen.deposit)));
        }
        let signature = bs58::encode(signature).into_string();
        if !svm::verify_voucher(&signature, &kept.signer, channel, max_claimable, 0) {
            return Err(Refusal::new(code::VOUCHER_SIGNATURE, "the voucher isn't signed by the channel's voucher key"));
        }
        Ok(signature)
    }

    /// The answer's receipt is co-signed: count its voucher (see [`Self::check_paid`]). Never lowers
    /// the count. Returns what to tell the buyer.
    pub fn count_paid(&mut self, paid: Paid) -> ResponseExtra {
        if let Some(kept) = self.channels.get_mut(&paid.channel) {
            if paid.max_claimable > kept.charged {
                kept.charged = paid.max_claimable;
                kept.signature = Some(paid.signature);
            }
        }
        ResponseExtra { commitment_id: Some(format!("{}:{}", paid.channel, paid.max_claimable)), charged_amount: paid.amount.to_string(), channel_state: self.state(&paid.channel), voucher: None }
    }

    /// The seller's view of a channel, to report to its buyer.
    pub fn state(&self, channel: &Address) -> Option<ChannelState> {
        let k = self.channels.get(channel)?;
        Some(ChannelState {
            channel_id: channel.to_string(),
            balance: k.seen.deposit.to_string(),
            total_claimed: k.seen.settled.to_string(),
            withdraw_requested_at: k.seen.closure_started_at,
            charged_cumulative_amount: Some(k.charged.to_string()),
        })
    }

    /// The proof that goes with [`Self::state`] when a buyer has lost count: the newest counted
    /// voucher. None when this book has counted no voucher on the channel.
    pub fn voucher_state(&self, channel: &Address) -> Option<VoucherState> {
        let k = self.channels.get(channel)?;
        Some(VoucherState { signed_max_claimable: k.charged.to_string(), expires_at: 0, signature: k.signature.clone()? })
    }

    /// What can be claimed on chain for a channel now, if anything.
    pub fn claim(&self, channel: &Address) -> Option<Claim> {
        let k = self.channels.get(channel)?;
        let signature = k.signature.clone()?;
        (k.charged > k.seen.settled).then_some(Claim { channel: *channel, max_claimable: k.charged, signature })
    }

    /// What this book has counted on each channel, to save: (channel, total charged, the newest
    /// counted voucher's signature). The chain's figures aren't saved: they are read again.
    pub fn saved(&self) -> Vec<(Address, u64, Option<String>)> {
        let mut out: Vec<_> = self.channels.iter().map(|(id, k)| (*id, k.charged, k.signature.clone())).collect();
        out.sort_by_key(|(id, _, _)| *id);
        out
    }

    /// Take back what [`Self::saved`] kept for the channel `config` describes, after a restart. Its
    /// chain state is unknown until the next [`Self::observe`], so no voucher is taken on it before.
    /// A signature that isn't the channel's voucher key's over `charged` is dropped, with the count
    /// kept only as far as that is what the chain will show.
    pub fn restore(&mut self, config: &Config, charged: u64, signature: Option<String>) {
        let signer = config.seeds.payer_authorizer;
        let signature = signature.filter(|s| svm::verify_voucher(s, &signer, &config.id, charged, 0));
        let charged = if signature.is_some() { charged } else { 0 };
        let seen = Seen { deposit: 0, settled: 0, status: ChannelStatus::Open, closure_started_at: 0, at_ms: 0, read: false };
        self.channels.insert(config.id, Kept { seen, charged, signature, held: None, signer });
    }

    /// The chain's status of a channel, as last read, and its deposit and settled total.
    pub fn seen(&self, channel: &Address) -> Option<(ChannelStatus, u64, u64)> {
        self.channels.get(channel).map(|k| (k.seen.status, k.seen.deposit, k.seen.settled))
    }

    /// Whether `channel`'s state was read from the chain since this book was made: a channel only
    /// restored from a file shows the `Open` it was given until then.
    pub fn read_since_restore(&self, channel: &Address) -> bool {
        self.channels.get(channel).is_some_and(|k| k.seen.read)
    }

    /// Every channel in the book.
    pub fn channels(&self) -> Vec<Address> {
        let mut out: Vec<Address> = self.channels.keys().copied().collect();
        out.sort();
        out
    }

    /// Forget a channel that is gone from the chain.
    pub fn forget(&mut self, channel: &Address) {
        self.channels.remove(channel);
    }

    /// What this seller is owed across every channel beyond what the chain has settled.
    pub fn unclaimed(&self) -> u64 {
        self.channels.values().filter(|k| k.signature.is_some()).map(|k| k.charged.saturating_sub(k.seen.settled)).sum()
    }
}

/// A buyer's side of one channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuyerChannel {
    pub config: ChannelConfig,
    pub id: Address,
    voucher_signer: Address,
    /// What the buyer has put in.
    pub deposit: u64,
    /// What the seller has charged in all, as last confirmed.
    confirmed: u64,
    /// The largest total this buyer has ever signed for on the channel.
    signed: u64,
}

impl BuyerChannel {
    /// A channel the buyer opened with `deposit` in it. `config` must be for `terms`.
    pub fn new(terms: &Terms, config: ChannelConfig, deposit: u64) -> Result<BuyerChannel, Refusal> {
        let checked: Config = config.check(terms)?;
        Ok(BuyerChannel { config, id: checked.id, voucher_signer: checked.seeds.payer_authorizer, deposit, confirmed: 0, signed: 0 })
    }

    /// What the seller has charged in all, as last confirmed.
    pub fn confirmed(&self) -> u64 {
        self.confirmed
    }
    /// What is left to spend.
    pub fn remaining(&self) -> u64 {
        self.deposit.saturating_sub(self.confirmed)
    }
    /// The most this buyer could lose to a seller that claims without serving: what it has signed
    /// for beyond what it knows was charged.
    pub fn at_risk(&self) -> u64 {
        self.signed.saturating_sub(self.confirmed)
    }

    /// Sign the voucher for a request priced `amount`: the confirmed total plus that price.
    /// Refused when `key` isn't the channel's voucher signer or the deposit doesn't cover it.
    pub fn pay(&mut self, key: &SigningKey, amount: u64) -> Result<BatchVoucher, String> {
        if Address::from_key(&key.verifying_key()) != self.voucher_signer {
            return Err("that key doesn't sign vouchers for this channel".into());
        }
        self.pay_with(&|message: &[u8]| Ok(ed25519_dalek::Signer::sign(key, message).to_bytes()), amount)
    }

    /// [`Self::pay`], signing with `sign` (Ed25519 over the voucher message) in place of a key in
    /// hand: a node's identity key never leaves its network layer. The signature is checked
    /// against the channel's voucher signer before it goes anywhere.
    pub fn pay_with(&mut self, sign: super::buyer::VoucherSigner<'_>, amount: u64) -> Result<BatchVoucher, String> {
        if amount == 0 {
            return Err("a request with no price takes no voucher".into());
        }
        let total = self.confirmed.checked_add(amount).filter(|t| *t <= self.deposit).ok_or_else(|| format!("the channel has {} left; this request costs {amount}", self.remaining()))?;
        let signature = bs58::encode(sign(&svm::voucher_message(&self.id, total, 0))?).into_string();
        if !svm::verify_voucher(&signature, &self.voucher_signer, &self.id, total, 0) {
            return Err("that key doesn't sign vouchers for this channel".into());
        }
        self.signed = self.signed.max(total);
        Ok(BatchVoucher { channel_id: self.id.to_string(), max_claimable_amount: total.to_string(), expires_at: 0, signature })
    }

    /// Sign the voucher paying for an answer after it was given (fix round 3): `base`, the total
    /// this buyer had accepted before it, plus `amount`, the answer's charge. Vouchers are
    /// cumulative, so it also pays any earlier answer whose receipt was lost. `base` is never above
    /// what this buyer has signed (no answer is paid twice, and nothing is signed that no answer
    /// accepted); the new total is within the deposit. Refused otherwise, or when `sign` isn't the
    /// channel's voucher key.
    pub fn pay_after(&mut self, sign: super::buyer::VoucherSigner<'_>, base: u64, amount: u64) -> Result<BatchVoucher, String> {
        if amount == 0 {
            return Err("an answer that cost nothing takes no voucher".into());
        }
        if base > self.signed {
            return Err("that total isn't one this buyer signed".into());
        }
        let total = base.checked_add(amount).filter(|t| *t <= self.deposit).ok_or_else(|| format!("the channel has {} left; this answer costs {amount}", self.deposit.saturating_sub(base)))?;
        let signature = bs58::encode(sign(&svm::voucher_message(&self.id, total, 0))?).into_string();
        if !svm::verify_voucher(&signature, &self.voucher_signer, &self.id, total, 0) {
            return Err("that key doesn't sign vouchers for this channel".into());
        }
        self.signed = self.signed.max(total);
        Ok(BatchVoucher { channel_id: self.id.to_string(), max_claimable_amount: total.to_string(), expires_at: 0, signature })
    }

    /// The newest voucher this buyer signed, signed again (Ed25519 gives the same signature), when
    /// the seller hasn't acknowledged it yet: what the buyer sends until it has (fix round 3).
    pub fn unacknowledged(&self, sign: super::buyer::VoucherSigner<'_>) -> Result<Option<BatchVoucher>, String> {
        if self.signed <= self.confirmed {
            return Ok(None);
        }
        let signature = bs58::encode(sign(&svm::voucher_message(&self.id, self.signed, 0))?).into_string();
        if !svm::verify_voucher(&signature, &self.voucher_signer, &self.id, self.signed, 0) {
            return Err("that key doesn't sign vouchers for this channel".into());
        }
        Ok(Some(BatchVoucher { channel_id: self.id.to_string(), max_claimable_amount: self.signed.to_string(), expires_at: 0, signature }))
    }

    /// The seller co-signed a receipt carrying the voucher for `total`, or acknowledged it on its
    /// own: that total is now confirmed. It must be one this buyer signed (never more than its
    /// newest); a confirmation older than the one held changes nothing.
    pub fn confirm_paid(&mut self, total: u64) -> Result<(), String> {
        if total > self.signed {
            return Err("that isn't a voucher this channel signed".into());
        }
        self.confirmed = self.confirmed.max(total);
        Ok(())
    }

    /// What to save of this channel: (what is confirmed, the most ever signed). The rest is in
    /// `config`, `id` and `deposit`.
    pub fn counts(&self) -> (u64, u64) {
        (self.confirmed, self.signed)
    }

    /// A channel saved with [`Self::counts`], taken back after a restart.
    pub fn restore(terms: &Terms, config: ChannelConfig, deposit: u64, confirmed: u64, signed: u64) -> Result<BuyerChannel, Refusal> {
        let mut channel = BuyerChannel::new(terms, config, deposit)?;
        channel.confirmed = confirmed.min(signed);
        channel.signed = signed;
        Ok(channel)
    }

    /// The seller answered that it counted `sent` for a request priced `amount`. Its figures must
    /// be exactly what the voucher said; only then is the new total confirmed.
    pub fn confirm(&mut self, sent: &BatchVoucher, amount: u64, extra: &ResponseExtra) -> Result<(), String> {
        let total = parse_amount(&sent.max_claimable_amount).ok_or("the voucher sent has no amount")?;
        if total != self.confirmed.saturating_add(amount) || total > self.signed {
            return Err("that isn't the voucher this channel is waiting on".into());
        }
        if parse_amount(&extra.charged_amount) != Some(amount) {
            return Err(format!("the seller says it charged {}; the request was priced {amount}", extra.charged_amount));
        }
        if let Some(state) = &extra.channel_state {
            if state.channel_id != self.id.to_string() || state.charged_cumulative_amount.as_deref().and_then(parse_amount) != Some(total) {
                return Err("the seller's count doesn't match the voucher it was sent".into());
            }
        }
        self.confirmed = total;
        Ok(())
    }

    /// The request failed before the seller counted it: nothing was charged. (What was signed stays
    /// counted as at risk: a dishonest seller could still claim that voucher.)
    pub fn failed(&mut self) {}

    /// The seller says the count is different (a corrective reply). Its figure is taken only when
    /// it comes with the buyer's own voucher signature for at least that much: a seller can't move
    /// the count past what the buyer signed. With no voucher on the seller's side, only a count
    /// equal to what the chain has settled (`settled_on_chain`, read by the buyer itself) is taken.
    pub fn adopt(&mut self, state: &ChannelState, proof: Option<&VoucherState>, settled_on_chain: Option<u64>) -> Result<(), String> {
        if state.channel_id != self.id.to_string() {
            return Err("that state is for another channel".into());
        }
        let charged = state.charged_cumulative_amount.as_deref().and_then(parse_amount).ok_or("the seller's state has no count")?;
        match proof {
            Some(p) => {
                let signed_max = parse_amount(&p.signed_max_claimable).ok_or("the proof has no amount")?;
                if p.expires_at != 0 || !svm::verify_voucher(&p.signature, &self.voucher_signer, &self.id, signed_max, 0) {
                    return Err("the proof isn't a voucher this buyer signed".into());
                }
                if charged > signed_max {
                    return Err(format!("the seller counts {charged}; the voucher it shows is for {signed_max}"));
                }
                self.signed = self.signed.max(signed_max);
            }
            None => {
                if settled_on_chain != Some(charged) {
                    return Err("with no voucher to show, the seller's count must be what the chain has settled".into());
                }
            }
        }
        if charged > self.deposit {
            return Err("the seller counts more than the channel holds".into());
        }
        self.confirmed = charged;
        Ok(())
    }

    /// The buyer added `amount` to the channel on chain.
    pub fn topped_up(&mut self, amount: u64) {
        self.deposit = self.deposit.saturating_add(amount);
    }
}

#[cfg(test)]
mod tests {
    use super::super::wire::tests::{key, offer, who};
    use super::*;

    const NOW: u64 = 1_800_000_000_000;

    /// A channel as the chain would hold it for `config`, with `deposit` in and `settled` claimed.
    fn on_chain(terms: &Terms, config: &Config, deposit: u64, settled: u64) -> Channel {
        Channel {
            status: ChannelStatus::Open,
            salt: config.seeds.salt,
            deposit,
            settled,
            payout_watermark: settled,
            closure_started_at: 0,
            payer_withdrawn_at: 0,
            grace_period: terms.withdraw_delay,
            distribution_hash: svm::whole_to(&terms.pay_to),
            payer: config.seeds.payer,
            payee: terms.fee_payer,
            authorized_signer: config.seeds.payer_authorizer,
            mint: config.seeds.mint,
            rent_payer: terms.fee_payer,
            open_slot: config.seeds.open_slot,
        }
    }
    /// Terms at `amount` a request, a buyer's channel with 100,000 in it, and a seller's book that has seen it.
    fn setup(amount: u64) -> (Terms, BuyerChannel, SellerBook, Config) {
        let terms = offer(amount).check().unwrap();
        let config = ChannelConfig::for_terms(&terms, &who(1), &who(2), 42, 341_000_000);
        let checked = config.check(&terms).unwrap();
        let buyer = BuyerChannel::new(&terms, config, 100_000).unwrap();
        let mut book = SellerBook::default();
        book.observe(&terms, &checked, &on_chain(&terms, &checked, 100_000, 0), NOW).unwrap();
        (terms, buyer, book, checked)
    }

    #[test]
    fn requests_are_paid_one_voucher_each_and_both_sides_agree() {
        let (terms, mut buyer, mut book, c) = setup(1_000);
        for n in 1..=5u64 {
            let voucher = buyer.pay(&key(2), terms.amount).unwrap();
            assert_eq!(voucher.max_claimable_amount, (n * 1_000).to_string());
            let held = book.reserve(&terms, &buyer.config, &voucher, NOW).unwrap();
            assert_eq!((held.max_claimable, held.amount), (n * 1_000, 1_000));
            let reply = book.commit(held);
            assert_eq!(reply.commitment_id.as_deref(), Some(format!("{}:{}", c.id, n * 1_000).as_str()), "the specification's commitment id");
            assert_eq!(reply.charged_amount, "1000");
            buyer.confirm(&voucher, terms.amount, &reply).unwrap();
            assert_eq!((buyer.confirmed(), buyer.remaining(), buyer.at_risk()), (n * 1_000, 100_000 - n * 1_000, 0));
        }
        // What the seller can take to the chain: the newest voucher, for the whole 5,000, and it verifies.
        let claim = book.claim(&c.id).unwrap();
        assert_eq!((claim.max_claimable, book.unclaimed()), (5_000, 5_000));
        assert!(svm::verify_voucher(&claim.signature, &who(2), &c.id, 5_000, 0), "the program will accept exactly this");
        let state = book.state(&c.id).unwrap();
        assert_eq!((state.balance.as_str(), state.total_claimed.as_str(), state.charged_cumulative_amount.as_deref()), ("100000", "0", Some("5000")));
        // Once the chain shows the claim, nothing more is owed until the next voucher.
        book.observe(&terms, &c, &on_chain(&terms, &c, 100_000, 5_000), NOW + 1).unwrap();
        assert_eq!((book.claim(&c.id), book.unclaimed()), (None, 0));
        // A price that changes between requests is just a different step.
        let dearer = offer(2_500).check().unwrap();
        let voucher = buyer.pay(&key(2), 2_500).unwrap();
        let held = book.reserve(&dearer, &buyer.config, &voucher, NOW + 2).unwrap();
        buyer.confirm(&voucher, 2_500, &book.commit(held)).unwrap();
        assert_eq!((buyer.confirmed(), book.claim(&c.id).unwrap().max_claimable), (7_500, 7_500));
    }

    #[test]
    fn a_failed_request_charges_nothing() {
        let (terms, mut buyer, mut book, c) = setup(1_000);
        let voucher = buyer.pay(&key(2), 1_000).unwrap();
        let held = book.reserve(&terms, &buyer.config, &voucher, NOW).unwrap();
        // While it runs, a second request on the channel waits its turn.
        assert_eq!(book.reserve(&terms, &buyer.config, &voucher, NOW).unwrap_err().code, code::DUPLICATE);
        book.release(held);
        buyer.failed();
        assert_eq!(book.state(&c.id).unwrap().charged_cumulative_amount.as_deref(), Some("0"));
        assert_eq!((book.claim(&c.id), book.voucher_state(&c.id), book.unclaimed()), (None, None, 0), "the unused voucher isn't kept");
        // The buyer knows what it signed could still be claimed by a dishonest seller.
        assert_eq!((buyer.confirmed(), buyer.at_risk()), (0, 1_000));
        // The retry signs the same total again, and now it counts.
        let again = buyer.pay(&key(2), 1_000).unwrap();
        assert_eq!(again.max_claimable_amount, "1000");
        let held = book.reserve(&terms, &buyer.config, &again, NOW).unwrap();
        buyer.confirm(&again, 1_000, &book.commit(held)).unwrap();
        assert_eq!((buyer.confirmed(), buyer.at_risk()), (1_000, 0));
    }

    #[test]
    fn the_seller_refuses_a_voucher_that_is_not_exactly_the_next_one() {
        let (terms, mut buyer, mut book, c) = setup(1_000);
        let first = buyer.pay(&key(2), 1_000).unwrap();
        let held = book.reserve(&terms, &buyer.config, &first, NOW).unwrap();
        let reply = book.commit(held);
        buyer.confirm(&first, 1_000, &reply).unwrap();
        let v = |total: u64| BatchVoucher { channel_id: c.id.to_string(), max_claimable_amount: total.to_string(), expires_at: 0, signature: svm::sign_voucher(&key(2), &c.id, total, 0) };
        // The same voucher again (a replay), a smaller one, one that skips ahead, one for less than the price.
        for total in [1_000u64, 500, 3_000, 1_999, 2_001] {
            assert_eq!(book.reserve(&terms, &buyer.config, &v(total), NOW).unwrap_err().code, code::CUMULATIVE_AMOUNT_MISMATCH, "{total}");
        }
        assert!(book.reserve(&terms, &buyer.config, &v(2_000), NOW).is_ok(), "exactly charged + price");
        // More than the channel holds, even when it is the right next step.
        let (big, mut rich, mut book2, c2) = setup(60_000);
        let one = rich.pay(&key(2), 60_000).unwrap();
        let held = book2.reserve(&big, &rich.config, &one, NOW).unwrap();
        rich.confirm(&one, 60_000, &book2.commit(held)).unwrap();
        let over = BatchVoucher { channel_id: c2.id.to_string(), max_claimable_amount: "120000".into(), expires_at: 0, signature: svm::sign_voucher(&key(2), &c2.id, 120_000, 0) };
        assert_eq!(book2.reserve(&big, &rich.config, &over, NOW).unwrap_err().code, code::CUMULATIVE_EXCEEDS_DEPOSIT);
        assert!(rich.pay(&key(2), 60_000).is_err(), "and the buyer won't sign past its deposit either");
        // A free request takes no voucher at all.
        let free = offer(0).check().unwrap();
        assert_eq!(book.reserve(&free, &buyer.config, &v(1_000), NOW).unwrap_err().code, code::INVALID_PAYLOAD);
        // A channel this book has never seen.
        let stranger = ChannelConfig::for_terms(&terms, &who(1), &who(2), 43, 341_000_000);
        let sid = stranger.check(&terms).unwrap().id;
        let sv = BatchVoucher { channel_id: sid.to_string(), max_claimable_amount: "1000".into(), expires_at: 0, signature: svm::sign_voucher(&key(2), &sid, 1_000, 0) };
        assert_eq!(book.reserve(&terms, &stranger, &sv, NOW).unwrap_err().code, code::CHANNEL_STATE);
    }

    #[test]
    fn the_chain_copy_must_be_fresh_and_the_channel_open() {
        let (terms, mut buyer, mut book, c) = setup(1_000);
        let voucher = buyer.pay(&key(2), 1_000).unwrap();
        assert!(!book.needs_fresh_read(&c.id, NOW + FRESH_FOR_MS));
        assert!(book.needs_fresh_read(&c.id, NOW + FRESH_FOR_MS + 1));
        assert!(book.needs_fresh_read(&who(9), NOW), "an unknown channel always does");
        assert_eq!(book.reserve(&terms, &buyer.config, &voucher, NOW + FRESH_FOR_MS + 1).unwrap_err().code, code::CHANNEL_STATE);
        // The buyer has asked to close: no more vouchers, with the code that tells the seller to seal.
        let mut closing = on_chain(&terms, &c, 100_000, 0);
        closing.status = ChannelStatus::Closing;
        closing.closure_started_at = 1_800_000_000;
        book.observe(&terms, &c, &closing, NOW).unwrap();
        assert_eq!(book.reserve(&terms, &buyer.config, &voucher, NOW).unwrap_err().code, code::CHANNEL_CLOSING);
        assert_eq!(book.state(&c.id).unwrap().withdraw_requested_at, 1_800_000_000);
        for status in [ChannelStatus::Sealed, ChannelStatus::Distributed] {
            let mut shut = on_chain(&terms, &c, 100_000, 0);
            shut.status = status;
            book.observe(&terms, &c, &shut, NOW).unwrap();
            assert_eq!(book.reserve(&terms, &buyer.config, &voucher, NOW).unwrap_err().code, code::CHANNEL_STATE);
        }
        // A top-up seen on chain raises what can be signed for.
        book.observe(&terms, &c, &on_chain(&terms, &c, 250_000, 0), NOW).unwrap();
        assert_eq!(book.state(&c.id).unwrap().balance, "250000");
    }

    #[test]
    fn a_channel_set_up_any_other_way_is_not_taken_into_the_book() {
        let terms = offer(1_000).check().unwrap();
        let c = ChannelConfig::for_terms(&terms, &who(1), &who(2), 42, 341_000_000).check(&terms).unwrap();
        let good = on_chain(&terms, &c, 100_000, 0);
        // The refusal code expected, and the change that earns it.
        type Case = (&'static str, Box<dyn Fn(&mut Channel)>);
        let cases: Vec<Case> = vec![
            // Someone else in the sponsor seat could seal the channel under the seller.
            (code::FEE_PAYER_MISMATCH, Box::new(|a| a.payee = who(30))),
            (code::FEE_PAYER_MISMATCH, Box::new(|a| a.rent_payer = who(30))),
            // Another voucher signer: the buyer's vouchers would not be claimable.
            (code::VOUCHER_SIGNATURE, Box::new(|a| a.authorized_signer = who(30))),
            (code::CHANNEL_STATE, Box::new(|a| a.payer = who(30))),
            (code::CHANNEL_STATE, Box::new(|a| a.mint = who(30))),
            (code::CHANNEL_STATE, Box::new(|a| a.salt = 43)),
            (code::CHANNEL_STATE, Box::new(|a| a.open_slot = 1)),
            // A short grace period would leave the seller no time to claim.
            (code::WITHDRAW_DELAY_MISMATCH, Box::new(|a| a.grace_period = 60)),
            // Payouts going anywhere but payTo, or only partly there.
            (code::CHANNEL_STATE, Box::new(|a| a.distribution_hash = svm::whole_to(&who(30)))),
            (code::CHANNEL_STATE, Box::new(|a| a.distribution_hash = svm::distribution_hash(&[(who(10), 5_000), (who(30), 5_000)]))),
            (code::CHANNEL_STATE, Box::new(|a| a.settled = 100_001)),
        ];
        for (i, (want, change)) in cases.iter().enumerate() {
            let mut account = good;
            change(&mut account);
            let mut book = SellerBook::default();
            assert_eq!(book.observe(&terms, &c, &account, NOW).unwrap_err().code, *want, "case {i}");
            assert!(book.state(&c.id).is_none(), "case {i}: nothing was added");
        }
        // A channel with claims already settled starts counted from there.
        let mut book = SellerBook::default();
        book.observe(&terms, &c, &on_chain(&terms, &c, 100_000, 4_000), NOW).unwrap();
        assert_eq!(book.state(&c.id).unwrap().charged_cumulative_amount.as_deref(), Some("4000"));
        assert_eq!(book.claim(&c.id), None);
    }

    #[test]
    fn a_buyer_that_lost_count_takes_the_sellers_figure_only_with_its_own_signature_on_it() {
        let (terms, mut buyer, mut book, c) = setup(1_000);
        for _ in 0..3 {
            let v = buyer.pay(&key(2), 1_000).unwrap();
            let held = book.reserve(&terms, &buyer.config, &v, NOW).unwrap();
            buyer.confirm(&v, 1_000, &book.commit(held)).unwrap();
        }
        // The buyer's app starts again knowing only the channel (as after a reinstall).
        let mut fresh = BuyerChannel::new(&terms, buyer.config.clone(), 100_000).unwrap();
        let stale = fresh.pay(&key(2), 1_000).unwrap();
        assert_eq!(book.reserve(&terms, &fresh.config, &stale, NOW).unwrap_err().code, code::CUMULATIVE_AMOUNT_MISMATCH);
        let (state, proof) = (book.state(&c.id).unwrap(), book.voucher_state(&c.id).unwrap());
        fresh.adopt(&state, Some(&proof), None).unwrap();
        assert_eq!(fresh.confirmed(), 3_000);
        let next = fresh.pay(&key(2), 1_000).unwrap();
        assert!(book.reserve(&terms, &fresh.config, &next, NOW).is_ok(), "back in step");

        // A seller that claims a higher count than any voucher shows: refused.
        let mut lost = BuyerChannel::new(&terms, buyer.config.clone(), 100_000).unwrap();
        let mut inflated = state.clone();
        inflated.charged_cumulative_amount = Some("9000".into());
        assert!(lost.adopt(&inflated, Some(&proof), None).unwrap_err().contains("the voucher it shows is for 3000"));
        // A "proof" signed by anyone else, or for another amount than it states: refused.
        let forged = VoucherState { signed_max_claimable: "9000".into(), expires_at: 0, signature: svm::sign_voucher(&key(11), &c.id, 9_000, 0) };
        assert!(lost.adopt(&inflated, Some(&forged), None).is_err());
        let relabelled = VoucherState { signed_max_claimable: "9000".into(), ..proof.clone() };
        assert!(lost.adopt(&inflated, Some(&relabelled), None).is_err());
        // No voucher to show: only the chain's own settled figure, as the buyer read it itself.
        assert!(lost.adopt(&state, None, None).is_err());
        assert!(lost.adopt(&state, None, Some(2_000)).is_err());
        assert!(lost.adopt(&state, None, Some(3_000)).is_ok());
        // State for another channel, or beyond the deposit.
        let mut other = state.clone();
        other.channel_id = who(9).to_string();
        assert!(lost.adopt(&other, Some(&proof), None).is_err());
        assert_eq!(lost.confirmed(), 3_000, "none of the refusals moved the count");
    }

    #[test]
    fn the_buyer_checks_what_the_seller_says_it_charged() {
        let (terms, mut buyer, mut book, _) = setup(1_000);
        let v = buyer.pay(&key(2), 1_000).unwrap();
        let held = book.reserve(&terms, &buyer.config, &v, NOW).unwrap();
        let honest = book.commit(held);
        // A reply that says more was charged, or reports another total: not confirmed.
        let mut more = honest.clone();
        more.charged_amount = "1500".into();
        assert!(buyer.confirm(&v, 1_000, &more).is_err());
        let mut other_total = honest.clone();
        other_total.channel_state.as_mut().unwrap().charged_cumulative_amount = Some("1500".into());
        assert!(buyer.confirm(&v, 1_000, &other_total).is_err());
        assert_eq!(buyer.confirmed(), 0);
        buyer.confirm(&v, 1_000, &honest).unwrap();
        // Confirming the same voucher twice, or one never sent, does nothing.
        assert!(buyer.confirm(&v, 1_000, &honest).is_err());
        assert_eq!(buyer.confirmed(), 1_000);
        // Only the channel's voucher key signs; the wallet key doesn't.
        assert!(buyer.pay(&key(1), 1_000).is_err());
        assert!(buyer.pay(&key(2), 0).is_err());
        // A top-up makes room.
        assert!(buyer.pay(&key(2), 99_001).is_err());
        buyer.topped_up(1);
        assert!(buyer.pay(&key(2), 99_001).is_ok());
    }

    fn sig(total: u64, channel: &Address, signer: u8) -> [u8; 64] {
        bs58::decode(svm::sign_voucher(&key(signer), channel, total, 0)).into_vec().unwrap().try_into().unwrap()
    }

    #[test]
    fn answers_are_paid_after_the_fact_for_what_each_cost() {
        let (_, _, mut book, c) = setup(1_000);
        let mut total = 0;
        for cost in [351u64, 1, 2_800] {
            total += cost;
            let paid = book.check_paid(&c.id, cost, total, &sig(total, &c.id, 2), NOW).unwrap();
            assert_eq!(book.claim(&c.id).map(|x| x.max_claimable), (total > cost).then_some(total - cost), "checking counts nothing");
            let reply = book.count_paid(paid);
            assert_eq!((reply.charged_amount, reply.commitment_id), (cost.to_string(), Some(format!("{}:{total}", c.id))));
        }
        let claim = book.claim(&c.id).unwrap();
        assert_eq!(claim.max_claimable, 3_152);
        assert!(svm::verify_voucher(&claim.signature, &who(2), &c.id, 3_152, 0), "the program will accept exactly this");
        // Counting an older one again never lowers the count.
        let old = Paid { channel: c.id, max_claimable: 351, amount: 351, signature: svm::sign_voucher(&key(2), &c.id, 351, 0) };
        let _ = book.count_paid(old);
        assert_eq!(book.claim(&c.id).unwrap().max_claimable, 3_152);
    }

    /// Fix round 3: vouchers after the fact are cumulative. Any voucher above the one held pays (it
    /// may cover an earlier answer whose receipt was lost); one at or below it is the buyer behind.
    #[test]
    fn a_voucher_after_the_fact_must_raise_the_total_within_the_deposit_and_be_the_buyers() {
        let (terms, buyer, mut book, c) = setup(1_000);
        let paid = book.check_paid(&c.id, 500, 500, &sig(500, &c.id, 2), NOW).unwrap();
        let _ = book.count_paid(paid);
        // A replay, one below what is held, more than the deposit.
        for (amount, total) in [(500u64, 500u64), (400, 400), (99_501, 100_001)] {
            let code = book.check_paid(&c.id, amount, total, &sig(total, &c.id, 2), NOW).unwrap_err().code;
            assert!(code == code::CUMULATIVE_AMOUNT_MISMATCH || code == code::CUMULATIVE_EXCEEDS_DEPOSIT, "{amount} {total}: {code}");
        }
        assert_eq!(book.check_paid(&c.id, 99_501, 100_001, &sig(100_001, &c.id, 2), NOW).unwrap_err().code, code::CUMULATIVE_EXCEEDS_DEPOSIT);
        assert_eq!(book.check_paid(&c.id, 0, 600, &sig(600, &c.id, 2), NOW).unwrap_err().code, code::INVALID_PAYLOAD);
        // Above what is held, whatever this answer cost: it covers earlier ones too.
        assert!(book.check_paid(&c.id, 100, 800, &sig(800, &c.id, 2), NOW).is_ok());
        // On its own, for no answer: the same checks.
        assert_eq!(book.check_voucher(&c.id, 800, &sig(800, &c.id, 2), NOW).unwrap().amount, 300);
        assert_eq!(book.check_voucher(&c.id, 500, &sig(500, &c.id, 2), NOW).unwrap_err().code, code::CUMULATIVE_AMOUNT_MISMATCH);
        // Signed by another key, or over another total.
        assert_eq!(book.check_paid(&c.id, 100, 600, &sig(600, &c.id, 1), NOW).unwrap_err().code, code::VOUCHER_SIGNATURE);
        assert_eq!(book.check_paid(&c.id, 100, 600, &sig(700, &c.id, 2), NOW).unwrap_err().code, code::VOUCHER_SIGNATURE);
        assert!(book.check_paid(&c.id, 100, 600, &sig(600, &c.id, 2), NOW).is_ok());
        // A stale copy of the chain, a channel never seen.
        assert_eq!(book.check_paid(&c.id, 100, 600, &sig(600, &c.id, 2), NOW + FRESH_FOR_MS + 1).unwrap_err().code, code::CHANNEL_STATE);
        let other = ChannelConfig::for_terms(&terms, &who(1), &who(2), 43, 341_000_000).check(&terms).unwrap().id;
        assert_eq!(book.check_paid(&other, 100, 100, &sig(100, &other, 2), NOW).unwrap_err().code, code::CHANNEL_STATE);
        // A pre-paid request running on the same channel.
        let voucher = BatchVoucher { channel_id: c.id.to_string(), max_claimable_amount: "1500".into(), expires_at: 0, signature: svm::sign_voucher(&key(2), &c.id, 1_500, 0) };
        let held = book.reserve(&terms, &buyer.config, &voucher, NOW).unwrap();
        assert_eq!(book.check_paid(&c.id, 100, 600, &sig(600, &c.id, 2), NOW).unwrap_err().code, code::DUPLICATE);
        book.release(held);
        // The buyer asked to close: answers already given are still paid. Sealed: nothing more.
        let mut closing = on_chain(&terms, &c, 100_000, 0);
        closing.status = ChannelStatus::Closing;
        book.observe(&terms, &c, &closing, NOW).unwrap();
        assert!(book.check_paid(&c.id, 100, 600, &sig(600, &c.id, 2), NOW).is_ok());
        closing.status = ChannelStatus::Sealed;
        book.observe(&terms, &c, &closing, NOW).unwrap();
        assert_eq!(book.check_paid(&c.id, 100, 600, &sig(600, &c.id, 2), NOW).unwrap_err().code, code::CHANNEL_STATE);
    }

    /// Fix round 3 (F3 b): a buyer signs each answer on top of everything it accepted, so an answer
    /// whose receipt was lost is paid by the next voucher; it never signs a base above its own
    /// newest voucher, and it resends that voucher until the seller acknowledges it.
    #[test]
    fn a_buyer_pays_on_top_of_every_answer_it_accepted_and_resends_until_acknowledged() {
        let (_, mut buyer, _, _) = setup(1_000);
        let k = key(2);
        let sign = |m: &[u8]| -> Result<[u8; 64], String> { Ok(ed25519_dalek::Signer::sign(&k, m).to_bytes()) };
        let first = buyer.pay_after(&sign, 0, 300).unwrap();
        assert_eq!(first.max_claimable_amount, "300");
        // Its receipt is lost: the next answer's voucher covers both.
        let second = buyer.pay_after(&sign, buyer.counts().1, 200).unwrap();
        assert_eq!(second.max_claimable_amount, "500");
        assert_eq!(buyer.unacknowledged(&sign).unwrap().unwrap().max_claimable_amount, "500", "sent again until acknowledged");
        assert!(buyer.pay_after(&sign, 600, 1).is_err(), "never on a base it didn't sign");
        assert!(buyer.pay_after(&sign, 500, 99_600).is_err(), "within the deposit");
        assert!(buyer.confirm_paid(501).is_err(), "never past what it signed");
        buyer.confirm_paid(500).unwrap();
        buyer.confirm_paid(300).unwrap();
        assert_eq!(buyer.counts(), (500, 500), "an older confirmation changes nothing");
        assert_eq!(buyer.unacknowledged(&sign).unwrap(), None);
    }
}
