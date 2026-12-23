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

use super::ledger::{Paid, SellerBook};
use super::program::{self, Setup};
use super::rpc::{Post, Rpc};
use super::svm::{self, Address, ChannelStatus};
use super::tx::{Instruction, Message, Transaction};
use super::wallet::Wallet;
use super::wire::{code, parse_amount, ChannelConfig, ChannelState, Config, Extra, Payload, PaymentPayload, Refusal, Requirements, ResponseExtra, SettlementResponse, Terms, VoucherState, SCHEME};

/// A channel a seller knows: its id, its chain status as last read (status, deposit, settled), and
/// what the seller has counted.
pub type KnownChannel = (Address, Option<(ChannelStatus, u64, u64)>, u64);

/// How long a transaction this seller sends is waited for.
const CONFIRM_WAIT: std::time::Duration = std::time::Duration::from_secs(40);
/// The state file's format.
const STATE_VERSION: u32 = 1;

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
}

#[derive(Serialize, Deserialize)]
struct SavedState {
    version: u32,
    channels: Vec<SavedChannel>,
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
    /// The channel's rent came back.
    Reclaimed { channel: Address },
    /// The channel is gone from the chain, and from the book.
    Forgotten { channel: Address },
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
        .filter_map(|c| {
            let config = c.channel_config.check(&c.requirements.check().ok()?).ok()?;
            Some(SavedView { channel: config.id.to_string(), payer: config.seeds.payer.to_string(), voucher_signer: config.seeds.payer_authorizer.to_string(), charged: parse_amount(&c.charged).unwrap_or(0) })
        })
        .collect())
}

/// The book and what goes with it: everything a [`Seller`] changes.
struct Desk {
    book: SellerBook,
    channels: HashMap<Address, Entry>,
    state: Option<PathBuf>,
    /// Token accounts known to exist (the treasury's and payTo's, for each mint), so pay-outs work.
    accounts_ready: HashSet<Address>,
}

impl Desk {
    fn charged(&self, channel: &Address) -> u64 {
        self.book.saved().into_iter().find(|(id, _, _)| id == channel).map_or(0, |c| c.1)
    }

    fn save(&self) -> Result<(), String> {
        let Some(path) = &self.state else { return Ok(()) };
        let channels = self
            .book
            .saved()
            .into_iter()
            .filter_map(|(id, charged, signature)| {
                let e = self.channels.get(&id)?;
                Some(SavedChannel { requirements: e.requirements.clone(), channel_config: e.channel_config.clone(), charged: charged.to_string(), signature })
            })
            .collect();
        let text = serde_json::to_string_pretty(&SavedState { version: STATE_VERSION, channels }).expect("serializable");
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, path)).map_err(|e| format!("can't save {}: {e}", path.display()))
    }

    fn load(&mut self) -> Result<(), String> {
        let Some(path) = &self.state else { return Ok(()) };
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(format!("can't read {}: {e}", path.display())),
        };
        let saved: SavedState = serde_json::from_str(&text).map_err(|e| format!("{} isn't a payment-channel state file: {e}", path.display()))?;
        if saved.version != STATE_VERSION {
            return Err(format!("{} is of a version this build doesn't read ({})", path.display(), saved.version));
        }
        for c in saved.channels {
            let Ok(terms) = c.requirements.check() else { continue };
            let Ok(config) = c.channel_config.check(&terms) else { continue };
            self.book.restore(&config, parse_amount(&c.charged).unwrap_or(0), c.signature);
            self.channels.insert(config.id, Entry { requirements: c.requirements, terms, channel_config: c.channel_config, config });
        }
        Ok(())
    }
}

/// The seller's payment-channel desk, shared by the provider's threads.
pub struct Seller<P: Post> {
    offer: Offer,
    requirements: Requirements,
    terms: Terms,
    wallet: Wallet,
    rpc: Rpc<P>,
    desk: Mutex<Desk>,
    /// One claim round at a time.
    round: Mutex<()>,
}

fn fail(code: &'static str, detail: impl Into<String>, network: &str) -> SettlementResponse {
    let r = Refusal::new(code, detail);
    SettlementResponse { success: false, error_reason: Some(r.to_string()), payer: None, transaction: String::new(), network: network.into(), amount: None, extra: None }
}

impl<P: Post> Seller<P> {
    /// A seller desk for `offer`, paid through `wallet`, reading and writing the chain through
    /// `rpc`, saving what it counts to `state` (and taking back what is there).
    pub fn new(offer: Offer, wallet: Wallet, rpc: Rpc<P>, state: Option<PathBuf>) -> Result<Seller<P>, String> {
        let requirements = offer.requirements(&wallet.address());
        let terms = requirements.check().map_err(|r| r.to_string())?;
        let mut desk = Desk { book: SellerBook::default(), channels: HashMap::new(), state, accounts_ready: HashSet::new() };
        desk.load()?;
        Ok(Seller { offer, requirements, terms, wallet, rpc, desk: Mutex::new(desk), round: Mutex::new(()) })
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

    /// The program's treasury owner on this offer's network.
    fn treasury_owner(network: &str) -> Address {
        let owner = if network == svm::NETWORK_DEVNET { program::TREASURY_OWNER_DEVNET } else { program::TREASURY_OWNER_MAINNET };
        Address::parse(owner).expect("a constant address")
    }

    /// A buyer's request to open or top up a channel (an x402 `deposit` payload carrying its
    /// signed transaction): checked to be exactly the canonical setup for this seller's offer,
    /// dry-run, co-signed by this seller's wallet (which pays its fee and, for an open, the rent),
    /// sent, and read back from the chain. Answered with the specification's settlement response.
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
        let opening = !self.desk().channels.contains_key(&config.id);
        if opening && amount < self.offer.min_deposit {
            return fail(code::INVALID_PAYLOAD, format!("a channel opens with at least {}", self.offer.min_deposit), &network);
        }
        // From here to the commit, the chain is called with the book unlocked.
        let slot = match self.rpc.slot() {
            Ok(s) => s,
            Err(e) => return fail(code::SETTLEMENT_SIMULATION, format!("the chain can't be read: {e}"), &network),
        };
        let checked = match program::check_setup(&deposit.transaction, &self.terms, &config, amount, None, slot) {
            Ok(c) => c,
            Err(r) => return fail(r.code, r.detail, &network),
        };
        if matches!(checked.setup, Setup::Open { .. }) != opening {
            return fail(code::SETUP_TRANSACTION, if opening { "this channel isn't open yet: open it first" } else { "this channel is open already: top it up" }, &network);
        }
        match self.rpc.simulate(&checked.transaction) {
            Ok(sim) if sim.error.is_none() => {}
            Ok(sim) => return fail(code::SETTLEMENT_SIMULATION, format!("the chain would refuse it: {} [{}]", sim.error.unwrap_or_default(), sim.logs.iter().rev().take(3).rev().cloned().collect::<Vec<_>>().join(" | ")), &network),
            Err(e) => return fail(code::SETTLEMENT_SIMULATION, e, &network),
        }
        let mut tx = checked.transaction;
        if let Err(e) = tx.sign(self.wallet.key()) {
            return fail(code::SETUP_TRANSACTION, e, &network);
        }
        let id = match self.rpc.send(&tx).and_then(|id| self.rpc.confirm(&id, CONFIRM_WAIT).map(|()| id)) {
            Ok(id) => id,
            Err(e) => return fail(code::SETTLEMENT_SIMULATION, format!("sending it failed: {e}"), &network),
        };
        let account = match self.rpc.channel(&config.id) {
            Ok(Some(a)) => a,
            Ok(None) => return fail(code::CHANNEL_STATE, format!("sent ({id}), but the channel isn't on chain"), &network),
            Err(e) => return fail(code::CHANNEL_STATE, format!("sent ({id}), but the channel can't be read: {e}"), &network),
        };
        let mut desk = self.desk();
        if let Err(r) = desk.book.observe(&self.terms, &config, &account, now_ms) {
            return fail(r.code, r.detail, &network);
        }
        desk.channels.entry(config.id).or_insert_with(|| Entry { requirements: self.requirements.clone(), terms: self.terms.clone(), channel_config: channel_config.clone(), config });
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
        desk.save()
    }

    /// Read a channel from the chain again, into the book. A channel gone from the chain is
    /// forgotten. Returns the account, None when gone.
    pub fn refresh(&self, channel: &Address, now_ms: u64) -> Result<Option<svm::Channel>, String> {
        let entry = self.desk().channels.get(channel).ok_or("this seller doesn't know that channel")?.clone();
        let read = self.rpc.channel(channel)?;
        let mut desk = self.desk();
        match read {
            Some(account) => {
                desk.book.observe(&entry.terms, &entry.config, &account, now_ms).map_err(|r| r.to_string())?;
                Ok(Some(account))
            }
            None => {
                desk.book.forget(channel);
                desk.channels.remove(channel);
                desk.save()?;
                Ok(None)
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
            desk.channels.contains_key(channel) && desk.book.needs_fresh_read(channel, now_ms)
        };
        if stale {
            self.refresh(channel, now_ms).map_err(plain)?;
        }
        let desk = self.desk();
        desk.book.check_paid(channel, amount, total, signature, now_ms).map_err(|r| {
            let behind = (r.code == code::CUMULATIVE_AMOUNT_MISMATCH && total.saturating_sub(amount) < desk.charged(channel))
                .then(|| Some((desk.book.state(channel)?, desk.book.voucher_state(channel)?)))
                .flatten();
            PaidRefusal { reason: r.to_string(), behind }
        })
    }

    /// Count a checked voucher and save. An error only when saving failed (the count stands).
    pub fn count_paid(&self, paid: Paid) -> Result<ResponseExtra, String> {
        let mut desk = self.desk();
        let reply = desk.book.count_paid(paid);
        desk.save().map(|()| reply)
    }

    /// The voucher key (the buyer's) of a channel this seller knows.
    pub fn voucher_signer(&self, channel: &Address) -> Option<Address> {
        self.desk().channels.get(channel).map(|e| e.config.seeds.payer_authorizer)
    }

    /// Whether the buyer whose voucher key is `buyer` can pay `needed` more from a channel with
    /// this seller: one that is open, with at least that much left beyond what it has been
    /// charged. Reads the channel from the chain when this seller's copy is over a minute old.
    /// Returns the channel, or why not.
    pub fn can_pay(&self, buyer: &Address, needed: u64, now_ms: u64) -> Result<Address, String> {
        let mine: Vec<(Address, bool)> = {
            let desk = self.desk();
            desk.channels.iter().filter(|(_, e)| e.config.seeds.payer_authorizer == *buyer).map(|(id, _)| (*id, desk.book.needs_fresh_read(id, now_ms))).collect()
        };
        if mine.is_empty() {
            return Err("open a payment channel with this provider to be served its priced models".into());
        }
        let mut best = 0;
        for (id, stale) in mine {
            if stale {
                self.refresh(&id, now_ms)?;
            }
            let desk = self.desk();
            if let Some((ChannelStatus::Open, deposit, _)) = desk.book.seen(&id) {
                let left = deposit.saturating_sub(desk.charged(&id));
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

    /// Send `ixs` paid by this seller's wallet and wait for them (no lock held).
    fn send(&self, ixs: &[Instruction]) -> Result<String, String> {
        let message = Message::compile(&self.wallet.address(), ixs, self.rpc.latest_blockhash()?)?;
        let mut tx = Transaction::unsigned(message);
        tx.sign(self.wallet.key())?;
        let id = self.rpc.send(&tx)?;
        self.rpc.confirm(&id, CONFIRM_WAIT)?;
        Ok(id)
    }

    /// The token accounts a pay-out of `entry`'s channel needs: the treasury's (the program
    /// refuses every pay-out without it) and payTo's (without it, the program would send this
    /// seller's money to the treasury).
    fn payout_accounts(entry: &Entry) -> [(Address, Address); 2] {
        let owners = [Self::treasury_owner(&entry.terms.network), entry.terms.pay_to];
        owners.map(|owner| (owner, svm::associated_token_account(&owner, &entry.terms.asset, &entry.terms.token_program)))
    }

    /// The instructions making those of [`Self::payout_accounts`] that don't exist yet.
    fn missing_accounts(&self, entry: &Entry) -> Result<Vec<Instruction>, String> {
        let mut ixs = Vec::new();
        for (owner, ata) in Self::payout_accounts(entry) {
            if self.desk().accounts_ready.contains(&ata) {
                continue;
            }
            if self.rpc.account(&ata)?.is_some() {
                self.desk().accounts_ready.insert(ata);
            } else {
                ixs.push(program::create_token_account(&self.wallet.address(), &owner, &entry.terms.asset, &entry.terms.token_program));
            }
        }
        Ok(ixs)
    }

    /// Send a pay-out (with `before` it), making the token accounts it needs first.
    fn pay_out(&self, entry: &Entry, before: Vec<Instruction>) -> Result<String, String> {
        let mut ixs = self.missing_accounts(entry)?;
        ixs.extend(before);
        ixs.push(program::distribute(&entry.config.seeds, &entry.terms.pay_to, &entry.terms.token_program, &Self::treasury_owner(&entry.terms.network)));
        let id = self.send(&ixs)?;
        let mut desk = self.desk();
        for (_, ata) in Self::payout_accounts(entry) {
            desk.accounts_ready.insert(ata);
        }
        Ok(id)
    }

    /// One round of looking after every channel: claim and pay out what is owed (once it is
    /// `claim_at` or more), close a channel its buyer asked to close (claiming first: after the
    /// grace period the buyer could take it all back), pay out a sealed one, take back the rent of
    /// a finished one, and forget one gone from the chain. Returns what it did.
    pub fn look_after(&self, now_ms: u64) -> Vec<Action> {
        let _round = self.round.lock().unwrap_or_else(|e| e.into_inner());
        let mut done = Vec::new();
        let slot = self.rpc.slot().ok();
        let ids: Vec<Address> = self.desk().channels.keys().copied().collect();
        for id in ids {
            match self.look_after_one(&id, slot, now_ms) {
                Ok(Some(action)) => done.push(action),
                Ok(None) => {}
                Err(error) => done.push(Action::Failed { channel: id, error }),
            }
        }
        done
    }

    fn look_after_one(&self, id: &Address, slot: Option<u64>, now_ms: u64) -> Result<Option<Action>, String> {
        let Some(account) = self.refresh(id, now_ms)? else { return Ok(Some(Action::Forgotten { channel: *id })) };
        let settled = account.settled;
        let (entry, voucher) = {
            let desk = self.desk();
            (desk.channels.get(id).cloned().ok_or("the channel left the book")?, desk.book.claim(id))
        };
        let me = self.wallet.address();
        let signer = entry.config.seeds.payer_authorizer;
        match account.status {
            ChannelStatus::Open => {
                let owed = voucher.as_ref().map_or(0, |c| c.max_claimable.saturating_sub(settled));
                if owed > 0 && owed >= self.offer.claim_at {
                    let c = voucher.expect("owed means a voucher");
                    self.pay_out(&entry, program::settle(id, &signer, c.max_claimable, &c.signature)?)?;
                    self.refresh(id, now_ms)?;
                    return Ok(Some(Action::Claimed { channel: *id, settled: c.max_claimable }));
                }
                if account.settled > account.payout_watermark {
                    self.pay_out(&entry, Vec::new())?;
                    return Ok(Some(Action::PaidOut { channel: *id }));
                }
                Ok(None)
            }
            ChannelStatus::Closing => {
                let last = voucher.filter(|c| c.max_claimable > settled);
                let final_total = last.as_ref().map_or(settled, |c| c.max_claimable);
                self.pay_out(&entry, program::settle_and_seal(&me, id, last.as_ref().map(|c| (&signer, c.max_claimable, c.signature.as_str())))?)?;
                self.refresh(id, now_ms)?;
                Ok(Some(Action::Closed { channel: *id, settled: final_total }))
            }
            ChannelStatus::Sealed => {
                self.pay_out(&entry, Vec::new())?;
                self.refresh(id, now_ms)?;
                Ok(Some(Action::PaidOut { channel: *id }))
            }
            ChannelStatus::Distributed => {
                if slot.is_some_and(|s| s > account.open_slot + svm::OPEN_SLOT_WINDOW) {
                    self.send(&[program::reclaim(id, &me)])?;
                    self.refresh(id, now_ms)?;
                    return Ok(Some(Action::Reclaimed { channel: *id }));
                }
                Ok(None)
            }
        }
    }

    /// The buyer of a channel asks to close it now (x402 `refund`): this seller claims the newest
    /// voucher, seals, pays out and refunds the rest, in one transaction; no grace period. Only the
    /// channel's own voucher key may ask (`asker`, authenticated by the caller).
    pub fn refund(&self, channel: &Address, asker: &Address, now_ms: u64) -> SettlementResponse {
        let network = self.requirements.network.clone();
        match self.voucher_signer(channel) {
            None => return fail(code::CHANNEL_STATE, "this seller doesn't know that channel", &network),
            Some(signer) if signer != *asker => return fail(code::VOUCHER_SIGNATURE, "only the channel's buyer can close it", &network),
            Some(_) => {}
        }
        let settled = match self.refresh(channel, now_ms) {
            Ok(Some(a)) if matches!(a.status, ChannelStatus::Open | ChannelStatus::Closing) => a.settled,
            Ok(_) => return fail(code::CLOSE_STATE, "the channel is closed already", &network),
            Err(e) => return fail(code::CHANNEL_STATE, e, &network),
        };
        let (entry, last) = {
            let desk = self.desk();
            (desk.channels.get(channel).cloned().expect("known"), desk.book.claim(channel).filter(|c| c.max_claimable > settled))
        };
        let me = self.wallet.address();
        let signer = entry.config.seeds.payer_authorizer;
        let result = program::settle_and_seal(&me, channel, last.as_ref().map(|c| (&signer, c.max_claimable, c.signature.as_str()))).and_then(|ixs| self.pay_out(&entry, ixs));
        match result {
            Ok(id) => {
                let _ = self.refresh(channel, now_ms);
                let charged = last.map_or(settled, |c| c.max_claimable);
                SettlementResponse { success: true, error_reason: None, payer: Some(entry.config.seeds.payer.to_string()), transaction: id, network, amount: Some(charged.to_string()), extra: None }
            }
            Err(e) => fail(code::SETTLEMENT_SIMULATION, e, &network),
        }
    }
}
