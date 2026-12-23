//! The buyer's side of payment channels on its node: a channel per seller it pays, opened (and
//! topped up) by a deposit from its wallet that the seller co-signs and sends, then paid after
//! each answer by a voucher for exactly what that answer cost, which travels in the answer's
//! co-signed receipt. What it has signed and had confirmed is saved to a file after every change.
//!
//! The vouchers are signed by the node's identity key (the channel's voucher key), through a
//! signing function, so that key never leaves the network layer; the wallet key only signs the
//! deposits and, when the buyer leaves on its own, the close.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::ledger::BuyerChannel;
use super::program::{self, Setup};
use super::rpc::{Post, Rpc};
use super::svm::{self, Address, ChannelStatus};
use super::tx::{Message, Transaction};
use super::wallet::Wallet;
use super::wire::{parse_amount, ChannelConfig, Deposit, Payload, PaymentPayload, Requirements, SettlementResponse, Terms, X402_VERSION};

const STATE_VERSION: u32 = 1;
const CONFIRM_WAIT: std::time::Duration = std::time::Duration::from_secs(40);

/// Signs a voucher message with the channel's voucher key (the node's identity).
pub type VoucherSigner<'a> = &'a dyn Fn(&[u8]) -> Result<[u8; 64], String>;

struct Open {
    requirements: Requirements,
    terms: Terms,
    channel: BuyerChannel,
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
}

#[derive(Serialize, Deserialize)]
struct SavedState {
    version: u32,
    channels: Vec<SavedChannel>,
}

/// A deposit the buyer has built and signed, for the seller to co-sign and send.
pub struct PendingDeposit {
    pub seller: String,
    pub payload: PaymentPayload,
    amount: u64,
    opening: Option<(Requirements, Terms, ChannelConfig)>,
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
}

/// The buyer's payment-channel desk.
pub struct Buyer<P: Post> {
    wallet: Wallet,
    /// The network and token this buyer pays in: an offer for any other is refused.
    network: String,
    asset: Address,
    voucher_signer: Address,
    rpc: Rpc<P>,
    /// Seller (its libp2p id) → its channel.
    channels: BTreeMap<String, Open>,
    state: Option<PathBuf>,
}

impl<P: Post> Buyer<P> {
    /// A buyer desk paying from `wallet`, its vouchers signed by `voucher_signer`'s key (the node
    /// identity), reading the chain through `rpc`, saving to `state` (and taking back what is there).
    /// It pays only in `asset` on `network` (the network its RPC endpoint is on).
    pub fn new(wallet: Wallet, voucher_signer: Address, rpc: Rpc<P>, state: Option<PathBuf>, network: String, asset: Address) -> Result<Buyer<P>, String> {
        let mut buyer = Buyer { wallet, network, asset, voucher_signer, rpc, channels: BTreeMap::new(), state };
        buyer.load()?;
        Ok(buyer)
    }

    pub fn wallet(&self) -> Address {
        self.wallet.address()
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
            let n = |t: &str| parse_amount(t).unwrap_or(0);
            if let Ok(channel) = BuyerChannel::restore(&terms, c.channel_config, n(&c.deposit), n(&c.confirmed), n(&c.signed)) {
                self.channels.insert(c.seller, Open { requirements: c.requirements, terms, channel });
            }
        }
        Ok(())
    }

    fn save(&self) -> Result<(), String> {
        let Some(path) = &self.state else { return Ok(()) };
        let channels = self
            .channels
            .iter()
            .map(|(seller, o)| {
                let (confirmed, signed) = o.channel.counts();
                SavedChannel {
                    seller: seller.clone(),
                    requirements: o.requirements.clone(),
                    channel_config: o.channel.config.clone(),
                    deposit: o.channel.deposit.to_string(),
                    confirmed: confirmed.to_string(),
                    signed: signed.to_string(),
                }
            })
            .collect();
        let text = serde_json::to_string_pretty(&SavedState { version: STATE_VERSION, channels }).expect("serializable");
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, path)).map_err(|e| format!("can't save {}: {e}", path.display()))
    }

    /// The channel with `seller`, if there is one.
    pub fn view(&self, seller: &str) -> Option<ChannelView> {
        let o = self.channels.get(seller)?;
        Some(ChannelView {
            seller: seller.into(),
            channel: o.channel.id.to_string(),
            deposit: o.channel.deposit,
            spent: o.channel.confirmed(),
            remaining: o.channel.remaining(),
            at_risk: o.channel.at_risk(),
            claimed: None,
        })
    }

    pub fn views(&self) -> Vec<ChannelView> {
        self.channels.keys().filter_map(|s| self.view(s)).collect()
    }

    /// [`Self::views`], each with what its seller has claimed on chain so far, read now (`None` for
    /// a channel that couldn't be read). One chain read per channel.
    pub fn views_with_claims(&self) -> Vec<ChannelView> {
        self.channels
            .iter()
            .filter_map(|(seller, o)| {
                let mut v = self.view(seller)?;
                v.claimed = self.rpc.channel(&o.channel.id).ok().flatten().map(|c| c.settled);
                Some(v)
            })
            .collect()
    }

    /// Whether this buyer pays `seller` under `requirements` from a channel (its channel was opened
    /// under that offer).
    pub fn pays(&self, seller: &str, requirements: &Requirements) -> bool {
        self.channels.get(seller).is_some_and(|o| o.requirements == *requirements)
    }

    /// Build and sign a deposit into a channel with `seller` under its offer `requirements`: an
    /// open with `amount` in it when there is no channel yet, else a top-up of `amount`. Checked
    /// first: the offer is one this build takes (buyer-signed vouchers), the amount is at least the
    /// seller's minimum for an open, and the wallet holds it.
    pub fn deposit(&self, seller: &str, requirements: &Requirements, amount: u64) -> Result<PendingDeposit, String> {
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
        let balance = self.rpc.token_account(&svm::associated_token_account(&self.wallet.address(), &terms.asset, &terms.token_program))?.map_or(0, |t| t.2);
        if balance < amount {
            return Err(format!("the wallet holds {balance} of that token; the deposit is {amount}"));
        }
        let nonce = hex::encode(rand::random::<[u8; 16]>());
        let blockhash = self.rpc.latest_blockhash()?;
        let (config, setup, opening) = match self.channels.get(seller) {
            Some(o) if o.requirements == *requirements => (o.channel.config.clone(), Setup::TopUp { amount }, None),
            Some(_) => return Err("the channel with that seller was opened under another offer: close it first".into()),
            None => {
                if terms.min_deposit.is_some_and(|m| amount < m) {
                    return Err(format!("that seller opens channels with at least {}", terms.min_deposit.unwrap_or(0)));
                }
                let config = ChannelConfig::for_terms(&terms, &self.wallet.address(), &self.voucher_signer, rand::random(), self.rpc.slot()?);
                (config.clone(), Setup::Open { deposit: amount }, Some((requirements.clone(), terms.clone(), config)))
            }
        };
        let checked = config.check(&terms).map_err(|r| r.to_string())?;
        let mut tx = Transaction::unsigned(program::setup_message(&terms, &checked, setup, &nonce, blockhash)?);
        tx.sign(self.wallet.key())?;
        let payload = PaymentPayload {
            x402_version: X402_VERSION,
            accepted: requirements.clone(),
            payload: Payload::Deposit { channel_config: config, voucher: None, authorization: None, deposit: Deposit { amount: amount.to_string(), transaction: tx.to_base64() } },
        };
        Ok(PendingDeposit { seller: seller.into(), payload, amount, opening })
    }

    /// The seller's answer to a deposit. On success the chain is read to confirm it: the channel
    /// holds what this buyer thinks, and is open.
    pub fn deposited(&mut self, pending: PendingDeposit, answer: &SettlementResponse) -> Result<ChannelView, String> {
        if !answer.success {
            return Err(answer.error_reason.clone().unwrap_or_else(|| "the seller refused the deposit".into()));
        }
        let seller = pending.seller.clone();
        let expected = match &pending.opening {
            Some(_) => pending.amount,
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
        match pending.opening {
            Some((requirements, terms, config)) => {
                let channel = BuyerChannel::new(&terms, config, pending.amount).map_err(|r| r.to_string())?;
                self.channels.insert(seller.clone(), Open { requirements, terms, channel });
            }
            None => self.channels.get_mut(&seller).expect("checked above").channel.topped_up(pending.amount),
        }
        self.save()?;
        Ok(self.view(&seller).expect("just added"))
    }

    /// Pay for an answer from `seller` that cost `charge`: sign the voucher for the channel's
    /// confirmed total plus it. Returns (the channel, the new total, the voucher's signature).
    /// Refused when there is no channel or it doesn't hold enough.
    pub fn pay(&mut self, seller: &str, charge: u64, sign: VoucherSigner<'_>) -> Result<([u8; 32], u64, [u8; 64]), String> {
        let o = self.channels.get_mut(seller).ok_or("no channel with that seller")?;
        let voucher = o.channel.pay_with(sign, charge)?;
        let total = parse_amount(&voucher.max_claimable_amount).ok_or("a voucher without an amount")?;
        let signature: [u8; 64] = bs58::decode(&voucher.signature).into_vec().ok().and_then(|v| v.try_into().ok()).ok_or("a voucher signature of the wrong size")?;
        let id = o.channel.id.0;
        self.save()?;
        Ok((id, total, signature))
    }

    /// The seller co-signed the receipt carrying the voucher for `total` (an answer that cost
    /// `charge`): it is confirmed.
    pub fn paid(&mut self, seller: &str, total: u64, charge: u64) -> Result<(), String> {
        self.channels.get_mut(seller).ok_or("no channel with that seller")?.channel.confirm_paid(total, charge)?;
        self.save()
    }

    /// The seller says it has counted more on the channel than this buyer has confirmed (it
    /// co-signed a receipt whose reply never came back). Its figure is taken only up to a voucher
    /// this buyer signed, shown as proof ([`BuyerChannel::adopt`]).
    pub fn adopt(&mut self, seller: &str, state: &super::wire::ChannelState, proof: &super::wire::VoucherState) -> Result<(), String> {
        self.channels.get_mut(seller).ok_or("no channel with that seller")?.channel.adopt(state, Some(proof), None)?;
        self.save()
    }

    /// The x402 `refund` asking `seller` to close the channel now and return the rest.
    pub fn refund_request(&self, seller: &str) -> Result<PaymentPayload, String> {
        let o = self.channels.get(seller).ok_or("no channel with that seller")?;
        Ok(PaymentPayload {
            x402_version: X402_VERSION,
            accepted: o.requirements.clone(),
            payload: Payload::Refund { channel_config: o.channel.config.clone(), voucher: None, authorization: None, transaction: None, amount: None },
        })
    }

    /// The seller's answer to a refund: on success, the channel is closed (checked on chain) and forgotten.
    pub fn refunded(&mut self, seller: &str, answer: &SettlementResponse) -> Result<(), String> {
        if !answer.success {
            return Err(answer.error_reason.clone().unwrap_or_else(|| "the seller refused to close".into()));
        }
        self.forget_if_closed(seller)
    }

    fn forget_if_closed(&mut self, seller: &str) -> Result<(), String> {
        let id = self.channels.get(seller).ok_or("no channel with that seller")?.channel.id;
        match self.rpc.channel(&id)? {
            Some(a) if matches!(a.status, ChannelStatus::Open | ChannelStatus::Closing) => Err("the channel is still open on chain".into()),
            _ => {
                self.channels.remove(seller);
                self.save()
            }
        }
    }

    fn send(&self, ixs: &[super::tx::Instruction]) -> Result<String, String> {
        let message = Message::compile(&self.wallet.address(), ixs, self.rpc.latest_blockhash()?)?;
        let mut tx = Transaction::unsigned(message);
        tx.sign(self.wallet.key())?;
        let id = self.rpc.send(&tx)?;
        self.rpc.confirm(&id, CONFIRM_WAIT)?;
        Ok(id)
    }

    /// Leave a channel without the seller (it is gone, or won't close): ask to close on chain. The
    /// wallet pays the fee, so it needs a little SOL. The seller then has the grace period to claim
    /// what it is owed; after it, [`Self::finish_leaving`] takes the rest back. Returns when that can
    /// be done (Unix seconds, on the chain's clock).
    pub fn leave(&mut self, seller: &str) -> Result<i64, String> {
        let o = self.channels.get(seller).ok_or("no channel with that seller")?;
        let id = o.channel.id;
        let account = self.rpc.channel(&id)?.ok_or("the channel isn't on chain")?;
        if account.status == ChannelStatus::Open {
            self.send(&[program::request_close(&self.wallet.address(), &id)])?;
        }
        let account = self.rpc.channel(&id)?.ok_or("the channel isn't on chain")?;
        if account.status != ChannelStatus::Closing {
            return Err("the channel isn't closing".into());
        }
        Ok(account.closure_started_at + i64::from(account.grace_period))
    }

    /// After the grace period: seal the channel and take back what wasn't claimed (anyone may send
    /// these; the wallet pays). Then the channel is forgotten.
    pub fn finish_leaving(&mut self, seller: &str) -> Result<(), String> {
        let o = self.channels.get(seller).ok_or("no channel with that seller")?;
        let (id, seeds, terms) = (o.channel.id, o.channel.config.check(&o.terms).map_err(|r| r.to_string())?.seeds, o.terms.clone());
        let account = self.rpc.channel(&id)?.ok_or("the channel isn't on chain")?;
        let (_, now) = self.rpc.clock()?;
        let mut ixs = Vec::new();
        match account.status {
            ChannelStatus::Closing if now >= account.closure_started_at + i64::from(account.grace_period) => ixs.push(program::seal(&id)),
            ChannelStatus::Closing => return Err(format!("the grace period ends in {} s", account.closure_started_at + i64::from(account.grace_period) - now)),
            ChannelStatus::Sealed => {}
            _ => return self.forget_if_closed(seller),
        }
        let treasury = Address::parse(if terms.network == svm::NETWORK_DEVNET { program::TREASURY_OWNER_DEVNET } else { program::TREASURY_OWNER_MAINNET }).expect("a constant address");
        ixs.push(program::distribute(&seeds, &terms.pay_to, &terms.token_program, &treasury));
        self.send(&ixs)?;
        self.forget_if_closed(seller)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paychan::wire::tests::{key, offer};

    /// U7: the close question says what the seller has already claimed, read from the chain; the
    /// plain list reads nothing and says nothing of it; a channel the chain can't be asked about
    /// has no figure (never a made-up 0).
    #[test]
    fn a_channels_claimed_figure_is_read_from_the_chain_only_when_asked() {
        use base64::Engine;
        struct Node(std::sync::Mutex<Vec<serde_json::Value>>, std::sync::atomic::AtomicUsize);
        impl Post for &Node {
            fn post_json(&self, _: &str, _: &str) -> Result<String, String> {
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
        let saved = SavedState { version: STATE_VERSION, channels: vec![SavedChannel { seller: "S".into(), requirements: o, channel_config: config, deposit: "1000000".into(), confirmed: "4100".into(), signed: "4100".into() }] };
        std::fs::write(&file, serde_json::to_string(&saved).unwrap()).unwrap();
        let mut account = vec![0u8; svm::CHANNEL_ACCOUNT_LEN];
        account[0] = svm::ACCOUNT_CHANNEL;
        account[12..20].copy_from_slice(&1_000_000u64.to_le_bytes());
        account[20..28].copy_from_slice(&4_100u64.to_le_bytes());
        let reply = serde_json::json!({ "result": { "value": { "owner": svm::PROGRAM_ID, "lamports": 988_800, "data": [base64::engine::general_purpose::STANDARD.encode(&account), "base64"] } } });
        let node = Node(std::sync::Mutex::new(vec![reply]), Default::default());
        let usdc = Address::parse(svm::USDC_DEVNET).unwrap();
        let buyer = Buyer::new(Wallet::from_key(key(1)), Address::from_key(&key(2).verifying_key()), Rpc::new("http://node", &node), Some(file), svm::NETWORK_DEVNET.into(), usdc).unwrap();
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
        let buyer = Buyer::new(Wallet::from_key(key(1)), Address::from_key(&key(2).verifying_key()), rpc, None, svm::NETWORK_DEVNET.into(), usdc).unwrap();
        let marked = |amount: u64| {
            let mut o = offer(amount);
            o.extra.pricing = Some(super::super::wire::PRICING_PER_TOKEN.into());
            o
        };
        let refused = |o: &Requirements| buyer.deposit("s", o, 100_000).err().expect("refused");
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
}
