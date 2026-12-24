//! The x402 version 2 objects for `batch-settlement` on Solana, as JSON, and the checks that turn
//! them into values this code will act on.
//!
//! Field names and meanings are the specification's (section 4 of
//! `scheme_batch_settlement_svm.md`). A peer's JSON is never acted on as it arrives: it is parsed
//! into these types, then checked into [`Terms`] and [`Config`], and every refusal carries the
//! specification's own error code so another implementation can read it.
//!
//! This build signs vouchers with the buyer's key only ("client mode"). The other mode, where the
//! buyer lets the seller's operator key sign vouchers up to the whole deposit, is parsed so it can
//! be recognised and declined.

use serde::{Deserialize, Serialize};

use super::svm::{self, Address, ChannelSeeds};

pub const SCHEME: &str = "batch-settlement";
pub const X402_VERSION: u64 = 2;
/// The forced-close grace period x402 allows, in seconds: 15 minutes to 30 days.
pub const MIN_WITHDRAW_DELAY: u64 = 900;
pub const MAX_WITHDRAW_DELAY: u64 = 2_592_000;
/// OpenHydra's mark on an offer whose `amount` is 0 because answers are priced per token and paid
/// after each one (`extra.pricing`; x402 parsers ignore a field they don't know). Without it, an
/// amount of 0 would read as "free per request" to anyone.
pub const PRICING_PER_TOKEN: &str = "openhydra:per-token-after-each-answer";

/// Why something was refused: the specification's code, and a sentence for a person.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub code: &'static str,
    pub detail: String,
}

impl Refusal {
    pub fn new(code: &'static str, detail: impl Into<String>) -> Refusal {
        Refusal { code, detail: detail.into() }
    }
}
impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.detail)
    }
}

/// The specification's error codes used here.
pub mod code {
    pub const UNSUPPORTED_SCHEME: &str = "unsupported_scheme";
    pub const INVALID_NETWORK: &str = "invalid_network";
    pub const INVALID_PAYLOAD: &str = "invalid_payload";
    pub const DUPLICATE: &str = "duplicate_settlement";
    pub const PAYLOAD_TYPE: &str = "invalid_batch_settlement_svm_payload_type";
    pub const PAYMENT_FLOW: &str = "invalid_batch_settlement_svm_payment_flow";
    pub const TOKEN_PROGRAM: &str = "invalid_batch_settlement_svm_token_program";
    pub const VOUCHER_SIGNATURE: &str = "invalid_batch_settlement_svm_voucher_signature";
    pub const CHANNEL_ID_MISMATCH: &str = "invalid_batch_settlement_svm_channel_id_mismatch";
    pub const FEE_PAYER_MISMATCH: &str = "invalid_batch_settlement_svm_fee_payer_mismatch";
    pub const RECEIVER_AUTHORIZER_MISMATCH: &str = "invalid_batch_settlement_svm_receiver_authorizer_mismatch";
    pub const CLOSE_AMOUNT_UNSUPPORTED: &str = "invalid_batch_settlement_svm_close_amount_unsupported";
    pub const CLOSE_STATE: &str = "invalid_batch_settlement_svm_close_state";
    pub const CHANNEL_CLOSING: &str = "invalid_batch_settlement_svm_channel_closing";
    pub const WITHDRAW_DELAY_MISMATCH: &str = "invalid_batch_settlement_svm_withdraw_delay_mismatch";
    pub const WITHDRAW_DELAY_OUT_OF_RANGE: &str = "invalid_batch_settlement_svm_withdraw_delay_out_of_range";
    pub const CUMULATIVE_AMOUNT_MISMATCH: &str = "invalid_batch_settlement_svm_cumulative_amount_mismatch";
    pub const CUMULATIVE_EXCEEDS_DEPOSIT: &str = "invalid_batch_settlement_svm_cumulative_exceeds_deposit";
    pub const VOUCHER_EXPIRY: &str = "invalid_batch_settlement_svm_voucher_expiry";
    pub const CHANNEL_STATE: &str = "invalid_batch_settlement_svm_channel_state";
    pub const SETUP_TRANSACTION: &str = "invalid_batch_settlement_svm_setup_transaction";
    pub const REFUND_TRANSACTION: &str = "invalid_batch_settlement_svm_refund_transaction";
    pub const SETTLEMENT_SIMULATION: &str = "invalid_batch_settlement_svm_settlement_simulation";
    pub const TRANSACTION_VERSION: &str = "unsupported_transaction_version";
    /// OpenHydra's own, not the specification's: the seller's program pin or OpenHydra's signed
    /// list refuses new deposits for now (`paychan::pin`); nothing was signed or sent.
    pub const DEPOSITS_PAUSED: &str = "deposits_paused";
    /// OpenHydra's own (N5, review 24 Dec): a deposit under the seller's smallest open or top-up;
    /// the smallest amount is in the response's `amount`.
    pub const BELOW_MIN_DEPOSIT: &str = "below_min_deposit";
    pub const BELOW_MIN_TOP_UP: &str = "below_min_top_up";
    /// OpenHydra's own (N6): the seller sent the deposit and it landed or may have, but it can't
    /// confirm it now. Not a refusal: the buyer looks for it on chain (a retry would deposit twice).
    pub const DEPOSIT_SENT_UNCONFIRMED: &str = "deposit_sent_unconfirmed";
    /// OpenHydra's own (fix round 10): the seller is still confirming its open of that channel, so it
    /// can't act on it yet (a close right after the open whose reply was lost). Nothing was done:
    /// ask again shortly ([`crate::consumer::ConsumerNode::close_channel`] does).
    pub const CHANNEL_CONFIRMING: &str = "channel_confirming";
}

/// An amount as it travels: a whole number of the token's smallest unit, in decimal text.
/// Only plain digits with no leading zero (or "0") are read; anything else is not an amount.
pub fn parse_amount(text: &str) -> Option<u64> {
    if text.is_empty() || text.len() > 20 || !text.bytes().all(|b| b.is_ascii_digit()) || (text.len() > 1 && text.starts_with('0')) {
        return None;
    }
    text.parse().ok()
}

// ── PaymentRequirements ──

/// One way to pay, as a seller offers it (`PAYMENT-REQUIRED.accepts[]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Requirements {
    pub scheme: String,
    pub network: String,
    pub amount: String,
    pub asset: String,
    pub pay_to: String,
    pub max_timeout_seconds: u64,
    pub extra: Extra,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Extra {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payment_flow: Option<String>,
    pub fee_payer: String,
    pub receiver_authorizer: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voucher_signer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operator: Option<String>,
    pub withdraw_delay: u64,
    pub token_program: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recent_blockhash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_valid_block_height: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recent_slot: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_deposit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_idle_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transaction_versions: Option<Vec<u8>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_claim_channels: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_settle_channels: Option<u64>,
    /// OpenHydra's own: how the offer prices ([`PRICING_PER_TOKEN`]), when `amount` doesn't.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pricing: Option<String>,
    /// Only on a corrective reply: the seller's view of the channel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel_state: Option<ChannelState>,
    /// Only on a corrective reply: the newest voucher the seller holds, as proof.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voucher_state: Option<VoucherState>,
}

/// Requirements, checked: what a voucher or a channel is held against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Terms {
    pub network: String,
    /// What one request costs, in the token's smallest unit.
    pub amount: u64,
    pub asset: Address,
    pub pay_to: Address,
    pub max_timeout_secs: u64,
    pub fee_payer: Address,
    pub receiver_authorizer: Address,
    /// The forced-close grace period, in seconds.
    pub withdraw_delay: u32,
    pub token_program: Address,
    pub min_deposit: Option<u64>,
    /// The seller asks to sign the vouchers itself. This build declines that.
    pub server_signs: bool,
}

fn address(text: &str, what: &str, code: &'static str) -> Result<Address, Refusal> {
    Address::parse(text).map_err(|_| Refusal::new(code, format!("{what} isn't a Solana address")))
}

impl Requirements {
    /// Check an offer. The error says which rule it breaks.
    pub fn check(&self) -> Result<Terms, Refusal> {
        if self.scheme != SCHEME {
            return Err(Refusal::new(code::UNSUPPORTED_SCHEME, format!("the scheme is '{}', not {SCHEME}", short(&self.scheme))));
        }
        if self.network != svm::NETWORK_MAINNET && self.network != svm::NETWORK_DEVNET {
            return Err(Refusal::new(code::INVALID_NETWORK, format!("'{}' isn't Solana mainnet or devnet", short(&self.network))));
        }
        let x = &self.extra;
        if x.payment_flow.as_deref().is_some_and(|f| f != "authorization") {
            return Err(Refusal::new(code::PAYMENT_FLOW, "paymentFlow, when given, must be \"authorization\""));
        }
        let amount = parse_amount(&self.amount).ok_or_else(|| Refusal::new(code::INVALID_PAYLOAD, "the amount isn't a whole number"))?;
        let asset = address(&self.asset, "the asset", code::INVALID_PAYLOAD)?;
        let pay_to = address(&self.pay_to, "payTo", code::INVALID_PAYLOAD)?;
        let fee_payer = address(&x.fee_payer, "feePayer", code::FEE_PAYER_MISMATCH)?;
        let receiver_authorizer = address(&x.receiver_authorizer, "receiverAuthorizer", code::RECEIVER_AUTHORIZER_MISMATCH)?;
        let token_program = address(&x.token_program, "tokenProgram", code::TOKEN_PROGRAM)?;
        if x.token_program != svm::TOKEN_PROGRAM && x.token_program != svm::TOKEN_2022_PROGRAM {
            return Err(Refusal::new(code::TOKEN_PROGRAM, "tokenProgram is neither the SPL Token program nor Token-2022"));
        }
        if !(MIN_WITHDRAW_DELAY..=MAX_WITHDRAW_DELAY).contains(&x.withdraw_delay) || x.withdraw_delay < self.max_timeout_seconds {
            return Err(Refusal::new(code::WITHDRAW_DELAY_OUT_OF_RANGE, format!("withdrawDelay {} must be {MIN_WITHDRAW_DELAY} to {MAX_WITHDRAW_DELAY} seconds and no shorter than maxTimeoutSeconds", x.withdraw_delay)));
        }
        let min_deposit = match x.min_deposit.as_deref() {
            None => None,
            Some(t) => Some(parse_amount(t).filter(|d| *d > 0 && *d >= amount).ok_or_else(|| Refusal::new(code::INVALID_PAYLOAD, "minDeposit must be a positive whole number, at least the amount"))?),
        };
        let server_signs = match x.voucher_signer.as_deref() {
            None | Some("client") => false,
            Some("server") => true,
            Some(other) => return Err(Refusal::new(code::INVALID_PAYLOAD, format!("voucherSigner '{}' is neither client nor server", short(other)))),
        };
        match (server_signs, &x.operator) {
            (true, None) => return Err(Refusal::new(code::INVALID_PAYLOAD, "voucherSigner \"server\" needs an operator")),
            (false, Some(_)) => return Err(Refusal::new(code::INVALID_PAYLOAD, "an operator is only for voucherSigner \"server\"")),
            (true, Some(op)) => {
                address(op, "the operator", code::INVALID_PAYLOAD)?;
            }
            (false, None) => {}
        }
        if x.memo.as_deref().is_some_and(|m| m.len() > 256) {
            return Err(Refusal::new(code::INVALID_PAYLOAD, "the memo is longer than 256 bytes"));
        }
        Ok(Terms { network: self.network.clone(), amount, asset, pay_to, max_timeout_secs: self.max_timeout_seconds, fee_payer, receiver_authorizer, withdraw_delay: x.withdraw_delay as u32, token_program, min_deposit, server_signs })
    }
}

fn short(text: &str) -> String {
    text.chars().take(60).collect()
}

// ── ChannelConfig ──

/// A channel as the buyer describes it with every payment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChannelConfig {
    pub payer: String,
    pub payer_authorizer: String,
    pub receiver: String,
    #[serde(default)]
    pub receiver_authorizer: String,
    pub token: String,
    pub withdraw_delay: u64,
    /// A decimal u64.
    pub salt: String,
    pub open_slot: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voucher_signer: Option<String>,
}

/// A channel description, checked against the seller's terms: its seeds and its address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub seeds: ChannelSeeds,
    pub id: Address,
}

impl ChannelConfig {
    /// Describe a channel for `terms`: what a buyer sends for a channel it opened with them.
    pub fn for_terms(terms: &Terms, payer: &Address, payer_authorizer: &Address, salt: u64, open_slot: u64) -> ChannelConfig {
        ChannelConfig {
            payer: payer.to_string(),
            payer_authorizer: payer_authorizer.to_string(),
            receiver: terms.pay_to.to_string(),
            receiver_authorizer: terms.receiver_authorizer.to_string(),
            token: terms.asset.to_string(),
            withdraw_delay: u64::from(terms.withdraw_delay),
            salt: salt.to_string(),
            open_slot,
            voucher_signer: None,
        }
    }

    /// Check a channel description against the terms it is offered under (client-signed vouchers
    /// only). On success, the channel's seeds and derived address.
    pub fn check(&self, terms: &Terms) -> Result<Config, Refusal> {
        if terms.server_signs || self.voucher_signer.as_deref().is_some_and(|v| v != "client") {
            return Err(Refusal::new(code::UNSUPPORTED_SCHEME, "vouchers signed by the seller's operator are not accepted here: the buyer signs its own"));
        }
        let payer = address(&self.payer, "the payer", code::CHANNEL_STATE)?;
        let payer_authorizer = address(&self.payer_authorizer, "payerAuthorizer", code::VOUCHER_SIGNATURE)?;
        if address(&self.receiver, "the receiver", code::CHANNEL_STATE)? != terms.pay_to {
            return Err(Refusal::new(code::CHANNEL_STATE, "the channel's receiver isn't payTo"));
        }
        if Address::parse(&self.receiver_authorizer).ok() != Some(terms.receiver_authorizer) {
            return Err(Refusal::new(code::RECEIVER_AUTHORIZER_MISMATCH, "the channel's receiverAuthorizer isn't the one offered"));
        }
        if address(&self.token, "the token", code::CHANNEL_STATE)? != terms.asset {
            return Err(Refusal::new(code::CHANNEL_STATE, "the channel's token isn't the asset asked for"));
        }
        if self.withdraw_delay != u64::from(terms.withdraw_delay) {
            return Err(Refusal::new(code::WITHDRAW_DELAY_MISMATCH, "the channel's withdrawDelay isn't the one offered"));
        }
        // The program needs payer and payee to differ, and the sponsor must never be able to sign vouchers.
        if payer == terms.fee_payer || payer_authorizer == terms.fee_payer {
            return Err(Refusal::new(code::CHANNEL_STATE, "the payer and its voucher signer must differ from the fee payer"));
        }
        let salt = parse_amount(&self.salt).ok_or_else(|| Refusal::new(code::CHANNEL_STATE, "the salt isn't a whole number"))?;
        let seeds = ChannelSeeds { payer, fee_payer: terms.fee_payer, mint: terms.asset, payer_authorizer, salt, open_slot: self.open_slot };
        Ok(Config { seeds, id: svm::channel_id(&seeds) })
    }
}

// ── vouchers and state ──

/// A voucher as it travels: the channel may pay out up to `maxClaimableAmount` in all.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchVoucher {
    pub channel_id: String,
    pub max_claimable_amount: String,
    /// Always 0 in this scheme.
    pub expires_at: i64,
    pub signature: String,
}

/// A checked voucher: for `config`'s channel, signed by its voucher signer, not expiring.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Voucher {
    pub max_claimable: u64,
    pub signature: String,
}

impl BatchVoucher {
    /// Check a voucher against the channel it claims to be for: the address is the derived one,
    /// it doesn't expire, and the channel's voucher signer signed exactly these numbers.
    pub fn check(&self, config: &Config) -> Result<Voucher, Refusal> {
        if Address::parse(&self.channel_id).ok() != Some(config.id) {
            return Err(Refusal::new(code::CHANNEL_ID_MISMATCH, "the voucher's channelId isn't the address its channel derives"));
        }
        if self.expires_at != 0 {
            return Err(Refusal::new(code::VOUCHER_EXPIRY, "a voucher in this scheme doesn't expire: expiresAt must be 0"));
        }
        let max_claimable = parse_amount(&self.max_claimable_amount).ok_or_else(|| Refusal::new(code::VOUCHER_SIGNATURE, "maxClaimableAmount isn't a whole number"))?;
        if !svm::verify_voucher(&self.signature, &config.seeds.payer_authorizer, &config.id, max_claimable, 0) {
            return Err(Refusal::new(code::VOUCHER_SIGNATURE, "the voucher isn't signed by the channel's voucher signer"));
        }
        Ok(Voucher { max_claimable, signature: self.signature.clone() })
    }
}

/// The seller's view of a channel, as it reports it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChannelState {
    pub channel_id: String,
    /// The deposit on chain.
    pub balance: String,
    /// What has been claimed on chain.
    pub total_claimed: String,
    /// When the buyer asked to close (Unix seconds), or 0.
    pub withdraw_requested_at: i64,
    /// What the seller has charged in all, on and off chain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charged_cumulative_amount: Option<String>,
}

/// The newest voucher the seller holds, shown to the buyer as proof of where the channel stands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoucherState {
    pub signed_max_claimable: String,
    pub expires_at: i64,
    pub signature: String,
}

// ── PaymentPayload ──

/// What a buyer sends with a request (`PAYMENT-SIGNATURE`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PaymentPayload {
    pub x402_version: u64,
    /// The offer the buyer took, echoed back.
    pub accepted: Requirements,
    pub payload: Payload,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum Payload {
    /// Open or top up a channel, and pay for this request.
    #[serde(rename_all = "camelCase")]
    Deposit {
        channel_config: ChannelConfig,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        voucher: Option<BatchVoucher>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        authorization: Option<serde_json::Value>,
        deposit: Deposit,
    },
    /// Pay for this request from an open channel.
    #[serde(rename_all = "camelCase")]
    Voucher { channel_config: ChannelConfig, voucher: BatchVoucher },
    /// The operator-signed mode's request. Recognised, and declined.
    #[serde(rename_all = "camelCase")]
    Authorization { channel_config: ChannelConfig, authorization: serde_json::Value },
    /// Close the channel and return what is unspent.
    #[serde(rename_all = "camelCase")]
    Refund {
        channel_config: ChannelConfig,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        voucher: Option<BatchVoucher>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        authorization: Option<serde_json::Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transaction: Option<String>,
        /// Never allowed: a refund returns all of the unspent deposit.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        amount: Option<serde_json::Value>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Deposit {
    pub amount: String,
    /// The buyer-signed `open` or `top_up` transaction, base64.
    pub transaction: String,
}

// ── SettlementResponse ──

/// What a seller answers (`PAYMENT-RESPONSE`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SettlementResponse {
    pub success: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payer: Option<String>,
    /// The chain signature of a transaction, or empty when a voucher was only accepted.
    pub transaction: String,
    pub network: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<ResponseExtra>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResponseExtra {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commitment_id: Option<String>,
    pub charged_amount: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel_state: Option<ChannelState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voucher: Option<BatchVoucher>,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ed25519_dalek::SigningKey;

    pub(crate) fn key(n: u8) -> SigningKey {
        SigningKey::from_bytes(&[n; 32])
    }
    pub(crate) fn who(n: u8) -> Address {
        Address::from_key(&key(n).verifying_key())
    }
    /// A seller's offer: fee payer and receiver authorizer are the seller's own keys (it settles
    /// for itself), payTo its wallet.
    pub(crate) fn offer(amount: u64) -> Requirements {
        Requirements {
            scheme: SCHEME.into(),
            network: svm::NETWORK_DEVNET.into(),
            amount: amount.to_string(),
            asset: svm::USDC_DEVNET.into(),
            pay_to: who(10).to_string(),
            max_timeout_seconds: 300,
            extra: Extra { fee_payer: who(11).to_string(), receiver_authorizer: who(12).to_string(), withdraw_delay: 3_600, token_program: svm::TOKEN_PROGRAM.into(), min_deposit: Some("100000".into()), ..Extra::default() },
        }
    }

    #[test]
    fn the_spec_examples_parse_and_write_back_unchanged() {
        // Section 4.1's example, with real addresses in place of its placeholders.
        let text = serde_json::json!({
            "scheme": "batch-settlement",
            "network": "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp",
            "amount": "1000",
            "asset": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
            "payTo": who(10).to_string(),
            "maxTimeoutSeconds": 300,
            "extra": {
                "feePayer": who(11).to_string(),
                "receiverAuthorizer": who(12).to_string(),
                "withdrawDelay": 3600,
                "tokenProgram": "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA",
                "minDeposit": "10000",
                "memo": "invoice-123",
                "recentBlockhash": "11111111111111111111111111111111",
                "recentSlot": 341000000
            }
        });
        let offer: Requirements = serde_json::from_value(text.clone()).unwrap();
        assert_eq!(serde_json::to_value(&offer).unwrap(), text, "written back as it was read");
        let terms = offer.check().unwrap();
        assert_eq!((terms.amount, terms.withdraw_delay, terms.min_deposit, terms.server_signs), (1_000, 3_600, Some(10_000), false));

        // Section 4.3's voucher payload and 4.4's response, likewise.
        let config = ChannelConfig::for_terms(&terms, &who(1), &who(2), 42, 341_000_000);
        let id = config.check(&terms).unwrap().id;
        let payload = serde_json::json!({
            "x402Version": 2,
            "accepted": text,
            "payload": {
                "type": "voucher",
                "channelConfig": { "payer": who(1).to_string(), "payerAuthorizer": who(2).to_string(), "receiver": who(10).to_string(), "receiverAuthorizer": who(12).to_string(),
                    "token": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v", "withdrawDelay": 3600, "salt": "42", "openSlot": 341000000 },
                "voucher": { "channelId": id.to_string(), "maxClaimableAmount": "5000", "expiresAt": 0, "signature": svm::sign_voucher(&key(2), &id, 5_000, 0) }
            }
        });
        let parsed: PaymentPayload = serde_json::from_value(payload.clone()).unwrap();
        assert_eq!(serde_json::to_value(&parsed).unwrap(), payload);
        let Payload::Voucher { channel_config, voucher } = &parsed.payload else { panic!("a voucher payload") };
        assert_eq!(channel_config, &config, "for_terms writes what the specification's example carries");
        assert_eq!(voucher.check(&channel_config.check(&terms).unwrap()).unwrap().max_claimable, 5_000);

        let response = serde_json::json!({
            "success": true, "transaction": "", "network": "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp", "payer": who(1).to_string(), "amount": "",
            "extra": { "commitmentId": format!("{id}:5000"), "chargedAmount": "2000",
                "channelState": { "channelId": id.to_string(), "balance": "100000", "totalClaimed": "3000", "withdrawRequestedAt": 0, "chargedCumulativeAmount": "5000" } }
        });
        let r: SettlementResponse = serde_json::from_value(response.clone()).unwrap();
        assert_eq!(serde_json::to_value(&r).unwrap(), response);
        // Every payload kind is told apart by its "type"; an unknown one doesn't parse.
        for (kind, extra) in [("deposit", serde_json::json!({ "deposit": { "amount": "100000", "transaction": "AA==" } })), ("refund", serde_json::json!({})), ("authorization", serde_json::json!({ "authorization": { "type": "proof" } }))] {
            let mut p = payload["payload"].clone();
            p["type"] = kind.into();
            for (k, v) in extra.as_object().unwrap() {
                p[k] = v.clone();
            }
            let parsed: Payload = serde_json::from_value(p).unwrap_or_else(|e| panic!("{kind}: {e}"));
            assert_eq!(serde_json::to_value(&parsed).unwrap()["type"], kind);
        }
        let mut odd = payload["payload"].clone();
        odd["type"] = "gift".into();
        assert!(serde_json::from_value::<Payload>(odd).is_err());
    }

    #[test]
    fn an_offer_that_breaks_a_rule_is_refused_with_the_specs_code() {
        assert!(offer(1_000).check().is_ok());
        // The refusal code expected, and the change that earns it.
        type Case = (&'static str, Box<dyn Fn(&mut Requirements)>);
        let cases: Vec<Case> = vec![
            (code::UNSUPPORTED_SCHEME, Box::new(|r| r.scheme = "exact".into())),
            (code::INVALID_NETWORK, Box::new(|r| r.network = "eip155:8453".into())),
            (code::PAYMENT_FLOW, Box::new(|r| r.extra.payment_flow = Some("settle-first".into()))),
            (code::INVALID_PAYLOAD, Box::new(|r| r.amount = "1e3".into())),
            (code::INVALID_PAYLOAD, Box::new(|r| r.amount = "-5".into())),
            (code::INVALID_PAYLOAD, Box::new(|r| r.amount = "007".into())),
            (code::INVALID_PAYLOAD, Box::new(|r| r.asset = "USDC".into())),
            (code::INVALID_PAYLOAD, Box::new(|r| r.pay_to = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913".into())),
            (code::FEE_PAYER_MISMATCH, Box::new(|r| r.extra.fee_payer = "nobody".into())),
            (code::RECEIVER_AUTHORIZER_MISMATCH, Box::new(|r| r.extra.receiver_authorizer = String::new())),
            (code::TOKEN_PROGRAM, Box::new(|r| r.extra.token_program = svm::ASSOCIATED_TOKEN_PROGRAM.into())),
            (code::WITHDRAW_DELAY_OUT_OF_RANGE, Box::new(|r| r.extra.withdraw_delay = 899)),
            (code::WITHDRAW_DELAY_OUT_OF_RANGE, Box::new(|r| r.extra.withdraw_delay = 2_592_001)),
            (code::WITHDRAW_DELAY_OUT_OF_RANGE, Box::new(|r| { r.extra.withdraw_delay = 900; r.max_timeout_seconds = 901; })),
            (code::INVALID_PAYLOAD, Box::new(|r| r.extra.min_deposit = Some("999".into()))),
            (code::INVALID_PAYLOAD, Box::new(|r| r.extra.min_deposit = Some("0".into()))),
            (code::INVALID_PAYLOAD, Box::new(|r| r.extra.voucher_signer = Some("anyone".into()))),
            (code::INVALID_PAYLOAD, Box::new(|r| r.extra.voucher_signer = Some("server".into()))),
            (code::INVALID_PAYLOAD, Box::new(|r| r.extra.operator = Some(who(20).to_string()))),
            (code::INVALID_PAYLOAD, Box::new(|r| r.extra.memo = Some("x".repeat(257)))),
        ];
        for (i, (want, change)) in cases.iter().enumerate() {
            let mut r = offer(1_000);
            change(&mut r);
            assert_eq!(r.check().unwrap_err().code, *want, "case {i}");
        }
        // The bounds themselves are allowed; "paymentFlow": "authorization" and Token-2022 too.
        let mut ok = offer(1_000);
        ok.extra.withdraw_delay = 900;
        ok.extra.payment_flow = Some("authorization".into());
        ok.extra.token_program = svm::TOKEN_2022_PROGRAM.into();
        ok.extra.voucher_signer = Some("client".into());
        assert!(ok.check().is_ok());
        ok.extra.withdraw_delay = 2_592_000;
        assert!(ok.check().is_ok());
        // The operator-signed mode is read (so it can be declined), never taken for the buyer-signed one.
        let mut server = offer(1_000);
        server.extra.voucher_signer = Some("server".into());
        server.extra.operator = Some(who(20).to_string());
        assert!(server.check().unwrap().server_signs);
    }

    #[test]
    fn a_channel_description_must_match_the_terms_it_is_offered_under() {
        let terms = offer(1_000).check().unwrap();
        let good = ChannelConfig::for_terms(&terms, &who(1), &who(2), 42, 341_000_000);
        let c = good.check(&terms).unwrap();
        assert_eq!(c.id, svm::channel_id(&c.seeds));
        assert_eq!(c.seeds, ChannelSeeds { payer: who(1), fee_payer: who(11), mint: Address::parse(svm::USDC_DEVNET).unwrap(), payer_authorizer: who(2), salt: 42, open_slot: 341_000_000 });
        // The refusal code expected, and the change that earns it.
        type Case = (&'static str, Box<dyn Fn(&mut ChannelConfig)>);
        let cases: Vec<Case> = vec![
            (code::CHANNEL_STATE, Box::new(|c| c.receiver = who(9).to_string())),
            (code::RECEIVER_AUTHORIZER_MISMATCH, Box::new(|c| c.receiver_authorizer = who(9).to_string())),
            (code::RECEIVER_AUTHORIZER_MISMATCH, Box::new(|c| c.receiver_authorizer = String::new())),
            (code::CHANNEL_STATE, Box::new(|c| c.token = svm::USDC_MAINNET.into())),
            (code::WITHDRAW_DELAY_MISMATCH, Box::new(|c| c.withdraw_delay = 7_200)),
            (code::CHANNEL_STATE, Box::new(|c| c.payer = who(11).to_string())),
            (code::CHANNEL_STATE, Box::new(|c| c.payer_authorizer = who(11).to_string())),
            (code::CHANNEL_STATE, Box::new(|c| c.salt = "forty-two".into())),
            (code::CHANNEL_STATE, Box::new(|c| c.salt = "18446744073709551616".into())),
            (code::VOUCHER_SIGNATURE, Box::new(|c| c.payer_authorizer = "x".into())),
            (code::UNSUPPORTED_SCHEME, Box::new(|c| c.voucher_signer = Some("server".into()))),
        ];
        for (i, (want, change)) in cases.iter().enumerate() {
            let mut c = good.clone();
            change(&mut c);
            assert_eq!(c.check(&terms).unwrap_err().code, *want, "case {i}");
        }
        // Terms that ask for operator-signed vouchers: declined whatever the channel says.
        let mut server = terms.clone();
        server.server_signs = true;
        assert_eq!(good.check(&server).unwrap_err().code, code::UNSUPPORTED_SCHEME);
    }

    #[test]
    fn a_voucher_is_checked_against_its_own_channel() {
        let terms = offer(1_000).check().unwrap();
        let config = ChannelConfig::for_terms(&terms, &who(1), &who(2), 42, 341_000_000).check(&terms).unwrap();
        let v = |amount: u64, signer: u8| BatchVoucher { channel_id: config.id.to_string(), max_claimable_amount: amount.to_string(), expires_at: 0, signature: svm::sign_voucher(&key(signer), &config.id, amount, 0) };
        assert_eq!(v(5_000, 2).check(&config).unwrap(), Voucher { max_claimable: 5_000, signature: v(5_000, 2).signature });
        // Signed by the payer's wallet key, not the channel's voucher signer: no.
        assert_eq!(v(5_000, 1).check(&config).unwrap_err().code, code::VOUCHER_SIGNATURE);
        // The amount on the wire isn't the amount signed.
        let mut raised = v(5_000, 2);
        raised.max_claimable_amount = "50000".into();
        assert_eq!(raised.check(&config).unwrap_err().code, code::VOUCHER_SIGNATURE);
        // A voucher that names another channel, even one validly signed for it.
        let other = ChannelConfig::for_terms(&terms, &who(1), &who(2), 43, 341_000_000).check(&terms).unwrap();
        let foreign = BatchVoucher { channel_id: other.id.to_string(), max_claimable_amount: "5000".into(), expires_at: 0, signature: svm::sign_voucher(&key(2), &other.id, 5_000, 0) };
        assert_eq!(foreign.check(&config).unwrap_err().code, code::CHANNEL_ID_MISMATCH);
        assert!(foreign.check(&other).is_ok());
        // An expiring voucher is refused even when correctly signed as such.
        let expiring = BatchVoucher { channel_id: config.id.to_string(), max_claimable_amount: "5000".into(), expires_at: 99, signature: svm::sign_voucher(&key(2), &config.id, 5_000, 99) };
        assert_eq!(expiring.check(&config).unwrap_err().code, code::VOUCHER_EXPIRY);
        for bad in ["", "5,000", "5000.0", " 5000", "0x10", "99999999999999999999999"] {
            let mut b = v(5_000, 2);
            b.max_claimable_amount = bad.into();
            assert!(b.check(&config).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn amounts_are_plain_whole_numbers() {
        for (text, n) in [("0", 0u64), ("1", 1), ("1000", 1_000), ("18446744073709551615", u64::MAX)] {
            assert_eq!(parse_amount(text), Some(n));
        }
        for bad in ["", "00", "01", "-1", "+1", "1.0", "1e3", " 1", "1 ", "18446744073709551616", "١٢٣", "0x1"] {
            assert_eq!(parse_amount(bad), None, "{bad:?}");
        }
    }
}
