// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! What a provider asks for its models, and how it says so.
//!
//! A seller sets a price for each model it wants one for, in USDC for a million input tokens and a
//! million output tokens. The prices live in `prices.json` (the desktop app writes
//! `~/.openhydra/prices.json`; a headless provider names one with `--prices-file`), are re-read when
//! the file changes, and are never part of the signed provider record: a buyer's node asks the
//! provider for them (a "price quote") and gets an **x402 version 2 `PaymentRequired`** object back
//! for each priced model, so anything that reads x402 can read a quote.
//!
//! ```json
//! { "version": 1,
//!   "models": { "qwen2.5:7b": { "in_per_mtok": "0.10", "out_per_mtok": "0.40" } } }
//! ```
//!
//! **Nothing is charged by this module.** A quote states a price. A seller with payment channels on
//! adds its channel offer (x402 `batch-settlement` on Solana, [`offer_channels`]): that offer names
//! where it is paid, and its quote says `"settlement": "live"`. Without one a quote says
//! `"settlement": "not-live"` and answers are still exchanged for credits.
//!
//! (Owner, 19 Dec 2026: the file's old `pay_to`, an address on Base published in each quote, is
//! gone. A file that still has one loads, the address is ignored, and the next save drops it.)
//!
//! Money is kept in whole **micro-USDC per million tokens** (USDC has six decimals, so a price of
//! `0.10` is 100,000). A token then costs a millionth of that, and an amount is `tokens × price /
//! 1,000,000` micro-USDC, rounded up for the seller's ceiling and down for nothing else.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// The file format this build reads and writes.
pub const FILE_VERSION: u32 = 1;
/// x402's protocol version these quotes follow.
pub const X402_VERSION: u64 = 2;
/// The extension a quote carries its per-token prices in.
pub const PRICING_EXTENSION: &str = "openhydra-pricing";
/// The unit [`PRICING_EXTENSION`] and a card's rate use: micro-USDC for a million tokens.
pub const UNIT: &str = "usdc_micros_per_mtok";
/// The most a price may be: 1,000 USDC for a million tokens (a slip, not a price, beyond that).
pub const MAX_PRICE_MICROS: u64 = 1_000 * 1_000_000;
/// The largest prices file read, and the most models one may price.
const MAX_FILE_BYTES: u64 = 256 * 1024;
const MAX_MODELS: usize = 1_000;

/// `prices.json` as written.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriceFile {
    pub version: u32,
    /// `pay_to` in a file an earlier build wrote (an address on Base it published in each quote):
    /// read and ignored, whatever it holds, and never written, so the next save drops it.
    #[serde(rename = "pay_to", default, skip_serializing, deserialize_with = "ignore_old_field")]
    pub old_pay_to: (),
    /// Engine model name → its price. A model not listed has no price (it is shared for credits).
    #[serde(default)]
    pub models: BTreeMap<String, ModelPrice>,
}

/// Read a field this build no longer uses, whatever its value, and drop it.
fn ignore_old_field<'de, D: serde::Deserializer<'de>>(d: D) -> Result<(), D::Error> {
    serde::de::IgnoredAny::deserialize(d).map(|_| ())
}

/// One model's price, as the seller typed it: USDC for a million tokens, as decimal text.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPrice {
    pub in_per_mtok: String,
    pub out_per_mtok: String,
}

/// A price in micro-USDC for a million tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Price {
    pub in_micros: u64,
    pub out_micros: u64,
}

impl Price {
    /// What `input` and `output` tokens cost at most, in micro-USDC (rounded up: a ceiling). The
    /// same figure a co-signed receipt charges for them ([`openhydra_protocol::receipts::charge_for`]).
    pub fn ceiling_micros(&self, input: u64, output: u64) -> u64 {
        openhydra_protocol::receipts::charge_for(self.in_micros, self.out_micros, input, output).unwrap_or(u64::MAX)
    }

    /// What an answer of `input` and `output` tokens is charged at this price (receipt v6). None
    /// when the price is free or the charge doesn't fit.
    pub fn charge(&self, input: u64, output: u64) -> Option<u64> {
        if self.is_zero() {
            return None;
        }
        openhydra_protocol::receipts::charge_for(self.in_micros, self.out_micros, input, output)
    }
    /// Free either way.
    pub fn is_zero(&self) -> bool {
        self.in_micros == 0 && self.out_micros == 0
    }

    /// The input tokens a priced channel answer is charged for (fix round 3), computed the same way
    /// by its provider and its buyer: the engine's count (`count`), but never more than the request's
    /// input bound (`bound`, [`crate::consumer::input_token_ceiling`], which both sides compute from
    /// the same request); with no count, the bound itself. A count over the bound is cut to it, not
    /// refused, so the two sides never disagree over it. With no price on input, the count as far
    /// as the bound (it changes nothing).
    ///
    /// The bound with no count is what an honest buyer pays when its engine's count never comes (fix
    /// round 10, P5-1): an answer stopped before the engine's final chunk (its consumer gone, its
    /// credit window out, an engine that ran far past the limit it was asked for, a stream closed
    /// before its `Done`), or an engine that counts no prompt tokens. An answer stopped at its own
    /// output limit is not among them: its provider reads on to that chunk
    /// ([`crate::adapter::StopSignal::set_at_limit`]). The bound is the one figure both sides can
    /// reach from the request alone, with no count in the frames.
    pub fn charged_input(&self, count: Option<u64>, bound: u64) -> u64 {
        match count {
            Some(c) => c.min(bound),
            None if self.in_micros == 0 => 0,
            None => bound,
        }
    }

    /// What a priced channel answer of `output` tokens is charged, its input taken as
    /// [`Self::charged_input`] takes it. The one function both sides bill with.
    pub fn answer_charge(&self, input: Option<u64>, bound: u64, output: u64) -> Option<u64> {
        self.charge(self.charged_input(input, bound), output)
    }

    /// How far below its provider's bill a buyer may pay for one answer and have the difference
    /// forgiven (fix round 3): what [`crate::serve::BILLABLE_TOKEN_SLACK`] output tokens cost at this
    /// price, plus 2 micro-USDC. Honest pairs differ by about this much at most: each side rounds its
    /// charge up once (1 micro-USDC), and an engine's count can sit a few tokens off the text both
    /// sides measure (an end-of-turn marker, a `num_predict` edge), which the slack covers. A larger
    /// shortfall is a real disagreement (a recount that finds the bill more than 10% over the text,
    /// or a buyer that pays less): it stays owed, within the channel's allowance. Kept this small
    /// because a buyer could short every answer by it, without limit.
    pub fn forgiven(&self) -> u64 {
        openhydra_protocol::receipts::charge_for(0, self.out_micros, 0, crate::serve::BILLABLE_TOKEN_SLACK).unwrap_or(0).saturating_add(2)
    }
}

/// "0.10" → 100,000 micro-USDC. Plain decimals only: digits, at most one point, at most six places
/// after it; no sign, exponent, spaces inside or thousands separators. Capped at [`MAX_PRICE_MICROS`].
pub fn parse_usdc(text: &str) -> Result<u64, String> {
    let t = text.trim();
    let bad = || format!("'{}' isn't a price: write it as plain USDC, such as 0.10 or 2", t.chars().take(24).collect::<String>());
    let (whole, frac) = t.split_once('.').unwrap_or((t, ""));
    if (whole.is_empty() && frac.is_empty()) || whole.len() > 9 || !whole.chars().all(|c| c.is_ascii_digit()) || !frac.chars().all(|c| c.is_ascii_digit()) {
        return Err(bad());
    }
    if frac.len() > 6 {
        return Err(format!("'{t}' has more than six decimal places; USDC has six"));
    }
    let whole: u64 = if whole.is_empty() { 0 } else { whole.parse().map_err(|_| bad())? };
    let frac: u64 = format!("{frac:0<6}").parse().map_err(|_| bad())?;
    let micros = whole.checked_mul(1_000_000).and_then(|w| w.checked_add(frac)).ok_or_else(bad)?;
    if micros > MAX_PRICE_MICROS {
        return Err(format!("'{t}' is more than 1,000 USDC for a million tokens"));
    }
    Ok(micros)
}

/// 100,000 → "0.10": at least two decimal places, more only when they are needed.
pub fn format_usdc(micros: u64) -> String {
    let (whole, frac) = (micros / 1_000_000, micros % 1_000_000);
    let mut f = format!("{frac:06}");
    while f.len() > 2 && f.ends_with('0') {
        f.pop();
    }
    format!("{whole}.{f}")
}

/// A checked price list.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PriceBook {
    prices: BTreeMap<String, Price>,
}

impl PriceBook {
    /// Check `file`. The error says what to fix.
    pub fn from_file(file: &PriceFile) -> Result<PriceBook, String> {
        if file.version != FILE_VERSION {
            return Err(format!("the prices file is version {}; this agent reads version {FILE_VERSION}", file.version));
        }
        if file.models.len() > MAX_MODELS {
            return Err(format!("the prices file lists {} models; at most {MAX_MODELS}", file.models.len()));
        }
        let mut prices = BTreeMap::new();
        for (model, p) in &file.models {
            if model.trim().is_empty() || model.len() > 512 {
                return Err("a model name in the prices file is empty or too long".into());
            }
            let price = Price {
                in_micros: parse_usdc(&p.in_per_mtok).map_err(|e| format!("{model}: input price: {e}"))?,
                out_micros: parse_usdc(&p.out_per_mtok).map_err(|e| format!("{model}: output price: {e}"))?,
            };
            prices.insert(model.clone(), price);
        }
        Ok(PriceBook { prices })
    }

    pub fn parse(text: &str) -> Result<PriceBook, String> {
        let file: PriceFile = serde_json::from_str(crate::bom::strip(text)).map_err(|e| format!("the prices file isn't valid: {e}"))?;
        PriceBook::from_file(&file)
    }

    pub fn load(path: &Path) -> Result<PriceBook, String> {
        let meta = std::fs::metadata(path).map_err(|e| format!("can't read the prices file {}: {e}", path.display()))?;
        if meta.len() > MAX_FILE_BYTES {
            return Err(format!("the prices file {} is {} bytes; far more than a price list", path.display(), meta.len()));
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("can't read the prices file {}: {e}", path.display()))?;
        PriceBook::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The price of `engine_model`, if the seller set one that isn't free. A version (`<base>@<version>`,
    /// as LM Studio names a model's versions, and renames a model by itself when a second one arrives)
    /// with no price of its own has its base's: it isn't served free where the model was paid for
    /// (17 Dec 2026).
    pub fn price_of(&self, engine_model: &str) -> Option<Price> {
        let own = self.prices.get(engine_model).or_else(|| engine_model.split_once('@').and_then(|(base, v)| (!base.is_empty() && !v.is_empty()).then(|| self.prices.get(base)).flatten()));
        own.copied().filter(|p| !p.is_zero())
    }

    pub fn is_empty(&self) -> bool {
        self.prices.values().all(Price::is_zero)
    }
}

/// A provider's prices, re-read when the file changes. A bad edit keeps the prices that were in
/// force (and says so on stderr); a missing file is "no prices".
pub struct Prices {
    path: PathBuf,
    inner: Mutex<(PriceBook, Option<(std::time::SystemTime, u64)>)>,
}

fn stamp(path: &Path) -> Option<(std::time::SystemTime, u64)> {
    let m = std::fs::metadata(path).ok()?;
    Some((m.modified().ok()?, m.len()))
}

impl Prices {
    /// Start from the file at `path`. A file that is there but can't be used is an error (the agent
    /// stops at start, saying why); no file is no prices.
    pub fn start(path: PathBuf) -> Result<Prices, String> {
        let seen = stamp(&path);
        let book = if seen.is_some() { PriceBook::load(&path)? } else { PriceBook::default() };
        Ok(Prices { path, inner: Mutex::new((book, seen)) })
    }

    /// The prices in force now.
    pub fn book(&self) -> PriceBook {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now = stamp(&self.path);
        if now != g.1 {
            g.1 = now;
            match now {
                None => g.0 = PriceBook::default(),
                Some(_) => match PriceBook::load(&self.path) {
                    Ok(b) => g.0 = b,
                    Err(e) => eprintln!("openhydra-agent: WARNING: {e}; keeping the prices that were in force"),
                },
            }
        }
        g.0.clone()
    }
}

/// How large a request a quote's `amount` is for, when the asker didn't say: a million tokens each
/// way, so the amount reads as the two prices added.
pub const QUOTE_BASIS_TOKENS: u64 = 1_000_000;

/// The x402 v2 `PaymentRequired` object for `model` (its name on the network) served by
/// `provider` (its libp2p id), at `price`.
///
/// `accepts` lists no way to pay: a seller that takes payment adds its channel offer to it
/// ([`offer_channels`]). (Until 19 Dec 2026 a seller that gave an address on Base had an x402 `upto`
/// entry on Base here; a buyer now ignores one from an older seller, [`read_quote`].) The per-token
/// prices are in the [`PRICING_EXTENSION`] extension, with `"settlement": "not-live"`, and
/// `amountFor` the request size `tokens` (input, output), or [`QUOTE_BASIS_TOKENS`] each way.
pub fn payment_required(provider: &str, model: &str, price: Price, tokens: Option<(u64, u64)>) -> Value {
    let (input, output) = tokens.unwrap_or((QUOTE_BASIS_TOKENS, QUOTE_BASIS_TOKENS));
    let accepts: Vec<Value> = Vec::new();
    json!({
        "x402Version": X402_VERSION,
        "error": "This model has a price. Payments aren't settled by this version of OpenHydra: the price is what the seller will charge once they are.",
        "resource": {
            "url": format!("openhydra://{provider}/v1/chat/completions?model={}", urlencode(model)),
            "description": format!("Answers from {model}, priced for each million tokens"),
            "mimeType": "application/json",
            "serviceName": "OpenHydra",
        },
        "accepts": accepts,
        "extensions": {
            PRICING_EXTENSION: {
                "info": {
                    "model": model,
                    "unit": UNIT,
                    "input": price.in_micros.to_string(),
                    "output": price.out_micros.to_string(),
                    "amountFor": { "inputTokens": input, "outputTokens": output },
                    "settlement": "not-live",
                },
                "schema": {
                    "type": "object",
                    "required": ["model", "unit", "input", "output"],
                    "properties": {
                        "model": { "type": "string" },
                        "unit": { "const": UNIT },
                        "input": { "type": "string", "pattern": "^[0-9]+$" },
                        "output": { "type": "string", "pattern": "^[0-9]+$" },
                        "settlement": { "enum": ["not-live", "live"] },
                    },
                },
            },
        },
    })
}

/// Percent-encode what isn't safe in a URL's query (model names carry `:` and `/`).
fn urlencode(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// What a buyer's node keeps of a quote, once checked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Quoted {
    pub price: Price,
    /// Whether the seller says payments are settled (`"live"`): it takes payment from channels.
    pub settlement_live: bool,
    /// The seller's x402 `batch-settlement` offer on Solana, when it takes payment from channels:
    /// what a buyer opens a channel with it under. Checked to be one this build takes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel_offer: Option<crate::paychan::wire::Requirements>,
    /// N2 (fix round 4): the seller says it takes cumulative vouchers ([`VOUCHERS_CUMULATIVE`]): any
    /// voucher above the one it holds, so each pays every answer its buyer accepted. A seller that
    /// doesn't (v0.4.0) takes exactly "what it counted + this charge".
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cumulative_vouchers: bool,
}

/// The value of the quote's `vouchers` field (in [`PRICING_EXTENSION`]'s `info`, outside the offer's
/// requirements, which a v0.4.0 seller compares exactly) by which a seller says it takes cumulative
/// vouchers (fix round 4, N2).
pub const VOUCHERS_CUMULATIVE: &str = "cumulative";

/// Add a seller's payment-channel offer to its quote (from [`payment_required`]): a
/// `batch-settlement` entry in `accepts`, and the price marked as settled (`"live"`).
pub fn offer_channels(quote: &mut Value, requirements: &crate::paychan::wire::Requirements) {
    if let Some(accepts) = quote.get_mut("accepts").and_then(Value::as_array_mut) {
        accepts.push(serde_json::to_value(requirements).expect("serializable"));
    }
    if let Some(info) = quote.pointer_mut(&format!("/extensions/{PRICING_EXTENSION}/info")) {
        info["settlement"] = "live".into();
        info["vouchers"] = VOUCHERS_CUMULATIVE.into();
    }
    quote["error"] = "This model has a price: answers are paid after each one from a payment channel (x402 batch-settlement on Solana).".into();
}

/// Read a quote another node sent: it must be x402 version 2 and carry sane prices for `model`.
/// Everything in it is the seller's own claim; nothing here trusts it beyond its shape.
pub fn read_quote(quote: &Value, model: &str) -> Option<Quoted> {
    if quote.get("x402Version")?.as_u64()? != X402_VERSION {
        return None;
    }
    let info = quote.get("extensions")?.get(PRICING_EXTENSION)?.get("info")?;
    if info.get("unit")?.as_str()? != UNIT || info.get("model")?.as_str()? != model {
        return None;
    }
    let micros = |k: &str| info.get(k)?.as_str()?.parse::<u64>().ok().filter(|v| *v <= MAX_PRICE_MICROS);
    let price = Price { in_micros: micros("input")?, out_micros: micros("output")? };
    if price.is_zero() {
        return None;
    }
    // Any other entry in `accepts` (an older seller's `upto` on Base, with its address) is ignored.
    let channel_offer = quote.get("accepts").and_then(Value::as_array).and_then(|a| {
        a.iter().find_map(|r| {
            let offer: crate::paychan::wire::Requirements = serde_json::from_value(r.clone()).ok()?;
            offer.check().ok().filter(|t| !t.server_signs)?;
            Some(offer)
        })
    });
    Some(Quoted { price, settlement_live: info.get("settlement").and_then(Value::as_str) == Some("live"), channel_offer, cumulative_vouchers: info.get("vouchers").and_then(Value::as_str) == Some(VOUCHERS_CUMULATIVE) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prices_are_exact_decimals_of_usdc() {
        for (text, micros) in [("0.10", 100_000), ("0.1", 100_000), ("2", 2_000_000), ("2.", 2_000_000), (".5", 500_000), ("0", 0), ("0.000001", 1), ("1000", 1_000_000_000), (" 0.25 ", 250_000), ("007.50", 7_500_000)] {
            assert_eq!(parse_usdc(text), Ok(micros), "{text}");
        }
        for bad in ["", ".", "abc", "-1", "+1", "1e3", "1,000", "0.0000001", "1 000", "1001", "0x10", "1.2.3", "٣"] {
            assert!(parse_usdc(bad).is_err(), "{bad:?}");
        }
        assert!(parse_usdc("0.0000001").unwrap_err().contains("six decimal places"));
        assert!(parse_usdc("1000.000001").unwrap_err().contains("more than 1,000 USDC"));
        for (micros, text) in [(100_000, "0.10"), (2_000_000, "2.00"), (1, "0.000001"), (0, "0.00"), (1_234_500, "1.2345"), (999_999_999, "999.999999")] {
            assert_eq!(format_usdc(micros), text);
            assert_eq!(parse_usdc(text), Ok(micros), "what is written reads back");
        }
        // A ceiling: tokens times price, in millionths, rounded up, never overflowing.
        let p = Price { in_micros: 100_000, out_micros: 400_000 };
        assert_eq!(p.ceiling_micros(1_000_000, 1_000_000), 500_000);
        assert_eq!(p.ceiling_micros(1_000, 500), 300, "0.0001 + 0.0002 USDC");
        assert_eq!(p.ceiling_micros(1, 0), 1, "a tenth of a micro rounds up to one");
        assert_eq!(p.ceiling_micros(0, 0), 0);
        assert_eq!(Price { in_micros: MAX_PRICE_MICROS, out_micros: MAX_PRICE_MICROS }.ceiling_micros(u64::MAX, u64::MAX), u64::MAX);
    }

    #[test]
    fn a_prices_file_is_checked_and_says_what_to_fix() {
        let good = r#"{"version":1,"models":{"qwen2.5:7b":{"in_per_mtok":"0.10","out_per_mtok":"0.40"},"free-one":{"in_per_mtok":"0","out_per_mtok":"0"}}}"#;
        let book = PriceBook::parse(good).unwrap();
        assert_eq!(book.price_of("qwen2.5:7b"), Some(Price { in_micros: 100_000, out_micros: 400_000 }));
        assert_eq!(book.price_of("free-one"), None, "zero both ways is no price");
        assert_eq!(book.price_of("unlisted"), None);
        // A version LM Studio named by itself has its model's price, unless it has one of its own.
        assert_eq!(book.price_of("qwen2.5:7b@q8_0"), book.price_of("qwen2.5:7b"));
        assert_eq!(book.price_of("unlisted@q8_0"), None);
        assert!(!book.is_empty());
        assert!(PriceBook::parse(r#"{"version":1}"#).unwrap().is_empty(), "no models: no prices");
        let with = |from: &str, to: &str| PriceBook::parse(&good.replace(from, to)).unwrap_err();
        assert!(with("\"version\":1", "\"version\":2").contains("version 2"));
        assert!(with("\"0.10\"", "\"ten cents\"").contains("qwen2.5:7b: input price"));
        assert!(with("\"0.40\"", "\"5000\"").contains("output price"));
        assert!(with("\"models\"", "\"modles\"").contains("unknown field"));
        assert!(with("\"in_per_mtok\":\"0.10\"", "\"in_per_mtok\":\"0.10\",\"note\":1").contains("unknown field"));
        assert!(PriceBook::parse("{").unwrap_err().contains("isn't valid"));
    }

    /// A file an earlier build wrote may still name an address on Base (`pay_to`), well formed or
    /// not: it loads, at start and when re-read, the address plays no part, and writing the file
    /// again leaves it out.
    #[test]
    fn an_old_prices_file_with_an_address_still_loads_and_the_address_is_dropped() {
        let models = r#""models":{"m":{"in_per_mtok":"0.10","out_per_mtok":"0.40"}}"#;
        let price = Price { in_micros: 100_000, out_micros: 400_000 };
        for old in [r#""0x209693Bc6afc0C5328bA36FaF03C514EF312287C""#, r#""sam.eth""#, r#""0x1234""#, r#""""#, "null", "42", r#"{"chain":"base"}"#] {
            let text = format!(r#"{{"version":1,"pay_to":{old},{models}}}"#);
            let book = PriceBook::parse(&text).unwrap_or_else(|e| panic!("pay_to {old}: {e}"));
            assert_eq!(book.price_of("m"), Some(price), "pay_to {old}");
            assert_eq!(book, PriceBook::parse(&format!("{{\"version\":1,{models}}}")).unwrap(), "the address plays no part");
            // The agent starts on it, and takes it up when re-read.
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("prices.json");
            std::fs::write(&path, &text).unwrap();
            let p = Prices::start(path.clone()).unwrap_or_else(|e| panic!("pay_to {old}: {e}"));
            assert_eq!(p.book().price_of("m"), Some(price));
            // The quote is the one any seller gives: no way to pay listed.
            assert_eq!(payment_required("p", "m", p.book().price_of("m").unwrap(), None)["accepts"], serde_json::json!([]));
            // Written again, it is gone.
            let file: PriceFile = serde_json::from_str(&text).unwrap();
            let written = serde_json::to_string(&file).unwrap();
            assert!(!written.contains("pay_to"), "{written}");
            assert_eq!(serde_json::from_str::<PriceFile>(&written).unwrap(), file);
        }
        // Any other unknown field is still refused, as before.
        assert!(PriceBook::parse(&format!(r#"{{"version":1,"pay_too":"x",{models}}}"#)).unwrap_err().contains("unknown field"));
    }

    #[test]
    fn prices_are_re_read_and_a_bad_edit_keeps_the_ones_in_force() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("prices.json");
        let p = Prices::start(path.clone()).unwrap();
        assert!(p.book().is_empty(), "no file: no prices");
        std::fs::write(&path, r#"{"version":1,"models":{"m":{"in_per_mtok":"1","out_per_mtok":"2"}}}"#).unwrap();
        assert_eq!(p.book().price_of("m"), Some(Price { in_micros: 1_000_000, out_micros: 2_000_000 }));
        std::fs::write(&path, "{ broken").unwrap();
        assert_eq!(p.book().price_of("m"), Some(Price { in_micros: 1_000_000, out_micros: 2_000_000 }), "a bad edit changes nothing");
        std::fs::write(&path, r#"{"version":1,"models":{"m":{"in_per_mtok":"3","out_per_mtok":"4.5"}}}"#).unwrap();
        assert_eq!(p.book().price_of("m").unwrap().out_micros, 4_500_000);
        std::fs::remove_file(&path).unwrap();
        assert!(p.book().is_empty(), "the file removed: no prices");
        // A file that is there and broken stops the start.
        std::fs::write(&path, "{").unwrap();
        assert!(Prices::start(path).is_err());
    }

    #[test]
    fn a_quote_is_an_x402_v2_payment_required_and_reads_back() {
        let price = Price { in_micros: 100_000, out_micros: 400_000 };
        let q = payment_required("12D3KooWProvider", "qwen2.5:7b", price, None);
        // The shape the specification gives (section 5.1): version, resource, accepts, extensions.
        assert_eq!(q["x402Version"], 2);
        assert!(q["resource"]["url"].as_str().unwrap().starts_with("openhydra://12D3KooWProvider/v1/chat/completions?model=qwen2.5%3A7b"));
        // No way to pay is listed: a seller that takes payment adds its channel offer.
        assert_eq!(q["accepts"], serde_json::json!([]));
        let ext = &q["extensions"][PRICING_EXTENSION];
        assert!(ext["info"].is_object() && ext["schema"].is_object(), "an extension has info and schema");
        assert_eq!(ext["info"]["settlement"], "not-live", "this build settles nothing, and says so");
        assert_eq!(ext["info"]["amountFor"], serde_json::json!({ "inputTokens": 1_000_000, "outputTokens": 1_000_000 }));
        assert_eq!(read_quote(&q, "qwen2.5:7b"), Some(Quoted { price, settlement_live: false, channel_offer: None, cumulative_vouchers: false }));
        assert_eq!(payment_required("p", "m", price, Some((2_000, 1_000)))["extensions"][PRICING_EXTENSION]["info"]["amountFor"]["inputTokens"], 2_000);
        let q = payment_required("p", "m", price, None);
        assert_eq!(read_quote(&q, "m"), Some(Quoted { price, settlement_live: false, channel_offer: None, cumulative_vouchers: false }));
        // An older seller's quote, with an x402 `upto` entry on Base naming its address (as this
        // module wrote one until 19 Dec 2026), still reads: the price is kept, the entry ignored.
        let mut older = q.clone();
        older["accepts"] = serde_json::json!([{ "scheme": "upto", "network": "eip155:8453", "amount": "500000", "asset": "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913", "payTo": "0x209693Bc6afc0C5328bA36FaF03C514EF312287C", "maxTimeoutSeconds": 3600, "extra": { "name": "USD Coin", "version": "2" } }]);
        assert_eq!(read_quote(&older, "m"), Some(Quoted { price, settlement_live: false, channel_offer: None, cumulative_vouchers: false }));
        // ... and beside a channel offer, the channel offer is what is kept.
        let offer = crate::paychan::wire::tests::offer(0);
        offer_channels(&mut older, &offer);
        assert_eq!(read_quote(&older, "m"), Some(Quoted { price, settlement_live: true, channel_offer: Some(offer), cumulative_vouchers: true }));
        // What a buyer refuses to read: another version, another model, a silly price, free.
        let mut bad = q.clone();
        bad["x402Version"] = 1.into();
        assert_eq!(read_quote(&bad, "m"), None);
        assert_eq!(read_quote(&q, "other-model"), None, "a quote is for the model it names");
        let mut bad = q.clone();
        bad["extensions"][PRICING_EXTENSION]["info"]["input"] = "99999999999999".into();
        assert_eq!(read_quote(&bad, "m"), None);
        let mut bad = q.clone();
        bad["extensions"][PRICING_EXTENSION]["info"]["input"] = 100000.into();
        assert_eq!(read_quote(&bad, "m"), None, "prices are text, as x402 writes amounts");
        assert_eq!(read_quote(&payment_required("p", "m", Price::default(), None), "m"), None);
        assert_eq!(read_quote(&serde_json::json!("x"), "m"), None);
    }

    fn receipt(model: &str, tokens: u64, completion: u64, price: Option<Price>) -> openhydra_protocol::receipts::ReceiptPayload {
        let key = |n: u8| ed25519_dalek::SigningKey::from_bytes(&[n; 32]).verifying_key().to_bytes();
        let priced = price.map(|x| openhydra_protocol::receipts::PricedCharge {
            in_per_mtok: x.in_micros,
            out_per_mtok: x.out_micros,
            charge: x.charge(tokens - completion, completion).unwrap(),
            channel: [7; 32],
            voucher: [9; 64],
        });
        let mut p = openhydra_protocol::receipts::payload_from_bytes(&key(9), &key(7), model, tokens, &[1; 16], 1, Some(completion), "", priced.map(|x| x.charge), None, None).unwrap();
        p.priced = priced;
        p
    }

    #[test]
    fn a_receipts_charge_is_a_quotes_ceiling() {
        let price = Price { in_micros: 100_000, out_micros: 400_000 };
        assert_eq!(price.charge(1_234, 567), Some(351));
        assert_eq!(price.charge(1_234, 567), Some(price.ceiling_micros(1_234, 567)), "one figure");
        assert_eq!(receipt("m", 1_801, 567, Some(price)).check_pricing(), Ok(()));
        assert_eq!(Price::default().charge(1, 1), None, "a free model has no priced receipt");
    }

    /// Fix round 3: the one charge both sides bill a priced channel answer with: its input as the
    /// engine counted it, cut to the request's bound, or the bound without a count (a price on
    /// input); and what a buyer may pay below the bill and have forgiven.
    #[test]
    fn both_sides_charge_an_answer_alike_and_forgive_only_a_few_tokens() {
        let price = Price { in_micros: 1_000_000, out_micros: 2_000_000 };
        assert_eq!(price.answer_charge(Some(2), 2_070, 50), Some(102));
        assert_eq!(price.answer_charge(Some(1_000_000), 2_070, 50), Some(2_170), "a count over the bound is cut to it");
        assert_eq!(price.answer_charge(None, 2_070, 50), Some(2_170), "no count: the bound");
        let output_only = Price { in_micros: 0, out_micros: 2_000_000 };
        assert_eq!(output_only.charged_input(None, 2_070), 0);
        assert_eq!(output_only.answer_charge(None, 2_070, 50), Some(100));
        // 16 output tokens at 2.00 a million (32) and 2 for rounding.
        assert_eq!(price.forgiven(), 34);
        assert_eq!(Price { in_micros: 100_000, out_micros: 400_000 }.forgiven(), 9);
    }

    #[test]
    fn a_quote_carries_the_sellers_channel_offer() {
        use crate::paychan::{svm, wire};
        let price = Price { in_micros: 100_000, out_micros: 400_000 };
        let offer = wire::tests::offer(0);
        let mut q = payment_required("p", "m", price, None);
        offer_channels(&mut q, &offer);
        let read = read_quote(&q, "m").unwrap();
        assert!(read.settlement_live);
        assert_eq!(read.channel_offer, Some(offer.clone()));
        // N2 (fix round 4): it says it takes cumulative vouchers, outside the offer itself (which a
        // v0.4.0 buyer sends back to be compared exactly); a v0.4.0 seller's quote doesn't.
        assert!(read.cumulative_vouchers);
        assert_eq!(q["extensions"][PRICING_EXTENSION]["info"]["vouchers"], VOUCHERS_CUMULATIVE);
        let mut old = q.clone();
        old["extensions"][PRICING_EXTENSION]["info"].as_object_mut().unwrap().remove("vouchers");
        assert!(!read_quote(&old, "m").unwrap().cumulative_vouchers);
        assert_eq!(read_quote(&old, "m").unwrap().channel_offer, Some(offer.clone()), "an older seller's offer is still read");
        // An offer this build doesn't take (the seller signing vouchers, another scheme) isn't kept.
        let mut server = offer.clone();
        server.extra.voucher_signer = Some("server".into());
        server.extra.operator = Some(svm::USDC_DEVNET.into());
        let mut other = offer;
        other.scheme = "exact".into();
        for bad in [server, other] {
            let mut q = payment_required("p", "m", price, None);
            offer_channels(&mut q, &bad);
            assert_eq!(read_quote(&q, "m").unwrap().channel_offer, None);
        }
    }
}
