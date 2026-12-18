//! A card's **preview summary**: a short, signed, public part of a shared card link,
//! `https://openhydra.co/c/<summary>#<card>` (design `docs/plans-2026-12-09/card-preview-function-design.md`,
//! Part 2 §1 and Part 3). The website draws a link preview from it without ever seeing the card,
//! which stays after the `#`.
//!
//! Byte for byte the format of the website's reference (`openhydra-landing/card-preview/summary.js`):
//!
//! ```text
//! u8 version (1) | u8 flags | 32 public key | 16 card hash | [u64 expires_at] | [u64 rate_in, u64 rate_out]
//! | u8 len, name | u8 len, maker | 64 signature
//! flags: bits 0-1 reach (0 public, 1 group, 2 holder; 3 refused), bit 2 uncensored, bit 3 nsfw,
//!        bits 4-5 price (0 free, 1 amount, 2 paid without an amount, 3 not shown), bit 6 expiry stated,
//!        bit 7 must be 0
//! ```
//! Integers big-endian, at most 2^53 - 1 (what JavaScript can represent). The signature is Ed25519 by the card's own key over
//! `"openhydra-card-summary-v1\n"` followed by every byte before it. Encoded as base64url without
//! padding (one spelling per summary: a decoder refuses non-zero unused bits).
//!
//! **What it can never carry:** a holder card's secret, a group's key or name, peer ids or addresses
//! (only the card's public key), the region, a description. A group card's summary never carries a
//! price (kind 3).

use sha2::{Digest, Sha256};

use crate::card::{card_canonical_bytes, Card, CardError, PricingMode};

/// The format's version.
pub const SUMMARY_VERSION: u8 = 1;
/// The signature's domain (differs from the card's, so neither signature passes as the other).
pub const SUMMARY_DOMAIN: &str = "openhydra-card-summary-v1\n";
/// The longest valid summary, encoded (332 bytes).
pub const MAX_ENCODED: usize = 443;
/// The shortest valid summary, encoded (117 bytes).
pub const MIN_ENCODED: usize = 156;
const NAME_MAX: usize = 128;
/// The largest number a summary carries (2^53 - 1): the website's JavaScript can't represent more.
pub const MAX_NUMBER: u64 = (1 << 53) - 1;
const MAKER_MAX: usize = 64;
/// The price unit a stated amount must be in (micro-USDC per million tokens).
pub const AMOUNT_UNIT: &str = "usdc_micros_per_mtok";

/// Who can use the card's model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    Public = 0,
    Group = 1,
    Holder = 2,
}

/// What the summary says of the price.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriceKind {
    Free = 0,
    /// An amount is stated (`rate_in`, `rate_out`).
    Amount = 1,
    /// Paid, with no amount the summary can show.
    Paid = 2,
    /// Not shown: every group card, and ad-supported or unknown pricing.
    Hidden = 3,
}

/// A summary's fields (what the picture and the tags show, plus what binds it to its card).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SummaryFields {
    pub reach: Reach,
    pub uncensored: bool,
    pub nsfw: bool,
    pub price: PriceKind,
    /// Micro-USDC per million input tokens (only for [`PriceKind::Amount`]).
    pub rate_in: u64,
    pub rate_out: u64,
    pub public_key: [u8; 32],
    /// The first 16 bytes of SHA-256 over the card's signed bytes.
    pub card_hash: [u8; 16],
    /// Milliseconds; 0 = not stated.
    pub expires_at: u64,
    /// The card's model name.
    pub name: String,
    /// A Hugging Face organisation (which logo), or empty. The signer's statement.
    pub maker: String,
}

fn bad(s: &str) -> CardError {
    CardError::Malformed(format!("summary: {s}"))
}

/// The card's model-name rule (as `is_valid_model_id`).
fn name_ok(s: &str) -> bool {
    s.len() <= NAME_MAX && openhydra_protocol::model_id::is_valid_model_id(s)
}

/// Empty, or a Hugging Face organisation name: `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`.
pub fn maker_ok(s: &str) -> bool {
    let b = s.as_bytes();
    s.is_empty() || (b.len() <= MAKER_MAX && b[0].is_ascii_alphanumeric() && b.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-')))
}

/// The first 16 bytes of SHA-256 over `card`'s signed bytes.
pub fn card_hash(card: &Card) -> [u8; 16] {
    let d = Sha256::digest(card_canonical_bytes(card));
    let mut out = [0u8; 16];
    out.copy_from_slice(&d[..16]);
    out
}

/// The fields of `card`'s summary, with `maker` (the app's statement: it isn't in the card).
pub fn fields_of_card(card: &Card, maker: &str) -> Result<SummaryFields, CardError> {
    let reach = if card.is_holder() {
        Reach::Holder
    } else if card.is_private() {
        Reach::Group
    } else {
        Reach::Public
    };
    let (mut price, mut rate_in, mut rate_out) = (PriceKind::Hidden, 0, 0);
    if reach != Reach::Group {
        match (card.pricing_mode, &card.rate_card) {
            (PricingMode::Reciprocal, _) => price = PriceKind::Free,
            (PricingMode::Paid, Some(r)) if r.unit == AMOUNT_UNIT => {
                price = PriceKind::Amount;
                rate_in = r.in_per_mtok;
                rate_out = r.out_per_mtok;
            }
            (PricingMode::Paid, _) => price = PriceKind::Paid,
            _ => {}
        }
    }
    let pk = hex::decode(&card.public_key).map_err(|_| bad("the card's public key"))?;
    let public_key: [u8; 32] = pk.as_slice().try_into().map_err(|_| bad("the card's public key"))?;
    Ok(SummaryFields {
        reach,
        uncensored: card.aup_flags.uncensored,
        nsfw: card.aup_flags.nsfw,
        price,
        rate_in,
        rate_out,
        public_key,
        card_hash: card_hash(card),
        expires_at: card.expires_at,
        name: card.model_id.clone(),
        maker: maker.to_string(),
    })
}

/// The bytes before the signature. Refuses anything the layout can't carry.
pub fn summary_body(f: &SummaryFields) -> Result<Vec<u8>, CardError> {
    if f.reach == Reach::Group && f.price != PriceKind::Hidden {
        return Err(bad("a group card's summary never carries a price"));
    }
    if !name_ok(&f.name) {
        return Err(bad("the name breaks the model-name rules"));
    }
    if !maker_ok(&f.maker) {
        return Err(bad("the maker must be a Hugging Face organisation name"));
    }
    if f.expires_at > MAX_NUMBER || (f.price == PriceKind::Amount && (f.rate_in > MAX_NUMBER || f.rate_out > MAX_NUMBER)) {
        return Err(bad("a number above 2^53 - 1"));
    }
    let flags = f.reach as u8
        | if f.uncensored { 4 } else { 0 }
        | if f.nsfw { 8 } else { 0 }
        | ((f.price as u8) << 4)
        | if f.expires_at != 0 { 64 } else { 0 };
    let mut out = vec![SUMMARY_VERSION, flags];
    out.extend_from_slice(&f.public_key);
    out.extend_from_slice(&f.card_hash);
    if f.expires_at != 0 {
        out.extend_from_slice(&f.expires_at.to_be_bytes());
    }
    if f.price == PriceKind::Amount {
        out.extend_from_slice(&f.rate_in.to_be_bytes());
        out.extend_from_slice(&f.rate_out.to_be_bytes());
    }
    out.push(f.name.len() as u8);
    out.extend_from_slice(f.name.as_bytes());
    out.push(f.maker.len() as u8);
    out.extend_from_slice(f.maker.as_bytes());
    Ok(out)
}

/// What the signature covers: the domain, then the body.
pub fn signed_bytes(body: &[u8]) -> Vec<u8> {
    let mut v = SUMMARY_DOMAIN.as_bytes().to_vec();
    v.extend_from_slice(body);
    v
}

fn b64(data: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(data)
}

/// Sign `f` with `keypair` (which must be the key `f.public_key` names) and encode it.
pub fn sign_fields(f: &SummaryFields, keypair: &libp2p::identity::Keypair) -> Result<String, CardError> {
    let ed = keypair.public().try_into_ed25519().map_err(|_| CardError::Crypto("not an ed25519 key".into()))?;
    if ed.to_bytes() != f.public_key {
        return Err(bad("the key isn't the card's"));
    }
    let body = summary_body(f)?;
    let sig = keypair.sign(&signed_bytes(&body)).map_err(|e| CardError::Crypto(format!("sign failed: {e}")))?;
    let mut all = body;
    all.extend_from_slice(&sig);
    Ok(b64(&all))
}

/// The summary of `card` (made with `keypair`, the card's own key) with `maker`.
pub fn sign_summary(card: &Card, maker: &str, keypair: &libp2p::identity::Keypair) -> Result<String, CardError> {
    sign_fields(&fields_of_card(card, maker)?, keypair)
}

/// Decode a summary without checking its signature: the fields, the body and the signature.
pub fn decode_summary(s: &str) -> Result<(SummaryFields, Vec<u8>, [u8; 64]), CardError> {
    use base64::Engine;
    if s.len() < MIN_ENCODED || s.len() > MAX_ENCODED {
        return Err(bad("wrong length"));
    }
    let b = base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(s).map_err(|_| bad("not base64url"))?;
    let p = std::cell::Cell::new(0usize);
    let need = |n: usize| -> Result<std::ops::Range<usize>, CardError> {
        let at = p.get();
        if at + n > b.len() {
            return Err(bad("truncated"));
        }
        p.set(at + n);
        Ok(at..at + n)
    };
    if b[need(1)?][0] != SUMMARY_VERSION {
        return Err(bad("unknown version"));
    }
    let flags = b[need(1)?][0];
    if flags & 128 != 0 || flags & 3 == 3 {
        return Err(bad("flags"));
    }
    let reach = [Reach::Public, Reach::Group, Reach::Holder][(flags & 3) as usize];
    let price = [PriceKind::Free, PriceKind::Amount, PriceKind::Paid, PriceKind::Hidden][((flags >> 4) & 3) as usize];
    let public_key: [u8; 32] = b[need(32)?].try_into().expect("32");
    let card_hash: [u8; 16] = b[need(16)?].try_into().expect("16");
    let u64_at = |r: std::ops::Range<usize>| -> Result<u64, CardError> {
        let n = u64::from_be_bytes(b[r].try_into().expect("8"));
        if n > MAX_NUMBER {
            return Err(bad("number too large"));
        }
        Ok(n)
    };
    let expires_at = if flags & 64 != 0 { u64_at(need(8)?)? } else { 0 };
    if flags & 64 != 0 && expires_at == 0 {
        return Err(bad("zero expiry"));
    }
    let (rate_in, rate_out) = if price == PriceKind::Amount { (u64_at(need(8)?)?, u64_at(need(8)?)?) } else { (0, 0) };
    if reach == Reach::Group && price != PriceKind::Hidden {
        return Err(bad("a group summary shows no price"));
    }
    let nl = b[need(1)?][0] as usize;
    let name = String::from_utf8(b[need(nl)?].to_vec()).map_err(|_| bad("name"))?;
    let ml = b[need(1)?][0] as usize;
    let maker = String::from_utf8(b[need(ml)?].to_vec()).map_err(|_| bad("maker"))?;
    if !name_ok(&name) || !maker_ok(&maker) {
        return Err(bad("bad name or maker"));
    }
    let body_end = p.get();
    let sig: [u8; 64] = b[need(64)?].try_into().expect("64");
    if p.get() != b.len() {
        return Err(bad("trailing bytes"));
    }
    let f = SummaryFields { reach, uncensored: flags & 4 != 0, nsfw: flags & 8 != 0, price, rate_in, rate_out, public_key, card_hash, expires_at, name, maker };
    Ok((f, b[..body_end].to_vec(), sig))
}

/// Decode a summary and check its signature by the key it names.
pub fn verify_summary(s: &str) -> Result<SummaryFields, CardError> {
    let (f, body, sig) = decode_summary(s)?;
    // Strict, and never a small-order key (as everywhere else in this crate).
    let pk = ed25519_dalek::VerifyingKey::from_bytes(&f.public_key).map_err(|_| bad("public key"))?;
    if pk.is_weak() {
        return Err(bad("public key"));
    }
    if pk.verify_strict(&signed_bytes(&body), &ed25519_dalek::Signature::from_bytes(&sig)).is_err() {
        return Err(CardError::BadSignature);
    }
    Ok(f)
}

/// The fields of a verified summary that differ from `card`'s (the maker isn't compared): empty
/// when the summary belongs to the card.
pub fn mismatches(f: &SummaryFields, card: &Card) -> Vec<&'static str> {
    let Ok(w) = fields_of_card(card, &f.maker) else { return vec!["publicKey"] };
    let mut out = Vec::new();
    for (name, same) in [
        ("publicKey", w.public_key == f.public_key),
        ("cardHash", w.card_hash == f.card_hash),
        ("name", w.name == f.name),
        ("reach", w.reach == f.reach),
        ("price", w.price == f.price),
        ("rateIn", w.rate_in == f.rate_in),
        ("rateOut", w.rate_out == f.rate_out),
        ("expiresAt", w.expires_at == f.expires_at),
        ("uncensored", w.uncensored == f.uncensored),
        ("nsfw", w.nsfw == f.nsfw),
    ] {
        if !same {
            out.push(name);
        }
    }
    out
}

/// The web address a card is shared as: `https://openhydra.co/c/<summary>#<magnet>` with a summary,
/// `https://openhydra.co/card#<magnet>` without one.
pub fn web_link(summary: Option<&str>, magnet: &str) -> String {
    match summary {
        Some(s) => format!("https://openhydra.co/c/{s}#{magnet}"),
        None => format!("https://openhydra.co/card#{magnet}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED: [u8; 32] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31];
    const PUB: &str = "03a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc8664125531b8";
    const HASH: &str = "00112233445566778899aabbccddeeff";

    fn kp(seed: [u8; 32]) -> libp2p::identity::Keypair {
        libp2p::identity::Keypair::ed25519_from_bytes(seed).unwrap()
    }

    fn arr<const N: usize>(h: &str) -> [u8; N] {
        hex::decode(h).unwrap().try_into().unwrap()
    }

    fn fields(reach: Reach, price: PriceKind, rate_in: u64, rate_out: u64, expires_at: u64, name: &str, maker: &str) -> SummaryFields {
        SummaryFields { reach, uncensored: false, nsfw: false, price, rate_in, rate_out, public_key: arr(PUB), card_hash: arr(HASH), expires_at, name: name.into(), maker: maker.into() }
    }

    /// The website's test vectors (openhydra-landing/card-preview/test-vectors.json), frozen.
    fn vectors() -> Vec<(&'static str, SummaryFields, &'static str, &'static str, &'static str)> {
        vec![
            (
                "public-paid",
                fields(Reach::Public, PriceKind::Amount, 100_000, 300_000, 1_799_366_400_000, "qwen2.5:0.5b", "Qwen"),
                "015003a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc8664125531b800112233445566778899aabbccddeeff000001a2f298580000000000000186a000000000000493e00c7177656e322e353a302e3562045177656e",
                "79801fe1ad29a5d169ffc788fa3aeba2864dad16cb63667e0e1157a3dde81adc96b29a7cfff89bb20af1647e9e21e00fce9bdfac2cb5eb47f056d1401a320b0d",
                "AVADoQe_884Qvh1w3RjnS8CZZ-TWMJulDV8d3IZkElUxuAARIjNEVWZ3iJmqu8zd7v8AAAGi8phYAAAAAAAAAYagAAAAAAAEk-AMcXdlbjIuNTowLjViBFF3ZW55gB_hrSml0Wn_x4j6Ouuihk2tFstjZn4OEVej3ega3Jaymnz_-JuyCvFkfp4h4A_Om9-sLLXrR_BW0UAaMgsN",
            ),
            (
                "group",
                fields(Reach::Group, PriceKind::Hidden, 0, 0, 1_811_808_000_000, "FLUX.1-schnell", "black-forest-labs"),
                "017103a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc8664125531b800112233445566778899aabbccddeeff000001a5d82c18000e464c55582e312d7363686e656c6c11626c61636b2d666f726573742d6c616273",
                "ca078b76633f1695e6ca9e390917300ebaa9fc1bf883d76e898ba0449959c994328437e568357a5e8b82bff81228f16439523e3237c4afa82b393949be00320b",
                "AXEDoQe_884Qvh1w3RjnS8CZZ-TWMJulDV8d3IZkElUxuAARIjNEVWZ3iJmqu8zd7v8AAAGl2CwYAA5GTFVYLjEtc2NobmVsbBFibGFjay1mb3Jlc3QtbGFic8oHi3ZjPxaV5sqeOQkXMA66qfwb-IPXbomLoESZWcmUMoQ35Wg1el6Lgr_4EijxZDlSPjI3xK-oKzk5Sb4AMgs",
            ),
            (
                "holder-free-no-expiry",
                fields(Reach::Holder, PriceKind::Free, 0, 0, 0, "qwen2.5-coder:7b", ""),
                "010203a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc8664125531b800112233445566778899aabbccddeeff107177656e322e352d636f6465723a376200",
                "e1e1a494ede3400f7a96589d61c465e748b7435f3cb37814fec176d5b20ad50a67c2b223cb0e55b26a5ac891bb3b06b08fa780930eac7826942af0bb8f52860f",
                "AQIDoQe_884Qvh1w3RjnS8CZZ-TWMJulDV8d3IZkElUxuAARIjNEVWZ3iJmqu8zd7v8QcXdlbjIuNS1jb2Rlcjo3YgDh4aSU7eNAD3qWWJ1hxGXnSLdDXzyzeBT-wXbVsgrVCmfCsiPLDlWyalrIkbs7BrCPp4CTDqx4JpQq8LuPUoYP",
            ),
        ]
    }

    #[test]
    fn the_websites_vectors_are_reproduced_byte_for_byte() {
        let k = kp(SEED);
        assert_eq!(hex::encode(k.public().try_into_ed25519().unwrap().to_bytes()), PUB);
        for (name, f, body, sig, summary) in vectors() {
            assert_eq!(hex::encode(summary_body(&f).unwrap()), body, "{name}: body");
            let s = sign_fields(&f, &k).unwrap();
            assert_eq!(s, summary, "{name}: summary");
            let (back, b, g) = decode_summary(summary).unwrap();
            assert_eq!((back, hex::encode(b), hex::encode(g)), (f.clone(), body.to_string(), sig.to_string()), "{name}: decode");
            verify_summary(summary).unwrap();
            assert_eq!(summary.len(), match name { "public-paid" => 208, "group" => 207, _ => 176 });
        }
    }

    /// The vector built from the frozen schema-1 card (S1_MAGNET in card.rs's tests), maker `Qwen`.
    #[test]
    fn the_frozen_schema_1_card_gives_the_websites_body() {
        let card = Card::from_magnet(crate::card::tests_support::S1_MAGNET).unwrap();
        assert_eq!(hex::encode(card_hash(&card)), "f2cb21bf8dbd83d16f7c900a444d7a30");
        let f = fields_of_card(&card, "Qwen").unwrap();
        assert_eq!(
            hex::encode(summary_body(&f).unwrap()),
            "0140ea4a6c63e29c520abef5507b132ec5f9954776aebebe7b92421eea691446d22cf2cb21bf8dbd83d16f7c900a444d7a30000003a3529440000c7177656e322e353a302e3562045177656e"
        );
        // Its key is the test key (seed of sevens): the whole summary, frozen for the website's test.
        let s = sign_summary(&card, "Qwen", &kp([7u8; 32])).unwrap();
        assert_eq!(s, S1_SUMMARY);
        assert!(mismatches(&verify_summary(&s).unwrap(), &card).is_empty());
        // Another card's key can't make it.
        assert!(sign_summary(&card, "Qwen", &kp([8u8; 32])).is_err());
    }

    const S1_SUMMARY: &str = "AUDqSmxj4pxSCr71UHsTLsX5lUd2rr6-e5JCHuppFEbSLPLLIb-NvYPRb3yQCkRNejAAAAOjUpRAAAxxd2VuMi41OjAuNWIEUXdlbmk5JuLq--I-w5OKQNJYzJbF8FUWYNiWTASEiQs2k24v8z-IvrpZpq1-sRd0lODbxlC3on2GWdbCd6LlXmrWDQk";

    #[test]
    fn any_change_breaks_the_signature_and_bad_forms_are_refused() {
        let (_, _, _, _, summary) = vectors().remove(0);
        let raw = {
            use base64::Engine;
            base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(summary).unwrap()
        };
        // Flip each byte of the body (not the signature): either malformed, or a bad signature.
        for i in 0..raw.len() - 64 {
            let mut m = raw.clone();
            m[i] ^= 0x01;
            assert!(verify_summary(&b64(&m)).is_err(), "byte {i}");
        }
        // Non-canonical spelling (non-zero unused bits) is refused: the group vector (207 characters)
        // ends in a character with 2 unused bits.
        const ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let group = vectors().remove(1).4;
        assert_eq!(group.len() % 4, 3);
        let mut s = group.to_string();
        let last = s.pop().unwrap();
        let v = ALPHA.find(last).unwrap();
        assert_eq!(v & 3, 0);
        s.push(ALPHA.as_bytes()[v | 1] as char);
        assert!(decode_summary(&s).is_err(), "one spelling per summary");
        assert!(decode_summary(group).is_ok());
        // Too short / too long.
        assert!(decode_summary("AAAA").is_err());
        assert!(decode_summary(&"A".repeat(MAX_ENCODED + 1)).is_err());
        // A group summary with a price can't be made.
        let mut g = vectors().remove(1).1;
        g.price = PriceKind::Amount;
        assert!(summary_body(&g).is_err());
        // Maker rule.
        for bad_maker in ["-x", "a b", "a/b", &"a".repeat(65)] {
            let mut f = vectors().remove(0).1;
            f.maker = bad_maker.to_string();
            assert!(summary_body(&f).is_err(), "{bad_maker}");
        }
    }

    /// Part 2 §3: what a summary can never carry. A holder card's seed and a group's key are not in
    /// its bytes; a priced group card's summary has no price; the content flags are carried.
    #[test]
    fn a_summary_carries_no_secret_no_group_key_and_no_group_price() {
        use crate::card::{sign_card, CardLink, HolderSecret, RateCard};
        let k = kp([7u8; 32]);
        let mut base = Card::new_unsigned("x", "qwen2.5:0.5b", 1_765_000_000_000, 4_000_000_000_000);
        base.capability.modalities = vec!["text".into()];
        // Holder card.
        let secret = HolderSecret::from_seed([9u8; 32]);
        let mut h = base.clone();
        h.holder_key = secret.public_key_hex();
        h.aup_flags.uncensored = true;
        let h = sign_card(h, &k).unwrap();
        let link = CardLink { card: h.clone(), holder_secret: Some(secret) }.to_magnet().unwrap();
        let file: serde_json::Value = serde_json::from_str(&CardLink::parse(&link).unwrap().to_file_json().unwrap()).unwrap();
        let seed_b64 = file["holder_secret"].as_str().unwrap().to_string();
        let s = sign_summary(&h, "Qwen", &k).unwrap();
        let bytes = {
            use base64::Engine;
            base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(&s).unwrap()
        };
        assert!(!s.contains(&seed_b64));
        assert!(!bytes.windows(32).any(|w| w == [9u8; 32]), "the seed's bytes are not in it");
        let f = verify_summary(&s).unwrap();
        assert_eq!((f.reach, f.uncensored), (Reach::Holder, true), "the flags are carried");
        // A priced group card.
        let group_key = "ab".repeat(32);
        let mut g = base.clone();
        g.swarm_public_key = group_key.clone();
        g.pricing_mode = PricingMode::Paid;
        g.rate_card = Some(RateCard { in_per_mtok: 123_456, out_per_mtok: 654_321, unit: AMOUNT_UNIT.into() });
        let g = sign_card(g, &k).unwrap();
        let s = sign_summary(&g, "", &k).unwrap();
        let bytes = {
            use base64::Engine;
            base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(&s).unwrap()
        };
        let f = verify_summary(&s).unwrap();
        assert_eq!((f.reach, f.price, f.rate_in, f.rate_out), (Reach::Group, PriceKind::Hidden, 0, 0));
        assert!(!bytes.windows(32).any(|w| w == [0xab; 32]), "the group's key is not in it");
        assert!(!bytes.windows(8).any(|w| w == 123_456u64.to_be_bytes() || w == 654_321u64.to_be_bytes()), "no price");
        assert!(!s.contains(&group_key));
    }

    /// Rust-made summaries for the website's test (keys made here), printed for the cross-check:
    /// `cargo test -p openhydra-network --lib card_summary::tests::print_summaries_for_the_website -- --nocapture`.
    #[test]
    fn print_summaries_for_the_website() {
        let cases = [
            ([42u8; 32], fields(Reach::Public, PriceKind::Free, 0, 0, 1_802_000_000_000, "llama3.2:3b", "meta-llama")),
            ([43u8; 32], fields(Reach::Public, PriceKind::Paid, 0, 0, 1_803_000_000_000, "gemma3:4b", "google")),
            ([44u8; 32], fields(Reach::Holder, PriceKind::Amount, 50_000, 150_000, 1_804_000_000_000, "deepseek-r1:7b", "deepseek-ai")),
        ];
        for (seed, mut f) in cases {
            let k = kp(seed);
            f.public_key = k.public().try_into_ed25519().unwrap().to_bytes();
            let s = sign_fields(&f, &k).unwrap();
            verify_summary(&s).unwrap();
            println!("RUST-SUMMARY seed={} name={} summary={}", hex::encode(seed), f.name, s);
        }
    }

    /// Review 1 (preview), L2: numbers the website's JavaScript can't represent (2^53 and above)
    /// are refused on both sides, so Rust never makes or accepts a summary the site refuses.
    #[test]
    fn numbers_of_two_to_the_53_or_more_are_refused() {
        let k = kp(SEED);
        let limit = (1u64 << 53) - 1;
        let mut ok = vectors().remove(0).1;
        ok.expires_at = limit;
        ok.rate_in = limit;
        assert!(sign_fields(&ok, &k).is_ok(), "2^53-1 is the largest");
        for (what, f) in [
            ("expiry", { let mut f = vectors().remove(0).1; f.expires_at = 1u64 << 53; f }),
            ("rate in", { let mut f = vectors().remove(0).1; f.rate_in = 1u64 << 53; f }),
            ("rate out", { let mut f = vectors().remove(0).1; f.rate_out = u64::MAX; f }),
        ] {
            assert!(summary_body(&f).is_err(), "{what}: not made");
            // Hand-made with the number anyway: not accepted either.
            let mut body = vec![SUMMARY_VERSION];
            let flags = (f.reach as u8) | ((f.price as u8) << 4) | 64;
            body.push(flags);
            body.extend_from_slice(&f.public_key);
            body.extend_from_slice(&f.card_hash);
            body.extend_from_slice(&f.expires_at.to_be_bytes());
            body.extend_from_slice(&f.rate_in.to_be_bytes());
            body.extend_from_slice(&f.rate_out.to_be_bytes());
            body.push(f.name.len() as u8);
            body.extend_from_slice(f.name.as_bytes());
            body.push(f.maker.len() as u8);
            body.extend_from_slice(f.maker.as_bytes());
            let sig = k.sign(&signed_bytes(&body)).unwrap();
            body.extend_from_slice(&sig);
            assert!(decode_summary(&b64(&body)).is_err(), "{what}: not accepted");
        }
    }

    /// Review 1 (preview), L3: a small-order key with an all-zero signature (which signs anything
    /// under plain verification) is refused; verification is strict, as elsewhere in this crate.
    #[test]
    fn a_small_order_key_never_verifies() {
        let mut f = vectors().remove(0).1;
        f.public_key = [0u8; 32];
        f.public_key[0] = 1; // the identity point
        let mut all = summary_body(&f).unwrap();
        let mut sig = [0u8; 64];
        sig[0] = 1; // R = identity, S = 0
        all.extend_from_slice(&sig);
        assert!(verify_summary(&b64(&all)).is_err());
    }
}

