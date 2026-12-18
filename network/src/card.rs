//! `.openhydra` card — a signed, secret-free public descriptor for a provider+model (M2).
//!
//! A card is a portable "magnet for a model": the provider signs its own **public** claims
//! (identity, model, capability, posture) with its Ed25519 identity, so the peer id *owns* the
//! claims and the file is tamper-evident. Someone imports the card to add the model to their client
//! **without waiting for live discovery** — verify the signature, then dial the `libp2p_peer_id`
//! directly (the swarm resolves current addresses; the card's `addr_hints` are only hints).
//!
//! Design invariants (see `docs/PORTABLE_DISCOVERY_SWARM_AND_ADS_PLAN_v2.md`):
//! * **Signed, or it's a rumor.** The signature covers every field except itself, over a
//!   domain-separated preimage that binds the `sig_alg` — mirrors [`crate::dht::sign_peer_record`].
//! * **No secret in the card.** A [`Card`] carries no key material beyond public keys + a signature.
//!   A *holder* card (schema 3, `holder_key`) names the public half of a per-card key; its secret
//!   seed travels only beside the card, in a link or file ([`CardLink`], [`HolderSecret`]), and is
//!   never part of the signed card (design `docs/plans-2026-12-09/cards-access-design.md` §2.2).
//! * **No path/username leak.** `model_id` is the CLEAN handle (never a raw engine `-m` path); this
//!   is asserted on both sign and verify ([`card_is_privacy_safe`]) — the card is a public identity
//!   surface even in the private-group case.
//! * **Self-claims are hints.** capability / pricing / posture are provider-declared and only
//!   *tamper-evident* (signed), not *trustworthy* — trust comes from verification/reputation/TEE.

use serde::{Deserialize, Serialize};

use openhydra_protocol::crypto_agility::SigAlg;

/// The highest card schema version this build understands. A verifier rejects a card from a *newer*
/// schema rather than trusting fields it doesn't understand. Cards are written at the LOWEST schema
/// that fits: a plain public card stays `1` (readable by every older client); a **private** card that
/// carries a `swarm_public_key` binding (M4) is written at `2`, so an older client — which couldn't
/// honour the swarm gate anyway — cleanly rejects it as an unsupported schema.
///
/// Schema 3 (9 Dec 2026) adds two signed lines, `holder_key` (a card that works as a key) and
/// `source` (where the model's files were published). A card is written at 3 only when either is
/// set, so plain public and group cards stay at 1 and 2, byte for byte. 11 Dec 2026: a schema-3 card
/// may also state `capability.tool_calling` (one more signed line, present only when stated).
pub const CARD_SCHEMA_VERSION: u32 = 3;
/// The schema a card with a swarm binding (a private card) is written at.
const CARD_SCHEMA_PRIVATE: u32 = 2;
/// The schema a card with a holder key or a source link is written at.
const CARD_SCHEMA_HOLDER_SOURCE: u32 = 3;
/// The schema a card read without a `schema_version` field is taken to be. Kept at the value it had
/// before schema 3 existed, so such a (hand-made) card reads exactly as it did.
const CARD_SCHEMA_WHEN_MISSING: u32 = 2;

/// Domain-separation header for the signing preimage (bumped with any preimage layout change, so a
/// signature can never be replayed across card versions or against another OpenHydra signed type).
const CARD_DOMAIN: &str = "openhydra-card-v1";

/// Magnet-string scheme prefix: `openhydra:card:<base64url(cbor)>`.
const MAGNET_PREFIX: &str = "openhydra:card:";

fn default_schema() -> u32 {
    CARD_SCHEMA_WHEN_MISSING
}
fn default_sig_alg() -> u8 {
    SigAlg::Ed25519.to_u8()
}

/// How the provider offers the model. Declarative posture (no pricing engine exists yet — this is a
/// self-claim, not an enforced rate). `Unknown` degrades a future/typo'd value safely.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PricingMode {
    /// Free, reciprocity-based (give-to-get) — the default.
    #[default]
    Reciprocal,
    /// Metered (credits/fiat); see [`RateCard`].
    Paid,
    /// Ad-supported (deferred tier).
    AdSupported,
    /// Unrecognised value from a newer/typo'd card — treated as the safe default at the UI.
    #[serde(other)]
    Unknown,
}
impl PricingMode {
    /// Stable tag for the signing preimage (never the Debug repr, which could change).
    fn tag(&self) -> &'static str {
        match self {
            PricingMode::Reciprocal => "reciprocal",
            PricingMode::Paid => "paid",
            PricingMode::AdSupported => "ad_supported",
            PricingMode::Unknown => "unknown",
        }
    }
}

/// Self-declared rate for a `Paid` card (per 1M tokens, split in/out). `unit` names the currency
/// (e.g. "credits"). Present only when the provider meters; free/reciprocal cards omit it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RateCard {
    pub in_per_mtok: u64,
    pub out_per_mtok: u64,
    pub unit: String,
}

/// The maker's engine reported that the model supports tool-calling (schema 3, 11 Dec 2026).
/// Absent from a card means "not stated". There is no "not supported": only some engines say so,
/// so it would tell which engine the maker runs (review finding 2, 11 Dec 2026). Strict: any other
/// value makes the card unreadable (a newer value would come with a newer schema).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCalling {
    Supported,
}

impl ToolCalling {
    /// Stable tag for the signing preimage and the JSON/CBOR value.
    pub fn tag(&self) -> &'static str {
        match self {
            ToolCalling::Supported => "supported",
        }
    }
}

/// Self-declared capability hints (needed for routing/tiering; a *hint* until verified).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capability {
    /// Parameter size label (e.g. "7.6b"), from the detected model.
    #[serde(default)]
    pub params: String,
    #[serde(default)]
    pub context_length: u32,
    #[serde(default)]
    pub max_output_tokens: u32,
    /// e.g. ["text"], ["text","image"]. Rendered comma-joined in the preimage.
    #[serde(default)]
    pub modalities: Vec<String>,
    /// Schema 3: the maker's statement of tool-calling support; `None` = not stated. Left out of the
    /// JSON/CBOR when `None`, so a card without it encodes exactly as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calling: Option<ToolCalling>,
}

/// Content posture the importer sees *before* routing. Self-declared.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AupFlags {
    #[serde(default)]
    pub uncensored: bool,
    #[serde(default)]
    pub nsfw: bool,
}

/// A signed, secret-free provider+model descriptor. Serializes to JSON (a `.openhydra` file) or a
/// base64url CBOR magnet string; both deserialize to this and go through [`verify_card`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Card {
    #[serde(default = "default_schema")]
    pub schema_version: u32,

    // ── identity: trust anchor + dial target (populated by `sign_card`) ──
    /// The OpenHydra identity id (reputation/record key).
    pub openhydra_peer_id: String,
    /// The libp2p peer id — the dial target; bound to `public_key` on verify.
    #[serde(default)]
    pub libp2p_peer_id: String,
    /// Ed25519 public key (hex) that produced `signature`.
    #[serde(default)]
    pub public_key: String,

    // ── model (CLEAN handle only — never a path) ──
    /// Normalized engine handle (e.g. `llama3.2:1b`, `Qwen/Qwen2.5-7B`). NEVER a filesystem path.
    pub model_id: String,
    /// Canonical id `family/params/quant/template_hash` (or "" if unknown).
    #[serde(default)]
    pub canonical_id: String,
    /// Weight/template hash tying the card to *this* build (or "").
    #[serde(default)]
    pub weight_hash: String,

    // ── self-declared hints (tamper-evident, not trusted) ──
    #[serde(default)]
    pub capability: Capability,
    #[serde(default)]
    pub pricing_mode: PricingMode,
    #[serde(default)]
    pub rate_card: Option<RateCard>,
    #[serde(default)]
    pub aup_flags: AupFlags,
    #[serde(default)]
    pub region: Option<String>,
    /// Multiaddr hints (NON-authoritative — the truth is resolved live by `libp2p_peer_id`).
    #[serde(default)]
    pub addr_hints: Vec<String>,

    /// M4: swarm binding. Empty ⇒ a public/global card (anyone may route to it). Non-empty ⇒ this is
    /// a **private** card for a swarm-gated model: the hex group public key of the swarm the provider
    /// serves it to. An importer treats the model as private (the provider refuses it without a
    /// membership credential) and presents the credential for *this* swarm. A card carrying it is
    /// written at schema `2` (older clients, which can't honour the gate, reject it). NOT a secret —
    /// the group *public* key only. Signed like every other field.
    #[serde(default)]
    pub swarm_public_key: String,

    /// Schema 3: a **holder** card's access key, the public half (64 lowercase hex) of the per-card
    /// Ed25519 key whose secret seed rides beside the card in its link ([`CardLink`]). Empty for any
    /// other card. Also the card's id (the app shows its first 8 characters). Never together with
    /// `swarm_public_key`. Left out of the JSON/CBOR when empty, so older cards encode as before.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub holder_key: String,

    /// Schema 3: where the model's files were published, as a source link
    /// ([`crate::source_link`], e.g. `hf:unsloth/gemma-3-4b-it-GGUF@main`); empty when not stated.
    /// The signer's statement, never trust. Left out of the JSON/CBOR when empty.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source: String,

    // ── freshness + tamper-evidence ──
    pub signed_at: u64,
    pub expires_at: u64,
    #[serde(default = "default_sig_alg")]
    pub sig_alg: u8,
    /// base64url Ed25519 signature over [`card_canonical_bytes`]. Empty until signed.
    #[serde(default)]
    pub signature: String,
}

/// A card whose signature, key↔peer-id binding, schema, privacy, and expiry have all been checked.
/// The wrapped `card` is safe to act on (dial `card.libp2p_peer_id`, add `card.model_id`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedCard {
    pub card: Card,
}

/// Everything that can be wrong with a card. `PartialEq` so tests can assert the exact variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CardError {
    /// A model/canonical id that looks like a filesystem path or leaks a home dir / username.
    PathLeak(String),
    /// A fielded string carries a preimage delimiter (`\n`, or `,` in a list entry) — rejected so
    /// the signing preimage stays injective.
    Malformed(String),
    /// Card schema is newer than this build can validate.
    UnsupportedSchema(u32),
    /// No signature or no public key.
    MissingSignature,
    /// Signature did not verify against the preimage.
    BadSignature,
    /// `libp2p_peer_id` does not derive from `public_key` (key replayed under another id).
    PeerIdMismatch { claimed: String, derived: String },
    /// `now_ms >= expires_at`.
    Expired { expires_at: u64, now_ms: u64 },
    /// Encoding/decoding or key-parse failure.
    Crypto(String),
}

impl std::fmt::Display for CardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CardError::PathLeak(s) => write!(f, "card privacy check failed: {s}"),
            CardError::Malformed(s) => write!(f, "card is malformed: {s}"),
            CardError::UnsupportedSchema(v) => write!(f, "unsupported card schema version {v}"),
            CardError::MissingSignature => write!(f, "card missing signature or public key"),
            CardError::BadSignature => write!(f, "card signature verification failed"),
            CardError::PeerIdMismatch { claimed, derived } => {
                write!(f, "card peer_id mismatch: claimed={claimed} derived={derived}")
            }
            CardError::Expired { expires_at, now_ms } => {
                write!(f, "card expired (expires_at={expires_at} now={now_ms})")
            }
            CardError::Crypto(s) => write!(f, "card crypto error: {s}"),
        }
    }
}
impl std::error::Error for CardError {}

fn b64_encode(data: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE.encode(data)
}
fn b64_decode(s: &str) -> Result<Vec<u8>, CardError> {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE
        .decode(s)
        .map_err(|e| CardError::Crypto(format!("base64 decode: {e}")))
}

/// Whether a string looks like an absolute filesystem path (mirrors the path-detection in the
/// adapter's `normalize_engine_ref`, kept here so the network crate can guard independently). A
/// namespaced logical id like `Qwen/Qwen2.5-7B` is NOT a path (no leading `/`, no `.gguf`), so a bare
/// `/` mid-string is allowed; a leading `/`, `~`, `\`, a `.gguf` suffix, or a Windows drive is not.
fn is_pathlike(s: &str) -> bool {
    let t = s.trim();
    if t.starts_with('/') || t.starts_with('~') || t.starts_with('\\') {
        return true;
    }
    if t.to_ascii_lowercase().ends_with(".gguf") {
        return true;
    }
    // Windows drive: `X:\` or `X:/`.
    let b = t.as_bytes();
    b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'/' || b[2] == b'\\')
}

/// Home-dir / user / weight-file fragments that must never appear (mid-string) in a clean handle.
const LEAK_MARKERS: [&str; 7] =
    ["/home/", "/users/", "\\users\\", "c:\\", ".gguf", ".safetensors", ".bin"];

/// Reject a card that would leak a filesystem path, home dir, username, or weight-file name through
/// any of its clean-handle fields. Applied on BOTH sign (never emit a leaky card) and verify (never
/// trust one). `addr_hints` are multiaddrs and legitimately contain `/`, so they are not scanned
/// here (a `/unix/` hint check belongs with hint emission, which currently emits none).
pub fn card_is_privacy_safe(card: &Card) -> Result<(), CardError> {
    // Review fix: the marker scan runs over `canonical_id` and `weight_hash` too, not just
    // `model_id` — `canonical_id` (`family/params/quant/template_hash`) is machine-derived and the
    // field most likely to inherit a weight-file path/username, and it's signed + re-shared.
    for (field, val) in [
        ("model_id", &card.model_id),
        ("canonical_id", &card.canonical_id),
        ("weight_hash", &card.weight_hash),
        ("source", &card.source),
    ] {
        if is_pathlike(val) {
            return Err(CardError::PathLeak(format!("{field} looks like a path: {val:?}")));
        }
        let hay = val.to_ascii_lowercase();
        for marker in LEAK_MARKERS {
            if hay.contains(marker) {
                return Err(CardError::PathLeak(format!(
                    "{field} contains leak marker {marker:?}: {val:?}"
                )));
            }
        }
    }
    // A `/unix/<path>` multiaddr hint would bake a filesystem path (+ username) into the signed card.
    // `build_card` never emits addr_hints and the consumer ignores them (it dials by peer id), so
    // this is inert today — but reject it so a hand-crafted hint can't leak a path.
    for hint in &card.addr_hints {
        if hint.to_ascii_lowercase().starts_with("/unix/") {
            return Err(CardError::PathLeak(format!("addr_hint is a filesystem path: {hint:?}")));
        }
    }
    Ok(())
}

/// Reject a card whose fielded strings carry a `card_canonical_bytes` delimiter — a `\n` in any
/// string field, or a `,` in a `modalities`/`addr_hints` entry. Those would make the preimage
/// non-injective (two distinct cards sharing one signature). Applied on sign + verify. The
/// routing-trust fields (`public_key`/`libp2p_peer_id`) are machine-generated hex/base58 and can't
/// carry a delimiter, so this closes a robustness gap (parity with `dht::canonical_bytes`, which
/// renders only scalars), not a live forgery vector.
fn card_is_wellformed(card: &Card) -> Result<(), CardError> {
    let scalars = [
        card.model_id.as_str(),
        card.canonical_id.as_str(),
        card.weight_hash.as_str(),
        card.openhydra_peer_id.as_str(),
        card.capability.params.as_str(),
        card.region.as_deref().unwrap_or(""),
        card.rate_card.as_ref().map(|r| r.unit.as_str()).unwrap_or(""),
        card.swarm_public_key.as_str(),
        card.holder_key.as_str(),
        card.source.as_str(),
    ];
    for s in scalars {
        if s.contains('\n') {
            return Err(CardError::Malformed(format!("field contains a newline: {s:?}")));
        }
    }
    // A swarm binding, when present, must be a 64-hex group public key (so an importer can derive its
    // fingerprint / match a held credential); reject anything else rather than sign a junk binding.
    if !card.swarm_public_key.is_empty()
        && !(card.swarm_public_key.len() == 64
            && card.swarm_public_key.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return Err(CardError::Malformed(format!(
            "swarm_public_key must be 64 hex chars: {:?}",
            card.swarm_public_key
        )));
    }
    // Schema 3 fields: only a schema-3 card may carry them (otherwise an unsigned key or link could
    // be stapled onto an older card, whose preimage has no line for them).
    if card.schema_version < CARD_SCHEMA_HOLDER_SOURCE && card.needs_schema_3() {
        return Err(CardError::Malformed("a holder key, a source or a tool-calling statement needs card schema 3".into()));
    }
    if card.schema_version >= CARD_SCHEMA_HOLDER_SOURCE && !card.needs_schema_3() {
        return Err(CardError::Malformed("a schema-3 card carries a holder key, a source or a tool-calling statement".into()));
    }
    if !card.holder_key.is_empty() {
        if !card.swarm_public_key.is_empty() {
            return Err(CardError::Malformed("a card is for a group or for its holders, not both".into()));
        }
        if !holder_key_ok(&card.holder_key) {
            return Err(CardError::Malformed("holder_key must be an Ed25519 public key as 64 lowercase hex".into()));
        }
    }
    if !card.source.is_empty() && !crate::source_link::is_well_formed(&card.source) {
        return Err(CardError::Malformed("source is not a source link".into()));
    }
    for m in &card.capability.modalities {
        if m.contains(',') || m.contains('\n') {
            return Err(CardError::Malformed(format!("modality contains a delimiter: {m:?}")));
        }
    }
    for h in &card.addr_hints {
        if h.contains(',') || h.contains('\n') {
            return Err(CardError::Malformed(format!("addr_hint contains a delimiter: {h:?}")));
        }
    }
    // The same name rules as a network record (dht::check_record_content): a card's model name ends
    // up in the importer's UI and coding tools.
    if !openhydra_protocol::model_id::is_valid_model_id(&card.model_id) {
        return Err(CardError::Malformed("model name has unsupported characters".into()));
    }
    if !openhydra_protocol::model_id::is_valid_canonical_field(&card.canonical_id) {
        return Err(CardError::Malformed("canonical id has unsupported characters".into()));
    }
    Ok(())
}

/// Deterministic signing preimage: the domain header, the `sig_alg` discriminant, then every signed
/// field in a fixed order and rendering. Excludes only `signature`. Signer and verifier are both Rust
/// and reproduce this identically (mirrors [`crate::dht::canonical_bytes`]).
pub fn card_canonical_bytes(c: &Card) -> Vec<u8> {
    let (rin, rout, runit) = match &c.rate_card {
        Some(r) => (r.in_per_mtok, r.out_per_mtok, r.unit.as_str()),
        None => (0, 0, ""),
    };
    let mut s = format!(
        "{CARD_DOMAIN}\nsig_alg={}\nschema_version={}\n\
         openhydra_peer_id={}\nlibp2p_peer_id={}\npublic_key={}\n\
         model_id={}\ncanonical_id={}\nweight_hash={}\n\
         cap_params={}\ncap_context_length={}\ncap_max_output_tokens={}\ncap_modalities={}\n\
         pricing_mode={}\nrate_in={}\nrate_out={}\nrate_unit={}\n\
         aup_uncensored={}\naup_nsfw={}\n\
         region={}\naddr_hints={}\n\
         signed_at={}\nexpires_at={}",
        c.sig_alg,
        c.schema_version,
        c.openhydra_peer_id,
        c.libp2p_peer_id,
        c.public_key,
        c.model_id,
        c.canonical_id,
        c.weight_hash,
        c.capability.params,
        c.capability.context_length,
        c.capability.max_output_tokens,
        c.capability.modalities.join(","),
        c.pricing_mode.tag(),
        rin,
        rout,
        runit,
        c.aup_flags.uncensored,
        c.aup_flags.nsfw,
        c.region.as_deref().unwrap_or(""),
        c.addr_hints.join(","),
        c.signed_at,
        c.expires_at,
    );
    // Schema-2 field, appended ONLY for schema >= 2 so a schema-1 card's preimage is byte-identical
    // to what it was signed with (older/plain cards keep verifying). A private card (schema 2) binds
    // its swarm into the signature here.
    if c.schema_version >= CARD_SCHEMA_PRIVATE {
        s.push_str(&format!("\nswarm_public_key={}", c.swarm_public_key));
    }
    // Schema-3 fields, both lines always present for schema >= 3 (either may be empty). The domain
    // stays `openhydra-card-v1`: `schema_version` is already signed and decides these lines.
    if c.schema_version >= CARD_SCHEMA_HOLDER_SOURCE {
        s.push_str(&format!("\nholder_key={}\nsource={}", c.holder_key, c.source));
        // 11 Dec 2026: the tool-calling statement, a line of its own only when stated, so a schema-3
        // card without it keeps its bytes (no newline can be in `source`: one-to-one).
        if let Some(t) = c.capability.tool_calling {
            s.push_str(&format!("\ncap_tool_calling={}", t.tag()));
        }
    }
    s.into_bytes()
}

/// Sign a card with `keypair`, populating `public_key`, `libp2p_peer_id`, `sig_alg`, and `signature`
/// (everything else — identity id, model, hints, timestamps — is caller-supplied and part of the
/// signed preimage). Refuses to emit a card that fails the privacy check.
pub fn sign_card(
    mut card: Card,
    keypair: &libp2p::identity::Keypair,
) -> Result<Card, CardError> {
    let ed = keypair
        .public()
        .try_into_ed25519()
        .map_err(|e| CardError::Crypto(format!("not ed25519: {e}")))?;
    card.public_key = hex::encode(ed.to_bytes());
    card.libp2p_peer_id = libp2p::PeerId::from_public_key(&keypair.public()).to_string();
    // Both peer ids are the key's own (verify_card rejects any other).
    card.openhydra_peer_id = crate::identity::openhydra_peer_id(&ed.to_bytes());
    card.sig_alg = SigAlg::Ed25519.to_u8();
    // A card carrying a swarm binding is a schema-2 (private) card; a plain card stays schema 1 so
    // older clients keep reading it. Set this BEFORE the preimage is built (the schema is signed, and
    // it decides whether the swarm line is part of the preimage).
    // Schema 3 when a holder key, a source or a tool-calling statement is set (with a swarm binding
    // too, for a group card that states one); else 2 for a swarm binding; else 1.
    card.schema_version = if card.needs_schema_3() {
        CARD_SCHEMA_HOLDER_SOURCE
    } else if !card.swarm_public_key.is_empty() {
        CARD_SCHEMA_PRIVATE
    } else {
        1
    };
    // This build writes only links it can read itself (verify accepts any well-formed kind, so a
    // later build's new kinds still verify here).
    if !card.source.is_empty() && crate::source_link::parse(&card.source).is_none() {
        return Err(CardError::Malformed("source is not a link this version can write".into()));
    }
    // Never sign a card that would leak a path/username (defence: the caller should already pass a
    // clean handle, but the signature makes the leak permanent + re-shareable, so gate here too).
    card_is_privacy_safe(&card)?;
    // Keep the signing preimage injective — no fielded string may carry a delimiter.
    card_is_wellformed(&card)?;
    let canonical = card_canonical_bytes(&card);
    let sig = keypair
        .sign(&canonical)
        .map_err(|e| CardError::Crypto(format!("sign failed: {e}")))?;
    card.signature = b64_encode(&sig);
    Ok(card)
}

/// Verify a card end-to-end: schema, privacy, signature-algorithm, the Ed25519 signature over the
/// preimage, the `public_key` ↔ `libp2p_peer_id` binding, and (only after the signature is trusted)
/// expiry. Returns a [`VerifiedCard`] whose `libp2p_peer_id`/`model_id` are safe to act on.
///
/// `now_ms` is passed in (no hidden clock) so expiry is testable. Order matters: the expiry check
/// runs LAST, because `expires_at` lives inside the signed preimage — trust it only once the
/// signature has verified.
pub fn verify_card(card: &Card, now_ms: u64) -> Result<VerifiedCard, CardError> {
    if card.schema_version > CARD_SCHEMA_VERSION {
        return Err(CardError::UnsupportedSchema(card.schema_version));
    }
    card_is_privacy_safe(card)?;
    card_is_wellformed(card)?;
    if card.signature.is_empty() || card.public_key.is_empty() {
        return Err(CardError::MissingSignature);
    }
    let alg = SigAlg::from_u8(card.sig_alg).map_err(|e| CardError::Crypto(e.to_string()))?;
    if !alg.is_implemented() {
        return Err(CardError::Crypto(format!("unsupported signature algorithm: {alg:?}")));
    }
    let pk_bytes = hex::decode(&card.public_key)
        .map_err(|e| CardError::Crypto(format!("bad public_key hex: {e}")))?;
    let ed_pk = libp2p::identity::ed25519::PublicKey::try_from_bytes(&pk_bytes)
        .map_err(|e| CardError::Crypto(format!("bad ed25519 public_key: {e}")))?;
    // Bind key ↔ peer id UNCONDITIONALLY (the field is in the preimage; an empty/forged id must not
    // slip through) — mirrors dht::verify_peer_record's D-S4.
    if card.libp2p_peer_id.is_empty() {
        return Err(CardError::Crypto("missing libp2p_peer_id".into()));
    }
    let derived = libp2p::PeerId::from_public_key(&libp2p::identity::PublicKey::from(ed_pk.clone()))
        .to_string();
    if card.libp2p_peer_id != derived {
        return Err(CardError::PeerIdMismatch {
            claimed: card.libp2p_peer_id.clone(),
            derived,
        });
    }
    // …and the OpenHydra peer id (see dht::verify_peer_record).
    let openhydra_id = crate::identity::openhydra_peer_id(&pk_bytes);
    if card.openhydra_peer_id != openhydra_id {
        return Err(CardError::PeerIdMismatch { claimed: card.openhydra_peer_id.clone(), derived: openhydra_id });
    }
    let sig = b64_decode(&card.signature)?;
    if !ed_pk.verify(&card_canonical_bytes(card), &sig) {
        return Err(CardError::BadSignature);
    }
    // Signature is good → the timestamps are now trustworthy.
    if now_ms >= card.expires_at {
        return Err(CardError::Expired { expires_at: card.expires_at, now_ms });
    }
    Ok(VerifiedCard { card: card.clone() })
}

/// Whether `s` is a holder key: an Ed25519 public key as 64 **lowercase** hex (one form only, so
/// the provider's lookup by key can't be split across spellings).
pub fn holder_key_ok(s: &str) -> bool {
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return false;
    }
    let mut raw = [0u8; 32];
    // A small-order ("weak") point is refused: no real key is one, and signatures for one are
    // trivially forged.
    hex::decode_to_slice(s, &mut raw).is_ok() && ed25519_dalek::VerifyingKey::from_bytes(&raw).is_ok_and(|k| !k.is_weak())
}

/// HKDF salt for deriving a holder card's seed on the maker's computer (design D2).
const HOLDER_SEED_SALT: &[u8] = b"openhydra-holder-v1";
/// The bytes a card's salt has in the made-cards list.
pub const CARD_SALT_BYTES: usize = 16;
/// Field name of the secret beside the card in a link (CBOR) or file (JSON).
const HOLDER_SECRET_FIELD: &str = "holder_secret";

/// The **secret** seed of a holder card's key (32 bytes, Ed25519). Whoever holds it can use the
/// card's model. It is wiped from memory when dropped, prints as `HolderSecret(<redacted>)`, and has
/// no `Serialize`: it leaves the process only inside a link or file written by [`CardLink`].
#[derive(Clone)]
pub struct HolderSecret(zeroize::Zeroizing<[u8; 32]>);

impl std::fmt::Debug for HolderSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HolderSecret(<redacted>)")
    }
}

impl HolderSecret {
    /// A secret from its 32 seed bytes.
    pub fn from_seed(seed: [u8; 32]) -> Self {
        HolderSecret(zeroize::Zeroizing::new(seed))
    }

    /// A fresh random secret.
    pub fn generate() -> Self {
        use rand::RngCore;
        let mut seed = zeroize::Zeroizing::new([0u8; 32]);
        rand::rngs::OsRng.fill_bytes(seed.as_mut());
        HolderSecret(seed)
    }

    /// The maker's derivation (design D2): `HKDF-SHA256(ikm = master, salt = "openhydra-holder-v1",
    /// info = card_salt)`, 32 bytes. `master` is the computer's `card-links.key`; `card_salt` is the
    /// card's own random salt, kept (not secret) in the made-cards list.
    pub fn derive(master: &[u8; 32], card_salt: &[u8; CARD_SALT_BYTES]) -> Self {
        let hk = hkdf::Hkdf::<sha2::Sha256>::new(Some(HOLDER_SEED_SALT), master);
        let mut seed = zeroize::Zeroizing::new([0u8; 32]);
        hk.expand(card_salt, seed.as_mut()).expect("32 bytes is a valid HKDF-SHA256 length");
        HolderSecret(seed)
    }

    fn signing_key(&self) -> ed25519_dalek::SigningKey {
        ed25519_dalek::SigningKey::from_bytes(&self.0)
    }

    /// The public half, as a card's `holder_key` (64 lowercase hex).
    pub fn public_key_hex(&self) -> String {
        hex::encode(self.signing_key().verifying_key().to_bytes())
    }

    /// Sign `msg` (a holder proof, [`holder_proof_message`]) with this key.
    pub fn sign(&self, msg: &[u8]) -> [u8; 64] {
        use ed25519_dalek::Signer;
        self.signing_key().sign(msg).to_bytes()
    }

    fn to_b64(&self) -> String {
        use base64::Engine;
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(self.0.as_ref())
    }

    /// From the link's text (base64url, with or without padding). The error never quotes the text.
    fn from_b64(s: &str) -> Result<Self, CardError> {
        use base64::Engine;
        let raw = zeroize::Zeroizing::new(
            base64::engine::general_purpose::URL_SAFE_NO_PAD
                .decode(s.trim_end_matches('='))
                .map_err(|_| CardError::Crypto("the card's key is damaged".into()))?,
        );
        let seed: [u8; 32] = raw.as_slice().try_into().map_err(|_| CardError::Crypto("the card's key is damaged".into()))?;
        Ok(Self::from_seed(seed))
    }
}

/// This computer's `card-links.key` (design D2): 32 random bytes from which every holder card it
/// makes derives its seed ([`HolderSecret::derive`]), so no seed is ever stored. A secret: wiped
/// from memory when dropped, never printed (`Debug` is redacted), and its file is this user's only
/// (0600 on Unix).
pub struct LinksKey(zeroize::Zeroizing<[u8; 32]>);

impl std::fmt::Debug for LinksKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LinksKey(<redacted>)")
    }
}

impl LinksKey {
    /// The key's bytes, for [`HolderSecret::derive`].
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// A key from its bytes (tests).
    pub fn from_bytes(b: [u8; 32]) -> Self {
        LinksKey(zeroize::Zeroizing::new(b))
    }

    /// Read the key at `path`, or create it there (32 random bytes, mode 0600, written whole under a
    /// temporary name and linked into place, so two processes never see half a key). Errors are
    /// plain sentences and never quote the file's content.
    pub fn load_or_create(path: &std::path::Path) -> Result<Self, String> {
        Self::load_or_create_with(path, &|_| Ok(()))
    }

    /// [`Self::load_or_create`], with `owner_only` applied to the new file before its first byte is
    /// written, and (best effort) to a key already there. The agent passes its
    /// `file_access::restrict_to_user`, which on Windows cuts the file's access list to this user
    /// (Windows run 11 Dec, D5: the key kept the profile's inherited list), as for the identity keys.
    pub fn load_or_create_with(path: &std::path::Path, owner_only: &dyn Fn(&std::path::Path) -> Result<(), String>) -> Result<Self, String> {
        match Self::read(path) {
            Ok(k) => {
                if let Err(e) = owner_only(path) {
                    eprintln!("openhydra: WARNING: {e}");
                }
                return Ok(k);
            }
            Err(Some(e)) => return Err(e),
            Err(None) => {}
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("Couldn't create the folder for the card-links key: {e}"))?;
        }
        let mut key = zeroize::Zeroizing::new([0u8; 32]);
        {
            use rand::RngCore;
            rand::rngs::OsRng.fill_bytes(key.as_mut());
        }
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let mut tmp_name = path.file_name().unwrap_or_default().to_owned();
        tmp_name.push(format!(".{}-{nanos}.tmp", std::process::id()));
        let tmp = path.with_file_name(tmp_name);
        let written = (|| -> std::io::Result<()> {
            use std::io::Write;
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&tmp)?;
            // Before any byte goes in (the link below shares the file, and so its access list).
            owner_only(&tmp).map_err(std::io::Error::other)?;
            f.write_all(key.as_ref())?;
            f.sync_all()
        })();
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("Couldn't create the card-links key: {e}"));
        }
        // A link fails if the key appeared meanwhile: then the other writer's key is the one.
        let linked = std::fs::hard_link(&tmp, path);
        let _ = std::fs::remove_file(&tmp);
        match linked {
            Ok(()) => Ok(LinksKey(key)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Self::read(path).map_err(|e| e.unwrap_or_else(|| "The card-links key vanished while it was read.".into())),
            Err(e) => Err(format!("Couldn't create the card-links key: {e}")),
        }
    }

    /// `Err(None)`: no file yet.
    fn read(path: &std::path::Path) -> Result<Self, Option<String>> {
        use std::io::Read;
        let meta = match std::fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(None),
            Err(e) => return Err(Some(format!("Couldn't read the card-links key: {e}"))),
        };
        if !meta.file_type().is_file() || meta.len() != 32 {
            return Err(Some("The card-links key file is damaged (it isn't 32 bytes). Links of cards made with it can't be shown again; the cards themselves still work.".into()));
        }
        let mut f = std::fs::File::open(path).map_err(|e| Some(format!("Couldn't read the card-links key: {e}")))?;
        let mut key = zeroize::Zeroizing::new([0u8; 32]);
        f.read_exact(key.as_mut()).map_err(|e| Some(format!("Couldn't read the card-links key: {e}")))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o077 != 0 {
                let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
            }
        }
        Ok(LinksKey(key))
    }
}

/// The text a holder signs for one request (design §2.4, decision D5), one field per line. `None`
/// when a field holds a newline (then the text wouldn't be one-to-one). Not used by this build yet
/// (the provider's check and the consumer's proof are step L4/L5).
pub fn holder_proof_message(provider: &str, consumer: &str, model: &str, nonce_hex: &str, holder_key: &str) -> Option<Vec<u8>> {
    if [provider, consumer, model, nonce_hex, holder_key].iter().any(|f| f.contains('\n')) {
        return None;
    }
    Some(
        format!("openhydra-card-proof-v1\nprovider={provider}\nconsumer={consumer}\nmodel={model}\nnonce={nonce_hex}\nholder_key={holder_key}")
            .into_bytes(),
    )
}

/// Whether `sig` (64 bytes) is `holder_key`'s signature over `msg`. Uses only public values. Not used
/// by this build yet (step L4).
pub fn verify_holder_proof(holder_key: &str, msg: &[u8], sig: &[u8]) -> bool {
    let mut raw = [0u8; 32];
    if !holder_key_ok(holder_key) || hex::decode_to_slice(holder_key, &mut raw).is_err() {
        return false;
    }
    let (Ok(vk), Ok(sig)) = (ed25519_dalek::VerifyingKey::from_bytes(&raw), ed25519_dalek::Signature::from_slice(sig)) else {
        return false;
    };
    vk.verify_strict(msg, &sig).is_ok()
}

/// What a link says about a holder card's key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HolderKeyState {
    /// Not a holder card (any secret beside it is ignored).
    NotHolder,
    /// A holder card with its key, and the key is the card's.
    Present,
    /// A holder card without its key ("This card is missing its key").
    Missing,
    /// A holder card whose key isn't the card's (treated as missing).
    Mismatch,
}

/// A card as it travels in a link or a `.openhydra` file: the signed [`Card`] and, for a holder
/// card, its secret beside it (an **unsigned** `holder_secret` field in the same CBOR map or JSON
/// object, design D3; an older app ignores the field and refuses the schema-3 card as "newer").
///
/// No `Serialize`: it is written only by [`Self::to_magnet`] and [`Self::to_file_json`], so the
/// secret can't reach a log or a command reply through `serde_json` by accident. `Debug` hides the
/// secret.
#[derive(Clone)]
pub struct CardLink {
    pub card: Card,
    pub holder_secret: Option<HolderSecret>,
}

impl std::fmt::Debug for CardLink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CardLink").field("card", &self.card).field("holder_secret", &self.holder_secret.as_ref().map(|_| "<redacted>")).finish()
    }
}

#[derive(Deserialize)]
struct SecretOnly {
    #[serde(default)]
    holder_secret: Option<String>,
}

impl CardLink {
    /// A link with no secret (a public or group card).
    pub fn public(card: Card) -> Self {
        CardLink { card, holder_secret: None }
    }

    /// The state of the card's key (check at import).
    pub fn key_state(&self) -> HolderKeyState {
        if !self.card.is_holder() {
            return HolderKeyState::NotHolder;
        }
        match &self.holder_secret {
            None => HolderKeyState::Missing,
            Some(s) if s.public_key_hex() == self.card.holder_key => HolderKeyState::Present,
            Some(_) => HolderKeyState::Mismatch,
        }
    }

    /// The secret only when it is this holder card's own.
    pub fn usable_secret(&self) -> Option<&HolderSecret> {
        (self.key_state() == HolderKeyState::Present).then_some(self.holder_secret.as_ref()).flatten()
    }

    /// A secret is written only beside the holder card it belongs to.
    fn secret_to_write(&self) -> Result<Option<String>, CardError> {
        match (&self.holder_secret, self.key_state()) {
            (None, _) => Ok(None),
            (Some(s), HolderKeyState::Present) => Ok(Some(s.to_b64())),
            (Some(_), _) => Err(CardError::Malformed("the key doesn't belong to this card".into())),
        }
    }

    /// `openhydra:card:<base64url(cbor)>`. Without a secret it is exactly [`Card::to_magnet`];
    /// with one, the card's CBOR map gains the field `holder_secret` (base64url, no padding).
    pub fn to_magnet(&self) -> Result<String, CardError> {
        let Some(secret) = self.secret_to_write()? else { return self.card.to_magnet() };
        let mut v = ciborium::value::Value::serialized(&self.card).map_err(|e| CardError::Crypto(format!("cbor encode: {e}")))?;
        match &mut v {
            ciborium::value::Value::Map(m) => m.push((HOLDER_SECRET_FIELD.into(), secret.into())),
            _ => return Err(CardError::Crypto("cbor encode: not a map".into())),
        }
        let mut buf = Vec::new();
        ciborium::into_writer(&v, &mut buf).map_err(|e| CardError::Crypto(format!("cbor encode: {e}")))?;
        Ok(format!("{MAGNET_PREFIX}{}", b64_encode(&buf)))
    }

    /// Parse a link (does NOT verify the card: call [`verify_card`] on `.card` after, then check
    /// [`Self::key_state`]).
    pub fn from_magnet(s: &str) -> Result<CardLink, CardError> {
        let card = Card::from_magnet(s)?;
        let b64 = s.trim().strip_prefix(MAGNET_PREFIX).unwrap_or_default();
        let buf = b64_decode(b64)?;
        let extra: SecretOnly = ciborium::from_reader(&buf[..]).map_err(|_| CardError::Crypto("cbor decode".into()))?;
        let holder_secret = extra.holder_secret.as_deref().map(HolderSecret::from_b64).transpose()?;
        Ok(CardLink { card, holder_secret })
    }

    /// Pretty JSON for a `.openhydra` file: exactly [`Card::to_json`] without a secret; with one, the
    /// card's object gains `holder_secret`.
    pub fn to_file_json(&self) -> Result<String, CardError> {
        let Some(secret) = self.secret_to_write()? else { return self.card.to_json() };
        let mut v = serde_json::to_value(&self.card).map_err(|e| CardError::Crypto(format!("json encode: {e}")))?;
        match v.as_object_mut() {
            Some(o) => {
                o.insert(HOLDER_SECRET_FIELD.into(), serde_json::Value::String(secret));
            }
            None => return Err(CardError::Crypto("json encode: not an object".into())),
        }
        serde_json::to_string_pretty(&v).map_err(|e| CardError::Crypto(format!("json encode: {e}")))
    }

    /// Parse a `.openhydra` file (does NOT verify).
    pub fn from_file_json(s: &str) -> Result<CardLink, CardError> {
        let card = Card::from_json(s)?;
        let extra: SecretOnly = serde_json::from_str(s).map_err(|_| CardError::Crypto("json decode".into()))?;
        let holder_secret = extra.holder_secret.as_deref().map(HolderSecret::from_b64).transpose()?;
        Ok(CardLink { card, holder_secret })
    }

    /// A link (`openhydra:card:…`) or a file's JSON, whichever `input` is (does NOT verify).
    pub fn parse(input: &str) -> Result<CardLink, CardError> {
        let t = input.trim();
        if t.starts_with(MAGNET_PREFIX) {
            Self::from_magnet(t)
        } else {
            Self::from_file_json(t)
        }
    }
}

impl Card {
    /// An UNSIGNED card with the essentials filled and every hint field defaulted. The crypto fields
    /// (`public_key`, `libp2p_peer_id`, `sig_alg`, `signature`) are populated by [`sign_card`]. Set
    /// `canonical_id`, `capability`, `pricing_mode`, `region`, etc. on the returned value before
    /// signing. Keeps card construction (and its defaults) in one place.
    pub fn new_unsigned(
        openhydra_peer_id: impl Into<String>,
        model_id: impl Into<String>,
        signed_at: u64,
        expires_at: u64,
    ) -> Card {
        Card {
            schema_version: CARD_SCHEMA_VERSION,
            openhydra_peer_id: openhydra_peer_id.into(),
            libp2p_peer_id: String::new(),
            public_key: String::new(),
            model_id: model_id.into(),
            canonical_id: String::new(),
            weight_hash: String::new(),
            capability: Capability::default(),
            pricing_mode: PricingMode::default(),
            rate_card: None,
            aup_flags: AupFlags::default(),
            region: None,
            addr_hints: Vec::new(),
            swarm_public_key: String::new(),
            holder_key: String::new(),
            source: String::new(),
            signed_at,
            expires_at,
            sig_alg: default_sig_alg(),
            signature: String::new(),
        }
    }

    /// Whether this is a private (swarm-gated) card — the provider will refuse the model without a
    /// membership credential for [`Self::swarm_public_key`].
    pub fn is_private(&self) -> bool {
        !self.swarm_public_key.is_empty()
    }

    /// Whether this card carries a schema-3 field: a holder key, a source or a tool-calling statement.
    pub fn needs_schema_3(&self) -> bool {
        !self.holder_key.is_empty() || !self.source.is_empty() || self.capability.tool_calling.is_some()
    }

    /// Whether this is a holder card (schema 3, `holder_key` set): whoever holds its link's secret
    /// may use the model.
    pub fn is_holder(&self) -> bool {
        !self.holder_key.is_empty()
    }

    /// The card's source link when it states one this build reads; `None` for none, or a kind this
    /// build doesn't know (ignored, decision S2).
    pub fn source_link(&self) -> Option<crate::source_link::SourceLink> {
        crate::source_link::parse(&self.source)
    }

    /// Pretty JSON for a `.openhydra` file.
    pub fn to_json(&self) -> Result<String, CardError> {
        serde_json::to_string_pretty(self).map_err(|e| CardError::Crypto(format!("json encode: {e}")))
    }
    /// Parse a `.openhydra` JSON file (does NOT verify — call [`verify_card`] after).
    pub fn from_json(s: &str) -> Result<Card, CardError> {
        serde_json::from_str(s).map_err(|e| CardError::Crypto(format!("json decode: {e}")))
    }
    /// Compact copy-paste string: `openhydra:card:<base64url(cbor)>`.
    pub fn to_magnet(&self) -> Result<String, CardError> {
        let mut buf = Vec::new();
        ciborium::into_writer(self, &mut buf)
            .map_err(|e| CardError::Crypto(format!("cbor encode: {e}")))?;
        Ok(format!("{MAGNET_PREFIX}{}", b64_encode(&buf)))
    }
    /// Parse a magnet string (does NOT verify — call [`verify_card`] after).
    pub fn from_magnet(s: &str) -> Result<Card, CardError> {
        let b64 = s
            .trim()
            .strip_prefix(MAGNET_PREFIX)
            .ok_or_else(|| CardError::Crypto("not an openhydra:card: string".into()))?;
        let buf = b64_decode(b64)?;
        ciborium::from_reader(&buf[..]).map_err(|e| CardError::Crypto(format!("cbor decode: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_card() -> Card {
        Card {
            schema_version: CARD_SCHEMA_VERSION,
            openhydra_peer_id: "oh_test".into(),
            libp2p_peer_id: String::new(), // filled by sign
            public_key: String::new(),     // filled by sign
            model_id: "qwen3:1.7b".into(),
            canonical_id: "qwen3/1.7b/int4/abc123".into(),
            weight_hash: "abc123".into(),
            capability: Capability {
                params: "1.7b".into(),
                context_length: 32768,
                max_output_tokens: 4096,
                modalities: vec!["text".into()],
                tool_calling: None,
            },
            pricing_mode: PricingMode::Reciprocal,
            rate_card: None,
            aup_flags: AupFlags::default(),
            region: Some("in".into()),
            addr_hints: vec!["/ip4/1.2.3.4/tcp/4111".into()],
            swarm_public_key: String::new(),
            holder_key: String::new(),
            source: String::new(),
            signed_at: 1_700_000_000_000,
            expires_at: 1_800_000_000_000,
            sig_alg: default_sig_alg(),
            signature: String::new(),
        }
    }

    // A valid 64-hex group public key for private-card tests.
    fn a_swarm_key() -> String {
        "a".repeat(64)
    }

    fn now_before_expiry() -> u64 {
        1_750_000_000_000
    }

    #[test]
    fn a_card_claiming_another_peers_openhydra_id_is_rejected() {
        let attacker = libp2p::identity::Keypair::generate_ed25519();
        let mut forged = sign_card(a_card(), &attacker).unwrap();
        forged.openhydra_peer_id = "0123456789abcdef".into();
        forged.signature = b64_encode(&attacker.sign(&card_canonical_bytes(&forged)).unwrap());
        assert!(matches!(verify_card(&forged, now_before_expiry()), Err(CardError::PeerIdMismatch { .. })));
    }

    #[test]
    fn sign_then_verify_round_trips() {
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let signed = sign_card(a_card(), &kp).unwrap();
        assert!(!signed.signature.is_empty());
        assert!(!signed.public_key.is_empty());
        assert!(!signed.libp2p_peer_id.is_empty());
        let v = verify_card(&signed, now_before_expiry()).unwrap();
        assert_eq!(v.card.model_id, "qwen3:1.7b");
        // The bound peer id is the dial target.
        assert_eq!(v.card.libp2p_peer_id, signed.libp2p_peer_id);
    }

    #[test]
    fn expired_card_is_rejected_after_the_signature_verifies() {
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let signed = sign_card(a_card(), &kp).unwrap();
        let err = verify_card(&signed, signed.expires_at).unwrap_err();
        assert!(matches!(err, CardError::Expired { .. }));
        // One ms before expiry still passes.
        assert!(verify_card(&signed, signed.expires_at - 1).is_ok());
    }

    #[test]
    fn tampering_any_signed_field_breaks_the_signature() {
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let signed = sign_card(a_card(), &kp).unwrap();
        // A self-claim (price) is tamper-evident: flipping it after signing must fail.
        let mut t = signed.clone();
        t.pricing_mode = PricingMode::Paid;
        assert_eq!(verify_card(&t, now_before_expiry()).unwrap_err(), CardError::BadSignature);
        // Model id (still a valid non-path handle) tamper.
        let mut t2 = signed.clone();
        t2.model_id = "qwen3:8b".into();
        assert_eq!(verify_card(&t2, now_before_expiry()).unwrap_err(), CardError::BadSignature);
        // Extending expiry after signing.
        let mut t3 = signed.clone();
        t3.expires_at += 1;
        assert_eq!(verify_card(&t3, now_before_expiry()).unwrap_err(), CardError::BadSignature);
    }

    #[test]
    fn a_flipped_signature_byte_is_rejected() {
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let mut signed = sign_card(a_card(), &kp).unwrap();
        // Corrupt the signature (decode, flip a byte, re-encode) — stays valid base64.
        let mut raw = b64_decode(&signed.signature).unwrap();
        raw[0] ^= 0x01;
        signed.signature = b64_encode(&raw);
        assert_eq!(verify_card(&signed, now_before_expiry()).unwrap_err(), CardError::BadSignature);
    }

    #[test]
    fn a_key_replayed_under_another_peer_id_is_rejected() {
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let signed = sign_card(a_card(), &kp).unwrap();
        // Swap the libp2p_peer_id to a different (real) peer's id: the key no longer derives it.
        let other = libp2p::identity::Keypair::generate_ed25519();
        let mut t = signed.clone();
        t.libp2p_peer_id =
            libp2p::PeerId::from_public_key(&other.public()).to_string();
        assert!(matches!(verify_card(&t, now_before_expiry()), Err(CardError::PeerIdMismatch { .. })));
    }

    #[test]
    fn a_newer_schema_is_rejected() {
        // `sign_card` now sets the schema itself (1 plain / 2 private), so hand-sign a card claiming a
        // future schema (bypassing that) to prove verify rejects it.
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let mut c = a_card();
        c.schema_version = CARD_SCHEMA_VERSION + 1;
        let ed = kp.public().try_into_ed25519().unwrap();
        c.public_key = hex::encode(ed.to_bytes());
        c.libp2p_peer_id = libp2p::PeerId::from_public_key(&kp.public()).to_string();
        c.sig_alg = SigAlg::Ed25519.to_u8();
        c.signature = b64_encode(&kp.sign(&card_canonical_bytes(&c)).unwrap());
        assert_eq!(
            verify_card(&c, now_before_expiry()).unwrap_err(),
            CardError::UnsupportedSchema(CARD_SCHEMA_VERSION + 1)
        );
    }

    #[test]
    fn a_private_card_binds_its_swarm_at_schema_2() {
        // A card with a swarm binding is signed at schema 2, is_private() is true, and the binding is
        // covered by the signature (tampering it breaks verification).
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let mut c = a_card();
        c.swarm_public_key = a_swarm_key();
        let signed = sign_card(c, &kp).unwrap();
        assert_eq!(signed.schema_version, 2, "a swarm-bound card is schema 2");
        assert!(signed.is_private());
        let v = verify_card(&signed, now_before_expiry()).unwrap();
        assert_eq!(v.card.swarm_public_key, a_swarm_key());
        // Tamper the swarm binding after signing → the signature no longer verifies.
        let mut t = signed.clone();
        t.swarm_public_key = "b".repeat(64);
        assert_eq!(verify_card(&t, now_before_expiry()).unwrap_err(), CardError::BadSignature);
        // Round-trips through JSON + magnet.
        assert!(verify_card(&Card::from_json(&signed.to_json().unwrap()).unwrap(), now_before_expiry()).is_ok());
        assert!(verify_card(&Card::from_magnet(&signed.to_magnet().unwrap()).unwrap(), now_before_expiry()).is_ok());
    }

    #[test]
    fn a_plain_card_stays_schema_1_and_is_not_private() {
        // No swarm binding ⇒ schema 1 (older clients keep reading it), is_private() false, and the
        // preimage has NO swarm line (a schema-1 signature is byte-identical to the pre-M4 layout).
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let signed = sign_card(a_card(), &kp).unwrap();
        assert_eq!(signed.schema_version, 1);
        assert!(!signed.is_private());
        assert!(!String::from_utf8(card_canonical_bytes(&signed)).unwrap().contains("swarm_public_key"));
    }

    #[test]
    fn a_junk_swarm_binding_is_refused() {
        // A non-hex / wrong-length swarm binding is rejected on sign (keeps a private card's binding a
        // real group key an importer can use).
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let mut c = a_card();
        c.swarm_public_key = "not-a-key".into();
        assert!(matches!(sign_card(c, &kp), Err(CardError::Malformed(_))));
    }

    #[test]
    fn a_path_or_pii_model_id_is_never_signed_and_never_trusted() {
        let kp = libp2p::identity::Keypair::generate_ed25519();
        for leak in [
            "/home/alice/models/qwen3-1.7b-q4_k_m.gguf",
            "~/models/foo.gguf",
            "C:\\Users\\bob\\model.gguf",
            "qwen3-1.7b-Q4_K_M.gguf",
        ] {
            let mut c = a_card();
            c.model_id = leak.into();
            // sign refuses.
            assert!(matches!(sign_card(c.clone(), &kp), Err(CardError::PathLeak(_))), "sign must reject {leak:?}");
        }
        // A clean namespaced handle with a '/' (HF org/repo) is NOT flagged.
        let mut ok = a_card();
        ok.model_id = "Qwen/Qwen2.5-7B".into();
        assert!(sign_card(ok, &kp).is_ok());
    }

    #[test]
    fn a_leaky_card_signed_elsewhere_is_rejected_on_import() {
        // Simulate a hostile/buggy signer that bypassed the sign-side scrub: hand-build a card whose
        // preimage includes the path, sign it, then import → verify must still refuse it.
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let mut c = a_card();
        c.model_id = "/home/alice/secret.gguf".into();
        // Sign the leaky preimage directly (bypassing sign_card's guard).
        let ed = kp.public().try_into_ed25519().unwrap();
        c.public_key = hex::encode(ed.to_bytes());
        c.libp2p_peer_id = libp2p::PeerId::from_public_key(&kp.public()).to_string();
        c.sig_alg = SigAlg::Ed25519.to_u8();
        c.signature = b64_encode(&kp.sign(&card_canonical_bytes(&c)).unwrap());
        // The signature is valid, but verify still refuses on the privacy gate.
        assert!(matches!(verify_card(&c, now_before_expiry()), Err(CardError::PathLeak(_))));
    }

    #[test]
    fn exported_card_bytes_never_contain_a_path_or_home_dir() {
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let signed = sign_card(a_card(), &kp).unwrap();
        for blob in [signed.to_json().unwrap(), signed.to_magnet().unwrap()] {
            let lower = blob.to_ascii_lowercase();
            assert!(!lower.contains("/home/"), "leak in: {blob}");
            assert!(!lower.contains(".gguf"), "leak in: {blob}");
            assert!(!lower.contains("\\users\\"), "leak in: {blob}");
        }
    }

    #[test]
    fn a_card_with_a_hostile_model_name_is_never_signed_or_trusted() {
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let mut c = a_card();
        c.model_id = "x\" onmouseover=\"alert(1)".into();
        assert!(matches!(sign_card(c, &kp), Err(CardError::Malformed(_))));
        // A card signed by a build without the check is refused on import before its signature is
        // even looked at.
        let mut signed = sign_card(a_card(), &kp).unwrap();
        signed.model_id = "<b>x</b>".into();
        assert!(matches!(verify_card(&signed, now_before_expiry()), Err(CardError::Malformed(_))));
    }

    #[test]
    fn json_and_magnet_round_trip_to_the_same_card() {
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let signed = sign_card(a_card(), &kp).unwrap();
        let from_json = Card::from_json(&signed.to_json().unwrap()).unwrap();
        assert_eq!(from_json, signed);
        let from_magnet = Card::from_magnet(&signed.to_magnet().unwrap()).unwrap();
        assert_eq!(from_magnet, signed);
        // Both still verify.
        assert!(verify_card(&from_json, now_before_expiry()).is_ok());
        assert!(verify_card(&from_magnet, now_before_expiry()).is_ok());
    }

    #[test]
    fn from_magnet_rejects_a_non_card_string() {
        assert!(Card::from_magnet("magnet:?xt=urn:btih:...").is_err());
        assert!(Card::from_magnet("openhydra:card:!!!not-base64!!!").is_err());
    }

    #[test]
    fn a_paid_card_round_trips_its_rate() {
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let mut c = a_card();
        c.pricing_mode = PricingMode::Paid;
        c.rate_card = Some(RateCard { in_per_mtok: 50, out_per_mtok: 150, unit: "credits".into() });
        let signed = sign_card(c, &kp).unwrap();
        let v = verify_card(&signed, now_before_expiry()).unwrap();
        assert_eq!(v.card.rate_card.unwrap().out_per_mtok, 150);
    }

    #[test]
    fn a_leaky_canonical_id_or_weight_hash_is_never_signed_or_trusted() {
        // Review fix (MEDIUM): the leak-marker scan must cover canonical_id + weight_hash, not only
        // model_id — otherwise a path/username/weight-file name in canonical_id is signed and trusted.
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let leaky = [
            ("qwen3/2b/int4/home/alice-hash", ""),   // "/home/" + username mid canonical_id
            ("qwen-2b-q4.safetensors", ""),          // weight-file name in canonical_id
            ("qwen3/2b/int4/ok", "MODEL.GGUF"),      // uppercase weight-file name in weight_hash
        ];
        for (cid, wh) in leaky {
            let mut c = a_card();
            c.canonical_id = cid.into();
            c.weight_hash = wh.into();
            assert!(
                matches!(sign_card(c, &kp), Err(CardError::PathLeak(_))),
                "must reject canonical_id={cid:?} weight_hash={wh:?}"
            );
        }
        // A clean, legitimately-slashed canonical_id still passes.
        assert!(sign_card(a_card(), &kp).is_ok());
        // A `/unix/<path>` addr_hint (would leak a filesystem path) is rejected.
        let mut u = a_card();
        u.addr_hints = vec!["/unix/home/alice/.openhydra/sock".into()];
        assert!(matches!(sign_card(u, &kp), Err(CardError::PathLeak(_))));
    }

    #[test]
    fn a_delimiter_in_a_fielded_string_is_rejected_on_sign_and_verify() {
        // Review fix (LOW): keep card_canonical_bytes injective — no field may carry a `\n`, and no
        // modality/addr_hint may carry a `,` (which would collide with join(",")).
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let mut nl = a_card();
        nl.region = Some("us\nmalicious=1".into());
        assert!(matches!(sign_card(nl, &kp), Err(CardError::Malformed(_))));
        let mut comma_mod = a_card();
        comma_mod.capability.modalities = vec!["text,image".into()];
        assert!(matches!(sign_card(comma_mod, &kp), Err(CardError::Malformed(_))));
        let mut comma_hint = a_card();
        comma_hint.addr_hints = vec!["/ip4/1.2.3.4/tcp/1,evil".into()];
        assert!(matches!(sign_card(comma_hint, &kp), Err(CardError::Malformed(_))));

        // A hostile pre-signed malformed card (bypassing sign_card's gate) is rejected on verify too.
        let mut c = a_card();
        c.region = Some("x\ny".into());
        let ed = kp.public().try_into_ed25519().unwrap();
        c.public_key = hex::encode(ed.to_bytes());
        c.libp2p_peer_id = libp2p::PeerId::from_public_key(&kp.public()).to_string();
        c.sig_alg = SigAlg::Ed25519.to_u8();
        c.signature = b64_encode(&kp.sign(&card_canonical_bytes(&c)).unwrap());
        assert!(matches!(verify_card(&c, now_before_expiry()), Err(CardError::Malformed(_))));
    }
}

/// Schema 3 (holder key + source link), frozen bytes of schemas 1 and 2, and the link forms.
#[cfg(test)]
mod schema3_tests {
    use super::*;

    /// Made with the card code as it was in v0.3.25 (unchanged up to schema 3; key = 32 bytes of 7).
    const S1_BYTES: &str = "openhydra-card-v1\nsig_alg=1\nschema_version=1\nopenhydra_peer_id=fe812c12f3ab4ce6\nlibp2p_peer_id=12D3KooWRawPbxPtP1eZaJpumGnyWX2DcUyd3RQnydr3eAto4Az7\npublic_key=ea4a6c63e29c520abef5507b132ec5f9954776aebebe7b92421eea691446d22c\nmodel_id=qwen2.5:0.5b\ncanonical_id=qwen2/0.5b/q4_k_m/abc\nweight_hash=sha256:aa\ncap_params=0.5b\ncap_context_length=0\ncap_max_output_tokens=0\ncap_modalities=text\npricing_mode=reciprocal\nrate_in=0\nrate_out=0\nrate_unit=\naup_uncensored=false\naup_nsfw=false\nregion=in\naddr_hints=\nsigned_at=1765000000000\nexpires_at=4000000000000";
    const S1_MAGNET: &str = "openhydra:card:sm5zY2hlbWFfdmVyc2lvbgFxb3Blbmh5ZHJhX3BlZXJfaWRwZmU4MTJjMTJmM2FiNGNlNm5saWJwMnBfcGVlcl9pZHg0MTJEM0tvb1dSYXdQYnhQdFAxZVphSnB1bUdueVdYMkRjVXlkM1JRbnlkcjNlQXRvNEF6N2pwdWJsaWNfa2V5eEBlYTRhNmM2M2UyOWM1MjBhYmVmNTUwN2IxMzJlYzVmOTk1NDc3NmFlYmViZTdiOTI0MjFlZWE2OTE0NDZkMjJjaG1vZGVsX2lkbHF3ZW4yLjU6MC41YmxjYW5vbmljYWxfaWR1cXdlbjIvMC41Yi9xNF9rX20vYWJja3dlaWdodF9oYXNoaXNoYTI1NjphYWpjYXBhYmlsaXR5pGZwYXJhbXNkMC41Ym5jb250ZXh0X2xlbmd0aABxbWF4X291dHB1dF90b2tlbnMAam1vZGFsaXRpZXOBZHRleHRscHJpY2luZ19tb2RlanJlY2lwcm9jYWxpcmF0ZV9jYXJk9mlhdXBfZmxhZ3OianVuY2Vuc29yZWT0ZG5zZnf0ZnJlZ2lvbmJpbmphZGRyX2hpbnRzgHBzd2FybV9wdWJsaWNfa2V5YGlzaWduZWRfYXQbAAABmvIysgBqZXhwaXJlc19hdBsAAAOjUpRAAGdzaWdfYWxnAWlzaWduYXR1cmV4WEFndGgwU2ljNndJWGhHYUN4bE5LY1Q0Y3ByNUhMalRnZmFtelFGTTlVdVRhV0N6TjNrclJ2Y2hRaGlwWVRPMW4yZlc0c0FkWW9ZcnFnN3ZVTWppekFnPT0=";
    const S2_BYTES: &str = "openhydra-card-v1\nsig_alg=1\nschema_version=2\nopenhydra_peer_id=fe812c12f3ab4ce6\nlibp2p_peer_id=12D3KooWRawPbxPtP1eZaJpumGnyWX2DcUyd3RQnydr3eAto4Az7\npublic_key=ea4a6c63e29c520abef5507b132ec5f9954776aebebe7b92421eea691446d22c\nmodel_id=qwen2.5:0.5b\ncanonical_id=qwen2/0.5b/q4_k_m/abc\nweight_hash=sha256:aa\ncap_params=0.5b\ncap_context_length=0\ncap_max_output_tokens=0\ncap_modalities=text\npricing_mode=paid\nrate_in=100000\nrate_out=300000\nrate_unit=usdc\naup_uncensored=false\naup_nsfw=false\nregion=in\naddr_hints=\nsigned_at=1765000000000\nexpires_at=4000000000000\nswarm_public_key=abababababababababababababababababababababababababababababababab";
    const S2_MAGNET: &str = "openhydra:card:sm5zY2hlbWFfdmVyc2lvbgJxb3Blbmh5ZHJhX3BlZXJfaWRwZmU4MTJjMTJmM2FiNGNlNm5saWJwMnBfcGVlcl9pZHg0MTJEM0tvb1dSYXdQYnhQdFAxZVphSnB1bUdueVdYMkRjVXlkM1JRbnlkcjNlQXRvNEF6N2pwdWJsaWNfa2V5eEBlYTRhNmM2M2UyOWM1MjBhYmVmNTUwN2IxMzJlYzVmOTk1NDc3NmFlYmViZTdiOTI0MjFlZWE2OTE0NDZkMjJjaG1vZGVsX2lkbHF3ZW4yLjU6MC41YmxjYW5vbmljYWxfaWR1cXdlbjIvMC41Yi9xNF9rX20vYWJja3dlaWdodF9oYXNoaXNoYTI1NjphYWpjYXBhYmlsaXR5pGZwYXJhbXNkMC41Ym5jb250ZXh0X2xlbmd0aABxbWF4X291dHB1dF90b2tlbnMAam1vZGFsaXRpZXOBZHRleHRscHJpY2luZ19tb2RlZHBhaWRpcmF0ZV9jYXJko2tpbl9wZXJfbXRvaxoAAYagbG91dF9wZXJfbXRvaxoABJPgZHVuaXRkdXNkY2lhdXBfZmxhZ3OianVuY2Vuc29yZWT0ZG5zZnf0ZnJlZ2lvbmJpbmphZGRyX2hpbnRzgHBzd2FybV9wdWJsaWNfa2V5eEBhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiaXNpZ25lZF9hdBsAAAGa8jKyAGpleHBpcmVzX2F0GwAAA6NSlEAAZ3NpZ19hbGcBaXNpZ25hdHVyZXhYWE9pM0sydmRTdVJVeHhSdzRobWxLOWhLMWpVaXJzX1pxbEpOUm9MLXYyLUxhS29jYmdOSkJzWV9BU3VKU09vOGlMdE1KeEVkb3laUDFHeTdGQ1lMQ0E9PQ==";
    const NOW: u64 = 1_800_000_000_000;
    /// The link of the card [`TC_BYTES`] describes.
    pub(crate) const TC_MAGNET: &str = "openhydra:card:sm5zY2hlbWFfdmVyc2lvbgNxb3Blbmh5ZHJhX3BlZXJfaWRwZmU4MTJjMTJmM2FiNGNlNm5saWJwMnBfcGVlcl9pZHg0MTJEM0tvb1dSYXdQYnhQdFAxZVphSnB1bUdueVdYMkRjVXlkM1JRbnlkcjNlQXRvNEF6N2pwdWJsaWNfa2V5eEBlYTRhNmM2M2UyOWM1MjBhYmVmNTUwN2IxMzJlYzVmOTk1NDc3NmFlYmViZTdiOTI0MjFlZWE2OTE0NDZkMjJjaG1vZGVsX2lkbHF3ZW4yLjU6MC41YmxjYW5vbmljYWxfaWR1cXdlbjIvMC41Yi9xNF9rX20vYWJja3dlaWdodF9oYXNoaXNoYTI1NjphYWpjYXBhYmlsaXR5pWZwYXJhbXNkMC41Ym5jb250ZXh0X2xlbmd0aABxbWF4X291dHB1dF90b2tlbnMAam1vZGFsaXRpZXOBZHRleHRsdG9vbF9jYWxsaW5naXN1cHBvcnRlZGxwcmljaW5nX21vZGVqcmVjaXByb2NhbGlyYXRlX2NhcmT2aWF1cF9mbGFnc6JqdW5jZW5zb3JlZPRkbnNmd_RmcmVnaW9uYmluamFkZHJfaGludHOAcHN3YXJtX3B1YmxpY19rZXlgaXNpZ25lZF9hdBsAAAGa8jKyAGpleHBpcmVzX2F0GwAAA6NSlEAAZ3NpZ19hbGcBaXNpZ25hdHVyZXhYUEZ6QkxXaFJSU1R5ZU9iMkQ3bG5WWENjdjRWeDR3T2FBNmhxQ1c1bm1zUWdBYjdvWHNFSDU5aGZqOHRoZnlLbHRkeUtCUmNodktOZFZaTmlNWjRFQVE9PQ==";

    fn kp() -> libp2p::identity::Keypair {
        libp2p::identity::Keypair::ed25519_from_bytes([7u8; 32]).unwrap()
    }

    fn base() -> Card {
        let mut c = Card::new_unsigned("x", "qwen2.5:0.5b", 1_765_000_000_000, 4_000_000_000_000);
        c.canonical_id = "qwen2/0.5b/q4_k_m/abc".into();
        c.weight_hash = "sha256:aa".into();
        c.capability = Capability { params: "0.5b".into(), context_length: 0, max_output_tokens: 0, modalities: vec!["text".into()], tool_calling: None };
        c.region = Some("in".into());
        c
    }

    fn secret() -> HolderSecret {
        HolderSecret::from_seed([9u8; 32])
    }

    fn holder_card() -> Card {
        let mut c = base();
        c.holder_key = secret().public_key_hex();
        c.source = "ollama:library/qwen2.5@0.5b".into();
        sign_card(c, &kp()).unwrap()
    }

    /// Hand-sign whatever `c` says (bypassing sign_card's rules), as a hostile or older signer could.
    fn hand_sign(mut c: Card) -> Card {
        let k = kp();
        c.public_key = hex::encode(k.public().try_into_ed25519().unwrap().to_bytes());
        c.libp2p_peer_id = libp2p::PeerId::from_public_key(&k.public()).to_string();
        c.openhydra_peer_id = crate::identity::openhydra_peer_id(&hex::decode(&c.public_key).unwrap());
        c.signature = b64_encode(&k.sign(&card_canonical_bytes(&c)).unwrap());
        c
    }

    #[test]
    fn schema_1_and_2_cards_from_before_are_byte_for_byte_unchanged() {
        for (bytes, magnet, schema) in [(S1_BYTES, S1_MAGNET, 1), (S2_BYTES, S2_MAGNET, 2)] {
            let c = Card::from_magnet(magnet).unwrap();
            assert_eq!(c.schema_version, schema);
            assert_eq!(String::from_utf8(card_canonical_bytes(&c)).unwrap(), bytes, "schema {schema} preimage");
            verify_card(&c, NOW).unwrap();
            // Re-encoded by this build: the same link (the new fields are left out when empty).
            assert_eq!(c.to_magnet().unwrap(), magnet);
            assert_eq!(CardLink::from_magnet(magnet).unwrap().to_magnet().unwrap(), magnet);
            assert_eq!(CardLink::from_magnet(magnet).unwrap().key_state(), HolderKeyState::NotHolder);
            // And this build signs the same card to the same bytes and link.
            let mut again = base();
            if schema == 2 {
                again.swarm_public_key = "ab".repeat(32);
                again.pricing_mode = PricingMode::Paid;
                again.rate_card = Some(RateCard { in_per_mtok: 100_000, out_per_mtok: 300_000, unit: "usdc".into() });
            }
            assert_eq!(sign_card(again, &kp()).unwrap().to_magnet().unwrap(), magnet);
        }
    }

    #[test]
    fn a_schema_3_card_signs_both_lines_frozen() {
        let c = holder_card();
        assert_eq!(c.schema_version, 3);
        assert!(c.is_holder());
        let bytes = String::from_utf8(card_canonical_bytes(&c)).unwrap();
        let tail = format!("\nswarm_public_key=\nholder_key={}\nsource=ollama:library/qwen2.5@0.5b", secret().public_key_hex());
        assert!(bytes.ends_with(&tail), "{bytes}");
        assert_eq!(
            bytes,
            "openhydra-card-v1\nsig_alg=1\nschema_version=3\nopenhydra_peer_id=fe812c12f3ab4ce6\nlibp2p_peer_id=12D3KooWRawPbxPtP1eZaJpumGnyWX2DcUyd3RQnydr3eAto4Az7\npublic_key=ea4a6c63e29c520abef5507b132ec5f9954776aebebe7b92421eea691446d22c\nmodel_id=qwen2.5:0.5b\ncanonical_id=qwen2/0.5b/q4_k_m/abc\nweight_hash=sha256:aa\ncap_params=0.5b\ncap_context_length=0\ncap_max_output_tokens=0\ncap_modalities=text\npricing_mode=reciprocal\nrate_in=0\nrate_out=0\nrate_unit=\naup_uncensored=false\naup_nsfw=false\nregion=in\naddr_hints=\nsigned_at=1765000000000\nexpires_at=4000000000000\nswarm_public_key=\nholder_key=fd1724385aa0c75b64fb78cd602fa1d991fdebf76b13c58ed702eac835e9f618\nsource=ollama:library/qwen2.5@0.5b"
        );
        verify_card(&c, NOW).unwrap();
        // Each signed line is covered: changing the key or the link breaks the signature.
        let mut t = c.clone();
        t.holder_key = HolderSecret::from_seed([8u8; 32]).public_key_hex();
        assert_eq!(verify_card(&t, NOW).unwrap_err(), CardError::BadSignature);
        let mut t = c.clone();
        t.source = "ollama:library/qwen2.5@7b".into();
        assert_eq!(verify_card(&t, NOW).unwrap_err(), CardError::BadSignature);
        // A source-only (public) card is schema 3 too; a key-only card too.
        let mut p = base();
        p.source = "hf:unsloth/gemma-3-4b-it-GGUF@main".into();
        let p = sign_card(p, &kp()).unwrap();
        assert_eq!((p.schema_version, p.is_holder()), (3, false));
        assert!(String::from_utf8(card_canonical_bytes(&p)).unwrap().ends_with("\nswarm_public_key=\nholder_key=\nsource=hf:unsloth/gemma-3-4b-it-GGUF@main"));
        verify_card(&p, NOW).unwrap();
        assert_eq!(p.source_link().unwrap().org(), Some("unsloth"));
        // A group card that states its source: schema 3 with the swarm line.
        let mut g = base();
        g.swarm_public_key = "ab".repeat(32);
        g.source = "hf:unsloth/gemma-3-4b-it-GGUF@main".into();
        let g = sign_card(g, &kp()).unwrap();
        assert_eq!(g.schema_version, 3);
        verify_card(&g, NOW).unwrap();
    }

    #[test]
    fn schema_3_rules_on_sign_and_verify() {
        // Key and swarm together.
        let mut both = base();
        both.holder_key = secret().public_key_hex();
        both.swarm_public_key = "ab".repeat(32);
        assert!(matches!(sign_card(both.clone(), &kp()), Err(CardError::Malformed(_))));
        both.schema_version = 3;
        assert!(matches!(verify_card(&hand_sign(both), NOW), Err(CardError::Malformed(_))));
        // A key or a source stapled onto an older schema.
        for schema in [1, 2] {
            let mut k = base();
            k.schema_version = schema;
            if schema == 2 {
                k.swarm_public_key = "ab".repeat(32);
            }
            let mut with_key = k.clone();
            with_key.holder_key = secret().public_key_hex();
            assert!(matches!(verify_card(&hand_sign(with_key), NOW), Err(CardError::Malformed(_))), "schema {schema} + key");
            let mut with_src = k.clone();
            with_src.source = "hf:a/b@main".into();
            assert!(matches!(verify_card(&hand_sign(with_src), NOW), Err(CardError::Malformed(_))), "schema {schema} + source");
        }
        // Schema 3 with neither.
        let mut empty = base();
        empty.schema_version = 3;
        assert!(matches!(verify_card(&hand_sign(empty), NOW), Err(CardError::Malformed(_))));
        // A junk key: wrong length, upper case, not a point.
        for junk in ["ab".to_string(), secret().public_key_hex().to_ascii_uppercase(), "zz".repeat(32)] {
            let mut j = base();
            j.holder_key = junk.clone();
            assert!(matches!(sign_card(j, &kp()), Err(CardError::Malformed(_))), "{junk}");
        }
        // A source that isn't a link; one with markup; a path.
        for bad in ["https://evil.example/x y", "hf:a/<b>@main", "hf:a/b\n@main"] {
            let mut b = base();
            b.source = bad.into();
            assert!(sign_card(b.clone(), &kp()).is_err(), "{bad:?}");
            b.schema_version = 3;
            assert!(verify_card(&hand_sign(b), NOW).is_err(), "{bad:?}");
        }
        let mut leak = base();
        leak.source = "hf:users/x.gguf@main".into();
        leak.schema_version = 3;
        assert!(matches!(verify_card(&hand_sign(leak), NOW), Err(CardError::PathLeak(_))), "the privacy scan covers source");
        // An unknown kind verifies (read as no link) but this build doesn't write it.
        let mut future = base();
        future.source = "civitai:123/456@1".into();
        assert!(sign_card(future.clone(), &kp()).is_err(), "this build writes only links it reads");
        future.schema_version = 3;
        let v = verify_card(&hand_sign(future), NOW).unwrap();
        assert!(v.card.source_link().is_none(), "an unknown kind reads as no link");
        // Older builds' answer to a schema-3 card is the schema refusal (checked here at 4).
        let mut newer = holder_card();
        newer.schema_version = 4;
        assert_eq!(verify_card(&hand_sign(newer), NOW).unwrap_err(), CardError::UnsupportedSchema(4));
    }

    /// 11 Dec 2026: a public card whose only schema-3 field is the tool-calling statement.
    const TC_BYTES: &str = "openhydra-card-v1\nsig_alg=1\nschema_version=3\nopenhydra_peer_id=fe812c12f3ab4ce6\nlibp2p_peer_id=12D3KooWRawPbxPtP1eZaJpumGnyWX2DcUyd3RQnydr3eAto4Az7\npublic_key=ea4a6c63e29c520abef5507b132ec5f9954776aebebe7b92421eea691446d22c\nmodel_id=qwen2.5:0.5b\ncanonical_id=qwen2/0.5b/q4_k_m/abc\nweight_hash=sha256:aa\ncap_params=0.5b\ncap_context_length=0\ncap_max_output_tokens=0\ncap_modalities=text\npricing_mode=reciprocal\nrate_in=0\nrate_out=0\nrate_unit=\naup_uncensored=false\naup_nsfw=false\nregion=in\naddr_hints=\nsigned_at=1765000000000\nexpires_at=4000000000000\nswarm_public_key=\nholder_key=\nsource=\ncap_tool_calling=supported";

    fn tool_card(t: Option<ToolCalling>, source: &str) -> Card {
        let mut c = base();
        c.source = source.into();
        c.capability.tool_calling = t;
        sign_card(c, &kp()).unwrap()
    }

    #[test]
    fn item8_a_tool_calling_statement_is_one_more_signed_line_frozen() {
        let c = tool_card(Some(ToolCalling::Supported), "");
        assert_eq!(c.schema_version, 3, "stating tool-calling makes a schema-3 card");
        assert_eq!(String::from_utf8(card_canonical_bytes(&c)).unwrap(), TC_BYTES);
        verify_card(&c, NOW).unwrap();
        assert_eq!(c.to_magnet().unwrap(), TC_MAGNET, "frozen link (the website's tests use it)");
        let n = tool_card(Some(ToolCalling::Supported), "hf:unsloth/gemma-3-4b-it-GGUF@main");
        assert!(String::from_utf8(card_canonical_bytes(&n)).unwrap().ends_with("\nsource=hf:unsloth/gemma-3-4b-it-GGUF@main\ncap_tool_calling=supported"));
        verify_card(&n, NOW).unwrap();
        // The line is covered: adding or removing the statement breaks the signature.
        let mut x = c.clone();
        x.capability.tool_calling = None;
        assert!(verify_card(&x, NOW).is_err());
        let mut x = n.clone();
        x.capability.tool_calling = None;
        assert_eq!(verify_card(&x, NOW).unwrap_err(), CardError::BadSignature);
        let mut x = tool_card(None, "hf:unsloth/gemma-3-4b-it-GGUF@main");
        x.capability.tool_calling = Some(ToolCalling::Supported);
        assert_eq!(verify_card(&x, NOW).unwrap_err(), CardError::BadSignature);
        // Without the statement a source card's bytes end at `source=` as before.
        let none = tool_card(None, "hf:unsloth/gemma-3-4b-it-GGUF@main");
        assert!(String::from_utf8(card_canonical_bytes(&none)).unwrap().ends_with("\nsource=hf:unsloth/gemma-3-4b-it-GGUF@main"));
        assert!(!none.to_json().unwrap().contains("tool_calling"), "not stated: left out of the JSON");
    }

    #[test]
    fn item8_tool_calling_round_trips_in_every_encoding() {
        for t in [None, Some(ToolCalling::Supported)] {
            for src in ["", "ollama:library/qwen2.5@0.5b"] {
                if t.is_none() && src.is_empty() {
                    continue; // that is a schema-1 card (the frozen S1 test)
                }
                let c = tool_card(t, src);
                let json = c.to_json().unwrap();
                assert_eq!(json.contains("\"tool_calling\""), t.is_some(), "{json}");
                if let Some(t) = t {
                    assert!(json.contains(&format!("\"tool_calling\": \"{}\"", t.tag())), "{json}");
                }
                for back in [Card::from_json(&json).unwrap(), Card::from_magnet(&c.to_magnet().unwrap()).unwrap(), CardLink::parse(&c.to_magnet().unwrap()).unwrap().card, CardLink::from_file_json(&json).unwrap().card] {
                    assert_eq!(back, c);
                    assert_eq!(back.capability.tool_calling, t);
                    verify_card(&back, NOW).unwrap();
                }
            }
            // A holder card with its key, in a link and a file.
            let mut h = base();
            h.holder_key = secret().public_key_hex();
            h.capability.tool_calling = t;
            let h = sign_card(h, &kp()).unwrap();
            let link = CardLink { card: h.clone(), holder_secret: Some(secret()) };
            for back in [CardLink::from_magnet(&link.to_magnet().unwrap()).unwrap(), CardLink::from_file_json(&link.to_file_json().unwrap()).unwrap()] {
                assert_eq!(back.card, h);
                assert_eq!(back.key_state(), HolderKeyState::Present);
                verify_card(&back.card, NOW).unwrap();
            }
        }
    }

    #[test]
    fn item8_tool_calling_rules_on_sign_and_verify() {
        // Stapled onto an older schema (hand-signed, as an older or hostile signer could).
        for schema in [1, 2] {
            let mut c = base();
            c.schema_version = schema;
            if schema == 2 {
                c.swarm_public_key = "ab".repeat(32);
            }
            c.capability.tool_calling = Some(ToolCalling::Supported);
            assert!(matches!(verify_card(&hand_sign(c), NOW), Err(CardError::Malformed(_))), "schema {schema}");
        }
        // Schema 3 carried by the statement alone is well formed.
        let mut only = base();
        only.schema_version = 3;
        only.capability.tool_calling = Some(ToolCalling::Supported);
        verify_card(&hand_sign(only), NOW).unwrap();
        // An unknown value is not a card this build reads (JSON and CBOR alike).
        let json = tool_card(Some(ToolCalling::Supported), "").to_json().unwrap().replace("\"supported\"", "\"sometimes\"");
        assert!(Card::from_json(&json).is_err());
        assert!(CardLink::parse(&json).is_err());
        // Review finding 2 (11 Dec 2026): "not supported" (and "not reported") name the engine, so a
        // card never says them: tool-calling is stated as "supported" or not at all, and a card
        // claiming anything else is refused like any unknown value, JSON and CBOR alike.
        for other in ["not_supported", "not_reported"] {
            let json = tool_card(Some(ToolCalling::Supported), "").to_json().unwrap().replace("\"supported\"", &format!("\"{other}\""));
            assert!(Card::from_json(&json).is_err(), "{other}");
            assert!(CardLink::parse(&json).is_err(), "{other}");
            let v: serde_json::Value = serde_json::from_str(&json).unwrap();
            let cbor = {
                let mut b = Vec::new();
                ciborium::into_writer(&v, &mut b).unwrap();
                b
            };
            assert!(ciborium::from_reader::<Card, _>(cbor.as_slice()).is_err(), "{other} in CBOR");
        }
        // A card from v0.3.25's point of view: schema 3 is refused as newer (checked here at 4).
        let mut newer = base();
        newer.schema_version = 4;
        newer.capability.tool_calling = Some(ToolCalling::Supported);
        assert_eq!(verify_card(&hand_sign(newer), NOW).unwrap_err(), CardError::UnsupportedSchema(4));
    }

    #[test]
    fn item8_a_card_without_the_statement_is_byte_identical_to_before() {
        // The frozen schema-1 and -2 links decode with no statement and re-encode to the same link
        // (also checked by `schema_1_and_2_cards_from_before_are_byte_for_byte_unchanged`); a
        // schema-3 card without it keeps the 9 Dec frozen bytes.
        for magnet in [S1_MAGNET, S2_MAGNET] {
            let c = Card::from_magnet(magnet).unwrap();
            assert_eq!(c.capability.tool_calling, None);
            assert_eq!(c.to_magnet().unwrap(), magnet);
            assert!(!c.to_json().unwrap().contains("tool_calling"));
        }
        let h = holder_card();
        assert_eq!(h.capability.tool_calling, None);
        assert!(String::from_utf8(card_canonical_bytes(&h)).unwrap().ends_with("\nsource=ollama:library/qwen2.5@0.5b"));
    }

    #[test]
    fn the_link_and_file_carry_the_secret_beside_the_card() {
        let c = holder_card();
        let link = CardLink { card: c.clone(), holder_secret: Some(secret()) };
        assert_eq!(link.key_state(), HolderKeyState::Present);
        for back in [CardLink::from_magnet(&link.to_magnet().unwrap()).unwrap(), CardLink::from_file_json(&link.to_file_json().unwrap()).unwrap(), CardLink::parse(&link.to_magnet().unwrap()).unwrap()] {
            assert_eq!(back.card, c);
            verify_card(&back.card, NOW).unwrap();
            assert_eq!(back.key_state(), HolderKeyState::Present);
            assert_eq!(back.usable_secret().unwrap().public_key_hex(), c.holder_key);
        }
        // An older reader decodes the same link as the bare card (the extra field is ignored).
        assert_eq!(Card::from_magnet(&link.to_magnet().unwrap()).unwrap(), c);
        assert_eq!(Card::from_json(&link.to_file_json().unwrap()).unwrap(), c);
        // Without the secret: "missing its key"; with another card's: "mismatch".
        let bare = CardLink::from_magnet(&c.to_magnet().unwrap()).unwrap();
        assert_eq!(bare.key_state(), HolderKeyState::Missing);
        assert!(bare.usable_secret().is_none());
        let wrong = CardLink { card: c.clone(), holder_secret: Some(HolderSecret::from_seed([1u8; 32])) };
        assert_eq!(wrong.key_state(), HolderKeyState::Mismatch);
        assert!(wrong.to_magnet().is_err(), "a key is written only beside its own card");
        // A damaged key: refused without quoting it.
        let mut v: serde_json::Value = serde_json::from_str(&link.to_file_json().unwrap()).unwrap();
        v["holder_secret"] = serde_json::Value::String("AAAA".into());
        let err = CardLink::from_file_json(&v.to_string()).unwrap_err().to_string();
        assert!(err.contains("damaged") && !err.contains("AAAA"), "{err}");
        // A secret beside a public card is ignored.
        let p = CardLink { card: sign_card(base(), &kp()).unwrap(), holder_secret: None };
        assert_eq!(p.to_magnet().unwrap(), p.card.to_magnet().unwrap());
    }

    #[test]
    fn the_secret_never_prints() {
        let s = secret();
        let b64 = s.to_b64();
        let hexed = hex::encode([9u8; 32]);
        let link = CardLink { card: holder_card(), holder_secret: Some(s.clone()) };
        for shown in [format!("{s:?}"), format!("{link:?}"), format!("{:?}", Some(&s)), format!("{:#?}", link)] {
            assert!(!shown.contains(&b64) && !shown.contains(&hexed), "the seed leaked into Debug output");
            assert!(!shown.contains("[9, 9"), "the seed's bytes leaked into Debug output");
        }
        assert_eq!(format!("{s:?}"), "HolderSecret(<redacted>)");
        // The magnet does carry it (that is the link's purpose), and the card alone never does.
        let card_json = link.card.to_json().unwrap();
        assert!(!card_json.contains(&b64) && !card_json.contains("holder_secret"));
    }

    #[test]
    fn the_links_key_is_created_once_private_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sub").join("card-links.key");
        let a = LinksKey::load_or_create(&path).unwrap();
        let b = LinksKey::load_or_create(&path).unwrap();
        assert_eq!(a.as_bytes(), b.as_bytes(), "created once, then read");
        assert_eq!(std::fs::read(&path).unwrap().len(), 32);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert_eq!(format!("{a:?}"), "LinksKey(<redacted>)");
        assert!(std::fs::read_dir(path.parent().unwrap()).unwrap().count() == 1, "no temporary file left");
        std::fs::write(&path, b"short").unwrap();
        let err = LinksKey::load_or_create(&path).unwrap_err();
        assert!(err.contains("damaged") && !err.contains("short"), "{err}");
    }

    /// Windows run 11 Dec, D5: the owner-only step the agent passes (on Windows, the access list)
    /// is applied to the new key's file while it is still empty, and to a key already there.
    #[test]
    fn the_links_key_file_is_made_owner_only_before_its_first_byte() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("card-links.key");
        let seen = std::sync::Mutex::new(Vec::new());
        let hook = |p: &std::path::Path| -> Result<(), String> {
            seen.lock().unwrap().push((p.to_path_buf(), std::fs::metadata(p).map(|m| m.len()).unwrap_or(u64::MAX)));
            Ok(())
        };
        LinksKey::load_or_create_with(&path, &hook).unwrap();
        {
            let s = seen.lock().unwrap();
            assert_eq!(s.len(), 1, "once, on creation");
            assert_ne!(s[0].0, path, "on the file being written, before it is linked into place");
            assert_eq!(s[0].1, 0, "while it is still empty");
        }
        LinksKey::load_or_create_with(&path, &hook).unwrap();
        assert_eq!(seen.lock().unwrap().last().unwrap(), &(path.clone(), 32), "a key already there too");
        // A refusal before the first byte leaves no key and no temporary file.
        let other = dir.path().join("sub");
        std::fs::create_dir(&other).unwrap();
        let err = LinksKey::load_or_create_with(&other.join("card-links.key"), &|_| Err("no".into())).unwrap_err();
        assert!(err.contains("Couldn't create the card-links key"), "{err}");
        assert_eq!(std::fs::read_dir(&other).unwrap().count(), 0);
    }

    #[test]
    fn derivation_and_proof_are_fixed() {
        let master = [3u8; 32];
        let salt = [5u8; CARD_SALT_BYTES];
        let a = HolderSecret::derive(&master, &salt);
        assert_eq!(a.public_key_hex(), HolderSecret::derive(&master, &salt).public_key_hex(), "the same inputs give the same key");
        assert_ne!(a.public_key_hex(), HolderSecret::derive(&master, &[6u8; CARD_SALT_BYTES]).public_key_hex(), "another salt, another key");
        assert_ne!(a.public_key_hex(), HolderSecret::derive(&[4u8; 32], &salt).public_key_hex(), "another master, another key");
        assert_eq!(a.public_key_hex(), "0425f7369e7cc62b433fa1e999a505e4542bd8f8e37a1acae6b3c7b875e41237", "frozen derivation");
        assert!(holder_key_ok(&a.public_key_hex()));
        assert!(!holder_key_ok(&"0".repeat(64)), "a small-order point is never a holder key");
        let msg = holder_proof_message("12D3KooWprov", "12D3KooWcons", "qwen2.5:0.5b", "00ff", &a.public_key_hex()).unwrap();
        assert_eq!(
            String::from_utf8(msg.clone()).unwrap(),
            format!("openhydra-card-proof-v1\nprovider=12D3KooWprov\nconsumer=12D3KooWcons\nmodel=qwen2.5:0.5b\nnonce=00ff\nholder_key={}", a.public_key_hex())
        );
        let sig = a.sign(&msg);
        assert!(verify_holder_proof(&a.public_key_hex(), &msg, &sig));
        let mut other = msg.clone();
        other[30] ^= 1;
        assert!(!verify_holder_proof(&a.public_key_hex(), &other, &sig));
        assert!(!verify_holder_proof(&secret().public_key_hex(), &msg, &sig));
        assert!(holder_proof_message("a\nb", "c", "m", "00", "k").is_none());
    }
}

/// Frozen values other modules' tests use.
#[cfg(test)]
pub(crate) mod tests_support {
    /// The frozen schema-1 card (made with the v0.3.25 card code, key = 32 bytes of 7).
    pub const S1_MAGNET: &str = "openhydra:card:sm5zY2hlbWFfdmVyc2lvbgFxb3Blbmh5ZHJhX3BlZXJfaWRwZmU4MTJjMTJmM2FiNGNlNm5saWJwMnBfcGVlcl9pZHg0MTJEM0tvb1dSYXdQYnhQdFAxZVphSnB1bUdueVdYMkRjVXlkM1JRbnlkcjNlQXRvNEF6N2pwdWJsaWNfa2V5eEBlYTRhNmM2M2UyOWM1MjBhYmVmNTUwN2IxMzJlYzVmOTk1NDc3NmFlYmViZTdiOTI0MjFlZWE2OTE0NDZkMjJjaG1vZGVsX2lkbHF3ZW4yLjU6MC41YmxjYW5vbmljYWxfaWR1cXdlbjIvMC41Yi9xNF9rX20vYWJja3dlaWdodF9oYXNoaXNoYTI1NjphYWpjYXBhYmlsaXR5pGZwYXJhbXNkMC41Ym5jb250ZXh0X2xlbmd0aABxbWF4X291dHB1dF90b2tlbnMAam1vZGFsaXRpZXOBZHRleHRscHJpY2luZ19tb2RlanJlY2lwcm9jYWxpcmF0ZV9jYXJk9mlhdXBfZmxhZ3OianVuY2Vuc29yZWT0ZG5zZnf0ZnJlZ2lvbmJpbmphZGRyX2hpbnRzgHBzd2FybV9wdWJsaWNfa2V5YGlzaWduZWRfYXQbAAABmvIysgBqZXhwaXJlc19hdBsAAAOjUpRAAGdzaWdfYWxnAWlzaWduYXR1cmV4WEFndGgwU2ljNndJWGhHYUN4bE5LY1Q0Y3ByNUhMalRnZmFtelFGTTlVdVRhV0N6TjNrclJ2Y2hRaGlwWVRPMW4yZlc0c0FkWW9ZcnFnN3ZVTWppekFnPT0=";
}
