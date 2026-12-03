//! Swarm membership credentials (M3) — the "private key for private sharing" crypto core.
//!
//! A **swarm** is a private trust group identified by a **group public key**. Its *owner* holds the
//! group **keypair** (a fresh Ed25519 keypair, distinct from any node identity — the private half
//! never leaves the owner's machine). Membership is granted by the owner signing a
//! [`MembershipCredential`] over a member's **public** key; a member later presents that credential
//! on the serve path (M4) to prove it belongs. **No shared secret is ever transmitted** — enrollment
//! moves only public keys + a signed credential, so an intercepted request or credential grants no
//! standing access (it is scope-limited to one member key, expiring, and revocable).
//!
//! Design invariants (mirror [`crate::card`] and [`crate::dht::sign_peer_record`]):
//! * **Signed, or it's a rumor.** Both the [`EnrollmentRequest`] (member-signed, proving it holds
//!   `member_public_key`) and the [`MembershipCredential`] (group-signed) cover every field except the
//!   signature, over a **domain-separated** preimage that **binds `sig_alg`** — so a signature can
//!   never be replayed across artifact types or downgraded.
//! * **No secret, ever.** Neither artifact carries key material beyond *public* keys + a signature.
//!   Re-sharing one grants nothing. This is asserted on the serialized bytes ([`tests`]).
//! * **Expiry + revocation.** A credential expires; the owner also keeps a revocation set (by member
//!   public key). `verify_credential` refuses an expired or revoked credential — expiry is checked
//!   LAST, only once the signature (which covers `expires_at`) has verified.
//! * **Bind key ↔ identity.** A verified credential authorises exactly one `member_public_key`; the
//!   caller derives that key's libp2p peer id ([`credential_member_peer_id`]) to gate a live serve.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use openhydra_protocol::crypto_agility::SigAlg;

/// Schema version new artifacts are written at. A verifier rejects a *newer* schema it can't fully
/// validate rather than trusting fields it doesn't understand (parity with [`crate::card`]).
pub const MEMBERSHIP_SCHEMA_VERSION: u32 = 3;

/// Schema at which a credential's signed preimage includes the `capabilities` field. A schema-1
/// (serve-only) credential omits it entirely, so every credential issued before M5 — and every
/// enrollment request — verifies byte-for-byte unchanged.
const CRED_SCHEMA_CAPABILITIES: u32 = 2;

/// Schema 3 (credentials v2, 2 Dec 2026): signed claims (who the subject is, teams, models, data
/// classes, pool, region, quota class), the issuing key that signed it, and the swarm secret sealed
/// to the member's key. A credential below schema 3 carrying any of these is refused: the field
/// would not be signed.
pub const CRED_SCHEMA_CLAIMS: u32 = 3;

/// Capability bits a membership credential grants (M5). `CAP_SERVE` = consume this swarm's private
/// models (the M4 serve gate); `CAP_CONTROL` = issue owner-authorised remote-control commands to a
/// rig (M5 `REMOTE_SCOPE_SET`, e.g. flip a model's scope). Bits compose. A schema-1 credential (no
/// field) grants exactly `CAP_SERVE` — remote control is a strict opt-in the owner must issue.
pub const CAP_SERVE: u32 = 1;
pub const CAP_CONTROL: u32 = 2;
/// Serve this swarm's private models to its members (2 Dec 2026): a member's provider holds a
/// credential with it, bound to the provider's key, and is trusted by other members as one of the
/// swarm's providers (the "mutual check").
pub const CAP_PROVIDE: u32 = 4;
/// Administer the swarm (approve, revoke) where the owner delegates it (credentials v2).
pub const CAP_ADMIN: u32 = 8;
/// All bits this build understands — a credential carrying any other bit is rejected wellformed
/// (fail-closed: an unknown capability grants nothing rather than something unintended).
const CAP_KNOWN: u32 = CAP_SERVE | CAP_CONTROL | CAP_PROVIDE | CAP_ADMIN;
fn default_capabilities() -> u32 {
    CAP_SERVE
}

/// Domain-separation header for the credential preimage (bumped with any layout change).
const CRED_DOMAIN: &str = "openhydra-swarm-credential-v1";
/// The preimage of a schema-3 credential (a new layout: every claim, lists counted).
const CRED_DOMAIN_V3: &str = "openhydra-swarm-credential-v3";
/// Subject kinds a schema-3 credential may name ("" = not stated).
pub const SUBJECT_KINDS: [&str; 5] = ["", "consumer", "provider", "control", "service"];
/// Items in a claim list at most (teams, models, data classes).
pub const MAX_CLAIM_ITEMS: usize = 64;
/// A sealed swarm secret's encoded length at most.
const MAX_SEALED_LEN: usize = 512;
/// Domain-separation header for the enrollment-request preimage.
const ENROLL_DOMAIN: &str = "openhydra-swarm-enroll-request-v1";

/// Magnet-string scheme prefixes: `openhydra:enroll:<b64url(cbor)>` / `openhydra:cred:<b64url(cbor)>`.
const ENROLL_MAGNET_PREFIX: &str = "openhydra:enroll:";
const CRED_MAGNET_PREFIX: &str = "openhydra:cred:";

/// Upper bound on a user-supplied label (swarm name / member name). Bounds the signed preimage and
/// the UI; a label over this is rejected on sign so a card can't carry an unbounded blob.
const MAX_LABEL_LEN: usize = 128;

/// Upper bound on a machine id / key-hint scalar (`member_openhydra_peer_id`, the `swarm_public_key`
/// hint). Real values are short hex; this just stops an unbounded field in a self-signed artifact.
const MAX_ID_LEN: usize = 256;

fn default_schema() -> u32 {
    // A blob that predates the `schema_version` field is a v1 (serve-only) artifact — treat it as
    // schema 1 so its preimage omits `capabilities`, matching how it was originally signed.
    1
}
fn default_sig_alg() -> u8 {
    SigAlg::Ed25519.to_u8()
}

fn b64_encode(data: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE.encode(data)
}
fn b64_decode(s: &str) -> Result<Vec<u8>, MembershipError> {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE
        .decode(s)
        .map_err(|e| MembershipError::Crypto(format!("base64 decode: {e}")))
}

/// Everything that can be wrong with an enrollment request or a membership credential. `PartialEq`
/// so tests can assert the exact variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MembershipError {
    /// Schema is newer than this build can validate.
    UnsupportedSchema(u32),
    /// A fielded string carries a preimage delimiter (`\n`), or a label exceeds [`MAX_LABEL_LEN`] —
    /// rejected so the signing preimage stays injective and bounded.
    Malformed(String),
    /// No signature or no (relevant) public key.
    MissingSignature,
    /// Signature did not verify against the preimage / the signing key.
    BadSignature,
    /// The credential's `member_public_key` does not match the identity the caller expected.
    MemberMismatch { expected: String, found: String },
    /// The credential authorises a member on this swarm's revocation list.
    Revoked(String),
    /// `now_ms >= expires_at`.
    Expired { expires_at: u64, now_ms: u64 },
    /// Signed by an issuing key this node can't trust: none of its key sets lists it, it isn't
    /// valid at the credential's issue time or now, or it is revoked.
    UntrustedIssuer(String),
    /// The swarm's key set requires a newer credential schema than this one.
    SchemaTooOld { min: u32, found: u32 },
    /// Encoding/decoding or key-parse failure.
    Crypto(String),
}

impl std::fmt::Display for MembershipError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MembershipError::UnsupportedSchema(v) => write!(f, "unsupported schema version {v}"),
            MembershipError::Malformed(s) => write!(f, "malformed: {s}"),
            MembershipError::MissingSignature => write!(f, "missing signature or public key"),
            MembershipError::BadSignature => write!(f, "signature verification failed"),
            MembershipError::MemberMismatch { expected, found } => {
                write!(f, "member key mismatch: expected={expected} found={found}")
            }
            MembershipError::Revoked(k) => write!(f, "credential revoked for member {k}"),
            MembershipError::Expired { expires_at, now_ms } => {
                write!(f, "credential expired (expires_at={expires_at} now={now_ms})")
            }
            MembershipError::Crypto(s) => write!(f, "crypto error: {s}"),
            MembershipError::UntrustedIssuer(k) => write!(f, "credential signed by an issuing key not trusted for this swarm: {k}"),
            MembershipError::SchemaTooOld { min, found } => {
                write!(f, "needs update: this swarm requires credential schema {min} or newer (this one is {found}); update OpenHydra and join again with a new invite")
            }
        }
    }
}
impl std::error::Error for MembershipError {}

/// A member's request to join a swarm: its **public** identity + a self-chosen label, **signed by
/// the member's node identity key** so the owner knows the requester actually controls
/// `member_public_key` (and the request wasn't tampered with in transit). Carries no secret.
///
/// The `swarm_public_key` is a *hint* of which swarm the member wants to join (from a card, say);
/// the owner confirms it against the swarm they're approving into. Delivered out-of-band (short
/// code / QR / file) — an interceptor learns only public data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnrollmentRequest {
    #[serde(default = "default_schema")]
    pub schema_version: u32,
    /// Which swarm the member wants to join (hex group public key), or "" if unspecified.
    #[serde(default)]
    pub swarm_public_key: String,
    /// The member's OpenHydra identity id (for display/reputation).
    pub member_openhydra_peer_id: String,
    /// The member's Ed25519 **public** key (hex) — the identity the credential will authorise.
    pub member_public_key: String,
    /// Member's self-chosen display label (e.g. "Sam's MacBook"). Bounded, no newline.
    #[serde(default)]
    pub label: String,
    pub requested_at: u64,
    #[serde(default = "default_sig_alg")]
    pub sig_alg: u8,
    /// base64url signature over [`enroll_canonical_bytes`], by the member's identity key.
    #[serde(default)]
    pub signature: String,
}

/// An owner-issued membership credential: the **group key** vouches for `member_public_key` on this
/// swarm until `expires_at`. Presented by the member on the serve path (M4). Carries no secret.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MembershipCredential {
    #[serde(default = "default_schema")]
    pub schema_version: u32,
    /// The swarm's Ed25519 **group public key** (hex) — the trust anchor that signed this.
    pub swarm_public_key: String,
    /// The authorised member's Ed25519 **public** key (hex). Its libp2p peer id is the serve-gate key.
    pub member_public_key: String,
    /// The member's OpenHydra identity id (display/reputation; not the trust anchor).
    #[serde(default)]
    pub member_openhydra_peer_id: String,
    /// Owner-attached label for the swarm (e.g. "Home rig"). Bounded, no newline.
    #[serde(default)]
    pub swarm_label: String,
    pub issued_at: u64,
    pub expires_at: u64,
    /// Capability bits (M5): [`CAP_SERVE`] | [`CAP_CONTROL`]. Part of the signed preimage **only**
    /// for `schema_version >= 2` (see [`cred_canonical_bytes`]); a schema-1 credential omits the
    /// field and is read as [`CAP_SERVE`] — so old credentials keep exactly their prior authority
    /// and can never be silently upgraded to `CAP_CONTROL`.
    #[serde(default = "default_capabilities")]
    pub capabilities: u32,
    // ── Schema 3 claims (absent from older credentials, and from their JSON and magnets) ──
    /// Who the subject is: one of [`SUBJECT_KINDS`].
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub subject_kind: String,
    /// The person or service the key belongs to (an organisation's id for it).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub subject_id: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub teams: Vec<String>,
    /// Models the credential covers (canonical id, optionally `id@sha256:<digest>`); empty = every
    /// model the swarm offers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data_classes: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub pool: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub region: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub quota_class: String,
    /// The issuing key that signed it (hex); empty = the swarm's own key (the root).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub issuer_key: String,
    /// Which swarm secret [`Self::sealed_secret`] holds (secrets are rotated by epoch).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub secret_epoch: u32,
    /// The swarm secret sealed to `member_public_key` ([`crate::swarm_blob::seal_secret_to_member`]):
    /// only the member's key opens it, so a leaked credential leaks nothing.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sealed_secret: String,
    /// On a Provide credential (fix plan B): the lowest credential schema its provider serves. The
    /// provider enforces it from its own credential, so the swarm's switch to credentials v2 holds
    /// there even before its key set arrives. 0: no minimum.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub min_peer_schema: u32,
    #[serde(default = "default_sig_alg")]
    pub sig_alg: u8,
    /// base64url signature over [`cred_canonical_bytes`], by the swarm's group key.
    #[serde(default)]
    pub signature: String,
}

fn is_zero(v: &u32) -> bool {
    *v == 0
}

/// A credential whose signature (against the swarm group key), schema, revocation status, and expiry
/// have all been checked. Safe to act on: `member_public_key` is authorised on `swarm_public_key`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedCredential {
    pub credential: MembershipCredential,
}

/// A verified enrollment request — the member proved it holds `member_public_key`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedRequest {
    pub request: EnrollmentRequest,
}

// ── wellformedness (injective, bounded preimage) ──

fn check_label(label: &str, what: &str) -> Result<(), MembershipError> {
    if label.contains('\n') {
        return Err(MembershipError::Malformed(format!("{what} contains a newline: {label:?}")));
    }
    if label.chars().count() > MAX_LABEL_LEN {
        return Err(MembershipError::Malformed(format!("{what} exceeds {MAX_LABEL_LEN} chars")));
    }
    Ok(())
}

/// A bounded, newline-free scalar (ids, key hints). Bounds the signed preimage — review #5: the free
/// `member_openhydra_peer_id` and the `swarm_public_key` hint were newline-checked but unbounded, so a
/// self-signed request could carry a multi-MB field that then persists into the owner's file and the
/// returned credential. Real keys (64 hex) sit well under the cap.
fn check_no_newline(s: &str, what: &str) -> Result<(), MembershipError> {
    if s.contains('\n') {
        return Err(MembershipError::Malformed(format!("{what} contains a newline: {s:?}")));
    }
    if s.len() > MAX_ID_LEN {
        return Err(MembershipError::Malformed(format!("{what} exceeds {MAX_ID_LEN} bytes")));
    }
    Ok(())
}

/// Verify `sig` over `msg` with `ed_pk`, branching explicitly on `alg` — review #2: even though
/// `is_implemented()` gates the caller today (only Ed25519), a future algorithm marked implemented
/// (PQC3.1) must NOT silently fall through to Ed25519 verification. Adding the `match` now means the
/// later algorithm has to supply its own verify path rather than being confused for Ed25519.
fn verify_with_alg(
    alg: SigAlg,
    ed_pk: &libp2p::identity::ed25519::PublicKey,
    msg: &[u8],
    sig: &[u8],
) -> Result<(), MembershipError> {
    let ok = match alg {
        SigAlg::Ed25519 => ed_pk.verify(msg, sig),
        other => {
            return Err(MembershipError::Crypto(format!("verify not implemented for {other:?}")))
        }
    };
    if ok {
        Ok(())
    } else {
        Err(MembershipError::BadSignature)
    }
}

// ── enrollment request ──

/// Deterministic signing preimage for an enrollment request. Domain-separated, binds `sig_alg`,
/// excludes only `signature`. Signer and verifier are both Rust and reproduce this identically.
pub fn enroll_canonical_bytes(r: &EnrollmentRequest) -> Vec<u8> {
    format!(
        "{ENROLL_DOMAIN}\nsig_alg={}\nschema_version={}\n\
         swarm_public_key={}\nmember_openhydra_peer_id={}\nmember_public_key={}\n\
         label={}\nrequested_at={}",
        r.sig_alg,
        r.schema_version,
        r.swarm_public_key,
        r.member_openhydra_peer_id,
        r.member_public_key,
        r.label,
        r.requested_at,
    )
    .into_bytes()
}

/// A member's OpenHydra id is the one its key derives ([`crate::identity::openhydra_peer_id`]), so
/// the id an owner sees (and swarm views show) can't be another machine's. Empty (legacy) passes.
fn check_member_id(declared: &str, member_public_key: &str) -> Result<(), MembershipError> {
    if declared.is_empty() {
        return Ok(());
    }
    let pk = ed_pubkey_from_hex(member_public_key)?;
    let derived = crate::identity::openhydra_peer_id(&pk.to_bytes());
    if declared != derived {
        return Err(MembershipError::Malformed(format!(
            "member_openhydra_peer_id {declared} is not the id of member_public_key ({derived})"
        )));
    }
    Ok(())
}

/// Sign an enrollment request with the **member's node identity keypair**, populating
/// `member_public_key`, `member_openhydra_peer_id` is caller-supplied, `sig_alg`, and `signature`.
/// The member proves possession of its identity key so the owner can trust the bound public key.
pub fn sign_enrollment_request(
    mut req: EnrollmentRequest,
    member_keypair: &libp2p::identity::Keypair,
) -> Result<EnrollmentRequest, MembershipError> {
    let ed = member_keypair
        .public()
        .try_into_ed25519()
        .map_err(|e| MembershipError::Crypto(format!("not ed25519: {e}")))?;
    req.member_public_key = hex::encode(ed.to_bytes());
    req.sig_alg = SigAlg::Ed25519.to_u8();
    check_label(&req.label, "label")?;
    check_no_newline(&req.member_openhydra_peer_id, "member_openhydra_peer_id")?;
    check_no_newline(&req.swarm_public_key, "swarm_public_key")?;
    check_member_id(&req.member_openhydra_peer_id, &req.member_public_key)?;
    let sig = member_keypair
        .sign(&enroll_canonical_bytes(&req))
        .map_err(|e| MembershipError::Crypto(format!("sign failed: {e}")))?;
    req.signature = b64_encode(&sig);
    Ok(req)
}

/// Verify an enrollment request: schema, wellformedness, and the member's signature over the
/// preimage (against the embedded `member_public_key`). Proves the requester holds that key.
pub fn verify_enrollment_request(
    req: &EnrollmentRequest,
) -> Result<VerifiedRequest, MembershipError> {
    if req.schema_version > MEMBERSHIP_SCHEMA_VERSION {
        return Err(MembershipError::UnsupportedSchema(req.schema_version));
    }
    check_label(&req.label, "label")?;
    check_no_newline(&req.member_openhydra_peer_id, "member_openhydra_peer_id")?;
    check_no_newline(&req.swarm_public_key, "swarm_public_key")?;
    if req.signature.is_empty() || req.member_public_key.is_empty() {
        return Err(MembershipError::MissingSignature);
    }
    let alg = SigAlg::from_u8(req.sig_alg).map_err(|e| MembershipError::Crypto(e.to_string()))?;
    if !alg.is_implemented() {
        return Err(MembershipError::Crypto(format!("unsupported signature algorithm: {alg:?}")));
    }
    let ed_pk = ed_pubkey_from_hex(&req.member_public_key)?;
    let sig = b64_decode(&req.signature)?;
    verify_with_alg(alg, &ed_pk, &enroll_canonical_bytes(req), &sig)?;
    check_member_id(&req.member_openhydra_peer_id, &req.member_public_key)?;
    Ok(VerifiedRequest { request: req.clone() })
}

// ── membership credential ──

/// Deterministic signing preimage for a membership credential. Domain-separated, binds `sig_alg`,
/// excludes only `signature`.
pub fn cred_canonical_bytes(c: &MembershipCredential) -> Vec<u8> {
    if c.schema_version >= CRED_SCHEMA_CLAIMS {
        return cred_canonical_bytes_v3(c);
    }
    let mut s = format!(
        "{CRED_DOMAIN}\nsig_alg={}\nschema_version={}\n\
         swarm_public_key={}\nmember_public_key={}\nmember_openhydra_peer_id={}\n\
         swarm_label={}\nissued_at={}\nexpires_at={}",
        c.sig_alg,
        c.schema_version,
        c.swarm_public_key,
        c.member_public_key,
        c.member_openhydra_peer_id,
        c.swarm_label,
        c.issued_at,
        c.expires_at,
    );
    // `capabilities` enters the preimage only at schema >= 2, so a schema-1 (serve-only) credential
    // hashes exactly as it did before M5 — every credential issued earlier verifies unchanged, and a
    // schema-1 blob can't be re-read as carrying CAP_CONTROL (the bits aren't signed for it).
    if c.schema_version >= CRED_SCHEMA_CAPABILITIES {
        s.push_str(&format!("\ncapabilities={}", c.capabilities));
    }
    s.into_bytes()
}

/// The schema-3 preimage: every field but the signature, a list as its length then one item a line
/// (items hold no newline), so the encoding is injective.
fn cred_canonical_bytes_v3(c: &MembershipCredential) -> Vec<u8> {
    let list = |name: &str, items: &[String]| {
        let mut out = format!("\n{name}={}", items.len());
        for i in items {
            out.push('\n');
            out.push_str(i);
        }
        out
    };
    let mut s = format!(
        "{CRED_DOMAIN_V3}\nsig_alg={}\nschema_version={}\n\
         swarm_public_key={}\nmember_public_key={}\nmember_openhydra_peer_id={}\n\
         swarm_label={}\nissued_at={}\nexpires_at={}\ncapabilities={}\n\
         subject_kind={}\nsubject_id={}",
        c.sig_alg,
        c.schema_version,
        c.swarm_public_key,
        c.member_public_key,
        c.member_openhydra_peer_id,
        c.swarm_label,
        c.issued_at,
        c.expires_at,
        c.capabilities,
        c.subject_kind,
        c.subject_id,
    );
    s.push_str(&list("teams", &c.teams));
    s.push_str(&list("models", &c.models));
    s.push_str(&list("data_classes", &c.data_classes));
    s.push_str(&format!(
        "\npool={}\nregion={}\nquota_class={}\nissuer_key={}\nsecret_epoch={}\nsealed_secret={}\nmin_peer_schema={}",
        c.pool, c.region, c.quota_class, c.issuer_key, c.secret_epoch, c.sealed_secret, c.min_peer_schema
    ));
    s.into_bytes()
}

/// The schema-3 fields of `c` are well formed (bounded, no newline, a known subject kind), and a
/// credential below schema 3 carries none of them (they would be unsigned).
fn check_claims(c: &MembershipCredential) -> Result<(), MembershipError> {
    let any = !c.subject_kind.is_empty()
        || !c.subject_id.is_empty()
        || !c.teams.is_empty()
        || !c.models.is_empty()
        || !c.data_classes.is_empty()
        || !c.pool.is_empty()
        || !c.region.is_empty()
        || !c.quota_class.is_empty()
        || !c.issuer_key.is_empty()
        || c.secret_epoch != 0
        || !c.sealed_secret.is_empty()
        || c.min_peer_schema != 0;
    if c.schema_version < CRED_SCHEMA_CLAIMS {
        if any {
            return Err(MembershipError::Malformed(format!(
                "a schema-{} credential carries schema-3 claims (unsigned at that schema)",
                c.schema_version
            )));
        }
        return Ok(());
    }
    if !SUBJECT_KINDS.contains(&c.subject_kind.as_str()) {
        return Err(MembershipError::Malformed(format!("unknown subject kind {:?}", c.subject_kind)));
    }
    for (what, v) in [
        ("subject_id", &c.subject_id),
        ("pool", &c.pool),
        ("region", &c.region),
        ("quota_class", &c.quota_class),
        ("issuer_key", &c.issuer_key),
    ] {
        check_no_newline(v, what)?;
    }
    for (what, items) in [("teams", &c.teams), ("models", &c.models), ("data_classes", &c.data_classes)] {
        if items.len() > MAX_CLAIM_ITEMS {
            return Err(MembershipError::Malformed(format!("{what}: more than {MAX_CLAIM_ITEMS} items")));
        }
        for i in items {
            if i.is_empty() {
                return Err(MembershipError::Malformed(format!("{what}: an empty item")));
            }
            check_no_newline(i, what)?;
        }
    }
    if c.sealed_secret.contains('\n') || c.sealed_secret.len() > MAX_SEALED_LEN {
        return Err(MembershipError::Malformed("sealed_secret malformed".into()));
    }
    if !c.issuer_key.is_empty() {
        ed_pubkey_from_hex(&c.issuer_key)?;
    }
    Ok(())
}

/// Sign a membership credential with the **swarm's group keypair**, populating `swarm_public_key`,
/// `sig_alg`, and `signature`. The member fields (`member_public_key`, etc.) are caller-supplied
/// (from a verified [`EnrollmentRequest`]) and part of the signed preimage.
pub fn sign_credential(
    mut cred: MembershipCredential,
    group_keypair: &libp2p::identity::Keypair,
) -> Result<MembershipCredential, MembershipError> {
    let ed = group_keypair
        .public()
        .try_into_ed25519()
        .map_err(|e| MembershipError::Crypto(format!("not ed25519: {e}")))?;
    cred.swarm_public_key = hex::encode(ed.to_bytes());
    cred.sig_alg = SigAlg::Ed25519.to_u8();
    // Signed by the root itself: no issuing key named.
    cred.issuer_key.clear();
    sign_credential_inner(cred, group_keypair)
}

/// Sign a schema-3 credential for the swarm `swarm_public_key` with one of its **issuing keys**
/// ([`crate::keyset`]): the credential names the key, and verifies only where a key set signed by
/// the swarm's root lists it.
pub fn sign_credential_as_issuer(
    mut cred: MembershipCredential,
    swarm_public_key: &str,
    issuer_keypair: &libp2p::identity::Keypair,
) -> Result<MembershipCredential, MembershipError> {
    if cred.schema_version < CRED_SCHEMA_CLAIMS {
        return Err(MembershipError::Malformed("only a schema-3 credential names an issuing key".into()));
    }
    ed_pubkey_from_hex(swarm_public_key)?;
    cred.swarm_public_key = swarm_public_key.to_ascii_lowercase();
    cred.issuer_key = keypair_public_hex(issuer_keypair)?;
    cred.sig_alg = SigAlg::Ed25519.to_u8();
    sign_credential_inner(cred, issuer_keypair)
}

/// [`sign_credential_as_issuer`] with the issuing key's secret (hex), as the owner's record holds it.
pub fn sign_credential_as_issuer_with_secret_hex(
    cred: MembershipCredential,
    swarm_public_key: &str,
    issuer_secret_hex: &str,
) -> Result<MembershipCredential, MembershipError> {
    let kp = keypair_from_secret_hex(issuer_secret_hex)?;
    sign_credential_as_issuer(cred, swarm_public_key, &kp)
}

fn sign_credential_inner(
    mut cred: MembershipCredential,
    signer: &libp2p::identity::Keypair,
) -> Result<MembershipCredential, MembershipError> {
    check_label(&cred.swarm_label, "swarm_label")?;
    check_claims(&cred)?;
    check_no_newline(&cred.member_public_key, "member_public_key")?;
    check_no_newline(&cred.member_openhydra_peer_id, "member_openhydra_peer_id")?;
    // A credential must actually bind a member; refuse an empty member key at sign time.
    if cred.member_public_key.is_empty() {
        return Err(MembershipError::MissingSignature);
    }
    let sig = signer
        .sign(&cred_canonical_bytes(&cred))
        .map_err(|e| MembershipError::Crypto(format!("sign failed: {e}")))?;
    cred.signature = b64_encode(&sig);
    Ok(cred)
}

/// Verify a membership credential end-to-end: schema, wellformedness, the group-key signature over
/// the preimage, revocation (by `member_public_key`), and — LAST, only once the signature is trusted
/// — expiry. `now_ms` and `revoked` are passed in (no hidden clock, testable). Does **not** by itself
/// bind the credential to a live connection: the caller derives [`credential_member_peer_id`] and
/// checks it against the peer it's serving (that binding is the M4 serve gate).
pub fn verify_credential(
    cred: &MembershipCredential,
    now_ms: u64,
    revoked: &BTreeSet<String>,
) -> Result<VerifiedCredential, MembershipError> {
    verify_credential_with(cred, now_ms, &Trust { revoked, keys: None })
}

/// What a credential is checked against besides its own signature: the revoked member keys (the
/// owner's own set, or the newest signed list), and the swarm's key set when this node has one
/// (needed to trust an issuing key; it can also require a minimum schema, or have retired the root).
#[derive(Clone, Copy)]
pub struct Trust<'a> {
    pub revoked: &'a BTreeSet<String>,
    pub keys: Option<&'a crate::keyset::KeySetView>,
}

/// A credential as it stood when issued (fix plan C, for a renewal): its signature, by a key that
/// could sign it then ([`crate::keyset::KeySetView::could_have_signed`]: the swarm key, a root that
/// handed over since, an issuing key whose window covered its issue time, retired or expired since);
/// never by a key revoked for cause. Says nothing about revocation of the member or expiry: the
/// caller checks those, and its own record of the member.
pub fn verify_credential_as_issued(cred: &MembershipCredential, keys: Option<&crate::keyset::KeySetView>) -> Result<(), MembershipError> {
    if cred.schema_version > MEMBERSHIP_SCHEMA_VERSION {
        return Err(MembershipError::UnsupportedSchema(cred.schema_version));
    }
    if cred.signature.is_empty() || cred.swarm_public_key.is_empty() || cred.member_public_key.is_empty() {
        return Err(MembershipError::MissingSignature);
    }
    let alg = SigAlg::from_u8(cred.sig_alg).map_err(|e| MembershipError::Crypto(e.to_string()))?;
    if !alg.is_implemented() {
        return Err(MembershipError::Crypto(format!("unsupported signature algorithm: {alg:?}")));
    }
    let swarm = cred.swarm_public_key.to_ascii_lowercase();
    let signer_hex = if cred.issuer_key.is_empty() { swarm.clone() } else { cred.issuer_key.to_ascii_lowercase() };
    let ok = match keys {
        Some(k) => k.swarm_public_key == swarm && k.could_have_signed(&signer_hex, cred.issued_at),
        None => signer_hex == swarm,
    };
    if !ok {
        return Err(MembershipError::UntrustedIssuer(signer_hex));
    }
    let signer_pk = ed_pubkey_from_hex(&signer_hex)?;
    verify_with_alg(alg, &signer_pk, &cred_canonical_bytes(cred), &b64_decode(&cred.signature)?)
}

/// [`verify_credential`] against a [`Trust`]: the full check every gate uses.
pub fn verify_credential_with(
    cred: &MembershipCredential,
    now_ms: u64,
    trust: &Trust<'_>,
) -> Result<VerifiedCredential, MembershipError> {
    if cred.schema_version > MEMBERSHIP_SCHEMA_VERSION {
        return Err(MembershipError::UnsupportedSchema(cred.schema_version));
    }
    check_label(&cred.swarm_label, "swarm_label")?;
    check_claims(cred)?;
    check_no_newline(&cred.member_public_key, "member_public_key")?;
    check_no_newline(&cred.member_openhydra_peer_id, "member_openhydra_peer_id")?;
    if cred.signature.is_empty() || cred.swarm_public_key.is_empty() || cred.member_public_key.is_empty()
    {
        return Err(MembershipError::MissingSignature);
    }
    let alg = SigAlg::from_u8(cred.sig_alg).map_err(|e| MembershipError::Crypto(e.to_string()))?;
    if !alg.is_implemented() {
        return Err(MembershipError::Crypto(format!("unsupported signature algorithm: {alg:?}")));
    }
    // The signer: the swarm's own key (the root), or an issuing key the swarm's key set vouches for
    // at the credential's issue time and now.
    let swarm = cred.swarm_public_key.to_ascii_lowercase();
    if let Some(keys) = trust.keys {
        if keys.swarm_public_key != swarm {
            return Err(MembershipError::Malformed("key set is for another swarm".into()));
        }
    }
    let signer_hex = if cred.issuer_key.is_empty() { swarm.clone() } else { cred.issuer_key.to_ascii_lowercase() };
    if signer_hex != swarm || trust.keys.is_some_and(|k| k.is_revoked(&swarm)) {
        let Some(keys) = trust.keys else {
            return Err(MembershipError::UntrustedIssuer(signer_hex));
        };
        // Signed while it could sign (an issuing key in its window, not yet retired), and still
        // trusted now (in its window; a retired key's credentials run to their own expiry).
        if !keys.may_sign(&signer_hex, cred.issued_at) || !keys.trusted_now(&signer_hex, now_ms) {
            return Err(MembershipError::UntrustedIssuer(signer_hex));
        }
    }
    let signer_pk = ed_pubkey_from_hex(&signer_hex)?;
    let sig = b64_decode(&cred.signature)?;
    verify_with_alg(alg, &signer_pk, &cred_canonical_bytes(cred), &sig)?;
    if let Some(keys) = trust.keys {
        if cred.schema_version < keys.min_credential_schema {
            return Err(MembershipError::SchemaTooOld { min: keys.min_credential_schema, found: cred.schema_version });
        }
    }
    let revoked = trust.revoked;
    // Fail-closed on capability bits this build doesn't understand: even with a valid owner signature,
    // a credential granting a future/unknown capability is rejected rather than honoured partially, so
    // an old binary can't be handed a capability it can't reason about. (Schema-1 creds default to the
    // known CAP_SERVE, so this only bites a genuinely newer grant.)
    if cred.capabilities & !CAP_KNOWN != 0 {
        return Err(MembershipError::Malformed(format!(
            "credential grants unknown capability bits: {:#x}",
            cred.capabilities & !CAP_KNOWN
        )));
    }
    // CRITICAL (M5 review): a schema-1 credential does NOT sign `capabilities` (see
    // `cred_canonical_bytes`), so the deserialized value is attacker-mutable. Refuse any schema-1
    // credential carrying anything other than the sole grant a v1 credential can make — `CAP_SERVE` —
    // so a serve-only member can't flip the field to `CAP_CONTROL` on a still-valid signature and
    // escalate to rig control. Legit schema-1 creds always carry exactly `CAP_SERVE` (the serde
    // default / `new_unsigned`), so this preserves byte-for-byte v1 compatibility.
    if cred.schema_version < CRED_SCHEMA_CAPABILITIES && cred.capabilities != CAP_SERVE {
        return Err(MembershipError::Malformed(
            "schema-1 credential may only grant CAP_SERVE (capabilities are unsigned at schema 1)"
                .to_string(),
        ));
    }
    // `member_public_key` must be a real Ed25519 key (so a serve gate can derive its peer id). This
    // also rejects a credential whose member key can't map to any identity.
    ed_pubkey_from_hex(&cred.member_public_key)?;
    // Revocation (owner-local list of member keys). Checked before expiry: a revoked member is out
    // regardless of the clock.
    // Keys are hex: compared without regard to case, so a revocation typed in capitals still counts.
    let member = cred.member_public_key.to_ascii_lowercase();
    if revoked.iter().any(|r| r.to_ascii_lowercase() == member) {
        return Err(MembershipError::Revoked(cred.member_public_key.clone()));
    }
    // Signature is good → the timestamps are now trustworthy.
    if now_ms >= cred.expires_at {
        return Err(MembershipError::Expired { expires_at: cred.expires_at, now_ms });
    }
    // The member id is display only, and an owner may have issued this credential before ids were
    // derived from keys: accept it, but carry the id the key derives, so nothing shows another
    // machine's id. (Requests are checked strictly when signed and approved.)
    let mut credential = cred.clone();
    if check_member_id(&credential.member_openhydra_peer_id, &credential.member_public_key).is_err() {
        credential.member_openhydra_peer_id =
            crate::identity::openhydra_peer_id(&ed_pubkey_from_hex(&credential.member_public_key)?.to_bytes());
    }
    Ok(VerifiedCredential { credential })
}

/// Verify a credential AND bind it to an expected member public key (hex) — the convenience the M4
/// serve gate wants: "does this credential authorise *this* identity on a swarm I trust?". Compares
/// keys case-insensitively (hex).
pub fn verify_credential_for_member(
    cred: &MembershipCredential,
    expected_member_public_key: &str,
    now_ms: u64,
    revoked: &BTreeSet<String>,
) -> Result<VerifiedCredential, MembershipError> {
    let v = verify_credential(cred, now_ms, revoked)?;
    if !v.credential.member_public_key.eq_ignore_ascii_case(expected_member_public_key) {
        return Err(MembershipError::MemberMismatch {
            expected: expected_member_public_key.to_string(),
            found: v.credential.member_public_key.clone(),
        });
    }
    Ok(v)
}

/// Derive the libp2p peer id of the credential's authorised member, from `member_public_key`. The M4
/// serve gate compares this to the peer id of the live connection it's about to serve.
pub fn credential_member_peer_id(
    cred: &MembershipCredential,
) -> Result<libp2p::PeerId, MembershipError> {
    member_key_peer_id(&cred.member_public_key)
}

/// The libp2p peer id of a member's key (its Ed25519 public key, hex).
pub fn member_key_peer_id(member_public_key: &str) -> Result<libp2p::PeerId, MembershipError> {
    let ed = ed_pubkey_from_hex(member_public_key)?;
    Ok(libp2p::PeerId::from_public_key(&libp2p::identity::PublicKey::from(ed)))
}

/// Generate a fresh Ed25519 **group keypair** for a new swarm; returns `(public_hex, secret_hex)`.
/// The secret stays on the owner's machine (persisted 0600 by the agent) and is never transmitted;
/// it is reconstructed only to [`sign_credential_with_secret_hex`]. Kept here so the agent crate
/// stays libp2p-free (parity with how card signing lives in the network crate).
pub fn generate_group_keypair_hex() -> Result<(String, String), MembershipError> {
    let kp = libp2p::identity::Keypair::generate_ed25519();
    let ed = kp
        .try_into_ed25519()
        .map_err(|e| MembershipError::Crypto(format!("not ed25519: {e}")))?;
    let public = hex::encode(ed.public().to_bytes());
    let secret = hex::encode(ed.secret().as_ref());
    Ok((public, secret))
}

/// Sign a credential using a swarm's stored **group secret** (hex). Reconstructs the group keypair,
/// scrubs the transient secret copy, and delegates to [`sign_credential`] (which sets
/// `swarm_public_key`/`sig_alg`/`signature`). The agent calls this with the secret it holds on disk.
pub fn sign_credential_with_secret_hex(
    cred: MembershipCredential,
    group_secret_hex: &str,
) -> Result<MembershipCredential, MembershipError> {
    let kp = keypair_from_secret_hex(group_secret_hex)?;
    sign_credential(cred, &kp)
}

/// Reconstruct an Ed25519 keypair from a 32-byte secret (hex). Scrubs the decoded bytes.
pub fn keypair_from_secret_hex(secret_hex: &str) -> Result<libp2p::identity::Keypair, MembershipError> {
    use zeroize::Zeroize;
    let mut bytes = hex::decode(secret_hex)
        .map_err(|e| MembershipError::Crypto(format!("bad secret hex: {e}")))?;
    if bytes.len() != 32 {
        let n = bytes.len();
        bytes.zeroize();
        return Err(MembershipError::Crypto(format!("secret must be 32 bytes, got {n}")));
    }
    let mut arr: [u8; 32] = match bytes.as_slice().try_into() {
        Ok(a) => a,
        Err(_) => {
            bytes.zeroize();
            return Err(MembershipError::Crypto("secret length".into()));
        }
    };
    // `try_from_bytes` zeroizes `arr` on success; scrub the Vec copy regardless.
    let secret = libp2p::identity::ed25519::SecretKey::try_from_bytes(&mut arr)
        .map_err(|e| MembershipError::Crypto(format!("bad ed25519 secret: {e}")));
    bytes.zeroize();
    let secret = secret?;
    Ok(libp2p::identity::Keypair::from(libp2p::identity::ed25519::Keypair::from(secret)))
}

/// The hex-encoded Ed25519 **public** key of a node identity keypair — so the agent can compute a
/// member's key for binding without naming libp2p directly.
pub fn keypair_public_hex(
    keypair: &libp2p::identity::Keypair,
) -> Result<String, MembershipError> {
    let ed = keypair
        .public()
        .try_into_ed25519()
        .map_err(|e| MembershipError::Crypto(format!("not ed25519: {e}")))?;
    Ok(hex::encode(ed.to_bytes()))
}

fn ed_pubkey_from_hex(
    hex_str: &str,
) -> Result<libp2p::identity::ed25519::PublicKey, MembershipError> {
    let bytes =
        hex::decode(hex_str).map_err(|e| MembershipError::Crypto(format!("bad public_key hex: {e}")))?;
    libp2p::identity::ed25519::PublicKey::try_from_bytes(&bytes)
        .map_err(|e| MembershipError::Crypto(format!("bad ed25519 public_key: {e}")))
}

/// The libp2p peer id of an Ed25519 public key (hex), as a member record or credential carries it:
/// the peer id that member's node connects as.
pub fn peer_id_of_public_key_hex(hex_str: &str) -> Result<libp2p::PeerId, MembershipError> {
    let ed = ed_pubkey_from_hex(hex_str)?;
    Ok(libp2p::PeerId::from_public_key(&libp2p::identity::PublicKey::from(ed)))
}

/// A short, human-verifiable fingerprint of a public key (hex) for out-of-band confirmation before
/// approval — anti-mis-enrollment. `SHA256(pubkey_bytes)[..8]` rendered as four space-separated
/// upper-hex groups (e.g. `A1B2 C3D4 E5F6 0718`). Returns "invalid-key" for un-decodable input rather
/// than erroring (this is a display aid, always called on already-validated keys in practice).
pub fn key_fingerprint(public_key_hex: &str) -> String {
    let Ok(bytes) = hex::decode(public_key_hex) else {
        return "invalid-key".to_string();
    };
    let digest = Sha256::digest(&bytes);
    let short = &digest[..8];
    let hex = hex::encode_upper(short);
    hex.as_bytes()
        .chunks(4)
        .map(|c| std::str::from_utf8(c).unwrap_or(""))
        .collect::<Vec<_>>()
        .join(" ")
}

impl EnrollmentRequest {
    /// A new UNSIGNED enrollment request; [`sign_enrollment_request`] fills `member_public_key`,
    /// `sig_alg`, and `signature`.
    pub fn new_unsigned(
        member_openhydra_peer_id: impl Into<String>,
        swarm_public_key: impl Into<String>,
        label: impl Into<String>,
        requested_at: u64,
    ) -> EnrollmentRequest {
        EnrollmentRequest {
            // Enrollment has no capabilities concept — stays schema 1, unchanged by M5.
            schema_version: 1,
            swarm_public_key: swarm_public_key.into(),
            member_openhydra_peer_id: member_openhydra_peer_id.into(),
            member_public_key: String::new(),
            label: label.into(),
            requested_at,
            sig_alg: default_sig_alg(),
            signature: String::new(),
        }
    }

    pub fn to_json(&self) -> Result<String, MembershipError> {
        serde_json::to_string_pretty(self).map_err(|e| MembershipError::Crypto(format!("json: {e}")))
    }
    pub fn from_json(s: &str) -> Result<EnrollmentRequest, MembershipError> {
        serde_json::from_str(s).map_err(|e| MembershipError::Crypto(format!("json: {e}")))
    }
    pub fn to_magnet(&self) -> Result<String, MembershipError> {
        let mut buf = Vec::new();
        ciborium::into_writer(self, &mut buf)
            .map_err(|e| MembershipError::Crypto(format!("cbor: {e}")))?;
        Ok(format!("{ENROLL_MAGNET_PREFIX}{}", b64_encode(&buf)))
    }
    pub fn from_magnet(s: &str) -> Result<EnrollmentRequest, MembershipError> {
        let b64 = s
            .trim()
            .strip_prefix(ENROLL_MAGNET_PREFIX)
            .ok_or_else(|| MembershipError::Crypto("not an openhydra:enroll: string".into()))?;
        let buf = b64_decode(b64)?;
        ciborium::from_reader(&buf[..]).map_err(|e| MembershipError::Crypto(format!("cbor: {e}")))
    }
}

impl MembershipCredential {
    /// A new UNSIGNED credential binding a member; [`sign_credential`] fills `swarm_public_key`,
    /// `sig_alg`, and `signature`.
    pub fn new_unsigned(
        member_public_key: impl Into<String>,
        member_openhydra_peer_id: impl Into<String>,
        swarm_label: impl Into<String>,
        issued_at: u64,
        expires_at: u64,
    ) -> MembershipCredential {
        MembershipCredential {
            // Serve-only credentials stay schema 1 (no `capabilities` in the preimage) — byte-for-byte
            // identical to pre-M5; `.granting()` bumps to schema 2 when extra capabilities are added.
            schema_version: 1,
            swarm_public_key: String::new(),
            member_public_key: member_public_key.into(),
            member_openhydra_peer_id: member_openhydra_peer_id.into(),
            swarm_label: swarm_label.into(),
            issued_at,
            expires_at,
            capabilities: CAP_SERVE,
            subject_kind: String::new(),
            subject_id: String::new(),
            teams: Vec::new(),
            models: Vec::new(),
            data_classes: Vec::new(),
            pool: String::new(),
            region: String::new(),
            quota_class: String::new(),
            issuer_key: String::new(),
            secret_epoch: 0,
            sealed_secret: String::new(),
            min_peer_schema: 0,
            sig_alg: default_sig_alg(),
            signature: String::new(),
        }
    }

    /// Set the credential's capability bits (M5). Adding anything beyond [`CAP_SERVE`] bumps the
    /// schema to 2 so the bits enter the signed preimage; a plain `CAP_SERVE` stays schema 1. Call
    /// before signing. E.g. `.granting(CAP_SERVE | CAP_CONTROL)` for a rig-control device.
    pub fn granting(mut self, capabilities: u32) -> MembershipCredential {
        self.capabilities = capabilities;
        if capabilities & !CAP_SERVE != 0 && self.schema_version < CRED_SCHEMA_CAPABILITIES {
            self.schema_version = CRED_SCHEMA_CAPABILITIES;
        }
        self
    }

    /// Make it a schema-3 credential (claims, issuing keys, the sealed secret). Call before signing.
    pub fn schema3(mut self) -> MembershipCredential {
        self.schema_version = CRED_SCHEMA_CLAIMS;
        self
    }

    /// The capabilities this credential actually grants. For a schema-1 credential the `capabilities`
    /// field isn't part of the signed preimage (so it's untrusted), so the effective grant is the
    /// hardcoded [`CAP_SERVE`] regardless of the deserialized value — the schema-1 spoof can never
    /// yield [`CAP_CONTROL`] here even if `verify_credential` were somehow skipped. At schema >= 2 the
    /// field is signed, so it's trusted as-is.
    pub fn effective_capabilities(&self) -> u32 {
        if self.schema_version >= CRED_SCHEMA_CAPABILITIES {
            self.capabilities
        } else {
            CAP_SERVE
        }
    }

    /// Does this credential grant `cap` (e.g. [`CAP_CONTROL`])? Bit-test against
    /// [`Self::effective_capabilities`] — a schema-1 credential grants exactly [`CAP_SERVE`].
    pub fn has_capability(&self, cap: u32) -> bool {
        self.effective_capabilities() & cap != 0
    }

    pub fn to_json(&self) -> Result<String, MembershipError> {
        serde_json::to_string_pretty(self).map_err(|e| MembershipError::Crypto(format!("json: {e}")))
    }
    pub fn from_json(s: &str) -> Result<MembershipCredential, MembershipError> {
        serde_json::from_str(s).map_err(|e| MembershipError::Crypto(format!("json: {e}")))
    }
    pub fn to_magnet(&self) -> Result<String, MembershipError> {
        let mut buf = Vec::new();
        ciborium::into_writer(self, &mut buf)
            .map_err(|e| MembershipError::Crypto(format!("cbor: {e}")))?;
        Ok(format!("{CRED_MAGNET_PREFIX}{}", b64_encode(&buf)))
    }
    pub fn from_magnet(s: &str) -> Result<MembershipCredential, MembershipError> {
        let b64 = s
            .trim()
            .strip_prefix(CRED_MAGNET_PREFIX)
            .ok_or_else(|| MembershipError::Crypto("not an openhydra:cred: string".into()))?;
        let buf = b64_decode(b64)?;
        ciborium::from_reader(&buf[..]).map_err(|e| MembershipError::Crypto(format!("cbor: {e}")))
    }
}

/// A credential with the swarm's key sets beside it (fix plan C, F34): pasted, a credential an
/// issuing key signed can be checked at once (the sets are verified link by link from the swarm key;
/// they vouch for nothing they don't sign).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialBundle {
    pub credential: MembershipCredential,
    #[serde(default)]
    pub keysets: Vec<crate::keyset::KeySet>,
}

const BUNDLE_MAGNET_PREFIX: &str = "openhydra:cred2:";

impl CredentialBundle {
    /// The magnet: `openhydra:cred2:` with the bundle; with no key sets, the plain credential's
    /// `openhydra:cred:` (as before).
    pub fn to_magnet(&self) -> Result<String, MembershipError> {
        if self.keysets.is_empty() {
            return self.credential.to_magnet();
        }
        let mut buf = Vec::new();
        ciborium::into_writer(self, &mut buf).map_err(|e| MembershipError::Crypto(format!("cbor: {e}")))?;
        Ok(format!("{BUNDLE_MAGNET_PREFIX}{}", b64_encode(&buf)))
    }

    /// Read either magnet (a plain credential has no key sets).
    pub fn from_magnet(s: &str) -> Result<CredentialBundle, MembershipError> {
        let t = s.trim();
        match t.strip_prefix(BUNDLE_MAGNET_PREFIX) {
            Some(b64) => ciborium::from_reader(&b64_decode(b64)?[..]).map_err(|e| MembershipError::Crypto(format!("cbor: {e}"))),
            None => Ok(CredentialBundle { credential: MembershipCredential::from_magnet(t)?, keysets: Vec::new() }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A stable "now" between issue and expiry for the fixtures below.
    fn now_before_expiry() -> u64 {
        1_750_000_000_000
    }
    fn issued() -> u64 {
        1_700_000_000_000
    }
    fn expires() -> u64 {
        1_800_000_000_000
    }
    fn no_revocations() -> BTreeSet<String> {
        BTreeSet::new()
    }

    fn a_request(member: &libp2p::identity::Keypair, swarm_pk: &str) -> EnrollmentRequest {
        let req = EnrollmentRequest::new_unsigned(
            "",
            swarm_pk,
            "Sam's MacBook",
            issued(),
        );
        sign_enrollment_request(req, member).unwrap()
    }

    fn a_credential(
        group: &libp2p::identity::Keypair,
        member_pk_hex: &str,
    ) -> MembershipCredential {
        let cred = MembershipCredential::new_unsigned(
            member_pk_hex,
            "",
            "Home rig",
            issued(),
            expires(),
        );
        sign_credential(cred, group).unwrap()
    }

    fn pubkey_hex(kp: &libp2p::identity::Keypair) -> String {
        hex::encode(kp.public().try_into_ed25519().unwrap().to_bytes())
    }

    // ── M5 capabilities ──

    #[test]
    fn serve_credential_stays_schema_1_and_grants_only_serve() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let cred = a_credential(&group, &pubkey_hex(&member));
        assert_eq!(cred.schema_version, 1, "serve-only credential must stay schema 1");
        assert!(cred.has_capability(CAP_SERVE));
        assert!(!cred.has_capability(CAP_CONTROL), "serve credential must NOT grant control");
        // And it verifies.
        verify_credential(&cred, now_before_expiry(), &no_revocations()).unwrap();
    }

    #[test]
    fn a_schema_1_credential_preimage_ignores_the_defaulted_capabilities_field() {
        // v1 compat: the capabilities field defaults to CAP_SERVE on a schema-1 cred, but it must NOT
        // enter the preimage — so a credential signed before M5 (no field) verifies byte-for-byte.
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let mut cred = a_credential(&group, &pubkey_hex(&member));
        // Simulate a re-read where the field flips to a different value: schema-1 preimage must be
        // unchanged, so the ORIGINAL signature still verifies regardless of the field.
        let sig_before = cred.signature.clone();
        assert_eq!(cred.schema_version, 1);
        // Preimage is identical whether capabilities is CAP_SERVE or anything else, at schema 1.
        let pre_default = cred_canonical_bytes(&cred);
        cred.capabilities = 999; // a schema-1 cred's preimage ignores this
        let pre_mutated = cred_canonical_bytes(&cred);
        assert_eq!(pre_default, pre_mutated, "schema-1 preimage must not include capabilities");
        cred.signature = sig_before;
        cred.capabilities = CAP_SERVE;
        verify_credential(&cred, now_before_expiry(), &no_revocations()).unwrap();
    }

    #[test]
    fn a_control_credential_is_schema_2_verifies_and_grants_control() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let cred = MembershipCredential::new_unsigned(
            pubkey_hex(&member),
            "",
            "Home rig",
            issued(),
            expires(),
        )
        .granting(CAP_SERVE | CAP_CONTROL);
        let signed = sign_credential(cred, &group).unwrap();
        assert_eq!(signed.schema_version, 2, "a control grant bumps to schema 2");
        assert!(signed.has_capability(CAP_SERVE));
        assert!(signed.has_capability(CAP_CONTROL));
        verify_credential(&signed, now_before_expiry(), &no_revocations()).unwrap();
    }

    #[test]
    fn tampering_a_control_credentials_capabilities_breaks_the_signature() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let mut signed = sign_credential(
            MembershipCredential::new_unsigned(pubkey_hex(&member), "oh", "Rig", issued(), expires())
                .granting(CAP_SERVE | CAP_CONTROL),
            &group,
        )
        .unwrap();
        // Downgrade the control bit off (a member trying to keep serve but the attacker adding control,
        // or vice-versa) — the schema-2 preimage covers capabilities, so the signature must break.
        signed.capabilities = CAP_SERVE;
        assert_eq!(
            verify_credential(&signed, now_before_expiry(), &no_revocations()),
            Err(MembershipError::BadSignature),
        );
    }

    #[test]
    fn schema_1_capability_spoof_is_rejected_and_never_grants_control() {
        // M5 CRITICAL regression: a serve-only member edits the (unsigned-at-schema-1) capabilities
        // field to CAP_CONTROL while keeping schema 1 — the group signature still matches the
        // schema-1 preimage, so verification MUST reject it explicitly, and even if it didn't,
        // effective_capabilities must never expose CAP_CONTROL for a schema-1 credential.
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let mut cred = a_credential(&group, &pubkey_hex(&member)); // schema 1, CAP_SERVE, validly signed
        assert_eq!(cred.schema_version, 1);
        let sig_before = cred.signature.clone();
        // Spoof: add the control bit without touching schema or signature.
        cred.capabilities = CAP_SERVE | CAP_CONTROL;
        assert_eq!(cred.signature, sig_before, "attacker leaves the signature untouched");
        // 1) verify_credential rejects the spoof (capabilities unsigned at schema 1).
        assert!(matches!(
            verify_credential(&cred, now_before_expiry(), &no_revocations()),
            Err(MembershipError::Malformed(_)),
        ));
        // 2) defense-in-depth: the effective grant is still only CAP_SERVE.
        assert!(!cred.has_capability(CAP_CONTROL), "schema-1 cred must never expose CAP_CONTROL");
        assert!(cred.has_capability(CAP_SERVE));
    }

    #[test]
    fn a_credential_granting_an_unknown_capability_bit_is_rejected_fail_closed() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        // A future/owner-signed capability this build doesn't understand → rejected, not honoured.
        let signed = sign_credential(
            MembershipCredential::new_unsigned(pubkey_hex(&member), "oh", "Rig", issued(), expires())
                .granting(CAP_SERVE | 0x1000),
            &group,
        )
        .unwrap();
        assert!(matches!(
            verify_credential(&signed, now_before_expiry(), &no_revocations()),
            Err(MembershipError::Malformed(_)),
        ));
    }

    #[test]
    fn enrollment_request_round_trips() {
        let member = libp2p::identity::Keypair::generate_ed25519();
        let req = a_request(&member, "");
        let v = verify_enrollment_request(&req).unwrap();
        assert_eq!(v.request.member_public_key, pubkey_hex(&member));
        assert_eq!(v.request.label, "Sam's MacBook");
    }

    #[test]
    fn a_tampered_enrollment_request_is_rejected() {
        let member = libp2p::identity::Keypair::generate_ed25519();
        let req = a_request(&member, "");
        // Swap in a different member key (as if claiming someone else's identity): the signature no
        // longer matches the preimage.
        let other = libp2p::identity::Keypair::generate_ed25519();
        let mut t = req.clone();
        t.member_public_key = pubkey_hex(&other);
        assert_eq!(verify_enrollment_request(&t).unwrap_err(), MembershipError::BadSignature);
        // Tampering the label after signing also breaks it.
        let mut t2 = req.clone();
        t2.label = "attacker".into();
        assert_eq!(verify_enrollment_request(&t2).unwrap_err(), MembershipError::BadSignature);
    }

    #[test]
    fn credential_sign_then_verify_round_trips() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let cred = a_credential(&group, &pubkey_hex(&member));
        assert!(!cred.signature.is_empty());
        assert_eq!(cred.swarm_public_key, pubkey_hex(&group));
        let v = verify_credential(&cred, now_before_expiry(), &no_revocations()).unwrap();
        assert_eq!(v.credential.member_public_key, pubkey_hex(&member));
        // The bound member's peer id derives from its key and equals the member node's peer id.
        assert_eq!(
            credential_member_peer_id(&cred).unwrap(),
            member.public().to_peer_id()
        );
    }

    #[test]
    fn a_credential_from_a_wrong_group_key_is_rejected() {
        // A credential must be signed by the swarm's OWN group key. Sign with group A's key but claim
        // group B's public key → the signature can't verify against the claimed anchor.
        let group_a = libp2p::identity::Keypair::generate_ed25519();
        let group_b = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let mut cred = a_credential(&group_a, &pubkey_hex(&member));
        // Repoint the anchor to B while keeping A's signature.
        cred.swarm_public_key = pubkey_hex(&group_b);
        assert_eq!(
            verify_credential(&cred, now_before_expiry(), &no_revocations()).unwrap_err(),
            MembershipError::BadSignature
        );
    }

    #[test]
    fn expired_credential_is_rejected_after_the_signature_verifies() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let cred = a_credential(&group, &pubkey_hex(&member));
        let err = verify_credential(&cred, cred.expires_at, &no_revocations()).unwrap_err();
        assert!(matches!(err, MembershipError::Expired { .. }));
        // One ms before expiry still passes.
        assert!(verify_credential(&cred, cred.expires_at - 1, &no_revocations()).is_ok());
    }

    #[test]
    fn a_revoked_member_is_rejected_even_before_expiry() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let cred = a_credential(&group, &pubkey_hex(&member));
        let mut revoked = BTreeSet::new();
        revoked.insert(pubkey_hex(&member));
        let err = verify_credential(&cred, now_before_expiry(), &revoked).unwrap_err();
        assert!(matches!(err, MembershipError::Revoked(_)));
    }

    #[test]
    fn tampering_any_signed_credential_field_breaks_the_signature() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let cred = a_credential(&group, &pubkey_hex(&member));
        // Extend expiry after signing.
        let mut t = cred.clone();
        t.expires_at += 1;
        assert_eq!(
            verify_credential(&t, now_before_expiry(), &no_revocations()).unwrap_err(),
            MembershipError::BadSignature
        );
        // Swap the authorised member to a different key.
        let attacker = libp2p::identity::Keypair::generate_ed25519();
        let mut t2 = cred.clone();
        t2.member_public_key = pubkey_hex(&attacker);
        assert_eq!(
            verify_credential(&t2, now_before_expiry(), &no_revocations()).unwrap_err(),
            MembershipError::BadSignature
        );
    }

    #[test]
    fn a_flipped_signature_byte_is_rejected() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let mut cred = a_credential(&group, &pubkey_hex(&member));
        let mut raw = b64_decode(&cred.signature).unwrap();
        raw[0] ^= 0x01;
        cred.signature = b64_encode(&raw);
        assert_eq!(
            verify_credential(&cred, now_before_expiry(), &no_revocations()).unwrap_err(),
            MembershipError::BadSignature
        );
    }

    #[test]
    fn verify_for_member_binds_the_expected_identity() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let cred = a_credential(&group, &pubkey_hex(&member));
        // Right member: ok.
        assert!(verify_credential_for_member(
            &cred,
            &pubkey_hex(&member),
            now_before_expiry(),
            &no_revocations()
        )
        .is_ok());
        // A different member's key: mismatch (even though the credential itself is validly signed).
        let other = libp2p::identity::Keypair::generate_ed25519();
        let err = verify_credential_for_member(
            &cred,
            &pubkey_hex(&other),
            now_before_expiry(),
            &no_revocations(),
        )
        .unwrap_err();
        assert!(matches!(err, MembershipError::MemberMismatch { .. }));
    }

    #[test]
    fn a_newer_schema_is_rejected() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let mut cred = MembershipCredential::new_unsigned(
            pubkey_hex(&member),
            "",
            "Home rig",
            issued(),
            expires(),
        );
        cred.schema_version = MEMBERSHIP_SCHEMA_VERSION + 1;
        let cred = sign_credential(cred, &group).unwrap();
        assert_eq!(
            verify_credential(&cred, now_before_expiry(), &no_revocations()).unwrap_err(),
            MembershipError::UnsupportedSchema(MEMBERSHIP_SCHEMA_VERSION + 1)
        );
    }

    #[test]
    fn a_newline_or_overlong_label_is_rejected_on_sign_and_verify() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        // Newline in the label → rejected on sign (keeps the preimage injective).
        let nl = MembershipCredential::new_unsigned(
            pubkey_hex(&member),
            "",
            "home\nmalicious=1",
            issued(),
            expires(),
        );
        assert!(matches!(sign_credential(nl, &group), Err(MembershipError::Malformed(_))));
        // Overlong label → rejected on sign.
        let long = MembershipCredential::new_unsigned(
            pubkey_hex(&member),
            "",
            "x".repeat(MAX_LABEL_LEN + 1),
            issued(),
            expires(),
        );
        assert!(matches!(sign_credential(long, &group), Err(MembershipError::Malformed(_))));
        // A hostile pre-signed credential with a newline label (bypassing the sign guard) is rejected
        // on verify too.
        let mut c = MembershipCredential::new_unsigned(
            pubkey_hex(&member),
            "",
            "ok",
            issued(),
            expires(),
        );
        c = sign_credential(c, &group).unwrap();
        c.swarm_label = "x\ny".into();
        assert!(matches!(
            verify_credential(&c, now_before_expiry(), &no_revocations()),
            Err(MembershipError::Malformed(_))
        ));
    }

    #[test]
    fn json_and_magnet_round_trip() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let cred = a_credential(&group, &pubkey_hex(&member));
        let from_json = MembershipCredential::from_json(&cred.to_json().unwrap()).unwrap();
        assert_eq!(from_json, cred);
        let from_magnet = MembershipCredential::from_magnet(&cred.to_magnet().unwrap()).unwrap();
        assert_eq!(from_magnet, cred);
        assert!(verify_credential(&from_json, now_before_expiry(), &no_revocations()).is_ok());

        let req = a_request(&member, &pubkey_hex(&group));
        assert_eq!(EnrollmentRequest::from_json(&req.to_json().unwrap()).unwrap(), req);
        assert_eq!(EnrollmentRequest::from_magnet(&req.to_magnet().unwrap()).unwrap(), req);
    }

    #[test]
    fn magnet_prefixes_are_distinct_and_checked() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let cred = a_credential(&group, &pubkey_hex(&member));
        let req = a_request(&member, "");
        // A credential magnet is not an enrollment magnet and vice-versa.
        assert!(EnrollmentRequest::from_magnet(&cred.to_magnet().unwrap()).is_err());
        assert!(MembershipCredential::from_magnet(&req.to_magnet().unwrap()).is_err());
        assert!(MembershipCredential::from_magnet("openhydra:card:abc").is_err());
    }

    #[test]
    fn no_private_key_material_appears_in_any_serialized_artifact() {
        // The whole point: enrollment moves only PUBLIC keys. Assert neither the group nor the member
        // secret bytes ever appear in a request or a credential (JSON or magnet).
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let group_secret = hex::encode(
            group.clone().try_into_ed25519().unwrap().secret().as_ref(),
        );
        let member_secret = hex::encode(
            member.clone().try_into_ed25519().unwrap().secret().as_ref(),
        );
        let cred = a_credential(&group, &pubkey_hex(&member));
        let req = a_request(&member, &pubkey_hex(&group));
        for blob in [
            cred.to_json().unwrap(),
            cred.to_magnet().unwrap(),
            req.to_json().unwrap(),
            req.to_magnet().unwrap(),
        ] {
            let lower = blob.to_ascii_lowercase();
            assert!(!lower.contains(&group_secret), "group secret leaked in: {blob}");
            assert!(!lower.contains(&member_secret), "member secret leaked in: {blob}");
        }
    }

    #[test]
    fn fingerprint_is_stable_grouped_hex() {
        let member = libp2p::identity::Keypair::generate_ed25519();
        let pk = pubkey_hex(&member);
        let fp = key_fingerprint(&pk);
        // Four 4-char groups, space-joined = 19 chars; stable across calls.
        assert_eq!(fp.len(), 19);
        assert_eq!(fp, key_fingerprint(&pk));
        assert_eq!(fp.matches(' ').count(), 3);
        // Different key → different fingerprint (overwhelmingly).
        let other = libp2p::identity::Keypair::generate_ed25519();
        assert_ne!(fp, key_fingerprint(&pubkey_hex(&other)));
        assert_eq!(key_fingerprint("nothex"), "invalid-key");
    }

    #[test]
    fn an_overlong_id_field_is_rejected() {
        // Review #5: `member_openhydra_peer_id` / the `swarm_public_key` hint are bounded, so a
        // self-signed request can't carry a multi-MB field that then persists + echoes into a credential.
        let member = libp2p::identity::Keypair::generate_ed25519();
        let mut req = EnrollmentRequest::new_unsigned(
            "x".repeat(MAX_ID_LEN + 1),
            "",
            "ok",
            issued(),
        );
        assert!(matches!(sign_enrollment_request(req, &member), Err(MembershipError::Malformed(_))));
        // Overlong swarm hint likewise.
        req = EnrollmentRequest::new_unsigned("", "a".repeat(MAX_ID_LEN + 1), "ok", issued());
        assert!(matches!(sign_enrollment_request(req, &member), Err(MembershipError::Malformed(_))));
    }

    #[test]
    fn a_member_id_must_be_the_one_its_key_derives() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let other = libp2p::identity::Keypair::generate_ed25519();
        let id_of = |kp: &libp2p::identity::Keypair| {
            crate::identity::openhydra_peer_id(&kp.public().try_into_ed25519().unwrap().to_bytes())
        };
        // Its own id: signs and verifies, for a request and a credential alike.
        let req = sign_enrollment_request(EnrollmentRequest::new_unsigned(id_of(&member), "", "ok", issued()), &member)
            .unwrap();
        assert!(verify_enrollment_request(&req).is_ok());
        let cred = MembershipCredential::new_unsigned(pubkey_hex(&member), id_of(&member), "Home rig", issued(), expires());
        assert!(verify_credential(&sign_credential(cred, &group).unwrap(), now_before_expiry(), &no_revocations()).is_ok());
        // Another machine's id: refused when signing a request…
        let spoof = EnrollmentRequest::new_unsigned(id_of(&other), "", "ok", issued());
        assert!(matches!(sign_enrollment_request(spoof, &member), Err(MembershipError::Malformed(_))));
        // A credential an owner signed with another id anyway (or before ids were derived): still
        // valid, but it carries the member's own id.
        let cred = MembershipCredential::new_unsigned(pubkey_hex(&member), id_of(&other), "Home rig", issued(), expires());
        let signed = sign_credential(cred, &group).unwrap();
        let verified = verify_credential(&signed, now_before_expiry(), &no_revocations()).unwrap();
        assert_eq!(verified.credential.member_openhydra_peer_id, id_of(&member));
    }

    #[test]
    fn an_unimplemented_sig_alg_is_rejected_not_downgraded() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let mut cred = a_credential(&group, &pubkey_hex(&member));
        // Claim ML-DSA (reserved, not implemented): must be refused, never silently treated as Ed25519.
        cred.sig_alg = SigAlg::MlDsa65.to_u8();
        assert!(matches!(
            verify_credential(&cred, now_before_expiry(), &no_revocations()),
            Err(MembershipError::Crypto(_))
        ));
    }
}

/// Credentials v2 (task 1.1): property tests over schema-3 credentials.
#[cfg(test)]
mod v3_props {
    use super::*;
    use proptest::prelude::*;

    fn item() -> impl Strategy<Value = String> {
        "[a-z0-9:@._-]{1,24}"
    }
    fn word() -> impl Strategy<Value = String> {
        "[a-zA-Z0-9 ._-]{0,24}"
    }

    #[derive(Debug, Clone)]
    struct Claims {
        kind: usize,
        subject: String,
        teams: Vec<String>,
        models: Vec<String>,
        classes: Vec<String>,
        pool: String,
        region: String,
        quota: String,
        caps: u32,
        epoch: u32,
    }

    fn claims() -> impl Strategy<Value = Claims> {
        (
            0..SUBJECT_KINDS.len(),
            word(),
            proptest::collection::vec(item(), 0..4),
            proptest::collection::vec(item(), 0..4),
            proptest::collection::vec(item(), 0..3),
            word(),
            word(),
            word(),
            1u32..16,
            0u32..4,
        )
            .prop_map(|(kind, subject, teams, models, classes, pool, region, quota, caps, epoch)| Claims {
                kind,
                subject: subject.replace('\n', ""),
                teams,
                models,
                classes,
                pool,
                region,
                quota,
                caps,
                epoch,
            })
    }

    fn signed(group: &libp2p::identity::Keypair, member_hex: &str, c: &Claims) -> MembershipCredential {
        let mut cred = MembershipCredential::new_unsigned(member_hex, "", "Acme", 1_000, 9_000_000_000_000).granting(c.caps).schema3();
        cred.subject_kind = SUBJECT_KINDS[c.kind].to_string();
        cred.subject_id = c.subject.clone();
        cred.teams = c.teams.clone();
        cred.models = c.models.clone();
        cred.data_classes = c.classes.clone();
        cred.pool = c.pool.clone();
        cred.region = c.region.clone();
        cred.quota_class = c.quota.clone();
        cred.secret_epoch = c.epoch;
        sign_credential(cred, group).unwrap()
    }

    /// One change to one signed field (index picks which); never a no-op.
    fn mutate(c: &mut MembershipCredential, which: usize) {
        match which % 14 {
            0 => c.subject_kind = if c.subject_kind == "service" { "consumer".into() } else { "service".into() },
            1 => c.subject_id.push('x'),
            2 => c.teams.push("extra".into()),
            3 => c.models.push("extra-model".into()),
            4 => c.data_classes.push("secret".into()),
            5 => c.pool.push('x'),
            6 => c.region.push('x'),
            7 => c.quota_class.push('x'),
            8 => c.capabilities ^= CAP_ADMIN,
            9 => c.secret_epoch += 1,
            10 => c.expires_at += 1,
            11 => c.swarm_label.push('x'),
            12 => {
                // Move an item between two lists (the same text, signed elsewhere).
                c.teams.push("moved".into());
                c.models.retain(|m| m != "moved");
                c.models.insert(0, "zz".into());
            }
            _ => c.sealed_secret.push('A'),
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

        #[test]
        fn any_claim_changed_breaks_the_signature(c in claims(), which in 0usize..14) {
            let group = libp2p::identity::Keypair::generate_ed25519();
            let member = libp2p::identity::Keypair::generate_ed25519();
            let member_hex = keypair_public_hex(&member).unwrap();
            let cred = signed(&group, &member_hex, &c);
            let none = BTreeSet::new();
            prop_assert!(verify_credential(&cred, 2_000, &none).is_ok());
            let mut bad = cred.clone();
            mutate(&mut bad, which);
            prop_assert!(verify_credential(&bad, 2_000, &none).is_err(), "{which}: {bad:?}");
        }

        #[test]
        fn a_v3_credential_downgraded_is_refused(c in claims(), to in 1u32..3) {
            let group = libp2p::identity::Keypair::generate_ed25519();
            let member = libp2p::identity::Keypair::generate_ed25519();
            let cred = signed(&group, &keypair_public_hex(&member).unwrap(), &c);
            let mut down = cred.clone();
            down.schema_version = to;
            // Either the claims are refused as unsigned at that schema, or the signature fails.
            prop_assert!(verify_credential(&down, 2_000, &BTreeSet::new()).is_err());
        }

        #[test]
        fn json_and_magnets_round_trip(c in claims()) {
            let group = libp2p::identity::Keypair::generate_ed25519();
            let member = libp2p::identity::Keypair::generate_ed25519();
            let cred = signed(&group, &keypair_public_hex(&member).unwrap(), &c);
            let m = MembershipCredential::from_magnet(&cred.to_magnet().unwrap()).unwrap();
            prop_assert_eq!(&m, &cred);
            let j = MembershipCredential::from_json(&cred.to_json().unwrap()).unwrap();
            prop_assert_eq!(&j, &cred);
            prop_assert!(verify_credential(&m, 2_000, &BTreeSet::new()).is_ok());
        }
    }

    /// An older credential's magnet and JSON are byte-for-byte as before (the new fields are left out
    /// when empty), so every credential issued before v2 still reads and verifies.
    #[test]
    fn older_credentials_serialize_as_before() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let cred = sign_credential(
            MembershipCredential::new_unsigned(keypair_public_hex(&member).unwrap(), "", "Home", 1, 9_000_000_000_000),
            &group,
        )
        .unwrap();
        let json = cred.to_json().unwrap();
        for field in ["subject_kind", "teams", "models", "issuer_key", "sealed_secret", "secret_epoch"] {
            assert!(!json.contains(field), "{field} in {json}");
        }
        assert_eq!(cred.schema_version, 1);
        verify_credential(&MembershipCredential::from_magnet(&cred.to_magnet().unwrap()).unwrap(), 2, &BTreeSet::new()).unwrap();
    }

    #[test]
    fn a_claim_list_item_cannot_smuggle_a_line() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let mut cred = MembershipCredential::new_unsigned(keypair_public_hex(&member).unwrap(), "", "Acme", 1, 9).schema3();
        cred.teams = vec!["a\nmodels=1".into()];
        assert!(matches!(sign_credential(cred.clone(), &group), Err(MembershipError::Malformed(_))));
        cred.teams = vec![String::new()];
        assert!(sign_credential(cred.clone(), &group).is_err(), "an empty item");
        cred.teams = (0..=MAX_CLAIM_ITEMS).map(|i| format!("t{i}")).collect();
        assert!(sign_credential(cred.clone(), &group).is_err(), "too many");
        cred.teams.clear();
        cred.subject_kind = "root".into();
        assert!(sign_credential(cred, &group).is_err(), "an unknown subject kind");
    }

    /// Fix plan B: a Provide credential's minimum peer schema is signed; raising or lowering it
    /// breaks the signature.
    #[test]
    fn the_minimum_peer_schema_is_signed() {
        let group = libp2p::identity::Keypair::generate_ed25519();
        let member = libp2p::identity::Keypair::generate_ed25519();
        let mut cred = MembershipCredential::new_unsigned(keypair_public_hex(&member).unwrap(), "", "Acme", 1_700_000_000_000, 1_800_000_000_000).schema3();
        cred.min_peer_schema = 3;
        let signed = sign_credential(cred, &group).unwrap();
        verify_credential(&signed, 1_750_000_000_000, &BTreeSet::new()).unwrap();
        for to in [0u32, 2, 4] {
            let mut c = signed.clone();
            c.min_peer_schema = to;
            assert!(verify_credential(&c, 1_750_000_000_000, &BTreeSet::new()).is_err(), "min_peer_schema {to}");
        }
    }
}
