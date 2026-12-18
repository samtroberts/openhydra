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

//! A private swarm's model list and lists, sealed (private swarms v2, 2 Dec 2026).
//!
//! Each swarm has a **secret** (32 random bytes, per epoch) that only its members hold: the owner
//! seals it to each member's key in the member's credential ([`seal_secret_to_member`]: X25519 from
//! the member's Ed25519 identity, HKDF-SHA256, ChaCha20-Poly1305), so a leaked credential leaks
//! nothing. From the secret come the swarm's **tag** (where its blobs are filed) and its **blob key**
//! ([`swarm_keys`]). Members put [`SealedBlob`]s on the bootstraps (and hand them to each other):
//! adverts ([`SwarmAdvert`]: "I serve these models to the swarm", with the provider's Provide
//! credential), the revocation list and the key set. Nobody without the secret can read a blob or
//! even find a swarm's tag, so nobody outside can target a swarm's slots.
//!
//! **What a bootstrap sees** (fix plan J, F27): for every blob, its tag, kind, part number and count,
//! size, uploader (a peer id) and times; who asks for which tags, when, and from where. From those it
//! can link a lot: every blob an uploader puts, under every tag; a swarm's tags across secret
//! rotations (the owner's nodes upload under the old tags and the new one, with the same peer ids,
//! and a renewing member moves from one tag to the next); the locator tag, which stays the same
//! across secret rotations (until the owner changes the locator key); and the timing of revocations
//! (a new list, then notices under the old tags). It can't read a blob, tell which swarm a tag is,
//! or forge or alter one; it can withhold, which members get around by asking each other.
//!
//! What's inside is still checked on its own merits after opening: an advert's signature, its
//! credential's chain to the swarm's root, freshness; the lists' signatures and versions. The seal
//! keeps the list private; it doesn't make a member's word trusted.

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};
use hkdf::Hkdf;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zeroize::Zeroize;

use crate::membership::{
    cred_canonical_bytes, credential_member_peer_id, verify_credential_with, MembershipCredential, MembershipError, Trust,
    VerifiedCredential, CAP_PROVIDE,
};

pub const SECRET_LEN: usize = 32;
/// A blob's ciphertext at most (bytes, before base64).
pub const MAX_BLOB_BYTES: usize = 16 * 1024;
/// An advert is taken for this long after it was signed (providers re-send every [`ADVERT_EVERY_MS`]).
pub const ADVERT_MAX_AGE_MS: u64 = 600_000;
pub const ADVERT_EVERY_MS: u64 = 120_000;
/// An advert signed further ahead than this of our clock is refused (as records are).
pub const ADVERT_MAX_FUTURE_MS: u64 = 300_000;
/// Models in one advert at most, and an id's length.
pub const MAX_ADVERT_MODELS: usize = 256;
pub const MAX_MODEL_ID: usize = 256;

pub const KIND_ADVERT: u8 = 1;
pub const KIND_REVOCATIONS: u8 = 2;
pub const KIND_KEYSET: u8 = 3;
/// A notice that the swarm's secret moved to a new epoch (after a revocation), filed under the old
/// epoch's tag: members renew and get the new secret sealed to their key; a revoked member, whose
/// renewals are refused, is left behind.
pub const KIND_EPOCH: u8 = 4;
const EPOCH_DOMAIN: &str = "openhydra-swarm-epoch-v1";
/// Kinds a bootstrap keeps: 1 to this. It can't read a blob, so it doesn't need to know a kind to
/// keep it; kinds added later (owner locators, catalogues, list manifests) need no bootstrap release
/// (fix plan D7, 2 Dec 2026). What a kind means is the readers' business.
pub const MAX_KIND: u8 = 32;
/// A blob split in parts (a long revocation list) has at most this many; each part has a slot of
/// its own.
pub const MAX_PARTS: u16 = 64;
/// What an unpacked blob may grow to at most.
pub const MAX_UNPACKED_BYTES: usize = 1024 * 1024;

const SEAL_INFO: &str = "openhydra-swarm-secret-seal-v1";
const TAG_INFO: &str = "openhydra-swarm-tag-v1";
const BLOB_INFO: &str = "openhydra-swarm-blob-v1";
const ADVERT_DOMAIN: &str = "openhydra-swarm-advert-v1";

fn b64(data: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE.encode(data)
}
fn unb64(s: &str) -> Result<Vec<u8>, MembershipError> {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE.decode(s).map_err(|e| MembershipError::Crypto(format!("base64: {e}")))
}
fn crypto(e: impl std::fmt::Display) -> MembershipError {
    MembershipError::Crypto(e.to_string())
}

/// A new swarm secret.
pub fn generate_swarm_secret() -> [u8; SECRET_LEN] {
    let mut s = [0u8; SECRET_LEN];
    rand::rngs::OsRng.fill_bytes(&mut s);
    s
}

fn seal_key(shared: &[u8; 32], eph: &[u8; 32], member: &[u8; 32], epoch: u32, swarm: &str) -> [u8; 32] {
    let mut salt = Vec::with_capacity(64);
    salt.extend_from_slice(eph);
    salt.extend_from_slice(member);
    let hk = Hkdf::<Sha256>::new(Some(&salt), shared);
    let mut key = [0u8; 32];
    hk.expand(format!("{SEAL_INFO}|{}|{epoch}", swarm.to_ascii_lowercase()).as_bytes(), &mut key)
        .expect("32 bytes is a valid HKDF length");
    key
}

/// Seal the swarm `secret` (epoch `epoch`) to the member whose Ed25519 identity key is
/// `member_public_key_hex`: base64 of an ephemeral X25519 key, a nonce and the ciphertext.
pub fn seal_secret_to_member(
    secret: &[u8; SECRET_LEN],
    epoch: u32,
    swarm_public_key: &str,
    member_public_key_hex: &str,
) -> Result<String, MembershipError> {
    let pk_bytes: [u8; 32] = hex::decode(member_public_key_hex)
        .map_err(crypto)?
        .try_into()
        .map_err(|_| MembershipError::Crypto("member key: not 32 bytes".into()))?;
    let member = ed25519_dalek::VerifyingKey::from_bytes(&pk_bytes).map_err(crypto)?.to_montgomery();
    let mut eph = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut eph);
    let eph_pub = curve25519_dalek::MontgomeryPoint::mul_base_clamped(eph);
    let shared = member.mul_clamped(eph);
    eph.zeroize();
    if shared.0 == [0u8; 32] {
        return Err(MembershipError::Crypto("member key is a low-order point".into()));
    }
    let mut key = seal_key(&shared.0, &eph_pub.0, &member.0, epoch, swarm_public_key);
    let mut nonce = [0u8; 12];
    rand::rngs::OsRng.fill_bytes(&mut nonce);
    let ct = ChaCha20Poly1305::new(Key::from_slice(&key)).encrypt(Nonce::from_slice(&nonce), &secret[..]).map_err(crypto)?;
    key.zeroize();
    let mut out = Vec::with_capacity(32 + 12 + ct.len());
    out.extend_from_slice(&eph_pub.0);
    out.extend_from_slice(&nonce);
    out.extend_from_slice(&ct);
    Ok(b64(&out))
}

/// Open a sealed swarm secret with the member's own identity keypair.
pub fn open_sealed_secret(
    sealed: &str,
    epoch: u32,
    swarm_public_key: &str,
    member: &libp2p::identity::Keypair,
) -> Result<[u8; SECRET_LEN], MembershipError> {
    let raw = unb64(sealed)?;
    if raw.len() != 32 + 12 + SECRET_LEN + 16 {
        return Err(MembershipError::Crypto("sealed secret: wrong length".into()));
    }
    let ed = member.clone().try_into_ed25519().map_err(crypto)?;
    let mut seed: [u8; 32] = ed.secret().as_ref().try_into().map_err(|_| MembershipError::Crypto("identity secret".into()))?;
    let signing = ed25519_dalek::SigningKey::from_bytes(&seed);
    seed.zeroize();
    let mut scalar = signing.to_scalar_bytes();
    let member_mont = signing.verifying_key().to_montgomery();
    let eph: [u8; 32] = raw[..32].try_into().expect("checked length");
    let shared = curve25519_dalek::MontgomeryPoint(eph).mul_clamped(scalar);
    scalar.zeroize();
    if shared.0 == [0u8; 32] {
        return Err(MembershipError::Crypto("sealed secret with a low-order key".into()));
    }
    let mut key = seal_key(&shared.0, &eph, &member_mont.0, epoch, swarm_public_key);
    let pt = ChaCha20Poly1305::new(Key::from_slice(&key))
        .decrypt(Nonce::from_slice(&raw[32..44]), &raw[44..])
        .map_err(|_| MembershipError::BadSignature);
    key.zeroize();
    let mut pt = pt?;
    let out: [u8; SECRET_LEN] = pt.as_slice().try_into().map_err(|_| MembershipError::Crypto("secret length".into()))?;
    pt.zeroize();
    Ok(out)
}

/// What a swarm secret gives: the tag its blobs are filed under and the key that seals them.
#[derive(Clone)]
pub struct SwarmKeys {
    /// 32 hex characters.
    pub tag: String,
    pub epoch: u32,
    key: [u8; 32],
}

impl std::fmt::Debug for SwarmKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwarmKeys").field("tag", &self.tag).field("epoch", &self.epoch).finish_non_exhaustive()
    }
}

impl Drop for SwarmKeys {
    fn drop(&mut self) {
        self.key.zeroize();
    }
}

pub fn swarm_keys(secret: &[u8; SECRET_LEN], epoch: u32, swarm_public_key: &str) -> SwarmKeys {
    let swarm = swarm_public_key.to_ascii_lowercase();
    let hk = Hkdf::<Sha256>::new(Some(swarm.as_bytes()), secret);
    let mut tag = [0u8; 16];
    hk.expand(format!("{TAG_INFO}|{epoch}").as_bytes(), &mut tag).expect("valid length");
    let mut key = [0u8; 32];
    hk.expand(format!("{BLOB_INFO}|{epoch}").as_bytes(), &mut key).expect("valid length");
    SwarmKeys { tag: hex::encode(tag), epoch, key }
}

/// A sealed blob as bootstraps and members keep and pass it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealedBlob {
    pub tag: String,
    pub kind: u8,
    /// The uploader's libp2p peer id: the slot is (tag, uploader, kind).
    pub uploader: String,
    pub issued_at_ms: u64,
    /// Which part this is (from 0) of `parts`: one of a list too long for one blob. Bound into the
    /// seal, and part of the slot.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub part: u16,
    #[serde(default = "one_part", skip_serializing_if = "is_one")]
    pub parts: u16,
    pub nonce: String,
    pub ciphertext: String,
}

fn is_zero(n: &u16) -> bool {
    *n == 0
}
fn one_part() -> u16 {
    1
}
fn is_one(n: &u16) -> bool {
    *n == 1
}

impl SealedBlob {
    /// Bootstrap-side checks: a well-formed tag, a known kind, a peer id, sizes in bounds.
    pub fn check_shape(&self) -> Result<(), MembershipError> {
        if self.tag.len() != 32 || !self.tag.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) {
            return Err(MembershipError::Malformed("blob tag".into()));
        }
        if self.kind == 0 || self.kind > MAX_KIND {
            return Err(MembershipError::Malformed("blob kind".into()));
        }
        if self.parts == 0 || self.parts > MAX_PARTS || self.part >= self.parts {
            return Err(MembershipError::Malformed("blob part".into()));
        }
        self.uploader.parse::<libp2p::PeerId>().map_err(|_| MembershipError::Malformed("blob uploader".into()))?;
        if self.nonce.len() != 16 || self.ciphertext.len() > (MAX_BLOB_BYTES + 16) * 4 / 3 + 4 {
            return Err(MembershipError::Malformed("blob size".into()));
        }
        // Base64url only (review 2 Dec: other characters, control ones escaped six to a byte in
        // JSON, made a blob far larger on the wire than its counted size).
        let b64 = |s: &str| s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'=');
        if !b64(&self.nonce) || !b64(&self.ciphertext) {
            return Err(MembershipError::Malformed("blob encoding".into()));
        }
        Ok(())
    }

    /// Bytes it takes (for a store's budget).
    pub fn size(&self) -> usize {
        self.tag.len() + self.uploader.len() + self.nonce.len() + self.ciphertext.len() + 16
    }
}

fn blob_aad(tag: &str, kind: u8, part: u16, parts: u16, uploader: &str, issued_at_ms: u64) -> Vec<u8> {
    format!("{BLOB_INFO}\n{tag}\n{kind}\n{part}/{parts}\n{uploader}\n{issued_at_ms}").into_bytes()
}

pub fn seal_blob(
    keys: &SwarmKeys,
    kind: u8,
    uploader: &libp2p::PeerId,
    issued_at_ms: u64,
    plaintext: &[u8],
) -> Result<SealedBlob, MembershipError> {
    seal_blob_part(keys, kind, 0, 1, uploader, issued_at_ms, plaintext)
}

/// Seal part `part` of `parts` (one of a list too long for one blob).
pub fn seal_blob_part(
    keys: &SwarmKeys,
    kind: u8,
    part: u16,
    parts: u16,
    uploader: &libp2p::PeerId,
    issued_at_ms: u64,
    plaintext: &[u8],
) -> Result<SealedBlob, MembershipError> {
    if plaintext.len() > MAX_BLOB_BYTES {
        return Err(MembershipError::Malformed(format!("blob over {MAX_BLOB_BYTES} bytes")));
    }
    let uploader = uploader.to_string();
    let mut nonce = [0u8; 12];
    rand::rngs::OsRng.fill_bytes(&mut nonce);
    let ct = ChaCha20Poly1305::new(Key::from_slice(&keys.key))
        .encrypt(Nonce::from_slice(&nonce), Payload { msg: plaintext, aad: &blob_aad(&keys.tag, kind, part, parts, &uploader, issued_at_ms) })
        .map_err(crypto)?;
    let blob = SealedBlob { tag: keys.tag.clone(), kind, uploader, issued_at_ms, part, parts, nonce: b64(&nonce), ciphertext: b64(&ct) };
    blob.check_shape()?;
    Ok(blob)
}

/// Open a blob of this swarm (refused when it is another swarm's, or was changed in any part).
pub fn open_blob(keys: &SwarmKeys, blob: &SealedBlob) -> Result<Vec<u8>, MembershipError> {
    blob.check_shape()?;
    if blob.tag != keys.tag {
        return Err(MembershipError::Malformed("blob of another swarm".into()));
    }
    let nonce = unb64(&blob.nonce)?;
    if nonce.len() != 12 {
        return Err(MembershipError::Malformed("blob nonce".into()));
    }
    ChaCha20Poly1305::new(Key::from_slice(&keys.key))
        .decrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: &unb64(&blob.ciphertext)?,
                aad: &blob_aad(&blob.tag, blob.kind, blob.part, blob.parts, &blob.uploader, blob.issued_at_ms),
            },
        )
        .map_err(|_| MembershipError::BadSignature)
}

/// Compress a blob's plaintext (review 2 Dec: a revocation list of 240 keys no longer fit a blob as
/// JSON; hex keys compress about 2:1).
pub fn pack(plain: &[u8]) -> Vec<u8> {
    miniz_oxide::deflate::compress_to_vec(plain, 6)
}

/// Undo [`pack`], refusing more than [`MAX_UNPACKED_BYTES`].
pub fn unpack(packed: &[u8]) -> Result<Vec<u8>, MembershipError> {
    miniz_oxide::inflate::decompress_to_vec_with_limit(packed, MAX_UNPACKED_BYTES)
        .map_err(|_| MembershipError::Malformed("blob doesn't unpack".into()))
}

/// The swarm's secret moved to `epoch`: signed by the swarm's root; names the owner's node so a
/// member that joined by copy and paste knows whom to ask for its renewal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochNotice {
    pub swarm_public_key: String,
    pub epoch: u32,
    pub issued_at_ms: u64,
    #[serde(default)]
    pub owner_peer_id: String,
    /// The key that signed it (the swarm key, or its current root after a rotation).
    pub signer_key: String,
    #[serde(default)]
    pub signature: String,
}

fn epoch_bytes(n: &EpochNotice) -> Vec<u8> {
    format!(
        "{EPOCH_DOMAIN}\n{}\n{}\n{}\n{}\n{}",
        n.swarm_public_key, n.epoch, n.issued_at_ms, n.owner_peer_id, n.signer_key
    )
    .into_bytes()
}

/// Sign an epoch notice with the root's secret (hex).
pub fn sign_epoch_notice(mut n: EpochNotice, root_secret_hex: &str) -> Result<EpochNotice, MembershipError> {
    let kp = crate::membership::keypair_from_secret_hex(root_secret_hex)?;
    n.signer_key = crate::membership::keypair_public_hex(&kp)?;
    n.signature = b64(&kp.sign(&epoch_bytes(&n)).map_err(crypto)?);
    Ok(n)
}

/// An epoch notice for `swarm_public_key`, signed by `root` (the swarm key, or the current root).
pub fn verify_epoch_notice(n: &EpochNotice, swarm_public_key: &str, root: &str) -> Result<(), MembershipError> {
    if !n.swarm_public_key.eq_ignore_ascii_case(swarm_public_key) || !n.signer_key.eq_ignore_ascii_case(root) {
        return Err(MembershipError::UntrustedIssuer(n.signer_key.clone()));
    }
    if n.owner_peer_id.len() > 128 || n.owner_peer_id.contains('\n') {
        return Err(MembershipError::Malformed("epoch notice".into()));
    }
    let pk = libp2p::identity::ed25519::PublicKey::try_from_bytes(&hex::decode(&n.signer_key).map_err(crypto)?).map_err(crypto)?;
    if pk.verify(&epoch_bytes(n), &unb64(&n.signature)?) {
        Ok(())
    } else {
        Err(MembershipError::BadSignature)
    }
}

/// Fix plan I (D5): seal `plain` with a 32-byte key (ChaCha20-Poly1305) for the agent's passphrase
/// backup, `aad` bound in. The key is wiped after use.
pub fn aead_seal(mut key: [u8; 32], nonce: &[u8; 12], aad: &[u8], plain: &[u8]) -> Result<Vec<u8>, MembershipError> {
    let aead = ChaCha20Poly1305::new(Key::from_slice(&key));
    key.zeroize();
    aead.encrypt(Nonce::from_slice(nonce), Payload { msg: plain, aad }).map_err(|_| MembershipError::Crypto("seal".into()))
}

/// Open what [`aead_seal`] sealed (the same key, nonce and `aad`).
pub fn aead_open(mut key: [u8; 32], nonce: &[u8; 12], aad: &[u8], sealed: &[u8]) -> Result<Vec<u8>, MembershipError> {
    let aead = ChaCha20Poly1305::new(Key::from_slice(&key));
    key.zeroize();
    aead.decrypt(Nonce::from_slice(nonce), Payload { msg: sealed, aad }).map_err(|_| MembershipError::Crypto("open".into()))
}

/// Fix plan A: an owner node's locator, under the swarm's locator tag ([`locator_keys`]): where that
/// node can be reached now. Each owner node publishes its own, every [`LOCATOR_EVERY_MS`] and when
/// its addresses change.
pub const KIND_LOCATOR: u8 = 5;
/// Fix plan A: the swarm's locator key, from the owner to its members under the swarm's tag.
pub const KIND_LOCATOR_KEY: u8 = 6;
/// A locator lasts this long at most.
pub const LOCATOR_MAX_LIFE_MS: u64 = 24 * 3600 * 1000;
/// How often an owner node publishes its locator (and at once when its addresses change).
pub const LOCATOR_EVERY_MS: u64 = 10 * 60 * 1000;
/// A locator dated this far ahead of the reader's clock is refused.
pub const LOCATOR_MAX_FUTURE_MS: u64 = 300_000;
/// Addresses in a locator at most.
pub const MAX_LOCATOR_ADDRS: usize = 16;
const LOCATOR_DOMAIN: &str = "openhydra-swarm-locator-v1";
const LOCATOR_KEY_DOMAIN: &str = "openhydra-swarm-locator-key-v1";
const LOCATOR_TAG_INFO: &str = "openhydra-swarm-locator-tag-v1";
const LOCATOR_BLOB_INFO: &str = "openhydra-swarm-locator-blob-v1";

/// The tag and seal for a swarm's locators, from its locator key: apart from the swarm secret, so a
/// member on an old secret, or one that hasn't read the secret yet, still finds the owner's nodes.
/// The key changes with a root rotation or when the owner says, not with revocations (a revoked
/// member knew the owner's addresses already).
pub fn locator_keys(locator_key: &[u8; SECRET_LEN], swarm_public_key: &str) -> SwarmKeys {
    let swarm = swarm_public_key.to_ascii_lowercase();
    let hk = Hkdf::<Sha256>::new(Some(swarm.as_bytes()), locator_key);
    let mut tag = [0u8; 16];
    hk.expand(LOCATOR_TAG_INFO.as_bytes(), &mut tag).expect("valid length");
    let mut key = [0u8; 32];
    hk.expand(LOCATOR_BLOB_INFO.as_bytes(), &mut key).expect("valid length");
    SwarmKeys { tag: hex::encode(tag), epoch: 0, key }
}

/// Where one owner node of a swarm can be reached, signed by the swarm's current root.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnerLocator {
    pub swarm_public_key: String,
    pub peer_id: String,
    #[serde(default)]
    pub addrs: Vec<String>,
    /// Higher is newer, per node.
    pub seq: u64,
    pub issued_at_ms: u64,
    pub expires_at_ms: u64,
    pub signer_key: String,
    #[serde(default)]
    pub signature: String,
}

fn locator_bytes(l: &OwnerLocator) -> Vec<u8> {
    let mut s = format!(
        "{LOCATOR_DOMAIN}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
        l.swarm_public_key, l.peer_id, l.seq, l.issued_at_ms, l.expires_at_ms, l.signer_key, l.addrs.len()
    );
    for a in &l.addrs {
        s.push('\n');
        s.push_str(a);
    }
    s.into_bytes()
}

/// Sign a locator with the root's secret (hex).
pub fn sign_locator(mut l: OwnerLocator, root_secret_hex: &str) -> Result<OwnerLocator, MembershipError> {
    let kp = crate::membership::keypair_from_secret_hex(root_secret_hex)?;
    l.signer_key = crate::membership::keypair_public_hex(&kp)?;
    l.signature = b64(&kp.sign(&locator_bytes(&l)).map_err(crypto)?);
    Ok(l)
}

/// A locator for `swarm_public_key`, signed by `root`, well formed, current at `now_ms`: not expired,
/// living a day at most, dated no more than [`LOCATOR_MAX_FUTURE_MS`] ahead.
pub fn verify_locator(l: &OwnerLocator, swarm_public_key: &str, root: &str, now_ms: u64) -> Result<(), MembershipError> {
    if !l.swarm_public_key.eq_ignore_ascii_case(swarm_public_key) || !l.signer_key.eq_ignore_ascii_case(root) {
        return Err(MembershipError::UntrustedIssuer(l.signer_key.clone()));
    }
    let bad = || MembershipError::Malformed("owner locator".into());
    if l.peer_id.parse::<libp2p::PeerId>().is_err() || l.addrs.len() > MAX_LOCATOR_ADDRS || l.addrs.iter().any(|a| a.contains('\n') || a.parse::<libp2p::Multiaddr>().is_err()) {
        return Err(bad());
    }
    if l.expires_at_ms <= l.issued_at_ms || l.expires_at_ms - l.issued_at_ms > LOCATOR_MAX_LIFE_MS || l.issued_at_ms > now_ms.saturating_add(LOCATOR_MAX_FUTURE_MS) {
        return Err(bad());
    }
    if now_ms >= l.expires_at_ms {
        return Err(MembershipError::Expired { expires_at: l.expires_at_ms, now_ms });
    }
    let pk = libp2p::identity::ed25519::PublicKey::try_from_bytes(&hex::decode(&l.signer_key).map_err(crypto)?).map_err(crypto)?;
    if pk.verify(&locator_bytes(l), &unb64(&l.signature)?) {
        Ok(())
    } else {
        Err(MembershipError::BadSignature)
    }
}

/// The swarm's locator key (hex), from the owner, signed by the swarm's root: members take it from
/// under the swarm's tag.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocatorKeyNotice {
    pub swarm_public_key: String,
    pub locator_key: String,
    pub issued_at_ms: u64,
    pub signer_key: String,
    #[serde(default)]
    pub signature: String,
}

fn locator_key_bytes(n: &LocatorKeyNotice) -> Vec<u8> {
    format!("{LOCATOR_KEY_DOMAIN}\n{}\n{}\n{}\n{}", n.swarm_public_key, n.locator_key, n.issued_at_ms, n.signer_key).into_bytes()
}

pub fn sign_locator_key(mut n: LocatorKeyNotice, root_secret_hex: &str) -> Result<LocatorKeyNotice, MembershipError> {
    let kp = crate::membership::keypair_from_secret_hex(root_secret_hex)?;
    n.signer_key = crate::membership::keypair_public_hex(&kp)?;
    n.signature = b64(&kp.sign(&locator_key_bytes(&n)).map_err(crypto)?);
    Ok(n)
}

pub fn verify_locator_key(n: &LocatorKeyNotice, swarm_public_key: &str, root: &str) -> Result<[u8; SECRET_LEN], MembershipError> {
    if !n.swarm_public_key.eq_ignore_ascii_case(swarm_public_key) || !n.signer_key.eq_ignore_ascii_case(root) {
        return Err(MembershipError::UntrustedIssuer(n.signer_key.clone()));
    }
    let key: [u8; SECRET_LEN] = hex::decode(&n.locator_key).ok().and_then(|b| b.try_into().ok()).ok_or_else(|| MembershipError::Malformed("locator key".into()))?;
    let pk = libp2p::identity::ed25519::PublicKey::try_from_bytes(&hex::decode(&n.signer_key).map_err(crypto)?).map_err(crypto)?;
    if pk.verify(&locator_key_bytes(n), &unb64(&n.signature)?) {
        Ok(key)
    } else {
        Err(MembershipError::BadSignature)
    }
}

/// Fix plan I (D5, Sam 3 Dec): the swarm's recovery secret, from the owner to its members under the
/// swarm's tag ([`RecoveryNotice`]). A stable secret (it never moves with revocations), kept in the
/// owner's backups: a restored owner publishes the swarm's root-signed control blobs under its tag
/// ([`recovery_keys`]), so members on a secret made after the backup still hear it.
pub const KIND_RECOVERY: u8 = 8;
/// The only kinds read from the recovery tag: root-signed control blobs (key sets, revocation lists,
/// epoch notices, locator-key notices). Adverts and catalogues are never published or taken there.
pub const RECOVERY_TAG_KINDS: [u8; 4] = [KIND_REVOCATIONS, KIND_KEYSET, KIND_EPOCH, KIND_LOCATOR_KEY];
const RECOVERY_DOMAIN: &str = "openhydra-swarm-recovery-v1";
const RECOVERY_TAG_INFO: &str = "openhydra-swarm-recovery-tag-v1";
const RECOVERY_BLOB_INFO: &str = "openhydra-swarm-recovery-blob-v1";

/// The tag and seal for a swarm's recovery blobs, from its recovery secret (apart from the swarm
/// secret and the locator key).
pub fn recovery_keys(recovery_secret: &[u8; SECRET_LEN], swarm_public_key: &str) -> SwarmKeys {
    let swarm = swarm_public_key.to_ascii_lowercase();
    let hk = Hkdf::<Sha256>::new(Some(swarm.as_bytes()), recovery_secret);
    let mut tag = [0u8; 16];
    hk.expand(RECOVERY_TAG_INFO.as_bytes(), &mut tag).expect("valid length");
    let mut key = [0u8; 32];
    hk.expand(RECOVERY_BLOB_INFO.as_bytes(), &mut key).expect("valid length");
    SwarmKeys { tag: hex::encode(tag), epoch: 0, key }
}

/// The swarm's recovery secret, signed by its root (sealed with the swarm secret).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryNotice {
    pub swarm_public_key: String,
    pub recovery_secret: String,
    pub issued_at_ms: u64,
    pub signer_key: String,
    #[serde(default)]
    pub signature: String,
}

fn recovery_bytes(n: &RecoveryNotice) -> Vec<u8> {
    format!("{RECOVERY_DOMAIN}\n{}\n{}\n{}\n{}", n.swarm_public_key, n.recovery_secret, n.issued_at_ms, n.signer_key).into_bytes()
}

pub fn sign_recovery(mut n: RecoveryNotice, root_secret_hex: &str) -> Result<RecoveryNotice, MembershipError> {
    let kp = crate::membership::keypair_from_secret_hex(root_secret_hex)?;
    n.signer_key = crate::membership::keypair_public_hex(&kp)?;
    n.signature = b64(&kp.sign(&recovery_bytes(&n)).map_err(crypto)?);
    Ok(n)
}

/// The recovery secret, when `n` is for this swarm and signed by `root`.
pub fn verify_recovery(n: &RecoveryNotice, swarm_public_key: &str, root: &str) -> Result<[u8; SECRET_LEN], MembershipError> {
    if !n.swarm_public_key.eq_ignore_ascii_case(swarm_public_key) || !n.signer_key.eq_ignore_ascii_case(root) {
        return Err(MembershipError::UntrustedIssuer(n.signer_key.clone()));
    }
    let key: [u8; SECRET_LEN] = hex::decode(&n.recovery_secret).ok().and_then(|b| b.try_into().ok()).ok_or_else(|| MembershipError::Malformed("recovery secret".into()))?;
    let pk = libp2p::identity::ed25519::PublicKey::try_from_bytes(&hex::decode(&n.signer_key).map_err(crypto)?).map_err(crypto)?;
    if pk.verify(&recovery_bytes(n), &unb64(&n.signature)?) {
        Ok(key)
    } else {
        Err(MembershipError::BadSignature)
    }
}

/// Fix plan D (D2): the swarm's catalogue, under the swarm's tag: the model names the swarm uses,
/// signed by its root. Only these names are pinned and routed; a member's advert counts only for
/// them, matched exactly. Its version only rises.
pub const KIND_CATALOGUE: u8 = 7;
/// Names in a catalogue at most.
pub const MAX_CATALOGUE_NAMES: usize = 256;
const CATALOGUE_DOMAIN: &str = "openhydra-swarm-catalogue-v1";

/// One name in a swarm's catalogue, with what the owner says it is (both optional).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CatalogueEntry {
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub canonical_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub digest: String,
}

/// The swarm's catalogue (see [`KIND_CATALOGUE`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwarmCatalogue {
    pub swarm_public_key: String,
    pub version: u64,
    pub issued_at_ms: u64,
    /// Sorted by name, each once.
    #[serde(default)]
    pub entries: Vec<CatalogueEntry>,
    pub signer_key: String,
    #[serde(default)]
    pub signature: String,
}

fn catalogue_bytes(c: &SwarmCatalogue) -> Vec<u8> {
    let mut s = format!("{CATALOGUE_DOMAIN}\n{}\n{}\n{}\n{}\n{}", c.swarm_public_key, c.version, c.issued_at_ms, c.signer_key, c.entries.len());
    for e in &c.entries {
        s = format!("{s}\n{}\t{}\t{}", e.name, e.canonical_id, e.digest);
    }
    s.into_bytes()
}

fn check_catalogue(c: &SwarmCatalogue) -> Result<(), MembershipError> {
    let bad = || MembershipError::Malformed("swarm catalogue".into());
    if c.entries.len() > MAX_CATALOGUE_NAMES || !c.entries.windows(2).all(|w| w[0].name < w[1].name) {
        return Err(bad());
    }
    let field_ok = |f: &str, max: usize| f.len() <= max && !f.contains(['\n', '\t']);
    if c.entries.iter().any(|e| e.name.is_empty() || !field_ok(&e.name, MAX_MODEL_ID) || !field_ok(&e.canonical_id, MAX_MODEL_ID) || !field_ok(&e.digest, 128)) {
        return Err(bad());
    }
    Ok(())
}

impl SwarmCatalogue {
    /// The entry for `name`, exactly.
    pub fn entry(&self, name: &str) -> Option<&CatalogueEntry> {
        self.entries.binary_search_by(|e| e.name.as_str().cmp(name)).ok().map(|i| &self.entries[i])
    }
}

/// Sign a catalogue with the root's secret (hex); its entries sorted and each name kept once.
pub fn sign_catalogue(mut c: SwarmCatalogue, root_secret_hex: &str) -> Result<SwarmCatalogue, MembershipError> {
    c.entries.sort();
    c.entries.dedup_by(|a, b| a.name == b.name);
    check_catalogue(&c)?;
    let kp = crate::membership::keypair_from_secret_hex(root_secret_hex)?;
    c.signer_key = crate::membership::keypair_public_hex(&kp)?;
    c.signature = b64(&kp.sign(&catalogue_bytes(&c)).map_err(crypto)?);
    Ok(c)
}

/// A catalogue for `swarm_public_key`, signed by `root`, well formed.
pub fn verify_catalogue(c: &SwarmCatalogue, swarm_public_key: &str, root: &str) -> Result<(), MembershipError> {
    if !c.swarm_public_key.eq_ignore_ascii_case(swarm_public_key) || !c.signer_key.eq_ignore_ascii_case(root) {
        return Err(MembershipError::UntrustedIssuer(c.signer_key.clone()));
    }
    check_catalogue(c)?;
    let pk = libp2p::identity::ed25519::PublicKey::try_from_bytes(&hex::decode(&c.signer_key).map_err(crypto)?).map_err(crypto)?;
    if pk.verify(&catalogue_bytes(c), &unb64(&c.signature)?) {
        Ok(())
    } else {
        Err(MembershipError::BadSignature)
    }
}

/// Fix plan D (D2): which of `providers` (each with the digest it declares for a name, "" for none)
/// form the pool for one catalogue name. With a digest in the catalogue: those declaring it, and
/// those declaring none. Without: one pool, unless two declare conflicting non-empty digests; then
/// the providers of the digest most declare (ties: the smallest), and those declaring none.
pub fn digest_pool<'a, T>(catalogue_digest: &str, providers: &'a [(T, String)]) -> Vec<&'a T> {
    let wanted: Option<String> = if !catalogue_digest.is_empty() {
        Some(catalogue_digest.to_string())
    } else {
        let mut counts: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
        for (_, d) in providers.iter().filter(|(_, d)| !d.is_empty()) {
            *counts.entry(d.as_str()).or_default() += 1;
        }
        if counts.len() <= 1 {
            None
        } else {
            counts.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))).map(|(d, _)| d.to_string())
        }
    };
    providers.iter().filter(|(_, d)| d.is_empty() || wanted.as_deref().is_none_or(|w| w == d)).map(|(t, _)| t).collect()
}

/// "I serve these models to the swarm": signed by the provider, carrying its Provide credential.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwarmAdvert {
    pub swarm_public_key: String,
    pub provider_peer_id: String,
    #[serde(default)]
    pub models: Vec<String>,
    /// Fix plan D: the weights digest the provider declares for a model (its own claim: it catches
    /// honest mistakes, not a lying member). Signed when present.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub digests: std::collections::BTreeMap<String, String>,
    /// The source link the provider states for a model (model-source-link S13): model → link
    /// ([`crate::source_link`]). Signed when present, after the digests; an advert without it signs
    /// as before. A statement, never trust.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub sources: std::collections::BTreeMap<String, String>,
    pub provide_credential: MembershipCredential,
    pub issued_at_ms: u64,
    #[serde(default)]
    pub signature: String,
}

fn advert_bytes(a: &SwarmAdvert) -> Vec<u8> {
    let mut cred = cred_canonical_bytes(&a.provide_credential);
    cred.push(b'\n');
    cred.extend_from_slice(a.provide_credential.signature.as_bytes());
    let mut s = format!(
        "{ADVERT_DOMAIN}\nswarm_public_key={}\nprovider_peer_id={}\nissued_at_ms={}\ncredential={}\nmodels={}",
        a.swarm_public_key,
        a.provider_peer_id,
        a.issued_at_ms,
        hex::encode(Sha256::digest(&cred)),
        a.models.len()
    );
    for m in &a.models {
        s.push('\n');
        s.push_str(m);
    }
    // Only when present: an advert without digests signs as before.
    for (m, d) in &a.digests {
        s = format!("{s}\ndigest={m} {d}");
    }
    // Only when present, after the digests: an advert without sources signs as before.
    for (m, l) in &a.sources {
        s = format!("{s}\nsource={m} {l}");
    }
    s.into_bytes()
}

fn check_models(models: &[String]) -> Result<(), MembershipError> {
    if models.len() > MAX_ADVERT_MODELS {
        return Err(MembershipError::Malformed("too many models in an advert".into()));
    }
    for m in models {
        if m.is_empty() || m.len() > MAX_MODEL_ID || m.contains('\n') {
            return Err(MembershipError::Malformed("an advert's model id".into()));
        }
    }
    Ok(())
}

/// Sign an advert with the provider's identity (the key its Provide credential binds).
pub fn sign_advert(
    swarm_public_key: &str,
    models: Vec<String>,
    provide_credential: MembershipCredential,
    issued_at_ms: u64,
    provider: &libp2p::identity::Keypair,
) -> Result<SwarmAdvert, MembershipError> {
    check_models(&models)?;
    sign_advert_with_digests(swarm_public_key, models, std::collections::BTreeMap::new(), provide_credential, issued_at_ms, provider)
}

/// [`sign_advert`] declaring a weights digest for some of the models (fix plan D).
pub fn sign_advert_with_digests(
    swarm_public_key: &str,
    models: Vec<String>,
    digests: std::collections::BTreeMap<String, String>,
    provide_credential: MembershipCredential,
    issued_at_ms: u64,
    provider: &libp2p::identity::Keypair,
) -> Result<SwarmAdvert, MembershipError> {
    sign_advert_full(swarm_public_key, models, digests, std::collections::BTreeMap::new(), provide_credential, issued_at_ms, provider)
}

/// Whether an advert's `sources` are well-formed: each for a listed model, each a well-formed link.
fn check_sources(models: &[String], sources: &std::collections::BTreeMap<String, String>) -> Result<(), MembershipError> {
    if sources.keys().any(|m| !models.contains(m)) || sources.values().any(|l| !crate::source_link::is_well_formed(l)) {
        return Err(MembershipError::Malformed("an advert's sources".into()));
    }
    Ok(())
}

/// [`sign_advert_with_digests`] also stating a source link for some of the models (S13).
pub fn sign_advert_full(
    swarm_public_key: &str,
    models: Vec<String>,
    digests: std::collections::BTreeMap<String, String>,
    sources: std::collections::BTreeMap<String, String>,
    provide_credential: MembershipCredential,
    issued_at_ms: u64,
    provider: &libp2p::identity::Keypair,
) -> Result<SwarmAdvert, MembershipError> {
    check_models(&models)?;
    if digests.keys().any(|m| !models.contains(m)) || digests.values().any(|d| d.is_empty() || d.len() > 128 || d.contains('\n')) {
        return Err(MembershipError::Malformed("an advert's digests".into()));
    }
    check_sources(&models, &sources)?;
    let mut a = SwarmAdvert {
        swarm_public_key: swarm_public_key.to_ascii_lowercase(),
        provider_peer_id: provider.public().to_peer_id().to_string(),
        models,
        digests,
        sources,
        provide_credential,
        issued_at_ms,
        signature: String::new(),
    };
    let sig = provider.sign(&advert_bytes(&a)).map_err(crypto)?;
    a.signature = b64(&sig);
    Ok(a)
}

/// Check an advert for `swarm_public_key` at `now_ms`: fresh, its credential verified against
/// `trust` with the Provide capability, bound to the provider that signed it.
pub fn verify_advert(
    a: &SwarmAdvert,
    swarm_public_key: &str,
    now_ms: u64,
    trust: &Trust<'_>,
) -> Result<VerifiedCredential, MembershipError> {
    check_models(&a.models)?;
    if a.digests.keys().any(|m| !a.models.contains(m)) || a.digests.values().any(|d| d.is_empty() || d.len() > 128 || d.contains('\n')) {
        return Err(MembershipError::Malformed("an advert's digests".into()));
    }
    check_sources(&a.models, &a.sources)?;
    let swarm = swarm_public_key.to_ascii_lowercase();
    if a.swarm_public_key != swarm || a.provide_credential.swarm_public_key.to_ascii_lowercase() != swarm {
        return Err(MembershipError::Malformed("advert for another swarm".into()));
    }
    if a.issued_at_ms.saturating_add(ADVERT_MAX_AGE_MS) <= now_ms || a.issued_at_ms > now_ms.saturating_add(ADVERT_MAX_FUTURE_MS) {
        return Err(MembershipError::Expired { expires_at: a.issued_at_ms.saturating_add(ADVERT_MAX_AGE_MS), now_ms });
    }
    let v = verify_credential_with(&a.provide_credential, now_ms, trust)?;
    if !v.credential.has_capability(CAP_PROVIDE) {
        return Err(MembershipError::Malformed("the advert's credential doesn't grant Provide".into()));
    }
    // A credential limited to some models advertises only those (review 2 Dec).
    if !v.credential.models.is_empty() {
        let covered = |m: &str| v.credential.models.iter().any(|c| c.split_once("@sha256:").map_or(c.as_str(), |(id, _)| id) == m);
        if !a.models.iter().all(|m| covered(m)) {
            return Err(MembershipError::Malformed("the advert names models its credential doesn't cover".into()));
        }
    }
    let bound = credential_member_peer_id(&v.credential)?;
    if bound.to_string() != a.provider_peer_id {
        return Err(MembershipError::MemberMismatch { expected: a.provider_peer_id.clone(), found: bound.to_string() });
    }
    let pk_bytes = hex::decode(&v.credential.member_public_key).map_err(crypto)?;
    let pk = libp2p::identity::ed25519::PublicKey::try_from_bytes(&pk_bytes).map_err(crypto)?;
    if !pk.verify(&advert_bytes(a), &unb64(&a.signature)?) {
        return Err(MembershipError::BadSignature);
    }
    Ok(v)
}

/// Bootstrap scaling Phase 3, design note 3 (7 Dec 2026): a providing member's "where I am now",
/// under the swarm's tag, sealed with its key (as adverts are), so a bootstrap learns nothing it
/// didn't already see. A node holds one home bootstrap and reserves relays on its nearest ones;
/// when it fails over, its relay address moves and the hints members held go stale. Each
/// providing node publishes its own, every [`LOCATOR_EVERY_MS`] and at once when its addresses
/// change; members keep the newest (highest `seq`) per provider and dial it there. It carries no
/// models: only the swarm's members, who already read the adverts, can open it.
pub const KIND_PROVIDER_LOCATOR: u8 = 9;
/// A provider's locator lasts this long at most (it is re-sent every [`LOCATOR_EVERY_MS`], and is
/// used only while the provider's adverts are current).
pub const PROVIDER_LOCATOR_MAX_LIFE_MS: u64 = 3600 * 1000;
const PROVIDER_LOCATOR_DOMAIN: &str = "openhydra-swarm-provider-locator-v1";

/// Where one provider of a swarm can be reached now: signed by the provider's own identity, with
/// the Provide credential that makes it one (checked as an advert's is, [`verify_provider_locator`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderLocator {
    pub swarm_public_key: String,
    pub peer_id: String,
    #[serde(default)]
    pub addrs: Vec<String>,
    /// Higher is newer, per provider.
    pub seq: u64,
    pub issued_at_ms: u64,
    pub expires_at_ms: u64,
    pub provide_credential: MembershipCredential,
    #[serde(default)]
    pub signature: String,
}

fn provider_locator_bytes(l: &ProviderLocator) -> Vec<u8> {
    let mut cred = cred_canonical_bytes(&l.provide_credential);
    cred.push(b'\n');
    cred.extend_from_slice(l.provide_credential.signature.as_bytes());
    let mut s = format!(
        "{PROVIDER_LOCATOR_DOMAIN}\nswarm_public_key={}\npeer_id={}\nseq={}\nissued_at_ms={}\nexpires_at_ms={}\ncredential={}\naddrs={}",
        l.swarm_public_key,
        l.peer_id,
        l.seq,
        l.issued_at_ms,
        l.expires_at_ms,
        hex::encode(Sha256::digest(&cred)),
        l.addrs.len()
    );
    for a in &l.addrs {
        s.push('\n');
        s.push_str(a);
    }
    s.into_bytes()
}

fn check_locator_addrs(addrs: &[String]) -> Result<(), MembershipError> {
    if addrs.len() > MAX_LOCATOR_ADDRS || addrs.iter().any(|a| a.contains('\n') || a.parse::<libp2p::Multiaddr>().is_err()) {
        return Err(MembershipError::Malformed("a provider locator's addresses".into()));
    }
    Ok(())
}

/// Sign a provider's locator with its identity (the key its Provide credential binds), valid from
/// `issued_at_ms` for `life_ms` (at most [`PROVIDER_LOCATOR_MAX_LIFE_MS`]).
pub fn sign_provider_locator(
    swarm_public_key: &str,
    addrs: Vec<String>,
    seq: u64,
    issued_at_ms: u64,
    life_ms: u64,
    provide_credential: MembershipCredential,
    provider: &libp2p::identity::Keypair,
) -> Result<ProviderLocator, MembershipError> {
    check_locator_addrs(&addrs)?;
    if life_ms == 0 || life_ms > PROVIDER_LOCATOR_MAX_LIFE_MS {
        return Err(MembershipError::Malformed("a provider locator's life".into()));
    }
    let mut l = ProviderLocator {
        swarm_public_key: swarm_public_key.to_ascii_lowercase(),
        peer_id: provider.public().to_peer_id().to_string(),
        addrs,
        seq,
        issued_at_ms,
        expires_at_ms: issued_at_ms.saturating_add(life_ms),
        provide_credential,
        signature: String::new(),
    };
    l.signature = b64(&provider.sign(&provider_locator_bytes(&l)).map_err(crypto)?);
    Ok(l)
}

/// Check a provider's locator for `swarm_public_key` at `now_ms`: well formed, current (not expired,
/// living [`PROVIDER_LOCATOR_MAX_LIFE_MS`] at most, dated no more than [`LOCATOR_MAX_FUTURE_MS`]
/// ahead), its credential verified against `trust` with the Provide capability (the chain to the
/// swarm's root that adverts use), bound to the peer that signed it.
pub fn verify_provider_locator(
    l: &ProviderLocator,
    swarm_public_key: &str,
    now_ms: u64,
    trust: &Trust<'_>,
) -> Result<VerifiedCredential, MembershipError> {
    check_locator_addrs(&l.addrs)?;
    let swarm = swarm_public_key.to_ascii_lowercase();
    if l.swarm_public_key != swarm || l.provide_credential.swarm_public_key.to_ascii_lowercase() != swarm {
        return Err(MembershipError::Malformed("provider locator for another swarm".into()));
    }
    if l.expires_at_ms <= l.issued_at_ms || l.expires_at_ms - l.issued_at_ms > PROVIDER_LOCATOR_MAX_LIFE_MS || l.issued_at_ms > now_ms.saturating_add(LOCATOR_MAX_FUTURE_MS) {
        return Err(MembershipError::Malformed("a provider locator's dates".into()));
    }
    // A provider numbers its locators with the time it signs them (`seq` = `issued_at_ms`): one
    // numbered further ahead would outrank every later one until members restart (review 7 Dec, C3).
    if l.seq > l.issued_at_ms.saturating_add(LOCATOR_MAX_FUTURE_MS) {
        return Err(MembershipError::Malformed("a provider locator's sequence is ahead of its date".into()));
    }
    if now_ms >= l.expires_at_ms {
        return Err(MembershipError::Expired { expires_at: l.expires_at_ms, now_ms });
    }
    let v = verify_credential_with(&l.provide_credential, now_ms, trust)?;
    if !v.credential.has_capability(CAP_PROVIDE) {
        return Err(MembershipError::Malformed("the provider locator's credential doesn't grant Provide".into()));
    }
    let bound = credential_member_peer_id(&v.credential)?;
    if bound.to_string() != l.peer_id {
        return Err(MembershipError::MemberMismatch { expected: l.peer_id.clone(), found: bound.to_string() });
    }
    let pk_bytes = hex::decode(&v.credential.member_public_key).map_err(crypto)?;
    let pk = libp2p::identity::ed25519::PublicKey::try_from_bytes(&pk_bytes).map_err(crypto)?;
    if !pk.verify(&provider_locator_bytes(l), &unb64(&l.signature)?) {
        return Err(MembershipError::BadSignature);
    }
    Ok(v)
}

/// Of `locators` (already verified), the newest per provider: the highest `seq`, ties to the later
/// expiry. A replayed older one never displaces a newer one.
pub fn newest_provider_locators(locators: impl IntoIterator<Item = ProviderLocator>) -> std::collections::BTreeMap<String, ProviderLocator> {
    let mut out: std::collections::BTreeMap<String, ProviderLocator> = std::collections::BTreeMap::new();
    for l in locators {
        let newer = out.get(&l.peer_id).is_none_or(|h| (l.seq, l.expires_at_ms) > (h.seq, h.expires_at_ms));
        if newer {
            out.insert(l.peer_id.clone(), l);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    /// Fix plan I (D5, Sam 3 Dec): the recovery notice is the root's, every field signed; the
    /// recovery tag is apart from the swarm's and the locator's tags (same bytes, other uses).
    #[test]
    fn a_recovery_notice_is_the_roots_and_its_tag_is_its_own() {
        use super::*;
        let (swarm, root) = crate::membership::generate_group_keypair_hex().unwrap();
        let secret = generate_swarm_secret();
        let n = sign_recovery(RecoveryNotice { swarm_public_key: swarm.clone(), recovery_secret: hex::encode(secret), issued_at_ms: 1, signer_key: String::new(), signature: String::new() }, &root).unwrap();
        assert_eq!(verify_recovery(&n, &swarm, &swarm).unwrap(), secret);
        let (other, other_root) = crate::membership::generate_group_keypair_hex().unwrap();
        assert!(verify_recovery(&n, &other, &swarm).is_err(), "another swarm");
        assert!(verify_recovery(&n, &swarm, &other).is_err(), "not the current root");
        let forged = sign_recovery(RecoveryNotice { signature: String::new(), ..n.clone() }, &other_root).unwrap();
        assert!(verify_recovery(&forged, &swarm, &swarm).is_err(), "signed by another key");
        for change in 0..2 {
            let mut t = n.clone();
            match change {
                0 => t.recovery_secret = hex::encode(generate_swarm_secret()),
                _ => t.issued_at_ms += 1,
            }
            assert!(verify_recovery(&t, &swarm, &swarm).is_err(), "change {change}");
        }
        let r = recovery_keys(&secret, &swarm);
        assert_ne!(r.tag, swarm_keys(&secret, 0, &swarm).tag);
        assert_ne!(r.tag, locator_keys(&secret, &swarm).tag);
        assert_ne!(r.key, locator_keys(&secret, &swarm).key);
        assert_eq!(r.tag, recovery_keys(&secret, &swarm.to_ascii_uppercase()).tag, "the swarm key's case doesn't matter");
        assert!(!RECOVERY_TAG_KINDS.contains(&KIND_ADVERT) && !RECOVERY_TAG_KINDS.contains(&KIND_CATALOGUE) && !RECOVERY_TAG_KINDS.contains(&KIND_RECOVERY));
    }

    /// Fix plan D (D2): the catalogue is the root's, names sorted and each once, every field signed;
    /// a pool splits by digest only on conflicting declared digests.
    #[test]
    fn a_catalogue_is_the_roots_and_pools_split_only_on_conflicting_digests() {
        let (swarm, root) = crate::membership::generate_group_keypair_hex().unwrap();
        let e = |n: &str, c: &str, d: &str| CatalogueEntry { name: n.into(), canonical_id: c.into(), digest: d.into() };
        let c = sign_catalogue(
            SwarmCatalogue { swarm_public_key: swarm.clone(), version: 3, issued_at_ms: 1, entries: vec![e("qwen3:8b", "", ""), e("llama3:8b", "llama3/8b", "sha256:aa"), e("qwen3:8b", "x", "")], signer_key: String::new(), signature: String::new() },
            &root,
        )
        .unwrap();
        verify_catalogue(&c, &swarm, &swarm).unwrap();
        assert_eq!(c.entries.iter().map(|x| x.name.as_str()).collect::<Vec<_>>(), vec!["llama3:8b", "qwen3:8b"], "sorted, each once");
        assert_eq!(c.entry("llama3:8b").unwrap().digest, "sha256:aa");
        assert!(c.entry("Llama3:8b").is_none(), "names match exactly");
        for change in 0..4 {
            let mut t = c.clone();
            match change {
                0 => t.version += 1,
                1 => t.entries[0].digest = "sha256:bb".into(),
                2 => t.entries.pop().map(|_| ()).unwrap(),
                _ => t.entries[1].name = "qwen3:14b".into(),
            }
            assert!(verify_catalogue(&t, &swarm, &swarm).is_err(), "change {change}");
        }
        let (_, other_root) = crate::membership::generate_group_keypair_hex().unwrap();
        assert!(verify_catalogue(&sign_catalogue(c.clone(), &other_root).unwrap(), &swarm, &swarm).is_err(), "not the root's");
        let too_many = SwarmCatalogue { entries: (0..=MAX_CATALOGUE_NAMES).map(|i| e(&format!("m{i:04}"), "", "")).collect(), ..c.clone() };
        assert!(sign_catalogue(too_many, &root).is_err());

        // Pools: one, unless declared digests conflict.
        let p = |v: &[(&'static str, &str)]| v.iter().map(|(n, d)| (*n, d.to_string())).collect::<Vec<_>>();
        fn names(v: Vec<&&'static str>) -> Vec<&'static str> {
            let mut v: Vec<&'static str> = v.into_iter().copied().collect();
            v.sort();
            v
        }
        assert_eq!(names(digest_pool("", &p(&[("a", ""), ("b", "")]))), vec!["a", "b"]);
        assert_eq!(names(digest_pool("", &p(&[("a", "d1"), ("b", "")]))), vec!["a", "b"], "one declared, one not: together");
        assert_eq!(names(digest_pool("", &p(&[("a", "d1"), ("b", "d2"), ("c", "d2"), ("u", "")]))), vec!["b", "c", "u"], "conflict: the digest most declare");
        assert_eq!(names(digest_pool("d1", &p(&[("a", "d1"), ("b", "d2"), ("u", "")]))), vec!["a", "u"], "the catalogue's digest decides");
    }

    /// Fix plan D: an advert's declared digests are signed, and only for models it lists.
    #[test]
    fn an_adverts_digests_are_signed() {
        let (swarm, secret) = crate::membership::generate_group_keypair_hex().unwrap();
        let provider = libp2p::identity::Keypair::generate_ed25519();
        let pk = crate::membership::keypair_public_hex(&provider).unwrap();
        let cred = crate::membership::sign_credential_with_secret_hex(
            MembershipCredential::new_unsigned(pk, "", "Acme", 1, u64::MAX / 2).granting(CAP_PROVIDE),
            &secret,
        )
        .unwrap();
        let d: std::collections::BTreeMap<String, String> = [("m".to_string(), "sha256:aa".to_string())].into();
        let a = sign_advert_with_digests(&swarm, vec!["m".into()], d.clone(), cred.clone(), 1, &provider).unwrap();
        assert!(sign_advert_with_digests(&swarm, vec!["m".into()], [("x".to_string(), "d".to_string())].into(), cred.clone(), 1, &provider).is_err(), "only for listed models");
        let mut forged = a.clone();
        forged.digests.insert("m".into(), "sha256:bb".into());
        assert_ne!(advert_bytes(&forged), advert_bytes(&a));
        let plain = sign_advert(&swarm, vec!["m".into()], cred, 1, &provider).unwrap();
        assert!(plain.digests.is_empty());
    }

    /// Fix plan A: a locator is the owner's (current root), current, a day at most, not dated far
    /// ahead; sealed under a tag the locator key gives, apart from any swarm secret.
    #[test]
    fn an_owner_locator_is_the_roots_current_and_sealed_apart() {
        let (swarm, root) = crate::membership::generate_group_keypair_hex().unwrap();
        let now = 1_750_000_000_000u64;
        let node = libp2p::identity::Keypair::generate_ed25519().public().to_peer_id().to_string();
        let base = OwnerLocator {
            swarm_public_key: swarm.clone(),
            peer_id: node.clone(),
            addrs: vec!["/ip4/203.0.113.4/tcp/4001/p2p/12D3KooWEL5wQfB4e4Yy3XhQb1fJ1v8RKzMZ6pNnA7c6GmvAEqMq/p2p-circuit".into()],
            seq: now,
            issued_at_ms: now,
            expires_at_ms: now + LOCATOR_MAX_LIFE_MS,
            signer_key: String::new(),
            signature: String::new(),
        };
        let l = sign_locator(base.clone(), &root).unwrap();
        verify_locator(&l, &swarm, &swarm, now + 1).unwrap();
        assert!(verify_locator(&l, &swarm, &swarm, now + LOCATOR_MAX_LIFE_MS).is_err(), "expired");
        assert!(verify_locator(&l, &swarm, &swarm, now - LOCATOR_MAX_FUTURE_MS - 1).is_err(), "dated too far ahead of the reader");
        verify_locator(&l, &swarm, &swarm, now - LOCATOR_MAX_FUTURE_MS + 1).unwrap();
        let (other, other_root) = crate::membership::generate_group_keypair_hex().unwrap();
        assert!(verify_locator(&l, &other, &other, now).is_err(), "another swarm");
        assert!(verify_locator(&sign_locator(base.clone(), &other_root).unwrap(), &swarm, &swarm, now).is_err(), "signed by another root");
        let mut long = base.clone();
        long.expires_at_ms = now + LOCATOR_MAX_LIFE_MS + 1;
        assert!(verify_locator(&sign_locator(long, &root).unwrap(), &swarm, &swarm, now).is_err(), "more than a day");
        for change in 0..3 {
            let mut t = l.clone();
            match change {
                0 => t.seq += 1,
                1 => t.addrs.clear(),
                _ => t.peer_id = libp2p::identity::Keypair::generate_ed25519().public().to_peer_id().to_string(),
            }
            assert!(verify_locator(&t, &swarm, &swarm, now).is_err(), "change {change}");
        }
        // The locator tag is the locator key's, not the secret's, and seals apart.
        let (lk, secret) = (generate_swarm_secret(), generate_swarm_secret());
        let (lt, st) = (locator_keys(&lk, &swarm), swarm_keys(&secret, 1, &swarm));
        assert_ne!(lt.tag, st.tag);
        assert_eq!(lt.tag, locator_keys(&lk, &swarm.to_ascii_uppercase()).tag);
        assert_ne!(lt.tag, locator_keys(&lk, &other).tag);
        let blob = seal_blob(&lt, KIND_LOCATOR, &node.parse().unwrap(), now, &serde_json::to_vec(&l).unwrap()).unwrap();
        assert!(open_blob(&st, &blob).is_err());
        let back: OwnerLocator = serde_json::from_slice(&open_blob(&lt, &blob).unwrap()).unwrap();
        assert_eq!(back, l);
        // The key notice: the root's, the key it carries.
        let n = sign_locator_key(LocatorKeyNotice { swarm_public_key: swarm.clone(), locator_key: hex::encode(lk), issued_at_ms: now, signer_key: String::new(), signature: String::new() }, &root).unwrap();
        assert_eq!(verify_locator_key(&n, &swarm, &swarm).unwrap(), lk);
        let mut swapped = n.clone();
        swapped.locator_key = hex::encode(generate_swarm_secret());
        assert!(verify_locator_key(&swapped, &swarm, &swarm).is_err());
        assert!(verify_locator_key(&sign_locator_key(n.clone(), &other_root).unwrap(), &swarm, &swarm).is_err());
    }

    use super::*;
    use crate::membership::{keypair_public_hex, sign_credential, CAP_SERVE};
    use std::collections::BTreeSet;

    fn kp() -> libp2p::identity::Keypair {
        libp2p::identity::Keypair::generate_ed25519()
    }
    const NOW: u64 = 1_750_000_000_000;

    fn provide_cred(root: &libp2p::identity::Keypair, provider: &libp2p::identity::Keypair, caps: u32) -> MembershipCredential {
        let c = MembershipCredential::new_unsigned(keypair_public_hex(provider).unwrap(), "", "Acme", NOW - 1000, NOW + 86_400_000)
            .granting(caps)
            .schema3();
        sign_credential(c, root).unwrap()
    }

    #[test]
    fn only_the_member_opens_its_sealed_secret() {
        let (root, member, other) = (kp(), kp(), kp());
        let swarm = keypair_public_hex(&root).unwrap();
        let secret = generate_swarm_secret();
        let sealed = seal_secret_to_member(&secret, 1, &swarm, &keypair_public_hex(&member).unwrap()).unwrap();
        assert_eq!(open_sealed_secret(&sealed, 1, &swarm, &member).unwrap(), secret);
        assert!(open_sealed_secret(&sealed, 1, &swarm, &other).is_err(), "another key");
        assert!(open_sealed_secret(&sealed, 2, &swarm, &member).is_err(), "another epoch");
        assert!(open_sealed_secret(&sealed, 1, &keypair_public_hex(&other).unwrap(), &member).is_err(), "another swarm");
        // Two seals of one secret differ (fresh ephemeral key and nonce).
        assert_ne!(sealed, seal_secret_to_member(&secret, 1, &swarm, &keypair_public_hex(&member).unwrap()).unwrap());
        assert!(!sealed.contains(&hex::encode(secret)));
    }

    #[test]
    fn a_blob_opens_only_with_its_swarms_key_and_untouched() {
        let swarm = keypair_public_hex(&kp()).unwrap();
        let secret = generate_swarm_secret();
        let keys = swarm_keys(&secret, 1, &swarm);
        let me = kp().public().to_peer_id();
        let blob = seal_blob(&keys, KIND_ADVERT, &me, NOW, b"hello swarm").unwrap();
        assert_eq!(open_blob(&keys, &blob).unwrap(), b"hello swarm");
        // Another secret, another epoch: another tag; and its key can't open this one.
        let other = swarm_keys(&generate_swarm_secret(), 1, &swarm);
        assert_ne!(other.tag, keys.tag);
        assert_ne!(swarm_keys(&secret, 2, &swarm).tag, keys.tag);
        let mut moved = blob.clone();
        moved.tag = other.tag.clone();
        assert!(open_blob(&other, &moved).is_err());
        // Any field the bootstrap could change: refused.
        for change in 0..3 {
            let mut b = blob.clone();
            match change {
                0 => b.uploader = kp().public().to_peer_id().to_string(),
                1 => b.issued_at_ms += 1,
                _ => b.kind = KIND_REVOCATIONS,
            }
            assert!(open_blob(&keys, &b).is_err(), "change {change}");
        }
        // A part moved to another place, or into a list of another length: refused (fix plan E).
        let part = seal_blob_part(&keys, KIND_REVOCATIONS, 1, 3, &me, NOW, b"part").unwrap();
        assert_eq!(open_blob(&keys, &part).unwrap(), b"part");
        for (at, of) in [(0u16, 3u16), (2, 3), (1, 2), (1, 4)] {
            let mut b = part.clone();
            (b.part, b.parts) = (at, of);
            assert!(open_blob(&keys, &b).is_err(), "part {at} of {of}");
        }
        // The tag says nothing a bootstrap can tie to the swarm key.
        assert!(!keys.tag.contains(&swarm[..8]));
        assert!(seal_blob(&keys, KIND_ADVERT, &me, NOW, &vec![0u8; MAX_BLOB_BYTES + 1]).is_err());
    }

    /// S13: an advert's source links are signed (after the digests), only for listed models, only
    /// well-formed; an advert without them signs exactly as before (frozen tail).
    #[test]
    fn an_adverts_sources_are_signed_and_absent_ones_change_nothing() {
        let (root, provider) = (kp(), kp());
        let swarm = keypair_public_hex(&root).unwrap();
        let none = BTreeSet::new();
        let trust = Trust { revoked: &none, keys: None };
        let cred = provide_cred(&root, &provider, CAP_SERVE | CAP_PROVIDE);
        let d: std::collections::BTreeMap<String, String> = [("m".to_string(), "sha256:aa".to_string())].into();
        let src: std::collections::BTreeMap<String, String> = [("m".to_string(), "hf:unsloth/gemma-3-4b-it-GGUF@main".to_string())].into();
        let plain = sign_advert_with_digests(&swarm, vec!["m".into()], d.clone(), cred.clone(), NOW, &provider).unwrap();
        let bytes = String::from_utf8(advert_bytes(&plain)).unwrap();
        assert!(bytes.ends_with("\nmodels=1\nm\ndigest=m sha256:aa"), "no sources: the bytes end as before: {bytes}");
        assert!(!serde_json::to_string(&plain).unwrap().contains("sources"));
        let with = sign_advert_full(&swarm, vec!["m".into()], d.clone(), src.clone(), cred.clone(), NOW, &provider).unwrap();
        assert!(String::from_utf8(advert_bytes(&with)).unwrap().ends_with("\ndigest=m sha256:aa\nsource=m hf:unsloth/gemma-3-4b-it-GGUF@main"));
        verify_advert(&with, &swarm, NOW + 1000, &trust).unwrap();
        // A rewritten or added link breaks the signature.
        let mut forged = with.clone();
        forged.sources.insert("m".into(), "hf:evilco/gemma-3-4b-it-GGUF@main".into());
        assert!(matches!(verify_advert(&forged, &swarm, NOW + 1000, &trust), Err(MembershipError::BadSignature)));
        let mut stapled = plain.clone();
        stapled.sources = src.clone();
        assert!(verify_advert(&stapled, &swarm, NOW + 1000, &trust).is_err());
        // Only listed models; only well-formed links.
        assert!(sign_advert_full(&swarm, vec!["m".into()], d.clone(), [("x".to_string(), "hf:a/b@main".to_string())].into(), cred.clone(), NOW, &provider).is_err());
        assert!(sign_advert_full(&swarm, vec!["m".into()], d, [("m".to_string(), "hf:a b@main".to_string())].into(), cred, NOW, &provider).is_err());
    }

    #[test]
    fn an_advert_needs_a_provide_credential_bound_to_its_signer() {
        let (root, provider, thief) = (kp(), kp(), kp());
        let swarm = keypair_public_hex(&root).unwrap();
        let none = BTreeSet::new();
        let trust = Trust { revoked: &none, keys: None };
        let cred = provide_cred(&root, &provider, CAP_SERVE | CAP_PROVIDE);
        let ad = sign_advert(&swarm, vec!["qwen3:8b".into()], cred.clone(), NOW, &provider).unwrap();
        verify_advert(&ad, &swarm, NOW + 1000, &trust).unwrap();
        // Stale, or too far ahead: refused.
        assert!(verify_advert(&ad, &swarm, NOW + ADVERT_MAX_AGE_MS, &trust).is_err());
        assert!(verify_advert(&ad, &swarm, NOW - ADVERT_MAX_FUTURE_MS - 1, &trust).is_err());
        // Someone else signing with that provider's credential: refused (bound to the provider).
        let stolen = sign_advert(&swarm, vec!["qwen3:8b".into()], cred.clone(), NOW, &thief).unwrap();
        assert!(matches!(verify_advert(&stolen, &swarm, NOW + 1, &trust), Err(MembershipError::MemberMismatch { .. })));
        // A model added after signing: refused.
        let mut grown = ad.clone();
        grown.models.push("llama3:70b".into());
        assert!(matches!(verify_advert(&grown, &swarm, NOW + 1, &trust), Err(MembershipError::BadSignature)));
        // A consume-only credential can't advertise.
        let consumer = sign_advert(&swarm, vec!["m".into()], provide_cred(&root, &provider, CAP_SERVE), NOW, &provider).unwrap();
        assert!(verify_advert(&consumer, &swarm, NOW + 1, &trust).is_err());
        // A revoked provider: refused.
        let revoked: BTreeSet<String> = [keypair_public_hex(&provider).unwrap()].into_iter().collect();
        assert!(matches!(
            verify_advert(&ad, &swarm, NOW + 1, &Trust { revoked: &revoked, keys: None }),
            Err(MembershipError::Revoked(_))
        ));
        // Another swarm's advert: refused.
        assert!(verify_advert(&ad, &keypair_public_hex(&kp()).unwrap(), NOW + 1, &trust).is_err());
    }

    /// Phase 3, design note 3 (7 Dec 2026): a provider's locator is its own (signed by the key its
    /// Provide credential binds), for its swarm, current, every field signed; sealed with the swarm's
    /// keys; the newest per provider wins.
    #[test]
    fn a_provider_locator_is_the_providers_own_current_and_sealed() {
        let (root, provider, thief) = (kp(), kp(), kp());
        let swarm = keypair_public_hex(&root).unwrap();
        let none = BTreeSet::new();
        let trust = Trust { revoked: &none, keys: None };
        let cred = provide_cred(&root, &provider, CAP_SERVE | CAP_PROVIDE);
        let circuit = "/ip4/203.0.113.4/tcp/4001/p2p/12D3KooWEL5wQfB4e4Yy3XhQb1fJ1v8RKzMZ6pNnA7c6GmvAEqMq/p2p-circuit".to_string();
        let life = PROVIDER_LOCATOR_MAX_LIFE_MS;
        let l = sign_provider_locator(&swarm, vec![circuit.clone()], NOW, NOW, life, cred.clone(), &provider).unwrap();
        assert_eq!(l.peer_id, provider.public().to_peer_id().to_string());
        verify_provider_locator(&l, &swarm, NOW + 1, &trust).unwrap();

        // Expired, or dated too far ahead of the reader: refused.
        assert!(matches!(verify_provider_locator(&l, &swarm, NOW + life, &trust), Err(MembershipError::Expired { .. })));
        assert!(verify_provider_locator(&l, &swarm, NOW - LOCATOR_MAX_FUTURE_MS - 1, &trust).is_err(), "from the future");
        verify_provider_locator(&l, &swarm, NOW - LOCATOR_MAX_FUTURE_MS + 1, &trust).unwrap();
        // Review 7 Dec (C3): a sequence further ahead of its date than a clock may be off: refused
        // (it would outrank every later locator of the provider's); one within it is taken.
        let ahead = sign_provider_locator(&swarm, vec![], u64::MAX, NOW, life, cred.clone(), &provider).unwrap();
        assert!(verify_provider_locator(&ahead, &swarm, NOW + 1, &trust).is_err(), "a huge sequence");
        let ahead = sign_provider_locator(&swarm, vec![], NOW + LOCATOR_MAX_FUTURE_MS + 1, NOW, life, cred.clone(), &provider).unwrap();
        assert!(verify_provider_locator(&ahead, &swarm, NOW + 1, &trust).is_err(), "just past the allowance");
        let within = sign_provider_locator(&swarm, vec![], NOW + LOCATOR_MAX_FUTURE_MS, NOW, life, cred.clone(), &provider).unwrap();
        verify_provider_locator(&within, &swarm, NOW + 1, &trust).unwrap();
        // Longer than allowed: not signed, and refused if made by hand.
        assert!(sign_provider_locator(&swarm, vec![], NOW, NOW, life + 1, cred.clone(), &provider).is_err());
        let mut long = l.clone();
        long.expires_at_ms += 1;
        assert!(verify_provider_locator(&long, &swarm, NOW + 1, &trust).is_err());

        // Any field changed after signing: refused.
        for change in 0..5 {
            let mut t = l.clone();
            match change {
                0 => t.seq += 1,
                1 => t.addrs.push("/ip4/198.51.100.7/udp/4001/quic-v1".into()),
                2 => t.addrs.clear(),
                3 => t.issued_at_ms += 1,
                // Another valid credential of the provider's, swapped in.
                _ => {
                    let c = MembershipCredential::new_unsigned(keypair_public_hex(&provider).unwrap(), "", "Acme", NOW - 2000, NOW + 86_400_000).granting(CAP_SERVE | CAP_PROVIDE).schema3();
                    t.provide_credential = sign_credential(c, &root).unwrap();
                    verify_credential_with(&t.provide_credential, NOW + 1, &trust).unwrap();
                }
            }
            assert!(verify_provider_locator(&t, &swarm, NOW + 1, &trust).is_err(), "change {change}");
        }
        // Signed by someone else with the provider's credential: refused (bound to the provider);
        // and claiming the provider's peer id doesn't help either.
        let stolen = sign_provider_locator(&swarm, vec![circuit.clone()], NOW, NOW, life, cred.clone(), &thief).unwrap();
        assert!(matches!(verify_provider_locator(&stolen, &swarm, NOW + 1, &trust), Err(MembershipError::MemberMismatch { .. })));
        let mut posing = stolen.clone();
        posing.peer_id = l.peer_id.clone();
        assert!(matches!(verify_provider_locator(&posing, &swarm, NOW + 1, &trust), Err(MembershipError::BadSignature)));
        // Another swarm: refused (its credential is this swarm's, and the reader's swarm differs).
        assert!(verify_provider_locator(&l, &keypair_public_hex(&kp()).unwrap(), NOW + 1, &trust).is_err());
        let other_root = kp();
        let other_swarm = keypair_public_hex(&other_root).unwrap();
        let mixed = sign_provider_locator(&other_swarm, vec![], NOW, NOW, life, cred.clone(), &provider).unwrap();
        assert!(verify_provider_locator(&mixed, &other_swarm, NOW + 1, &trust).is_err(), "a credential of another swarm");
        // A consume-only credential, or a revoked provider: refused.
        let consumer = sign_provider_locator(&swarm, vec![], NOW, NOW, life, provide_cred(&root, &provider, CAP_SERVE), &provider).unwrap();
        assert!(verify_provider_locator(&consumer, &swarm, NOW + 1, &trust).is_err());
        let revoked: BTreeSet<String> = [keypair_public_hex(&provider).unwrap()].into_iter().collect();
        assert!(matches!(verify_provider_locator(&l, &swarm, NOW + 1, &Trust { revoked: &revoked, keys: None }), Err(MembershipError::Revoked(_))));
        // Too many, or bad, addresses: refused.
        assert!(sign_provider_locator(&swarm, vec![circuit.clone(); MAX_LOCATOR_ADDRS + 1], NOW, NOW, life, cred.clone(), &provider).is_err());
        assert!(sign_provider_locator(&swarm, vec!["not an address".into()], NOW, NOW, life, cred.clone(), &provider).is_err());

        // Sealed with the swarm's keys: another secret can't open it; the bootstrap sees no models
        // and no addresses.
        let keys = swarm_keys(&generate_swarm_secret(), 1, &swarm);
        let blob = seal_blob(&keys, KIND_PROVIDER_LOCATOR, &provider.public().to_peer_id(), NOW, &serde_json::to_vec(&l).unwrap()).unwrap();
        assert!(open_blob(&swarm_keys(&generate_swarm_secret(), 1, &swarm), &blob).is_err());
        assert!(!serde_json::to_string(&blob).unwrap().contains("203.0.113.4"));
        let back: ProviderLocator = serde_json::from_slice(&open_blob(&keys, &blob).unwrap()).unwrap();
        assert_eq!(back, l);

        // The newest per provider wins, whatever order they come in.
        let newer = sign_provider_locator(&swarm, vec!["/ip4/198.51.100.7/udp/4001/quic-v1".into()], NOW + 5, NOW + 5, life, cred.clone(), &provider).unwrap();
        let other = sign_provider_locator(&swarm, vec![], NOW, NOW, life, cred.clone(), &thief).unwrap();
        for order in [vec![l.clone(), newer.clone(), other.clone()], vec![newer.clone(), other.clone(), l.clone()]] {
            let best = newest_provider_locators(order);
            assert_eq!(best.len(), 2);
            assert_eq!(best[&l.peer_id], newer);
            assert_eq!(best[&other.peer_id], other);
        }
        // A kind of its own.
        assert!(![KIND_ADVERT, KIND_REVOCATIONS, KIND_KEYSET, KIND_EPOCH, KIND_LOCATOR, KIND_LOCATOR_KEY, KIND_CATALOGUE, KIND_RECOVERY].contains(&KIND_PROVIDER_LOCATOR));
        assert!(KIND_PROVIDER_LOCATOR <= MAX_KIND && !RECOVERY_TAG_KINDS.contains(&KIND_PROVIDER_LOCATOR));
    }
}
