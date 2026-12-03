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

//! A swarm's issuing keys and its revocation list (credentials v2, tasks 1.2 and 1.5; 2 Dec 2026).
//!
//! **Key set.** The swarm's root (its group key) signs a [`KeySet`]: the issuing keys that may sign
//! credentials, each with a validity window, the keys revoked, the lowest credential schema the swarm
//! accepts (the compatibility switch: an organisation sets 3, a small swarm leaves 1), and optionally
//! a successor root. A credential signed by an issuing key verifies only against a key set listing
//! it (see [`crate::membership::verify_credential_with`]). Rotation: the current root signs a set
//! naming its successor; every later set is signed by the successor; the retired root is listed as
//! revoked, which also retires the credentials it signed itself. Nodes keep the chain ([`KeyChain`])
//! and use the newest set.
//!
//! **Revocation list.** The root or an issuing key signs a [`RevocationList`]: the revoked member
//! keys, with a version that only goes up. A node keeps the newest it has verified
//! ([`RevocationState`]) and refuses an older one (a replayed list can't let anyone back in);
//! credentials keep expiring, so a list a node never receives can't keep someone in for good.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use openhydra_protocol::crypto_agility::SigAlg;

use crate::membership::MembershipError;

const KEYSET_DOMAIN: &str = "openhydra-swarm-keyset-v1";
const REVOCATIONS_DOMAIN: &str = "openhydra-swarm-revocations-v1";
/// Issuing keys in one set at most.
pub const MAX_ISSUING_KEYS: usize = 64;
/// Revoked keys in one key set at most.
pub const MAX_REVOKED_KEYS: usize = 1024;
/// Key sets in a chain at most (every one, versions 1, 2, 3 ...: a member walks it a step at a
/// time). Past it, the swarm's key set can't change.
pub const MAX_CHAIN: usize = 64;
/// Key sets published to the bootstraps (fix plan C): the newest this many. A member further behind
/// gets the whole chain from the owner when it renews. Nodes keep up to [`MAX_CHAIN`] themselves.
pub const MAX_PUBLISHED_SETS: usize = 32;
/// Revoked members in one part of a list at most (a part fits a sealed blob, packed).
pub const MAX_REVOKED_MEMBERS: usize = 256;
/// Parts of one list at most (as many as a blob may have).
pub const MAX_LIST_PARTS: u16 = crate::swarm_blob::MAX_PARTS;

fn b64(data: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE.encode(data)
}
fn unb64(s: &str) -> Result<Vec<u8>, MembershipError> {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE.decode(s).map_err(|e| MembershipError::Crypto(format!("base64: {e}")))
}

fn ed_pk(hex_str: &str) -> Result<libp2p::identity::ed25519::PublicKey, MembershipError> {
    let bytes = hex::decode(hex_str).map_err(|e| MembershipError::Crypto(format!("bad key hex: {e}")))?;
    libp2p::identity::ed25519::PublicKey::try_from_bytes(&bytes).map_err(|e| MembershipError::Crypto(format!("bad ed25519 key: {e}")))
}

fn pub_hex(kp: &libp2p::identity::Keypair) -> Result<String, MembershipError> {
    crate::membership::keypair_public_hex(kp)
}

fn verify_sig(key_hex: &str, alg: u8, msg: &[u8], sig_b64: &str) -> Result<(), MembershipError> {
    let alg = SigAlg::from_u8(alg).map_err(|e| MembershipError::Crypto(e.to_string()))?;
    if alg != SigAlg::Ed25519 {
        return Err(MembershipError::Crypto(format!("unsupported signature algorithm: {alg:?}")));
    }
    if sig_b64.is_empty() {
        return Err(MembershipError::MissingSignature);
    }
    if ed_pk(key_hex)?.verify(msg, &unb64(sig_b64)?) {
        Ok(())
    } else {
        Err(MembershipError::BadSignature)
    }
}

/// A key as 64 lowercase hex characters (review 2 Dec: a key written in capitals compared unequal
/// to the same key in lowercase, so a revoked issuer listed in capitals kept signing).
fn hex_key(s: &str, what: &str) -> Result<(), MembershipError> {
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return Err(MembershipError::Malformed(format!("{what}: not a 64-hex key in lowercase")));
    }
    Ok(())
}

/// One issuing key: may sign credentials issued in `[not_before, not_after)` (ms).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IssuingKey {
    pub public_key: String,
    pub not_before: u64,
    pub not_after: u64,
    /// Retired (fix plan C): it signs nothing at or after this (unix ms; 0: not retired), and what it
    /// signed before stays valid to its own expiry. Revoking it (the set's `revoked_keys`) instead
    /// cuts off everything it signed.
    #[serde(default)]
    pub retired_at: u64,
    #[serde(default)]
    pub label: String,
}

/// A swarm's issuing keys, signed by its root.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeySet {
    pub swarm_public_key: String,
    /// Goes up with every new set.
    pub version: u64,
    pub issued_at: u64,
    /// The root that signed this set: the swarm key, or its successor after a rotation.
    pub root_key: String,
    #[serde(default)]
    pub keys: Vec<IssuingKey>,
    #[serde(default)]
    pub revoked_keys: Vec<String>,
    /// Credentials below this schema are refused in this swarm (1 = all).
    #[serde(default = "one")]
    pub min_credential_schema: u32,
    /// The root that signs the sets after this one (a rotation), or empty.
    #[serde(default)]
    pub successor_root: String,
    #[serde(default = "ed_alg")]
    pub sig_alg: u8,
    #[serde(default)]
    pub signature: String,
}

fn one() -> u32 {
    1
}
fn ed_alg() -> u8 {
    SigAlg::Ed25519.to_u8()
}

impl KeySet {
    pub fn new(swarm_public_key: &str, version: u64, issued_at: u64) -> KeySet {
        KeySet {
            swarm_public_key: swarm_public_key.to_ascii_lowercase(),
            version,
            issued_at,
            root_key: String::new(),
            keys: Vec::new(),
            revoked_keys: Vec::new(),
            min_credential_schema: 1,
            successor_root: String::new(),
            sig_alg: ed_alg(),
            signature: String::new(),
        }
    }
}

fn keyset_bytes(k: &KeySet) -> Vec<u8> {
    let mut s = format!(
        "{KEYSET_DOMAIN}\nsig_alg={}\nswarm_public_key={}\nversion={}\nissued_at={}\nroot_key={}\nmin_credential_schema={}\nsuccessor_root={}\nkeys={}",
        k.sig_alg, k.swarm_public_key, k.version, k.issued_at, k.root_key, k.min_credential_schema, k.successor_root, k.keys.len()
    );
    for key in &k.keys {
        s.push_str(&format!("\n{} {} {} {} {}", key.public_key, key.not_before, key.not_after, key.retired_at, key.label));
    }
    s.push_str(&format!("\nrevoked_keys={}", k.revoked_keys.len()));
    for r in &k.revoked_keys {
        s.push('\n');
        s.push_str(r);
    }
    s.into_bytes()
}

fn check_keyset(k: &KeySet) -> Result<(), MembershipError> {
    hex_key(&k.swarm_public_key, "swarm_public_key")?;
    if !k.root_key.is_empty() {
        hex_key(&k.root_key, "root_key")?;
    }
    if !k.successor_root.is_empty() {
        hex_key(&k.successor_root, "successor_root")?;
    }
    if k.keys.len() > MAX_ISSUING_KEYS || k.revoked_keys.len() > MAX_REVOKED_KEYS {
        return Err(MembershipError::Malformed("key set too large".into()));
    }
    for key in &k.keys {
        hex_key(&key.public_key, "issuing key")?;
        if key.label.contains('\n') || key.label.chars().count() > 128 {
            return Err(MembershipError::Malformed("issuing key label malformed".into()));
        }
        if key.not_after <= key.not_before {
            return Err(MembershipError::Malformed("issuing key window is empty".into()));
        }
    }
    for r in &k.revoked_keys {
        hex_key(r, "revoked key")?;
    }
    if !(1..=crate::membership::MEMBERSHIP_SCHEMA_VERSION).contains(&k.min_credential_schema) {
        return Err(MembershipError::Malformed(format!("min_credential_schema {} unsupported", k.min_credential_schema)));
    }
    Ok(())
}

/// Sign `set` with the current root `root` (the swarm key, or its successor after a rotation).
pub fn sign_keyset(mut set: KeySet, root: &libp2p::identity::Keypair) -> Result<KeySet, MembershipError> {
    set.swarm_public_key = set.swarm_public_key.to_ascii_lowercase();
    set.root_key = pub_hex(root)?;
    set.sig_alg = ed_alg();
    for k in &mut set.keys {
        k.public_key = k.public_key.to_ascii_lowercase();
    }
    for r in &mut set.revoked_keys {
        *r = r.to_ascii_lowercase();
    }
    check_keyset(&set)?;
    let sig = root.sign(&keyset_bytes(&set)).map_err(|e| MembershipError::Crypto(format!("sign: {e}")))?;
    set.signature = b64(&sig);
    Ok(set)
}

/// [`sign_keyset`] with the root's secret (hex), as the owner's record holds it.
pub fn sign_keyset_with_secret_hex(set: KeySet, root_secret_hex: &str) -> Result<KeySet, MembershipError> {
    let kp = crate::membership::keypair_from_secret_hex(root_secret_hex)?;
    sign_keyset(set, &kp)
}

/// What a verified chain of key sets says, as the newest set states it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeySetView {
    pub swarm_public_key: String,
    pub version: u64,
    /// The root that signs new sets now (after a rotation, the successor).
    pub current_root: String,
    pub keys: Vec<IssuingKey>,
    /// Keys that can't be trusted now: revoked for cause, and roots that handed over.
    pub revoked: BTreeSet<String>,
    /// Of those, the roots that handed over (not revoked for cause).
    pub handed_over: BTreeSet<String>,
    pub min_credential_schema: u32,
}

impl KeySetView {
    pub fn is_revoked(&self, key_hex: &str) -> bool {
        self.revoked.contains(&key_hex.to_ascii_lowercase())
    }

    /// Whether `key_hex` may sign at `at_ms` (a credential's issue time): the current root, or an
    /// issuing key in its window and not retired by then; never a revoked key.
    pub fn may_sign(&self, key_hex: &str, at_ms: u64) -> bool {
        let k = key_hex.to_ascii_lowercase();
        if self.is_revoked(&k) {
            return false;
        }
        k == self.current_root
            || self.keys.iter().any(|i| i.public_key == k && i.not_before <= at_ms && at_ms < i.not_after && (i.retired_at == 0 || at_ms < i.retired_at))
    }

    /// Whether what `key_hex` signed may still be trusted at `now_ms`: the current root, or an
    /// issuing key still in its window, retired or not (fix plan C: retiring stops new signing,
    /// it doesn't cut off what was signed); never a revoked key.
    pub fn trusted_now(&self, key_hex: &str, now_ms: u64) -> bool {
        let k = key_hex.to_ascii_lowercase();
        if self.is_revoked(&k) {
            return false;
        }
        k == self.current_root || self.keys.iter().any(|i| i.public_key == k && i.not_before <= now_ms && now_ms < i.not_after)
    }

    /// Whether `key_hex` could have signed a credential at `at_ms` as the swarm stood then (for a
    /// renewal, fix plan C): the original swarm key, a root that handed over, the current root, or
    /// an issuing key whose window covered that moment; never a key revoked for cause.
    pub fn could_have_signed(&self, key_hex: &str, at_ms: u64) -> bool {
        let k = key_hex.to_ascii_lowercase();
        if self.revoked.contains(&k) && !self.handed_over.contains(&k) {
            return false;
        }
        k == self.swarm_public_key
            || k == self.current_root
            || self.handed_over.contains(&k)
            || self.keys.iter().any(|i| i.public_key == k && i.not_before <= at_ms && at_ms < i.not_after && (i.retired_at == 0 || at_ms < i.retired_at))
    }

    /// The end of `key_hex`'s window, when it is an issuing key.
    pub fn window_end(&self, key_hex: &str) -> Option<u64> {
        let k = key_hex.to_ascii_lowercase();
        self.keys.iter().find(|i| i.public_key == k).map(|i| i.not_after)
    }
}

/// The key sets of one swarm, oldest first, each linked to the one before (same or successor root,
/// version going up). Only sets that verify are kept.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyChain {
    pub sets: Vec<KeySet>,
}

impl KeyChain {
    /// The root that must sign the next set.
    fn expected_root(&self, swarm: &str) -> String {
        match self.sets.last() {
            None => swarm.to_string(),
            Some(last) if !last.successor_root.is_empty() => last.successor_root.clone(),
            Some(last) => last.root_key.clone(),
        }
    }

    /// Add `set` if it is the next one (its version one past the newest held; the first is version
    /// 1) and signed by the root it must be: `Ok(true)` added, `Ok(false)` not newer (kept as is),
    /// `Err` refused. A version that jumps is refused (fix plan C, review N6: a holder of the root
    /// could sign a version near the maximum and win for good).
    pub fn add(&mut self, swarm_public_key: &str, set: &KeySet) -> Result<bool, MembershipError> {
        let swarm = swarm_public_key.to_ascii_lowercase();
        check_keyset(set)?;
        if set.swarm_public_key != swarm {
            return Err(MembershipError::Malformed("key set for another swarm".into()));
        }
        if self.sets.last().is_some_and(|l| set.version <= l.version) {
            return Ok(false);
        }
        let next = self.sets.last().map_or(1, |l| l.version + 1);
        if set.version != next {
            return Err(MembershipError::Malformed(format!("key set version {} where {next} comes next", set.version)));
        }
        let root = self.expected_root(&swarm);
        if set.root_key != root {
            return Err(MembershipError::UntrustedIssuer(set.root_key.clone()));
        }
        verify_sig(&set.root_key, set.sig_alg, &keyset_bytes(set), &set.signature)?;
        // Every set is kept: a member far behind walks the chain a version at a time.
        if self.sets.len() >= MAX_CHAIN {
            return Err(MembershipError::Malformed(format!("more than {MAX_CHAIN} key sets")));
        }
        self.sets.push(set.clone());
        Ok(true)
    }

    /// The newest `n` sets (at most), as a chain to publish: a member holding any set from just
    /// before the first of them walks up from there.
    pub fn newest(&self, n: usize) -> KeyChain {
        KeyChain { sets: self.sets[self.sets.len().saturating_sub(n)..].to_vec() }
    }

    /// Rebuild a chain from sets in any order (e.g. read from disk or a peer); those that don't
    /// link are left out.
    pub fn from_sets(swarm_public_key: &str, mut sets: Vec<KeySet>) -> KeyChain {
        sets.sort_by_key(|s| s.version);
        let mut chain = KeyChain::default();
        for s in &sets {
            let _ = chain.add(swarm_public_key, s);
        }
        chain
    }

    /// The newest set's view, or none (no set: the swarm key alone signs, every schema accepted).
    pub fn view(&self) -> Option<KeySetView> {
        let last = self.sets.last()?;
        let current_root = if last.successor_root.is_empty() { last.root_key.clone() } else { last.successor_root.clone() };
        let mut revoked: BTreeSet<String> = last.revoked_keys.iter().cloned().collect();
        // A root that handed over is retired whether or not a later set lists it (review 2 Dec):
        // otherwise it went on signing credentials and lists as the swarm key.
        let mut handed_over = BTreeSet::new();
        for s in &self.sets {
            if !s.successor_root.is_empty() && s.root_key != current_root {
                revoked.insert(s.root_key.clone());
                handed_over.insert(s.root_key.clone());
            }
        }
        Some(KeySetView {
            swarm_public_key: last.swarm_public_key.clone(),
            version: last.version,
            current_root,
            keys: last.keys.clone(),
            revoked,
            handed_over,
            min_credential_schema: last.min_credential_schema,
        })
    }
}

/// The swarm's current root by its hand-overs alone (`sets`: the key sets that hand over, in any
/// order): each signed by the root before it, starting from the swarm key. For a document that
/// carries only the hand-overs (an invite), not the whole chain.
pub fn root_from_handovers(swarm_public_key: &str, sets: &[KeySet]) -> Result<String, MembershipError> {
    let swarm = swarm_public_key.to_ascii_lowercase();
    let mut sets: Vec<&KeySet> = sets.iter().collect();
    sets.sort_by_key(|s| s.version);
    if sets.len() > MAX_CHAIN {
        return Err(MembershipError::Malformed("too many hand-overs".into()));
    }
    let mut root = swarm.clone();
    let mut last = 0u64;
    for s in sets {
        check_keyset(s)?;
        if s.swarm_public_key != swarm || s.successor_root.is_empty() || s.version <= last || s.root_key != root {
            return Err(MembershipError::UntrustedIssuer(s.root_key.clone()));
        }
        verify_sig(&s.root_key, s.sig_alg, &keyset_bytes(s), &s.signature)?;
        root = s.successor_root.to_ascii_lowercase();
        last = s.version;
    }
    Ok(root)
}

/// The swarm's revoked members, signed by the swarm's current root. A list longer than
/// [`MAX_REVOKED_MEMBERS`] goes in parts, each signed over its version, its place and the number of
/// parts (fix plan B, 2 Dec 2026): a part can't be moved to another version or place, and a missing
/// one shows; a member applies a version only once it has every part, and until then keeps refusing
/// what the version before revoked and what the parts it has revoke ([`RevocationState`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevocationList {
    pub swarm_public_key: String,
    /// Goes up with every new list; an older one is refused.
    pub version: u64,
    pub issued_at: u64,
    /// This part's place (from 0) and how many parts the version has.
    #[serde(default)]
    pub part: u16,
    #[serde(default = "one_part")]
    pub parts: u16,
    #[serde(default)]
    pub revoked_members: Vec<String>,
    pub signer_key: String,
    #[serde(default = "ed_alg")]
    pub sig_alg: u8,
    #[serde(default)]
    pub signature: String,
}

fn one_part() -> u16 {
    1
}

fn revocations_bytes(r: &RevocationList) -> Vec<u8> {
    let mut s = format!(
        "{REVOCATIONS_DOMAIN}\nsig_alg={}\nswarm_public_key={}\nversion={}\nissued_at={}\npart={}\nparts={}\nsigner_key={}\nrevoked_members={}",
        r.sig_alg, r.swarm_public_key, r.version, r.issued_at, r.part, r.parts, r.signer_key, r.revoked_members.len()
    );
    for m in &r.revoked_members {
        s.push('\n');
        s.push_str(m);
    }
    s.into_bytes()
}

/// Sign a one-part revocation list for `swarm_public_key` (the signer: the swarm's root). More
/// than [`MAX_REVOKED_MEMBERS`] keys: refused; use [`sign_revocation_parts`].
pub fn sign_revocation_list(
    swarm_public_key: &str,
    version: u64,
    issued_at: u64,
    revoked_members: impl IntoIterator<Item = String>,
    signer: &libp2p::identity::Keypair,
) -> Result<RevocationList, MembershipError> {
    let mut parts = sign_revocation_parts(swarm_public_key, version, issued_at, revoked_members, signer)?;
    if parts.len() != 1 {
        return Err(MembershipError::Malformed("revocation list too large for one part".into()));
    }
    Ok(parts.remove(0))
}

/// Sign a revocation list in as many parts as it needs ([`MAX_REVOKED_MEMBERS`] keys each, at most
/// [`MAX_LIST_PARTS`]), the keys in the order given (the owner gives the newest first, so part 0
/// holds the latest revocations: fix plan B), each once; an empty list is one empty part.
pub fn sign_revocation_parts(
    swarm_public_key: &str,
    version: u64,
    issued_at: u64,
    revoked_members: impl IntoIterator<Item = String>,
    signer: &libp2p::identity::Keypair,
) -> Result<Vec<RevocationList>, MembershipError> {
    let mut seen = BTreeSet::new();
    let members: Vec<String> = revoked_members.into_iter().map(|m| m.to_ascii_lowercase()).filter(|m| seen.insert(m.clone())).collect();
    let chunks: Vec<Vec<String>> = if members.is_empty() { vec![Vec::new()] } else { members.chunks(MAX_REVOKED_MEMBERS).map(<[String]>::to_vec).collect() };
    if chunks.len() > MAX_LIST_PARTS as usize {
        return Err(MembershipError::Malformed(format!("revocation list over {} keys", MAX_REVOKED_MEMBERS * MAX_LIST_PARTS as usize)));
    }
    let parts = chunks.len() as u16;
    let signer_key = pub_hex(signer)?;
    chunks
        .into_iter()
        .enumerate()
        .map(|(i, revoked_members)| {
            let mut list = RevocationList {
                swarm_public_key: swarm_public_key.to_ascii_lowercase(),
                version,
                issued_at,
                part: i as u16,
                parts,
                revoked_members,
                signer_key: signer_key.clone(),
                sig_alg: ed_alg(),
                signature: String::new(),
            };
            check_list(&list)?;
            let sig = signer.sign(&revocations_bytes(&list)).map_err(|e| MembershipError::Crypto(format!("sign: {e}")))?;
            list.signature = b64(&sig);
            Ok(list)
        })
        .collect()
}

fn check_list(r: &RevocationList) -> Result<(), MembershipError> {
    hex_key(&r.swarm_public_key, "swarm_public_key")?;
    hex_key(&r.signer_key, "signer_key")?;
    if r.revoked_members.len() > MAX_REVOKED_MEMBERS {
        return Err(MembershipError::Malformed("revocation list part too large".into()));
    }
    if r.parts == 0 || r.parts > MAX_LIST_PARTS || r.part >= r.parts {
        return Err(MembershipError::Malformed("revocation list part".into()));
    }
    for m in &r.revoked_members {
        hex_key(m, "revoked member")?;
    }
    Ok(())
}

/// [`sign_revocation_parts`] with the swarm's root secret (hex), as the owner's record holds it.
pub fn sign_revocation_parts_with_secret_hex(
    swarm_public_key: &str,
    version: u64,
    issued_at: u64,
    revoked_members: impl IntoIterator<Item = String>,
    root_secret_hex: &str,
) -> Result<Vec<RevocationList>, MembershipError> {
    let kp = crate::membership::keypair_from_secret_hex(root_secret_hex)?;
    sign_revocation_parts(swarm_public_key, version, issued_at, revoked_members, &kp)
}

/// Verify a revocation list for `swarm_public_key`: signed by the swarm key (unless a key set has
/// retired it) or by a key the key set lets sign at the list's issue time.
pub fn verify_revocation_list(
    list: &RevocationList,
    swarm_public_key: &str,
    keys: Option<&KeySetView>,
) -> Result<(), MembershipError> {
    check_list(list)?;
    let swarm = swarm_public_key.to_ascii_lowercase();
    if list.swarm_public_key != swarm {
        return Err(MembershipError::Malformed("revocation list for another swarm".into()));
    }
    let signer = list.signer_key.to_ascii_lowercase();
    // Only the swarm's current root signs revocation lists (review 2 Dec: an issuing key, even one
    // past its window with the list backdated into it, could sign the top version and lift every
    // revocation for good). Issuing keys sign credentials, not lists.
    let trusted = match keys {
        Some(k) => signer == k.current_root && !k.is_revoked(&signer),
        None => signer == swarm,
    };
    if !trusted {
        return Err(MembershipError::UntrustedIssuer(signer));
    }
    verify_sig(&signer, list.sig_alg, &revocations_bytes(list), &list.signature)
}

/// What a member enforces of a swarm's revocation lists (fix plan B, 2 Dec 2026):
/// - `parts`: every part of the newest complete version;
/// - `pending`: the parts of a newer version still arriving (all of one version);
/// - `floor`: the keys of lists dropped since because their signer can no longer sign (a root
///   rotated away): still refused until a complete list from the current root replaces them.
///
/// [`revoked`](Self::revoked) is all three together: while a newer version is incomplete (a part
/// withheld or not yet arrived), what the version before revoked stays revoked, and so does what the
/// arrived parts revoke.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevocationState {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<RevocationList>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending: Vec<RevocationList>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub floor: BTreeSet<String>,
}

impl RevocationState {
    /// Take part `list` if it verifies and is of a newer version than the one complete: `Ok(true)`
    /// when anything changed (a part kept, a version completed), `Ok(false)` when not (old, or
    /// held already).
    pub fn accept(&mut self, list: &RevocationList, swarm_public_key: &str, keys: Option<&KeySetView>) -> Result<bool, MembershipError> {
        verify_revocation_list(list, swarm_public_key, keys)?;
        self.revalidate(swarm_public_key, keys);
        if list.version <= self.version() {
            return Ok(false);
        }
        // The parts of one list: one signer (root), one version, one count, one signing (its issue
        // time). A part from another root, or from another signing of the same version (an owner
        // restored from a backup signing it again), never completes this one: no mixing across a
        // rotation or a re-signing. The signature binds swarm, version, place, count, issue time,
        // signer and keys, and only the current root's verify.
        match self.pending.first().map(|p| (p.signer_key.clone(), p.version, p.parts, p.issued_at)) {
            Some((_, v, _, _)) if list.version < v => return Ok(false),
            // The same version signed earlier than the one under way: the later signing wins.
            Some((k, v, n, at)) if list.version == v && list.parts == n && k.eq_ignore_ascii_case(&list.signer_key) && list.issued_at < at => {
                return Ok(false)
            }
            Some((k, v, n, at)) if list.version > v || list.parts != n || !k.eq_ignore_ascii_case(&list.signer_key) || list.issued_at != at => {
                // What the parts set aside revoke stays refused (the floor) until a list completes:
                // a newer list holds them too, unless they lapsed (the log only grows).
                for l in self.pending.drain(..) {
                    self.floor.extend(l.revoked_members);
                }
            }
            _ => {}
        }
        // A part already held (the same place twice) never stands in for a missing one.
        if self.pending.iter().any(|p| p.part == list.part) {
            return Ok(false);
        }
        self.pending.push(list.clone());
        if self.pending.len() == list.parts as usize {
            let mut parts = std::mem::take(&mut self.pending);
            parts.sort_by_key(|p| p.part);
            self.parts = parts;
            // A complete list from the current root takes the place of the dropped ones.
            self.floor.clear();
        }
        Ok(true)
    }

    /// Drop parts whose signer can no longer sign lists (a root retired or revoked since): a list
    /// from a key that can't be trusted any more mustn't keep blocking newer ones. Their keys stay
    /// refused (the floor) until a newer complete list arrives (review: a root rotation used to lift
    /// every revocation). Returns whether anything was dropped.
    pub fn revalidate(&mut self, swarm_public_key: &str, keys: Option<&KeySetView>) -> bool {
        let mut dropped = false;
        for held in [&mut self.parts, &mut self.pending] {
            if held.iter().any(|l| verify_revocation_list(l, swarm_public_key, keys).is_err()) {
                for l in held.drain(..) {
                    self.floor.extend(l.revoked_members);
                }
                dropped = true;
            }
        }
        dropped
    }

    /// The version complete here (0: none).
    pub fn version(&self) -> u64 {
        self.parts.first().map_or(0, |l| l.version)
    }

    /// Whether a version is complete here.
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty() && self.pending.is_empty() && self.floor.is_empty()
    }

    /// The revoked member keys (lowercase hex): the complete version's, the parts of a newer one
    /// so far, and the floor.
    pub fn revoked(&self) -> BTreeSet<String> {
        self.parts.iter().chain(self.pending.iter()).flat_map(|l| l.revoked_members.iter().cloned()).chain(self.floor.iter().cloned()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::membership::{
        sign_credential, sign_credential_as_issuer, verify_credential, verify_credential_with, MembershipCredential, Trust,
    };

    fn kp() -> libp2p::identity::Keypair {
        libp2p::identity::Keypair::generate_ed25519()
    }
    fn hexk(k: &libp2p::identity::Keypair) -> String {
        pub_hex(k).unwrap()
    }
    const T: u64 = 1_750_000_000_000;
    const DAY: u64 = 86_400_000;

    fn cred_v3(member: &libp2p::identity::Keypair) -> MembershipCredential {
        MembershipCredential::new_unsigned(hexk(member), "", "Acme", T, T + 30 * DAY).schema3()
    }

    #[test]
    fn an_issuing_key_signs_only_while_a_key_set_vouches_for_it() {
        let (root, issuer, member) = (kp(), kp(), kp());
        let swarm = hexk(&root);
        let cred = sign_credential_as_issuer(cred_v3(&member), &swarm, &issuer).unwrap();
        let none = BTreeSet::new();
        // No key set: an issuing key is nobody.
        assert!(matches!(verify_credential(&cred, T + DAY, &none), Err(MembershipError::UntrustedIssuer(_))));
        let mut set = KeySet::new(&swarm, 1, T);
        set.keys.push(IssuingKey { public_key: hexk(&issuer), not_before: T - DAY, not_after: T + 10 * DAY, retired_at: 0, label: "ops".into() });
        let mut chain = KeyChain::default();
        assert!(chain.add(&swarm, &sign_keyset(set.clone(), &root).unwrap()).unwrap());
        let view = chain.view().unwrap();
        let trust = Trust { revoked: &none, keys: Some(&view) };
        verify_credential_with(&cred, T + DAY, &trust).unwrap();
        // Past the key's window: refused, though the credential itself hasn't expired.
        assert!(matches!(verify_credential_with(&cred, T + 11 * DAY, &trust), Err(MembershipError::UntrustedIssuer(_))));
        // Revoked in a newer set: refused.
        let mut set2 = set.clone();
        set2.version = 2;
        set2.revoked_keys.push(hexk(&issuer));
        assert!(chain.add(&swarm, &sign_keyset(set2, &root).unwrap()).unwrap());
        let view = chain.view().unwrap();
        assert!(matches!(
            verify_credential_with(&cred, T + DAY, &Trust { revoked: &none, keys: Some(&view) }),
            Err(MembershipError::UntrustedIssuer(_))
        ));
        // A key set signed by someone else isn't taken.
        let mut forged = KeySet::new(&swarm, 3, T);
        forged.keys.push(IssuingKey { public_key: hexk(&issuer), not_before: 0, not_after: u64::MAX, retired_at: 0, label: String::new() });
        assert!(chain.add(&swarm, &sign_keyset(forged, &kp()).unwrap()).is_err());
        // An older set isn't taken over a newer one.
        assert!(!chain.add(&swarm, &sign_keyset(set, &root).unwrap()).unwrap());
    }

    #[test]
    fn a_rotated_root_hands_over_and_the_old_one_is_retired() {
        let (root, root2, member) = (kp(), kp(), kp());
        let swarm = hexk(&root);
        let none = BTreeSet::new();
        let old_cred = sign_credential(cred_v3(&member), &root).unwrap();
        let mut chain = KeyChain::default();
        let mut hand_over = KeySet::new(&swarm, 1, T);
        hand_over.successor_root = hexk(&root2);
        chain.add(&swarm, &sign_keyset(hand_over, &root).unwrap()).unwrap();
        // The next set must come from the successor.
        let mut by_old = KeySet::new(&swarm, 2, T);
        by_old.revoked_keys.push(swarm.clone());
        assert!(chain.add(&swarm, &sign_keyset(by_old.clone(), &root).unwrap()).is_err(), "the old root can't sign after handing over");
        chain.add(&swarm, &sign_keyset(by_old, &root2).unwrap()).unwrap();
        let view = chain.view().unwrap();
        assert_eq!(view.current_root, hexk(&root2));
        let trust = Trust { revoked: &none, keys: Some(&view) };
        // The old root is retired (even had the next set not listed it): what it signed is refused;
        // the new root signs as an issuer.
        assert!(view.is_revoked(&swarm));
        assert!(matches!(verify_credential_with(&old_cred, T + DAY, &trust), Err(MembershipError::UntrustedIssuer(_))));
        let new_cred = sign_credential_as_issuer(cred_v3(&member), &swarm, &root2).unwrap();
        verify_credential_with(&new_cred, T + DAY, &trust).unwrap();
        // A chain rebuilt from its sets in any order says the same.
        let rebuilt = KeyChain::from_sets(&swarm, chain.sets.iter().rev().cloned().collect());
        assert_eq!(rebuilt.view(), chain.view());
    }

    #[test]
    fn a_swarm_can_require_schema_3() {
        let (root, member) = (kp(), kp());
        let swarm = hexk(&root);
        let none = BTreeSet::new();
        let old = sign_credential(MembershipCredential::new_unsigned(hexk(&member), "", "Acme", T, T + DAY), &root).unwrap();
        let mut set = KeySet::new(&swarm, 1, T);
        set.min_credential_schema = 3;
        let mut chain = KeyChain::default();
        chain.add(&swarm, &sign_keyset(set, &root).unwrap()).unwrap();
        let view = chain.view().unwrap();
        let trust = Trust { revoked: &none, keys: Some(&view) };
        assert_eq!(
            verify_credential_with(&old, T + 1, &trust).unwrap_err(),
            MembershipError::SchemaTooOld { min: 3, found: 1 }
        );
        verify_credential_with(&sign_credential(cred_v3(&member), &root).unwrap(), T + 1, &trust).unwrap();
        // Without the switch, schema 1 still verifies (compatibility).
        verify_credential(&old, T + 1, &none).unwrap();
    }

    /// Fix plan B: a long list goes in parts; a member applies a version only once it has them all,
    /// and meanwhile keeps refusing the old version's keys and the parts' it has. A part can't be
    /// moved to another version or place.
    #[test]
    fn a_list_in_parts_applies_only_whole_and_fails_closed_meanwhile() {
        let (root, other) = (kp(), kp());
        let swarm = hexk(&root);
        let old: Vec<String> = (0..3).map(|_| hexk(&kp())).collect();
        let mut state = RevocationState::default();
        let v1 = sign_revocation_parts(&swarm, 1, T, old.clone(), &root).unwrap();
        assert_eq!(v1.len(), 1);
        assert!(state.accept(&v1[0], &swarm, None).unwrap());
        // v2: 600 keys, three parts, one of the old ones pruned.
        let mut keys: Vec<String> = (0..600).map(|i| format!("{:064x}", i + 1)).collect();
        keys.push(old[0].clone());
        let v2 = sign_revocation_parts(&swarm, 2, T + 1, keys.clone(), &root).unwrap();
        assert_eq!(v2.len(), 3);
        assert!(v2.iter().all(|p| p.parts == 3));
        // Part 0 and 2 arrive; 1 is withheld: v1 still applies, plus what 0 and 2 revoke.
        assert!(state.accept(&v2[0], &swarm, None).unwrap());
        assert!(state.accept(&v2[2], &swarm, None).unwrap());
        assert_eq!(state.version(), 1);
        let r = state.revoked();
        assert!(old.iter().all(|k| r.contains(k)), "the old version's keys stay refused");
        assert!(v2[0].revoked_members.iter().all(|k| r.contains(k)));
        // A part moved to another place, or to another version: its signature fails.
        let mut moved = v2[0].clone();
        moved.part = 1;
        assert!(state.accept(&moved, &swarm, None).is_err());
        let mut rever = v2[1].clone();
        rever.version = 3;
        assert!(state.accept(&rever, &swarm, None).is_err());
        // The last part arrives: v2 applies whole (the pruned old keys go).
        assert!(state.accept(&v2[1], &swarm, None).unwrap());
        assert_eq!(state.version(), 2);
        assert_eq!(state.revoked().len(), keys.len());
        assert!(!state.revoked().contains(&old[1]));
        assert!(!state.accept(&v2[1], &swarm, None).unwrap(), "held already");
        // A stranger's parts: refused.
        assert!(state.accept(&sign_revocation_parts(&swarm, 9, T, keys, &other).unwrap()[0], &swarm, None).is_err());
    }

    /// Sam, 2 Dec 2026 (parts signed one by one, no manifest): each part's signature covers the
    /// swarm, version, part index, part count and keys, so changing any of them is refused; and the
    /// receiver never completes a list from a missing or duplicate index, from parts of two versions
    /// or two signings, or from another swarm's parts. Meanwhile it keeps refusing what it refused.
    #[test]
    fn every_tampered_or_mixed_part_is_refused() {
        let (root, other_root) = (kp(), kp());
        let swarm = hexk(&root);
        let other_swarm = hexk(&other_root);
        let keys: Vec<String> = (0..600).map(|i| format!("{:064x}", i + 1)).collect();
        let v1 = sign_revocation_parts(&swarm, 1, T, keys[..10].to_vec(), &root).unwrap();
        let v2 = sign_revocation_parts(&swarm, 2, T + 1, keys.clone(), &root).unwrap();
        assert_eq!(v2.len(), 3);
        let mut base = RevocationState::default();
        base.accept(&v1[0], &swarm, None).unwrap();

        // Every signed field changed on a part: refused, and nothing taken.
        let outsider = format!("{:064x}", 9_999_999);
        let tampers: Vec<(&str, Box<dyn Fn(&mut RevocationList)>)> = vec![
            ("swarm", Box::new(|p| p.swarm_public_key = other_swarm.clone())),
            ("version", Box::new(|p| p.version += 1)),
            ("part index", Box::new(|p| p.part = 0)),
            ("part count", Box::new(|p| p.parts = 4)),
            ("a key swapped", Box::new(|p| p.revoked_members[0] = outsider.clone())),
            ("a key dropped", Box::new(|p| {
                p.revoked_members.pop();
            })),
            ("a key added", Box::new(|p| p.revoked_members.push(outsider.clone()))),
            ("issue time", Box::new(|p| p.issued_at += 1)),
        ];
        for (what, tamper) in &tampers {
            let mut p = v2[1].clone();
            tamper(&mut p);
            assert!(verify_revocation_list(&p, &swarm, None).is_err(), "{what} changed: refused");
            let mut s = base.clone();
            assert!(s.accept(&p, &swarm, None).is_err(), "{what}");
            assert_eq!(s, base, "{what}: nothing taken");
        }

        // Another swarm's parts: refused, whoever signed them for it.
        for wrong in [
            sign_revocation_parts(&other_swarm, 2, T + 1, keys.clone(), &other_root).unwrap(),
            sign_revocation_parts(&other_swarm, 2, T + 1, keys.clone(), &root).unwrap(),
        ] {
            let mut s = base.clone();
            assert!(s.accept(&wrong[0], &swarm, None).is_err());
            assert_eq!(s, base);
        }

        // A missing index: the version never completes; v1 still applies, plus the parts held.
        let mut s = base.clone();
        s.accept(&v2[0], &swarm, None).unwrap();
        s.accept(&v2[2], &swarm, None).unwrap();
        assert_eq!(s.version(), 1);
        assert!(v1[0].revoked_members.iter().chain(&v2[0].revoked_members).chain(&v2[2].revoked_members).all(|k| s.revoked().contains(k)));

        // A duplicate index never stands in for the missing one.
        assert!(!s.accept(&v2[0], &swarm, None).unwrap());
        assert!(!s.accept(&v2[2], &swarm, None).unwrap());
        assert_eq!((s.version(), s.pending.len()), (1, 2));

        // Mixed versions: a newer version's part sets the older parts aside (their keys stay
        // refused); an older part arriving after it is ignored; the two never complete each other.
        let v3 = sign_revocation_parts(&swarm, 3, T + 2, keys.clone(), &root).unwrap();
        let mut m = s.clone();
        assert!(m.accept(&v3[1], &swarm, None).unwrap());
        assert!(m.pending.iter().all(|p| p.version == 3));
        assert!(!m.accept(&v2[1], &swarm, None).unwrap(), "an older version's part is ignored");
        assert_eq!(m.version(), 1);
        assert!(v2[0].revoked_members.iter().all(|k| m.revoked().contains(k)), "set-aside parts' keys stay refused");
        m.accept(&v3[0], &swarm, None).unwrap();
        m.accept(&v3[2], &swarm, None).unwrap();
        assert_eq!(m.version(), 3);
        assert!(m.parts.iter().all(|p| p.version == 3) && m.floor.is_empty());

        // Two signings of one version (an owner restored from a backup signs it again): the later
        // signing wins, and their parts never complete each other.
        let keys2: Vec<String> = (0..600).map(|i| format!("{:064x}", i + 5_000)).collect();
        let v2b = sign_revocation_parts(&swarm, 2, T + 9, keys2.clone(), &root).unwrap();
        let mut r = s.clone();
        assert!(r.accept(&v2b[1], &swarm, None).unwrap());
        assert_eq!((r.version(), r.pending.len()), (1, 1), "v2's parts 0 and 2 don't complete v2b");
        assert!(!r.accept(&v2[1], &swarm, None).unwrap(), "the earlier signing's part is ignored");
        r.accept(&v2b[0], &swarm, None).unwrap();
        r.accept(&v2b[2], &swarm, None).unwrap();
        assert_eq!(r.version(), 2);
        assert_eq!(r.revoked(), keys2.iter().cloned().collect::<BTreeSet<_>>(), "exactly the later signing's keys");
    }

    /// Fix plan C (Sam, 2 Dec 2026): the bootstraps get the newest 32 key sets, not the whole chain
    /// a node keeps; a member a few versions behind walks up from them, one further behind doesn't
    /// (it renews with the owner, whose reply carries the whole chain).
    #[test]
    fn the_newest_32_key_sets_are_published_and_walked() {
        let root = kp();
        let swarm = hexk(&root);
        let mut chain = KeyChain::default();
        for v in 1..=40u64 {
            let mut set = KeySet::new(&swarm, v, T + v);
            set.keys.push(IssuingKey { public_key: hexk(&kp()), not_before: T, not_after: T + 1_000_000, retired_at: 0, label: String::new() });
            chain.add(&swarm, &sign_keyset(set, &root).unwrap()).unwrap();
        }
        let published = chain.newest(MAX_PUBLISHED_SETS);
        assert_eq!(published.sets.len(), 32);
        assert_eq!((published.sets[0].version, published.sets[31].version), (9, 40));
        assert_eq!(KeyChain::default().newest(MAX_PUBLISHED_SETS).sets.len(), 0);
        // A member at version 20 catches up to 40.
        let mut near = KeyChain::from_sets(&swarm, chain.sets[..20].to_vec());
        for s in &published.sets {
            near.add(&swarm, s).ok();
        }
        assert_eq!(near.sets.last().unwrap().version, 40);
        // A member at version 5 can't link to version 9.
        let mut far = KeyChain::from_sets(&swarm, chain.sets[..5].to_vec());
        for s in &published.sets {
            let _ = far.add(&swarm, s);
        }
        assert_eq!(far.sets.last().unwrap().version, 5);
    }

    /// Parts of the same version from the old root and the new root never complete one list: the
    /// old root's are dropped (their keys kept refused) once the hand-over is known, and the new
    /// root's start a list of their own.
    #[test]
    fn parts_from_two_roots_never_mix_across_a_rotation() {
        let (root, root2) = (kp(), kp());
        let swarm = hexk(&root);
        let keys: Vec<String> = (0..600).map(|i| format!("{:064x}", i + 1)).collect();
        let mut state = RevocationState::default();
        let old = sign_revocation_parts(&swarm, 5, T, keys.clone(), &root).unwrap();
        assert!(state.accept(&old[0], &swarm, None).unwrap());
        let mut chain = KeyChain::default();
        let mut hand_over = KeySet::new(&swarm, 1, T);
        hand_over.successor_root = hexk(&root2);
        chain.add(&swarm, &sign_keyset(hand_over, &root).unwrap()).unwrap();
        let view = chain.view().unwrap();
        // The old root's other parts are refused now.
        assert!(state.accept(&old[1], &swarm, Some(&view)).is_err());
        let new = sign_revocation_parts(&swarm, 5, T + 1, keys.clone(), &root2).unwrap();
        assert!(state.accept(&new[1], &swarm, Some(&view)).unwrap());
        assert!(state.accept(&new[2], &swarm, Some(&view)).unwrap());
        assert_eq!(state.version(), 0, "the old root's part 0 doesn't complete the new root's list");
        assert!(state.pending.iter().all(|p| p.signer_key == hexk(&root2)));
        assert!(old[0].revoked_members.iter().all(|k| state.revoked().contains(k)), "its keys stay refused meanwhile");
        assert!(state.accept(&new[0], &swarm, Some(&view)).unwrap());
        assert_eq!(state.version(), 5);
        assert!(state.parts.iter().all(|p| p.signer_key == hexk(&root2)));
        // Even without the hand-over known (a held view that still trusts the old root), a part
        // signed by another key with the same version starts over instead of joining.
        let mut s = RevocationState::default();
        s.accept(&old[0], &swarm, None).unwrap();
        let mut forged = new[1].clone();
        forged.signer_key = hexk(&root);
        assert!(s.accept(&forged, &swarm, None).is_err(), "a part's signer is bound by its signature");
    }

    /// Review: a root rotation dropped the held list, lifting every revocation. Now its keys stay
    /// refused (the floor) until a complete list from the new root arrives.
    #[test]
    fn a_root_rotation_keeps_the_dropped_lists_keys_refused() {
        let (root, root2, member) = (kp(), kp(), kp());
        let swarm = hexk(&root);
        let mut state = RevocationState::default();
        assert!(state.accept(&sign_revocation_list(&swarm, 5, T, [hexk(&member)], &root).unwrap(), &swarm, None).unwrap());
        let mut chain = KeyChain::default();
        let mut hand_over = KeySet::new(&swarm, 1, T);
        hand_over.successor_root = hexk(&root2);
        chain.add(&swarm, &sign_keyset(hand_over, &root).unwrap()).unwrap();
        let view = chain.view().unwrap();
        assert!(state.revalidate(&swarm, Some(&view)));
        assert_eq!(state.version(), 0);
        assert!(state.revoked().contains(&hexk(&member)), "still refused");
        // The new root's list (version 1, still holding the key) replaces the floor.
        assert!(state.accept(&sign_revocation_list(&swarm, 1, T + 1, [hexk(&member)], &root2).unwrap(), &swarm, Some(&view)).unwrap());
        assert!(state.floor.is_empty() && state.revoked().contains(&hexk(&member)));
    }

    /// Fix plan C (N5): retiring an issuing key stops it signing; what it signed before runs to its
    /// own expiry. Revoking it cuts that off. A credential checked "as issued" (a renewal) still
    /// verifies after retirement and after the key's window ends, but not after revocation.
    #[test]
    fn retiring_an_issuer_stops_new_signing_without_cutting_off_the_old() {
        use crate::membership::verify_credential_as_issued;
        let (root, issuer, member) = (kp(), kp(), kp());
        let swarm = hexk(&root);
        let none = BTreeSet::new();
        let before = sign_credential_as_issuer(cred_v3(&member), &swarm, &issuer).unwrap();
        let mut late = cred_v3(&member);
        late.issued_at = T + 2 * DAY;
        let late = sign_credential_as_issuer(late, &swarm, &issuer).unwrap();
        let key = |retired_at| IssuingKey { public_key: hexk(&issuer), not_before: T - DAY, not_after: T + 40 * DAY, retired_at, label: String::new() };
        let mut chain = KeyChain::default();
        let mut s1 = KeySet::new(&swarm, 1, T);
        s1.keys.push(key(0));
        chain.add(&swarm, &sign_keyset(s1, &root).unwrap()).unwrap();
        let mut s2 = KeySet::new(&swarm, 2, T + DAY);
        s2.keys.push(key(T + DAY));
        chain.add(&swarm, &sign_keyset(s2, &root).unwrap()).unwrap();
        let view = chain.view().unwrap();
        let trust = Trust { revoked: &none, keys: Some(&view) };
        verify_credential_with(&before, T + 3 * DAY, &trust).unwrap();
        assert!(verify_credential_with(&late, T + 3 * DAY, &trust).is_err(), "signed after retirement");
        verify_credential_as_issued(&before, Some(&view)).unwrap();
        // Revoked: everything it signed is cut off, renewals too.
        let mut s3 = KeySet::new(&swarm, 3, T + 2 * DAY);
        s3.keys.push(key(T + DAY));
        s3.revoked_keys.push(hexk(&issuer));
        chain.add(&swarm, &sign_keyset(s3, &root).unwrap()).unwrap();
        let view = chain.view().unwrap();
        assert!(verify_credential_with(&before, T + 3 * DAY, &Trust { revoked: &none, keys: Some(&view) }).is_err());
        assert!(verify_credential_as_issued(&before, Some(&view)).is_err());
    }

    /// Fix plan C (N6): a key set must be the next version, one up; a jump (a stolen root signing a
    /// version near the maximum) is refused. A credential signed by a root that handed over still
    /// verifies as issued (it can be renewed), while it no longer does as of now.
    #[test]
    fn key_set_versions_go_up_by_one_and_a_handed_over_roots_credentials_renew() {
        use crate::membership::verify_credential_as_issued;
        let (root, root2, member) = (kp(), kp(), kp());
        let swarm = hexk(&root);
        let mut chain = KeyChain::default();
        assert!(chain.add(&swarm, &sign_keyset(KeySet::new(&swarm, 5, T), &root).unwrap()).is_err(), "the first is version 1");
        chain.add(&swarm, &sign_keyset(KeySet::new(&swarm, 1, T), &root).unwrap()).unwrap();
        assert!(chain.add(&swarm, &sign_keyset(KeySet::new(&swarm, u64::MAX, T), &root).unwrap()).is_err());
        assert!(chain.add(&swarm, &sign_keyset(KeySet::new(&swarm, 3, T), &root).unwrap()).is_err());
        chain.add(&swarm, &sign_keyset(KeySet::new(&swarm, 2, T), &root).unwrap()).unwrap();
        assert_eq!(chain.sets.len(), 2, "every set kept");
        let old = sign_credential(cred_v3(&member), &root).unwrap();
        let mut hand = KeySet::new(&swarm, 3, T + 1);
        hand.successor_root = hexk(&root2);
        chain.add(&swarm, &sign_keyset(hand, &root).unwrap()).unwrap();
        let view = chain.view().unwrap();
        let none = BTreeSet::new();
        assert!(verify_credential_with(&old, T + DAY, &Trust { revoked: &none, keys: Some(&view) }).is_err());
        verify_credential_as_issued(&old, Some(&view)).unwrap();
        // A stranger's credential doesn't verify as issued either way.
        assert!(verify_credential_as_issued(&sign_credential_as_issuer(cred_v3(&member), &swarm, &kp()).unwrap(), Some(&view)).is_err());
    }

    #[test]
    fn a_revocation_list_only_moves_forward() {
        let (root, issuer, other, member) = (kp(), kp(), kp(), kp());
        let swarm = hexk(&root);
        let mut state = RevocationState::default();
        let v1 = sign_revocation_list(&swarm, 1, T, [hexk(&member)], &root).unwrap();
        assert!(state.accept(&v1, &swarm, None).unwrap());
        assert!(state.revoked().contains(&hexk(&member)));
        // v2 lifts it; then the replayed v1 is refused as old.
        let v2 = sign_revocation_list(&swarm, 2, T + 1, Vec::<String>::new(), &root).unwrap();
        assert!(state.accept(&v2, &swarm, None).unwrap());
        assert!(!state.accept(&v1, &swarm, None).unwrap());
        assert!(state.revoked().is_empty());
        // Tampered: refused.
        let mut t = sign_revocation_list(&swarm, 3, T, [hexk(&member)], &root).unwrap();
        t.revoked_members.clear();
        assert!(state.accept(&t, &swarm, None).is_err());
        // Signed by a stranger: refused. By an issuing key the key set lists: refused too (review
        // 2 Dec: only the root signs lists), and its top version can't block the root's lists.
        assert!(state.accept(&sign_revocation_list(&swarm, 4, T, [hexk(&member)], &other).unwrap(), &swarm, None).is_err());
        let mut set = KeySet::new(&swarm, 1, T);
        set.keys.push(IssuingKey { public_key: hexk(&issuer), not_before: T - 1, not_after: T + DAY, retired_at: 0, label: String::new() });
        let mut chain = KeyChain::default();
        chain.add(&swarm, &sign_keyset(set, &root).unwrap()).unwrap();
        let view = chain.view().unwrap();
        assert!(state.accept(&sign_revocation_list(&swarm, u64::MAX, T, Vec::<String>::new(), &issuer).unwrap(), &swarm, Some(&view)).is_err());
        assert!(state.accept(&sign_revocation_list(&swarm, 5, T, [hexk(&member)], &root).unwrap(), &swarm, Some(&view)).unwrap());
        // And it revokes in the credential check.
        let cred = sign_credential(cred_v3(&member), &root).unwrap();
        let revoked = state.revoked();
        assert!(matches!(
            verify_credential_with(&cred, T + 1, &Trust { revoked: &revoked, keys: Some(&view) }),
            Err(MembershipError::Revoked(_))
        ));
    }

    /// Review 2 Dec: a root that handed over is cut off even when no later set lists it as revoked:
    /// a credential the old root (the swarm key) signs after the hand-over is refused.
    #[test]
    fn a_handed_over_root_is_cut_off_though_no_set_lists_it() {
        let (root, root2, member) = (kp(), kp(), kp());
        let swarm = hexk(&root);
        let none = BTreeSet::new();
        let mut chain = KeyChain::default();
        let mut hand_over = KeySet::new(&swarm, 1, T);
        hand_over.successor_root = hexk(&root2);
        chain.add(&swarm, &sign_keyset(hand_over, &root).unwrap()).unwrap();
        let view = chain.view().unwrap();
        assert!(view.revoked.is_empty() || !chain.sets[0].revoked_keys.contains(&swarm), "the set itself lists nothing");
        let late = sign_credential(MembershipCredential::new_unsigned(hexk(&member), "", "Acme", T + DAY, T + 30 * DAY).schema3(), &root).unwrap();
        let trust = Trust { revoked: &none, keys: Some(&view) };
        assert!(matches!(verify_credential_with(&late, T + 2 * DAY, &trust), Err(MembershipError::UntrustedIssuer(_))));
        // The new root's is good.
        let good = sign_credential_as_issuer(cred_v3(&member), &swarm, &root2).unwrap();
        verify_credential_with(&good, T + DAY, &trust).unwrap();
    }

    /// Review 2 Dec: with a key set, only the current root signs revocation lists; an issuing key the
    /// set vouches for, or a stranger, doesn't.
    #[test]
    fn with_a_key_set_only_the_current_root_signs_lists() {
        let (root, issuer, stranger) = (kp(), kp(), kp());
        let swarm = hexk(&root);
        let mut set = KeySet::new(&swarm, 1, T);
        set.keys.push(IssuingKey { public_key: hexk(&issuer), not_before: 0, not_after: u64::MAX, retired_at: 0, label: String::new() });
        let mut chain = KeyChain::default();
        chain.add(&swarm, &sign_keyset(set, &root).unwrap()).unwrap();
        let view = chain.view().unwrap();
        let keys = [format!("{:064x}", 1)];
        verify_revocation_list(&sign_revocation_list(&swarm, 2, T, keys.clone(), &root).unwrap(), &swarm, Some(&view)).unwrap();
        for by in [&issuer, &stranger] {
            let list = sign_revocation_list(&swarm, 99, T, keys.clone(), by).unwrap();
            assert!(matches!(verify_revocation_list(&list, &swarm, Some(&view)), Err(MembershipError::UntrustedIssuer(_))));
        }
    }
}
