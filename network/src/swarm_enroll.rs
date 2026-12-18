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

//! Online enrollment and renewal for private swarms (2 Dec 2026): what replaces copying
//! `openhydra:enroll:` and `openhydra:cred:` strings back and forth.
//!
//! The owner shares an [`Invite`] (`openhydra:invite:`), signed by the swarm's key: which swarm, the
//! owner node's peer id and addresses, an optional one-time code, an expiry. The member's node dials
//! the owner and sends [`EnrollWire::Join`] with its signed enrollment requests (one per key: the
//! consumer's and the provider's, which differ on the desktop). The owner's node answers `Pending`
//! (the owner approves in the app) or, for a code the owner set to approve on its own, `Approved` with
//! the credentials. The member asks again ([`EnrollWire::Poll`]) until it has them. Before a credential
//! runs out the member asks for a new one ([`EnrollWire::Renew`]), proving it holds the key; the owner
//! renews a member that isn't revoked. Everything here is public data or bound to a member's key: a
//! credential handed to the wrong asker is of no use to it (its swarm secret is sealed to the member).
//!
//! It rides the registry protocol (`RegistryQuery.enroll`), which every node answers.

use serde::{Deserialize, Serialize};

use crate::membership::{EnrollmentRequest, MembershipCredential, MembershipError};

const INVITE_DOMAIN: &str = "openhydra-swarm-invite-v1";
const CODE_DOMAIN: &str = "openhydra-swarm-code-v1";
const DEVICE_DOMAIN: &str = "openhydra-swarm-device-v1";
const DIAL_DOMAIN: &str = "openhydra-swarm-dial-v1";
const INVITE_MAGNET_PREFIX: &str = "openhydra:invite:";
/// A dial proof's time may be this far from the owner's clock (fix plan G, D6: retries after an
/// outage are fine, each with a fresh proof).
pub const PROOF_WINDOW_MS: u64 = 300_000;
/// A device statement may be this far ahead of the owner's clock, or this far before its invite was
/// made.
pub const STATEMENT_SKEW_MS: u64 = 300_000;
/// Requests in one join at most (a consumer key and a provider key, a control key).
pub const MAX_JOIN_REQUESTS: usize = 3;
/// Addresses in an invite at most.
pub const MAX_INVITE_ADDRS: usize = 16;

fn b64(data: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE.encode(data)
}
fn unb64(s: &str) -> Result<Vec<u8>, MembershipError> {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE.decode(s).map_err(|e| MembershipError::Crypto(format!("base64: {e}")))
}

/// Where an owner node can be reached, for an invite or a locator (fix plan A): its external
/// addresses, its relay circuits, and the addresses it listens on that others can reach (LAN ones
/// only when `include_lan`, never loopback), each once, [`MAX_INVITE_ADDRS`] at most, circuits
/// first (they work from behind any NAT).
pub fn reach_addrs(external: &[String], relay_reservations: &[String], listen: &[String], include_lan: bool) -> Vec<String> {
    let mut out: Vec<String> = relay_reservations.iter().map(|r| if r.contains("p2p-circuit") { r.clone() } else { format!("{r}/p2p-circuit") }).collect();
    out.extend(external.iter().cloned());
    out.extend(listen.iter().filter(|a| a.parse::<libp2p::Multiaddr>().is_ok_and(|m| reachable_listen(&m, include_lan))).cloned());
    let mut seen = std::collections::HashSet::new();
    out.retain(|a| a.parse::<libp2p::Multiaddr>().is_ok() && seen.insert(a.clone()));
    out.truncate(MAX_INVITE_ADDRS);
    out
}

fn reachable_listen(m: &libp2p::Multiaddr, include_lan: bool) -> bool {
    use libp2p::multiaddr::Protocol;
    match m.iter().next() {
        Some(Protocol::Ip4(ip)) => !ip.is_loopback() && !ip.is_unspecified() && !ip.is_link_local() && (include_lan || !ip.is_private()),
        Some(Protocol::Ip6(ip)) => {
            let seg = ip.segments()[0];
            let ula = (seg & 0xfe00) == 0xfc00;
            let link = (seg & 0xffc0) == 0xfe80;
            !ip.is_loopback() && !ip.is_unspecified() && !link && (include_lan || !ula)
        }
        _ => false,
    }
}

/// An invitation to join a swarm online, signed by the swarm's key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Invite {
    pub swarm_public_key: String,
    #[serde(default)]
    pub swarm_label: String,
    /// The owner node to send the request to, and where it listens (relay circuits included).
    pub owner_peer_id: String,
    #[serde(default)]
    pub owner_addrs: Vec<String>,
    /// A one-time code (hex), or empty: the owner approves every request by hand.
    #[serde(default)]
    pub code: String,
    pub expires_at: u64,
    /// After a root rotation (fix plan C): the current root that signs it, and the key sets that
    /// hand over to it from the swarm key. Empty: signed by the swarm key.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub signer_key: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub handovers: Vec<crate::keyset::KeySet>,
    /// Fix plan A: the swarm's locator key (hex): where the owner's nodes say they are now.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub locator_key: String,
    /// Fix plan A: the owner's other nodes, and where they listen.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodes: Vec<InviteNode>,
    /// Fix plan H (H8): the owner set this invite to let a device in without asking (signed, so the
    /// joining app can say so truthfully). False on every invite made before this was signed: they
    /// read as "the owner approves by hand". What happens is still the owner's own record's choice.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub auto_approve: bool,
    #[serde(default)]
    pub signature: String,
}

/// Another owner node an invite names (fix plan A).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InviteNode {
    pub peer_id: String,
    #[serde(default)]
    pub addrs: Vec<String>,
}

/// Other owner nodes an invite names at most.
pub const MAX_INVITE_NODES: usize = 3;

fn invite_bytes(i: &Invite) -> Vec<u8> {
    let mut s = format!(
        "{INVITE_DOMAIN}\nswarm_public_key={}\nswarm_label={}\nowner_peer_id={}\ncode={}\nexpires_at={}\naddrs={}",
        i.swarm_public_key,
        i.swarm_label,
        i.owner_peer_id,
        i.code,
        i.expires_at,
        i.owner_addrs.len()
    );
    if !i.signer_key.is_empty() {
        s = format!("{s}\nsigner_key={}", i.signer_key);
    }
    for a in &i.owner_addrs {
        s.push('\n');
        s.push_str(a);
    }
    // Fix plan A, only when present (an invite without them signs as before).
    if !i.locator_key.is_empty() {
        s = format!("{s}\nlocator_key={}", i.locator_key);
    }
    for n in &i.nodes {
        s = format!("{s}\nnode={} {}", n.peer_id, n.addrs.len());
        for a in &n.addrs {
            s.push('\n');
            s.push_str(a);
        }
    }
    // Fix plan H (H8), only when set: an invite the owner approves by hand signs as before (so
    // builds from before the flag still read it), one that approves by itself can't be passed off
    // as hand-approved or the other way round.
    if i.auto_approve {
        s.push_str("\nauto_approve=1");
    }
    s.into_bytes()
}

fn check_invite(i: &Invite) -> Result<(), MembershipError> {
    let bad = |what: &str| MembershipError::Malformed(format!("invite {what}"));
    if i.swarm_label.contains('\n') || i.swarm_label.chars().count() > 128 {
        return Err(bad("label"));
    }
    i.owner_peer_id.parse::<libp2p::PeerId>().map_err(|_| bad("owner peer id"))?;
    if i.owner_addrs.len() > MAX_INVITE_ADDRS || i.owner_addrs.iter().any(|a| a.contains('\n') || a.parse::<libp2p::Multiaddr>().is_err()) {
        return Err(bad("addresses"));
    }
    if i.code.len() > 64 || !i.code.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(bad("code"));
    }
    if !i.locator_key.is_empty() && (i.locator_key.len() != 64 || !i.locator_key.bytes().all(|b| b.is_ascii_hexdigit())) {
        return Err(bad("locator key"));
    }
    if i.nodes.len() > MAX_INVITE_NODES
        || i.nodes.iter().any(|n| {
            n.peer_id.parse::<libp2p::PeerId>().is_err() || n.addrs.len() > MAX_INVITE_ADDRS || n.addrs.iter().any(|a| a.contains('\n') || a.parse::<libp2p::Multiaddr>().is_err())
        })
    {
        return Err(bad("nodes"));
    }
    Ok(())
}

impl Invite {
    /// Sign with the swarm's group secret (hex, as the owner's record holds it).
    pub fn sign(mut self, group_secret_hex: &str) -> Result<Invite, MembershipError> {
        let kp = crate::membership::keypair_from_secret_hex(group_secret_hex)?;
        self.swarm_public_key = crate::membership::keypair_public_hex(&kp)?;
        check_invite(&self)?;
        self.signature = b64(&kp.sign(&invite_bytes(&self)).map_err(|e| MembershipError::Crypto(e.to_string()))?);
        Ok(self)
    }

    /// Sign as the swarm's current root after a rotation (`root_secret_hex`), with the hand-overs
    /// that lead to it from `swarm_public_key`.
    pub fn sign_by_root(mut self, swarm_public_key: &str, root_secret_hex: &str, handovers: Vec<crate::keyset::KeySet>) -> Result<Invite, MembershipError> {
        let kp = crate::membership::keypair_from_secret_hex(root_secret_hex)?;
        self.swarm_public_key = swarm_public_key.to_ascii_lowercase();
        self.signer_key = crate::membership::keypair_public_hex(&kp)?;
        self.handovers = handovers;
        check_invite(&self)?;
        self.signature = b64(&kp.sign(&invite_bytes(&self)).map_err(|e| MembershipError::Crypto(e.to_string()))?);
        Ok(self)
    }

    /// Signed by its swarm's current root as its hand-overs show (the swarm key when it has none),
    /// well formed, not expired at `now_ms`.
    pub fn verify(&self, now_ms: u64) -> Result<(), MembershipError> {
        check_invite(self)?;
        let root = crate::keyset::root_from_handovers(&self.swarm_public_key, &self.handovers)?;
        let signer = if self.signer_key.is_empty() { self.swarm_public_key.to_ascii_lowercase() } else { self.signer_key.to_ascii_lowercase() };
        if signer != root {
            return Err(MembershipError::UntrustedIssuer(signer));
        }
        let bytes = hex::decode(&signer).map_err(|e| MembershipError::Crypto(e.to_string()))?;
        let pk = libp2p::identity::ed25519::PublicKey::try_from_bytes(&bytes).map_err(|e| MembershipError::Crypto(e.to_string()))?;
        if !pk.verify(&invite_bytes(self), &unb64(&self.signature)?) {
            return Err(MembershipError::BadSignature);
        }
        if now_ms >= self.expires_at {
            return Err(MembershipError::Expired { expires_at: self.expires_at, now_ms });
        }
        Ok(())
    }

    pub fn to_magnet(&self) -> Result<String, MembershipError> {
        let mut buf = Vec::new();
        ciborium::into_writer(self, &mut buf).map_err(|e| MembershipError::Crypto(format!("cbor: {e}")))?;
        Ok(format!("{INVITE_MAGNET_PREFIX}{}", b64(&buf)))
    }

    pub fn from_magnet(s: &str) -> Result<Invite, MembershipError> {
        let b = s
            .trim()
            .strip_prefix(INVITE_MAGNET_PREFIX)
            .ok_or_else(|| MembershipError::Crypto("not an openhydra:invite: string".into()))?;
        if b.len() > 16 * 1024 {
            return Err(MembershipError::Malformed("invite too large".into()));
        }
        ciborium::from_reader(&unb64(b)?[..]).map_err(|e| MembershipError::Crypto(format!("cbor: {e}")))
    }
}

/// What a member's node sends the owner's.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum EnrollWire {
    /// Join with these signed requests, bound into one device by `statement` (which carries a hash
    /// of the invite's code, never the code), and `proof` that the sending key dialled this owner node
    /// now (fix plan G, D6). A join without them is refused.
    Join {
        requests: Vec<EnrollmentRequest>,
        /// What each request is for, by position: "consume", "provide", "both" or "control" (none
        /// given: "both" for one request).
        #[serde(default)]
        roles: Vec<String>,
        #[serde(default)]
        statement: Option<DeviceStatement>,
        #[serde(default)]
        proof: Option<DialProof>,
    },
    /// Are the credentials for these member keys ready?
    Poll { swarm_public_key: String, member_keys: Vec<String> },
    /// New credentials like these, for their holder. With the device's `statement`, a proof by any of
    /// its keys renews every credential of the device (each as its own member record grants); without
    /// one (a member approved by pasted request), one credential, proven by its own key.
    Renew {
        credentials: Vec<MembershipCredential>,
        #[serde(default)]
        statement: Option<DeviceStatement>,
        proof: DialProof,
    },
}

/// The hash of an invite's code a join carries in place of the code (bound to its swarm).
pub fn code_hash(swarm_public_key: &str, code: &str) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(format!("{CODE_DOMAIN}\n{}\n{}", swarm_public_key.to_ascii_lowercase(), code.to_ascii_lowercase()).as_bytes()))
}

const DEVICE_CODE_DOMAIN: &str = "openhydra-swarm-device-code-v1";

/// Fix plan H (H6): the short code both sides of a join read to each other: a hash of the device's
/// public keys (hex, any case, any order, each once), shown as
/// [`crate::membership::key_fingerprint`] shows a key ("ABCD 1234 …"). The owner computes it from
/// the device's statement, the joining device from its own keys: the same keys give the same code.
pub fn device_code(keys: &[String]) -> String {
    use sha2::{Digest, Sha256};
    let mut keys: Vec<String> = keys.iter().map(|k| k.trim().to_ascii_lowercase()).filter(|k| !k.is_empty()).collect();
    keys.sort();
    keys.dedup();
    let mut h = Sha256::new();
    h.update(DEVICE_CODE_DOMAIN.as_bytes());
    for k in &keys {
        h.update(b"\n");
        h.update(k.as_bytes());
    }
    let digest = h.finalize();
    let hex = hex::encode_upper(&digest[..8]);
    hex.as_bytes().chunks(4).map(|c| std::str::from_utf8(c).unwrap_or("")).collect::<Vec<_>>().join(" ")
}

// ── request and pass bundles (fix plan H, H3, Sam 8 Dec 2026) ──

const REQUEST_BUNDLE_PREFIX: &str = "openhydra:enroll-bundle:";
const PASS_BUNDLE_PREFIX: &str = "openhydra:credential-bundle:";
const OFFLINE_DOMAIN: &str = "openhydra-swarm-offline-request-v1";
/// The bundle format this build makes and reads; any other version is refused.
pub const BUNDLE_VERSION: u32 = 1;
/// A bundle string (either kind) at most, before decoding.
pub const MAX_BUNDLE_CHARS: usize = 64 * 1024;
/// The roles a bundle names, one key each: use the swarm, serve it, control rigs.
pub const BUNDLE_ROLES: [&str; 3] = ["consume", "provide", "control"];

/// What a bundled key may be granted at most, by the role it is labelled with (the joiner's own
/// claim: the owner's choice narrows it further): use → Serve, serve → Provide, control → Control.
pub fn role_cap(role: &str) -> u32 {
    match role {
        "consume" => crate::membership::CAP_SERVE,
        "provide" => crate::membership::CAP_PROVIDE,
        "control" => crate::membership::CAP_CONTROL,
        _ => 0,
    }
}

/// The code hash a device statement made for a request code (no invite) carries: a hash in its own
/// domain, so it can never equal an invite code's hash ([`code_hash`]): such a statement can't be
/// used to join with an invite, and an invite's statement isn't one for a request code.
pub fn offline_code_hash(swarm_public_key: &str) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(format!("{OFFLINE_DOMAIN}\n{}", swarm_public_key.to_ascii_lowercase()).as_bytes()))
}

/// One request of a bundle, with the role its maker says it is for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoleRequest {
    pub role: String,
    pub request: EnrollmentRequest,
}

/// Every request a member's app made for one join by request code, one per key, each signed by its
/// own key as a bare `openhydra:enroll:` code is; with the group's key named, a device statement
/// binding them (made for no invite: [`offline_code_hash`]), so the owner sees one device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestBundle {
    pub version: u32,
    pub requests: Vec<RoleRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statement: Option<DeviceStatement>,
}

fn bundle_err(what: impl Into<String>) -> MembershipError {
    MembershipError::Malformed(what.into())
}

fn decode_bundle<T: serde::de::DeserializeOwned>(s: &str, prefix: &str, what: &str) -> Result<T, MembershipError> {
    let b = s.trim().strip_prefix(prefix).ok_or_else(|| bundle_err(format!("not an {prefix} string")))?;
    if b.len() > MAX_BUNDLE_CHARS {
        return Err(bundle_err(format!("{what} too large")));
    }
    // The version first, so a newer format is refused by name, not as unreadable.
    let v: ciborium::Value = ciborium::from_reader(&unb64(b)?[..]).map_err(|e| MembershipError::Crypto(format!("cbor: {e}")))?;
    let version = v.as_map().and_then(|m| m.iter().find(|(k, _)| k.as_text() == Some("version"))).and_then(|(_, v)| v.as_integer()).and_then(|i| u32::try_from(i).ok());
    match version {
        Some(BUNDLE_VERSION) => v.deserialized().map_err(|e| MembershipError::Crypto(format!("cbor: {e}"))),
        Some(n) => Err(bundle_err(format!("this {what} was made by a newer OpenHydra (version {n}); update OpenHydra to read it"))),
        None => Err(bundle_err(format!("this {what} has no version"))),
    }
}

fn encode_bundle<T: Serialize>(v: &T, prefix: &str) -> Result<String, MembershipError> {
    let mut buf = Vec::new();
    ciborium::into_writer(v, &mut buf).map_err(|e| MembershipError::Crypto(format!("cbor: {e}")))?;
    Ok(format!("{prefix}{}", b64(&buf)))
}

/// One to three entries, each role once and known, each key once.
fn check_roles<'a>(entries: impl Iterator<Item = (&'a str, &'a str)>, what: &str) -> Result<(), MembershipError> {
    let (mut roles, mut keys, mut n) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new(), 0);
    for (role, key) in entries {
        n += 1;
        if !BUNDLE_ROLES.contains(&role) {
            return Err(bundle_err(format!("{what}: unknown role {role:?}")));
        }
        if !roles.insert(role.to_string()) {
            return Err(bundle_err(format!("{what}: the role {role} twice")));
        }
        if !keys.insert(key.to_ascii_lowercase()) {
            return Err(bundle_err(format!("{what}: the same key twice")));
        }
    }
    if n == 0 || n > MAX_JOIN_REQUESTS {
        return Err(bundle_err(format!("{what}: one to three entries")));
    }
    Ok(())
}

/// Review 8 Dec (#13): the refusal for a group key that isn't one (shown under the field).
pub const BAD_GROUP_KEY: &str = "that isn't a group key: it is 64 letters and digits (0–9, a–f)";

/// A group key a member names in a request code: "" (none named) or 64 hex characters (lower-cased).
pub fn check_group_hint(hint: &str) -> Result<String, MembershipError> {
    let h = hint.trim();
    if h.is_empty() {
        return Ok(String::new());
    }
    if h.len() != 64 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(MembershipError::Malformed(BAD_GROUP_KEY.into()));
    }
    Ok(h.to_ascii_lowercase())
}

impl RequestBundle {
    /// Requests from `keys` (role, keypair), each signed by its key, for the swarm `swarm_hint` ("" if
    /// not named) at `now_ms`; with a statement binding them when the swarm is named.
    pub fn make(swarm_hint: &str, label: &str, now_ms: u64, keys: &[(&str, &libp2p::identity::Keypair, String)]) -> Result<RequestBundle, MembershipError> {
        let swarm_hint = &check_group_hint(swarm_hint)?;
        let mut requests = Vec::new();
        for (role, kp, openhydra_peer_id) in keys {
            let req = EnrollmentRequest::new_unsigned(openhydra_peer_id.clone(), swarm_hint.to_ascii_lowercase(), label, now_ms);
            requests.push(RoleRequest { role: role.to_string(), request: crate::membership::sign_enrollment_request(req, kp)? });
        }
        let swarm = swarm_hint.trim().to_ascii_lowercase();
        let statement = if swarm.is_empty() {
            None
        } else {
            let kps: Vec<(&str, &libp2p::identity::Keypair)> = keys.iter().map(|(r, k, _)| (*r, *k)).collect();
            Some(DeviceStatement::sign_with_roles(&swarm, &offline_code_hash(&swarm), now_ms, &kps)?)
        };
        let b = RequestBundle { version: BUNDLE_VERSION, requests, statement };
        b.check()?;
        Ok(b)
    }

    /// Well formed: the version, one to three requests, each role once and known, each key once,
    /// every request signed by its key, all for the same swarm and label; a statement, when present,
    /// signed by every key it names, made for no invite, for that swarm, naming exactly the
    /// requests' keys.
    pub fn check(&self) -> Result<(), MembershipError> {
        if self.version != BUNDLE_VERSION {
            return Err(bundle_err(format!("request bundle version {} isn't one this OpenHydra reads", self.version)));
        }
        check_roles(self.requests.iter().map(|r| (r.role.as_str(), r.request.member_public_key.as_str())), "request bundle")?;
        let first = &self.requests[0].request;
        for r in &self.requests {
            if !r.request.swarm_public_key.eq_ignore_ascii_case(&first.swarm_public_key) {
                return Err(bundle_err("request bundle: requests for different groups"));
            }
            if r.request.label != first.label {
                return Err(bundle_err("request bundle: requests with different names"));
            }
            crate::membership::verify_enrollment_request(&r.request)?;
        }
        // Review 8 Dec (#1): a code naming its group binds its keys, so none can be swapped for
        // another's in transit with the statement dropped.
        if !first.swarm_public_key.is_empty() && self.statement.is_none() {
            return Err(bundle_err("request bundle: a request code that names its group must bind its keys together; ask them to make a new one"));
        }
        if let Some(st) = &self.statement {
            st.verify()?;
            let swarm = first.swarm_public_key.to_ascii_lowercase();
            if swarm.is_empty() || st.swarm_public_key != swarm || st.code_hash != offline_code_hash(&swarm) {
                return Err(bundle_err("request bundle: its device statement isn't for this group's request code"));
            }
            let mut keys: Vec<String> = self.requests.iter().map(|r| r.request.member_public_key.to_ascii_lowercase()).collect();
            keys.sort();
            if keys != st.keys {
                return Err(bundle_err("request bundle: its device statement names other keys"));
            }
            // Review 8 Dec (#5): each request's role is the one its key signed.
            let signed_role = |k: &str| st.keys.iter().position(|x| x.eq_ignore_ascii_case(k)).and_then(|i| st.roles.get(i));
            if self.requests.iter().any(|r| signed_role(&r.request.member_public_key) != Some(&r.role)) {
                return Err(bundle_err("request bundle: a role isn't the one its key signed"));
            }
        }
        Ok(())
    }

    /// Review 8 Dec (#1): the code both sides read out: [`device_code`] of every key in the bundle,
    /// with or without a statement, so a key swapped in transit changes it. Third review (L3):
    /// without a statement (roles unsigned), each key's role goes in too, so a relabel changes it;
    /// with one (roles signed in it), the code is the keys' alone, as an invite join's is.
    pub fn code(&self) -> String {
        if self.statement.is_some() {
            device_code(&self.requests.iter().map(|r| r.request.member_public_key.clone()).collect::<Vec<_>>())
        } else {
            device_code(&self.requests.iter().map(|r| format!("{}={}", r.role, r.request.member_public_key.to_ascii_lowercase())).collect::<Vec<_>>())
        }
    }

    pub fn to_magnet(&self) -> Result<String, MembershipError> {
        encode_bundle(self, REQUEST_BUNDLE_PREFIX)
    }

    /// Read and [`check`](Self::check) one.
    pub fn from_magnet(s: &str) -> Result<RequestBundle, MembershipError> {
        let b: RequestBundle = decode_bundle(s, REQUEST_BUNDLE_PREFIX, "request code")?;
        b.check()?;
        Ok(b)
    }

    pub fn is_bundle(s: &str) -> bool {
        s.trim().starts_with(REQUEST_BUNDLE_PREFIX)
    }
}

/// One pass of a bundle, with the role it is for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RolePass {
    pub role: String,
    pub credential: MembershipCredential,
}

/// Every pass an owner issued for one bundled request, and the swarm's key sets (a credential an
/// issuing key signed verifies only with them). Each pass is checked on its own when accepted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassBundle {
    pub version: u32,
    pub passes: Vec<RolePass>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keysets: Vec<crate::keyset::KeySet>,
}

impl PassBundle {
    /// The version, one to three passes, each role once and known, each key once, one swarm.
    pub fn check(&self) -> Result<(), MembershipError> {
        if self.version != BUNDLE_VERSION {
            return Err(bundle_err(format!("pass bundle version {} isn't one this OpenHydra reads", self.version)));
        }
        check_roles(self.passes.iter().map(|p| (p.role.as_str(), p.credential.member_public_key.as_str())), "pass bundle")?;
        let swarm = &self.passes[0].credential.swarm_public_key;
        if self.passes.iter().any(|p| !p.credential.swarm_public_key.eq_ignore_ascii_case(swarm)) {
            return Err(bundle_err("pass bundle: passes for different groups"));
        }
        Ok(())
    }

    pub fn to_magnet(&self) -> Result<String, MembershipError> {
        self.check()?;
        encode_bundle(self, PASS_BUNDLE_PREFIX)
    }

    /// Encoded without the writer's own check, for tests that need a malformed bundle to show that
    /// every reader refuses it. Readers always check.
    #[doc(hidden)]
    pub fn to_magnet_unchecked(&self) -> Result<String, MembershipError> {
        encode_bundle(self, PASS_BUNDLE_PREFIX)
    }

    pub fn from_magnet(s: &str) -> Result<PassBundle, MembershipError> {
        let b: PassBundle = decode_bundle(s, PASS_BUNDLE_PREFIX, "pass")?;
        b.check()?;
        Ok(b)
    }

    pub fn is_bundle(s: &str) -> bool {
        s.trim().starts_with(PASS_BUNDLE_PREFIX)
    }

    /// Each pass as the single code it would be on its own (`openhydra:cred:` / `cred2:`).
    pub fn single_codes(&self) -> Result<Vec<(String, String)>, MembershipError> {
        self.passes
            .iter()
            .map(|p| crate::membership::CredentialBundle { credential: p.credential.clone(), keysets: self.keysets.clone() }.to_magnet().map(|m| (p.role.clone(), m)))
            .collect()
    }
}

/// One device's keys (consumer, provider, control: one to three), bound together once, at join
/// (fix plan G, D6): every key signs the swarm, all the keys, the invite code's hash and the time.
/// Not bound to an owner node: each dial carries a [`DialProof`] for the node it reaches. Its hash
/// identifies the device to the owner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceStatement {
    pub swarm_public_key: String,
    /// The device's member keys, lower case, sorted, each once.
    pub keys: Vec<String>,
    pub code_hash: String,
    pub issued_at: u64,
    /// Fix plan H (H3, review 8 Dec): for a request code's statement (no invite), each key's role,
    /// in the order of `keys` ("consume", "provide", "control"), signed with the rest, so a role
    /// relabelled in transit breaks it. Empty for an invite join's statement, whose signed bytes are
    /// then exactly as before. The device code doesn't depend on it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub roles: Vec<String>,
    /// Each key's signature over [`DeviceStatement::bytes`], in the order of `keys`.
    pub signatures: Vec<String>,
}

impl DeviceStatement {
    fn bytes(&self) -> Vec<u8> {
        let mut s = format!("{DEVICE_DOMAIN}\nswarm={}\ncode_hash={}\nissued_at={}\nkeys={}", self.swarm_public_key, self.code_hash, self.issued_at, self.keys.len());
        for k in &self.keys {
            s.push('\n');
            s.push_str(k);
        }
        // Only when present (a request code's statement): an invite join's signs as before.
        if !self.roles.is_empty() {
            s = format!("{s}\nroles={}", self.roles.join(" "));
        }
        s.into_bytes()
    }

    /// Signed by every one of `keypairs` (the device's keys, each once).
    pub fn sign(swarm_public_key: &str, code_hash: &str, issued_at: u64, keypairs: &[&libp2p::identity::Keypair]) -> Result<Self, MembershipError> {
        let with: Vec<(&str, &libp2p::identity::Keypair)> = keypairs.iter().map(|k| ("", *k)).collect();
        Self::sign_inner(swarm_public_key, code_hash, issued_at, &with, false)
    }

    /// [`sign`](Self::sign) with each key's role bound in (a request code's statement).
    pub fn sign_with_roles(swarm_public_key: &str, code_hash: &str, issued_at: u64, keypairs: &[(&str, &libp2p::identity::Keypair)]) -> Result<Self, MembershipError> {
        Self::sign_inner(swarm_public_key, code_hash, issued_at, keypairs, true)
    }

    fn sign_inner(swarm_public_key: &str, code_hash: &str, issued_at: u64, keypairs: &[(&str, &libp2p::identity::Keypair)], with_roles: bool) -> Result<Self, MembershipError> {
        let mut pairs: Vec<(String, &str, &libp2p::identity::Keypair)> =
            keypairs.iter().map(|(r, k)| crate::membership::keypair_public_hex(k).map(|pk| (pk, *r, *k))).collect::<Result<_, _>>()?;
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        pairs.dedup_by(|a, b| a.0 == b.0);
        let roles = if with_roles { pairs.iter().map(|p| p.1.to_string()).collect() } else { Vec::new() };
        Self::finish(swarm_public_key, code_hash, issued_at, pairs.into_iter().map(|p| (p.0, p.2)).collect(), roles)
    }

    fn finish(swarm_public_key: &str, code_hash: &str, issued_at: u64, pairs: Vec<(String, &libp2p::identity::Keypair)>, roles: Vec<String>) -> Result<Self, MembershipError> {
        let mut st = DeviceStatement {
            swarm_public_key: swarm_public_key.to_ascii_lowercase(),
            keys: pairs.iter().map(|p| p.0.clone()).collect(),
            code_hash: code_hash.to_ascii_lowercase(),
            issued_at,
            roles,
            signatures: Vec::new(),
        };
        st.check()?;
        let bytes = st.bytes();
        for (_, kp) in &pairs {
            st.signatures.push(b64(&kp.sign(&bytes).map_err(|e| MembershipError::Crypto(e.to_string()))?));
        }
        Ok(st)
    }

    fn check(&self) -> Result<(), MembershipError> {
        let bad = |what: &str| MembershipError::Malformed(format!("device statement {what}"));
        let hex64 = |k: &str| k.len() == 64 && k.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase());
        if !hex64(&self.swarm_public_key) || !hex64(&self.code_hash) {
            return Err(bad("swarm or code"));
        }
        if self.keys.is_empty() || self.keys.len() > MAX_JOIN_REQUESTS || !self.keys.iter().all(|k| hex64(k)) || !self.keys.windows(2).all(|w| w[0] < w[1]) {
            return Err(bad("keys"));
        }
        if !self.roles.is_empty() {
            let mut seen = std::collections::BTreeSet::new();
            if self.roles.len() != self.keys.len() || self.roles.iter().any(|r| !BUNDLE_ROLES.contains(&r.as_str()) || !seen.insert(r.clone())) {
                return Err(bad("roles"));
            }
        }
        Ok(())
    }

    /// Well formed and signed by every key it names.
    pub fn verify(&self) -> Result<(), MembershipError> {
        self.check()?;
        if self.signatures.len() != self.keys.len() {
            return Err(MembershipError::BadSignature);
        }
        let bytes = self.bytes();
        for (k, sig) in self.keys.iter().zip(&self.signatures) {
            let pk = ed_key(k)?;
            if !pk.verify(&bytes, &unb64(sig)?) {
                return Err(MembershipError::BadSignature);
            }
        }
        Ok(())
    }

    /// The device's id: a hash of what its keys signed.
    pub fn hash(&self) -> String {
        use sha2::{Digest, Sha256};
        hex::encode(Sha256::digest(self.bytes()))
    }

    pub fn holds(&self, member_public_key: &str) -> bool {
        self.keys.iter().any(|k| k.eq_ignore_ascii_case(member_public_key))
    }

    /// The device's code ([`device_code`] of its keys), for the owner to check with the joiner.
    pub fn code(&self) -> String {
        device_code(&self.keys)
    }
}

fn ed_key(hex_key: &str) -> Result<libp2p::identity::ed25519::PublicKey, MembershipError> {
    let bytes = hex::decode(hex_key).map_err(|e| MembershipError::Crypto(e.to_string()))?;
    libp2p::identity::ed25519::PublicKey::try_from_bytes(&bytes).map_err(|e| MembershipError::Crypto(e.to_string()))
}

/// A proof, made at each dial by the key that sends (fix plan G, D6), that it is talking to this owner
/// node now: the node's peer id, the device statement's hash and code hash (both empty for a
/// credential renewed on its own) and the time. The owner takes it only from the connection of the
/// key that signed it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialProof {
    pub owner_peer_id: String,
    #[serde(default)]
    pub code_hash: String,
    #[serde(default)]
    pub statement_hash: String,
    pub at_ms: u64,
    pub signer_key: String,
    pub signature: String,
}

impl DialProof {
    fn bytes(&self) -> Vec<u8> {
        format!(
            "{DIAL_DOMAIN}\nowner_peer_id={}\ncode_hash={}\nstatement_hash={}\nat_ms={}\nsigner_key={}",
            self.owner_peer_id, self.code_hash, self.statement_hash, self.at_ms, self.signer_key
        )
        .into_bytes()
    }

    /// For the owner node `owner_peer_id`, by `key`: one of `statement`'s keys, or (no statement) the
    /// key of the one credential being renewed.
    pub fn sign(owner_peer_id: &str, statement: Option<&DeviceStatement>, at_ms: u64, key: &libp2p::identity::Keypair) -> Result<Self, MembershipError> {
        let signer_key = crate::membership::keypair_public_hex(key)?;
        if statement.is_some_and(|s| !s.holds(&signer_key)) {
            return Err(MembershipError::MemberMismatch { expected: "one of the device's keys".into(), found: signer_key });
        }
        let mut p = DialProof {
            owner_peer_id: owner_peer_id.to_string(),
            code_hash: statement.map(|s| s.code_hash.clone()).unwrap_or_default(),
            statement_hash: statement.map(|s| s.hash()).unwrap_or_default(),
            at_ms,
            signer_key,
            signature: String::new(),
        };
        p.signature = b64(&key.sign(&p.bytes()).map_err(|e| MembershipError::Crypto(e.to_string()))?);
        Ok(p)
    }

    /// Made for this node (`me`) within [`PROOF_WINDOW_MS`] of `now_ms`, for `statement` (or for none),
    /// signed by one of its keys, and sent by that key's node (`from_peer`, the peer the connection
    /// authenticates). Returns the signing key.
    pub fn verify(&self, statement: Option<&DeviceStatement>, me: &str, from_peer: &str, now_ms: u64) -> Result<String, MembershipError> {
        if self.owner_peer_id != me {
            return Err(MembershipError::Malformed("a proof for another owner node".into()));
        }
        if self.at_ms.abs_diff(now_ms) > PROOF_WINDOW_MS {
            return Err(MembershipError::Expired { expires_at: self.at_ms.saturating_add(PROOF_WINDOW_MS), now_ms });
        }
        match statement {
            Some(s) if self.statement_hash != s.hash() || self.code_hash != s.code_hash || !s.holds(&self.signer_key) => {
                return Err(MembershipError::Malformed("a proof for another device".into()));
            }
            None if !self.statement_hash.is_empty() || !self.code_hash.is_empty() => {
                return Err(MembershipError::Malformed("a proof for a device".into()));
            }
            _ => {}
        }
        let signer = self.signer_key.to_ascii_lowercase();
        if crate::membership::peer_id_of_public_key_hex(&signer)?.to_string() != from_peer {
            return Err(MembershipError::Malformed("a proof sent over another peer's connection".into()));
        }
        if !ed_key(&signer)?.verify(&self.bytes(), &unb64(&self.signature)?) {
            return Err(MembershipError::BadSignature);
        }
        Ok(signer)
    }
}

/// What the owner did with one key of a join or renewal (fix plan G): a device can be approved to
/// use the swarm and not to serve it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyResult {
    pub member_public_key: String,
    pub granted: bool,
    #[serde(default)]
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnrollStatus {
    Approved,
    Pending,
    Refused,
    /// Not now (the owner's node is busy): ask again after `retry_after_s`, not an hour later
    /// (fix plan B: "busy" used to read as a refusal).
    Busy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnrollReply {
    pub status: EnrollStatus,
    #[serde(default)]
    pub credentials: Vec<MembershipCredential>,
    #[serde(default)]
    pub message: String,
    /// The swarm's key sets, when it uses issuing keys: a credential an issuing key signed verifies
    /// only with them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keychain: Option<crate::keyset::KeyChain>,
    /// The swarm's newest revocation list (its parts), on an approval: a member gets it with its
    /// credential, not only from the bootstraps (fix plan B).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub revocations: Vec<crate::keyset::RevocationList>,
    /// With [`EnrollStatus::Busy`]: when to ask again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_s: Option<u32>,
    /// Key by key, what was granted (fix plan G).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub results: Vec<KeyResult>,
    /// With [`EnrollStatus::Refused`] (third review, M3): whether asking again can work. None (an
    /// owner on an older build): final, as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<RefusalKind>,
}

/// Why a join was refused, for the joining device to know whether to keep asking (third review,
/// M3). Not the owner's words: those stay in the message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefusalKind {
    /// It won't change by asking again (not approved, turned down, the invite expired or used up,
    /// an older OpenHydra's request).
    Final,
    /// A clock more than 5 minutes off the owner's: fixed on this device, then it works.
    Clock,
    /// Too many requests waiting at the owner: later.
    Full,
}

impl EnrollReply {
    pub fn refused(message: impl Into<String>) -> Self {
        Self { status: EnrollStatus::Refused, credentials: Vec::new(), message: message.into(), keychain: None, revocations: Vec::new(), retry_after_s: None, results: Vec::new(), refusal: None }
    }
    /// A refusal of the kind `kind` (third review, M3).
    pub fn refused_as(message: impl Into<String>, kind: RefusalKind) -> Self {
        Self { refusal: Some(kind), ..Self::refused(message) }
    }
    /// Whether the joining device should keep asking after this refusal: only a kind that fixes
    /// itself; none given (an older owner) is final.
    pub fn retry_helps(&self) -> bool {
        self.status == EnrollStatus::Refused && matches!(self.refusal, Some(RefusalKind::Clock) | Some(RefusalKind::Full))
    }
    /// Ask again in `secs` (5 s to 5 minutes).
    pub fn busy(message: impl Into<String>, secs: u32) -> Self {
        Self { status: EnrollStatus::Busy, retry_after_s: Some(secs.clamp(5, 300)), ..Self::refused(message) }
    }
    pub fn pending() -> Self {
        Self { status: EnrollStatus::Pending, ..Self::refused("") }
    }
}

/// Renew one credential on its own (a member approved by pasted request, with no device statement),
/// proven by its own key for the owner node `owner_peer_id`.
pub fn sign_renew(credential: MembershipCredential, owner_peer_id: &str, at_ms: u64, member: &libp2p::identity::Keypair) -> Result<EnrollWire, MembershipError> {
    if crate::membership::keypair_public_hex(member)? != credential.member_public_key.to_ascii_lowercase() {
        return Err(MembershipError::MemberMismatch {
            expected: credential.member_public_key.clone(),
            found: crate::membership::keypair_public_hex(member)?,
        });
    }
    let proof = DialProof::sign(owner_peer_id, None, at_ms, member)?;
    Ok(EnrollWire::Renew { credentials: vec![credential], statement: None, proof })
}

/// Renew every credential of a device, proven by `key` (any one of the device's keys).
pub fn sign_device_renew(
    credentials: Vec<MembershipCredential>,
    statement: DeviceStatement,
    owner_peer_id: &str,
    at_ms: u64,
    key: &libp2p::identity::Keypair,
) -> Result<EnrollWire, MembershipError> {
    let proof = DialProof::sign(owner_peer_id, Some(&statement), at_ms, key)?;
    Ok(EnrollWire::Renew { credentials, statement: Some(statement), proof })
}

/// An enrollment message that reached this node, waiting for the agent's answer.
#[derive(Debug)]
pub struct InboundEnroll {
    pub token: u64,
    /// The peer it came from (authenticated by the connection).
    pub peer: String,
    pub wire: EnrollWire,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::membership::{generate_group_keypair_hex, keypair_public_hex, sign_credential_with_secret_hex};

    const NOW: u64 = 1_750_000_000_000;

    fn invite(secret: &str) -> Invite {
        Invite {
            swarm_public_key: String::new(),
            swarm_label: "Acme".into(),
            owner_peer_id: libp2p::identity::Keypair::generate_ed25519().public().to_peer_id().to_string(),
            owner_addrs: vec!["/ip4/203.0.113.4/tcp/4001".into()],
            code: "a1b2c3d4".into(),
            expires_at: NOW + 1000,
            signer_key: String::new(),
            handovers: Vec::new(),
            locator_key: String::new(),
            nodes: Vec::new(),
            auto_approve: false,
            signature: String::new(),
        }
        .sign(secret)
        .unwrap()
    }

    /// Fix plan C: after a root rotation an invite is signed by the current root, with the
    /// hand-overs to it; one signed by a root the hand-overs don't lead to, or by the retired root
    /// claiming to be current, is refused.
    #[test]
    fn an_invite_after_a_root_rotation_is_the_current_roots() {
        use crate::keyset::{sign_keyset_with_secret_hex, KeySet};
        let (swarm, root0) = generate_group_keypair_hex().unwrap();
        let (root1_pk, root1) = generate_group_keypair_hex().unwrap();
        let mut hand = KeySet::new(&swarm, 1, NOW);
        hand.successor_root = root1_pk.clone();
        let hand = sign_keyset_with_secret_hex(hand, &root0).unwrap();
        let base = invite(&root0);
        let by_new = base.clone().sign_by_root(&swarm, &root1, vec![hand.clone()]).unwrap();
        by_new.verify(NOW).unwrap();
        let round = Invite::from_magnet(&by_new.to_magnet().unwrap()).unwrap();
        round.verify(NOW).unwrap();
        // The retired root signing as current, with the hand-overs: refused.
        assert!(base.clone().sign_by_root(&swarm, &root0, vec![hand.clone()]).unwrap().verify(NOW).is_err());
        // A root nobody handed over to: refused.
        let (_, stranger) = generate_group_keypair_hex().unwrap();
        assert!(base.clone().sign_by_root(&swarm, &stranger, vec![hand]).unwrap().verify(NOW).is_err());
        assert!(base.sign_by_root(&swarm, &root1, vec![]).unwrap().verify(NOW).is_err(), "no hand-over shown");
    }

    #[test]
    fn an_invite_is_the_swarms_and_unchanged() {
        let (_pk, secret) = generate_group_keypair_hex().unwrap();
        let i = invite(&secret);
        let back = Invite::from_magnet(&i.to_magnet().unwrap()).unwrap();
        assert_eq!(back, i);
        back.verify(NOW).unwrap();
        assert!(back.verify(NOW + 1000).is_err(), "expired");
        for change in 0..3 {
            let mut t = i.clone();
            match change {
                0 => t.owner_peer_id = libp2p::identity::Keypair::generate_ed25519().public().to_peer_id().to_string(),
                1 => t.owner_addrs.push("/ip4/198.51.100.9/tcp/1".into()),
                _ => t.code.clear(),
            }
            assert!(t.verify(NOW).is_err(), "change {change}");
        }
        // Signed by another swarm's key, claiming this swarm: refused.
        let (_o, other) = generate_group_keypair_hex().unwrap();
        let mut forged = invite(&other);
        forged.swarm_public_key = i.swarm_public_key.clone();
        assert!(forged.verify(NOW).is_err());
    }

    fn kp() -> libp2p::identity::Keypair {
        libp2p::identity::Keypair::generate_ed25519()
    }
    fn peer(k: &libp2p::identity::Keypair) -> String {
        k.public().to_peer_id().to_string()
    }

    /// Fix plan G, D6: a device statement is signed by every key it names; it can't bundle a key the
    /// device doesn't hold, and changing anything in it breaks it.
    #[test]
    fn a_device_statement_binds_only_keys_that_signed_it() {
        let (swarm, _) = generate_group_keypair_hex().unwrap();
        let (consumer, provider, control) = (kp(), kp(), kp());
        let code = code_hash(&swarm, "A1B2c3d4");
        assert_eq!(code, code_hash(&swarm.to_ascii_uppercase(), "a1b2c3d4"), "case doesn't matter");
        assert_ne!(code, code_hash(&generate_group_keypair_hex().unwrap().0, "a1b2c3d4"), "bound to its swarm");
        let st = DeviceStatement::sign(&swarm, &code, NOW, &[&consumer, &provider, &control, &consumer]).unwrap();
        assert_eq!(st.keys.len(), 3, "each key once");
        st.verify().unwrap();
        for k in [&consumer, &provider, &control] {
            assert!(st.holds(&keypair_public_hex(k).unwrap()));
        }
        // A victim's key bundled in: its signature is missing or forged.
        let victim = keypair_public_hex(&kp()).unwrap();
        let mut bundled = st.clone();
        bundled.keys.push(victim.clone());
        bundled.keys.sort();
        assert!(bundled.verify().is_err(), "no signature for it");
        let i = bundled.keys.iter().position(|k| *k == victim).unwrap();
        bundled.signatures.insert(i, st.signatures[0].clone());
        assert!(bundled.verify().is_err(), "another key's signature for it");
        // Every field is signed.
        for change in 0..5 {
            let mut t = st.clone();
            match change {
                0 => t.swarm_public_key = generate_group_keypair_hex().unwrap().0,
                1 => t.code_hash = code_hash(&swarm, "ffff"),
                2 => t.issued_at += 1,
                3 => {
                    t.keys.pop();
                    t.signatures.pop();
                }
                _ => t.signatures.swap(0, 1),
            }
            assert!(t.verify().is_err(), "change {change}");
            // The id is what was signed: any change but the signatures' order gives another.
            assert_eq!(t.hash() == st.hash(), change == 4, "change {change}");
        }
        // Malformed: no keys, more than three, upper case.
        assert!(DeviceStatement::sign(&swarm, &code, NOW, &[]).is_err());
        assert!(DeviceStatement::sign(&swarm, &code, NOW, &[&kp(), &kp(), &kp(), &kp()]).is_err());
        let mut upper = st.clone();
        upper.keys[0] = upper.keys[0].to_ascii_uppercase();
        assert!(upper.verify().is_err());
    }

    /// Fix plan G, D6 and Sam's freshness rules: each dial's proof is for one owner node, now, from the
    /// connection of a key the statement names.
    #[test]
    fn a_dial_proof_is_for_one_owner_node_now_from_the_signers_connection() {
        let (swarm, _) = generate_group_keypair_hex().unwrap();
        let (consumer, provider) = (kp(), kp());
        let st = DeviceStatement::sign(&swarm, &code_hash(&swarm, "c0de"), NOW, &[&consumer, &provider]).unwrap();
        let (owner1, owner2) = (peer(&kp()), peer(&kp()));
        let proof = DialProof::sign(&owner1, Some(&st), NOW, &consumer).unwrap();
        let signer = proof.verify(Some(&st), &owner1, &peer(&consumer), NOW).unwrap();
        assert_eq!(signer, keypair_public_hex(&consumer).unwrap());
        // The provider key can send it too, over its own connection.
        let by_provider = DialProof::sign(&owner1, Some(&st), NOW, &provider).unwrap();
        by_provider.verify(Some(&st), &owner1, &peer(&provider), NOW).unwrap();

        // Replayed to another owner node: refused. Failing over means a fresh proof for that node.
        assert!(proof.verify(Some(&st), &owner2, &peer(&consumer), NOW).is_err());
        DialProof::sign(&owner2, Some(&st), NOW, &consumer).unwrap().verify(Some(&st), &owner2, &peer(&consumer), NOW).unwrap();
        // Sent over another peer's connection (the provider's, or a stranger's): refused.
        assert!(proof.verify(Some(&st), &owner1, &peer(&provider), NOW).is_err());
        assert!(proof.verify(Some(&st), &owner1, &peer(&kp()), NOW).is_err());
        // A stranger re-wrapping the statement: it can't sign for it, nor claim a key of it.
        let stranger = kp();
        assert!(DialProof::sign(&owner1, Some(&st), NOW, &stranger).is_err());
        let mut forged = proof.clone();
        forged.signer_key = keypair_public_hex(&stranger).unwrap();
        forged.signature = b64(&stranger.sign(&forged.bytes()).unwrap());
        assert!(forged.verify(Some(&st), &owner1, &peer(&stranger), NOW).is_err(), "not one of the device's keys");
        let mut claimed = proof.clone();
        claimed.signature = b64(&stranger.sign(&claimed.bytes()).unwrap());
        assert!(claimed.verify(Some(&st), &owner1, &peer(&consumer), NOW).is_err(), "signature isn't the key's");
        // For another device (statement or code): refused.
        let other = DeviceStatement::sign(&swarm, &code_hash(&swarm, "c0de"), NOW + 1, &[&consumer]).unwrap();
        assert!(proof.verify(Some(&other), &owner1, &peer(&consumer), NOW).is_err());
        assert!(proof.verify(None, &owner1, &peer(&consumer), NOW).is_err(), "a device's proof isn't a bare one");

        // Time, by the owner's clock: a member 4 minutes slow, or fast, accepted; 6 or 10 minutes
        // off refused; a retry 20 minutes later with a fresh proof accepted.
        for (skew, ok) in [(4 * 60_000i64, true), (-4 * 60_000, true), (6 * 60_000, false), (-6 * 60_000, false), (10 * 60_000, false), (-10 * 60_000, false)] {
            let at = (NOW as i64 + skew) as u64;
            let p = DialProof::sign(&owner1, Some(&st), at, &consumer).unwrap();
            assert_eq!(p.verify(Some(&st), &owner1, &peer(&consumer), NOW).is_ok(), ok, "member clock off by {skew} ms");
        }
        let later = NOW + 20 * 60_000;
        assert!(proof.verify(Some(&st), &owner1, &peer(&consumer), later).is_err(), "the old proof, 20 minutes on");
        DialProof::sign(&owner1, Some(&st), later, &consumer).unwrap().verify(Some(&st), &owner1, &peer(&consumer), later).unwrap();

        // Every field of the proof is signed.
        for change in 0..4 {
            let mut t = proof.clone();
            match change {
                0 => t.at_ms += 1,
                1 => t.owner_peer_id = owner2.clone(),
                2 => t.statement_hash = other.hash(),
                _ => t.code_hash = code_hash(&swarm, "beef"),
            }
            let me = if change == 1 { owner2.clone() } else { owner1.clone() };
            let st_for = if change == 2 { &other } else { &st };
            assert!(t.verify(Some(st_for), &me, &peer(&consumer), NOW).is_err(), "change {change}");
        }
    }

    /// A credential renewed on its own (no device statement): proven by its own key, for one owner
    /// node, now; nobody else can ask for it.
    #[test]
    fn a_renewal_on_its_own_is_proven_by_the_member_key_and_recent() {
        let (_pk, secret) = generate_group_keypair_hex().unwrap();
        let member = kp();
        let owner = peer(&kp());
        let cred = sign_credential_with_secret_hex(
            MembershipCredential::new_unsigned(keypair_public_hex(&member).unwrap(), "", "Acme", NOW, NOW + 1000),
            &secret,
        )
        .unwrap();
        let EnrollWire::Renew { credentials, statement, proof } = sign_renew(cred.clone(), &owner, NOW, &member).unwrap() else { panic!() };
        assert_eq!((credentials, statement), (vec![cred.clone()], None));
        assert_eq!(proof.verify(None, &owner, &peer(&member), NOW + 1000).unwrap(), keypair_public_hex(&member).unwrap());
        assert!(proof.verify(None, &owner, &peer(&member), NOW + PROOF_WINDOW_MS + 1).is_err(), "stale");
        assert!(proof.verify(None, &peer(&kp()), &peer(&member), NOW).is_err(), "another owner node");
        assert!(sign_renew(cred, &owner, NOW, &kp()).is_err(), "someone else can't ask for it");
        // A wire round trip keeps it.
        let w = sign_renew(sign_credential_with_secret_hex(MembershipCredential::new_unsigned(keypair_public_hex(&member).unwrap(), "", "Acme", NOW, NOW + 1000), &secret).unwrap(), &owner, NOW, &member).unwrap();
        let back: EnrollWire = serde_json::from_slice(&serde_json::to_vec(&w).unwrap()).unwrap();
        assert_eq!(back, w);
    }

    /// Fix plan A: an invite's locator key and other owner nodes are signed with it; an invite
    /// without them signs as before.
    #[test]
    fn an_invites_locator_key_and_nodes_are_signed() {
        let (_pk, secret) = generate_group_keypair_hex().unwrap();
        let plain = invite(&secret);
        let mut with = plain.clone();
        with.locator_key = "ab".repeat(32);
        with.nodes = vec![InviteNode { peer_id: libp2p::identity::Keypair::generate_ed25519().public().to_peer_id().to_string(), addrs: vec!["/ip4/203.0.113.5/tcp/4001".into()] }];
        let with = with.sign(&secret).unwrap();
        with.verify(NOW).unwrap();
        assert_ne!(invite_bytes(&with), invite_bytes(&plain));
        let mut no_fields = with.clone();
        no_fields.locator_key.clear();
        no_fields.nodes.clear();
        assert_eq!(invite_bytes(&no_fields), invite_bytes(&plain), "an invite without them signs as before");
        for change in 0..4 {
            let mut t = with.clone();
            match change {
                0 => t.locator_key = "cd".repeat(32),
                1 => t.nodes[0].addrs.push("/ip4/198.51.100.1/tcp/1".into()),
                2 => t.nodes[0].peer_id = libp2p::identity::Keypair::generate_ed25519().public().to_peer_id().to_string(),
                _ => t.nodes.clear(),
            }
            assert!(t.verify(NOW).is_err(), "change {change}");
        }
        let mut bad = with.clone();
        bad.locator_key = "zz".into();
        assert!(bad.sign(&secret).is_err(), "a malformed locator key");
    }

    /// Fix plan A: an invite or locator names relay circuits first, then external addresses, then
    /// listen addresses others can reach: never loopback or link-local, LAN ones only when asked.
    #[test]
    fn reach_addresses_leave_out_lan_unless_asked() {
        let relay = "/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wQfB4e4Yy3XhQb1fJ1v8RKzMZ6pNnA7c6GmvAEqMq".to_string();
        let listen: Vec<String> = ["/ip4/127.0.0.1/tcp/1", "/ip4/192.168.1.20/tcp/4001", "/ip4/10.0.0.5/udp/4001/quic-v1", "/ip6/fe80::1/tcp/4001", "/ip6/fd12::1/tcp/4001", "/ip4/203.0.113.8/tcp/4001", "/ip6/::1/tcp/1"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let ext = vec!["/ip4/198.51.100.2/tcp/4001".to_string(), "/ip4/203.0.113.8/tcp/4001".to_string()];
        let got = reach_addrs(&ext, std::slice::from_ref(&relay), &listen, false);
        assert_eq!(got, vec![format!("{relay}/p2p-circuit"), ext[0].clone(), ext[1].clone()], "circuit first; no LAN, no repeats");
        let lan = reach_addrs(&ext, &[], &listen, true);
        assert!(lan.contains(&"/ip4/192.168.1.20/tcp/4001".to_string()) && lan.contains(&"/ip6/fd12::1/tcp/4001".to_string()));
        for never in ["/ip4/127.0.0.1/tcp/1", "/ip6/fe80::1/tcp/4001", "/ip6/::1/tcp/1"] {
            assert!(!lan.contains(&never.to_string()), "{never}");
        }
        let many: Vec<String> = (0..40).map(|i| format!("/ip4/203.0.113.{i}/tcp/1")).collect();
        assert_eq!(reach_addrs(&many, &[], &[], false).len(), MAX_INVITE_ADDRS);
    }

    /// Fix plan H (H8): the approve-by-itself flag is signed. It round-trips through the link either
    /// way; flipping it on a signed invite breaks the signature; an invite made before the flag
    /// (its bytes have no such line) still verifies and reads false; a hand-approved invite signs
    /// exactly as before, so builds from before the flag still read it.
    #[test]
    fn the_approve_by_itself_flag_is_signed_and_optional() {
        let (_pk, secret) = generate_group_keypair_hex().unwrap();
        let hand = invite(&secret);
        assert!(!hand.auto_approve);
        let mut on = hand.clone();
        on.signature.clear();
        on.auto_approve = true;
        let on = on.sign(&secret).unwrap();
        on.verify(NOW).unwrap();
        for i in [&hand, &on] {
            let back = Invite::from_magnet(&i.to_magnet().unwrap()).unwrap();
            assert_eq!(&back, i);
            back.verify(NOW).unwrap();
        }
        assert!(Invite::from_magnet(&on.to_magnet().unwrap()).unwrap().auto_approve);
        assert!(!Invite::from_magnet(&hand.to_magnet().unwrap()).unwrap().auto_approve);
        // Flipped either way after signing: refused.
        let mut forged_on = hand.clone();
        forged_on.auto_approve = true;
        assert!(forged_on.verify(NOW).is_err(), "a hand-approved invite passed off as approving by itself");
        let mut forged_off = on.clone();
        forged_off.auto_approve = false;
        assert!(forged_off.verify(NOW).is_err(), "and the other way round");
        // Hand-approved: the same signed bytes as before the flag existed (no line for it).
        assert!(!String::from_utf8(invite_bytes(&hand)).unwrap().contains("auto_approve"));
        assert!(String::from_utf8(invite_bytes(&on)).unwrap().ends_with("\nauto_approve=1"));
        // An invite serialized before the field existed (no key at all) reads false and verifies.
        let mut v = serde_json::to_value(&hand).unwrap();
        assert!(v.get("auto_approve").is_none(), "not written when false");
        v.as_object_mut().unwrap().remove("auto_approve");
        let old: Invite = serde_json::from_value(v).unwrap();
        assert!(!old.auto_approve);
        old.verify(NOW).unwrap();
    }

    /// Fix plan H (H6): a device's code is the same from its statement (the owner's side) and from
    /// its own keys (the joiner's), whatever their order or case; another key set gives another.
    #[test]
    fn a_device_code_is_the_same_on_both_sides() {
        let (swarm, _) = generate_group_keypair_hex().unwrap();
        let (c, p, k) = (kp(), kp(), kp());
        let pks: Vec<String> = [&c, &p, &k].iter().map(|x| keypair_public_hex(x).unwrap()).collect();
        let st = DeviceStatement::sign(&swarm, &code_hash(&swarm, "c0de"), NOW, &[&p, &k, &c]).unwrap();
        let owner_side = st.code();
        let joiner_side = device_code(&pks);
        assert_eq!(owner_side, joiner_side);
        let mut shuffled = vec![pks[2].to_ascii_uppercase(), pks[0].clone(), pks[1].clone(), pks[0].clone()];
        assert_eq!(device_code(&shuffled), owner_side, "order, case and repeats don't matter");
        shuffled.pop();
        shuffled.pop();
        assert_ne!(device_code(&shuffled), owner_side, "two of the three keys");
        assert_ne!(device_code(&[pks[0].clone(), pks[1].clone(), keypair_public_hex(&kp()).unwrap()]), owner_side, "another key");
        // The look of a key fingerprint: four groups of four upper-case hex digits.
        assert_eq!(owner_side.len(), 19);
        assert!(owner_side.split(' ').all(|g| g.len() == 4 && g.bytes().all(|b| b.is_ascii_digit() || b.is_ascii_uppercase())));
        assert_ne!(owner_side, crate::membership::key_fingerprint(&pks[0]), "not one key's fingerprint");
    }

    fn ohpid(k: &libp2p::identity::Keypair) -> String {
        crate::identity::openhydra_peer_id(&k.public().try_into_ed25519().unwrap().to_bytes())
    }

    /// Fix plan H (H3): a request bundle round-trips; every inner request stays signed by its key
    /// (tampering with one breaks it); a named group gets a statement whose code is the joiner's
    /// device code; duplicates, mixed groups or names, unknown roles, an empty bundle, a newer
    /// version and an oversize string are refused; a bare code is not a bundle.
    #[test]
    fn a_request_bundle_round_trips_and_refuses_what_it_must() {
        let (swarm, _) = generate_group_keypair_hex().unwrap();
        let (c, p, k) = (kp(), kp(), kp());
        let b = RequestBundle::make(&swarm, "laptop", NOW, &[("consume", &c, ohpid(&c)), ("provide", &p, ohpid(&p)), ("control", &k, ohpid(&k))]).unwrap();
        let m = b.to_magnet().unwrap();
        assert!(RequestBundle::is_bundle(&m));
        let back = RequestBundle::from_magnet(&m).unwrap();
        assert_eq!(back, b);
        let st = back.statement.as_ref().expect("a statement when the group is named");
        assert_eq!(st.code_hash, offline_code_hash(&swarm));
        assert_ne!(st.code_hash, code_hash(&swarm, ""), "never an invite's");
        let pks: Vec<String> = [&c, &p, &k].iter().map(|x| keypair_public_hex(x).unwrap()).collect();
        assert_eq!(back.code(), device_code(&pks), "the joiner's own keys give the same code");
        assert_eq!(back.code(), st.code(), "the statement's code is the same");
        assert_eq!(st.roles.len(), 3, "each key's role signed");
        // No group named: no statement, and still a code over every key (review 8 Dec, #1).
        let plain = RequestBundle::make("", "laptop", NOW, &[("consume", &c, ohpid(&c)), ("provide", &p, ohpid(&p))]).unwrap();
        assert!(plain.statement.is_none());
        assert_eq!(plain.code(), device_code(&[format!("consume={}", pks[0]), format!("provide={}", pks[1])]), "roles in (third review, L3)");
        let mut relabelled = plain.clone();
        relabelled.requests[0].role = "provide".into();
        relabelled.requests[1].role = "consume".into();
        relabelled.check().unwrap();
        assert_ne!(relabelled.code(), plain.code(), "an unsigned relabel changes the code");
        assert_eq!(b.code(), device_code(&pks), "a bound bundle's code is the keys' alone, as before");
        RequestBundle::from_magnet(&plain.to_magnet().unwrap()).unwrap();
        // A swapped entry (an attacker's key, same group and name) changes the code the owner reads.
        let attacker = kp();
        let mut swapped = plain.clone();
        swapped.requests[1] = RequestBundle::make("", "laptop", NOW, &[("provide", &attacker, ohpid(&attacker))]).unwrap().requests.remove(0);
        swapped.check().unwrap();
        assert_ne!(swapped.code(), plain.code(), "the swap shows in the code");
        // A group-naming bundle with its statement dropped: refused (the swap can't hide).
        let mut dropped = b.clone();
        dropped.statement = None;
        assert!(dropped.check().unwrap_err().to_string().contains("must bind its keys"));
        // Roles relabelled in transit (no duplicate made): refused, the statement signed them.
        let mut relabel = b.clone();
        relabel.requests[0].role = "provide".into();
        relabel.requests[1].role = "consume".into();
        assert!(relabel.check().unwrap_err().to_string().contains("role isn't the one its key signed"));
        // Relabelled in the statement too: its signatures no longer verify.
        let st_roles = |b: &RequestBundle, pk: &str| b.statement.as_ref().unwrap().keys.iter().position(|k| k == pk).unwrap();
        let (i0, i1) = (st_roles(&b, &relabel.requests[0].request.member_public_key), st_roles(&b, &relabel.requests[1].request.member_public_key));
        relabel.statement.as_mut().unwrap().roles.swap(i0, i1);
        assert!(relabel.check().is_err(), "roles are in the signed bytes");
        // An invite join's statement signs as before: no roles line.
        let inv = DeviceStatement::sign(&swarm, &code_hash(&swarm, "c0de"), NOW, &[&c]).unwrap();
        assert!(inv.roles.is_empty() && !String::from_utf8(inv.bytes()).unwrap().contains("roles="));
        assert!(String::from_utf8(st.bytes()).unwrap().contains("\nroles="));

        let refused = |b: &RequestBundle, why: &str| {
            assert!(b.check().is_err(), "{why}");
            assert!(RequestBundle::from_magnet(&encode_bundle(b, REQUEST_BUNDLE_PREFIX).unwrap()).is_err(), "{why} (read)");
        };
        let mut t = b.clone();
        t.requests[1].request.requested_at += 1;
        refused(&t, "a tampered inner request (a signed field no other check reads)");
        let mut t = b.clone();
        t.requests[1].role = "consume".into();
        refused(&t, "a role twice");
        let mut t = plain.clone();
        t.requests[1] = t.requests[0].clone();
        t.requests[1].role = "provide".into();
        refused(&t, "a key twice (no statement to catch it)");
        let mut t = b.clone();
        t.requests[0].role = "owner".into();
        refused(&t, "an unknown role");
        let mut t = b.clone();
        t.requests.clear();
        refused(&t, "empty");
        let (other, _) = generate_group_keypair_hex().unwrap();
        let mixed = RequestBundle::make(&other, "laptop", NOW, &[("provide", &p, ohpid(&p))]).unwrap();
        let mut t = plain.clone();
        t.requests[1] = mixed.requests[0].clone();
        refused(&t, "requests for different groups");
        let renamed = RequestBundle::make("", "desk", NOW, &[("provide", &p, ohpid(&p))]).unwrap();
        let mut t = plain.clone();
        t.requests[1] = renamed.requests[0].clone();
        refused(&t, "requests with different names");
        // A statement that names a key the bundle lacks, or one made for an invite: refused.
        let mut t = b.clone();
        t.requests.pop();
        refused(&t, "the statement names another key");
        let mut t = b.clone();
        t.statement = Some(DeviceStatement::sign(&swarm, &code_hash(&swarm, "c0de"), NOW, &[&c, &p, &k]).unwrap());
        refused(&t, "an invite's statement");
        // A group key that isn't one: refused by name (review 8 Dec, #13); none named is fine.
        for bad in ["abc", &"g".repeat(64)] {
            assert_eq!(RequestBundle::make(bad, "laptop", NOW, &[("consume", &c, ohpid(&c))]).unwrap_err().to_string(), MembershipError::Malformed(BAD_GROUP_KEY.into()).to_string());
        }
        // A newer version: refused by name.
        let mut t = b.clone();
        t.version = 2;
        let e = RequestBundle::from_magnet(&encode_bundle(&t, REQUEST_BUNDLE_PREFIX).unwrap()).unwrap_err().to_string();
        assert!(e.contains("newer OpenHydra (version 2)"), "{e}");
        // Oversize.
        let big = format!("{REQUEST_BUNDLE_PREFIX}{}", "A".repeat(MAX_BUNDLE_CHARS + 4));
        assert!(RequestBundle::from_magnet(&big).unwrap_err().to_string().contains("too large"));
        // A bare code isn't a bundle and still reads as itself.
        let bare = b.requests[0].request.to_magnet().unwrap();
        assert!(!RequestBundle::is_bundle(&bare) && RequestBundle::from_magnet(&bare).is_err());
        EnrollmentRequest::from_magnet(&bare).unwrap();
    }

    /// Fix plan H (H3): a pass bundle round-trips and splits into the single codes it carries;
    /// duplicates, mixed groups and a newer version are refused.
    #[test]
    fn a_pass_bundle_round_trips_and_refuses_what_it_must() {
        let (_pk, secret) = generate_group_keypair_hex().unwrap();
        let cred = |k: &libp2p::identity::Keypair, s: &str| sign_credential_with_secret_hex(MembershipCredential::new_unsigned(keypair_public_hex(k).unwrap(), "", "Acme", NOW, NOW + 1000), s).unwrap();
        let (c, p) = (kp(), kp());
        let b = PassBundle { version: BUNDLE_VERSION, passes: vec![RolePass { role: "consume".into(), credential: cred(&c, &secret) }, RolePass { role: "provide".into(), credential: cred(&p, &secret) }], keysets: Vec::new() };
        let m = b.to_magnet().unwrap();
        assert!(PassBundle::is_bundle(&m));
        assert_eq!(PassBundle::from_magnet(&m).unwrap(), b);
        let singles = b.single_codes().unwrap();
        assert_eq!(singles.len(), 2);
        assert_eq!(crate::membership::CredentialBundle::from_magnet(&singles[1].1).unwrap().credential, b.passes[1].credential, "a bare code each");
        let mut t = b.clone();
        t.passes[1].role = "consume".into();
        assert!(t.to_magnet().is_err() && PassBundle::from_magnet(&encode_bundle(&t, PASS_BUNDLE_PREFIX).unwrap()).is_err(), "a role twice");
        let (_o, other) = generate_group_keypair_hex().unwrap();
        let mut t = b.clone();
        t.passes[1].credential = cred(&p, &other);
        assert!(PassBundle::from_magnet(&encode_bundle(&t, PASS_BUNDLE_PREFIX).unwrap()).is_err(), "different groups");
        let mut t = b.clone();
        t.version = 9;
        assert!(PassBundle::from_magnet(&encode_bundle(&t, PASS_BUNDLE_PREFIX).unwrap()).unwrap_err().to_string().contains("newer OpenHydra"));
        assert!(!PassBundle::is_bundle(&b.passes[0].credential.to_magnet().unwrap()));
    }

    /// Third review (M3): a refusal says whether asking again helps; one without a kind (an older
    /// owner) is final; the field round-trips and an old reply reads.
    #[test]
    fn a_refusal_says_whether_to_keep_asking() {
        assert!(!EnrollReply::refused("not approved").retry_helps());
        assert!(!EnrollReply::refused_as("not approved", RefusalKind::Final).retry_helps());
        assert!(EnrollReply::refused_as("clock", RefusalKind::Clock).retry_helps());
        assert!(EnrollReply::refused_as("full", RefusalKind::Full).retry_helps());
        assert!(!EnrollReply::busy("busy", 5).retry_helps() && !EnrollReply::pending().retry_helps());
        let r = EnrollReply::refused_as("clock", RefusalKind::Clock);
        let back: EnrollReply = serde_json::from_slice(&serde_json::to_vec(&r).unwrap()).unwrap();
        assert_eq!(back, r);
        let old: EnrollReply = serde_json::from_str(r#"{"status":"refused","message":"x"}"#).unwrap();
        assert_eq!(old.refusal, None);
    }

    /// An old member's join (a raw code, no statement) still reads, with nothing to bind it: the owner
    /// refuses it.
    #[test]
    fn an_old_join_reads_without_a_statement() {
        let w: EnrollWire = serde_json::from_str(r#"{"op":"join","requests":[],"roles":[],"code":"a1b2"}"#).unwrap();
        assert!(matches!(w, EnrollWire::Join { statement: None, proof: None, .. }));
    }
}
