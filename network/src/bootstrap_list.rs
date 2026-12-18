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

//! The signed list of OpenHydra's own bootstraps (bootstrap scaling plan, Phase 3; 7 Dec 2026).
//!
//! Until now the bootstraps were built into each release ([`crate::relay::BOOTSTRAP_RELAYS`]), so
//! adding one for capacity, or dropping one that died or was compromised, took a new release and
//! every user updating. Now OpenHydra signs a list of them, with each one's **region**, and
//! publishes it on the download bucket (`dl.openhydra.co/bootstraps/index.json`); the agent fetches
//! it, keeps the last good copy beside its identity, and starts from it
//! ([`set_signed`]). The built-in list stays as the fallback for a node that has never fetched one.
//!
//! Signed like the seed list: Ed25519 with the key the tokenizer index is signed with, over this
//! list's own domain prefix ([`DOMAIN`]), so no other signature that key makes can pass for a
//! bootstrap list. A node only ever moves to a higher `sequence`, so an old list (one still naming a
//! bootstrap since removed) can't be replayed to it.
//!
//! The regions let a region's nodes spread over its bootstraps ([`rendezvous_pick`]): without them
//! every node picks the bootstrap that answers first, so a region's users pile onto whichever is a
//! few milliseconds nearer and a second bootstrap in the same city adds no capacity.

use std::collections::{HashMap, HashSet};
use std::net::IpAddr;
use std::sync::OnceLock;

use base64::Engine as _;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use libp2p::multiaddr::Protocol;
use libp2p::{Multiaddr, PeerId};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Signed bytes are prefixed with this, so a bootstrap-list signature can't be passed off as
/// anything else the same key signs (the tokenizer index, the seed list).
pub const DOMAIN: &[u8] = b"openhydra/bootstrap-list/v1\0";
/// The list format this build reads.
pub const FORMAT: u32 = 1;
/// The largest published list accepted (signed envelope).
pub const MAX_LIST_BYTES: usize = 64 << 10;
/// The most bootstraps a list may name.
pub const MAX_BOOTSTRAPS: usize = 64;
/// The most addresses one bootstrap may have.
pub const MAX_ADDRS: usize = 8;
/// The longest label.
pub const MAX_LABEL_CHARS: usize = 64;
/// The longest region name.
pub const MAX_REGION_CHARS: usize = 32;

/// One of OpenHydra's bootstraps.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bootstrap {
    /// Its libp2p peer id.
    pub peer_id: String,
    /// Where it listens, each a full multiaddr ending in `/p2p/<peer_id>`.
    pub addrs: Vec<String>,
    /// Which region it serves (`us`, `eu`, `ap`): the nodes nearest a region spread over its
    /// bootstraps. Lower-case letters, digits and `-`.
    pub region: String,
    /// What it is, for logs ("bootstrap-eu, London").
    #[serde(default)]
    pub label: String,
}

/// The list's signed content.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootstrapList {
    pub format: u32,
    /// Raised on every publish; a node never goes back to a lower one.
    pub sequence: u64,
    pub issued_ms: u64,
    pub bootstraps: Vec<Bootstrap>,
}

/// The published form: the list bytes, their signature and the signing key.
#[derive(Debug, Serialize, Deserialize)]
struct Envelope {
    list: String,
    signature: String,
    key: String,
}

fn valid_region(r: &str) -> bool {
    !r.is_empty()
        && r.len() <= MAX_REGION_CHARS
        && r.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && !r.starts_with('-')
}

/// Whether `ma` is a network address a node can dial: ip4, ip6, dns, dns4 or dns6, then tcp, or udp
/// and quic-v1, then one `/p2p/` and nothing more (review 7 Dec: `routable_on_public_network`
/// passes anything that doesn't start with an IP, a name or `/p2p`, so `/memory/…`, `/unix/…` and
/// `/tcp/4001/p2p/…` validated). `/dnsaddr` isn't one: it names other addresses, not a place to dial.
fn network_address_shape(ma: &Multiaddr) -> bool {
    let parts: Vec<Protocol> = ma.iter().collect();
    let host = matches!(parts.first(), Some(Protocol::Ip4(_) | Protocol::Ip6(_) | Protocol::Dns(_) | Protocol::Dns4(_) | Protocol::Dns6(_)));
    let rest = matches!(
        parts.get(1..),
        Some([Protocol::Tcp(_), Protocol::P2p(_)]) | Some([Protocol::Udp(_), Protocol::QuicV1, Protocol::P2p(_)])
    );
    host && rest
}

/// The IP addresses a list's bootstraps are at (names aren't resolved).
pub fn list_ips(list: &BootstrapList) -> HashSet<IpAddr> {
    let mut out = HashSet::new();
    for a in list.addrs() {
        if let Ok(ma) = a.parse::<Multiaddr>() {
            for p in ma.iter() {
                match p {
                    Protocol::Ip4(ip) => out.insert(IpAddr::V4(ip)),
                    Protocol::Ip6(ip) => out.insert(IpAddr::V6(ip)),
                    _ => continue,
                };
            }
        }
    }
    out
}

impl BootstrapList {
    /// An empty working list (registry tooling starts from it).
    pub fn empty() -> Self {
        Self { format: FORMAT, sequence: 0, issued_ms: 0, bootstraps: Vec::new() }
    }

    /// Checks every bootstrap: a peer id, one to [`MAX_ADDRS`] public addresses each naming it, a
    /// region, a short label; no peer id twice; at least one bootstrap (an empty list would leave
    /// every node that takes it with nowhere to start).
    pub fn validate(&self) -> Result<(), String> {
        if self.format != FORMAT {
            return Err(format!("bootstrap list format {} (this build reads {FORMAT})", self.format));
        }
        if self.bootstraps.is_empty() {
            return Err("the bootstrap list names no bootstrap".into());
        }
        if self.bootstraps.len() > MAX_BOOTSTRAPS {
            return Err(format!("more than {MAX_BOOTSTRAPS} bootstraps"));
        }
        let mut seen = HashSet::new();
        for b in &self.bootstraps {
            let pid: PeerId = b.peer_id.parse().map_err(|_| format!("bootstrap {:?} isn't a peer id", b.peer_id))?;
            if !seen.insert(pid) {
                return Err(format!("bootstrap {pid} listed twice"));
            }
            if !valid_region(&b.region) {
                return Err(format!("bootstrap {pid}: region {:?} (use 1–{MAX_REGION_CHARS} lower-case letters, digits or '-')", b.region));
            }
            if b.label.chars().count() > MAX_LABEL_CHARS || b.label.chars().any(char::is_control) {
                return Err(format!("bootstrap {pid}: label longer than {MAX_LABEL_CHARS} characters or with control characters"));
            }
            if b.addrs.is_empty() || b.addrs.len() > MAX_ADDRS {
                return Err(format!("bootstrap {pid}: 1–{MAX_ADDRS} addresses"));
            }
            for a in &b.addrs {
                let ma: Multiaddr = a.parse().map_err(|e| format!("bootstrap {pid}: address {a:?}: {e}"))?;
                if ma.iter().last() != Some(Protocol::P2p(pid)) || ma.iter().filter(|p| matches!(p, Protocol::P2p(_))).count() != 1 {
                    return Err(format!("bootstrap {pid}: address {a} must end in /p2p/{pid}"));
                }
                if !network_address_shape(&ma) {
                    return Err(format!("bootstrap {pid}: address {a} isn't an ip4, ip6 or dns address with tcp or udp/quic-v1"));
                }
                if ma.iter().any(|p| matches!(p, Protocol::P2pCircuit)) || !crate::swarm::routable_on_public_network(&ma) {
                    return Err(format!("bootstrap {pid}: address {a} isn't a public address"));
                }
            }
        }
        Ok(())
    }

    /// Every address, each `/…/p2p/<id>` (the form `--bootstrap` takes).
    pub fn addrs(&self) -> Vec<String> {
        self.bootstraps.iter().flat_map(|b| b.addrs.iter().cloned()).collect()
    }

    /// The bootstraps' peer ids.
    pub fn peer_ids(&self) -> Vec<PeerId> {
        self.bootstraps.iter().filter_map(|b| b.peer_id.parse().ok()).collect()
    }

    /// Each bootstrap's region, by peer id.
    pub fn regions(&self) -> HashMap<PeerId, String> {
        self.bootstraps.iter().filter_map(|b| Some((b.peer_id.parse().ok()?, b.region.clone()))).collect()
    }

    /// Add `b` (registry tooling), replacing one with the same peer id.
    pub fn upsert(&mut self, b: Bootstrap) -> Result<(), String> {
        let b = Bootstrap {
            peer_id: b.peer_id.trim().to_string(),
            addrs: b.addrs.iter().map(|a| a.trim().to_string()).filter(|a| !a.is_empty()).collect(),
            region: b.region.trim().to_ascii_lowercase(),
            label: b.label.trim().to_string(),
        };
        match self.bootstraps.iter_mut().find(|x| x.peer_id == b.peer_id) {
            Some(x) => *x = b,
            None => self.bootstraps.push(b),
        }
        self.validate()
    }

    /// Remove the bootstrap with this peer id (registry tooling). Whether one was listed.
    pub fn remove(&mut self, peer_id: &str) -> bool {
        let before = self.bootstraps.len();
        self.bootstraps.retain(|b| b.peer_id != peer_id.trim());
        self.bootstraps.len() != before
    }
}

/// Sign `list` with `key`: the JSON to publish.
pub fn sign(list: &BootstrapList, key: &SigningKey) -> Result<String, String> {
    list.validate()?;
    let bytes = serde_json::to_vec(list).map_err(|e| e.to_string())?;
    let mut msg = DOMAIN.to_vec();
    msg.extend_from_slice(&bytes);
    let env = Envelope {
        list: base64::engine::general_purpose::STANDARD.encode(&bytes),
        signature: hex::encode(key.sign(&msg).to_bytes()),
        key: hex::encode(key.verifying_key().to_bytes()),
    };
    serde_json::to_string_pretty(&env).map_err(|e| e.to_string())
}

/// Read a published list, checking its signature against the `pinned` key (64 hex digits) and every
/// bootstrap in it.
pub fn verify(published: &str, pinned: &str) -> Result<BootstrapList, String> {
    if published.len() > MAX_LIST_BYTES {
        return Err("bootstrap list too large".into());
    }
    let env: Envelope = serde_json::from_str(published).map_err(|e| format!("bootstrap list: {e}"))?;
    if !env.key.eq_ignore_ascii_case(pinned) {
        return Err("bootstrap list signed by another key".into());
    }
    let key: [u8; 32] = hex::decode(pinned).ok().and_then(|b| b.try_into().ok()).ok_or("bad pinned key")?;
    let key = VerifyingKey::from_bytes(&key).map_err(|_| "bad pinned key")?;
    let sig: [u8; 64] = hex::decode(&env.signature).ok().and_then(|b| b.try_into().ok()).ok_or("bad signature")?;
    let bytes = base64::engine::general_purpose::STANDARD.decode(&env.list).map_err(|e| format!("bootstrap list: {e}"))?;
    let mut msg = DOMAIN.to_vec();
    msg.extend_from_slice(&bytes);
    key.verify_strict(&msg, &Signature::from_bytes(&sig)).map_err(|_| "bad signature")?;
    let list: BootstrapList = serde_json::from_slice(&bytes).map_err(|e| format!("bootstrap list: {e}"))?;
    list.validate()?;
    Ok(list)
}

/// A verified list held for this process, with its bootstraps' IP addresses worked out once (review
/// 7 Dec, B3: they were parsed again on every connection event).
#[derive(Debug)]
struct Held {
    list: BootstrapList,
    ips: HashSet<IpAddr>,
}

/// Set `slot` to `list` once (again with the same sequence: nothing).
fn set_once(slot: &OnceLock<Held>, list: BootstrapList) -> Result<(), String> {
    list.validate()?;
    let seq = list.sequence;
    let ips = list_ips(&list);
    match slot.set(Held { list, ips }) {
        Ok(()) => Ok(()),
        Err(_) if slot.get().map(|h| h.list.sequence) == Some(seq) => Ok(()),
        Err(_) => Err("the bootstrap list is already set".into()),
    }
}

/// The signed list this process starts from, set once before any node starts.
static SIGNED: OnceLock<Held> = OnceLock::new();

/// Use `list` as OpenHydra's bootstraps in this process (the agent, after verifying it). Process-wide
/// and set once, before any node starts.
pub fn set_signed(list: BootstrapList) -> Result<(), String> {
    set_once(&SIGNED, list)
}

/// The signed list in use, if any.
pub fn signed() -> Option<&'static BootstrapList> {
    SIGNED.get().map(|h| &h.list)
}

/// The IP addresses of the signed list in use (empty without one).
pub fn signed_ips() -> Option<&'static HashSet<IpAddr>> {
    SIGNED.get().map(|h| &h.ips)
}

/// A verified list known only to keep away from (review 7 Dec, B2): a private or fenced deployment
/// never uses the signed list (never fetches or loads it as its bootstraps), so a bootstrap that
/// exists only in that list was neither fenced off nor dropped from its bootstraps. Set once, before
/// any node starts.
static FENCE_ONLY: OnceLock<Held> = OnceLock::new();

/// Count `list`'s bootstraps (peer ids and IP addresses) as OpenHydra's for keeping away from them
/// only: the fence ([`crate::fence::Fenced::openhydra`]), the bootstraps a private deployment drops
/// ([`crate::relay::without_public_bootstraps`], [`crate::node::is_openhydra_bootstrap`]) and the
/// "through a relay's IP isn't direct" check ([`crate::relay::is_bootstrap_relay_ip`]). The node does
/// not start from or relay through them, and whether it is on the public network is not changed
/// (those follow [`set_signed`] alone). For the agent on a private or fenced deployment, with the
/// cached list it verified (a stale one is fine: a bootstrap it no longer names stays fenced, the
/// side to err on). Process-wide and set once, before any node starts.
pub fn set_fence_only(list: BootstrapList) -> Result<(), String> {
    set_once(&FENCE_ONLY, list)
}

/// The list set with [`set_fence_only`], if any.
pub fn fence_only() -> Option<&'static BootstrapList> {
    FENCE_ONLY.get().map(|h| &h.list)
}

/// The IP addresses of the list set with [`set_fence_only`].
pub fn fence_only_ips() -> Option<&'static HashSet<IpAddr>> {
    FENCE_ONLY.get().map(|h| &h.ips)
}

/// Bootstrap `b`'s region, from the signed list in use.
pub fn region_of(b: &PeerId) -> Option<String> {
    let s = b.to_base58();
    signed()?.bootstraps.iter().find(|x| x.peer_id == s).map(|x| x.region.clone())
}

/// Node `me`'s score for bootstrap `b`: the first 8 bytes of SHA-256(me ‖ b).
fn score(me: &PeerId, b: &PeerId) -> u64 {
    let mut h = Sha256::new();
    h.update(me.to_bytes());
    h.update(b.to_bytes());
    let d = h.finalize();
    u64::from_be_bytes(d[..8].try_into().expect("8 bytes"))
}

/// Of `candidates`, the one node `me` belongs to (rendezvous hashing: the highest
/// [`score`]): spread evenly over a region's nodes, the same choice on every start, and when a
/// bootstrap is added or removed only the nodes that pick (or picked) it move.
pub fn rendezvous_pick(me: &PeerId, candidates: &[PeerId]) -> Option<PeerId> {
    candidates.iter().copied().max_by_key(|b| (score(me, b), b.to_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const US: &str = "12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb";
    const EU: &str = "12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT";

    fn key() -> SigningKey {
        SigningKey::from_bytes(&[9; 32])
    }

    fn pinned() -> String {
        hex::encode(key().verifying_key().to_bytes())
    }

    fn entry(pid: &str, ip: &str, region: &str) -> Bootstrap {
        Bootstrap { peer_id: pid.into(), addrs: vec![format!("/ip4/{ip}/tcp/4001/p2p/{pid}")], region: region.into(), label: String::new() }
    }

    fn list(seq: u64) -> BootstrapList {
        BootstrapList { format: FORMAT, sequence: seq, issued_ms: 1, bootstraps: vec![entry(US, "45.79.190.172", "us"), entry(EU, "172.105.69.49", "eu")] }
    }

    #[test]
    fn only_the_pinned_key_and_untampered_bytes_verify() {
        let l = list(3);
        let published = sign(&l, &key()).unwrap();
        assert_eq!(verify(&published, &pinned()).unwrap(), l);
        let theirs = sign(&l, &SigningKey::from_bytes(&[8; 32])).unwrap();
        assert!(verify(&theirs, &pinned()).is_err());
        let mut forged: serde_json::Value = serde_json::from_str(&theirs).unwrap();
        forged["key"] = pinned().into();
        assert!(verify(&forged.to_string(), &pinned()).is_err());
        // One changed byte in the signed list (a region).
        let mut env: serde_json::Value = serde_json::from_str(&published).unwrap();
        let text = String::from_utf8(base64::engine::general_purpose::STANDARD.decode(env["list"].as_str().unwrap()).unwrap()).unwrap();
        env["list"] = base64::engine::general_purpose::STANDARD.encode(text.replace("\"us\"", "\"eu\"")).into();
        assert!(verify(&env.to_string(), &pinned()).is_err());
        assert!(verify(&"x".repeat(MAX_LIST_BYTES + 1), &pinned()).is_err());
    }

    #[test]
    fn a_seed_list_signature_is_not_a_bootstrap_list_signature() {
        // Same key, another domain: the bytes signed for one can't be presented as the other.
        let bytes = serde_json::to_vec(&list(1)).unwrap();
        let mut msg = b"openhydra/seed-providers/v1\0".to_vec();
        msg.extend_from_slice(&bytes);
        let env = serde_json::json!({
            "list": base64::engine::general_purpose::STANDARD.encode(&bytes),
            "signature": hex::encode(key().sign(&msg).to_bytes()),
            "key": pinned(),
        });
        assert_eq!(verify(&env.to_string(), &pinned()).unwrap_err(), "bad signature");
    }

    #[test]
    fn bad_entries_are_refused() {
        let mut l = list(1);
        l.bootstraps.clear();
        assert!(l.validate().unwrap_err().contains("no bootstrap"), "empty");
        let mut l = list(1);
        l.bootstraps[1].peer_id = US.into();
        assert!(l.validate().unwrap_err().contains("twice"));
        let mut l = list(1);
        l.bootstraps[0].addrs = vec![format!("/ip4/45.79.190.172/tcp/4001/p2p/{EU}")];
        assert!(l.validate().unwrap_err().contains("must end in"), "an address naming another peer");
        let mut l = list(1);
        l.bootstraps[0].addrs = vec![format!("/ip4/192.168.1.2/tcp/4001/p2p/{US}")];
        assert!(l.validate().unwrap_err().contains("public"), "a private address");
        let mut l = list(1);
        l.bootstraps[0].region = "US East".into();
        assert!(l.validate().unwrap_err().contains("region"));
        let mut l = list(1);
        l.bootstraps[0].addrs.clear();
        assert!(l.validate().is_err(), "no address");
        let mut l = list(1);
        l.format = 2;
        assert!(l.validate().is_err());
    }

    /// The four real bootstraps, as the built-in list and the signed list name them (ip4 and ip6,
    /// tcp), and the other dialable shapes.
    fn real_list() -> BootstrapList {
        let mut by_peer: Vec<(String, Vec<String>)> = Vec::new();
        for a in crate::relay::BOOTSTRAP_RELAYS {
            let pid = a.rsplit('/').next().unwrap().to_string();
            match by_peer.iter_mut().find(|(p, _)| *p == pid) {
                Some((_, addrs)) => addrs.push(a.to_string()),
                None => by_peer.push((pid, vec![a.to_string()])),
            }
        }
        let bootstraps = by_peer.into_iter().map(|(peer_id, addrs)| Bootstrap { peer_id, addrs, region: "eu".into(), label: String::new() }).collect();
        BootstrapList { format: FORMAT, sequence: 1, issued_ms: 1, bootstraps }
    }

    /// Review 7 Dec (B1): only network addresses (ip4, ip6 or dns, then tcp or udp/quic-v1, then its
    /// own /p2p) are taken; `/memory`, `/unix` and a bare `/tcp` used to validate.
    #[test]
    fn only_network_addresses_are_taken() {
        let l = real_list();
        assert_eq!(l.bootstraps.len(), 4);
        assert!(l.bootstraps.iter().all(|b| b.addrs.len() == 2));
        l.validate().unwrap();
        let ok = [
            format!("/ip4/45.79.190.172/udp/4001/quic-v1/p2p/{US}"),
            format!("/ip6/2600:3c03::2000:68ff:fe81:55b0/udp/4001/quic-v1/p2p/{US}"),
            format!("/dns4/bootstrap-us.openhydra.co/tcp/4001/p2p/{US}"),
            format!("/dns6/bootstrap-us.openhydra.co/udp/4001/quic-v1/p2p/{US}"),
            format!("/dns/bootstrap-us.openhydra.co/tcp/4001/p2p/{US}"),
        ];
        for a in ok {
            let mut l = list(1);
            l.bootstraps[0].addrs = vec![a.clone()];
            assert_eq!(l.validate(), Ok(()), "{a}");
        }
        let bad = [
            format!("/memory/1/p2p/{US}"),
            format!("/unix/tmp.sock/p2p/{US}"),
            format!("/tcp/4001/p2p/{US}"),
            format!("/udp/4001/quic-v1/p2p/{US}"),
            format!("/p2p/{US}"),
            format!("/ip4/45.79.190.172/p2p/{US}"),
            format!("/ip4/45.79.190.172/udp/4001/p2p/{US}"),
            format!("/ip4/45.79.190.172/udp/4001/quic/p2p/{US}"),
            format!("/ip4/45.79.190.172/tcp/4001/ws/p2p/{US}"),
            format!("/ip4/45.79.190.172/tcp/4001/tcp/4002/p2p/{US}"),
            format!("/dnsaddr/openhydra.co/p2p/{US}"),
        ];
        for a in bad {
            let mut l = list(1);
            l.bootstraps[0].addrs = vec![a.clone()];
            assert!(l.validate().is_err(), "{a} must be refused");
        }
    }

    /// Review 7 Dec (B3): a list's IPs are worked out once, from its addresses.
    #[test]
    fn a_lists_ips_are_its_addresses_ips() {
        let ips = list_ips(&real_list());
        assert_eq!(ips.len(), 8);
        assert!(ips.contains(&"85.209.48.209".parse().unwrap()));
        assert!(ips.contains(&"2a03:4000:41:ed1:384a:c3ff:fef1:2c58".parse().unwrap()));
        let mut l = list(1);
        l.bootstraps[0].addrs = vec![format!("/dns4/bootstrap-us.openhydra.co/tcp/4001/p2p/{US}")];
        assert_eq!(list_ips(&l), ["172.105.69.49".parse().unwrap()].into_iter().collect(), "names aren't resolved");
    }

    #[test]
    fn upsert_and_remove_edit_the_working_list() {
        let mut l = BootstrapList::empty();
        l.upsert(entry(US, "45.79.190.172", " US ")).unwrap();
        assert_eq!(l.bootstraps[0].region, "us");
        l.upsert(entry(US, "45.79.190.173", "us")).unwrap();
        assert_eq!(l.bootstraps.len(), 1);
        assert!(l.bootstraps[0].addrs[0].contains("45.79.190.173"));
        assert!(l.remove(US) && !l.remove(US));
    }

    #[test]
    fn rendezvous_spreads_nodes_and_moves_only_those_of_a_removed_bootstrap() {
        let bs: Vec<PeerId> = (0..3).map(|_| PeerId::random()).collect();
        let nodes: Vec<PeerId> = (0..3000).map(|_| PeerId::random()).collect();
        let mut counts = HashMap::new();
        for n in &nodes {
            *counts.entry(rendezvous_pick(n, &bs).unwrap()).or_insert(0usize) += 1;
        }
        for b in &bs {
            let c = counts[b];
            assert!((800..=1200).contains(&c), "about a third each, got {c}");
        }
        // Drop one: only its nodes move; everyone else keeps their pick.
        let two = &bs[..2];
        for n in &nodes {
            let before = rendezvous_pick(n, &bs).unwrap();
            let after = rendezvous_pick(n, two).unwrap();
            if before != bs[2] {
                assert_eq!(before, after);
            }
        }
        // The same every time.
        assert_eq!(rendezvous_pick(&nodes[0], &bs), rendezvous_pick(&nodes[0], &bs));
        assert_eq!(rendezvous_pick(&nodes[0], &[]), None);
    }
}
