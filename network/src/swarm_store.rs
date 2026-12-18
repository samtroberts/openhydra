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

//! Sealed private-swarm blobs as a bootstrap (or a member) keeps them (2 Dec 2026; reworked for the
//! fix plan's workstream E the same day).
//!
//! A slot is (tag, uploader, kind, part, via): each uploader has its own, so one member can't displace
//! another's advert or the owner's revocation list, and each part of a long list has its own. The
//! newest `issued_at_ms` wins a slot. A bootstrap can't read a blob ([`crate::swarm_blob`]), so it
//! keeps any kind from 1 to [`crate::swarm_blob::MAX_KIND`] and bounds what it keeps by shape and count
//! only, with a policy per kind (age limit, answer priority) and a default for kinds it doesn't know.
//!
//! Bounds, so no one sender fills the store for everyone (review 2 Dec, F15/F18):
//! - per uploader network (an IPv4 address, an IPv6 /48, or all relayed peers together): slots,
//!   bytes and tags, with room for an office of 100 desktops behind one address;
//! - per uploader: slots and bytes;
//! - per tag: slots;
//! - copies from peer bootstraps: half the store at most, a quarter per source bootstrap, and tags per
//!   source; direct uploads keep the rest;
//! - in all: tags and bytes.
//!
//! Answers are fair (F16): in rounds of one blob per uploader per kind, key sets and lists before
//! other kinds and adverts last; dates count as at most the time the blob arrived, so a future-dated
//! blob can't jump the queue. Answers page by a cursor, and can be limited to some
//! uploaders (members read old-secret tags from the owner's nodes only).
//!
//! Blobs heard from a peer bootstrap are copies: kept and answered like the others, never handed on
//! (the bootstraps are a full mesh, so one hop reaches every one). A peer bootstrap reads only what
//! changed since its last pass ([`SyncCursor`]). The store can be saved and loaded ([`SwarmStore::save`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::swarm_blob::{SealedBlob, KIND_ADVERT, KIND_KEYSET, KIND_PROVIDER_LOCATOR, KIND_REVOCATIONS};

pub const ADVERT_TTL_MS: u64 = crate::swarm_blob::ADVERT_MAX_AGE_MS;
/// A provider's locator: no longer than it can be used (Phase 3, 7 Dec 2026). One slot per
/// provider per tag, as every kind has, so a provider re-sending it replaces its own and nobody else's.
pub const PROVIDER_LOCATOR_TTL_MS: u64 = crate::swarm_blob::PROVIDER_LOCATOR_MAX_LIFE_MS;
/// Every kind but adverts: lists, key sets, notices, locators, catalogues, and kinds not known yet.
pub const LIST_TTL_MS: u64 = 24 * 3600 * 1000;
/// A blob dated further ahead than this of the receiver's clock is refused.
pub const MAX_FUTURE_MS: u64 = 300_000;
pub const MAX_SLOTS_PER_TAG: usize = 1024;
pub const MAX_TAGS: usize = 4096;
pub const MAX_TOTAL_BYTES: usize = 32 * 1024 * 1024;
/// Copies from peer bootstraps take at most this much of the store, and one source a quarter of it.
pub const MAX_COPY_BYTES: usize = MAX_TOTAL_BYTES / 2;
pub const MAX_BYTES_PER_SOURCE: usize = MAX_TOTAL_BYTES / 4;
pub const MAX_TAGS_PER_SOURCE: usize = MAX_TAGS / 4;
/// One uploader network across all tags: room for an office of 100 desktops behind one address, each
/// in a few swarms; eight such networks fill half the store at most.
pub const MAX_SLOTS_PER_NETWORK: usize = 2048;
pub const MAX_BYTES_PER_NETWORK: usize = 2 * 1024 * 1024;
pub const MAX_TAGS_PER_NETWORK: usize = 256;
/// One uploader: an owner files lists in parts under its current and old tags, in a few swarms.
pub const MAX_SLOTS_PER_PEER: usize = 512;
pub const MAX_BYTES_PER_PEER: usize = 1024 * 1024;
/// The network all relayed peers share (their address as a bootstrap sees it is the relay's).
pub const RELAYED_NETWORK: &str = "relayed";
/// Tags one query may ask for (a member reads its current tag and up to 16 old ones, in a few
/// swarms), uploaders it may limit to, and what one answer carries at most.
pub const MAX_TAGS_PER_QUERY: usize = 64;
pub const MAX_UPLOADERS_PER_QUERY: usize = 16;
pub const MAX_BLOBS_PER_REPLY: usize = 128;
/// What one answer or sync page carries at most (review 2 Dec: a page of 32 blobs could pass the
/// 1 MiB reply cap, and the reader then refused every pass).
pub const MAX_REPLY_BYTES: usize = 512 * 1024;
/// Blobs per page of a peer bootstrap's sync, at most (and at most [`MAX_REPLY_BYTES`]).
pub const SYNC_PAGE: usize = 32;
/// What a stored slot costs beyond its blob's strings (the keys, the five indexes, the
/// allocations). Review 2 Dec measured about 4× the strings for typical blobs and about 2× more than
/// 400 for tiny ones (F52): counted at 800.
const SLOT_OVERHEAD: usize = 800;

/// A slot: (tag, uploader, kind, part, via) — `via` empty for a direct upload, else the peer
/// bootstrap a copy came from. Copies are kept per source (review 2 Dec: a peer bootstrap could
/// otherwise put a future-dated junk copy in a provider's slot and keep its real advert out); readers
/// open each and take what verifies.
type Key = (String, String, u8, u16, String);

#[derive(Debug, Clone)]
struct Stored {
    blob: SealedBlob,
    network: String,
    /// When it arrived here (unix ms): its date for ordering is at most this.
    received_ms: u64,
    expires_ms: u64,
    /// Its place in the order of direct uploads (for a peer bootstrap's incremental sync); 0 for copies.
    seq: u64,
}

impl Stored {
    fn order_ms(&self) -> u64 {
        self.blob.issued_at_ms.min(self.received_ms)
    }
}

/// Why a blob wasn't kept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PutError {
    Malformed(String),
    /// Uploaded by someone other than the peer it names.
    NotTheUploader,
    /// Dated too far ahead, or older than what the slot holds.
    Stale,
    /// A bound is reached (tags, slots, bytes, the network's or uploader's share).
    Full(&'static str),
}

impl std::fmt::Display for PutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PutError::Malformed(m) => write!(f, "malformed: {m}"),
            PutError::NotTheUploader => f.write_str("not the uploader"),
            PutError::Stale => f.write_str("stale"),
            PutError::Full(what) => write!(f, "full: {what}"),
        }
    }
}

/// Counts under one name (a network, an uploader, a source bootstrap).
#[derive(Debug, Default, Clone)]
struct Share {
    slots: usize,
    bytes: usize,
    /// Slots per tag, for the tag bound.
    tags: HashMap<String, usize>,
}

impl Share {
    fn add(&mut self, tag: &str, bytes: usize) {
        self.slots += 1;
        self.bytes += bytes;
        *self.tags.entry(tag.to_string()).or_insert(0) += 1;
    }
    fn sub(&mut self, tag: &str, bytes: usize) {
        self.slots -= 1;
        self.bytes -= bytes;
        if let Some(n) = self.tags.get_mut(tag) {
            *n -= 1;
            if *n == 0 {
                self.tags.remove(tag);
            }
        }
    }
    fn is_empty(&self) -> bool {
        self.slots == 0
    }
}

/// The blobs of many swarms, in slot order, with indexes by expiry and by upload order.
#[derive(Debug)]
pub struct SwarmStore {
    slots: BTreeMap<Key, Stored>,
    by_expiry: BTreeSet<(u64, Key)>,
    by_seq: BTreeMap<u64, Key>,
    per_tag: HashMap<String, usize>,
    per_network: HashMap<String, Share>,
    per_peer: HashMap<String, Share>,
    per_source: HashMap<String, Share>,
    bytes: usize,
    copy_bytes: usize,
    next_seq: u64,
    /// Names this store's upload order: a new one after a restart, so a peer bootstrap's cursor into
    /// the old order reads from the start again.
    id: u64,
    changed: bool,
}

impl Default for SwarmStore {
    fn default() -> Self {
        Self::new()
    }
}

/// How long a kind is kept: adverts are re-sent every 2 minutes and taken for 10; providers'
/// locators for their life at most (an hour, re-sent every 10 minutes: Phase 3, 7 Dec 2026);
/// everything else (lists, key sets, notices, owner locators, catalogues, and kinds this build
/// doesn't know) for a day unless sent again.
fn ttl(kind: u8) -> u64 {
    match kind {
        KIND_ADVERT => ADVERT_TTL_MS,
        KIND_PROVIDER_LOCATOR => PROVIDER_LOCATOR_TTL_MS,
        _ => LIST_TTL_MS,
    }
}

fn cost(blob: &SealedBlob, network: &str, via: &str) -> usize {
    blob.size() + network.len() + via.len() + SLOT_OVERHEAD
}

fn wire_size(blob: &SealedBlob, network: &str) -> usize {
    blob.size() + network.len() + 128
}

fn dec(map: &mut HashMap<String, Share>, name: &str, tag: &str, bytes: usize) {
    if let Some(s) = map.get_mut(name) {
        s.sub(tag, bytes);
        if s.is_empty() {
            map.remove(name);
        }
    }
}

impl SwarmStore {
    pub fn new() -> Self {
        SwarmStore {
            slots: BTreeMap::new(),
            by_expiry: BTreeSet::new(),
            by_seq: BTreeMap::new(),
            per_tag: HashMap::new(),
            per_network: HashMap::new(),
            per_peer: HashMap::new(),
            per_source: HashMap::new(),
            bytes: 0,
            copy_bytes: 0,
            next_seq: 1,
            id: rand::random::<u64>() | 1,
            changed: false,
        }
    }

    /// Keep `blob`, uploaded by `from` (a peer id) on `network`. A direct upload must be the
    /// uploader's own; a copy from a peer bootstrap (`direct` false) carries its original uploader and
    /// is kept apart, per that bootstrap (`from`).
    pub fn put(&mut self, blob: SealedBlob, from: &str, network: &str, direct: bool, now_ms: u64) -> Result<(), PutError> {
        self.put_received(blob, from, network, direct, now_ms, now_ms)
    }

    fn put_received(&mut self, blob: SealedBlob, from: &str, network: &str, direct: bool, now_ms: u64, received_ms: u64) -> Result<(), PutError> {
        blob.check_shape().map_err(|e| PutError::Malformed(e.to_string()))?;
        if direct && blob.uploader != from {
            return Err(PutError::NotTheUploader);
        }
        if blob.issued_at_ms > now_ms.saturating_add(MAX_FUTURE_MS) || blob.issued_at_ms.saturating_add(ttl(blob.kind)) <= now_ms {
            return Err(PutError::Stale);
        }
        let via = if direct { String::new() } else { from.to_string() };
        let key: Key = (blob.tag.clone(), blob.uploader.clone(), blob.kind, blob.part, via.clone());
        let held = self.slots.get(&key).map(|s| (s.blob.issued_at_ms, cost(&s.blob, &s.network, &via), s.network.clone()));
        if let Some((at, _, _)) = &held {
            if blob.issued_at_ms <= *at {
                return Err(PutError::Stale);
            }
        } else {
            if !self.per_tag.contains_key(&blob.tag) && self.per_tag.len() >= MAX_TAGS {
                return Err(PutError::Full("tags"));
            }
            if self.per_tag.get(&blob.tag).copied().unwrap_or(0) >= MAX_SLOTS_PER_TAG {
                return Err(PutError::Full("slots for this tag"));
            }
        }
        let new_cost = cost(&blob, network, &via);
        let freed = held.as_ref().map_or(0, |(_, c, _)| *c);
        if self.bytes - freed + new_cost > MAX_TOTAL_BYTES {
            return Err(PutError::Full("bytes"));
        }
        // The shares, counted as if the slot held now were gone (a replace frees its own room).
        let fits = |share: Option<&Share>, slots: usize, bytes: usize, tags: usize, same_owner: bool| -> Option<&'static str> {
            let (n, b, ntags, has_tag) = share.map_or((0, 0, 0, false), |s| (s.slots, s.bytes, s.tags.len(), s.tags.contains_key(&blob.tag)));
            // The slot held now is this owner's and in this tag: replacing it frees its room.
            let (n, b) = if same_owner { (n - 1, b - freed) } else { (n, b) };
            if n + 1 > slots {
                return Some("slots");
            }
            if b + new_cost > bytes {
                return Some("bytes");
            }
            if !has_tag && ntags + 1 > tags {
                return Some("tags");
            }
            None
        };
        if direct {
            let same_net = held.as_ref().is_some_and(|(_, _, n)| n == network);
            if let Some(what) = fits(self.per_network.get(network), MAX_SLOTS_PER_NETWORK, MAX_BYTES_PER_NETWORK, MAX_TAGS_PER_NETWORK, same_net) {
                return Err(PutError::Full(match what {
                    "slots" => "slots for this network",
                    "bytes" => "bytes for this network",
                    _ => "tags for this network",
                }));
            }
            if let Some(what) = fits(self.per_peer.get(&blob.uploader), MAX_SLOTS_PER_PEER, MAX_BYTES_PER_PEER, usize::MAX, held.is_some()) {
                return Err(PutError::Full(if what == "slots" { "slots for this uploader" } else { "bytes for this uploader" }));
            }
        } else {
            if self.copy_bytes - freed + new_cost > MAX_COPY_BYTES {
                return Err(PutError::Full("bytes for copies"));
            }
            if let Some(what) = fits(self.per_source.get(&via), usize::MAX, MAX_BYTES_PER_SOURCE, MAX_TAGS_PER_SOURCE, held.is_some()) {
                return Err(PutError::Full(if what == "bytes" { "bytes for this source" } else { "tags for this source" }));
            }
        }
        if held.is_some() {
            self.remove(&key);
        }
        let expires_ms = blob.issued_at_ms.saturating_add(ttl(blob.kind));
        self.bytes += new_cost;
        *self.per_tag.entry(blob.tag.clone()).or_insert(0) += 1;
        let seq = if direct {
            self.per_network.entry(network.to_string()).or_default().add(&blob.tag, new_cost);
            self.per_peer.entry(blob.uploader.clone()).or_default().add(&blob.tag, new_cost);
            let seq = self.next_seq;
            self.next_seq += 1;
            self.by_seq.insert(seq, key.clone());
            seq
        } else {
            self.copy_bytes += new_cost;
            self.per_source.entry(via.clone()).or_default().add(&blob.tag, new_cost);
            0
        };
        self.by_expiry.insert((expires_ms, key.clone()));
        self.slots.insert(key, Stored { blob, network: network.to_string(), received_ms: received_ms.min(now_ms), expires_ms, seq });
        self.changed = true;
        Ok(())
    }

    fn remove(&mut self, key: &Key) {
        let Some(s) = self.slots.remove(key) else { return };
        self.by_expiry.remove(&(s.expires_ms, key.clone()));
        let c = cost(&s.blob, &s.network, &key.4);
        self.bytes -= c;
        if let Some(n) = self.per_tag.get_mut(&key.0) {
            *n -= 1;
            if *n == 0 {
                self.per_tag.remove(&key.0);
            }
        }
        if key.4.is_empty() {
            self.by_seq.remove(&s.seq);
            dec(&mut self.per_network, &s.network, &key.0, c);
            dec(&mut self.per_peer, &key.1, &key.0, c);
        } else {
            self.copy_bytes -= c;
            dec(&mut self.per_source, &key.4, &key.0, c);
        }
        self.changed = true;
    }

    /// The fresh blobs filed under `tags` (at most [`MAX_TAGS_PER_QUERY`] read, duplicates once),
    /// from `uploaders` only when that isn't empty (at most [`MAX_UPLOADERS_PER_QUERY`]), in fair
    /// order, starting after `after`; at most [`MAX_BLOBS_PER_REPLY`] blobs and [`MAX_REPLY_BYTES`].
    /// Returns them and, when more are left, where the next page starts.
    pub fn get(&self, tags: &[String], uploaders: &[String], after: Option<&GetCursor>, now_ms: u64) -> (Vec<SealedBlob>, Option<GetCursor>) {
        let mut seen = std::collections::HashSet::new();
        let tags: Vec<&String> = tags.iter().filter(|t| seen.insert(t.as_str())).take(MAX_TAGS_PER_QUERY).collect();
        let only: Vec<&String> = uploaders.iter().take(MAX_UPLOADERS_PER_QUERY).collect();
        let first = after.and_then(|c| tags.iter().position(|t| **t == c.tag)).unwrap_or(0);
        let mut out = Vec::new();
        let mut size = 0usize;
        for (i, tag) in tags.iter().enumerate().skip(first) {
            let skip = if i == first { after.map_or(0, |c| c.offset as usize) } else { 0 };
            for (n, s) in self.fair_order(tag, &only, now_ms).into_iter().enumerate().skip(skip) {
                let w = wire_size(&s.blob, "");
                if out.len() >= MAX_BLOBS_PER_REPLY || (!out.is_empty() && size + w > MAX_REPLY_BYTES) {
                    return (out, Some(GetCursor { tag: (*tag).clone(), offset: n as u32 }));
                }
                size += w;
                out.push(s.blob.clone());
            }
        }
        (out, None)
    }

    /// One tag's fresh slots in answer order (F16, fix plan E): in rounds, each round taking one
    /// blob per uploader per kind (the uploader's lowest part not yet taken), key sets first, then
    /// revocation lists, then other kinds (notices, later kinds) by number, adverts last; within a
    /// kind, uploaders by their newest blob of it (dates count as at most their arrival). So every
    /// uploader's key set and the first part of every list come before any advert, an owner's later
    /// parts come before anyone's second advert, and an uploader with many blobs of a kind (junk
    /// parts) gets one place per round like everyone else, never a run of them.
    fn fair_order(&self, tag: &str, only: &[&String], now_ms: u64) -> Vec<&Stored> {
        let lo: Key = (tag.to_string(), String::new(), 0, 0, String::new());
        let mut groups: BTreeMap<(u8, &str), Vec<&Stored>> = BTreeMap::new();
        for (k, s) in self.slots.range(lo..).take_while(|(k, _)| k.0 == tag) {
            if s.expires_ms > now_ms && (only.is_empty() || only.iter().any(|u| **u == k.1)) {
                groups.entry((s.blob.kind, s.blob.uploader.as_str())).or_default().push(s);
            }
        }
        // Key sets, then lists, then the other kinds by number, adverts last.
        let rank = |kind: u8| match kind {
            KIND_KEYSET => 0u16,
            KIND_REVOCATIONS => 1,
            KIND_ADVERT => u16::MAX,
            k => 2 + k as u16,
        };
        let mut groups: Vec<((u8, &str), Vec<&Stored>)> = groups
            .into_iter()
            .map(|(key, mut v)| {
                // Parts in order; a part held from more than one source, newest first.
                v.sort_by(|a, b| a.blob.part.cmp(&b.blob.part).then(b.order_ms().cmp(&a.order_ms())));
                (key, v)
            })
            .collect();
        let newest = |v: &[&Stored]| v.iter().map(|s| s.order_ms()).max().unwrap_or(0);
        groups.sort_by(|(a, av), (b, bv)| rank(a.0).cmp(&rank(b.0)).then(newest(bv).cmp(&newest(av))).then(a.1.cmp(b.1)));
        let longest = groups.iter().map(|(_, v)| v.len()).max().unwrap_or(0);
        let mut out = Vec::new();
        for round in 0..longest {
            for (_, v) in &groups {
                if let Some(s) = v.get(round) {
                    out.push(*s);
                }
            }
        }
        out
    }

    /// Drop what has aged out. Returns how many went.
    pub fn expire(&mut self, now_ms: u64) -> usize {
        let gone: Vec<Key> = self.by_expiry.iter().take_while(|(at, _)| *at <= now_ms).map(|(_, k)| k.clone()).collect();
        for k in &gone {
            self.remove(k);
        }
        gone.len()
    }

    /// A page of the blobs uploaded here directly since `after` (for a peer bootstrap), each with
    /// its uploader's network, in upload order; and the cursor to ask from next time, which also says
    /// whether more is left now. A cursor into another store's order (this store was restarted)
    /// starts from the beginning.
    pub fn sync_page(&self, after: Option<&SyncCursor>, now_ms: u64) -> (Vec<(SealedBlob, String)>, SyncCursor) {
        let from = after.filter(|c| c.store == self.id).map_or(0, |c| c.seq);
        let mut page = Vec::new();
        let mut size = 0usize;
        let mut last = from;
        let mut more = false;
        for (seq, k) in self.by_seq.range(from + 1..) {
            let Some(s) = self.slots.get(k) else { continue };
            if s.expires_ms <= now_ms {
                last = *seq;
                continue;
            }
            let w = wire_size(&s.blob, &s.network);
            if page.len() >= SYNC_PAGE || (!page.is_empty() && size + w > MAX_REPLY_BYTES) {
                more = true;
                break;
            }
            size += w;
            page.push((s.blob.clone(), s.network.clone()));
            last = *seq;
        }
        (page, SyncCursor { store: self.id, seq: last, more })
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Whether anything changed since the last call (for saving it).
    pub fn take_changed(&mut self) -> bool {
        std::mem::take(&mut self.changed)
    }

    /// The store as bytes to save (fix plan D8): every slot with its network, source and arrival.
    pub fn save(&self) -> Vec<u8> {
        let slots: Vec<SavedSlot> = self
            .slots
            .iter()
            .map(|(k, s)| SavedSlot { blob: s.blob.clone(), network: s.network.clone(), via: k.4.clone(), received_ms: s.received_ms })
            .collect();
        serde_json::to_vec(&SavedStore { version: 1, slots }).unwrap_or_default()
    }

    /// A store from [`save`](Self::save)d bytes: each blob put again, so whatever is malformed, aged
    /// out or over a bound by now is left out. Unreadable bytes give an empty store.
    pub fn load(bytes: &[u8], now_ms: u64) -> Self {
        let mut st = SwarmStore::new();
        let Ok(saved) = serde_json::from_slice::<SavedStore>(bytes) else { return st };
        if saved.version != 1 {
            return st;
        }
        let mut slots = saved.slots;
        // In arrival order, so the upload order (and a replace's newest-wins) is kept.
        slots.sort_by_key(|s| s.received_ms);
        for s in slots {
            let direct = s.via.is_empty();
            let from = if direct { s.blob.uploader.clone() } else { s.via.clone() };
            let _ = st.put_received(s.blob, &from, &s.network, direct, now_ms, s.received_ms);
        }
        st.changed = false;
        st
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SavedSlot {
    blob: SealedBlob,
    network: String,
    #[serde(default)]
    via: String,
    received_ms: u64,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SavedStore {
    version: u32,
    slots: Vec<SavedSlot>,
}

/// Where a paged answer continues: the tag, and how many of its blobs (in answer order) were sent.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GetCursor {
    pub tag: String,
    pub offset: u32,
}

/// How far a peer bootstrap has read a store's direct uploads: the store (a new one after a
/// restart), the last upload read, and whether more was left when it was handed out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SyncCursor {
    pub store: u64,
    pub seq: u64,
    #[serde(default)]
    pub more: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::swarm_blob::{generate_swarm_secret, seal_blob, seal_blob_part, swarm_keys, KIND_KEYSET, KIND_REVOCATIONS};

    const NOW: u64 = 1_750_000_000_000;

    fn peer() -> libp2p::PeerId {
        libp2p::identity::Keypair::generate_ed25519().public().to_peer_id()
    }

    fn blob(tag_secret: &[u8; 32], who: &libp2p::PeerId, kind: u8, at: u64) -> SealedBlob {
        seal_blob(&swarm_keys(tag_secret, 1, &"ab".repeat(32)), kind, who, at, b"x").unwrap()
    }

    fn sized(tag_secret: &[u8; 32], who: &libp2p::PeerId, kind: u8, at: u64, len: usize) -> SealedBlob {
        seal_blob(&swarm_keys(tag_secret, 1, &"ab".repeat(32)), kind, who, at, &vec![7u8; len]).unwrap()
    }

    fn all(st: &SwarmStore, tag: &str, now: u64) -> Vec<SealedBlob> {
        let mut out = Vec::new();
        let mut after = None;
        loop {
            let (page, next) = st.get(&[tag.to_string()], &[], after.as_ref(), now);
            out.extend(page);
            match next {
                Some(c) => after = Some(c),
                None => return out,
            }
        }
    }

    #[test]
    fn a_slot_is_the_uploaders_own_and_newest_wins() {
        let mut st = SwarmStore::default();
        let secret = generate_swarm_secret();
        let (a, b) = (peer(), peer());
        let b1 = blob(&secret, &a, KIND_ADVERT, NOW);
        // Only its uploader may put it directly.
        assert_eq!(st.put(b1.clone(), &b.to_string(), "n1", true, NOW), Err(PutError::NotTheUploader));
        st.put(b1.clone(), &a.to_string(), "n1", true, NOW).unwrap();
        // B's blobs don't touch A's slot.
        st.put(blob(&secret, &b, KIND_ADVERT, NOW + 5), &b.to_string(), "n2", true, NOW).unwrap();
        st.put(blob(&secret, &b, KIND_REVOCATIONS, NOW + 9), &b.to_string(), "n2", true, NOW).unwrap();
        assert_eq!(all(&st, &b1.tag, NOW).len(), 3);
        // An older one for A's slot: refused; a newer one replaces it.
        assert_eq!(st.put(blob(&secret, &a, KIND_ADVERT, NOW - 1), &a.to_string(), "n1", true, NOW), Err(PutError::Stale));
        st.put(blob(&secret, &a, KIND_ADVERT, NOW + 1), &a.to_string(), "n1", true, NOW + 1).unwrap();
        assert_eq!(st.len(), 3);
        // Too far ahead: refused.
        assert_eq!(st.put(blob(&secret, &a, KIND_ADVERT, NOW + MAX_FUTURE_MS + 10), &a.to_string(), "n1", true, NOW), Err(PutError::Stale));
    }

    #[test]
    fn adverts_age_out_before_lists() {
        let mut st = SwarmStore::default();
        let secret = generate_swarm_secret();
        let a = peer();
        let ad = blob(&secret, &a, KIND_ADVERT, NOW);
        st.put(ad.clone(), &a.to_string(), "n", true, NOW).unwrap();
        st.put(blob(&secret, &a, KIND_REVOCATIONS, NOW), &a.to_string(), "n", true, NOW).unwrap();
        assert_eq!(all(&st, &ad.tag, NOW + ADVERT_TTL_MS).len(), 1, "the advert is past its time");
        assert_eq!(st.expire(NOW + ADVERT_TTL_MS), 1);
        assert_eq!(st.expire(NOW + LIST_TTL_MS), 1);
        assert_eq!((st.len(), st.bytes()), (0, 0));
        assert!(st.per_network.is_empty() && st.per_peer.is_empty() && st.per_tag.is_empty() && st.by_seq.is_empty());
    }

    /// Phase 3 (7 Dec 2026): a provider's locator is kept, one per provider (its newest replaces
    /// its own, never another's), answered by the provider's peer id, and goes after its hour while
    /// lists stay their day.
    #[test]
    fn provider_locators_are_kept_one_per_provider_for_their_life() {
        use crate::swarm_blob::KIND_PROVIDER_LOCATOR;
        let mut st = SwarmStore::default();
        let secret = generate_swarm_secret();
        let (a, b) = (peer(), peer());
        let first = blob(&secret, &a, KIND_PROVIDER_LOCATOR, NOW);
        let tag = first.tag.clone();
        st.put(first, &a.to_string(), "n1", true, NOW).unwrap();
        st.put(blob(&secret, &b, KIND_PROVIDER_LOCATOR, NOW), &b.to_string(), "n2", true, NOW).unwrap();
        st.put(blob(&secret, &a, KIND_REVOCATIONS, NOW), &a.to_string(), "n1", true, NOW).unwrap();
        // A's newer locator replaces A's, not B's; an older one is refused.
        st.put(blob(&secret, &a, KIND_PROVIDER_LOCATOR, NOW + 10), &a.to_string(), "n1", true, NOW + 10).unwrap();
        assert_eq!(st.put(blob(&secret, &a, KIND_PROVIDER_LOCATOR, NOW + 5), &a.to_string(), "n1", true, NOW + 10), Err(PutError::Stale));
        let located: Vec<SealedBlob> = all(&st, &tag, NOW + 10).into_iter().filter(|x| x.kind == KIND_PROVIDER_LOCATOR).collect();
        assert_eq!(located.len(), 2);
        assert!(located.iter().any(|x| x.uploader == a.to_string() && x.issued_at_ms == NOW + 10));
        // Found by the provider's peer id.
        let (only_a, _) = st.get(std::slice::from_ref(&tag), &[a.to_string()], None, NOW + 10);
        assert!(only_a.iter().all(|x| x.uploader == a.to_string()) && only_a.iter().any(|x| x.kind == KIND_PROVIDER_LOCATOR));
        // Gone after their life; the list stays.
        assert_eq!(st.expire(NOW + PROVIDER_LOCATOR_TTL_MS + 10), 2);
        assert_eq!(all(&st, &tag, NOW + PROVIDER_LOCATOR_TTL_MS + 10).iter().map(|x| x.kind).collect::<Vec<_>>(), vec![KIND_REVOCATIONS]);
        const { assert!(PROVIDER_LOCATOR_TTL_MS < LIST_TTL_MS && PROVIDER_LOCATOR_TTL_MS > ADVERT_TTL_MS) };
    }

    /// Fix plan D7: a bootstrap keeps kinds it doesn't know (a later release's), and each part of a
    /// long list has a slot of its own; a kind or part out of range is refused.
    #[test]
    fn unknown_kinds_and_list_parts_are_kept() {
        let mut st = SwarmStore::default();
        let secret = generate_swarm_secret();
        let keys = swarm_keys(&secret, 1, &"ab".repeat(32));
        let o = peer();
        for part in 0..3 {
            st.put(seal_blob_part(&keys, KIND_REVOCATIONS, part, 3, &o, NOW, b"p").unwrap(), &o.to_string(), "n", true, NOW).unwrap();
        }
        st.put(seal_blob(&keys, 20, &o, NOW, b"later").unwrap(), &o.to_string(), "n", true, NOW).unwrap();
        let got = all(&st, &keys.tag, NOW);
        assert_eq!(got.len(), 4);
        let parts: Vec<u16> = got.iter().filter(|b| b.kind == KIND_REVOCATIONS).map(|b| b.part).collect();
        assert_eq!(parts, vec![0, 1, 2], "parts in order");
        let mut bad = seal_blob(&keys, KIND_ADVERT, &o, NOW, b"x").unwrap();
        bad.kind = crate::swarm_blob::MAX_KIND + 1;
        assert!(matches!(st.put(bad.clone(), &o.to_string(), "n", true, NOW), Err(PutError::Malformed(_))));
        bad.kind = KIND_ADVERT;
        bad.part = 1;
        assert!(matches!(st.put(bad, &o.to_string(), "n", true, NOW), Err(PutError::Malformed(_))), "part 1 of 1");
    }

    /// One network fills only its own share; another can still put.
    #[test]
    fn one_network_fills_only_its_share() {
        let mut st = SwarmStore::default();
        let secrets: Vec<[u8; 32]> = (0..16).map(|_| generate_swarm_secret()).collect();
        let mut i = 0;
        let err = loop {
            let p = peer();
            match st.put(blob(&secrets[i % 16], &p, KIND_ADVERT, NOW), &p.to_string(), "203.0.113.9", true, NOW) {
                Ok(()) => i += 1,
                Err(e) => break e,
            }
            assert!(i <= MAX_SLOTS_PER_NETWORK);
        };
        assert!(matches!(err, PutError::Full(w) if w.ends_with("this network")), "{err:?}");
        let s = &st.per_network["203.0.113.9"];
        assert!(s.slots <= MAX_SLOTS_PER_NETWORK && s.bytes <= MAX_BYTES_PER_NETWORK);
        let p = peer();
        st.put(blob(&secrets[0], &p, KIND_ADVERT, NOW), &p.to_string(), "198.51.100.1", true, NOW).unwrap();
    }

    /// One network may open only so many tags (else a flood of fresh tags locks every new swarm out).
    #[test]
    fn one_network_opens_only_so_many_tags() {
        let mut st = SwarmStore::default();
        for _ in 0..MAX_TAGS_PER_NETWORK {
            let p = peer();
            st.put(blob(&generate_swarm_secret(), &p, KIND_ADVERT, NOW), &p.to_string(), "n", true, NOW).unwrap();
        }
        let p = peer();
        assert_eq!(
            st.put(blob(&generate_swarm_secret(), &p, KIND_ADVERT, NOW), &p.to_string(), "n", true, NOW),
            Err(PutError::Full("tags for this network"))
        );
        // A tag it already has is fine.
        let held = st.slots.keys().next().unwrap().0.clone();
        let q = peer();
        let mut b = blob(&generate_swarm_secret(), &q, KIND_ADVERT, NOW);
        b.tag = held;
        st.put(b, &q.to_string(), "n", true, NOW).unwrap();
    }

    /// One uploader fills only its own share.
    #[test]
    fn one_uploader_fills_only_its_share() {
        let mut st = SwarmStore::default();
        let o = peer();
        let secret = generate_swarm_secret();
        let keys = swarm_keys(&secret, 1, &"ab".repeat(32));
        let mut n = 0u16;
        let err = loop {
            let b = seal_blob_part(&keys, 1 + (n / 64) as u8 % 32, n % 64, 64, &o, NOW, b"p").unwrap();
            match st.put(b, &o.to_string(), &format!("net{n}"), true, NOW) {
                Ok(()) => n += 1,
                Err(e) => break e,
            }
        };
        assert_eq!(err, PutError::Full("slots for this uploader"));
        assert_eq!(n as usize, MAX_SLOTS_PER_PEER);
    }

    /// Review 2 Dec (H1): a slot re-put from another network counts against that network, and leaves
    /// the first.
    #[test]
    fn a_replace_from_another_network_moves_the_count() {
        let mut st = SwarmStore::default();
        let (p, s) = (peer(), generate_swarm_secret());
        st.put(blob(&s, &p, KIND_ADVERT, NOW), &p.to_string(), "A", true, NOW).unwrap();
        st.put(blob(&s, &p, KIND_ADVERT, NOW + 1), &p.to_string(), "B", true, NOW).unwrap();
        assert!(!st.per_network.contains_key("A"));
        assert_eq!(st.per_network["B"].slots, 1);
        assert_eq!(st.per_peer[&p.to_string()].slots, 1);
    }

    /// Fix plan E: eight networks flooding with the largest blobs leave room for a new swarm.
    #[test]
    fn eight_flooding_networks_leave_room_for_a_new_swarm() {
        let mut st = SwarmStore::default();
        for net in 0..8 {
            let secrets: Vec<[u8; 32]> = (0..8).map(|_| generate_swarm_secret()).collect();
            for i in 0.. {
                let p = peer();
                let b = sized(&secrets[i % 8], &p, KIND_REVOCATIONS, NOW, crate::swarm_blob::MAX_BLOB_BYTES);
                if st.put(b, &p.to_string(), &format!("flood{net}"), true, NOW).is_err() {
                    break;
                }
            }
        }
        assert!(st.bytes() <= 8 * MAX_BYTES_PER_NETWORK);
        let o = peer();
        st.put(sized(&generate_swarm_secret(), &o, KIND_REVOCATIONS, NOW, 4000), &o.to_string(), "office", true, NOW).unwrap();
    }

    /// Copies from peer bootstraps: at most a quarter of the store from one, half from all, and
    /// direct uploads keep the rest.
    #[test]
    fn copies_have_a_share_of_their_own() {
        let mut st = SwarmStore::default();
        let secrets: Vec<[u8; 32]> = (0..64).map(|_| generate_swarm_secret()).collect();
        let mut i = 0;
        let err = loop {
            let p = peer();
            let b = sized(&secrets[i % 64], &p, KIND_REVOCATIONS, NOW, crate::swarm_blob::MAX_BLOB_BYTES);
            match st.put(b, "peer-boot-1", &format!("n{i}"), false, NOW) {
                Ok(()) => i += 1,
                Err(e) => break e,
            }
        };
        assert_eq!(err, PutError::Full("bytes for this source"));
        assert!(st.copy_bytes <= MAX_BYTES_PER_SOURCE);
        assert!(st.per_network.is_empty(), "copies don't count against their uploaders' networks here");
        let p = peer();
        st.put(blob(&secrets[0], &p, KIND_ADVERT, NOW), &p.to_string(), "n0", true, NOW).unwrap();
    }

    /// Review F16: answers are fair. One uploader with many copies (and a blob dated ahead) can't
    /// push the others out: lists first, then adverts one uploader at a time.
    #[test]
    fn answers_take_lists_first_then_one_advert_per_uploader_in_turn() {
        let mut st = SwarmStore::default();
        let secret = generate_swarm_secret();
        let (x, y, o) = (peer(), peer(), peer());
        // X: its own advert, dated 4 minutes ahead, and three copies via peer bootstraps.
        st.put(blob(&secret, &x, KIND_ADVERT, NOW + 240_000), &x.to_string(), "nx", true, NOW).unwrap();
        for via in ["b1", "b2", "b3"] {
            st.put(blob(&secret, &x, KIND_ADVERT, NOW - 1000), via, "nx", false, NOW).unwrap();
        }
        st.put(blob(&secret, &y, KIND_ADVERT, NOW - 500), &y.to_string(), "ny", true, NOW).unwrap();
        st.put(blob(&secret, &o, KIND_KEYSET, NOW - 9000), &o.to_string(), "no", true, NOW).unwrap();
        let got = all(&st, &blob(&secret, &o, KIND_ADVERT, NOW).tag, NOW);
        let order: Vec<(u8, String)> = got.iter().map(|b| (b.kind, b.uploader.clone())).collect();
        assert_eq!(order[0], (KIND_KEYSET, o.to_string()), "the list first, though older");
        assert_eq!(order[1].1, x.to_string(), "X's newest (its date counts as its arrival)");
        assert_eq!(order[2].1, y.to_string(), "then Y, before X's other copies");
        assert_eq!(order.len(), 6);
    }

    /// Fix plan E (F16): one blob per uploader per kind each round. A member putting dozens of junk
    /// parts, of a list kind and of a later kind, gets one place per kind per round: every honest
    /// advert comes before its second junk blob, and the owner's key set and list parts come
    /// before anyone's second blob of a kind.
    #[test]
    fn junk_parts_get_one_place_a_round_and_never_push_others_back() {
        let mut st = SwarmStore::default();
        let secret = generate_swarm_secret();
        let keys = swarm_keys(&secret, 1, &"ab".repeat(32));
        let (o, j) = (peer(), peer());
        st.put(seal_blob(&keys, KIND_KEYSET, &o, NOW - 50_000, b"k").unwrap(), &o.to_string(), "no", true, NOW).unwrap();
        for part in 0..3 {
            st.put(seal_blob_part(&keys, KIND_REVOCATIONS, part, 3, &o, NOW - 50_000, b"l").unwrap(), &o.to_string(), "no", true, NOW).unwrap();
        }
        // The junk: newer than everything, 40 parts of a list and 40 of a later kind.
        for part in 0..40 {
            st.put(seal_blob_part(&keys, KIND_REVOCATIONS, part, 40, &j, NOW, b"junk").unwrap(), &j.to_string(), "nj", true, NOW).unwrap();
            st.put(seal_blob_part(&keys, 9, part, 40, &j, NOW, b"junk").unwrap(), &j.to_string(), "nj", true, NOW).unwrap();
        }
        let honest: Vec<libp2p::PeerId> = (0..20).map(|_| peer()).collect();
        for (i, h) in honest.iter().enumerate() {
            st.put(seal_blob(&keys, KIND_ADVERT, h, NOW - 1000, b"ad").unwrap(), &h.to_string(), &format!("n{i}"), true, NOW).unwrap();
        }
        let got = all(&st, &keys.tag, NOW);
        assert_eq!(got.len(), 1 + 3 + 80 + 20);
        let pos = |who: &libp2p::PeerId, kind: u8, part: u16| {
            got.iter().position(|b| b.uploader == who.to_string() && b.kind == kind && b.part == part).unwrap()
        };
        assert_eq!(pos(&o, KIND_KEYSET, 0), 0, "the key set first");
        let last_advert = honest.iter().map(|h| pos(h, KIND_ADVERT, 0)).max().unwrap();
        assert!(last_advert < pos(&j, KIND_REVOCATIONS, 1) && last_advert < pos(&j, 9, 1), "every advert before the junk's second of a kind");
        let junk_before = got[..last_advert].iter().filter(|b| b.uploader == j.to_string()).count();
        assert_eq!(junk_before, 2, "one junk blob per kind ahead of the adverts");
        assert!(pos(&o, KIND_REVOCATIONS, 2) < pos(&j, KIND_REVOCATIONS, 3), "the owner's parts keep pace");
        assert!(pos(&o, KIND_REVOCATIONS, 2) <= 1 + 3 + 20 + 3 * 2, "all the owner's parts within the first three rounds");
    }

    /// Fix plan E: a query names up to 64 tags (16 before); 17 tags are all answered.
    #[test]
    fn a_seventeen_tag_query_answers_every_tag() {
        let mut st = SwarmStore::default();
        let o = peer();
        let mut tags = Vec::new();
        for i in 0..17 {
            let b = blob(&generate_swarm_secret(), &o, KIND_ADVERT, NOW);
            tags.push(b.tag.clone());
            st.put(b, &o.to_string(), &format!("n{i}"), true, NOW).unwrap();
        }
        let (got, next) = st.get(&tags, &[], None, NOW);
        assert!(next.is_none());
        let answered: std::collections::HashSet<String> = got.iter().map(|b| b.tag.clone()).collect();
        assert_eq!(answered.len(), 17);
        // More than 64 named: the first 64 are read.
        let many: Vec<String> = tags.iter().cloned().chain((0..60).map(|i| format!("{i:064x}"))).collect();
        assert_eq!(many.len(), 77);
        assert_eq!(st.get(&many, &[], None, NOW).0.len(), 17, "the 17 are among the first 64");
    }

    /// Fix plan E: paging through 1,000 blobs under one tag gives each exactly once, in pages
    /// under the reply caps, and stable order across pages.
    #[test]
    fn paging_through_a_thousand_blobs_gives_each_once() {
        let mut st = SwarmStore::default();
        let secret = generate_swarm_secret();
        let mut tag = String::new();
        for i in 0..1000 {
            let p = peer();
            let b = sized(&secret, &p, KIND_ADVERT, NOW - i as u64, 900);
            tag = b.tag.clone();
            st.put(b, &p.to_string(), &format!("n{}", i % 10), true, NOW).unwrap();
        }
        let mut after = None;
        let mut seen = std::collections::HashSet::new();
        let mut pages = 0;
        loop {
            let (page, next) = st.get(&[tag.clone()], &[], after.as_ref(), NOW);
            assert!(!page.is_empty() && page.len() <= MAX_BLOBS_PER_REPLY);
            pages += 1;
            for b in page {
                assert!(seen.insert(b.uploader.clone()), "each once");
            }
            match next {
                Some(c) => after = Some(c),
                None => break,
            }
        }
        assert_eq!(seen.len(), 1000);
        assert!(pages >= 1000 / MAX_BLOBS_PER_REPLY);
    }

    /// Answers page: every blob once, under the reply cap; and can be limited to some uploaders.
    #[test]
    fn answers_page_and_filter_by_uploader() {
        let mut st = SwarmStore::default();
        let secret = generate_swarm_secret();
        let mut tag = String::new();
        for i in 0..300 {
            let p = peer();
            let b = sized(&secret, &p, KIND_ADVERT, NOW, if i % 3 == 0 { crate::swarm_blob::MAX_BLOB_BYTES } else { 10 });
            tag = b.tag.clone();
            st.put(b, &p.to_string(), &format!("n{}", i % 50), true, NOW).unwrap();
        }
        let mut after = None;
        let mut seen = std::collections::HashSet::new();
        let mut pages = 0;
        loop {
            let (page, next) = st.get(&[tag.clone()], &[], after.as_ref(), NOW);
            assert!(serde_json::to_vec(&page).unwrap().len() < MAX_REPLY_BYTES + 64 * 1024);
            assert!(page.len() <= MAX_BLOBS_PER_REPLY);
            for b in page {
                assert!(seen.insert(b.uploader.clone()), "each once");
            }
            pages += 1;
            match next {
                Some(c) => after = Some(c),
                None => break,
            }
        }
        assert_eq!(seen.len(), 300);
        assert!(pages > 2);
        let one = seen.iter().next().unwrap().clone();
        let (only, _) = st.get(&[tag.clone()], &[one.clone()], None, NOW);
        assert_eq!(only.len(), 1);
        assert_eq!(only[0].uploader, one);
        // Many tags in one query, a duplicate read once.
        let (_, _) = st.get(&vec![tag.clone(); 100], &[], None, NOW);
    }

    /// Review 2 Dec (H2): a page or an answer stays under the reply cap whatever the blobs' sizes,
    /// and a blob that isn't base64 is refused.
    #[test]
    fn pages_and_answers_stay_under_the_reply_cap() {
        let mut st = SwarmStore::default();
        let secret = generate_swarm_secret();
        let keys = swarm_keys(&secret, 1, &"ab".repeat(32));
        for _ in 0..60 {
            let p = peer();
            let b = seal_blob(&keys, KIND_REVOCATIONS, &p, NOW, &vec![7u8; crate::swarm_blob::MAX_BLOB_BYTES]).unwrap();
            st.put(b, &p.to_string(), &p.to_string(), true, NOW).unwrap();
        }
        let mut cursor = None;
        let mut seen = 0;
        loop {
            let (page, next) = st.sync_page(cursor.as_ref(), NOW);
            let bytes: usize = page.iter().map(|(b, n)| serde_json::to_vec(b).unwrap().len() + n.len()).sum();
            assert!(bytes < MAX_REPLY_BYTES + 64 * 1024, "{bytes}");
            seen += page.len();
            let more = next.more;
            cursor = Some(next);
            if !more {
                break;
            }
        }
        assert_eq!(seen, 60);
        let (got, _) = st.get(&[keys.tag.clone()], &[], None, NOW);
        assert!(serde_json::to_vec(&got).unwrap().len() < MAX_REPLY_BYTES + 64 * 1024);
        // Control characters in place of base64: refused.
        let p = peer();
        let mut bad = blob(&secret, &p, KIND_ADVERT, NOW);
        bad.ciphertext = "\u{1}".repeat(100);
        assert!(matches!(st.put(bad, &p.to_string(), "n", true, NOW), Err(PutError::Malformed(_))));
    }

    /// Review F18: a peer bootstrap reads only what changed since its last pass; copies are never
    /// handed on; a restarted store is read from the start.
    #[test]
    fn a_sync_reads_only_what_changed_and_never_hands_copies_on() {
        let mut st = SwarmStore::default();
        let secret = generate_swarm_secret();
        for _ in 0..(SYNC_PAGE + 5) {
            let p = peer();
            st.put(blob(&secret, &p, KIND_ADVERT, NOW), &p.to_string(), &p.to_string(), true, NOW).unwrap();
        }
        let c = peer();
        st.put(blob(&secret, &c, KIND_ADVERT, NOW), "a-peer-bootstrap", "copy-net", false, NOW).unwrap();
        let (first, next) = st.sync_page(None, NOW);
        assert_eq!(first.len(), SYNC_PAGE);
        assert!(next.more);
        let (second, end) = st.sync_page(Some(&next), NOW);
        assert_eq!(second.len(), 5);
        assert!(!end.more);
        assert!(!first.iter().chain(second.iter()).any(|(b, _)| b.uploader == c.to_string()), "a copy isn't handed on");
        assert_eq!(all(&st, &first[0].0.tag, NOW).len(), SYNC_PAGE + 6, "but it is answered");
        // Nothing new: an empty page. One new or replaced slot: just that.
        assert!(st.sync_page(Some(&end), NOW).0.is_empty());
        let (p, _) = (first[0].0.uploader.parse::<libp2p::PeerId>().unwrap(), ());
        st.put(blob(&secret, &p, KIND_ADVERT, NOW + 1), &p.to_string(), "n", true, NOW + 1).unwrap();
        let (third, _) = st.sync_page(Some(&end), NOW + 1);
        assert_eq!(third.len(), 1);
        assert_eq!(third[0].0.uploader, p.to_string());
        // A cursor from another store (before a restart) reads from the start.
        let other = SyncCursor { store: end.store ^ 2, seq: end.seq, more: false };
        assert_eq!(st.sync_page(Some(&other), NOW + 1).0.len(), SYNC_PAGE);
    }

    /// Fix plan D8: the store saved and loaded keeps what is still good, by the same bounds.
    #[test]
    fn a_saved_store_loads_what_is_still_good() {
        let mut st = SwarmStore::default();
        let secret = generate_swarm_secret();
        let (a, b) = (peer(), peer());
        st.put(blob(&secret, &a, KIND_ADVERT, NOW), &a.to_string(), "na", true, NOW).unwrap();
        st.put(blob(&secret, &b, KIND_REVOCATIONS, NOW), &b.to_string(), "nb", true, NOW).unwrap();
        st.put(blob(&secret, &a, KIND_KEYSET, NOW), "peer-boot", "na", false, NOW).unwrap();
        assert!(st.take_changed());
        let saved = st.save();
        let back = SwarmStore::load(&saved, NOW + 1000);
        assert_eq!(back.len(), 3);
        assert_eq!(back.bytes(), st.bytes());
        assert_ne!(back.id, st.id, "a new upload order");
        // Ten minutes later the advert is gone; garbage gives an empty store.
        assert_eq!(SwarmStore::load(&saved, NOW + ADVERT_TTL_MS).len(), 2);
        assert!(SwarmStore::load(b"not json", NOW).is_empty());
    }

    /// Fix plan E: a blob dated ahead (within the 5 minutes allowed) counts as of its arrival, so it
    /// can't jump ahead of a blob that really is newer.
    #[test]
    fn a_future_dated_blob_counts_as_of_its_arrival() {
        let mut st = SwarmStore::default();
        let secret = generate_swarm_secret();
        let (x, y) = (peer(), peer());
        st.put(blob(&secret, &x, KIND_ADVERT, NOW + 240_000), &x.to_string(), "nx", true, NOW).unwrap();
        st.put(blob(&secret, &y, KIND_ADVERT, NOW + 1000), &y.to_string(), "ny", true, NOW + 1000).unwrap();
        let got = all(&st, &blob(&secret, &x, KIND_ADVERT, NOW).tag, NOW + 1000);
        assert_eq!(got[0].uploader, y.to_string(), "Y arrived later, so it is the newer");
    }

    /// Review F18: copies from peer bootstraps take half the store at most, though each source is
    /// under its own quarter.
    #[test]
    fn copies_from_all_sources_take_half_the_store_at_most() {
        let mut st = SwarmStore::default();
        let secrets: Vec<[u8; 32]> = (0..64).map(|_| generate_swarm_secret()).collect();
        let mut i = 0;
        let mut fill = |st: &mut SwarmStore, via: &str| loop {
            let p = peer();
            let b = sized(&secrets[i % 64], &p, KIND_REVOCATIONS, NOW, crate::swarm_blob::MAX_BLOB_BYTES);
            i += 1;
            if let Err(e) = st.put(b, via, &format!("n{i}"), false, NOW) {
                break e;
            }
        };
        assert_eq!(fill(&mut st, "boot-1"), PutError::Full("bytes for this source"));
        // The second source reaches its quarter as the copies reach their half: either says so.
        assert!(matches!(fill(&mut st, "boot-2"), PutError::Full("bytes for this source" | "bytes for copies")));
        // A third, with its own quarter untouched, is held back by the copies' half.
        assert_eq!(fill(&mut st, "boot-3"), PutError::Full("bytes for copies"));
        assert!(st.per_source.get("boot-3").is_none_or(|s| s.bytes < MAX_BYTES_PER_SOURCE / 8), "it got next to nothing");
        assert!(st.copy_bytes <= MAX_COPY_BYTES);
        let p = peer();
        st.put(blob(&secrets[0], &p, KIND_ADVERT, NOW), &p.to_string(), "direct", true, NOW).unwrap();
    }
}
