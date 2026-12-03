//! C7: bootstrap-side provider registry.
//!
//! A bootstrap node already sees every `PROVIDER_ANNOUNCE` gossip message from the providers
//! connected to it (it subscribes to the swarm topic to forward hole-punch / PEX traffic), but
//! it only *forwards* them over the D-sized gossipsub mesh — which does not reliably reach a
//! specific consumer, especially across NATs. That is why passive discovery is partial.
//!
//! This registry has the bootstrap **retain** the verified records it sees, keyed by model, so
//! it can later answer "who serves model X?" authoritatively (the C7 query protocol) instead of
//! hoping a gossip forward lands. The store conveys *self-signed* records — it never vouches for
//! them; the caller must verify authenticity (`dht::pex_record_is_authentic`) before `insert`.
//!
//! Bounded on every axis (models, providers-per-model) and TTL-swept, per the codebase's
//! "bound every map" discipline — a bootstrap must not let untrusted gossip grow its memory.

use crate::types::PeerRecord;
use std::collections::HashMap;

/// The most distinct model ids the registry can hold, and so the longest catalogue it can serve:
/// every model has at least one entry, so [`MAX_ENTRIES`] bounds them. It was a cap of its own
/// (2,048); phase 2b raised it to `MAX_ENTRIES`, which made its check dead code (adversarial review
/// 29 Nov), so the entry cap is what applies. A flood of junk model names is bounded by the
/// per-provider and per-network caps below, as any flood of entries is. Consumers use this to bound
/// a catalogue they pull.
pub const MAX_MODELS: usize = MAX_ENTRIES;
/// Max providers retained per model.
pub const MAX_PROVIDERS_PER_MODEL: usize = 256;
/// Max models one provider (OpenHydra id, bound to its key) holds here: above any real machine's
/// shared library, so one identity can't fill the model table.
pub const MAX_MODELS_PER_PEER: usize = 128;
/// Max entries in all: with records of at most [`MAX_STORED_RECORD_BYTES`], some 64 MB at worst,
/// whatever the other caps would allow (review 2026-10-29: 8,192 models × 512 providers allowed
/// ~20 GB on a 1 GB bootstrap).
pub const MAX_ENTRIES: usize = 8_192;
/// Max entries announced from one network (an IPv4 address or IPv6 /48, see
/// [`ProviderRegistry::insert_from`]): identities are free, the networks they come from aren't.
pub const MAX_ENTRIES_PER_ORIGIN: usize = 128;
/// Max providers of one model announced from one network: well below [`MAX_PROVIDERS_PER_MODEL`],
/// so no handful of networks can fill a model's list.
pub const MAX_PER_ORIGIN_PER_MODEL: usize = 8;
/// The largest record kept, as serialized. The signed fields are bounded (`dht::MAX_RECORD_BYTES`)
/// but not every field is signed: padded ones made 64 records outgrow the 1 MB a consumer reads, so
/// every lookup for that model failed (review 2026-10-29). 64 × 8 KB stays well under it.
pub const MAX_STORED_RECORD_BYTES: usize = 8 * 1024;
/// Max records in one query reply. A record is at most 4 KB (`dht::MAX_RECORD_BYTES`), so a reply
/// stays far below the 1 MB a consumer accepts: a model announced by many (padded) identities can't
/// make every lookup for it fail.
pub const MAX_REPLY_RECORDS: usize = 64;

/// Verified provider records the bootstrap has seen, grouped by model, each stamped with the
/// last time we saw an announce for it (for TTL expiry). Keyed inner by OpenHydra `peer_id`.
///
/// When a cap is reached, a new entry is refused (once expired ones are reaped) rather than one
/// already there evicted: a flood of fresh identities or model names can then only fill free room,
/// never push out the providers already listed.
#[derive(Debug, Default)]
pub struct ProviderRegistry {
    by_model: HashMap<String, HashMap<String, Entry>>,
    ttl_ms: u64,
    /// Entries per provider and per origin, so the caps are checked without a scan.
    per_peer: HashMap<String, usize>,
    per_origin: HashMap<String, usize>,
    per_origin_model: HashMap<(String, String), usize>,
    entries: usize,
    /// When a full registry was last reaped (so a flood can't make every insert a full scan).
    last_full_reap_ms: u64,
    /// Models their providers withdrew lately: (provider libp2p id, model) → the withdrawal's time.
    /// A record of it no newer than that is refused, so a copy from a peer bootstrap that missed the
    /// withdrawal can't bring it back (review 1 Dec). Kept for the record age limit, then pointless.
    withdrawn: HashMap<(String, String), u64>,
}

/// Withdrawals remembered at most.
const MAX_WITHDRAWN: usize = 4096;

#[derive(Debug, Clone)]
struct Entry {
    record: PeerRecord,
    last_seen_ms: u64,
    origin: String,
    /// `None`: the provider announced to us directly. `Some(b)`: copied from peer bootstrap `b`'s
    /// registry ([`ProviderRegistry::insert_synced`]), never passed on again.
    via: Option<String>,
    /// For a copy: the start of the last sync pass from `via` that held it (see
    /// [`ProviderRegistry::drop_unsynced`]).
    synced_ms: u64,
}

impl ProviderRegistry {
    /// New registry expiring entries not re-announced within `ttl_ms` (match the DHT record TTL,
    /// ~300 s, so a provider that stops re-announcing ages out).
    pub fn new(ttl_ms: u64) -> Self {
        Self { ttl_ms, ..Default::default() }
    }

    /// [`insert_from`](Self::insert_from) with no origin (none is counted against its cap).
    pub fn insert(&mut self, record: PeerRecord, now_ms: u64) -> bool {
        self.insert_from(record, now_ms, "")
    }

    /// Ingest an **already-authenticity-verified** record (caller ran
    /// `dht::pex_record_is_authentic`), announced from network `origin` (the IPv4 address or IPv6
    /// /64 of the author's own connection; "" for none). Refreshes `last_seen`; inserts if new and
    /// every cap has room. Returns whether the record is held now. Ignores records with an empty
    /// `model_id` or `peer_id`.
    pub fn insert_from(&mut self, record: PeerRecord, now_ms: u64, origin: &str) -> bool {
        if record.model_id.trim().is_empty() || record.peer_id.trim().is_empty() {
            return false;
        }
        // An hour-old record, replayed, would keep a gone provider or a withdrawn model listed; a
        // padded one would make replies too big to read.
        if crate::dht::check_record_age(&record, now_ms).is_err()
            || serde_json::to_vec(&record).map_or(true, |v| v.len() > MAX_STORED_RECORD_BYTES)
            || self.was_withdrawn(&record)
        {
            return false;
        }
        let copy = self
            .by_model
            .get(&record.model_id)
            .and_then(|b| b.get(&record.peer_id))
            .filter(|e| e.via.is_some())
            .cloned();
        if let Some(copy) = copy {
            // The provider now announces to us directly: the copy from a peer bootstrap gives way to
            // a direct entry, counted against the network it announces from here. If that has no
            // room, the copy goes back (review 1 Dec: it was lost, and the provider listed nowhere).
            let (model, pid) = (record.model_id.clone(), record.peer_id.clone());
            self.remove_where(|m, e| m == model && e.record.peer_id == pid && e.via.is_some());
            if self.insert_new(record, now_ms, now_ms, origin, None, 0) {
                return true;
            }
            let origin = copy.origin.clone();
            self.insert_new(copy.record, copy.last_seen_ms, now_ms, &origin, copy.via, copy.synced_ms);
            return false;
        }
        if let Some(e) = self.by_model.get_mut(&record.model_id).and_then(|b| b.get_mut(&record.peer_id)) {
            // A refresh only by a record at least as new as the one held.
            if record.updated_unix_ms < e.record.updated_unix_ms {
                return false;
            }
            e.record = record;
            e.last_seen_ms = now_ms;
            return true;
        }
        self.insert_new(record, now_ms, now_ms, origin, None, 0)
    }

    /// Provider `libp2p_peer_id` withdrew `model_id` at `at_ms` (signed with its withdrawal): its
    /// entry goes, and a record of it no newer than that is refused from now on, from it or as a
    /// copy (`now_ms` bounds how long that is remembered). Returns whether an entry was held.
    pub fn withdraw(&mut self, libp2p_peer_id: &str, model_id: &str, at_ms: u64, now_ms: u64) -> bool {
        if self.withdrawn.len() >= MAX_WITHDRAWN {
            self.withdrawn.retain(|_, at| at.saturating_add(crate::dht::MAX_RECORD_AGE_MS) >= now_ms);
        }
        if self.withdrawn.len() < MAX_WITHDRAWN {
            let at = self.withdrawn.entry((libp2p_peer_id.to_string(), model_id.to_string())).or_insert(0);
            *at = (*at).max(at_ms);
        }
        self.remove_model(libp2p_peer_id, model_id)
    }

    fn was_withdrawn(&self, record: &PeerRecord) -> bool {
        self.withdrawn
            .get(&(record.libp2p_peer_id.clone(), record.model_id.clone()))
            .is_some_and(|at| record.updated_unix_ms <= *at)
    }

    /// The fresh entries provider `libp2p_peer_id` announced to us directly (none of the copies):
    /// what a peer bootstrap's "provider gone" check asks (review 1 Dec: it asked a model lookup,
    /// which answers with copies too, the asker's own entry echoed back among them, and a sample of
    /// 64 of a busy model's providers).
    pub fn direct_records_of(&self, libp2p_peer_id: &str, now_ms: u64) -> Vec<PeerRecord> {
        self.by_model
            .values()
            .flat_map(|b| b.values())
            .filter(|e| e.via.is_none() && e.record.libp2p_peer_id == libp2p_peer_id && now_ms.saturating_sub(e.last_seen_ms) < self.ttl_ms)
            .take(MAX_REPLY_RECORDS)
            .map(|e| e.record.clone())
            .collect()
    }

    /// Ingest an entry of peer bootstrap `via`'s registry, its record **already verified** by the
    /// caller as [`insert_from`](Self::insert_from)'s is, `origin` the network it announced from
    /// there and `last_seen_ms` when that bootstrap last heard it (so the copy expires with the
    /// original), during the sync pass that started at `pass_ms`. A provider connected to us
    /// directly keeps its direct entry: a copy never replaces or refreshes one. A copy is counted
    /// against the same caps as a direct entry, its origin's included, so a network's providers
    /// count once across the bootstraps, not once per bootstrap. Returns whether it is held now.
    pub fn insert_synced(&mut self, record: PeerRecord, origin: &str, via: &str, last_seen_ms: u64, pass_ms: u64) -> bool {
        if record.model_id.trim().is_empty() || record.peer_id.trim().is_empty() || via.is_empty() {
            return false;
        }
        if crate::dht::check_record_age(&record, pass_ms.max(last_seen_ms)).is_err()
            || serde_json::to_vec(&record).map_or(true, |v| v.len() > MAX_STORED_RECORD_BYTES)
            || self.was_withdrawn(&record)
        {
            return false;
        }
        if let Some(e) = self.by_model.get_mut(&record.model_id).and_then(|b| b.get_mut(&record.peer_id)) {
            if e.via.is_none() {
                return true;
            }
            if record.updated_unix_ms >= e.record.updated_unix_ms {
                e.record = record;
            }
            e.last_seen_ms = e.last_seen_ms.max(last_seen_ms);
            e.via = Some(via.to_string());
            e.synced_ms = pass_ms;
            return true;
        }
        self.insert_new(record, last_seen_ms, pass_ms, origin, Some(via.to_string()), pass_ms)
    }

    /// Add a new entry, last heard at `last_seen_ms`, if every cap has room: reaping expired ones at
    /// most once a second (by `now_ms`, the clock now, not the entry's backdated time: review 1 Dec)
    /// when not; and for a direct entry, letting copies from peer bootstraps make room (a copy never
    /// keeps out a provider connected to us: review 1 Dec, a restarted bootstrap filled up with copies
    /// before its own providers re-announced).
    fn insert_new(&mut self, record: PeerRecord, last_seen_ms: u64, now_ms: u64, origin: &str, via: Option<String>, synced_ms: u64) -> bool {
        if !self.room_for(&record, origin) && now_ms.saturating_sub(self.last_full_reap_ms) >= 1_000 {
            self.last_full_reap_ms = now_ms;
            self.reap(now_ms);
        }
        if via.is_none() {
            for _ in 0..5 {
                if self.room_for(&record, origin) || !self.evict_a_copy_for(&record, origin) {
                    break;
                }
            }
        }
        if !self.room_for(&record, origin) {
            return false;
        }
        let now_ms = last_seen_ms;
        *self.per_peer.entry(record.peer_id.clone()).or_default() += 1;
        if !origin.is_empty() {
            *self.per_origin.entry(origin.to_string()).or_default() += 1;
            *self.per_origin_model.entry((origin.to_string(), record.model_id.clone())).or_default() += 1;
        }
        self.entries += 1;
        let bucket = self.by_model.entry(record.model_id.clone()).or_default();
        bucket.insert(record.peer_id.clone(), Entry { record, last_seen_ms: now_ms, origin: origin.to_string(), via, synced_ms });
        true
    }

    /// Remove one copy standing in `record`'s way (from `origin`): one of the same provider, the same
    /// origin and model, the same origin, the same model, or any, as the cap that is full requires.
    /// Returns whether one went.
    fn evict_a_copy_for(&mut self, record: &PeerRecord, origin: &str) -> bool {
        let full_entries = self.entries >= MAX_ENTRIES;
        let full_peer = self.per_peer.get(&record.peer_id).copied().unwrap_or(0) >= MAX_MODELS_PER_PEER;
        let full_origin = !origin.is_empty() && self.per_origin.get(origin).copied().unwrap_or(0) >= MAX_ENTRIES_PER_ORIGIN;
        let full_origin_model = !origin.is_empty()
            && self.per_origin_model.get(&(origin.to_string(), record.model_id.clone())).copied().unwrap_or(0) >= MAX_PER_ORIGIN_PER_MODEL;
        let full_bucket = self.by_model.get(&record.model_id).is_some_and(|b| b.len() >= MAX_PROVIDERS_PER_MODEL);
        let victim = self
            .by_model
            .iter()
            .flat_map(|(m, b)| b.iter().map(move |(p, e)| (m, p, e)))
            .filter(|(_, _, e)| e.via.is_some())
            .filter(|(m, _, e)| {
                (!full_peer || e.record.peer_id == record.peer_id)
                    && (!full_origin_model || (e.origin == origin && **m == record.model_id))
                    && (!full_origin || e.origin == origin)
                    && (!full_bucket || **m == record.model_id)
                    && (full_entries || full_peer || full_origin || full_origin_model || full_bucket)
            })
            .min_by_key(|(_, _, e)| e.last_seen_ms)
            .map(|(m, p, _)| (m.clone(), p.clone()));
        let Some((model, peer)) = victim else { return false };
        self.remove_where(|m, e| *m == model && e.record.peer_id == peer && e.via.is_some()).0 > 0
    }

    /// A page of this registry for a peer bootstrap: the fresh entries of providers connected to us
    /// directly (copies are never passed on), in (model id, provider id) order after `after`, at
    /// most [`crate::registry_proto::SYNC_PAGE`].
    pub fn sync_page(&self, after: Option<&crate::registry_proto::SyncCursor>, now_ms: u64) -> crate::registry_proto::SyncPage {
        use crate::registry_proto::{SyncCursor, SyncItem, SyncPage, SYNC_PAGE};
        let mut keys: Vec<(&str, &str, &Entry)> = self
            .by_model
            .iter()
            .flat_map(|(m, b)| b.iter().map(move |(p, e)| (m.as_str(), p.as_str(), e)))
            .filter(|(_, _, e)| e.via.is_none() && now_ms.saturating_sub(e.last_seen_ms) < self.ttl_ms)
            .filter(|(m, p, _)| after.map_or(true, |a| (*m, *p) > (a.model_id.as_str(), a.peer_id.as_str())))
            .collect();
        keys.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        let more = keys.len() > SYNC_PAGE;
        keys.truncate(SYNC_PAGE);
        let next = if more {
            keys.last().map(|(m, p, _)| SyncCursor { model_id: m.to_string(), peer_id: p.to_string() })
        } else {
            None
        };
        let items = keys
            .into_iter()
            .map(|(_, _, e)| SyncItem {
                record: e.record.clone(),
                origin: e.origin.clone(),
                age_ms: now_ms.saturating_sub(e.last_seen_ms),
            })
            .collect();
        SyncPage { items, next }
    }

    /// After a complete sync pass from peer bootstrap `via` that started at `pass_ms`: drop the
    /// copies from it that the pass didn't hold (that bootstrap no longer lists them: the provider
    /// left it or withdrew the model). Returns how many.
    pub fn drop_unsynced(&mut self, via: &str, pass_ms: u64) -> usize {
        self.remove_where(|_, e| e.via.as_deref() == Some(via) && e.synced_ms < pass_ms).0
    }

    /// The models the node with this libp2p id announced to us directly (sorted).
    pub fn models_of_direct(&self, libp2p_peer_id: &str) -> Vec<String> {
        let mut out: Vec<String> = self
            .by_model
            .iter()
            .filter(|(_, b)| b.values().any(|e| e.via.is_none() && e.record.libp2p_peer_id == libp2p_peer_id))
            .map(|(m, _)| m.clone())
            .collect();
        out.sort();
        out
    }

    /// Entries copied from peer bootstraps (for the metrics line).
    pub fn synced_len(&self) -> usize {
        self.by_model.values().map(|b| b.values().filter(|e| e.via.is_some()).count()).sum()
    }

    /// Whether a new entry for `record` from `origin` fits every cap.
    fn room_for(&self, record: &PeerRecord, origin: &str) -> bool {
        self.entries < MAX_ENTRIES
            && self.per_peer.get(&record.peer_id).copied().unwrap_or(0) < MAX_MODELS_PER_PEER
            && (origin.is_empty()
                || (self.per_origin.get(origin).copied().unwrap_or(0) < MAX_ENTRIES_PER_ORIGIN
                    && self.per_origin_model.get(&(origin.to_string(), record.model_id.clone())).copied().unwrap_or(0)
                        < MAX_PER_ORIGIN_PER_MODEL))
            && self.by_model.get(&record.model_id).map_or(true, |b| b.len() < MAX_PROVIDERS_PER_MODEL)
    }

    /// Fresh providers for `model_id` (last seen within `ttl_ms`), at most [`MAX_REPLY_RECORDS`].
    /// When more are fresh, a random sample: re-announcing faster can't keep a set of identities at
    /// the top of every reply, and repeated queries see different providers. Stale entries are
    /// skipped here even before the reaper runs, so a query never returns an aged record.
    pub fn providers_for(&self, model_id: &str, now_ms: u64) -> Vec<PeerRecord> {
        use rand::seq::SliceRandom;
        let mut out: Vec<&Entry> = match self.by_model.get(model_id) {
            Some(b) => b
                .values()
                .filter(|e| now_ms.saturating_sub(e.last_seen_ms) < self.ttl_ms)
                .collect(),
            None => return Vec::new(),
        };
        if out.len() > MAX_REPLY_RECORDS {
            out.shuffle(&mut rand::thread_rng());
            out.truncate(MAX_REPLY_RECORDS);
        }
        out.sort_by(|a, b| b.last_seen_ms.cmp(&a.last_seen_ms));
        out.into_iter().map(|e| e.record.clone()).collect()
    }

    /// The catalogue (phase 2b): every model with a fresh provider, and how many it has, sorted by
    /// model id. What a consumer that isn't connected pulls to keep its model list; the providers'
    /// signed records it fetches per model ([`Self::providers_for`]) when it uses one.
    pub fn catalogue(&self, now_ms: u64) -> Vec<crate::registry_proto::CatalogueEntry> {
        let mut out: Vec<crate::registry_proto::CatalogueEntry> = self
            .by_model
            .iter()
            .filter_map(|(model, b)| {
                let providers = b.values().filter(|e| now_ms.saturating_sub(e.last_seen_ms) < self.ttl_ms).count();
                (providers > 0).then(|| crate::registry_proto::CatalogueEntry { model_id: model.clone(), providers: providers as u32 })
            })
            .collect();
        out.sort_by(|a, b| a.model_id.cmp(&b.model_id));
        out
    }

    /// Drop entries older than `ttl_ms` (and now-empty model buckets). Returns the number of
    /// provider records removed. Call on a periodic tick.
    pub fn reap(&mut self, now_ms: u64) -> usize {
        let ttl = self.ttl_ms;
        self.remove_where(|_, e| now_ms.saturating_sub(e.last_seen_ms) >= ttl).0
    }

    /// Whether any entry the node with this libp2p id announced to us directly is held. Copies from
    /// peer bootstraps don't count: a provider connected to another bootstrap isn't ours to watch.
    pub fn serves(&self, libp2p_peer_id: &str) -> bool {
        self.by_model.values().any(|b| b.values().any(|e| e.via.is_none() && e.record.libp2p_peer_id == libp2p_peer_id))
    }

    /// Remove every entry the node with this libp2p id announced to us directly (it left: no
    /// connection to us for a while). Its copies from peer bootstraps stay: it may be connected to
    /// one of them, and the next sync pass from that one drops them if not. Returns the newest
    /// record time among those removed, or `None` if there were none.
    pub fn remove_peer(&mut self, libp2p_peer_id: &str) -> Option<u64> {
        let (n, newest) = self.remove_where(|_, e| e.via.is_none() && e.record.libp2p_peer_id == libp2p_peer_id);
        (n > 0).then_some(newest)
    }

    /// Remove one model of the node with this libp2p id (it withdrew it). Returns whether it was held.
    pub fn remove_model(&mut self, libp2p_peer_id: &str, model_id: &str) -> bool {
        self.remove_where(|m, e| m == model_id && e.record.libp2p_peer_id == libp2p_peer_id).0 > 0
    }

    /// Remove the entries `gone(model, entry)` picks; returns how many and the newest record time.
    fn remove_where(&mut self, mut gone_if: impl FnMut(&str, &Entry) -> bool) -> (usize, u64) {
        let mut gone: Vec<(String, String, String)> = Vec::new();
        let mut newest = 0;
        self.by_model.retain(|model, bucket| {
            bucket.retain(|pid, e| {
                let keep = !gone_if(model, e);
                if !keep {
                    newest = newest.max(e.record.updated_unix_ms);
                    gone.push((pid.clone(), e.origin.clone(), model.clone()));
                }
                keep
            });
            !bucket.is_empty()
        });
        for (pid, origin, model) in gone.iter().cloned() {
            dec(&mut self.per_peer, &pid);
            if !origin.is_empty() {
                dec(&mut self.per_origin, &origin);
                let k = (origin, model);
                if let Some(n) = self.per_origin_model.get_mut(&k) {
                    *n = n.saturating_sub(1);
                    if *n == 0 {
                        self.per_origin_model.remove(&k);
                    }
                }
            }
        }
        self.entries -= gone.len();
        (gone.len(), newest)
    }

    /// Total provider records across all models (for observability / bounds logging).
    pub fn len(&self) -> usize {
        self.entries
    }

    pub fn is_empty(&self) -> bool {
        self.entries == 0
    }

    /// Distinct model count (for logging).
    pub fn model_count(&self) -> usize {
        self.by_model.len()
    }
}

fn dec(counts: &mut HashMap<String, usize>, key: &str) {
    if let Some(n) = counts.get_mut(key) {
        *n = n.saturating_sub(1);
        if *n == 0 {
            counts.remove(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reply_stays_small_however_many_identities_announce() {
        let mut r = ProviderRegistry::new(1000);
        for i in 0..MAX_PROVIDERS_PER_MODEL {
            r.insert(rec("m", &format!("p{i}")), 1);
        }
        let a = r.providers_for("m", 2);
        assert_eq!(a.len(), MAX_REPLY_RECORDS);
        // A sample, not always the same set.
        let b = r.providers_for("m", 2);
        let c = r.providers_for("m", 2);
        assert!(a.iter().map(|x| &x.peer_id).collect::<Vec<_>>() != b.iter().map(|x| &x.peer_id).collect::<Vec<_>>()
            || b.iter().map(|x| &x.peer_id).collect::<Vec<_>>() != c.iter().map(|x| &x.peer_id).collect::<Vec<_>>());
        // Fewer than the cap: everyone.
        let mut small = ProviderRegistry::new(1000);
        for i in 0..5 {
            small.insert(rec("m", &format!("p{i}")), 1);
        }
        assert_eq!(small.providers_for("m", 2).len(), 5);
    }

    #[test]
    fn one_peer_cannot_fill_the_model_table() {
        let mut r = ProviderRegistry::new(1000);
        for i in 0..MAX_MODELS_PER_PEER + 50 {
            r.insert(rec(&format!("m{i}"), "flood"), 1);
        }
        assert_eq!(r.model_count(), MAX_MODELS_PER_PEER);
        // Its existing entries still refresh; other peers are unaffected.
        r.insert(rec("m0", "flood"), 5);
        assert_eq!(r.providers_for("m0", 6).len(), 1);
        r.insert(rec("m9999", "honest"), 5);
        assert_eq!(r.providers_for("m9999", 6).len(), 1);
    }

    fn rec(model: &str, peer: &str) -> PeerRecord {
        PeerRecord {
            peer_id: peer.into(),
            model_id: model.into(),
            libp2p_peer_id: format!("libp2p-{peer}"),
            // Signed at the epoch's first millisecond: dated (an undated record is refused since
            // phase 4) and within an hour of every `now` these tests use.
            updated_unix_ms: 1,
            ..Default::default()
        }
    }

    #[test]
    fn insert_query_and_refresh() {
        let mut r = ProviderRegistry::new(1000);
        r.insert(rec("m1", "p1"), 100);
        r.insert(rec("m1", "p2"), 200);
        r.insert(rec("m2", "p3"), 150);
        // newest-announce first within a model
        let m1: Vec<String> = r.providers_for("m1", 250).into_iter().map(|x| x.peer_id).collect();
        assert_eq!(m1, vec!["p2".to_string(), "p1".to_string()]);
        assert_eq!(r.providers_for("m2", 250).len(), 1);
        assert_eq!(r.providers_for("absent", 250).len(), 0);
        assert_eq!(r.len(), 3);
        // re-announce refreshes last_seen (moves p1 to front)
        r.insert(rec("m1", "p1"), 300);
        let m1b: Vec<String> = r.providers_for("m1", 350).into_iter().map(|x| x.peer_id).collect();
        assert_eq!(m1b, vec!["p1".to_string(), "p2".to_string()]);
        assert_eq!(r.len(), 3); // refresh, not a new row
    }

    #[test]
    fn ttl_expiry_on_query_and_reap() {
        let mut r = ProviderRegistry::new(1000);
        r.insert(rec("m1", "p1"), 100);
        r.insert(rec("m1", "p2"), 900);
        // at now=1100, p1 is 1000ms old (>= ttl) → excluded from query; p2 still fresh.
        let live: Vec<String> = r.providers_for("m1", 1100).into_iter().map(|x| x.peer_id).collect();
        assert_eq!(live, vec!["p2".to_string()]);
        // reap physically drops the stale one.
        assert_eq!(r.reap(1100), 1);
        assert_eq!(r.len(), 1);
        // reaping everything drops the empty model bucket.
        assert_eq!(r.reap(3000), 1);
        assert!(r.is_empty());
        assert_eq!(r.model_count(), 0);
    }

    #[test]
    fn rejects_empty_ids() {
        let mut r = ProviderRegistry::new(1000);
        r.insert(rec("", "p1"), 100);
        r.insert(rec("m1", ""), 100);
        assert!(r.is_empty());
    }

    #[test]
    fn a_full_model_refuses_new_providers_and_keeps_the_ones_it_has() {
        let mut r = ProviderRegistry::new(u64::MAX); // isolate the cap logic from TTL
        for i in 0..MAX_PROVIDERS_PER_MODEL {
            assert!(r.insert_from(rec("m", &format!("p{i}")), 1000 + i as u64, &format!("net{i}")));
        }
        assert!(!r.insert_from(rec("m", "pNEW"), 2_000, "netX"), "full: refused");
        assert!(r.by_model["m"].contains_key("p0"), "nobody pushed out");
        // A refresh of one already there still lands.
        assert!(r.insert_from(rec("m", "p0"), 2_001, "net0"));
    }

    /// The model table is bounded by the entry cap (each model holds an entry): full of distinct
    /// names, a new name is refused, as a new provider of a listed model is; the ones held stay; and
    /// room comes back as they expire, without waiting for the reaper. (It tested a model cap that
    /// equalled the entry cap and so never bound on its own: adversarial review 29 Nov.)
    #[test]
    fn a_full_registry_refuses_new_names_and_frees_room_as_entries_expire() {
        let mut r = ProviderRegistry::new(1_000);
        for i in 0..MAX_ENTRIES {
            assert!(r.insert(rec(&format!("m{i}"), &format!("p{}", i / MAX_MODELS_PER_PEER)), 100));
        }
        assert_eq!((r.model_count(), r.len()), (MAX_ENTRIES, MAX_ENTRIES));
        assert!(r.model_count() <= MAX_MODELS);
        assert!(!r.insert(rec("mNEW", "pNEW"), 200), "no room for a new model name");
        assert!(!r.insert(rec("m0", "pNEW"), 200), "nor for a new provider of a listed one");
        assert_eq!(r.providers_for("m0", 300).len(), 1, "the existing ones stay");
        // Once they've expired, room comes back without waiting for the reaper.
        assert!(r.insert(rec("mNEW", "pNEW"), 5_000));
        assert_eq!(r.model_count(), 1);
        assert_eq!(r.len(), 1);
    }

    /// The catalogue: every model with a fresh provider, its fresh providers counted, in model-id
    /// order; a model whose providers are all stale is left out before the reaper runs.
    #[test]
    fn the_catalogue_lists_fresh_models_with_their_counts_in_order() {
        let mut r = ProviderRegistry::new(1_000);
        r.insert(rec("zeta", "p1"), 100);
        r.insert(rec("alpha", "p1"), 100);
        r.insert(rec("alpha", "p2"), 900);
        r.insert(rec("alpha", "p3"), 950);
        r.insert(rec("mid", "p4"), 50); // stale by 1,100
        r.insert(rec("beta", "p5"), 1_000);
        let c = r.catalogue(1_100);
        let got: Vec<(&str, u32)> = c.iter().map(|e| (e.model_id.as_str(), e.providers)).collect();
        assert_eq!(got, vec![("alpha", 2), ("beta", 1)], "zeta's and mid's only providers are stale; alpha's p1 too");
        assert_eq!(r.catalogue(0).iter().map(|e| e.model_id.as_str()).collect::<Vec<_>>(), vec!["alpha", "beta", "mid", "zeta"]);
        assert!(ProviderRegistry::new(1_000).catalogue(0).is_empty());
    }

    #[test]
    fn one_network_cannot_fill_the_registry_whatever_identities_it_uses() {
        let mut r = ProviderRegistry::new(u64::MAX);
        let mut held = 0;
        for i in 0..2_000 {
            if r.insert_from(rec(&format!("m{}", i % 100), &format!("sybil{i}")), 1, "2001:db8:1::/48") {
                held += 1;
            }
        }
        assert_eq!(held, MAX_ENTRIES_PER_ORIGIN);
        // Nor fill one model's list: at most a handful of its providers per network.
        let mut one = ProviderRegistry::new(u64::MAX);
        let n = (0..100).filter(|i| one.insert_from(rec("popular", &format!("s{i}")), 1, "203.0.113.9")).count();
        assert_eq!(n, MAX_PER_ORIGIN_PER_MODEL);
        // Another network still gets in.
        assert!(r.insert_from(rec("m0", "honest"), 2, "49.207.0.0"));
    }

    #[test]
    fn a_padded_or_replayed_advert_is_refused() {
        let mut r = ProviderRegistry::new(u64::MAX);
        let mut padded = rec("m", "p");
        padded.operator_id = Some("x".repeat(MAX_STORED_RECORD_BYTES));
        assert!(!r.insert_from(padded, 1, "n"), "padded past the record cap");
        let mut fresh = rec("m", "p");
        fresh.updated_unix_ms = 5_000_000;
        assert!(r.insert_from(fresh.clone(), 5_000_000, "n"));
        let mut older = fresh.clone();
        older.updated_unix_ms = 4_000_000;
        assert!(!r.insert_from(older, 5_000_100, "n"), "an older record doesn't refresh a newer one");
        let mut stale = rec("m", "q");
        stale.updated_unix_ms = 1;
        assert!(!r.insert_from(stale, 2 * crate::dht::MAX_RECORD_AGE_MS, "n"), "over an hour old");
    }

    #[test]
    fn the_registry_never_holds_more_than_its_entry_cap() {
        let mut r = ProviderRegistry::new(u64::MAX);
        for i in 0..MAX_ENTRIES + 500 {
            r.insert_from(rec(&format!("m{}", i % MAX_MODELS), &format!("p{i}")), 1, &format!("net{}", i / 100));
        }
        assert_eq!(r.len(), MAX_ENTRIES);
        assert_eq!(r.len(), r.by_model.values().map(HashMap::len).sum::<usize>());
        // Counters stay in step through a reap.
        let mut r = ProviderRegistry::new(10);
        r.insert_from(rec("a", "p1"), 1, "n1");
        r.insert_from(rec("b", "p1"), 1, "n1");
        r.insert_from(rec("a", "p2"), 50, "n2");
        assert_eq!(r.reap(30), 2);
        assert_eq!((r.len(), r.per_peer.get("p1"), r.per_origin.get("n1"), r.per_origin["n2"]), (1, None, None, 1));
    }

    /// GPU test 2026-10-30: a dead provider stayed in every registry until its TTL; now a bootstrap
    /// removes it when it has gone (and a single model when withdrawn), counters and all.
    #[test]
    fn remove_peer_and_remove_model() {
        let mut r = ProviderRegistry::new(300_000);
        let rec = |pid: &str, lp: &str, m: &str, t: u64| PeerRecord {
            peer_id: pid.into(), libp2p_peer_id: lp.into(), model_id: m.into(), updated_unix_ms: t, ..Default::default()
        };
        assert!(r.insert_from(rec("a", "LA", "m1", 5), 10, "1.2.3.4"));
        assert!(r.insert_from(rec("a", "LA", "m2", 7), 10, "1.2.3.4"));
        assert!(r.insert_from(rec("b", "LB", "m1", 9), 10, "5.6.7.8"));
        assert!(r.serves("LA") && !r.serves("LX"));
        assert!(r.remove_model("LA", "m2"));
        assert!(!r.remove_model("LA", "m2"));
        assert_eq!(r.remove_peer("LA"), Some(5));
        assert_eq!(r.remove_peer("LA"), None);
        assert!(!r.serves("LA"));
        assert_eq!(r.len(), 1);
        assert_eq!(r.providers_for("m1", 10).len(), 1);
        assert_eq!(r.per_peer.get("a"), None, "counters follow");
        assert_eq!(r.per_origin.get("1.2.3.4"), None);
    }

    // ── 1 Dec 2026: copies of peer bootstraps' registries ──

    #[test]
    fn a_sync_page_carries_only_direct_entries_with_their_origin_and_age() {
        let mut r = ProviderRegistry::new(300_000);
        assert!(r.insert_from(rec("m", "direct"), 1_000, "198.51.100.1"));
        assert!(r.insert_synced(rec("m", "copy"), "203.0.113.9", "B", 1_000, 1_000));
        let page = r.sync_page(None, 4_000);
        assert_eq!(page.items.len(), 1, "a copy is never passed on: {page:?}");
        assert_eq!(page.items[0].record.peer_id, "direct");
        assert_eq!(page.items[0].origin, "198.51.100.1");
        assert_eq!(page.items[0].age_ms, 3_000);
        assert!(page.next.is_none());
        // Stale direct entries aren't sent either.
        assert!(r.sync_page(None, 400_000).items.is_empty());
    }

    #[test]
    fn sync_pages_cover_every_entry_once_in_order() {
        use crate::registry_proto::SYNC_PAGE;
        let mut r = ProviderRegistry::new(300_000);
        let n = SYNC_PAGE * 2 + 5;
        for i in 0..n {
            assert!(r.insert(rec(&format!("m{}", i % 7), &format!("p{i:04}")), 10));
        }
        let (mut seen, mut after, mut pages) = (Vec::new(), None, 0);
        loop {
            let page = r.sync_page(after.as_ref(), 20);
            pages += 1;
            assert!(page.items.len() <= SYNC_PAGE);
            seen.extend(page.items.iter().map(|i| (i.record.model_id.clone(), i.record.peer_id.clone())));
            match page.next {
                Some(c) => after = Some(c),
                None => break,
            }
        }
        assert_eq!(pages, 3);
        let mut sorted = seen.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted, seen, "in order, no repeats");
        assert_eq!(seen.len(), n, "every entry");
    }

    #[test]
    fn a_copy_never_displaces_a_direct_entry_and_a_direct_advert_takes_over_a_copy() {
        let mut r = ProviderRegistry::new(300_000);
        assert!(r.insert_from(rec("m", "p"), 1_000, "198.51.100.1"));
        assert!(r.insert_synced(rec("m", "p"), "203.0.113.9", "B", 5_000, 5_000), "held (as the direct entry)");
        assert_eq!(r.synced_len(), 0);
        assert_eq!(r.by_model["m"]["p"].last_seen_ms, 1_000, "a copy doesn't refresh a direct entry");
        assert_eq!(r.sync_page(None, 2_000).items.len(), 1);

        assert!(r.insert_synced(rec("m", "q"), "203.0.113.9", "B", 1_000, 1_000));
        assert_eq!(r.synced_len(), 1);
        assert!(!r.serves("libp2p-q"), "a copy isn't ours to watch");
        assert!(r.insert_from(rec("m", "q"), 2_000, "192.0.2.7"));
        assert_eq!(r.synced_len(), 0, "it announced to us directly: no longer a copy");
        assert!(r.serves("libp2p-q"));
        assert_eq!(r.per_origin.get("203.0.113.9"), None, "the copy's origin count went with it");
        assert_eq!(r.per_origin.get("192.0.2.7"), Some(&1));
        assert_eq!(r.len(), 2);
    }

    #[test]
    fn a_complete_pass_drops_only_that_peers_copies_it_did_not_hold() {
        let mut r = ProviderRegistry::new(300_000);
        r.insert_synced(rec("m", "kept"), "o1", "B", 1_000, 1_000);
        r.insert_synced(rec("m", "gone"), "o2", "B", 1_000, 1_000);
        r.insert_synced(rec("m", "other"), "o3", "C", 1_000, 1_000);
        r.insert_from(rec("m", "direct"), 1_000, "o4");
        // The next pass from B (started at 2_000) holds only "kept".
        r.insert_synced(rec("m", "kept"), "o1", "B", 2_000, 2_000);
        assert_eq!(r.drop_unsynced("B", 2_000), 1);
        let left: std::collections::BTreeSet<String> = r.providers_for("m", 2_500).into_iter().map(|p| p.peer_id).collect();
        assert_eq!(left, ["direct", "kept", "other"].into_iter().map(String::from).collect());
    }

    #[test]
    fn a_provider_leaving_us_keeps_its_copies_and_a_copy_expires_with_the_original() {
        let mut r = ProviderRegistry::new(10_000);
        r.insert_from(rec("m1", "p"), 1_000, "o");
        // Its other model reached us only through a peer bootstrap, heard there 4 s before.
        r.insert_synced(rec("m2", "p"), "o", "B", 5_000 - 4_000, 5_000);
        assert!(r.remove_peer("libp2p-p").is_some());
        assert!(r.providers_for("m1", 5_000).is_empty());
        assert_eq!(r.providers_for("m2", 5_000).len(), 1, "the copy stays for the next pass to judge");
        assert!(r.remove_peer("libp2p-p").is_none(), "nothing direct left to report gone");
        // Heard 4 s before the pass at 5 s, with a 10 s TTL: gone at 11 s, not 15 s.
        assert_eq!(r.providers_for("m2", 10_999).len(), 1);
        assert!(r.providers_for("m2", 11_000).is_empty());
    }

    #[test]
    fn copies_count_against_the_same_caps_as_direct_entries() {
        let mut r = ProviderRegistry::new(300_000);
        for i in 0..MAX_PER_ORIGIN_PER_MODEL {
            assert!(r.insert_from(rec("m", &format!("d{i}")), 1, "net"));
        }
        assert!(!r.insert_synced(rec("m", "c"), "net", "B", 1, 1), "one network's providers count once across bootstraps");
        assert!(r.insert_synced(rec("m", "c"), "elsewhere", "B", 1, 1));
        assert!(!r.insert_synced(rec("m", "x"), "elsewhere", "", 1, 1), "a copy names its bootstrap");
    }

    // ── Review 1 Dec ──

    /// A copy never keeps out a provider connected to us: a direct entry that finds the model's list
    /// full of copies takes a copy's place.
    #[test]
    fn a_direct_entry_takes_the_place_of_a_copy_when_full() {
        let mut r = ProviderRegistry::new(300_000);
        for i in 0..MAX_PROVIDERS_PER_MODEL {
            assert!(r.insert_synced(rec("m", &format!("c{i}")), &format!("10.0.{}.{}", i / 250, i % 250), "B", 1_000, 1_000));
        }
        assert!(r.insert_from(rec("m", "direct"), 2_000, "198.51.100.1"), "room made from a copy");
        assert_eq!(r.by_model["m"].len(), MAX_PROVIDERS_PER_MODEL);
        assert_eq!(r.synced_len(), MAX_PROVIDERS_PER_MODEL - 1);
        // A copy, though, never pushes out another copy or a direct entry.
        assert!(!r.insert_synced(rec("m", "late-copy"), "10.9.9.9", "C", 2_000, 2_000));
    }

    /// A provider whose copy is held, announcing to us from a network with no room, keeps its copy
    /// (it used to lose it, and was listed nowhere here).
    #[test]
    fn a_copy_stays_when_its_direct_takeover_has_no_room() {
        let mut r = ProviderRegistry::new(300_000);
        for i in 0..MAX_ENTRIES_PER_ORIGIN {
            assert!(r.insert_from(rec(&format!("m{i}"), &format!("d{i}")), 1_000, "198.51.100.1"));
        }
        assert!(r.insert_synced(rec("x", "p"), "203.0.113.9", "B", 1_000, 1_000));
        assert!(!r.insert_from(rec("x", "p"), 2_000, "198.51.100.1"), "its network is full");
        assert_eq!(r.providers_for("x", 2_000).len(), 1, "the copy is still there");
        assert_eq!(r.synced_len(), 1);
    }

    /// A withdrawn model doesn't come back as a copy from a peer bootstrap that missed the
    /// withdrawal, nor as a replay of an older record; a newer announcement brings it back.
    #[test]
    fn a_withdrawal_keeps_older_records_of_the_model_out() {
        let mut r = ProviderRegistry::new(300_000);
        assert!(r.insert_from(rec_at("m", "p", 5_000), 5_000, "o"));
        assert!(r.withdraw("libp2p-p", "m", 6_000, 6_000));
        assert!(!r.insert_synced(rec_at("m", "p", 5_000), "o", "B", 6_500, 6_500), "a copy from before the withdrawal");
        assert!(!r.insert_from(rec_at("m", "p", 6_000), 6_500, "o"), "a replay");
        assert!(r.insert_from(rec_at("m", "p", 7_000), 7_000, "o"), "announced again since");
    }

    /// The "provider gone" check's lookup: only the provider's direct entries, never the copies (the
    /// asker's own entry came back to it as a copy, and the provider was never reported gone).
    #[test]
    fn a_gone_check_sees_direct_entries_only() {
        let mut r = ProviderRegistry::new(300_000);
        r.insert_synced(rec("m", "p"), "o", "A", 1_000, 1_000);
        assert!(r.direct_records_of("libp2p-p", 2_000).is_empty(), "a copy of A's entry isn't A's provider here");
        r.insert_from(rec("n", "p"), 2_000, "o2");
        let got = r.direct_records_of("libp2p-p", 2_500);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].model_id, "n");
        assert!(r.direct_records_of("libp2p-p", 2_000 + 300_000).is_empty(), "stale: not listed");
    }

    fn rec_at(model: &str, peer: &str, at: u64) -> PeerRecord {
        PeerRecord { updated_unix_ms: at, ..rec(model, peer) }
    }
}
