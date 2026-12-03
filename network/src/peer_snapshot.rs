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

//! Phase 4, design note 1 (1 Dec 2026): the model list from peers when no bootstrap answers.
//!
//! A node that couldn't read the model list from any bootstrap asks up to [`ASK_PEERS`] of the peers
//! it is connected to for a page of the provider records they know (the registry protocol's `sync`
//! query; an agent answers it, at most [`ANSWER_BURST`] pages at once per asker, then one per
//! [`ANSWER_EVERY`]). A signature proves who wrote a record, not that its author is a real provider:
//! identities cost nothing, and a peer could hand over records of thousands it made up. So what comes
//! this way is kept apart, **unconfirmed** ([`Unconfirmed`]): bounded per source, per provider and in
//! all, only records signed within [`crate::dht::MAX_RECORD_AGE_MS`], never mixed into the providers
//! the node knows, and shown as such. A provider becomes known the way any other does once the node
//! connects to it (the connection proves the peer id is live), and a lookup falls back on the
//! unconfirmed ones only when it has nothing else.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::types::PeerRecord;

/// Peers asked at once when no bootstrap answers.
pub const ASK_PEERS: usize = 3;
/// Pages one asker may have at once from an agent, then one per [`ANSWER_EVERY`].
pub const ANSWER_BURST: f64 = 5.0;
pub const ANSWER_EVERY: Duration = Duration::from_secs(2);
/// Pages an agent answers in all, whoever asks: [`ALL_BURST`] at once, then one per [`ALL_EVERY`]
/// (review 1 Dec: identities cost nothing, so a per-asker limit alone let one host with fresh peer
/// ids take a page each, about 1,000 times the bytes it sent).
pub const ALL_BURST: f64 = 20.0;
pub const ALL_EVERY: Duration = Duration::from_millis(250);
/// Askers remembered at most (then the eighth heard from longest ago are forgotten).
pub const MAX_ASKERS: usize = 4096;
/// An agent answers only a peer connected to it directly (not through a relay) for at least this
/// long (review 2 Dec, accepted risk 3): reading the lists of many agents takes holding a connection
/// to each for a minute, each one counted against that agent's own connection caps, and a relay
/// isn't made to carry the pages.
pub const MIN_CONNECTED: Duration = Duration::from_secs(60);
/// Pages one network (an IPv4 address, an IPv6 /48) may have from an agent in [`HOUR`]: one full
/// read ([`MAX_PAGES`]). The per-second limits above bound bursts; this bounds the total, keyed by
/// network since peer ids cost nothing.
pub const PAGES_PER_HOUR: u32 = MAX_PAGES as u32;
pub const HOUR: Duration = Duration::from_secs(3600);
/// How long a built page source (the fresh records, sorted) is reused.
pub const SOURCE_REUSE: Duration = Duration::from_secs(5);
/// Pages read from one peer in one go at most (with [`crate::registry_proto::SYNC_PAGE`] records each).
pub const MAX_PAGES: usize = 8;
/// Unconfirmed records held in all, from any one source, and of any one provider.
pub const MAX_ENTRIES: usize = 1024;
pub const MAX_FROM_ONE_SOURCE: usize = 128;
pub const MAX_PER_PROVIDER: usize = 32;
/// Source networks remembered per record (two make it agreed).
pub const MAX_SOURCES: usize = 4;
/// Records of a model offered by a lookup when no two source networks agree on any (review 2 Dec:
/// one host's made-up providers could otherwise be all a lookup tried).
pub const MAX_SINGLE_SOURCE_OFFERED: usize = 2;

/// Records learnt from peers, not yet confirmed by a connection to their provider.
#[derive(Debug, Default)]
pub struct Unconfirmed {
    /// (provider libp2p id, model) → (record, the peer that sent it).
    /// (provider, model) → (record, the source network that brought it first, every distinct source
    /// network that sent it, at most [`MAX_SOURCES`]).
    entries: HashMap<(String, String), (PeerRecord, String, Vec<String>)>,
    per_source: HashMap<String, usize>,
    per_provider: HashMap<String, usize>,
    /// (provider, model) → when its provider withdrew it (unix ms): a record no newer is refused,
    /// and one held goes (review 1 Dec: a held record came back into the known providers when the
    /// provider was next reached, after it had withdrawn the model).
    withdrawn: HashMap<(String, String), u64>,
}

/// Withdrawals remembered at most.
const MAX_WITHDRAWN: usize = 1024;

impl Unconfirmed {
    /// Hold `record` (already verified by the caller: signature, content, age) from `source`, the
    /// network the peer that sent it is on (its IPv4 address or IPv6 /48, not its peer id: identities
    /// cost nothing, networks don't; review 2 Dec), unless the caps are reached. A newer record for
    /// the same provider and model replaces the one held (its count stays with the first source).
    /// Returns whether it is held now.
    pub fn insert(&mut self, record: PeerRecord, source: &str) -> bool {
        let key = (record.libp2p_peer_id.clone(), record.model_id.clone());
        if self.withdrawn.get(&key).is_some_and(|at| record.updated_unix_ms <= *at) {
            return false;
        }
        if let Some((held, _, sources)) = self.entries.get_mut(&key) {
            if record.updated_unix_ms > held.updated_unix_ms {
                *held = record;
            }
            if sources.len() < MAX_SOURCES && !sources.iter().any(|x| x == source) {
                sources.push(source.to_string());
            }
            return true;
        }
        if self.entries.len() >= MAX_ENTRIES
            || self.per_source.get(source).copied().unwrap_or(0) >= MAX_FROM_ONE_SOURCE
            || self.per_provider.get(&key.0).copied().unwrap_or(0) >= MAX_PER_PROVIDER
        {
            return false;
        }
        *self.per_source.entry(source.to_string()).or_default() += 1;
        *self.per_provider.entry(key.0.clone()).or_default() += 1;
        self.entries.insert(key, (record, source.to_string(), vec![source.to_string()]));
        true
    }

    /// The records of provider `libp2p_peer_id`, taken out (it was just reached: they are confirmed),
    /// those still fresh at `now_ms` (a stale one is only dropped).
    pub fn take_provider(&mut self, libp2p_peer_id: &str, now_ms: u64) -> Vec<PeerRecord> {
        let keys: Vec<(String, String)> = self.entries.keys().filter(|(p, _)| p == libp2p_peer_id).cloned().collect();
        keys.into_iter()
            .filter_map(|k| self.remove(&k))
            .filter(|r| crate::dht::check_record_age(r, now_ms).is_ok())
            .collect()
    }

    /// Provider `libp2p_peer_id` withdrew `model` at `at_ms`: its record held goes, and an older one
    /// is refused from now on.
    pub fn withdraw(&mut self, libp2p_peer_id: &str, model: &str, at_ms: u64, now_ms: u64) {
        let key = (libp2p_peer_id.to_string(), model.to_string());
        self.remove(&key);
        if self.withdrawn.len() >= MAX_WITHDRAWN {
            self.withdrawn.retain(|_, at| at.saturating_add(crate::dht::MAX_RECORD_AGE_MS) >= now_ms);
        }
        if self.withdrawn.len() < MAX_WITHDRAWN {
            let at = self.withdrawn.entry(key).or_insert(0);
            *at = (*at).max(at_ms);
        }
    }

    /// Provider `libp2p_peer_id` left (it said so, or the bootstraps report it gone): its records go.
    pub fn forget_provider(&mut self, libp2p_peer_id: &str) {
        let keys: Vec<(String, String)> = self.entries.keys().filter(|(p, _)| p == libp2p_peer_id).cloned().collect();
        for k in keys {
            self.remove(&k);
        }
    }

    /// The fresh unconfirmed records for `model` (signed within the record age limit at `now_ms`) a
    /// lookup offers: those two or more source networks sent, or, when there are none, at most
    /// [`MAX_SINGLE_SOURCE_OFFERED`] of the others.
    pub fn for_model(&self, model: &str, now_ms: u64) -> Vec<PeerRecord> {
        let fresh: Vec<&(PeerRecord, String, Vec<String>)> = self
            .entries
            .iter()
            .filter(|((_, m), (r, _, _))| m == model && crate::dht::check_record_age(r, now_ms).is_ok())
            .map(|(_, v)| v)
            .collect();
        let agreed: Vec<PeerRecord> = fresh.iter().filter(|(_, _, srcs)| srcs.len() >= 2).map(|(r, _, _)| r.clone()).collect();
        if !agreed.is_empty() {
            return agreed;
        }
        use rand::seq::SliceRandom;
        let mut one: Vec<PeerRecord> = fresh.into_iter().map(|(r, _, _)| r.clone()).collect();
        one.shuffle(&mut rand::thread_rng());
        one.truncate(MAX_SINGLE_SOURCE_OFFERED);
        one
    }

    /// The models only unconfirmed records name (for the status endpoint), sorted.
    pub fn models(&self, now_ms: u64) -> Vec<String> {
        let mut out: Vec<String> = self
            .entries
            .iter()
            .filter(|(_, (r, _, _))| crate::dht::check_record_age(r, now_ms).is_ok())
            .map(|((_, m), _)| m.clone())
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// Drop the records past the age limit. Returns how many.
    pub fn reap(&mut self, now_ms: u64) -> usize {
        let old: Vec<(String, String)> = self
            .entries
            .iter()
            .filter(|(_, (r, _, _))| crate::dht::check_record_age(r, now_ms).is_err())
            .map(|(k, _)| k.clone())
            .collect();
        old.iter().filter_map(|k| self.remove(k)).count()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn remove(&mut self, key: &(String, String)) -> Option<PeerRecord> {
        let (record, source, _) = self.entries.remove(key)?;
        for (map, k) in [(&mut self.per_source, source.as_str()), (&mut self.per_provider, key.0.as_str())] {
            if let Some(n) = map.get_mut(k) {
                *n = n.saturating_sub(1);
                if *n == 0 {
                    map.remove(k);
                }
            }
        }
        Some(record)
    }
}

/// How often peers may ask this agent for a snapshot page: per asker, and in all.
#[derive(Debug)]
pub struct AnswerRate {
    tokens: HashMap<libp2p::PeerId, (f64, Instant)>,
    all: (f64, Option<Instant>),
}

impl Default for AnswerRate {
    fn default() -> Self {
        Self { tokens: HashMap::new(), all: (ALL_BURST, None) }
    }
}

impl AnswerRate {
    /// Whether `peer` may have a page now (takes a token from its bucket and from the shared one).
    pub fn take(&mut self, peer: libp2p::PeerId, now: Instant) -> bool {
        // The shared budget first: a stream of new identities costs nothing past it.
        let (all, at) = &mut self.all;
        let refill = at.map_or(0.0, |t| now.saturating_duration_since(t).as_secs_f64() / ALL_EVERY.as_secs_f64());
        *all = (*all + refill).min(ALL_BURST);
        *at = Some(now);
        if *all < 1.0 {
            return false;
        }
        if !self.tokens.contains_key(&peer) && self.tokens.len() >= MAX_ASKERS {
            // An eighth at once, those heard from longest ago: one scan per 512 new askers.
            let n = MAX_ASKERS / 8;
            let mut order: Vec<(Instant, libp2p::PeerId)> = self.tokens.iter().map(|(p, (_, at))| (*at, *p)).collect();
            order.select_nth_unstable_by_key(n - 1, |(at, _)| *at);
            for (_, p) in &order[..n] {
                self.tokens.remove(p);
            }
        }
        let (tokens, at) = self.tokens.entry(peer).or_insert((ANSWER_BURST, now));
        let refill = now.saturating_duration_since(*at).as_secs_f64() / ANSWER_EVERY.as_secs_f64();
        *tokens = (*tokens + refill).min(ANSWER_BURST);
        *at = now;
        if *tokens < 1.0 {
            return false;
        }
        *tokens -= 1.0;
        self.all.0 -= 1.0;
        true
    }

    #[cfg(test)]
    fn askers(&self) -> usize {
        self.tokens.len()
    }
}

/// Why a snapshot query isn't answered (for the log), or `None`: answer it.
/// `direct_since` is when the asker's oldest direct (non-relayed) connection opened, if any.
pub fn refuse_asker(direct_since: Option<Instant>, now: Instant) -> Option<&'static str> {
    match direct_since {
        None => Some("not connected directly"),
        Some(t) if now.saturating_duration_since(t) < MIN_CONNECTED => Some("connected for less than a minute"),
        Some(_) => None,
    }
}

/// Pages answered per network in the current hour.
#[derive(Debug, Default)]
pub struct HourlyPages {
    by_network: HashMap<String, (u32, Instant)>,
}

impl HourlyPages {
    /// Whether `network` may have one more page now (counts it if so).
    pub fn take(&mut self, network: &str, now: Instant) -> bool {
        if !self.by_network.contains_key(network) && self.by_network.len() >= MAX_ASKERS {
            // Windows that are over first; else the oldest windows.
            self.by_network.retain(|_, (_, start)| now.saturating_duration_since(*start) < HOUR);
            if self.by_network.len() >= MAX_ASKERS {
                let n = MAX_ASKERS / 8;
                let mut order: Vec<(Instant, String)> = self.by_network.iter().map(|(k, (_, t))| (*t, k.clone())).collect();
                order.select_nth_unstable_by_key(n - 1, |(t, _)| *t);
                for (_, k) in &order[..n] {
                    self.by_network.remove(k);
                }
            }
        }
        let (pages, start) = self.by_network.entry(network.to_string()).or_insert((0, now));
        if now.saturating_duration_since(*start) >= HOUR {
            *pages = 0;
            *start = now;
        }
        if *pages >= PAGES_PER_HOUR {
            return false;
        }
        *pages += 1;
        true
    }

    #[cfg(test)]
    fn networks(&self) -> usize {
        self.by_network.len()
    }
}

/// The fresh provider records sorted for paging: built at most every [`SOURCE_REUSE`] (review 1 Dec:
/// every page sorted the whole list again).
#[derive(Debug, Default)]
pub struct PageSource {
    built: Option<(Instant, Vec<PeerRecord>)>,
}

impl PageSource {
    /// The page after `after`, from `records` as they were at most [`SOURCE_REUSE`] ago.
    pub fn page<'a>(
        &mut self,
        records: impl Iterator<Item = &'a PeerRecord>,
        after: Option<&crate::registry_proto::SyncCursor>,
        now: Instant,
        now_ms: u64,
    ) -> crate::registry_proto::SyncPage {
        if self.built.as_ref().is_none_or(|(at, _)| now.saturating_duration_since(*at) >= SOURCE_REUSE) {
            let mut all: Vec<PeerRecord> = records.filter(|r| crate::dht::check_record_age(r, now_ms).is_ok()).cloned().collect();
            all.sort_by(|a, b| (a.model_id.as_str(), a.libp2p_peer_id.as_str()).cmp(&(b.model_id.as_str(), b.libp2p_peer_id.as_str())));
            self.built = Some((now, all));
        }
        let all = &self.built.as_ref().expect("built").1;
        page_of(all.iter(), after, now_ms)
    }
}

/// Whether a peer's snapshot page is well formed: no more than a page, and a next cursor past both
/// the page asked for and its own last record (review 1 Dec: one page could carry a reply's worth,
/// thousands of records to verify, and a cursor going nowhere kept the pages coming).
pub fn page_is_sound(page: &crate::registry_proto::SyncPage, after: Option<&crate::registry_proto::SyncCursor>) -> bool {
    use crate::registry_proto::SYNC_PAGE;
    if page.items.len() > SYNC_PAGE {
        return false;
    }
    let Some(next) = &page.next else { return true };
    let key = |m: &str, p: &str| (m.to_string(), p.to_string());
    let next_key = key(&next.model_id, &next.peer_id);
    after.is_none_or(|a| next_key > key(&a.model_id, &a.peer_id))
        && page.items.last().is_none_or(|l| next_key >= key(&l.record.model_id, &l.record.libp2p_peer_id))
}

/// A page of the provider records this agent knows (fresh ones only), after `after` in (model id,
/// provider id) order: the answer to a peer's snapshot query.
pub fn page_of<'a>(
    records: impl Iterator<Item = &'a PeerRecord>,
    after: Option<&crate::registry_proto::SyncCursor>,
    now_ms: u64,
) -> crate::registry_proto::SyncPage {
    use crate::registry_proto::{SyncCursor, SyncItem, SyncPage, SYNC_PAGE};
    let mut all: Vec<&PeerRecord> = records
        .filter(|r| crate::dht::check_record_age(r, now_ms).is_ok())
        .filter(|r| after.map_or(true, |a| (r.model_id.as_str(), r.libp2p_peer_id.as_str()) > (a.model_id.as_str(), a.peer_id.as_str())))
        .collect();
    all.sort_by(|a, b| (a.model_id.as_str(), a.libp2p_peer_id.as_str()).cmp(&(b.model_id.as_str(), b.libp2p_peer_id.as_str())));
    let more = all.len() > SYNC_PAGE;
    all.truncate(SYNC_PAGE);
    let next = if more { all.last().map(|r| SyncCursor { model_id: r.model_id.clone(), peer_id: r.libp2p_peer_id.clone() }) } else { None };
    SyncPage {
        items: all
            .into_iter()
            .map(|r| SyncItem { record: r.clone(), origin: String::new(), age_ms: now_ms.saturating_sub(r.updated_unix_ms) })
            .collect(),
        next,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Review 2 Dec (accepted risk 3): only a direct connection a minute old is answered.
    #[test]
    fn only_a_direct_connection_a_minute_old_is_answered() {
        let now = Instant::now() + Duration::from_secs(3600);
        assert_eq!(refuse_asker(None, now), Some("not connected directly"), "relayed only");
        assert_eq!(refuse_asker(Some(now - Duration::from_secs(5)), now), Some("connected for less than a minute"));
        assert_eq!(refuse_asker(Some(now - MIN_CONNECTED + Duration::from_millis(1)), now), Some("connected for less than a minute"));
        assert_eq!(refuse_asker(Some(now - MIN_CONNECTED), now), None);
    }

    /// Review 2 Dec (accepted risk 3): one full read per network per hour, whatever peer ids it uses.
    #[test]
    fn a_network_gets_one_full_read_an_hour() {
        let t0 = Instant::now();
        let mut h = HourlyPages::default();
        for i in 0..PAGES_PER_HOUR {
            assert!(h.take("203.0.113.7", t0 + Duration::from_secs(i as u64)), "page {i}");
        }
        assert!(!h.take("203.0.113.7", t0 + Duration::from_secs(60)), "a ninth page in the hour");
        assert!(h.take("198.51.100.1", t0 + Duration::from_secs(60)), "another network is apart");
        assert!(!h.take("203.0.113.7", t0 + HOUR - Duration::from_secs(1)));
        assert!(h.take("203.0.113.7", t0 + HOUR), "a new hour");
        // Bounded: networks past the limit push the oldest windows out.
        for i in 0..(MAX_ASKERS + 10) {
            h.take(&format!("net-{i}"), t0 + Duration::from_secs(10 + i as u64));
        }
        assert!(h.networks() <= MAX_ASKERS);
    }

    fn rec(provider: &str, model: &str, at: u64) -> PeerRecord {
        PeerRecord { libp2p_peer_id: provider.into(), peer_id: format!("n-{provider}"), model_id: model.into(), updated_unix_ms: at, ..Default::default() }
    }

    #[test]
    fn one_source_one_provider_and_the_total_are_bounded() {
        let now = 10_000_000;
        let mut u = Unconfirmed::default();
        // One peer handing over records of many made-up providers: its share only.
        let held = (0..1_000).filter(|i| u.insert(rec(&format!("p{i}"), "m", now), "liar")).count();
        assert_eq!(held, MAX_FROM_ONE_SOURCE);
        // One provider's models, from many sources: its share only.
        let held = (0..100).filter(|i| u.insert(rec("busy", &format!("m{i}"), now), &format!("s{i}"))).count();
        assert_eq!(held, MAX_PER_PROVIDER);
        // In all.
        for s in 0..40 {
            for i in 0..MAX_FROM_ONE_SOURCE {
                u.insert(rec(&format!("q{s}-{i}"), "m", now), &format!("src{s}"));
            }
        }
        assert_eq!(u.len(), MAX_ENTRIES);
    }

    #[test]
    fn a_connection_confirms_a_providers_records_and_frees_their_room() {
        let now = 10_000_000;
        let mut u = Unconfirmed::default();
        assert!(u.insert(rec("p", "a", now), "s"));
        assert!(u.insert(rec("p", "b", now), "s"));
        assert!(u.insert(rec("q", "a", now), "s"));
        // A newer record replaces the held one; an older one doesn't.
        assert!(u.insert(rec("p", "a", now + 5), "other"));
        assert!(u.insert(rec("p", "a", now + 1), "other"));
        let mut got = u.take_provider("p", now);
        got.sort_by(|x, y| x.model_id.cmp(&y.model_id));
        assert_eq!(got.iter().map(|r| (r.model_id.as_str(), r.updated_unix_ms)).collect::<Vec<_>>(), vec![("a", now + 5), ("b", now)]);
        assert_eq!(u.len(), 1);
        assert_eq!(u.per_source.get("s"), Some(&1), "the room is free again");
        assert!(u.take_provider("p", now).is_empty());
    }

    #[test]
    fn only_fresh_records_are_offered_or_kept() {
        let now = 10_000_000;
        let mut u = Unconfirmed::default();
        u.insert(rec("p", "m", now - 1_000), "s");
        u.insert(rec("q", "m", now - crate::dht::MAX_RECORD_AGE_MS - 1), "s");
        u.insert(rec("r", "other", now), "s");
        assert_eq!(u.for_model("m", now).len(), 1);
        assert_eq!(u.models(now), vec!["m".to_string(), "other".to_string()]);
        assert_eq!(u.reap(now), 1);
        assert_eq!(u.len(), 2);
    }

    /// Review 1 Dec: a model its provider withdrew neither stays nor comes back through a snapshot;
    /// a provider that left takes its records with it; a stale record isn't confirmed.
    #[test]
    fn withdrawn_departed_and_stale_records_are_not_confirmed() {
        let now = 10_000_000;
        let mut u = Unconfirmed::default();
        u.insert(rec("p", "m", now - 5_000), "s");
        u.withdraw("p", "m", now - 1_000, now);
        assert!(u.is_empty());
        assert!(!u.insert(rec("p", "m", now - 5_000), "s2"), "an older record of it, from another source");
        assert!(u.insert(rec("p", "m", now), "s"), "announced again since");
        u.insert(rec("q", "a", now), "s");
        u.forget_provider("q");
        assert!(u.take_provider("q", now).is_empty());
        u.insert(rec("r", "a", now - crate::dht::MAX_RECORD_AGE_MS + 1_000), "s");
        assert!(u.take_provider("r", now + 2_000).is_empty(), "stale by the time it is reached");
    }

    #[test]
    fn many_identities_share_one_budget_and_are_not_all_remembered() {
        let t0 = Instant::now();
        let mut r = AnswerRate::default();
        let got = (0..1_000).filter(|_| r.take(libp2p::PeerId::random(), t0)).count();
        assert_eq!(got, ALL_BURST as usize, "fresh identities don't each get a burst");
        assert!(r.take(libp2p::PeerId::random(), t0 + ALL_EVERY), "the budget refills");
        let mut r = AnswerRate::default();
        for i in 0..(MAX_ASKERS + 10) {
            r.take(libp2p::PeerId::random(), t0 + ALL_EVERY * (i as u32 + 1));
        }
        assert!(r.askers() <= MAX_ASKERS, "{}", r.askers());
    }

    #[test]
    fn an_unsound_page_is_refused() {
        use crate::registry_proto::{SyncCursor, SyncItem, SyncPage, SYNC_PAGE};
        let item = |p: &str| SyncItem { record: rec(p, "m", 1), origin: String::new(), age_ms: 0 };
        let cur = |p: &str| SyncCursor { model_id: "m".into(), peer_id: p.into() };
        let big = SyncPage { items: (0..SYNC_PAGE + 1).map(|i| item(&format!("p{i:03}"))).collect(), next: None };
        assert!(!page_is_sound(&big, None), "more than a page");
        let ok = SyncPage { items: vec![item("a"), item("b")], next: Some(cur("b")) };
        assert!(page_is_sound(&ok, None));
        assert!(page_is_sound(&ok, Some(&cur("0"))));
        assert!(!page_is_sound(&ok, Some(&cur("c"))), "a next cursor before the one asked for");
        let back = SyncPage { items: vec![item("a"), item("b")], next: Some(cur("a0")) };
        assert!(!page_is_sound(&back, None), "a next cursor before its own last record");
    }

    /// Review 2 Dec: what one network alone sent is offered sparingly (two a model); what two agree
    /// on, fully.
    #[test]
    fn a_lookup_offers_what_two_networks_agree_on() {
        let now = 10_000_000;
        let mut u = Unconfirmed::default();
        for i in 0..10 {
            u.insert(rec(&format!("fake{i}"), "m", now), "203.0.113.9");
        }
        assert_eq!(u.for_model("m", now).len(), MAX_SINGLE_SOURCE_OFFERED, "one network's ten: two offered");
        u.insert(rec("real", "m", now), "198.51.100.1");
        u.insert(rec("real", "m", now), "192.0.2.7");
        let got = u.for_model("m", now);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].libp2p_peer_id, "real", "agreed by two networks: offered, alone");
        // The same network twice isn't two.
        u.insert(rec("fake0", "m", now), "203.0.113.9");
        assert_eq!(u.for_model("m", now).len(), 1);
    }

    #[test]
    fn an_asker_gets_a_burst_of_pages_then_one_every_two_seconds() {
        let t0 = Instant::now();
        let mut r = AnswerRate::default();
        let p = libp2p::PeerId::random();
        assert_eq!((0..10).filter(|_| r.take(p, t0)).count(), ANSWER_BURST as usize);
        assert!(!r.take(p, t0 + Duration::from_secs(1)));
        assert!(r.take(p, t0 + Duration::from_secs(2)));
        assert!(r.take(libp2p::PeerId::random(), t0), "another asker has its own");
    }

    #[test]
    fn pages_hold_only_fresh_records_in_order_and_cover_them_once() {
        use crate::registry_proto::SYNC_PAGE;
        let now = 10_000_000;
        let mut all: Vec<PeerRecord> = (0..SYNC_PAGE + 10).map(|i| rec(&format!("p{i:03}"), "m", now)).collect();
        all.push(rec("stale", "m", now - crate::dht::MAX_RECORD_AGE_MS - 1));
        let first = page_of(all.iter(), None, now);
        assert_eq!(first.items.len(), SYNC_PAGE);
        let second = page_of(all.iter(), first.next.as_ref(), now);
        assert_eq!(second.items.len(), 10);
        assert!(second.next.is_none());
        assert!(!first.items.iter().chain(&second.items).any(|i| i.record.libp2p_peer_id == "stale"));
    }
}
