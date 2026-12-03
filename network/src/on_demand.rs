// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Phase 2b of the bootstrap scaling plan: on-demand consumers.
//!
//! Every connected user costs each bootstrap a connection and the CPU to forward every
//! announcement to it, whether the user is doing anything or not. Most users are consumers sitting
//! idle. A node in [`ConsumerConnection::OnDemand`] mode that doesn't share models and hasn't used
//! the network for [`IDLE_AFTER`] closes its connections and keeps none:
//!
//! - it reads the model list from a bootstrap's registry every [`PULL_MIN`]–[`PULL_MAX`] (random,
//!   so a bootstrap restart doesn't bring every pull at once): a catalogue of model ids and
//!   provider counts, with a tag so an unchanged list costs one line
//!   (`registry_proto::catalogue_page`);
//! - its first use (a request, a lookup) wakes it: it reconnects, which costs about one round
//!   trip, and works as before;
//! - while it is idle, the dials nobody asked for wait ([`crate::ip_limits::IdleGate`]).
//!
//! A node that shares models, or whose bootstraps can't answer a catalogue query (0.3.25 and
//! before), stays connected.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::registry_proto::CatalogueEntry;

/// Whether a consumer holds its bootstrap connections when idle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConsumerConnection {
    /// Closes them after [`IDLE_AFTER`] without use, and reads the model list now and then.
    #[default]
    OnDemand,
    /// Holds them always (0.3.25 and before).
    Held,
}

impl ConsumerConnection {
    /// `on-demand` or `held`.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "on-demand" | "ondemand" => Some(Self::OnDemand),
            "held" => Some(Self::Held),
            _ => None,
        }
    }
}

/// How long without use before an on-demand consumer goes idle ([`idle_after`]).
pub const IDLE_AFTER: Duration = Duration::from_secs(180);

/// Tests only: [`IDLE_AFTER`] for every node in this process, in ms (0: the constant). An
/// integration test can't wait three minutes for a node to go idle, and one that only checked "not
/// idle yet" proved nothing (adversarial review 29 Nov). Not reachable from the agent's command line.
static IDLE_AFTER_OVERRIDE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Tests only: make every node this process starts go idle after `after` without use (see
/// [`IDLE_AFTER_OVERRIDE_MS`]).
#[doc(hidden)]
pub fn override_idle_after_for_tests(after: Duration) {
    IDLE_AFTER_OVERRIDE_MS.store(after.as_millis().max(1) as u64, std::sync::atomic::Ordering::Relaxed);
}

/// How long without use before an on-demand consumer goes idle: [`IDLE_AFTER`], unless a test set
/// another ([`override_idle_after_for_tests`]).
pub fn idle_after() -> Duration {
    match IDLE_AFTER_OVERRIDE_MS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => IDLE_AFTER,
        ms => Duration::from_millis(ms),
    }
}
/// The shortest wait between two pulls of the model list.
pub const PULL_MIN: Duration = Duration::from_secs(120);
/// The longest wait between two pulls of the model list.
pub const PULL_MAX: Duration = Duration::from_secs(300);
/// How long a pulled catalogue is shown when no newer one came (a bootstrap that stopped
/// answering): two full pull intervals and some.
pub const CATALOGUE_KEEP: Duration = Duration::from_secs(15 * 60);
/// How long one pull may take (dial, every page) before it counts as failed.
pub const PULL_TIMEOUT: Duration = Duration::from_secs(20);
/// After a failed pull, the next one goes to another bootstrap about this soon; each further
/// failure in a row doubles it, up to [`PULL_MAX`] ([`pull_retry_delay`]).
pub const PULL_RETRY: Duration = Duration::from_secs(30);
/// A bootstrap that answered without a catalogue (0.3.25 and before) isn't asked again for this
/// long: it would answer the same (adversarial review 29 Nov: every awake pull went to it).
pub const NO_CATALOGUE_BACKOFF: Duration = Duration::from_secs(30 * 60);
/// Bootstraps remembered as having no catalogue at most (a node has a handful).
pub const MAX_NO_CATALOGUE: usize = 64;
/// How many times one pull starts again from the first page when the catalogue changed between
/// two of its pages, before it fails.
pub const MAX_PULL_RESTARTS: u32 = 2;
/// The most a pulled catalogue may hold in model id bytes: well above the registry's
/// [`crate::registry::MAX_MODELS`] at a typical id's length, so only a bootstrap sending junk meets it.
pub const MAX_CATALOGUE_BYTES: usize = 512 * 1024;

/// The wait after `failures` failed pulls in a row (at least 1): [`PULL_RETRY`] doubled for each
/// failure after the first, at most [`PULL_MAX`], then jittered to between half and all of that
/// with `unit` in [0, 1). A fixed 30 s with no jitter had every node that lost its bootstrap at the
/// same moment (a restart) come back in step, every 30 s (adversarial review 29 Nov).
pub fn pull_retry_delay(failures: u32, unit: f64) -> Duration {
    let shift = failures.saturating_sub(1).min(8);
    let full = PULL_RETRY.saturating_mul(1u32 << shift).min(PULL_MAX);
    full / 2 + (full / 2).mul_f64(unit.clamp(0.0, 1.0))
}
/// How long a registry query waits for a bootstrap connection after the node woke up.
pub const WAKE_WAIT: Duration = Duration::from_secs(5);

/// The wait before the next pull: uniform in [`PULL_MIN`, `PULL_MAX`], from `unit` in [0, 1).
pub fn pull_delay(unit: f64) -> Duration {
    let span = PULL_MAX.saturating_sub(PULL_MIN);
    PULL_MIN + span.mul_f64(unit.clamp(0.0, 1.0))
}

/// What the node is doing now, for [`should_go_idle`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Activity {
    /// It shares models (it announced, or it runs as a provider: `NodeConfig::provides`) or holds
    /// a relay reservation.
    pub sharing: bool,
    /// A request, stream or lookup of its is in flight.
    pub busy: bool,
    /// A bootstrap has answered a catalogue query: the list can be read while idle.
    ///
    /// Kept after the phase 4 cutover (1 Dec 2026), though no bootstrap without the catalogue
    /// (0.3.25 and before) is left: it also stops a consumer sleeping before its first pull has
    /// succeeded, when it would sleep with an empty model list and no way to fill it.
    pub catalogue_supported: bool,
}

/// Whether an on-demand consumer last used at `last_use` goes idle at `now`.
pub fn should_go_idle(mode: ConsumerConnection, a: Activity, last_use: Instant, now: Instant) -> bool {
    mode == ConsumerConnection::OnDemand
        && !a.sharing
        && !a.busy
        && a.catalogue_supported
        && now.saturating_duration_since(last_use) >= idle_after()
}

/// A pull of the catalogue under way: which bootstrap, the pages so far.
#[derive(Debug, Clone)]
pub struct Pull {
    pub bootstrap: libp2p::PeerId,
    pub started: Instant,
    /// Entries of the pages read so far (checked on arrival, [`Pull::take_page`]).
    pub entries: Vec<CatalogueEntry>,
    /// Their model ids' bytes.
    pub bytes: usize,
    /// Whether we dialled the bootstrap for this pull (then it is closed again when done, if the
    /// node is still idle).
    pub dialled: bool,
    /// The bootstraps this pull has asked or dialled so far: a failure moves on to one it hasn't,
    /// until each has been tried once.
    pub tried: Vec<libp2p::PeerId>,
    /// The tag of the first page read: a later page with another tag is from a newer catalogue.
    pub tag: Option<String>,
    /// The last page asked for (the model id it came after).
    pub after: Option<String>,
    /// How many times this pull started again from the first page.
    pub restarts: u32,
    /// Entries were left out (invalid ones, or past [`crate::registry::MAX_MODELS`] or
    /// [`MAX_CATALOGUE_BYTES`]): the list kept isn't the bootstrap's whole catalogue, so its tag
    /// isn't kept either ([`Catalogue::replace`]).
    pub truncated: bool,
}

impl Pull {
    /// A pull from `bootstrap`, started at `started`, having tried `tried` before it.
    pub fn new(bootstrap: libp2p::PeerId, started: Instant, dialled: bool, mut tried: Vec<libp2p::PeerId>) -> Self {
        if !tried.contains(&bootstrap) {
            tried.push(bootstrap);
        }
        Self { bootstrap, started, entries: Vec::new(), bytes: 0, dialled, tried, tag: None, after: None, restarts: 0, truncated: false }
    }

    /// A page with `tag` and `next` came (not an unchanged one): what to do next ([`PageStep`]).
    /// Its entries are kept only when it continues the same catalogue.
    pub fn take_page(&mut self, entries: Vec<CatalogueEntry>, tag: &str, next: Option<String>) -> PageStep {
        match &self.tag {
            None => self.tag = Some(tag.to_string()),
            // Pages from two catalogues would stitch together a list that never was (adversarial
            // review 29 Nov): from the first page again, a couple of times.
            Some(first) if first != tag => {
                if self.restarts >= MAX_PULL_RESTARTS {
                    return PageStep::Fail;
                }
                self.restarts += 1;
                self.entries.clear();
                self.bytes = 0;
                self.tag = None;
                self.after = None;
                self.truncated = false;
                return PageStep::Restart;
            }
            Some(_) => {}
        }
        if accept_entries(&mut self.entries, &mut self.bytes, entries) {
            self.truncated = true;
        }
        match next {
            None => PageStep::Done,
            // A cursor that doesn't move forward would page forever.
            Some(n) if self.after.as_ref().is_some_and(|a| n <= *a) => PageStep::Fail,
            Some(_) if self.entries.len() >= crate::registry::MAX_MODELS || self.bytes >= MAX_CATALOGUE_BYTES => {
                // Pages left unread: a part of the catalogue only.
                self.truncated = true;
                PageStep::Done
            }
            Some(n) => {
                self.after = Some(n.clone());
                PageStep::Next(n)
            }
        }
    }
}

/// What a pull does after a page ([`Pull::take_page`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PageStep {
    /// Ask for the page after this model id.
    Next(String),
    /// That was the last page: the catalogue is complete.
    Done,
    /// The catalogue changed between pages: ask for the first page again.
    Restart,
    /// The bootstrap's pages can't be put together: the pull fails.
    Fail,
}

/// Whether a catalogue entry can be shown: a model id that is valid as one, with providers.
pub fn valid_entry(e: &CatalogueEntry) -> bool {
    e.providers > 0 && openhydra_protocol::model_id::is_valid_model_id(&e.model_id)
}

/// Add the valid entries of a page to `have` (their id bytes counted in `bytes`), up to
/// [`crate::registry::MAX_MODELS`] entries and [`MAX_CATALOGUE_BYTES`]: the bootstrap is trusted for
/// the list, not for its size or for what a model id may be (adversarial review 29 Nov). True when
/// any entry was left out.
pub fn accept_entries(have: &mut Vec<CatalogueEntry>, bytes: &mut usize, page: Vec<CatalogueEntry>) -> bool {
    let n = page.len();
    let mut taken = 0;
    for e in page.into_iter().filter(valid_entry) {
        if have.len() >= crate::registry::MAX_MODELS || *bytes + e.model_id.len() > MAX_CATALOGUE_BYTES {
            break;
        }
        *bytes += e.model_id.len();
        have.push(e);
        taken += 1;
    }
    taken < n
}

/// The bootstrap a pull asks next, and whether it is connected: from `order` (the distinct
/// bootstraps) starting at `turn`, one not `tried` in this pull and not backed off, a connected one
/// first (no dial). An awake node always asked the first connected bootstrap, and a failure there
/// never moved on (adversarial review 29 Nov).
pub fn next_bootstrap(
    order: &[libp2p::PeerId],
    turn: usize,
    tried: &[libp2p::PeerId],
    backed_off: impl Fn(&libp2p::PeerId) -> bool,
    connected: impl Fn(&libp2p::PeerId) -> bool,
) -> Option<(libp2p::PeerId, bool)> {
    if order.is_empty() {
        return None;
    }
    let ring: Vec<libp2p::PeerId> = (0..order.len()).map(|i| order[(turn + i) % order.len()]).collect();
    let open: Vec<libp2p::PeerId> = ring.into_iter().filter(|b| !tried.contains(b) && !backed_off(b)).collect();
    open.iter()
        .find(|b| connected(b))
        .map(|b| (*b, true))
        .or_else(|| open.first().map(|b| (*b, false)))
}

/// Bootstraps that answered without a catalogue, and until when each is passed over; and which of
/// them answered so in a row since one last served it.
#[derive(Debug, Default)]
pub struct NoCatalogue {
    until: HashMap<libp2p::PeerId, Instant>,
    in_a_row: Vec<libp2p::PeerId>,
}

impl NoCatalogue {
    /// `b` answered without a catalogue at `now`. True when every bootstrap of `all` has now
    /// answered so in a row: none serves it (they were rolled back, say), and the node stops
    /// counting on it.
    pub fn note(&mut self, b: libp2p::PeerId, now: Instant, all: &[libp2p::PeerId]) -> bool {
        self.until.retain(|_, t| *t > now);
        if self.until.len() >= MAX_NO_CATALOGUE && !self.until.contains_key(&b) {
            if let Some(first) = self.until.iter().min_by_key(|(_, t)| **t).map(|(p, _)| *p) {
                self.until.remove(&first);
            }
        }
        self.until.insert(b, now + NO_CATALOGUE_BACKOFF);
        if !self.in_a_row.contains(&b) && self.in_a_row.len() < MAX_NO_CATALOGUE {
            self.in_a_row.push(b);
        }
        !all.is_empty() && all.iter().all(|p| self.in_a_row.contains(p))
    }

    /// A bootstrap served the catalogue: the run of "no catalogue" answers ends.
    pub fn served(&mut self, b: &libp2p::PeerId) {
        self.until.remove(b);
        self.in_a_row.clear();
    }

    /// Whether `b` is passed over at `now`.
    pub fn backed_off(&self, b: &libp2p::PeerId, now: Instant) -> bool {
        self.until.get(b).is_some_and(|t| *t > now)
    }

    /// How many bootstraps are remembered.
    pub fn len(&self) -> usize {
        self.until.len()
    }
}

/// The longest a "busy, try later" answer ([`crate::registry_proto::RegistryReply::retry_after_s`])
/// keeps a bootstrap passed over: a bootstrap can't make its users wait longer than a normal pull
/// interval, whatever it says.
pub const MAX_BUSY_WAIT: Duration = PULL_MAX;

/// Bootstraps that answered "busy, try later" (rate limited, or just started and still filling
/// their registry), and until when each is passed over. Such an answer is a passing failure, unlike
/// [`NoCatalogue`]: the bootstrap serves the list, so the node neither stops counting on the
/// catalogue nor wakes for gossip, and asks again when the bootstrap said to (adversarial review
/// 29 Nov: a restarted bootstrap's "warming up" answers made every idle node wake and stay up).
#[derive(Debug, Default)]
pub struct Busy {
    until: HashMap<libp2p::PeerId, Instant>,
}

impl Busy {
    /// `b` answered busy at `now`, to retry after `retry_after_s` seconds: passed over until then,
    /// at least 1 s and at most [`MAX_BUSY_WAIT`].
    pub fn note(&mut self, b: libp2p::PeerId, retry_after_s: u32, now: Instant) {
        self.until.retain(|_, t| *t > now);
        if self.until.len() >= MAX_NO_CATALOGUE && !self.until.contains_key(&b) {
            return;
        }
        let wait = Duration::from_secs(u64::from(retry_after_s)).clamp(Duration::from_secs(1), MAX_BUSY_WAIT);
        self.until.insert(b, now + wait);
    }

    /// Whether `b` is passed over at `now`.
    pub fn backed_off(&self, b: &libp2p::PeerId, now: Instant) -> bool {
        self.until.get(b).is_some_and(|t| *t > now)
    }

    /// The soonest a bootstrap that answered busy may be asked again, if one is still passed over.
    pub fn next_free(&self, now: Instant) -> Option<Instant> {
        self.until.values().filter(|t| **t > now).min().copied()
    }
}

/// When the next pull goes after one that found every bootstrap it could ask busy until
/// `free` at the soonest: then, plus up to a tenth of the wait more (`unit` in [0, 1)), so the
/// nodes a restarted bootstrap turned away don't all come back in the same second.
pub fn after_busy(free: Instant, now: Instant, unit: f64) -> Instant {
    let wait = free.saturating_duration_since(now);
    free + (wait / 10).mul_f64(unit.clamp(0.0, 1.0))
}

/// The distinct bootstrap peers, in the order configured (a bootstrap listed with several
/// addresses, such as IPv4 and IPv6, counts once).
pub fn distinct_bootstraps(bootstraps: &[(libp2p::PeerId, libp2p::Multiaddr)]) -> Vec<libp2p::PeerId> {
    let mut out: Vec<libp2p::PeerId> = Vec::new();
    for (p, _) in bootstraps {
        if !out.contains(p) {
            out.push(*p);
        }
    }
    out
}

/// Every configured address of bootstrap `peer`.
pub fn bootstrap_addrs(bootstraps: &[(libp2p::PeerId, libp2p::Multiaddr)], peer: &libp2p::PeerId) -> Vec<libp2p::Multiaddr> {
    bootstraps.iter().filter(|(p, _)| p == peer).map(|(_, a)| a.clone()).collect()
}

/// The catalogue held, and how it is kept.
#[derive(Debug, Default)]
pub struct Catalogue {
    /// Provider count by model id, from the last complete pull.
    pub models: HashMap<String, u32>,
    /// The tag of that pull, sent as `if_none_match` on the next.
    pub tag: Option<String>,
    /// When the last pull completed (or was found unchanged).
    pub at: Option<Instant>,
}

impl Catalogue {
    /// A pull completed with `entries` under `tag` at `now`. `tag` is `None` for a list cut short
    /// ([`Pull::truncated`]): sent as `if_none_match`, the bootstrap would answer "unchanged" and
    /// the cut list would stay for good (adversarial review 29 Nov); without it the next pull reads
    /// the whole catalogue again.
    pub fn replace(&mut self, entries: Vec<CatalogueEntry>, tag: Option<String>, now: Instant) {
        self.models = entries.into_iter().filter(valid_entry).map(|e| (e.model_id, e.providers)).collect();
        self.tag = tag;
        self.at = Some(now);
    }

    /// Whether the catalogue is current at `now` (pulled within [`CATALOGUE_KEEP`]).
    pub fn is_current(&self, now: Instant) -> bool {
        self.at.is_some_and(|at| now.saturating_duration_since(at) < CATALOGUE_KEEP)
    }

    /// Whether the current catalogue lists `model` at `now`.
    pub fn lists(&self, model: &str, now: Instant) -> bool {
        self.is_current(now) && self.models.contains_key(model)
    }

    /// A pull found the catalogue unchanged at `now`.
    pub fn confirm(&mut self, now: Instant) {
        self.at = Some(now);
    }

    /// The model ids to show at `now`: none once the catalogue is older than [`CATALOGUE_KEEP`].
    pub fn current(&self, now: Instant) -> Vec<String> {
        if self.is_current(now) {
            self.models.keys().cloned().collect()
        } else {
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_consumer_goes_idle_only_unused_not_sharing_and_where_the_list_can_be_read() {
        let t0 = Instant::now();
        let later = t0 + IDLE_AFTER;
        let ok = Activity { sharing: false, busy: false, catalogue_supported: true };
        assert!(should_go_idle(ConsumerConnection::OnDemand, ok, t0, later));
        assert!(!should_go_idle(ConsumerConnection::OnDemand, ok, t0, later - Duration::from_secs(1)), "used lately");
        assert!(!should_go_idle(ConsumerConnection::Held, ok, t0, later), "held");
        assert!(!should_go_idle(ConsumerConnection::OnDemand, Activity { sharing: true, ..ok }, t0, later), "shares");
        assert!(!should_go_idle(ConsumerConnection::OnDemand, Activity { busy: true, ..ok }, t0, later), "busy");
        assert!(
            !should_go_idle(ConsumerConnection::OnDemand, Activity { catalogue_supported: false, ..ok }, t0, later),
            "its bootstraps can't serve the list: it stays connected"
        );
    }

    #[test]
    fn pulls_are_spread_between_the_bounds() {
        assert_eq!(pull_delay(0.0), PULL_MIN);
        assert!(pull_delay(0.999) < PULL_MAX);
        assert_eq!(pull_delay(7.0), PULL_MAX, "clamped");
        let mid = pull_delay(0.5);
        assert!(mid > PULL_MIN && mid < PULL_MAX);
    }

    #[test]
    fn a_catalogue_is_shown_until_it_is_too_old() {
        let t0 = Instant::now();
        let mut c = Catalogue::default();
        assert!(c.current(t0).is_empty());
        c.replace(vec![CatalogueEntry { model_id: "qwen3:8b".into(), providers: 3 }], Some("t1".into()), t0);
        assert_eq!(c.current(t0 + Duration::from_secs(60)), vec!["qwen3:8b".to_string()]);
        assert!(c.current(t0 + CATALOGUE_KEEP).is_empty(), "too old");
        c.confirm(t0 + CATALOGUE_KEEP);
        assert_eq!(c.current(t0 + CATALOGUE_KEEP).len(), 1, "an unchanged pull keeps it current");
        assert_eq!(ConsumerConnection::parse("held"), Some(ConsumerConnection::Held));
        assert_eq!(ConsumerConnection::parse("on-demand"), Some(ConsumerConnection::OnDemand));
        assert_eq!(ConsumerConnection::parse("x"), None);
        assert_eq!(ConsumerConnection::default(), ConsumerConnection::OnDemand);
    }

    #[test]
    fn a_bootstrap_with_two_addresses_counts_once_and_keeps_both() {
        let a = libp2p::PeerId::random();
        let b = libp2p::PeerId::random();
        let v4: libp2p::Multiaddr = "/ip4/1.2.3.4/tcp/4001".parse().unwrap();
        let v6: libp2p::Multiaddr = "/ip6/2600::1/tcp/4001".parse().unwrap();
        let other: libp2p::Multiaddr = "/ip4/5.6.7.8/tcp/4001".parse().unwrap();
        let list = vec![(a, v6.clone()), (b, other.clone()), (a, v4.clone())];
        assert_eq!(distinct_bootstraps(&list), vec![a, b]);
        assert_eq!(bootstrap_addrs(&list, &a), vec![v6, v4]);
        assert_eq!(bootstrap_addrs(&list, &b), vec![other]);
        assert!(distinct_bootstraps(&[]).is_empty());
    }

    #[test]
    fn failed_pulls_back_off_with_jitter_up_to_the_longest_wait() {
        assert_eq!(pull_retry_delay(1, 0.999_999).as_secs(), PULL_RETRY.as_secs() - 1);
        assert_eq!(pull_retry_delay(1, 0.0), PULL_RETRY / 2, "jittered down to half");
        assert_eq!(pull_retry_delay(2, 0.0), PULL_RETRY, "doubled");
        assert_eq!(pull_retry_delay(3, 0.0), PULL_RETRY * 2);
        for n in [5, 9, 40, u32::MAX] {
            assert!(pull_retry_delay(n, 1.0) <= PULL_MAX && pull_retry_delay(n, 0.0) >= PULL_MAX / 2, "capped at {n}");
        }
        assert_eq!(pull_retry_delay(0, 0.0), pull_retry_delay(1, 0.0), "0 counts as the first");
        let spread: std::collections::HashSet<Duration> = (0..10).map(|i| pull_retry_delay(2, i as f64 / 10.0)).collect();
        assert_eq!(spread.len(), 10, "spread, not in step");
    }

    fn entry(m: &str, n: u32) -> CatalogueEntry {
        CatalogueEntry { model_id: m.into(), providers: n }
    }

    #[test]
    fn a_page_from_a_newer_catalogue_restarts_the_pull_a_couple_of_times_then_fails_it() {
        let b = libp2p::PeerId::random();
        let mut p = Pull::new(b, Instant::now(), false, Vec::new());
        assert_eq!(p.take_page(vec![entry("a", 1)], "t1", Some("a".into())), PageStep::Next("a".into()));
        assert_eq!(p.take_page(vec![entry("b", 1)], "t2", Some("b".into())), PageStep::Restart, "another tag: from page 1");
        assert!(p.entries.is_empty() && p.tag.is_none() && p.after.is_none());
        assert_eq!(p.take_page(vec![entry("a", 1)], "t2", Some("a".into())), PageStep::Next("a".into()));
        assert_eq!(p.take_page(vec![entry("b", 1)], "t2", None), PageStep::Done);
        assert_eq!(p.entries.len(), 2, "one catalogue's entries");
        let mut q = Pull::new(b, Instant::now(), false, Vec::new());
        for (i, tag) in ["t1", "t2", "t3"].iter().enumerate() {
            q.take_page(vec![entry("a", 1)], tag, Some("a".into()));
            assert_eq!(q.restarts, i as u32);
            if i < 2 {
                assert_eq!(q.take_page(vec![], &format!("{tag}x"), None), PageStep::Restart);
            }
        }
        assert_eq!(q.take_page(vec![], "t4", None), PageStep::Fail, "at most twice");
    }

    #[test]
    fn a_cursor_that_does_not_move_forward_fails_the_pull() {
        let mut p = Pull::new(libp2p::PeerId::random(), Instant::now(), false, Vec::new());
        assert_eq!(p.take_page(vec![entry("m", 1)], "t", Some("m".into())), PageStep::Next("m".into()));
        assert_eq!(p.take_page(vec![entry("m", 1)], "t", Some("m".into())), PageStep::Fail, "the same cursor again");
        let mut q = Pull::new(libp2p::PeerId::random(), Instant::now(), false, Vec::new());
        q.take_page(vec![], "t", Some("m".into()));
        assert_eq!(q.take_page(vec![], "t", Some("c".into())), PageStep::Fail, "backwards");
    }

    #[test]
    fn invalid_and_empty_entries_are_dropped_and_the_catalogue_is_bounded() {
        let mut have = Vec::new();
        let mut bytes = 0;
        accept_entries(&mut have, &mut bytes, vec![entry("qwen3:8b", 2), entry("", 1), entry("bad\nid", 1), entry("<script>", 1), entry("gone", 0)]);
        assert_eq!(have, vec![entry("qwen3:8b", 2)]);
        assert_eq!(bytes, "qwen3:8b".len());
        let mut have = Vec::new();
        let mut bytes = 0;
        let many: Vec<CatalogueEntry> = (0..crate::registry::MAX_MODELS + 10).map(|i| entry(&format!("m{i}"), 1)).collect();
        accept_entries(&mut have, &mut bytes, many);
        assert_eq!(have.len(), crate::registry::MAX_MODELS);
        let mut have = Vec::new();
        let mut bytes = 0;
        let long = "x".repeat(100);
        let big: Vec<CatalogueEntry> = (0..MAX_CATALOGUE_BYTES / 100 + 50).map(|i| entry(&format!("{long}{i}")[..100], 1)).collect();
        accept_entries(&mut have, &mut bytes, big);
        assert!(bytes <= MAX_CATALOGUE_BYTES && have.len() == MAX_CATALOGUE_BYTES / 100);
        let mut c = Catalogue::default();
        c.replace(vec![entry("ok", 1), entry("no", 0), entry(" bad", 1)], Some("t".into()), Instant::now());
        assert_eq!(c.current(Instant::now()), vec!["ok".to_string()], "only valid entries count");
    }

    #[test]
    fn pulls_rotate_through_the_bootstraps_connected_ones_first() {
        let (a, b, c) = (libp2p::PeerId::random(), libp2p::PeerId::random(), libp2p::PeerId::random());
        let order = [a, b, c];
        let none = |_: &libp2p::PeerId| false;
        assert_eq!(next_bootstrap(&order, 0, &[], none, none), Some((a, false)));
        assert_eq!(next_bootstrap(&order, 1, &[], none, none), Some((b, false)), "turn by turn");
        assert_eq!(next_bootstrap(&order, 0, &[], none, |p| *p == c), Some((c, true)), "a connected one first");
        assert_eq!(next_bootstrap(&order, 0, &[c], none, |p| *p == c), Some((a, false)), "not one tried in this pull");
        assert_eq!(next_bootstrap(&order, 0, &[], |p| *p == a, none), Some((b, false)), "not one backed off");
        assert_eq!(next_bootstrap(&order, 0, &[a, b, c], none, none), None, "each tried once");
        assert_eq!(next_bootstrap(&[], 0, &[], none, none), None);
    }

    #[test]
    fn a_bootstrap_without_a_catalogue_is_passed_over_and_all_of_them_clear_support() {
        let (a, b) = (libp2p::PeerId::random(), libp2p::PeerId::random());
        let t0 = Instant::now();
        let mut n = NoCatalogue::default();
        assert!(!n.note(a, t0, &[a, b]), "one of two");
        assert!(n.backed_off(&a, t0 + Duration::from_secs(60)) && !n.backed_off(&b, t0));
        assert!(!n.backed_off(&a, t0 + NO_CATALOGUE_BACKOFF), "for half an hour");
        n.served(&b);
        assert!(!n.note(a, t0, &[a, b]), "a run broken by a served pull starts again");
        assert!(n.note(b, t0, &[a, b]), "every bootstrap, in a row");
        let mut m = NoCatalogue::default();
        for _ in 0..MAX_NO_CATALOGUE + 10 {
            m.note(libp2p::PeerId::random(), t0, &[]);
        }
        assert!(m.len() <= MAX_NO_CATALOGUE, "bounded");
    }

    /// A pull that left entries out (past the limits, or invalid ones) keeps no tag: with the tag,
    /// the next pull's `if_none_match` gets "unchanged" and the cut list stays for good
    /// (adversarial review 29 Nov).
    #[test]
    fn a_cut_short_pull_is_not_tagged() {
        let b = libp2p::PeerId::random();
        let mut whole = Pull::new(b, Instant::now(), false, Vec::new());
        assert_eq!(whole.take_page(vec![entry("a", 1), entry("b", 1)], "t", None), PageStep::Done);
        assert!(!whole.truncated, "every entry taken");
        let mut bad = Pull::new(b, Instant::now(), false, Vec::new());
        assert_eq!(bad.take_page(vec![entry("a", 1), entry("bad\nid", 1)], "t", None), PageStep::Done);
        assert!(bad.truncated, "an entry dropped");
        let mut big = Pull::new(b, Instant::now(), false, Vec::new());
        let page: Vec<CatalogueEntry> = (0..crate::registry::MAX_MODELS).map(|i| entry(&format!("m{i:05}"), 1)).collect();
        assert_eq!(big.take_page(page, "t", Some("m99999".into())), PageStep::Done, "full: no more pages read");
        assert!(big.truncated, "pages left unread");
        let mut c = Catalogue::default();
        let tag = if big.truncated { None } else { big.tag.clone() };
        c.replace(std::mem::take(&mut big.entries), tag, Instant::now());
        assert_eq!(c.tag, None, "the next pull reads the whole list again");
        assert!(c.is_current(Instant::now()) && c.lists("m00001", Instant::now()) && !c.lists("zz", Instant::now()));
        // A restart from the first page forgets what the earlier pass dropped.
        let mut r = Pull::new(b, Instant::now(), false, Vec::new());
        r.take_page(vec![entry("bad\nid", 1)], "t1", Some("a".into()));
        assert!(r.truncated);
        assert_eq!(r.take_page(vec![], "t2", None), PageStep::Restart);
        assert!(!r.truncated);
    }

    /// A "busy, try later" answer passes the bootstrap over for the time it gave, bounded, and the
    /// next pull waits for the first to be free again, spread a little.
    #[test]
    fn a_busy_bootstrap_is_passed_over_for_the_time_it_gave_bounded() {
        let (a, b) = (libp2p::PeerId::random(), libp2p::PeerId::random());
        let t0 = Instant::now();
        let s = Duration::from_secs;
        let mut busy = Busy::default();
        assert_eq!(busy.next_free(t0), None);
        busy.note(a, 30, t0);
        assert!(busy.backed_off(&a, t0 + s(29)) && !busy.backed_off(&a, t0 + s(30)) && !busy.backed_off(&b, t0));
        busy.note(b, 100_000, t0);
        assert!(!busy.backed_off(&b, t0 + MAX_BUSY_WAIT), "a bootstrap can't keep us away longer than a pull interval");
        busy.note(a, 0, t0 + s(40));
        assert!(busy.backed_off(&a, t0 + s(40)), "at least a second");
        assert_eq!(busy.next_free(t0 + s(40)), Some(t0 + s(41)));
        assert_eq!(after_busy(t0 + s(40), t0, 0.0), t0 + s(40));
        assert_eq!(after_busy(t0 + s(40), t0, 1.0), t0 + s(44));
        let order = [a, b];
        let none = |_: &libp2p::PeerId| false;
        assert_eq!(next_bootstrap(&order, 0, &[], |p| busy.backed_off(p, t0 + s(40)), none), None, "both busy");
    }

    #[test]
    fn the_idle_time_can_be_shortened_for_tests_only_through_the_override() {
        assert_eq!(IDLE_AFTER, Duration::from_secs(180));
        let t0 = Instant::now();
        let ok = Activity { sharing: false, busy: false, catalogue_supported: true };
        assert!(should_go_idle(ConsumerConnection::OnDemand, ok, t0, t0 + idle_after()));
        assert!(!should_go_idle(ConsumerConnection::OnDemand, ok, t0, t0 + idle_after() - Duration::from_millis(1)));
    }
}
