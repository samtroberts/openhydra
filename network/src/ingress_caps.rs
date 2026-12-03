//! Caps on what gossip may put into users' model lists (bootstrap scaling plan #8, "Ingress caps").
//!
//! In load test L5b (31 Oct), 50 authors on one address pushed about 8,900 fake models into every
//! user's list: peer ids cost nothing, and every announcement a node accepted was passed on. These
//! caps bound that, without locking out honest providers behind a shared carrier-NAT address:
//!
//! - **Models per author** ([`MODELS_PER_AUTHOR`]): checked by every node's gossip check
//!   (bootstraps and agents), so a message over it is dropped, not passed on. Alone it is weak
//!   (identities are free), which is what the other caps are for. At a bootstrap
//!   ([`IngressCaps::with_probation`]) a new author lists at most [`PROBATION_MODELS`] for its first
//!   [`PROBATION_MS`]; agents don't apply probation (what they get from a bootstrap was admitted
//!   there already).
//! - **Per network**, for authors connected to this node directly (the only ones whose address it
//!   knows): a gossip message rate ([`NETWORK_MSGS_PER_SEC`]), how fast new authors may appear
//!   ([`NEW_AUTHORS_PER_SEC`]: a carrier-NAT address carries many honest providers, so it limits
//!   how fast they appear, not how many there are), and a ceiling on the models it lists
//!   ([`MODELS_PER_NETWORK`], a backstop).
//! - **New authors handed on by an untrusted peer** ([`Origin::ViaUntrusted`]): their own network is
//!   unknown, so one connection could otherwise bring announcements signed by thousands of fresh
//!   keys past every per-network cap (adversarial review 29 Nov). Each such author is charged to
//!   the forwarder's network first ([`UNTRUSTED_NEW_PER_FORWARDER_BURST`],
//!   [`UNTRUSTED_NEW_PER_FORWARDER_PER_SEC`]), then to one node-wide bucket ([`UNTRUSTED_NEW_BURST`],
//!   [`UNTRUSTED_NEW_PER_SEC`]), and its models count under the forwarder's network, so one
//!   forwarder can neither drain the node-wide bucket nor list past [`MODELS_PER_NETWORK`] (second
//!   adversarial review, 29 Nov: they drew from the node-wide bucket only and counted under no
//!   network at all). Authors this node remembers, and anything handed on by a configured bootstrap
//!   (which applied these caps itself), are charged nothing and counted under no forwarder:
//!   gossipsub records a message as seen before it is validated, so ignoring an honest author's
//!   announce that happened to arrive first through an untrusted forwarder would drop the
//!   bootstrap's copy of it too. (A new honest author can still lose a message that way while the
//!   buckets are empty; its next re-announce, two minutes on, is a new message.)
//!
//! Who counts as new is decided by a first-seen memory ([`FIRST_SEEN_KEEP_MS`], at most
//! [`MAX_FIRST_SEEN`] authors) that outlives the model window: before, an author that lapsed (went
//! [`WINDOW_MS`] without announcing: a laptop asleep, a bootstrap restart) went back on probation for
//! an hour (adversarial review 29 Nov). A bootstrap saves it to disk ([`IngressCaps::save_first_seen`])
//! so a restart doesn't put every provider back on probation.
//!
//! A network is what [`crate::ip_limits::origin_key`] says: an IPv4 address, or an IPv6 /48 (a /64
//! alone is cheap to multiply; the registry counts by the same key). A model counts while its author
//! has announced it within [`WINDOW_MS`] (how long a node keeps an unrenewed record).
//!
//! The values are starting points, to be set from the abuse-test reruns.

use std::collections::{HashMap, HashSet};

use libp2p::PeerId;

/// Distinct models one author may list at once. A GPU host with many Ollama models or ComfyUI
/// checkpoints can pass this; it then lists its first ones (until they lapse). The same as the
/// registry's per-provider cap (`registry::MAX_MODELS_PER_PEER`) and the per-author gossip burst a
/// bootstrap allows (a provider re-announces each of its up to 128 models at once).
pub const MODELS_PER_AUTHOR: usize = 128;
/// What a new author may list for its first [`PROBATION_MS`], at a bootstrap. Peer ids cost nothing:
/// in load test L5b (27 Nov) 50 new authors on four addresses put about 3,800 fake models in every
/// list, inside the per-author and per-network caps. "New" is by the first-seen memory, so a
/// provider that was away (asleep, or the bootstrap restarted) is not new again when it returns.
pub const PROBATION_MODELS: usize = 8;
pub const PROBATION_MS: u64 = 3_600_000;
/// Distinct (author, model) pairs one network may list at once.
pub const MODELS_PER_NETWORK: usize = 1_024;
/// New authors one network may bring at once, then [`NEW_AUTHORS_PER_SEC`].
pub const NEW_AUTHORS_BURST: f64 = 16.0;
/// One new author per 30 s per network after the burst.
pub const NEW_AUTHORS_PER_SEC: f64 = 1.0 / 30.0;
/// New authors one untrusted forwarder's network may hand on at once, then
/// [`UNTRUSTED_NEW_PER_FORWARDER_PER_SEC`]; each also takes a token from the node-wide bucket.
pub const UNTRUSTED_NEW_PER_FORWARDER_BURST: f64 = 8.0;
/// One per 15 s per forwarder network after its burst.
pub const UNTRUSTED_NEW_PER_FORWARDER_PER_SEC: f64 = 1.0 / 15.0;
/// New authors that may arrive at once handed on by untrusted peers (their network unknown), node
/// wide, then [`UNTRUSTED_NEW_PER_SEC`].
pub const UNTRUSTED_NEW_BURST: f64 = 64.0;
/// One such new author per 5 s after the burst.
pub const UNTRUSTED_NEW_PER_SEC: f64 = 1.0 / 5.0;
/// Gossip messages one network's authors may send at once, then [`NETWORK_MSGS_PER_SEC`]. A provider
/// re-announces each model every 2 minutes: 300 providers with 3 models each behind one address send
/// about 7.5 a second.
pub const NETWORK_MSGS_BURST: f64 = 1_200.0;
pub const NETWORK_MSGS_PER_SEC: f64 = 20.0;
/// How long an announced model counts: a node keeps an unrenewed record this long.
pub const WINDOW_MS: u64 = 300_000;
/// Authors tracked at most (each with at most [`MODELS_PER_AUTHOR`] models: about 32 MB at worst).
/// Past it, the least valuable go ([`IngressCaps::announce`]): nobody is refused for a full table.
pub const MAX_AUTHORS: usize = 8_192;
/// Networks whose rates are tracked at most.
pub const MAX_NETWORKS: usize = 16_384;
/// How long an author's first sighting is remembered after it was last seen: a provider that is
/// away for under a week is not new when it returns.
pub const FIRST_SEEN_KEEP_MS: u64 = 7 * 24 * 3_600_000;
/// Authors in the first-seen memory at most (about 4 MB, and as much on disk at a bootstrap); past
/// it, those never established go first (see [`FirstSeen::make_room`]), then those seen longest ago.
pub const MAX_FIRST_SEEN: usize = 65_536;
/// When a table is full, this share of it goes in one pass, so a flood of new authors costs one
/// scan per that many inserts, not one per insert (adversarial review 29 Nov).
const EVICT_SHARE: usize = 8;
/// A full author table is swept for lapsed models at most this often (it was every new author's
/// announce while full: a scan of all 8,192 authors each).
const LAPSE_ALL_EVERY_MS: u64 = 1_000;
/// A remembered author's last sighting is saved again only when it moved this far from the value
/// last saved: precise enough for a week's memory, and it keeps the file from being rewritten for
/// every renewal.
const LAST_SEEN_SAVE_STEP_MS: u64 = 3_600_000;

/// Where an announcement came from, as far as this node can tell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin<'a> {
    /// Its author is connected to this node directly, from this network (`ip_limits::origin_key`).
    Direct(&'a str),
    /// Handed on by a peer trusted to have applied these caps itself: one of the configured
    /// bootstraps.
    ViaTrusted,
    /// Handed on by any other peer, connected to this node from this network (its
    /// `ip_limits::origin_key`, or `relayed:<peer id>` for one reached only through a relay): the
    /// author's own network is unknown, so a new author is charged to, and counted under, the
    /// forwarder's.
    ViaUntrusted(&'a str),
}

/// Why an announcement was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// Its author already lists as many models as it may.
    AuthorFull,
    /// Its network already lists [`MODELS_PER_NETWORK`] models.
    NetworkFull,
    /// Its network (or its untrusted forwarder's) brought new authors faster than allowed.
    NewAuthorsTooFast,
    /// New authors came through untrusted peers faster than [`UNTRUSTED_NEW_PER_SEC`].
    UntrustedNewAuthors,
    /// Its network sent gossip faster than [`NETWORK_MSGS_PER_SEC`].
    NetworkRate,
}

/// The [`Origin`] of a gossip message from `author_net` (the author's network, when it is connected
/// to this node directly), handed on by `forwarder`: a configured bootstrap (`trusted`) or another
/// peer, whose network `forwarder_net` gives (asked only when needed: it is a lookup). Both nodes
/// (`event_loop` and the bootstrap) decide it here.
pub fn gossip_origin<'a>(
    author_net: Option<&'a str>,
    forwarder: &PeerId,
    trusted: &HashSet<PeerId>,
    forwarder_net: &'a mut Option<String>,
    lookup: impl FnOnce(&PeerId) -> String,
) -> Origin<'a> {
    match author_net {
        Some(n) => Origin::Direct(n),
        None if trusted.contains(forwarder) => Origin::ViaTrusted,
        None => Origin::ViaUntrusted(forwarder_net.get_or_insert_with(|| lookup(forwarder)).as_str()),
    }
}

impl Refused {
    pub fn as_str(self) -> &'static str {
        match self {
            Refused::AuthorFull => "author lists too many models",
            Refused::NetworkFull => "network lists too many models",
            Refused::NewAuthorsTooFast => "new authors from one network too fast",
            Refused::UntrustedNewAuthors => "new authors through untrusted peers too fast",
            Refused::NetworkRate => "network over its gossip rate",
        }
    }
}

struct Author {
    /// Each model (a hash of its id) and when it was last announced.
    models: HashMap<u64, u64>,
    /// When it last announced anything.
    last_ms: u64,
    /// The network it was counted under: its own (connected directly when first listed), or, new
    /// and handed on by an untrusted peer, that forwarder's.
    net: Option<String>,
}

/// A token bucket.
#[derive(Clone, Copy)]
struct Bucket {
    tokens: f64,
    at_ms: u64,
}

impl Bucket {
    fn full(burst: f64, now_ms: u64) -> Self {
        Self { tokens: burst, at_ms: now_ms }
    }

    fn refill(&mut self, burst: f64, per_sec: f64, now_ms: u64) {
        let secs = now_ms.saturating_sub(self.at_ms) as f64 / 1000.0;
        self.tokens = (self.tokens + secs * per_sec).min(burst);
        self.at_ms = self.at_ms.max(now_ms);
    }

    fn take(&mut self, burst: f64, per_sec: f64, now_ms: u64) -> bool {
        self.refill(burst, per_sec, now_ms);
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

#[derive(Default)]
struct Network {
    authors: HashSet<PeerId>,
    new_authors: Option<Bucket>,
    /// New authors handed on by untrusted peers connected from this network.
    untrusted_new: Option<Bucket>,
    messages: Option<Bucket>,
    last_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Seen {
    first_ms: u64,
    last_ms: u64,
    /// `last_ms` as last saved (or loaded). A renewal dirties the memory once `last_ms` has moved
    /// [`LAST_SEEN_SAVE_STEP_MS`] from it: compared with the previous sighting instead, a provider
    /// re-announcing every 2 minutes never dirtied it and the file's last-seen went stale (second
    /// adversarial review, 29 Nov).
    saved_last_ms: u64,
}

impl Seen {
    /// Whether it was ever present for [`PROBATION_MS`]: an author met once and not since (as a
    /// sybil flood's are) was not.
    fn was_established(&self) -> bool {
        self.last_ms.saturating_sub(self.first_ms) >= PROBATION_MS
    }
}

/// When each author was first seen, kept [`FIRST_SEEN_KEEP_MS`] after it was last seen.
#[derive(Default)]
struct FirstSeen {
    map: HashMap<PeerId, Seen>,
    /// Changed since it was last saved.
    dirty: bool,
    /// Until then, an author seen for the first time counts as first seen [`PROBATION_MS`] ago: set
    /// when a bootstrap starts with no memory to load ([`IngressCaps::start_grace`]), and saved with
    /// the memory, so a restart within that hour resumes it (second adversarial review, 29 Nov: a
    /// restart then loaded the partial memory and held every provider not yet in it to probation).
    grace_until_ms: u64,
}

/// The first-seen file's first bytes. Format 2 (written now): then a big-endian `u64`, the end of
/// the grace hour (0: none), then as format 1. Format 1 (still read, as having no grace): a
/// big-endian `u32` count and, per author, a `u8` length, its peer id's bytes and two big-endian
/// `u64`s, first and last seen.
const FIRST_SEEN_MAGIC: &[u8] = b"OHFS2\n";
const FIRST_SEEN_MAGIC_V1: &[u8] = b"OHFS1\n";

impl FirstSeen {
    /// When `p` was first seen, if it is remembered.
    fn first(&self, p: &PeerId, now_ms: u64) -> Option<u64> {
        self.map.get(p).filter(|s| now_ms.saturating_sub(s.last_ms) < FIRST_SEEN_KEEP_MS).map(|s| s.first_ms)
    }

    /// The first sighting to record for an author met now.
    fn new_first(&self, now_ms: u64) -> u64 {
        if now_ms < self.grace_until_ms {
            now_ms.saturating_sub(PROBATION_MS)
        } else {
            now_ms
        }
    }

    /// `p` was seen now.
    fn note(&mut self, p: &PeerId, now_ms: u64) {
        let new_first = self.new_first(now_ms);
        if let Some(s) = self.map.get_mut(p) {
            if now_ms.saturating_sub(s.last_ms) >= FIRST_SEEN_KEEP_MS {
                // Forgotten: it starts again.
                *s = Seen { first_ms: new_first, last_ms: now_ms, saved_last_ms: s.saved_last_ms };
                self.dirty = true;
                return;
            }
            // A sighting dated ahead of now (the clock stepped back since) is brought back to now:
            // counted as old, a step forward and back let an author skip probation (second
            // adversarial review, 29 Nov).
            if s.first_ms > now_ms {
                s.first_ms = now_ms;
                self.dirty = true;
            }
            s.last_ms = now_ms;
            if s.last_ms.abs_diff(s.saved_last_ms) >= LAST_SEEN_SAVE_STEP_MS {
                self.dirty = true;
            }
            return;
        }
        if self.map.len() >= MAX_FIRST_SEEN {
            self.make_room(now_ms);
        }
        self.map.insert(*p, Seen { first_ms: new_first, last_ms: now_ms, saved_last_ms: 0 });
        self.dirty = true;
    }

    /// Drop the forgotten, then (still full) [`EVICT_SHARE`] of it: those never established first
    /// (present for under [`PROBATION_MS`]), then those seen longest ago. Oldest-first alone let a
    /// flood of fresh keys push out established providers that were away overnight (second
    /// adversarial review, 29 Nov).
    fn make_room(&mut self, now_ms: u64) {
        self.map.retain(|_, s| now_ms.saturating_sub(s.last_ms) < FIRST_SEEN_KEEP_MS);
        if self.map.len() >= MAX_FIRST_SEEN {
            let n = (MAX_FIRST_SEEN / EVICT_SHARE).max(1).min(self.map.len());
            // `false` (never established) sorts first.
            let mut order: Vec<(bool, u64, PeerId)> = self.map.iter().map(|(p, s)| (s.was_established(), s.last_ms, *p)).collect();
            order.select_nth_unstable_by_key(n - 1, |(established, last, _)| (*established, *last));
            for (_, _, p) in &order[..n] {
                self.map.remove(p);
            }
        }
        self.dirty = true;
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(FIRST_SEEN_MAGIC.len() + 12 + self.map.len() * 56);
        out.extend_from_slice(FIRST_SEEN_MAGIC);
        out.extend_from_slice(&self.grace_until_ms.to_be_bytes());
        out.extend_from_slice(&(self.map.len() as u32).to_be_bytes());
        for (p, s) in &self.map {
            let b = p.to_bytes();
            out.push(b.len() as u8); // a peer id is a multihash of at most 64 bytes' digest
            out.extend_from_slice(&b);
            out.extend_from_slice(&s.first_ms.to_be_bytes());
            out.extend_from_slice(&s.last_ms.to_be_bytes());
        }
        out
    }

    /// Everything as it is now counts as saved.
    fn mark_saved(&mut self) {
        for s in self.map.values_mut() {
            s.saved_last_ms = s.last_ms;
        }
        self.dirty = false;
    }

    /// Read what [`Self::encode`] wrote (or format 1), keeping what isn't forgotten by `now_ms`. Any
    /// flaw refuses the whole file: a half-read one could hold anything. Times dated ahead of
    /// `now_ms` (written before a clock step back) are brought back to it, and a grace hour still
    /// running resumes, never longer than [`PROBATION_MS`] from now.
    fn decode(bytes: &[u8], now_ms: u64) -> Result<Self, String> {
        let (grace_until_ms, rest) = if let Some(rest) = bytes.strip_prefix(FIRST_SEEN_MAGIC) {
            let (g, rest) = rest.split_first_chunk::<8>().ok_or("truncated")?;
            (u64::from_be_bytes(*g), rest)
        } else {
            (0, bytes.strip_prefix(FIRST_SEEN_MAGIC_V1).ok_or("not a first-seen file")?)
        };
        let (count, mut rest) = rest.split_first_chunk::<4>().ok_or("truncated")?;
        let count = u32::from_be_bytes(*count) as usize;
        let mut map = HashMap::with_capacity(count.min(MAX_FIRST_SEEN));
        let mut stepped = false;
        for _ in 0..count {
            let (&len, r) = rest.split_first().ok_or("truncated")?;
            let len = len as usize;
            if r.len() < len + 16 {
                return Err("truncated".into());
            }
            let p = PeerId::from_bytes(&r[..len]).map_err(|e| format!("a peer id: {e}"))?;
            let first_ms = u64::from_be_bytes(r[len..len + 8].try_into().expect("8 bytes"));
            let last_ms = u64::from_be_bytes(r[len + 8..len + 16].try_into().expect("8 bytes"));
            rest = &r[len + 16..];
            if first_ms > last_ms {
                return Err("first seen after last seen".into());
            }
            if now_ms.saturating_sub(last_ms) < FIRST_SEEN_KEEP_MS {
                stepped |= last_ms > now_ms;
                let (first_ms, last_ms) = (first_ms.min(now_ms), last_ms.min(now_ms));
                map.insert(p, Seen { first_ms, last_ms, saved_last_ms: last_ms });
            }
        }
        if !rest.is_empty() {
            return Err("trailing bytes".into());
        }
        let grace_until_ms = if grace_until_ms > now_ms { grace_until_ms.min(now_ms.saturating_add(PROBATION_MS)) } else { 0 };
        let mut seen = Self { map, dirty: stepped, grace_until_ms };
        if seen.map.len() > MAX_FIRST_SEEN {
            // Written by a build with a larger cap: keep the most recently seen.
            let mut order: Vec<(u64, PeerId)> = seen.map.iter().map(|(p, s)| (s.last_ms, *p)).collect();
            order.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            for (_, p) in &order[MAX_FIRST_SEEN..] {
                seen.map.remove(p);
            }
        }
        Ok(seen)
    }
}

/// The caps' state. A node keeps one for the gossip it receives: an agent [`IngressCaps::default`],
/// a bootstrap [`IngressCaps::with_probation`].
#[derive(Default)]
pub struct IngressCaps {
    authors: HashMap<PeerId, Author>,
    networks: HashMap<String, Network>,
    first_seen: FirstSeen,
    /// New authors list at most [`PROBATION_MODELS`] for [`PROBATION_MS`] (bootstraps only).
    probation: bool,
    /// New authors handed on by untrusted peers ([`Origin::ViaUntrusted`]).
    untrusted_new: Option<Bucket>,
    /// When the author table was last swept whole.
    last_lapse_all_ms: u64,
}

fn model_key(model: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    model.hash(&mut h);
    h.finish()
}

impl IngressCaps {
    /// A bootstrap's: as [`Default`], and a new author is on probation for its first hour.
    pub fn with_probation() -> Self {
        Self { probation: true, ..Default::default() }
    }

    /// A bootstrap that starts with no first-seen memory (a new server, the first start of this
    /// version, a lost or unreadable file) can't tell established providers from new ones: without
    /// this, every provider would be held to [`PROBATION_MODELS`] for an hour, network-wide on a
    /// rollout (review of the fixes, 29 Nov). For [`PROBATION_MS`] from `now_ms`, authors seen for
    /// the first time count as established. The per-network caps and the new-author rates still
    /// apply in that hour, so a flood then is bounded by them instead of by probation.
    pub fn start_grace(&mut self, now_ms: u64) {
        self.first_seen.grace_until_ms = now_ms.saturating_add(PROBATION_MS);
        self.first_seen.dirty = true;
    }

    /// When the grace hour ([`Self::start_grace`]) ends, if it hasn't by `now_ms`.
    pub fn grace_until(&self, now_ms: u64) -> Option<u64> {
        (self.first_seen.grace_until_ms > now_ms).then_some(self.first_seen.grace_until_ms)
    }

    /// A bootstrap's start: load the first-seen memory from `path` (its state directory's file, if
    /// it has one), and start or resume the grace hour as what it found calls for. A restart within
    /// a grace hour resumes it (the file holds when it ends), however many authors the file holds.
    ///
    /// Known gap, accepted: what changed since the last periodic save (up to a minute: authors met
    /// in the grace hour and dated back an hour, renewals) is lost if the process is killed rather
    /// than stopped; a stop (SIGTERM) saves it. Those authors are met again as new after a crash,
    /// within the grace hour still as established, after it on probation.
    pub fn start_from_file(&mut self, path: Option<&std::path::Path>, now_ms: u64) -> FirstSeenStart {
        let Some(path) = path else {
            self.start_grace(now_ms);
            return FirstSeenStart::NoStateDir;
        };
        match self.load_first_seen_file(path, now_ms) {
            Ok(authors) => match self.grace_until(now_ms) {
                Some(until_ms) => FirstSeenStart::GraceResumed { authors, until_ms },
                None if authors == 0 => {
                    self.start_grace(now_ms);
                    FirstSeenStart::Empty
                }
                None => FirstSeenStart::Loaded { authors },
            },
            Err(e) => {
                self.start_grace(now_ms);
                FirstSeenStart::Unreadable(e)
            }
        }
    }

    /// A gossip message from an author connected directly from `net` (any type): within that
    /// network's rate?
    pub fn network_message(&mut self, net: &str, now_ms: u64) -> Result<(), Refused> {
        let n = self.network(net, now_ms);
        let b = n.messages.get_or_insert(Bucket::full(NETWORK_MSGS_BURST, now_ms));
        if b.take(NETWORK_MSGS_BURST, NETWORK_MSGS_PER_SEC, now_ms) {
            Ok(())
        } else {
            Err(Refused::NetworkRate)
        }
    }

    /// Whether `author` is past probation: remembered, and first seen [`PROBATION_MS`] ago or more.
    /// A first sighting dated ahead of now (the clock stepped back since) counts as new: counted as
    /// old, a clock step forward and back let authors skip probation (second adversarial review,
    /// 29 Nov). [`FirstSeen::note`] brings it back to now.
    fn established(&self, author: &PeerId, now_ms: u64) -> bool {
        self.first_seen.first(author, now_ms).is_some_and(|f| now_ms.saturating_sub(f) >= PROBATION_MS)
    }

    /// An announcement of `model` by `author` (its gossip signature already checked), from
    /// `origin`: may it be listed and passed on? A model the author lists already always may (a
    /// renewal).
    pub fn announce(&mut self, author: &PeerId, model: &str, origin: Origin<'_>, now_ms: u64) -> Result<(), Refused> {
        let key = model_key(model);
        self.lapse(author, now_ms);
        let remembered = self.first_seen.first(author, now_ms).is_some();
        let established = self.established(author, now_ms);
        let cap = if self.probation && !established { PROBATION_MODELS } else { MODELS_PER_AUTHOR };
        if let Some(a) = self.authors.get_mut(author) {
            if let Some(at) = a.models.get_mut(&key) {
                *at = (*at).max(now_ms);
                a.last_ms = a.last_ms.max(now_ms);
                self.first_seen.note(author, now_ms);
                return Ok(());
            }
            if a.models.len() >= cap {
                return Err(Refused::AuthorFull);
            }
        }
        let listed = self.authors.contains_key(author);
        // The network it counts under: where it first showed up within the window (a provider that
        // moves keeps its count there until its models lapse). A new author handed on by an
        // untrusted peer counts under that forwarder's network; one this node remembers doesn't (a
        // refusal for the forwarder's count would drop the bootstrap's copy too: see the module).
        let net = match self.authors.get(author) {
            Some(a) => a.net.clone(),
            None => match origin {
                Origin::Direct(n) => Some(n.to_owned()),
                Origin::ViaUntrusted(fwd) if !remembered => Some(fwd.to_owned()),
                Origin::ViaTrusted | Origin::ViaUntrusted(_) => None,
            },
        };
        if let Some(net) = &net {
            if self.network_models(net, now_ms) >= MODELS_PER_NETWORK {
                return Err(Refused::NetworkFull);
            }
        }
        // The rates for new authors, last (a refusal above takes no token). An author remembered
        // from before isn't new.
        if !listed && !remembered {
            match (&net, origin) {
                // Handed on by an untrusted peer: its forwarder's network's bucket, then the
                // node-wide one, a token from each or from neither.
                (Some(net), Origin::ViaUntrusted(_)) => {
                    let mut node = self.untrusted_new.unwrap_or(Bucket::full(UNTRUSTED_NEW_BURST, now_ms));
                    node.refill(UNTRUSTED_NEW_BURST, UNTRUSTED_NEW_PER_SEC, now_ms);
                    let n = self.network(net, now_ms);
                    let fwd = n.untrusted_new.get_or_insert(Bucket::full(UNTRUSTED_NEW_PER_FORWARDER_BURST, now_ms));
                    fwd.refill(UNTRUSTED_NEW_PER_FORWARDER_BURST, UNTRUSTED_NEW_PER_FORWARDER_PER_SEC, now_ms);
                    if fwd.tokens < 1.0 {
                        return Err(Refused::NewAuthorsTooFast);
                    }
                    if node.tokens < 1.0 {
                        self.untrusted_new = Some(node);
                        return Err(Refused::UntrustedNewAuthors);
                    }
                    fwd.tokens -= 1.0;
                    node.tokens -= 1.0;
                    self.untrusted_new = Some(node);
                }
                (Some(net), _) => {
                    let n = self.network(net, now_ms);
                    let b = n.new_authors.get_or_insert(Bucket::full(NEW_AUTHORS_BURST, now_ms));
                    if !b.take(NEW_AUTHORS_BURST, NEW_AUTHORS_PER_SEC, now_ms) {
                        return Err(Refused::NewAuthorsTooFast);
                    }
                }
                (None, _) => {}
            }
        }
        if !listed {
            if self.authors.len() >= MAX_AUTHORS {
                self.make_room(now_ms);
            }
            if let Some(net) = &net {
                self.network(net, now_ms).authors.insert(*author);
            }
        }
        let a = self.authors.entry(*author).or_insert_with(|| Author { models: HashMap::new(), last_ms: now_ms, net });
        a.models.insert(key, now_ms);
        a.last_ms = a.last_ms.max(now_ms);
        self.first_seen.note(author, now_ms);
        Ok(())
    }

    /// Models `net`'s authors list now. Its authors' lapsed models are dropped as they are counted,
    /// so an author that left stops counting (they used to count until that author itself announced
    /// again, which kept a carrier-NAT address or a busy /48 "full": adversarial review 29 Nov). A
    /// network's authors are few (new ones come at [`NEW_AUTHORS_PER_SEC`]), so this is cheap.
    fn network_models(&mut self, net: &str, now_ms: u64) -> usize {
        let Some(n) = self.networks.get(net) else { return 0 };
        let ids: Vec<PeerId> = n.authors.iter().copied().collect();
        let mut listed = 0;
        for p in ids {
            self.lapse(&p, now_ms);
            listed += self.authors.get(&p).map_or(0, |a| a.models.len());
        }
        listed
    }

    /// A full author table: sweep it for lapsed models (at most every [`LAPSE_ALL_EVERY_MS`]); still
    /// full, drop [`EVICT_SHARE`] of it at once, those on probation first, least recently heard from
    /// first. Nobody is refused for a full table (it used to refuse every new author, honest
    /// providers too, until someone lapsed). A dropped author loses only its count here: its records
    /// stay where they are, and its next announce lists it again.
    ///
    /// Known gap (second adversarial review, 29 Nov), left as is: the dropped author's records stay
    /// listed until their TTL while its counts start again from zero, so an author that gets itself
    /// evicted could have up to about twice its caps listed for one [`WINDOW_MS`]. Evicting takes a
    /// full table, which takes thousands of authors arriving within the rates, and the excess lapses
    /// within the window; keeping counts for evicted authors would need the very table that is full.
    fn make_room(&mut self, now_ms: u64) {
        if now_ms.saturating_sub(self.last_lapse_all_ms) >= LAPSE_ALL_EVERY_MS || now_ms < self.last_lapse_all_ms {
            self.last_lapse_all_ms = now_ms;
            let ids: Vec<PeerId> = self.authors.keys().copied().collect();
            for p in ids {
                self.lapse(&p, now_ms);
            }
        }
        if self.authors.len() < MAX_AUTHORS {
            return;
        }
        let n = (MAX_AUTHORS / EVICT_SHARE).max(1).min(self.authors.len());
        let mut order: Vec<(bool, u64, PeerId)> =
            self.authors.iter().map(|(p, a)| (self.established(p, now_ms), a.last_ms, *p)).collect();
        // `false` (on probation) sorts first.
        order.select_nth_unstable_by_key(n - 1, |(established, last, _)| (*established, *last));
        for (_, _, p) in &order[..n] {
            self.remove_author(p);
        }
    }

    fn remove_author(&mut self, author: &PeerId) {
        if let Some(a) = self.authors.remove(author) {
            if let Some(n) = a.net.and_then(|net| self.networks.get_mut(&net)) {
                n.authors.remove(author);
            }
        }
    }

    /// The network's entry, made if new (bounded: when full, those with no author listed go first,
    /// then the least recently used).
    fn network(&mut self, net: &str, now_ms: u64) -> &mut Network {
        if !self.networks.contains_key(net) && self.networks.len() >= MAX_NETWORKS {
            self.networks.retain(|_, n| !n.authors.is_empty());
            if self.networks.len() >= MAX_NETWORKS {
                if let Some(k) = self.networks.iter().min_by_key(|(_, n)| n.last_ms).map(|(k, _)| k.clone()) {
                    if let Some(gone) = self.networks.remove(&k) {
                        for p in gone.authors {
                            if let Some(a) = self.authors.get_mut(&p) {
                                a.net = None;
                            }
                        }
                    }
                }
            }
        }
        let n = self.networks.entry(net.to_owned()).or_default();
        n.last_ms = n.last_ms.max(now_ms);
        n
    }

    /// Forget `author`'s models not announced within the window (and the author, with none left).
    /// Its first sighting stays remembered.
    fn lapse(&mut self, author: &PeerId, now_ms: u64) {
        let Some(a) = self.authors.get_mut(author) else { return };
        a.models.retain(|_, at| now_ms.saturating_sub(*at) < WINDOW_MS);
        if a.models.is_empty() {
            self.remove_author(author);
        }
    }

    /// Authors listed now (for metrics and tests).
    pub fn authors(&self) -> usize {
        self.authors.len()
    }

    /// Authors in the first-seen memory (for metrics and tests).
    pub fn remembered(&self) -> usize {
        self.first_seen.map.len()
    }

    /// Whether the first-seen memory changed since it was last saved or loaded.
    pub fn first_seen_dirty(&self) -> bool {
        self.first_seen.dirty
    }

    /// The first-seen memory as bytes for [`write_first_seen`], and marked saved.
    pub fn take_first_seen_snapshot(&mut self) -> Vec<u8> {
        let bytes = self.first_seen.encode();
        self.first_seen.mark_saved();
        bytes
    }

    /// A save of the memory failed: it must be saved again.
    pub fn first_seen_unsaved(&mut self) {
        self.first_seen.dirty = true;
    }

    /// Replace the first-seen memory with one read from `bytes` (written by
    /// [`Self::take_first_seen_snapshot`]); returns how many authors it holds. On an error the
    /// memory is left as it was.
    pub fn load_first_seen(&mut self, bytes: &[u8], now_ms: u64) -> Result<usize, String> {
        self.first_seen = FirstSeen::decode(bytes, now_ms)?;
        Ok(self.first_seen.map.len())
    }

    /// Save the first-seen memory to `path` now ([`write_first_seen`]), and mark it saved.
    pub fn save_first_seen(&mut self, path: &std::path::Path) -> std::io::Result<()> {
        let bytes = self.take_first_seen_snapshot();
        let r = write_first_seen(path, &bytes);
        if r.is_err() {
            self.first_seen.dirty = true;
        }
        r
    }

    /// Load the first-seen memory from `path`. A missing file is no error (none saved yet: `Ok(0)`);
    /// an unreadable or damaged one is, and the memory then starts empty.
    pub fn load_first_seen_file(&mut self, path: &std::path::Path, now_ms: u64) -> Result<usize, String> {
        match std::fs::read(path) {
            Ok(bytes) => self.load_first_seen(&bytes, now_ms),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(0),
            Err(e) => Err(e.to_string()),
        }
    }
}

/// How a bootstrap's first-seen memory started ([`IngressCaps::start_from_file`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FirstSeenStart {
    /// No state directory: nothing is kept across restarts; a grace hour started.
    NoStateDir,
    /// No file yet, or one with nobody in it and no grace hour running: a grace hour started.
    Empty,
    /// The file couldn't be read: the memory starts empty, and a grace hour started.
    Unreadable(String),
    /// Loaded; no grace hour.
    Loaded { authors: usize },
    /// Loaded, within the grace hour a previous start began: it goes on until `until_ms`.
    GraceResumed { authors: usize, until_ms: u64 },
}

/// A first-seen file, saved off the event loop (a blocking thread) while the memory keeps
/// changing. Second adversarial review, 29 Nov: a failed write never marked the memory unsaved
/// again, and a slow periodic write could finish after the shutdown write and rename its older
/// snapshot over the newer one. Each snapshot here has a generation, and a write is renamed into
/// place only if no newer one has been; a failed write is reported to the loop
/// ([`Self::restore_unsaved`]) so the next tick saves again.
pub struct FirstSeenFile {
    path: std::path::PathBuf,
    generations: std::sync::atomic::AtomicU64,
    /// The newest generation renamed into place (held across the rename).
    newest: std::sync::Mutex<u64>,
    failed: std::sync::atomic::AtomicBool,
}

/// One snapshot of the memory, to write with [`FirstSeenFile::write`].
pub struct FirstSeenSnapshot {
    generation: u64,
    bytes: Vec<u8>,
}

impl FirstSeenFile {
    pub fn new(path: std::path::PathBuf) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            path,
            generations: Default::default(),
            newest: Default::default(),
            failed: Default::default(),
        })
    }

    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// A snapshot of `caps`' memory if it changed since the last (always, with `force`), now
    /// counted as saved.
    pub fn snapshot(&self, caps: &mut IngressCaps, force: bool) -> Option<FirstSeenSnapshot> {
        if !force && !caps.first_seen_dirty() {
            return None;
        }
        let generation = self.generations.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
        Some(FirstSeenSnapshot { generation, bytes: caps.take_first_seen_snapshot() })
    }

    /// Write `snap` (blocking): `Ok(false)` if a newer snapshot was written first, so this one was
    /// dropped. On an error the memory is to be saved again ([`Self::restore_unsaved`]).
    pub fn write(&self, snap: FirstSeenSnapshot) -> std::io::Result<bool> {
        let r = write_first_seen_ordered(&self.path, &snap.bytes, snap.generation, &self.newest);
        if r.is_err() {
            self.failed.store(true, std::sync::atomic::Ordering::Release);
        }
        r
    }

    /// If a write failed since this was last asked, mark `caps`' memory unsaved (true).
    pub fn restore_unsaved(&self, caps: &mut IngressCaps) -> bool {
        let failed = self.failed.swap(false, std::sync::atomic::Ordering::AcqRel);
        if failed {
            caps.first_seen_unsaved();
        }
        failed
    }
}

/// Write `bytes` to `path` whole or not at all: to a temporary file beside it, synced, then renamed
/// over it (a crash mid-write leaves the old file, never half a new one). Each write has its own
/// temporary file, so two at once can't mix.
pub fn write_first_seen(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    write_first_seen_ordered(path, bytes, 0, &std::sync::Mutex::new(0)).map(|_| ())
}

/// [`write_first_seen`], renamed into place only if `generation` is newer than `*newest` (then
/// set to it); `generation` 0 is unordered (always renamed). `Ok(false)`: dropped as older.
fn write_first_seen_ordered(path: &std::path::Path, bytes: &[u8], generation: u64, newest: &std::sync::Mutex<u64>) -> std::io::Result<bool> {
    use std::io::Write;
    static WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".tmp{}", WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let tmp = std::path::PathBuf::from(tmp);
    let written = (|| {
        // `--state-dir` may name a folder that doesn't exist yet (systemd's StateDirectory= makes
        // its own; a hand-started bootstrap's isn't): make it, readable by this user only. Found in
        // the AWS rerun, 29 Nov: every save failed with "No such file or directory".
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty() && !d.exists()) {
            let mut b = std::fs::DirBuilder::new();
            b.recursive(true);
            #[cfg(unix)]
            std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
            b.create(dir)?;
        }
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        let mut newest = newest.lock().unwrap_or_else(|e| e.into_inner());
        if generation != 0 && generation <= *newest {
            let _ = std::fs::remove_file(&tmp);
            return Ok(false);
        }
        std::fs::rename(&tmp, path)?;
        *newest = (*newest).max(generation);
        Ok(true)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;

    const T0: u64 = 1_800_000_000_000;
    const D: Origin<'static> = Origin::ViaTrusted;

    /// At a bootstrap a new author lists [`PROBATION_MODELS`] for its first hour, then up to
    /// [`MODELS_PER_AUTHOR`].
    #[test]
    fn a_new_author_lists_a_few_models_then_up_to_its_cap() {
        let mut c = IngressCaps::with_probation();
        let a = PeerId::random();
        for i in 0..PROBATION_MODELS {
            assert_eq!(c.announce(&a, &format!("m{i}"), D, T0), Ok(()));
        }
        assert_eq!(c.announce(&a, "one-more", D, T0), Err(Refused::AuthorFull), "on probation");
        assert_eq!(c.announce(&a, "m0", D, T0 + 1_000), Ok(()), "a renewal");
        assert_eq!(c.announce(&PeerId::random(), "one-more", D, T0), Ok(()), "another author has its own");
        // Present for the hour (renewing its models), it may list up to the full cap.
        let mut t = T0;
        while t < T0 + PROBATION_MS {
            t += WINDOW_MS / 2;
            for i in 0..PROBATION_MODELS {
                assert_eq!(c.announce(&a, &format!("m{i}"), D, t), Ok(()));
            }
        }
        for i in PROBATION_MODELS..MODELS_PER_AUTHOR {
            assert_eq!(c.announce(&a, &format!("m{i}"), D, t), Ok(()));
        }
        assert_eq!(c.announce(&a, "one-more", D, t), Err(Refused::AuthorFull));
    }

    /// The AWS rerun (29 Nov): a `--state-dir` that didn't exist yet was never created, so nothing
    /// was ever saved.
    #[test]
    fn saving_makes_a_missing_state_folder() {
        let dir = std::env::temp_dir().join(format!("oh-fs-{}", std::process::id())).join("state");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
        let path = dir.join("ingress_first_seen.bin");
        write_first_seen(&path, b"x").expect("saved into a folder it made");
        assert_eq!(std::fs::read(&path).unwrap(), b"x");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// A bootstrap that starts with no first-seen memory gives the authors it meets in its first
    /// hour their full cap (a rollout would otherwise hold every provider to a few models for an
    /// hour); an author first met after that hour is on probation as usual.
    #[test]
    fn a_bootstrap_starting_without_memory_holds_no_one_to_probation_in_its_first_hour() {
        let mut c = IngressCaps::with_probation();
        c.start_grace(T0);
        let early = PeerId::random();
        for i in 0..MODELS_PER_AUTHOR {
            assert_eq!(c.announce(&early, &format!("m{i}"), D, T0 + 60_000), Ok(()), "met in the grace hour");
        }
        // Still established later (its first sighting was dated an hour back).
        assert!(c.established(&early, T0 + PROBATION_MS + 1));
        let late = PeerId::random();
        let t = T0 + PROBATION_MS + 1;
        for i in 0..PROBATION_MODELS {
            assert_eq!(c.announce(&late, &format!("m{i}"), D, t), Ok(()));
        }
        assert_eq!(c.announce(&late, "one-more", D, t), Err(Refused::AuthorFull), "met after the grace hour: on probation");
    }

    /// Adversarial review 29 Nov: an author that lapsed (a laptop asleep over 5 minutes) went back on
    /// probation for an hour. It is remembered now, for a week after it was last seen.
    #[test]
    fn an_established_author_that_lapses_is_not_on_probation_again() {
        let mut c = IngressCaps::with_probation();
        let a = PeerId::random();
        assert_eq!(c.announce(&a, "m0", D, T0), Ok(()));
        // Back after two hours away: its models lapsed, but it was first seen two hours ago.
        let back = T0 + 2 * PROBATION_MS;
        for i in 0..MODELS_PER_AUTHOR {
            assert_eq!(c.announce(&a, &format!("m{i}"), D, back), Ok(()), "model {i}");
        }
        // One new within the hour, gone and back, still is.
        let b = PeerId::random();
        assert_eq!(c.announce(&b, "m0", D, T0), Ok(()));
        let soon = T0 + WINDOW_MS + 1;
        for i in 0..PROBATION_MODELS {
            assert_eq!(c.announce(&b, &format!("n{i}"), D, soon), Ok(()));
        }
        assert_eq!(c.announce(&b, "one-more", D, soon), Err(Refused::AuthorFull));
        // Away for over a week: forgotten, new again.
        let much_later = back + FIRST_SEEN_KEEP_MS + 1;
        for i in 0..PROBATION_MODELS {
            assert_eq!(c.announce(&a, &format!("x{i}"), D, much_later), Ok(()));
        }
        assert_eq!(c.announce(&a, "one-more", D, much_later), Err(Refused::AuthorFull));
    }

    /// Agents don't apply probation: what they get came through a bootstrap's check.
    #[test]
    fn an_agent_applies_no_probation_but_keeps_the_author_cap() {
        let mut c = IngressCaps::default();
        let a = PeerId::random();
        for i in 0..MODELS_PER_AUTHOR {
            assert_eq!(c.announce(&a, &format!("m{i}"), D, T0), Ok(()));
        }
        assert_eq!(c.announce(&a, "one-more", D, T0), Err(Refused::AuthorFull));
    }

    /// The first-seen memory survives a restart through its file (a bootstrap restart used to put
    /// every provider back on probation), and a missing or damaged file is no failure.
    #[test]
    fn the_first_seen_memory_survives_a_restart_through_its_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ingress_first_seen.bin");
        let mut c = IngressCaps::with_probation();
        assert_eq!(c.load_first_seen_file(&path, T0), Ok(0), "no file yet");
        let old = PeerId::random();
        assert_eq!(c.announce(&old, "m", D, T0), Ok(()));
        assert!(c.first_seen_dirty());
        c.save_first_seen(&path).unwrap();
        assert!(!c.first_seen_dirty());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "renamed into place, nothing left beside it");
        // Restarted two hours later: a fresh table, the memory from the file.
        let t = T0 + 2 * PROBATION_MS;
        let mut c = IngressCaps::with_probation();
        assert_eq!(c.load_first_seen_file(&path, t), Ok(1));
        for i in 0..MODELS_PER_AUTHOR {
            assert_eq!(c.announce(&old, &format!("m{i}"), D, t), Ok(()), "not on probation");
        }
        let new = PeerId::random();
        for i in 0..PROBATION_MODELS {
            assert_eq!(c.announce(&new, &format!("m{i}"), D, t), Ok(()));
        }
        assert_eq!(c.announce(&new, "one-more", D, t), Err(Refused::AuthorFull), "a new one still is");
        // A damaged file: refused whole, the memory starts empty.
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.truncate(bytes.len() - 3);
        std::fs::write(&path, &bytes).unwrap();
        let mut c = IngressCaps::with_probation();
        assert!(c.load_first_seen_file(&path, t).is_err());
        assert_eq!(c.remembered(), 0);
        std::fs::write(&path, b"junk").unwrap();
        assert!(c.load_first_seen_file(&path, t).is_err());
        // Entries forgotten by the time of loading are dropped.
        let mut c = IngressCaps::with_probation();
        assert_eq!(c.announce(&PeerId::random(), "m", D, T0), Ok(()));
        let snap = c.take_first_seen_snapshot();
        assert_eq!(IngressCaps::default().load_first_seen(&snap, T0 + FIRST_SEEN_KEEP_MS + 1), Ok(0));
    }

    #[test]
    fn the_first_seen_memory_stays_bounded_and_keeps_the_recently_seen() {
        let mut f = FirstSeen::default();
        let recent = PeerId::random();
        for i in 0..MAX_FIRST_SEEN {
            f.note(&PeerId::random(), T0 + i as u64);
        }
        f.note(&recent, T0 + MAX_FIRST_SEEN as u64);
        assert!(f.map.len() <= MAX_FIRST_SEEN);
        assert!(f.first(&recent, T0 + MAX_FIRST_SEEN as u64).is_some());
        // An eighth went at once: the next inserts cost no scan.
        assert_eq!(f.map.len(), MAX_FIRST_SEEN - MAX_FIRST_SEEN / EVICT_SHARE + 1);
    }

    #[test]
    fn a_network_brings_new_authors_at_a_rate_and_lists_at_most_its_ceiling() {
        let mut c = IngressCaps::with_probation();
        let net = Origin::Direct("100.64.0.1");
        // L5b: many authors on one address. The burst passes, then one per 30 s.
        let authors: Vec<PeerId> = (0..40).map(|_| PeerId::random()).collect();
        for a in &authors[..NEW_AUTHORS_BURST as usize] {
            assert_eq!(c.announce(a, "m", net, T0), Ok(()));
        }
        let next = authors[NEW_AUTHORS_BURST as usize];
        assert_eq!(c.announce(&next, "m", net, T0), Err(Refused::NewAuthorsTooFast));
        assert_eq!(c.announce(&next, "m", net, T0 + 30_000), Ok(()));
        // Another network has its own.
        assert_eq!(c.announce(&authors[30], "m", Origin::Direct("2001:db8:1::/48"), T0), Ok(()));
        // Once past probation (present an hour, renewing), known authors add models up to the
        // network's ceiling.
        let known = &authors[..=NEW_AUTHORS_BURST as usize];
        let mut t = T0 + 30_000;
        while t < T0 + 30_000 + PROBATION_MS {
            t += WINDOW_MS / 2;
            for a in known {
                assert_eq!(c.announce(a, "m", net, t), Ok(()));
            }
        }
        let mut listed = known.len();
        'fill: for a in known {
            for i in 1..MODELS_PER_AUTHOR {
                if listed == MODELS_PER_NETWORK {
                    break 'fill;
                }
                assert_eq!(c.announce(a, &format!("x{i}"), net, t), Ok(()));
                listed += 1;
            }
        }
        assert_eq!(listed, MODELS_PER_NETWORK);
        let last = authors[NEW_AUTHORS_BURST as usize]; // lists 1 model: room of its own, none in its network
        assert_eq!(c.announce(&last, "y", net, t), Err(Refused::NetworkFull));
        assert_eq!(c.announce(&authors[0], "m", net, t), Ok(()), "a renewal still passes");
        // An author that first showed up via a bootstrap (no network known) isn't counted there.
        assert_eq!(c.announce(&authors[35], "y", Origin::ViaTrusted, t), Ok(()));
    }

    /// Adversarial review 29 Nov: a network's count included authors that had left (their models
    /// lapsed only when they themselves announced again), so it could stay "full".
    #[test]
    fn a_network_count_drops_the_authors_that_left() {
        let mut c = IngressCaps::default();
        let net = Origin::Direct("100.64.0.9");
        let fill: Vec<PeerId> = (0..(MODELS_PER_NETWORK / MODELS_PER_AUTHOR)).map(|_| PeerId::random()).collect();
        for a in &fill {
            for i in 0..MODELS_PER_AUTHOR {
                assert_eq!(c.announce(a, &format!("m{i}"), net, T0), Ok(()));
            }
        }
        let honest = PeerId::random();
        assert_eq!(c.announce(&honest, "m", net, T0), Err(Refused::NetworkFull));
        // They all go quiet; the window passes. Nobody of theirs announces again.
        let later = T0 + WINDOW_MS + 1;
        assert_eq!(c.announce(&honest, "m", net, later), Ok(()), "their models no longer count");
        assert_eq!(c.authors(), 1);
    }

    /// Adversarial review 29 Nov: a full author table refused every new author, honest ones too.
    /// Now the least valuable go, an eighth at a time.
    #[test]
    fn a_full_table_evicts_instead_of_refusing_and_keeps_the_established() {
        let mut c = IngressCaps::with_probation();
        // Established authors: first seen over an hour ago, last heard from before every one on
        // probation (so oldest-first alone would drop them first: second adversarial review, 29 Nov).
        let t = T0 + PROBATION_MS;
        let established: Vec<PeerId> = (0..64).map(|_| PeerId::random()).collect();
        for a in &established {
            assert_eq!(c.announce(a, "m", D, T0), Ok(()));
            assert_eq!(c.announce(a, "m", D, t), Ok(()), "a renewal, past its probation");
        }
        let mut probation = Vec::new();
        for i in 0..(MAX_AUTHORS - established.len()) {
            let p = PeerId::random();
            assert_eq!(c.announce(&p, "m", D, t + 1 + i as u64 % 1000), Ok(()));
            probation.push(p);
        }
        assert_eq!(c.authors(), MAX_AUTHORS);
        assert!(established.iter().all(|a| c.authors[a].last_ms < probation.iter().map(|p| c.authors[p].last_ms).min().unwrap()));
        // One more: room is made, not refused.
        let newcomer = PeerId::random();
        assert_eq!(c.announce(&newcomer, "m", D, t + 1_001), Ok(()));
        assert_eq!(c.authors(), MAX_AUTHORS - MAX_AUTHORS / EVICT_SHARE + 1, "an eighth went at once");
        assert!(established.iter().all(|a| c.authors.contains_key(a)), "the established stay");
        // The next inserts cost no scan: they fit in the room made.
        for _ in 0..(MAX_AUTHORS / EVICT_SHARE - 1) {
            let before = c.last_lapse_all_ms;
            assert_eq!(c.announce(&PeerId::random(), "m", D, t + 5_000), Ok(()));
            assert_eq!(c.last_lapse_all_ms, before, "no sweep while there is room");
        }
        assert_eq!(c.authors(), MAX_AUTHORS);
        // Full again: a sweep, at most once a second.
        assert_eq!(c.announce(&PeerId::random(), "m", D, t + 5_000), Ok(()));
        assert_eq!(c.last_lapse_all_ms, t + 5_000);
        assert!(c.authors() <= MAX_AUTHORS);
    }

    /// Adversarial review 29 Nov: a forwarded announcement's author has no known network, so one
    /// connection could bring announcements signed by thousands of fresh keys. New authors handed on
    /// by an untrusted peer share one node-wide bucket; established authors, and anything from a
    /// bootstrap, never draw from it.
    #[test]
    fn new_authors_through_untrusted_peers_share_a_bucket_and_the_known_never_wait() {
        let mut c = IngressCaps::default();
        let known: Vec<PeerId> = (0..200).map(|_| PeerId::random()).collect();
        for a in &known {
            assert_eq!(c.announce(a, "m", Origin::ViaTrusted, T0), Ok(()), "a bootstrap's: no bucket");
        }
        // Many forwarders (each within its own bucket) drain the node-wide one.
        let fwd: Vec<String> = (0..64).map(|i| format!("203.0.113.{i}")).collect();
        let mut passed = 0;
        for f in &fwd {
            for _ in 0..UNTRUSTED_NEW_PER_FORWARDER_BURST as usize {
                if c.announce(&PeerId::random(), "m", Origin::ViaUntrusted(f), T0).is_ok() {
                    passed += 1;
                }
            }
        }
        assert_eq!(passed, UNTRUSTED_NEW_BURST as usize);
        let sybil = PeerId::random();
        assert_eq!(c.announce(&sybil, "m", Origin::ViaUntrusted(&fwd[63]), T0), Err(Refused::UntrustedNewAuthors));
        // Every known author still passes through an untrusted forwarder, also after lapsing, and
        // draws nothing (the buckets are empty).
        let later = T0 + WINDOW_MS + 1;
        for a in &known {
            assert_eq!(c.announce(a, "m2", Origin::ViaUntrusted(&fwd[0]), later), Ok(()));
        }
        // A trusted forwarder, or a direct connection, never draws from it.
        assert_eq!(c.announce(&sybil, "m", Origin::ViaTrusted, later), Ok(()));
        assert_eq!(c.announce(&PeerId::random(), "m", Origin::Direct("198.51.100.1"), later), Ok(()));
    }

    /// Second adversarial review, 29 Nov: new authors from untrusted forwarders drew only from the
    /// node-wide bucket and were counted under no network, so one forwarder could drain the bucket
    /// for everyone and list past [`MODELS_PER_NETWORK`]. Each forwarder's network has its own small
    /// bucket first, and its new authors' models count under it; remembered authors are exempt.
    #[test]
    fn one_untrusted_forwarder_has_its_own_bucket_and_network_count() {
        let mut c = IngressCaps::default();
        let known = PeerId::random();
        assert_eq!(c.announce(&known, "m0", Origin::ViaTrusted, T0 - WINDOW_MS - 1), Ok(()));
        let one = Origin::ViaUntrusted("203.0.113.7");
        let mine: Vec<PeerId> = (0..UNTRUSTED_NEW_PER_FORWARDER_BURST as usize).map(|_| PeerId::random()).collect();
        for a in &mine {
            assert_eq!(c.announce(a, "m0", one, T0), Ok(()));
        }
        assert_eq!(c.announce(&PeerId::random(), "m0", one, T0), Err(Refused::NewAuthorsTooFast), "its own bucket is empty");
        assert_eq!(
            c.announce(&PeerId::random(), "m0", Origin::ViaUntrusted("203.0.113.8"), T0),
            Ok(()),
            "it didn't drain the node-wide bucket for another forwarder"
        );
        // Its authors' models count under its network: 8 authors at 128 fill it.
        for a in &mine {
            for i in 1..MODELS_PER_AUTHOR {
                assert_eq!(c.announce(a, &format!("m{i}"), one, T0), Ok(()));
            }
        }
        let t = T0 + 60_000; // a token again in its own bucket
        assert_eq!(c.announce(&PeerId::random(), "m0", one, t), Err(Refused::NetworkFull), "counted under the forwarder");
        // A remembered author (met through a bootstrap before; its models lapsed since) is charged
        // nothing and counted under no forwarder, even one whose network is full.
        assert_eq!(c.announce(&known, "m1", one, t), Ok(()), "remembered: not counted under the full forwarder network");
    }

    /// Second adversarial review, 29 Nov: the first-seen memory evicted oldest-last-seen first, so a
    /// flood of fresh keys pushed out established providers that were away (asleep overnight).
    #[test]
    fn a_full_first_seen_memory_evicts_the_never_established_first() {
        let mut f = FirstSeen::default();
        // Established a day ago (present for two hours), away since.
        let established: Vec<PeerId> = (0..1_000).map(|_| PeerId::random()).collect();
        for p in &established {
            f.note(p, T0);
            f.note(p, T0 + 2 * PROBATION_MS);
        }
        // Then a flood of fresh keys, each seen once, all more recently.
        let flood_at = T0 + 24 * PROBATION_MS;
        for i in 0..(MAX_FIRST_SEEN - established.len()) {
            f.note(&PeerId::random(), flood_at + i as u64);
        }
        assert_eq!(f.map.len(), MAX_FIRST_SEEN);
        f.note(&PeerId::random(), flood_at + MAX_FIRST_SEEN as u64);
        let now = flood_at + MAX_FIRST_SEEN as u64;
        assert!(established.iter().all(|p| f.first(p, now) == Some(T0)), "the established stay");
        assert_eq!(f.map.len(), MAX_FIRST_SEEN - MAX_FIRST_SEEN / EVICT_SHARE + 1);
    }

    /// Second adversarial review, 29 Nov: a first sighting dated ahead of now (the clock stepped
    /// forward, then back) counted as old, so the author skipped probation; and one loaded from a
    /// file written before the step back stayed ahead.
    #[test]
    fn a_clock_step_forward_and_back_skips_no_probation() {
        let mut c = IngressCaps::with_probation();
        let a = PeerId::random();
        let ahead = T0 + 2 * PROBATION_MS;
        assert_eq!(c.announce(&a, "m0", D, ahead), Ok(()), "met while the clock was ahead");
        // The clock steps back to T0.
        for i in 1..PROBATION_MODELS {
            assert_eq!(c.announce(&a, &format!("m{i}"), D, T0), Ok(()));
        }
        assert_eq!(c.announce(&a, "one-more", D, T0), Err(Refused::AuthorFull), "still on probation");
        // Loaded from a file written while ahead: brought back to now, established an hour later.
        let mut ahead_caps = IngressCaps::with_probation();
        let b = PeerId::random();
        assert_eq!(ahead_caps.announce(&b, "m", D, ahead), Ok(()));
        let snap = ahead_caps.take_first_seen_snapshot();
        let mut c = IngressCaps::with_probation();
        assert_eq!(c.load_first_seen(&snap, T0), Ok(1));
        assert!(!c.established(&b, T0 + PROBATION_MS - 1));
        assert!(c.established(&b, T0 + PROBATION_MS), "first seen at the load, not ahead of it");
    }

    /// Second adversarial review, 29 Nov: the "save again after an hour" check compared each renewal
    /// with the previous one (2 minutes before), so a provider present all along never dirtied the
    /// memory and the file's last-seen went stale. It compares with what was last saved now.
    #[test]
    fn a_provider_renewing_every_two_minutes_is_saved_again_within_the_hour_step() {
        let mut c = IngressCaps::default();
        let a = PeerId::random();
        assert_eq!(c.announce(&a, "m", D, T0), Ok(()));
        let _ = c.take_first_seen_snapshot();
        let mut t = T0;
        while t < T0 + LAST_SEEN_SAVE_STEP_MS - 120_000 {
            t += 120_000;
            assert_eq!(c.announce(&a, "m", D, t), Ok(()));
            assert!(!c.first_seen_dirty(), "not for every renewal");
        }
        t += 120_000;
        assert_eq!(c.announce(&a, "m", D, t), Ok(()));
        assert!(c.first_seen_dirty(), "an hour from the saved value: saved again");
    }

    fn v1_file(entries: &[(PeerId, u64, u64)]) -> Vec<u8> {
        let mut out = FIRST_SEEN_MAGIC_V1.to_vec();
        out.extend_from_slice(&(entries.len() as u32).to_be_bytes());
        for (p, f, l) in entries {
            let b = p.to_bytes();
            out.push(b.len() as u8);
            out.extend_from_slice(&b);
            out.extend_from_slice(&f.to_be_bytes());
            out.extend_from_slice(&l.to_be_bytes());
        }
        out
    }

    /// Second adversarial review, 29 Nov: a restart within the grace hour loaded the partial memory
    /// and didn't resume grace, so every provider not yet in it was held to probation. The grace
    /// hour's end is saved with the memory (format 2) and resumed.
    #[test]
    fn a_restart_within_the_grace_hour_resumes_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ingress_first_seen.bin");
        let file = FirstSeenFile::new(path.clone());
        let mut c = IngressCaps::with_probation();
        assert_eq!(c.start_from_file(Some(&path), T0), FirstSeenStart::Empty);
        let early = PeerId::random();
        assert_eq!(c.announce(&early, "m", D, T0 + 600_000), Ok(()));
        file.write(file.snapshot(&mut c, false).expect("changed")).unwrap();
        // Restarted 20 minutes in: the file holds one author, and the grace hour goes on.
        let t = T0 + 1_200_000;
        let mut c = IngressCaps::with_probation();
        assert_eq!(c.start_from_file(Some(&path), t), FirstSeenStart::GraceResumed { authors: 1, until_ms: T0 + PROBATION_MS });
        let late = PeerId::random();
        for i in 0..MODELS_PER_AUTHOR {
            assert_eq!(c.announce(&late, &format!("m{i}"), D, t), Ok(()), "met in the resumed grace hour: not on probation");
        }
    }

    /// A file with authors and no grace hour running starts none; one written by the previous
    /// format (no grace field) still loads, as having none.
    #[test]
    fn a_non_empty_file_starts_no_grace() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ingress_first_seen.bin");
        let old = PeerId::random();
        std::fs::write(&path, v1_file(&[(old, T0 - 2 * PROBATION_MS, T0 - 60_000)])).unwrap();
        let mut c = IngressCaps::with_probation();
        assert_eq!(c.start_from_file(Some(&path), T0), FirstSeenStart::Loaded { authors: 1 });
        assert_eq!(c.grace_until(T0), None);
        let new = PeerId::random();
        for i in 0..PROBATION_MODELS {
            assert_eq!(c.announce(&new, &format!("m{i}"), D, T0), Ok(()));
        }
        assert_eq!(c.announce(&new, "one-more", D, T0), Err(Refused::AuthorFull), "a new author is on probation");
        for i in 0..MODELS_PER_AUTHOR {
            assert_eq!(c.announce(&old, &format!("m{i}"), D, T0), Ok(()), "the remembered one isn't");
        }
        // Saved again in format 2, a grace hour that ended isn't resumed; one claimed far ahead (a
        // damaged file, or one written with the clock ahead) is cut to an hour from now.
        let mut c2 = IngressCaps::with_probation();
        c2.start_grace(T0);
        let bytes = c2.take_first_seen_snapshot();
        assert!(bytes.starts_with(FIRST_SEEN_MAGIC));
        let mut c3 = IngressCaps::default();
        c3.load_first_seen(&bytes, T0 + PROBATION_MS).unwrap();
        assert_eq!(c3.grace_until(T0 + PROBATION_MS), None);
        c2.start_grace(T0 + 100 * PROBATION_MS);
        let bytes = c2.take_first_seen_snapshot();
        c3.load_first_seen(&bytes, T0).unwrap();
        assert_eq!(c3.grace_until(T0), Some(T0 + PROBATION_MS));
    }

    /// Authors met in the grace hour are saved dated an hour back, so after a restart past the
    /// grace hour, but less than an hour after they were met, they are still established.
    #[test]
    fn grace_backdated_authors_survive_a_save_and_reload() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ingress_first_seen.bin");
        let file = FirstSeenFile::new(path.clone());
        let mut c = IngressCaps::with_probation();
        assert_eq!(c.start_from_file(Some(&path), T0), FirstSeenStart::Empty);
        let met = PeerId::random();
        assert_eq!(c.announce(&met, "m", D, T0 + 50 * 60_000), Ok(()), "met 50 minutes into the grace hour");
        file.write(file.snapshot(&mut c, false).expect("changed")).unwrap();
        let t = T0 + 70 * 60_000; // grace over; met only 20 minutes ago
        let mut c = IngressCaps::with_probation();
        assert_eq!(c.start_from_file(Some(&path), t), FirstSeenStart::Loaded { authors: 1 });
        for i in 0..MODELS_PER_AUTHOR {
            assert_eq!(c.announce(&met, &format!("m{i}"), D, t), Ok(()), "established");
        }
    }

    /// Second adversarial review, 29 Nov: a periodic save marked the memory saved before its write,
    /// and a failed write never marked it unsaved again.
    #[test]
    fn a_failed_save_marks_the_memory_unsaved_again() {
        let dir = tempfile::tempdir().unwrap();
        let blocker = dir.path().join("not-a-folder");
        std::fs::write(&blocker, b"x").unwrap();
        let file = FirstSeenFile::new(blocker.join("ingress_first_seen.bin"));
        let mut c = IngressCaps::default();
        assert_eq!(c.announce(&PeerId::random(), "m", D, T0), Ok(()));
        let snap = file.snapshot(&mut c, false).expect("changed");
        assert!(!c.first_seen_dirty());
        assert!(file.write(snap).is_err());
        assert!(file.restore_unsaved(&mut c));
        assert!(c.first_seen_dirty(), "to be saved again");
        assert!(!file.restore_unsaved(&mut c), "reported once");
    }

    /// Second adversarial review, 29 Nov: a periodic write finishing after the stop's write renamed
    /// its older snapshot over the newer one.
    #[test]
    fn an_older_snapshot_never_replaces_a_newer_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ingress_first_seen.bin");
        let file = FirstSeenFile::new(path.clone());
        let mut c = IngressCaps::default();
        assert_eq!(c.announce(&PeerId::random(), "m", D, T0), Ok(()));
        let older = file.snapshot(&mut c, false).expect("changed");
        let late = PeerId::random();
        assert_eq!(c.announce(&late, "m", D, T0 + 1), Ok(()));
        let newer = file.snapshot(&mut c, true).expect("forced");
        assert_eq!(file.write(newer).unwrap(), true);
        assert_eq!(file.write(older).unwrap(), false, "dropped");
        let mut back = IngressCaps::default();
        assert_eq!(back.load_first_seen_file(&path, T0 + 2), Ok(2));
        assert!(back.first_seen.first(&late, T0 + 2).is_some(), "the newer snapshot stayed");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "no temporary file left");
    }

    #[test]
    fn a_network_has_a_gossip_rate() {
        let mut c = IngressCaps::default();
        for _ in 0..NETWORK_MSGS_BURST as usize {
            assert_eq!(c.network_message("198.51.100.7", T0), Ok(()));
        }
        assert_eq!(c.network_message("198.51.100.7", T0), Err(Refused::NetworkRate));
        assert_eq!(c.network_message("198.51.100.8", T0), Ok(()));
        assert_eq!(c.network_message("198.51.100.7", T0 + 100), Ok(()), "20 a second refill");
    }

    #[test]
    fn the_tables_stay_bounded() {
        let mut c = IngressCaps::default();
        for i in 0..(MAX_AUTHORS + 100) {
            assert_eq!(c.announce(&PeerId::random(), "m", D, T0 + i as u64), Ok(()));
        }
        assert!(c.authors() <= MAX_AUTHORS);
        let mut c = IngressCaps::default();
        for i in 0..(MAX_NETWORKS + 10) {
            let _ = c.network_message(&format!("net{i}"), T0 + i as u64);
        }
        assert!(c.networks.len() <= MAX_NETWORKS);
    }
}
