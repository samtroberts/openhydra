//! Private swarms v2 (2 Dec 2026): each swarm's model list, revocation list and key set, kept
//! current between its members.
//!
//! Every [`TICK`] the agent (provider and gateway alike) goes over the swarms in its folder:
//! - the owner's own credentials are issued or renewed ([`crate::swarms::ensure_own_credentials`]);
//! - a provider holding a Provide credential for a swarm puts its **advert** (the models it serves the
//!   swarm, signed, with that credential) on its home bootstrap, sealed with the swarm's key, every
//!   [`ADVERT_EVERY`];
//! - the newest revocation list and key set this node holds go up again every [`LISTS_EVERY`] (and at
//!   once when they change): any member keeps them available while the owner is offline (D3);
//! - the swarm's blobs come back from the bootstrap (or, when it has none, from the swarm's known
//!   providers); key sets and lists that verify and are newer are taken into the record (the provider's
//!   authorizer then refuses the revoked), and adverts that verify (Provide credential bound to the
//!   provider that signed, not revoked, fresh) fill the [`SwarmDirectory`] the gateway routes by.
//!
//! The directory is the consumer's "mutual check": a swarm model is sent only to a provider whose own
//! Provide credential for that swarm the gateway has checked.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use openhydra_network::handle::SwarmClient;
use openhydra_network::identity::Identity;
use openhydra_network::keyset::{KeyChain, RevocationList, MAX_PUBLISHED_SETS};
use openhydra_network::membership::{keypair_public_hex, Trust};
use openhydra_network::swarm_blob::{
    open_blob, pack, seal_blob, sign_advert, sign_epoch_notice, swarm_keys, unpack, verify_advert, verify_epoch_notice, EpochNotice, SwarmAdvert,
    ADVERT_MAX_AGE_MS, KIND_ADVERT, KIND_EPOCH, KIND_KEYSET, KIND_REVOCATIONS,
};
use openhydra_network::swarm_blob::{locator_keys, sign_locator, sign_locator_key, verify_locator, verify_locator_key, LocatorKeyNotice, OwnerLocator, KIND_LOCATOR, KIND_LOCATOR_KEY};
use openhydra_network::swarm_blob::{digest_pool, SwarmCatalogue, KIND_CATALOGUE};
use openhydra_network::swarm_blob::{sign_recovery, verify_recovery, RecoveryNotice, KIND_RECOVERY, RECOVERY_TAG_KINDS};
use openhydra_network::types::DiscoveredPeer;

use crate::swarms::{SwarmRecord, SwarmRole};

pub const TICK: Duration = Duration::from_secs(60);
pub const ADVERT_EVERY: Duration = Duration::from_millis(openhydra_network::swarm_blob::ADVERT_EVERY_MS);
pub const LISTS_EVERY: Duration = Duration::from_secs(3600);
/// How often a join under way asks the owner again.
pub const JOIN_EVERY: Duration = Duration::from_secs(10);
/// How often a member also asks one other member (the owner's node when known) for the swarm's
/// blobs, whatever the bootstrap answered (fix plan E, review F17: a bootstrap that withholds a list
/// while answering the rest would otherwise go unnoticed).
pub const MEMBER_ASK_EVERY: Duration = Duration::from_secs(300);
/// The `uploads` slot that times the member ask (not a blob kind).
const ASK_SLOT: u8 = 0;
/// The `uploads` slot that times a member's read of the owner's locators (not a blob kind).
const LOCATOR_READ_SLOT: u8 = 255;
/// How long an owner node's locator lasts (fix plan A: a day at most; re-sent every 10 minutes).
const LOCATOR_LIFE_MS: u64 = 2 * 3600 * 1000;
/// How often a member reads the owner's locators.
const LOCATOR_READ_EVERY: Duration = Duration::from_secs(600);

/// One provider's model in a swarm, from a verified advert.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwarmModel {
    pub swarm_public_key: String,
    pub swarm_label: String,
    pub provider_peer_id: String,
    /// The provider's member key (its Provide credential's).
    pub provider_key: String,
    pub model_id: String,
    /// When the advert stops counting (unix ms).
    pub until_ms: u64,
}

/// The models of every swarm this node is in, by who serves them: what the gateway routes a swarm
/// model to (only these providers, never the public network) and lists.
#[derive(Default)]
pub struct SwarmDirectory {
    by_swarm: RwLock<BTreeMap<String, Vec<SwarmModel>>>,
    /// Fix plan G: when each swarm's list was last read, and last refreshed on demand.
    fresh_at: RwLock<HashMap<String, Instant>>,
    refreshed_at: RwLock<HashMap<String, Instant>>,
    /// Fix plan G: reads one swarm now (waking an idle node, 2 s at most), set by the swarm loop.
    refresher: RwLock<Option<Refresher>>,
    /// Fix plan G (Sam, 2 Dec 2026): where the swarm records are, so each lookup checks the
    /// revocations held now (another process may have taken a list since the adverts were read),
    /// and the lists last seen by the loop, for when a record can't be read.
    records: RwLock<Option<PathBuf>>,
    revoked_seen: RwLock<HashMap<String, std::collections::BTreeSet<String>>>,
    /// Every model a swarm has listed since this process started, and which swarms: such a name
    /// stays pinned to its swarm while its providers are away (it fails rather than going to anyone
    /// announcing the name), as an expired private card does.
    seen: RwLock<BTreeMap<String, std::collections::BTreeSet<String>>>,
}

/// Reads one swarm now, for a request (fix plan G); whether it was read.
type Refresher = Arc<dyn Fn(&str) -> bool + Send + Sync>;

impl std::fmt::Debug for SwarmDirectory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwarmDirectory").field("by_swarm", &self.by_swarm).finish_non_exhaustive()
    }
}

/// Fix plan G (Sam, 2 Dec 2026): the swarms being read on demand now (since when, unix ms) and the
/// last such read: the state the app may show ("Reconnecting to your swarm…"), from this process's
/// status, never in an API response.
static RECONNECTING: RwLock<BTreeMap<String, u64>> = RwLock::new(BTreeMap::new());
static LAST_RECONNECT: RwLock<Option<Reconnect>> = RwLock::new(None);

/// One on-demand read of a swarm (fix plan G), as the status reports it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Reconnect {
    pub swarm_public_key: String,
    pub started_at_ms: u64,
    pub ended_at_ms: u64,
    /// Whether the swarm was read in time.
    pub ok: bool,
}

/// The on-demand reads under way and the last one done, for the status endpoint.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ReconnectState {
    pub reconnecting: Vec<String>,
    pub last: Option<Reconnect>,
}

pub fn reconnect_state() -> ReconnectState {
    ReconnectState {
        reconnecting: RECONNECTING.read().unwrap_or_else(|e| e.into_inner()).keys().cloned().collect(),
        last: LAST_RECONNECT.read().unwrap_or_else(|e| e.into_inner()).clone(),
    }
}

/// Fix plan G: a swarm's list older than this is read again when one of its models is asked for
/// (an idle gateway reads at each catalogue pull, every 2 to 5 minutes).
pub const STALE_AFTER: Duration = Duration::from_secs(300);
/// And not more often than this, whether it worked or not.
const REFRESH_AT_MOST_EVERY: Duration = Duration::from_secs(30);
/// How long a request waits for that read.
pub const REFRESH_WAIT: Duration = Duration::from_secs(2);

impl SwarmDirectory {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The swarm loop's way to read one swarm now ([`Self::refresh_if_stale`]).
    pub fn set_refresher(&self, f: Refresher) {
        *self.refresher.write().unwrap_or_else(|e| e.into_inner()) = Some(f);
    }

    /// Fix plan G: a request for a model of `swarms`: each whose list is older than [`STALE_AFTER`]
    /// is read again now, once (not again within [`REFRESH_AT_MOST_EVERY`]), the request waiting
    /// [`REFRESH_WAIT`] at most. Whether any was.
    pub fn refresh_if_stale(&self, swarms: &[String]) -> bool {
        let Some(f) = self.refresher.read().unwrap_or_else(|e| e.into_inner()).clone() else { return false };
        let now = Instant::now();
        let mut any = false;
        for s in swarms {
            let fresh = self.fresh_at.read().unwrap_or_else(|e| e.into_inner()).get(s).is_some_and(|t| now.saturating_duration_since(*t) < STALE_AFTER);
            let tried = self.refreshed_at.read().unwrap_or_else(|e| e.into_inner()).get(s).is_some_and(|t| now.saturating_duration_since(*t) < REFRESH_AT_MOST_EVERY);
            if fresh || tried {
                continue;
            }
            self.refreshed_at.write().unwrap_or_else(|e| e.into_inner()).insert(s.clone(), now);
            tracing::info!(swarm = %s, "reconnecting to your swarm: its list is stale");
            let started = crate::swarms::now_unix_ms();
            RECONNECTING.write().unwrap_or_else(|e| e.into_inner()).insert(s.clone(), started);
            let ok = f(s);
            RECONNECTING.write().unwrap_or_else(|e| e.into_inner()).remove(s);
            *LAST_RECONNECT.write().unwrap_or_else(|e| e.into_inner()) =
                Some(Reconnect { swarm_public_key: s.clone(), started_at_ms: started, ended_at_ms: crate::swarms::now_unix_ms(), ok });
            any = true;
        }
        any
    }

    /// Whether `swarm`'s list has been read since this process started.
    pub fn ever_read(&self, swarm_public_key: &str) -> bool {
        self.fresh_at.read().unwrap_or_else(|e| e.into_inner()).contains_key(swarm_public_key)
    }

    pub fn set_swarm(&self, swarm_public_key: &str, models: Vec<SwarmModel>) {
        self.fresh_at.write().unwrap_or_else(|e| e.into_inner()).insert(swarm_public_key.to_string(), Instant::now());
        {
            let mut seen = self.seen.write().unwrap_or_else(|e| e.into_inner());
            for m in &models {
                seen.entry(m.model_id.clone()).or_default().insert(swarm_public_key.to_string());
            }
        }
        self.by_swarm.write().unwrap_or_else(|e| e.into_inner()).insert(swarm_public_key.to_string(), models);
    }

    /// What `swarm` lists now, less the providers in `revoked` and adverts aged out: kept while a
    /// member is behind on the secret, when it takes no new adverts (fix plan B).
    fn held(&self, swarm_public_key: &str, revoked: &BTreeSet<String>, now_ms: u64) -> Vec<SwarmModel> {
        self.by_swarm
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(swarm_public_key)
            .map(|ms| ms.iter().filter(|m| now_ms < m.until_ms && !revoked.contains(&m.provider_key)).cloned().collect())
            .unwrap_or_default()
    }

    /// The models pinned to `swarm` as its record keeps them (across restarts): exactly these.
    pub fn set_pins<'a>(&self, swarm_public_key: &str, models: impl IntoIterator<Item = &'a String>) {
        let mut seen = self.seen.write().unwrap_or_else(|e| e.into_inner());
        for swarms in seen.values_mut() {
            swarms.remove(swarm_public_key);
        }
        for m in models {
            seen.entry(m.clone()).or_default().insert(swarm_public_key.to_string());
        }
        seen.retain(|_, s| !s.is_empty());
    }

    /// Keep only these swarms (the node left the others): their models are no longer pinned either.
    pub fn retain_swarms(&self, keep: &HashSet<String>) {
        self.by_swarm.write().unwrap_or_else(|e| e.into_inner()).retain(|k, _| keep.contains(k));
        let mut seen = self.seen.write().unwrap_or_else(|e| e.into_inner());
        for swarms in seen.values_mut() {
            swarms.retain(|s| keep.contains(s));
        }
        seen.retain(|_, swarms| !swarms.is_empty());
    }

    /// The swarms that have listed `model_id` (now or earlier in this run): it is pinned to them.
    pub fn pinned_swarms(&self, model_id: &str) -> Vec<String> {
        self.seen.read().unwrap_or_else(|e| e.into_inner()).get(model_id).map(|s| s.iter().cloned().collect()).unwrap_or_default()
    }

    /// The swarm records this directory checks revocations against at each lookup.
    pub fn set_records_dir(&self, dir: PathBuf) {
        *self.records.write().unwrap_or_else(|e| e.into_inner()) = Some(dir);
    }

    /// The members `swarm` has revoked, as held now: from its record, else as last seen.
    fn revoked_now(&self, swarm: &str) -> std::collections::BTreeSet<String> {
        let dir = self.records.read().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(rec) = dir.and_then(|d| crate::swarms::read_swarm(&d, swarm).ok().flatten()) {
            return rec.all_revoked();
        }
        self.revoked_seen.read().unwrap_or_else(|e| e.into_inner()).get(swarm).cloned().unwrap_or_default()
    }

    /// The models listed now: adverts not expired, from providers not revoked as of now (fix plan
    /// G: an advert read before its provider was revoked is refused at once, not when it expires).
    fn live(&self, now_ms: u64) -> Vec<SwarmModel> {
        let by = self.by_swarm.read().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for (swarm, models) in by.iter() {
            let revoked = self.revoked_now(swarm);
            out.extend(models.iter().filter(|m| now_ms < m.until_ms && !revoked.contains(&m.provider_key.to_ascii_lowercase())).cloned());
        }
        out
    }

    /// The swarm providers of `model_id` now, as routing records (dialled by peer id, carrying the
    /// swarm so the gateway presents the matching credential).
    pub fn providers_for(&self, model_id: &str, now_ms: u64) -> Vec<DiscoveredPeer> {
        self.live(now_ms)
            .into_iter()
            .filter(|m| m.model_id == model_id)
            .map(|m| DiscoveredPeer {
                libp2p_peer_id: m.provider_peer_id.clone(),
                model_id: m.model_id.clone(),
                swarm_public_key: m.swarm_public_key.clone(),
                ..Default::default()
            })
            .collect()
    }

    /// The swarms that list `model_id` now.
    pub fn swarms_for(&self, model_id: &str, now_ms: u64) -> Vec<String> {
        let mut v: Vec<String> = self.live(now_ms).into_iter().filter(|m| m.model_id == model_id).map(|m| m.swarm_public_key).collect();
        v.sort();
        v.dedup();
        v
    }

    /// Every swarm model now (for `/models` and the app's list).
    pub fn models(&self, now_ms: u64) -> Vec<SwarmModel> {
        self.live(now_ms)
    }

    /// The swarm's providers' peer ids (the peers a fenced gateway lets in, and whom to ask for the
    /// swarm's blobs when no bootstrap has them).
    pub fn provider_peer_ids(&self, swarm_public_key: Option<&str>, now_ms: u64) -> HashSet<String> {
        self.live(now_ms)
            .into_iter()
            .filter(|m| swarm_public_key.is_none_or(|s| m.swarm_public_key == s))
            .map(|m| m.provider_peer_id)
            .collect()
    }
}

/// What this process does in its swarms.
pub struct SyncRole {
    /// The gateway's identity (the key its Consume credential binds).
    pub consumer: Option<Identity>,
    /// The provider's identity and the models it serves each swarm.
    pub provider: Option<(Identity, Arc<dyn Fn(&str, bool) -> Vec<String> + Send + Sync>)>,
}

#[derive(Default)]
struct Uploads {
    /// (swarm, kind) → when last put, and what (a list's version or the advert's models).
    last: HashMap<(String, u8), (Instant, String)>,
    /// Fix plan G: the tags the network reads at each catalogue pull for this (idle) gateway.
    watching: Vec<String>,
}

impl Uploads {
    fn due(&self, swarm: &str, kind: u8, what: &str, every: Duration, now: Instant) -> bool {
        match self.last.get(&(swarm.to_string(), kind)) {
            None => true,
            Some((at, w)) => w != what || now.saturating_duration_since(*at) >= every,
        }
    }
    fn done(&mut self, swarm: &str, kind: u8, what: String, now: Instant) {
        self.last.insert((swarm.to_string(), kind), (now, what));
    }
}

/// When each swarm's owner may be asked again after answering Busy (fix plan B, 2 Dec 2026): its
/// `retry_after_s`, kept within 5 s to 5 min, plus up to a quarter more at random, so the members a
/// busy owner turned away don't all come back at the same moment. Only owner nodes answer
/// enrollment (a join or renewal goes to the owner's node and nowhere else), so only they set it.
#[derive(Default)]
struct EnrollBackoff {
    until: HashMap<String, Instant>,
    /// Dials in a row that didn't reach the owner, by swarm.
    misses: HashMap<String, u32>,
    /// The newest "Try now" seen from the app, by swarm (unix ms).
    retry_now_seen: HashMap<String, u64>,
}

/// The shortest and longest wait a Busy answer sets.
const BUSY_MIN_S: u32 = 5;
const BUSY_MAX_S: u32 = 300;
/// While the owner can't be reached (fix plan G): 10 s, doubling to 30 minutes, with jitter.
const UNREACHABLE_FIRST: Duration = Duration::from_secs(10);
const UNREACHABLE_MAX: Duration = Duration::from_secs(30 * 60);
/// Once the owner has the request ("pending"): every 15 s.
const PENDING_EVERY: Duration = Duration::from_secs(15);

impl EnrollBackoff {
    /// The wait for a Busy answer saying `retry_after_s` (none: the shortest), `jitter` in [0, 1).
    fn wait_for(retry_after_s: Option<u32>, jitter: f64) -> Duration {
        let base = retry_after_s.unwrap_or(BUSY_MIN_S).clamp(BUSY_MIN_S, BUSY_MAX_S) as f64;
        Duration::from_secs_f64(base * (1.0 + 0.25 * jitter.clamp(0.0, 1.0)))
    }
    fn busy(&mut self, swarm: &str, retry_after_s: Option<u32>, now: Instant) {
        let wait = Self::wait_for(retry_after_s, rand::random::<f64>());
        self.until.insert(swarm.to_string(), now + wait);
    }
    /// The wait after the `misses`-th dial in a row that didn't reach the owner, `jitter` in [0, 1):
    /// 10 s doubling to 30 minutes, plus up to a quarter more.
    fn unreachable_wait(misses: u32, jitter: f64) -> Duration {
        let base = UNREACHABLE_FIRST.saturating_mul(1u32 << misses.saturating_sub(1).min(16)).min(UNREACHABLE_MAX);
        base.mul_f64(1.0 + 0.25 * jitter.clamp(0.0, 1.0))
    }
    fn unreachable(&mut self, swarm: &str, now: Instant) {
        let n = self.misses.entry(swarm.to_string()).or_insert(0);
        *n = n.saturating_add(1);
        let wait = Self::unreachable_wait(*n, rand::random::<f64>());
        self.until.insert(swarm.to_string(), now + wait);
    }
    /// The owner answered: no more waiting for it.
    fn reached(&mut self, swarm: &str) {
        self.misses.remove(swarm);
    }
    /// The owner has the request: ask again in 15 s.
    fn pending(&mut self, swarm: &str, now: Instant) {
        self.reached(swarm);
        self.until.insert(swarm.to_string(), now + PENDING_EVERY);
    }
    /// The app asked to try now (its swarm page opened, or "Try now"): a newer request than the last
    /// seen clears the wait.
    fn try_now(&mut self, swarm: &str, asked_at: u64) {
        if asked_at != 0 && self.retry_now_seen.get(swarm).is_none_or(|seen| asked_at > *seen) {
            self.retry_now_seen.insert(swarm.to_string(), asked_at);
            self.until.remove(swarm);
            self.misses.remove(swarm);
        }
    }

    /// Whether the owner may be asked now (and forgets a wait that has passed).
    fn ready(&mut self, swarm: &str, now: Instant) -> bool {
        match self.until.get(swarm) {
            Some(t) if now < *t => false,
            Some(_) => {
                self.until.remove(swarm);
                true
            }
            None => true,
        }
    }
}

/// One leader per machine for the swarms folder (fix plan G, O4): the process that joins, renews and
/// uploads the swarm's lists. An OS lock on `.swarms-leader.lock` (`File::try_lock`, Rust 1.89), a
/// file never deleted: the OS lets it go when the process ends, however it ends. The gateway takes it when it is free; a provider (or
/// another process) holds it only while no gateway wants it, and lets it go within a pass (seconds)
/// of a gateway asking (`.swarms-leader.want`, which the gateway keeps fresh while it waits). Every
/// process still fetches the lists itself, so revocations bite wherever it runs.
pub struct Leadership {
    dir: PathBuf,
    gateway: bool,
    held: Option<std::fs::File>,
}

/// A gateway's request to lead counts this long after it last said so.
const LEADER_WANT_FRESH_MS: u64 = 120_000;

impl Leadership {
    pub fn new(dir: PathBuf, gateway: bool) -> Self {
        Self { dir, gateway, held: None }
    }

    /// Whether this process leads now (taking or handing over the lock as above).
    pub fn tick(&mut self, now_ms: u64) -> bool {
        let want = self.dir.join(".swarms-leader.want");
        if self.gateway {
            if self.held.is_none() {
                self.held = try_lock_leader(&self.dir);
                // Waiting: say so (fresh each pass). Leading: the request is done, so a provider
                // takes over at once if this gateway goes.
                let _ = std::fs::write(&want, if self.held.is_none() { now_ms.to_string() } else { "0".into() });
            }
        } else {
            let wanted = std::fs::read_to_string(&want).ok().and_then(|s| s.trim().parse::<u64>().ok()).is_some_and(|at| now_ms.saturating_sub(at) < LEADER_WANT_FRESH_MS);
            if wanted {
                if self.held.take().is_some() {
                    tracing::info!("handing swarm leadership to the gateway");
                }
            } else if self.held.is_none() {
                self.held = try_lock_leader(&self.dir);
            }
        }
        self.held.is_some()
    }
}

/// The leader lock, if no other process holds it: the standard library's OS file lock (`flock` on
/// Unix, `LockFileEx` on Windows), which the OS lets go when the process ends.
fn try_lock_leader(dir: &std::path::Path) -> Option<std::fs::File> {
    let _ = std::fs::create_dir_all(dir);
    let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(dir.join(".swarms-leader.lock")).ok()?;
    f.try_lock().ok().map(|()| f)
}

/// Start the loop on its own thread.
pub fn spawn(dir: PathBuf, net: SwarmClient, directory: Arc<SwarmDirectory>, role: SyncRole) -> std::thread::JoinHandle<()> {
    spawn_every(dir, net, directory, role, TICK)
}

/// [`spawn`] with a pass every `tick` (tests run it faster).
pub fn spawn_every(dir: PathBuf, net: SwarmClient, directory: Arc<SwarmDirectory>, role: SyncRole, tick_every: Duration) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("swarm-sync".into())
        .spawn(move || {
            let mut uploads = Uploads::default();
            let mut backoff = EnrollBackoff::default();
            // A gateway is the process with no provider identity.
            let mut leadership = Leadership::new(dir.clone(), role.provider.is_none());
            // Fix plan A: reachable while this node owns an active swarm (checked every pass).
            let mut reach: Option<usize> = None;
            directory.set_records_dir(dir.clone());
            // Fix plan G: a request for a swarm model whose list is stale reads it now.
            {
                let (dir, net, weak) = (dir.clone(), net.clone(), Arc::downgrade(&directory));
                directory.set_refresher(Arc::new(move |swarm: &str| match weak.upgrade() {
                    Some(d) => refresh_one(&dir, &net, &d, swarm, crate::swarms::now_unix_ms()),
                    None => false,
                }));
            }
            // The pins as the records keep them, before anything is fetched (review 2 Dec: after a
            // restart a swarm model wasn't pinned until its providers were seen again).
            for rec in crate::swarms::read_all_swarms(&dir) {
                directory.set_pins(&rec.swarm_public_key, rec.pinned.keys());
            }
            // A first pass soon after start (the node's bootstrap connection comes up first).
            std::thread::sleep(Duration::from_secs(5));
            let mut last_full: Option<Instant> = None;
            loop {
                let now = Instant::now();
                let leader = leadership.tick(crate::swarms::now_unix_ms());
                let want = usize::from(crate::swarms::owns_active_swarm(&dir, crate::swarms::now_unix_ms()));
                if reach != Some(want) && net.set_swarm_reach(want).is_ok() {
                    reach = Some(want);
                }
                if last_full.is_none_or(|t| now.saturating_duration_since(t) >= tick_every) {
                    // The member ask every 5 minutes, or every 5 passes when they come faster (tests).
                    let ask_every = MEMBER_ASK_EVERY.min(tick_every * 5);
                    tick(&dir, &net, &directory, &role, &mut uploads, crate::swarms::now_unix_ms(), now, ask_every, leader);
                    last_full = Some(now);
                }
                // Fix plan A: each owner node says where it is, every pass of this loop (seconds),
                // so a start, a wake or a new relay circuit is published at once, not at the next
                // full pass; unchanged, every 10 minutes.
                publish_locators(&dir, &net, &role, &mut uploads, crate::swarms::now_unix_ms(), Instant::now());
                // Joins and renewals, by the leader: every JOIN_EVERY while one is under way.
                if leader {
                    online_enrollment(&dir, &net, &role, crate::swarms::now_unix_ms(), &mut backoff, Instant::now());
                }
                std::thread::sleep(JOIN_EVERY.min(tick_every));
            }
        })
        .expect("spawn the swarm-sync thread")
}

fn tick(
    dir: &std::path::Path,
    net: &SwarmClient,
    directory: &SwarmDirectory,
    role: &SyncRole,
    uploads: &mut Uploads,
    now_ms: u64,
    now: Instant,
    ask_every: Duration,
    leader: bool,
) {
    crate::swarms::ensure_own_credentials(dir, role.consumer.as_ref(), role.provider.as_ref().map(|(i, _)| i), now_ms);
    // Fix plan G: an idle consumer gateway (no provider, no active swarm of its own) touches the
    // network lightly: its swarms are read at each catalogue pull (never waking the node); no member
    // ask, no re-uploads; a request for a swarm model reads its swarm on demand.
    let light = light_touch(role, dir, now_ms);
    let records = crate::swarms::read_all_swarms(dir);
    let watch: Vec<String> = if light { watch_tags(&records) } else { Vec::new() };
    if watch != uploads.watching && net.watch(watch.clone()).is_ok() {
        uploads.watching = watch;
    }
    let watched = if light { net.watched().ok().flatten() } else { None };
    let mut present = HashSet::new();
    for rec in records {
        // Fix plan A: where the owner's nodes are now: for a member on an old secret, and for one
        // still joining (no secret yet) too. Every 10 minutes (faster when the loop is).
        if !light && rec.role == SwarmRole::Member && uploads.due(&rec.swarm_public_key, LOCATOR_READ_SLOT, "", LOCATOR_READ_EVERY.min(ask_every * 2), now) {
            read_locators(dir, net, &rec, now_ms);
            uploads.done(&rec.swarm_public_key, LOCATOR_READ_SLOT, String::new(), now);
        }
        // Fix plan I (D5): restored from a backup and not caught up: read the swarm's newest
        // versions from every source; publish and sign nothing meanwhile.
        if rec.role == SwarmRole::Owner && rec.restore_pending {
            present.insert(rec.swarm_public_key.clone());
            restore_sync(dir, net, &rec, now_ms);
            continue;
        }
        let Some(keys) = rec.swarm_keys() else { continue };
        present.insert(rec.swarm_public_key.clone());
        let swarm = rec.swarm_public_key.clone();
        if light {
            // A swarm never read yet (just joined, or just started): read it now if the node is
            // awake, otherwise at the next pull (a lookup tried asleep fails, and puts the bootstrap
            // in back-off). A request for its models can't read it on demand until they are known.
            let rkeys = member_recovery_keys(&rec);
            if !directory.ever_read(&swarm) && net.idle() == Ok(false) {
                if let Ok(blobs) = net.get_from_bootstraps(read_tags(&keys, rkeys.as_ref()), Vec::new()) {
                    let (blobs, recovered) = split_recovery(blobs, rkeys.as_ref());
                    let rec = apply_recovery(dir, rec, rkeys.as_ref(), &recovered, now_ms);
                    apply_answer(dir, rec, &keys, &blobs, directory, now_ms);
                    continue;
                }
            }
            // Only what the last pull brought (nothing new: the directory stays as it is).
            if let Some((_, blobs)) = watched.as_ref() {
                let mine: Vec<_> = blobs.iter().filter(|b| b.tag == keys.tag).cloned().collect();
                // Fix plan I (D5): a restored owner, heard under the recovery tag while asleep too.
                let recovered: Vec<_> = rkeys.as_ref().map(|r| blobs.iter().filter(|b| b.tag == r.tag).cloned().collect()).unwrap_or_default();
                let rec = apply_recovery(dir, rec, rkeys.as_ref(), &recovered, now_ms);
                if rec.role == SwarmRole::Member {
                    if let Some(lk) = rec.locator_key.as_deref().and_then(|k| hex::decode(k).ok()).and_then(|b| <[u8; 32]>::try_from(b).ok()) {
                        let lkeys = locator_keys(&lk, &swarm);
                        let located: Vec<_> = blobs.iter().filter(|b| b.tag == lkeys.tag).cloned().collect();
                        for (peer, seen) in locators_in(&rec, &lkeys, &located, now_ms) {
                            crate::swarms::note_owner_node(dir, &swarm, &peer, seen, now_ms);
                        }
                    }
                }
                apply_answer(dir, rec, &keys, &mine, directory, now_ms);
            }
            continue;
        }
        let me = |kind: u8, plain: Vec<u8>| -> Option<openhydra_network::swarm_blob::SealedBlob> {
            let peer = role
                .provider
                .as_ref()
                .map(|(i, _)| i.libp2p_peer_id)
                .or_else(|| role.consumer.as_ref().map(|i| i.libp2p_peer_id))?;
            match seal_blob(&keys, kind, &peer, now_ms, &plain) {
                Ok(b) => Some(b),
                Err(e) => {
                    tracing::warn!(swarm = %rec.swarm_public_key, kind, %e, "swarm blob too large to send");
                    None
                }
            }
        };
        // Fix plan D: the owner's own bound models join the swarm's catalogue on their own.
        if rec.role == SwarmRole::Owner {
            if let Some((_, models_of)) = role.provider.as_ref() {
                let missing: Vec<openhydra_network::swarm_blob::CatalogueEntry> = models_of(&swarm, true)
                    .into_iter()
                    .filter(|m| rec.catalogue.as_ref().is_none_or(|c| c.entry(m).is_none()))
                    .map(|name| openhydra_network::swarm_blob::CatalogueEntry { name, canonical_id: String::new(), digest: String::new() })
                    .collect();
                if !missing.is_empty() {
                    if let Err(e) = crate::swarms::catalogue_change(dir, &swarm, missing, &[], now_ms) {
                        tracing::warn!(%swarm, %e, "swarm catalogue not updated");
                    }
                }
            }
        }
        // Our advert, when we serve this swarm something.
        if let Some((id, models_of)) = role.provider.as_ref() {
            let our_pk = keypair_public_hex(&id.keypair).ok();
            let cred = rec
                .provide_capable_credential()
                .filter(|c| our_pk.as_deref().is_some_and(|pk| c.member_public_key.eq_ignore_ascii_case(pk)) && now_ms < c.expires_at)
                .cloned();
            if let Some(cred) = cred {
                let models = models_of(&swarm, rec.role == SwarmRole::Owner);
                let what = models.join("\n");
                if !models.is_empty() && uploads.due(&swarm, KIND_ADVERT, &what, ADVERT_EVERY, now) {
                    match sign_advert(&swarm, models, cred, now_ms, &id.keypair)
                        .ok()
                        .and_then(|a| serde_json::to_vec(&a).ok())
                        .and_then(|plain| me(KIND_ADVERT, plain))
                        .map(|blob| net.put(blob))
                    {
                        Some(Ok(v)) if v == "ok" => uploads.done(&swarm, KIND_ADVERT, what, now),
                        other => tracing::debug!(%swarm, ?other, "swarm advert not put"),
                    }
                }
            }
        }
        // Owner: a batched move of the secret now due (F4); the rest waits for the next pass.
        if rec.role == SwarmRole::Owner && rec.rotate_due_at > 0 && now_ms >= rec.rotate_due_at {
            if let Ok(true) = crate::swarms::rotate_if_due(dir, &swarm, now_ms) {
                continue;
            }
        }
        // Owner: the lists and key sets under the current tag and under every earlier secret kept (a
        // member not yet renewed reads only its old tag), and a notice under each earlier one that
        // the secret moved; hourly, and at once when they change (fix plan B). Only the owner's
        // nodes upload under old tags: members there read the owner's uploads only.
        if rec.role == SwarmRole::Owner && leader {
            if let (Some(group), Some(me_id)) = (crate::swarms::current_root_secret(&rec), uploader(role)) {
                let peer = me_id.libp2p_peer_id;
                if let Some(problem) = put_lists(net, &keys, me_id, &rec, now_ms, uploads, &swarm, now) {
                    crate::swarms::note_publish_problem(dir, &swarm, problem.as_deref());
                }
                // Fix plan A: the locator key, for members (sealed with the swarm secret).
                if let Some(lk) = rec.locator_key.clone() {
                    if uploads.due(&swarm, KIND_LOCATOR_KEY, &lk, LISTS_EVERY, now) {
                        let notice = LocatorKeyNotice { swarm_public_key: swarm.clone(), locator_key: lk.clone(), issued_at_ms: now_ms, signer_key: String::new(), signature: String::new() };
                        let sent = sign_locator_key(notice, group)
                            .ok()
                            .and_then(|n| serde_json::to_vec(&n).ok())
                            .and_then(|p| seal_blob(&keys, KIND_LOCATOR_KEY, &peer, now_ms, &p).ok())
                            .map(|b| net.put(b));
                        if matches!(sent, Some(Ok(ref v)) if v == "ok") {
                            uploads.done(&swarm, KIND_LOCATOR_KEY, lk, now);
                        }
                    }
                }
                // Fix plan I (D5, Sam 3 Dec): the recovery secret, for members (sealed with the swarm
                // secret); and under its tag, the root-signed control blobs only (never adverts or
                // the catalogue), so members on a secret made after a backup hear a restored owner.
                if let Some(rs) = crate::swarms::ensure_recovery_secret(dir, &swarm) {
                    let hexed = hex::encode(rs);
                    if uploads.due(&swarm, KIND_RECOVERY, &hexed, LISTS_EVERY, now) {
                        let notice = RecoveryNotice { swarm_public_key: swarm.clone(), recovery_secret: hexed.clone(), issued_at_ms: now_ms, signer_key: String::new(), signature: String::new() };
                        let sent = sign_recovery(notice, group)
                            .ok()
                            .and_then(|n| serde_json::to_vec(&n).ok())
                            .and_then(|p| seal_blob(&keys, KIND_RECOVERY, &peer, now_ms, &p).ok())
                            .map(|b| net.put(b));
                        if matches!(sent, Some(Ok(ref v)) if v == "ok") {
                            uploads.done(&swarm, KIND_RECOVERY, hexed, now);
                        }
                    }
                    publish_recovery(net, &openhydra_network::swarm_blob::recovery_keys(&rs, &swarm), me_id, &rec, group, now_ms, uploads, now);
                }
                for (old, old_epoch) in &rec.prev_secrets {
                    let Some(bytes) = hex::decode(old).ok().and_then(|b| <[u8; 32]>::try_from(b).ok()) else { continue };
                    let old_keys = swarm_keys(&bytes, *old_epoch, &swarm);
                    let scope = format!("{swarm}/{old_epoch}");
                    let _ = put_lists(net, &old_keys, me_id, &rec, now_ms, uploads, &scope, now);
                    let what = format!("{}->{}", old_epoch, rec.secret_epoch);
                    if !uploads.due(&scope, KIND_EPOCH, &what, LISTS_EVERY, now) {
                        continue;
                    }
                    let notice = EpochNotice {
                        swarm_public_key: swarm.clone(),
                        epoch: rec.secret_epoch,
                        issued_at_ms: now_ms,
                        owner_peer_id: peer.to_string(),
                        signer_key: String::new(),
                        signature: String::new(),
                    };
                    let sent = sign_epoch_notice(notice, group)
                        .ok()
                        .and_then(|n| serde_json::to_vec(&n).ok())
                        .and_then(|p| seal_blob(&old_keys, KIND_EPOCH, &peer, now_ms, &p).ok())
                        .map(|b| net.put(b));
                    if matches!(sent, Some(Ok(ref v)) if v == "ok") {
                        uploads.done(&scope, KIND_EPOCH, what, now);
                    }
                }
            }
        }
        // The swarm's blobs, from a bootstrap; when none answered or it had none, from the providers
        // we know (members hold what they read, and answer each other).
        let fallback: Vec<String> = directory.provider_peer_ids(Some(&swarm), now_ms).into_iter().collect();
        // Fix plan I (D5): a member reads the recovery tag in the same requests (no more of them).
        let rkeys = member_recovery_keys(&rec);
        let tags = read_tags(&keys, rkeys.as_ref());
        let from_bootstrap = net.get_from_bootstraps(tags.clone(), Vec::new());
        let blobs = match from_bootstrap {
            Ok(b) if b.iter().any(|x| x.tag == keys.tag) || fallback.is_empty() => b,
            first => match net.get_from_peers(tags.clone(), Vec::new(), fallback) {
                Ok(b) => b,
                Err(e) => match first {
                    Ok(b) => b,
                    Err(_) => {
                        tracing::debug!(%swarm, %e, "swarm blobs not read");
                        continue;
                    }
                },
            },
        };
        // Every few minutes, one other member too (the owner's node when known), whatever the
        // bootstrap said: a list a bootstrap withholds reaches us this way.
        let mut blobs = blobs;
        if uploads.due(&swarm, ASK_SLOT, "", ask_every, now) {
            let me = uploader(role).map(|i| i.libp2p_peer_id.to_string()).unwrap_or_default();
            let mut peers: Vec<String> = directory.provider_peer_ids(Some(&swarm), now_ms).into_iter().filter(|p| *p != me).collect();
            peers.sort();
            let pick = if !rec.owner_peer_id.is_empty() && rec.owner_peer_id != me {
                Some(rec.owner_peer_id.clone())
            } else if !peers.is_empty() {
                Some(peers[(now_ms / 1000) as usize % peers.len()].clone())
            } else {
                None
            };
            if let Some(p) = pick {
                if let Ok(more) = net.get_from_peers(tags.clone(), Vec::new(), vec![p]) {
                    blobs.extend(more);
                }
            }
            uploads.done(&swarm, ASK_SLOT, String::new(), now);
        }
        // Behind on the secret (the owner says it moved): our tag is an old one, which revoked
        // members can still write. Only root-signed blobs count there (key sets, lists, notices: each
        // checked against the root wherever it came from, so nobody is filtered by peer id, and an
        // owner on a new node still gets through); adverts there are ignored (below). The owner's
        // node's uploads are also read on their own, so others' can't crowd them out of the answer.
        if rec.role == SwarmRole::Member && rec.rekey_to > rec.secret_epoch && !rec.owner_peer_id.is_empty() {
            if let Ok(more) = net.get_from_bootstraps(vec![keys.tag.clone()], vec![rec.owner_peer_id.clone()]) {
                blobs.extend(more);
            }
        }
        let (blobs, recovered) = split_recovery(blobs, rkeys.as_ref());
        let rec = apply_recovery(dir, rec, rkeys.as_ref(), &recovered, now_ms);
        let (seen_list, seen_keyset) = list_versions_in(&keys, &blobs);
        let rec = apply_answer(dir, rec, &keys, &blobs, directory, now_ms);
        if leader && member_reuploads(&rec, seen_list, seen_keyset) {
            if let Some(me_id) = uploader(role) {
                let _ = put_lists(net, &keys, me_id, &rec, now_ms, uploads, &swarm, now);
            }
        }
    }
    directory.retain_swarms(&present);
}

/// Fix plan I (D5): a member's recovery tag and seal, once it has the secret (an owner publishes
/// there; it doesn't read it).
fn member_recovery_keys(rec: &SwarmRecord) -> Option<openhydra_network::swarm_blob::SwarmKeys> {
    (rec.role == SwarmRole::Member).then(|| rec.recovery_keys()).flatten()
}

/// The tags one read asks for: the swarm's, and the recovery tag when there is one.
fn read_tags(keys: &openhydra_network::swarm_blob::SwarmKeys, rkeys: Option<&openhydra_network::swarm_blob::SwarmKeys>) -> Vec<String> {
    let mut tags = vec![keys.tag.clone()];
    if let Some(r) = rkeys {
        tags.push(r.tag.clone());
    }
    tags
}

/// An answer split into the swarm tag's blobs and the recovery tag's.
fn split_recovery(
    blobs: Vec<openhydra_network::swarm_blob::SealedBlob>,
    rkeys: Option<&openhydra_network::swarm_blob::SwarmKeys>,
) -> (Vec<openhydra_network::swarm_blob::SealedBlob>, Vec<openhydra_network::swarm_blob::SealedBlob>) {
    match rkeys {
        Some(r) => blobs.into_iter().partition(|b| b.tag != r.tag),
        None => (blobs, Vec::new()),
    }
}

/// Fix plan I (D5, Sam 3 Dec): what a member read under the recovery tag: only the root-signed
/// control blobs ([`RECOVERY_TAG_KINDS`]: key sets, lists, epoch notices, locator-key notices), each
/// checked against the root as anywhere else. Adverts and catalogues there are dropped unread.
fn apply_recovery(
    dir: &std::path::Path,
    rec: SwarmRecord,
    rkeys: Option<&openhydra_network::swarm_blob::SwarmKeys>,
    blobs: &[openhydra_network::swarm_blob::SealedBlob],
    _now_ms: u64,
) -> SwarmRecord {
    let Some(r) = rkeys else { return rec };
    let control: Vec<_> = blobs.iter().filter(|b| b.tag == r.tag && RECOVERY_TAG_KINDS.contains(&b.kind)).cloned().collect();
    if control.is_empty() || rec.role != SwarmRole::Member {
        return rec;
    }
    let rec = absorb(dir, rec, r, &control);
    match epoch_notice_of(&rec, r, &control) {
        Some(n) => {
            crate::swarms::note_swarm_state(dir, &rec.swarm_public_key, &[], Some(n));
            crate::swarms::read_swarm(dir, &rec.swarm_public_key).ok().flatten().unwrap_or(rec)
        }
        None => rec,
    }
}

/// Fix plan I (D5, Sam 3 Dec): the owner's control blobs under the recovery tag: its lists and key
/// sets (not the catalogue), a notice of the current secret epoch, and, after a lost-machine
/// restore until every credential issued before it has lapsed, the locator key.
#[allow(clippy::too_many_arguments)]
fn publish_recovery(
    net: &SwarmClient,
    rkeys: &openhydra_network::swarm_blob::SwarmKeys,
    me: &Identity,
    rec: &SwarmRecord,
    root_secret: &str,
    now_ms: u64,
    uploads: &mut Uploads,
    now: Instant,
) {
    let swarm = rec.swarm_public_key.clone();
    let scope = format!("{swarm}/recovery");
    let peer = me.libp2p_peer_id;
    let mut bare = rec.clone();
    bare.catalogue = None;
    let _ = put_lists(net, rkeys, me, &bare, now_ms, uploads, &scope, now);
    let what = rec.secret_epoch.to_string();
    if uploads.due(&scope, KIND_EPOCH, &what, LISTS_EVERY, now) {
        let notice = EpochNotice { swarm_public_key: swarm.clone(), epoch: rec.secret_epoch, issued_at_ms: now_ms, owner_peer_id: peer.to_string(), signer_key: String::new(), signature: String::new() };
        let sent = sign_epoch_notice(notice, root_secret)
            .ok()
            .and_then(|n| serde_json::to_vec(&n).ok())
            .and_then(|p| seal_blob(rkeys, KIND_EPOCH, &peer, now_ms, &p).ok())
            .map(|b| net.put(b));
        if matches!(sent, Some(Ok(ref v)) if v == "ok") {
            uploads.done(&scope, KIND_EPOCH, what, now);
        }
    }
    if now_ms < rec.recovery_locator_until {
        if let Some(lk) = rec.locator_key.clone() {
            if uploads.due(&scope, KIND_LOCATOR_KEY, &lk, LISTS_EVERY, now) {
                let notice = LocatorKeyNotice { swarm_public_key: swarm.clone(), locator_key: lk.clone(), issued_at_ms: now_ms, signer_key: String::new(), signature: String::new() };
                let sent = sign_locator_key(notice, root_secret)
                    .ok()
                    .and_then(|n| serde_json::to_vec(&n).ok())
                    .and_then(|p| seal_blob(rkeys, KIND_LOCATOR_KEY, &peer, now_ms, &p).ok())
                    .map(|b| net.put(b));
                if matches!(sent, Some(Ok(ref v)) if v == "ok") {
                    uploads.done(&scope, KIND_LOCATOR_KEY, lk, now);
                }
            }
        }
    }
}

/// Fix plan G (Sam, 2 Dec 2026): whether this process touches the network lightly: a gateway (no
/// provider identity) that owns no active swarm. Providers, and owners of active swarms, keep the
/// member ask and their uploads.
fn light_touch(role: &SyncRole, dir: &std::path::Path, now_ms: u64) -> bool {
    role.provider.is_none() && !crate::swarms::owns_active_swarm(dir, now_ms)
}

/// Fix plan G: the tags an idle gateway has the network read at each pull: each swarm's (its
/// current secret's) and, for a member, its owner's locators'.
fn watch_tags(records: &[SwarmRecord]) -> Vec<String> {
    let mut tags = Vec::new();
    for rec in records {
        if let Some(k) = rec.swarm_keys() {
            tags.push(k.tag.clone());
        }
        // Fix plan I (D5): a restore heard by a sleeping gateway too.
        if let Some(r) = member_recovery_keys(rec) {
            tags.push(r.tag.clone());
        }
        if rec.role == SwarmRole::Member {
            if let Some(lk) = rec.locator_key.as_deref().and_then(|k| hex::decode(k).ok()).and_then(|b| <[u8; 32]>::try_from(b).ok()) {
                tags.push(locator_keys(&lk, &rec.swarm_public_key).tag.clone());
            }
        }
    }
    tags.sort();
    tags.dedup();
    tags.truncate(openhydra_network::swarm_store::MAX_TAGS_PER_QUERY);
    tags
}

/// What one answer for a swarm's tag means: whether anything was readable (a member that reads
/// nothing for an hour renews), its lists and key sets, its adverts, the owner's notice, and the
/// pins; the directory updated. Returns the record as it is now.
fn apply_answer(
    dir: &std::path::Path,
    rec: SwarmRecord,
    keys: &openhydra_network::swarm_blob::SwarmKeys,
    blobs: &[openhydra_network::swarm_blob::SealedBlob],
    directory: &SwarmDirectory,
    now_ms: u64,
) -> SwarmRecord {
    let swarm = rec.swarm_public_key.clone();
    let readable = blobs.iter().filter(|b| open_blob(keys, b).is_ok()).count();
    if rec.role == SwarmRole::Member {
        crate::swarms::note_readable(dir, &swarm, readable > 0, now_ms);
    }
    let rec = absorb(dir, rec, keys, blobs);
    directory.revoked_seen.write().unwrap_or_else(|e| e.into_inner()).insert(swarm.clone(), rec.all_revoked());
    let notice = epoch_notice_of(&rec, keys, blobs);
    if rec.role == SwarmRole::Owner {
        let (_, proposed) = adverts_and_proposed(&rec, keys, blobs, now_ms);
        crate::swarms::note_proposed(dir, &swarm, &proposed, now_ms);
    }
    let models = listed_models(&rec, keys, blobs, notice.as_ref(), directory, now_ms);
    let listed: Vec<(String, String)> = models.iter().map(|m| (m.model_id.clone(), m.provider_key.clone())).collect();
    let pins = crate::swarms::note_swarm_state(dir, &swarm, &listed, notice);
    directory.set_swarm(&swarm, models);
    directory.set_pins(&swarm, pins.keys());
    rec
}

/// Fix plan G: read one swarm now, waking the node, for a request ([`SwarmDirectory::refresh_if_stale`]).
fn refresh_one(dir: &std::path::Path, net: &SwarmClient, directory: &SwarmDirectory, swarm: &str, now_ms: u64) -> bool {
    let Some(rec) = crate::swarms::read_swarm(dir, swarm).ok().flatten() else { return false };
    let Some(keys) = rec.swarm_keys() else { return false };
    match net.get_now(vec![keys.tag.clone()], REFRESH_WAIT) {
        Ok(blobs) => {
            // Its lists come with it: a revocation since is held before the request routes.
            apply_answer(dir, rec, &keys, &blobs, directory, now_ms);
            true
        }
        Err(e) => {
            tracing::debug!(%swarm, %e, "swarm not read on demand");
            false
        }
    }
}

/// Whether a member puts its lists up again under its tag: only when the answer lacked the version
/// it holds (fix plan B: every member re-sending every list hourly filled the bootstraps), and only
/// under the current tag: behind on the secret, its tag is an old one, where only the owner's
/// uploads count.
fn member_reuploads(rec: &SwarmRecord, seen_list: u64, seen_keyset: u64) -> bool {
    let held_keyset = rec.keychain.sets.last().map_or(0, |s| s.version);
    rec.role == SwarmRole::Member && rec.rekey_to <= rec.secret_epoch && (rec.revocations.version() > seen_list || held_keyset > seen_keyset)
}

/// The identities this process holds (the gateway's, the provider's).
fn identities(role: &SyncRole) -> Vec<&Identity> {
    role.consumer.iter().chain(role.provider.as_ref().map(|(i, _)| i)).collect()
}

/// Joins under way go to the owner's node (and come back with the credentials when approved);
/// credentials this device holds that are running out are renewed there. Each dial carries a fresh
/// proof, made for that owner node by the key this process's connection is (fix plan G, D6).
fn online_enrollment(dir: &std::path::Path, net: &SwarmClient, role: &SyncRole, now_ms: u64, backoff: &mut EnrollBackoff, now: Instant) {
    use openhydra_network::swarm_enroll::{sign_device_renew, sign_renew, DialProof, EnrollStatus, EnrollWire};
    let ids = identities(role);
    // The key this process's connections are made with: the one that can prove a dial.
    let Some(sender) = uploader(role) else { return };
    let Ok(sender_key) = keypair_public_hex(&sender.keypair) else { return };
    for rec in crate::swarms::read_all_swarms(dir) {
        if rec.role != SwarmRole::Member || rec.owner_peer_id.is_empty() {
            continue;
        }
        let swarm = rec.swarm_public_key.clone();
        backoff.try_now(&swarm, rec.retry_now_at);
        // Busy, unreachable or pending: not before the time that set.
        if !backoff.ready(&swarm, now) {
            continue;
        }
        if let Some(join) = rec.join.as_ref() {
            let Some(st) = join.statement.as_ref() else {
                crate::swarms::note_join(dir, &swarm, "open the invite again to join: this request was made by an older OpenHydra");
                continue;
            };
            // Its invite has expired: say so here (the owner would only say "not approved").
            if join.invite_expires_at != 0 && now_ms >= join.invite_expires_at {
                crate::swarms::note_join(dir, &swarm, "this invite has expired; ask the owner for a new one");
                continue;
            }
            // To each owner node in turn until one answers, with a proof made for it (fix plan A, G).
            let reply = dial_owner(net, &rec, now_ms, |node| {
                let proof = DialProof::sign(node, Some(st), now_ms, &sender.keypair).ok()?;
                Some(EnrollWire::Join { requests: join.requests.clone(), roles: join.roles.clone(), statement: Some(st.clone()), proof: Some(proof) })
            });
            match reply {
                Ok(r) if r.status == EnrollStatus::Approved => {
                    backoff.reached(&swarm);
                    crate::swarms::note_declined(dir, &swarm, &r.results);
                    let n = crate::swarms::store_online_credentials(dir, &swarm, &r.credentials, r.keychain.as_ref(), &ids, "", now_ms).unwrap_or(0);
                    let _ = crate::swarms::apply_fetched_lists(dir, &swarm, &[], &r.revocations);
                    tracing::info!(%swarm, n, "joined the private swarm online");
                }
                Ok(r) if r.status == EnrollStatus::Pending => {
                    backoff.pending(&swarm, now);
                    crate::swarms::note_join(dir, &swarm, "waiting for the owner to approve")
                }
                Ok(r) if r.status == EnrollStatus::Busy => {
                    backoff.reached(&swarm);
                    backoff.busy(&swarm, r.retry_after_s, now);
                    crate::swarms::note_join(dir, &swarm, "the owner's node is busy; asking again shortly")
                }
                Ok(r) => {
                    backoff.reached(&swarm);
                    crate::swarms::note_join(dir, &swarm, &format!("refused: {}", r.message))
                }
                Err(e) => {
                    backoff.unreachable(&swarm, now);
                    // Where does the owner say it is now? (The next attempt dials there.)
                    read_locators(dir, net, &rec, now_ms);
                    crate::swarms::note_join(dir, &swarm, &format!("owner not reachable: {e}"))
                }
            }
            continue;
        }
        // Renewals: when a credential runs out, or the owner says the secret moved; an hour after a
        // refusal at the soonest.
        if now_ms.saturating_sub(rec.renew_refused_at) < 3_600_000 {
            continue;
        }
        let held: Vec<&openhydra_network::membership::MembershipCredential> = {
            let mut v: Vec<&openhydra_network::membership::MembershipCredential> = Vec::new();
            for c in [&rec.credential, &rec.provide_credential, &rec.control_credential].into_iter().flatten() {
                if !v.iter().any(|x| x.member_public_key.eq_ignore_ascii_case(&c.member_public_key)) {
                    v.push(c);
                }
            }
            v
        };
        let due = |c: &openhydra_network::membership::MembershipCredential| {
            crate::swarms::credential_needs_renewal(&rec, c, now_ms) || (rec.rekey_to > 0 && c.secret_epoch < rec.rekey_to)
        };
        // A device renews as one, proven by this process's key (the gateway never loads the
        // provider's); a credential approved on its own renews by its own key, from its own process.
        let device = rec.device_statement.as_ref().filter(|st| st.holds(&sender_key));
        let creds: Vec<openhydra_network::membership::MembershipCredential> = match device {
            Some(st) => held.iter().filter(|c| st.holds(&c.member_public_key)).map(|c| (*c).clone()).collect(),
            None => held.iter().filter(|c| c.member_public_key.eq_ignore_ascii_case(&sender_key)).map(|c| (*c).clone()).take(1).collect(),
        };
        if !creds.iter().any(|c| due(c)) {
            continue;
        }
        let reply = dial_owner(net, &rec, now_ms, |node| match device {
            Some(st) => sign_device_renew(creds.clone(), st.clone(), node, now_ms, &sender.keypair).ok(),
            None => sign_renew(creds[0].clone(), node, now_ms, &sender.keypair).ok(),
        });
        match reply {
            Ok(r) if r.status == EnrollStatus::Approved => {
                backoff.reached(&swarm);
                let n = crate::swarms::store_online_credentials(dir, &swarm, &r.credentials, r.keychain.as_ref(), &ids, "", now_ms).unwrap_or(0);
                let _ = crate::swarms::apply_fetched_lists(dir, &swarm, &[], &r.revocations);
                tracing::info!(%swarm, n, "swarm credentials renewed");
            }
            // Busy: asked again after the time the owner gave (seconds to minutes), not an hour later.
            Ok(r) if r.status == EnrollStatus::Busy => {
                tracing::debug!(%swarm, message = %r.message, "swarm owner busy; renewing shortly");
                backoff.reached(&swarm);
                backoff.busy(&swarm, r.retry_after_s, now);
            }
            Ok(r) => {
                tracing::info!(%swarm, message = %r.message, "swarm credential not renewed; asking again in an hour");
                backoff.reached(&swarm);
                crate::swarms::note_renew_refused(dir, &swarm, now_ms, &r.message);
            }
            // Not reached: 10 s, doubling to 30 minutes (fix plan G).
            Err(e) => {
                tracing::debug!(%swarm, %e, "swarm owner not reachable for a renewal");
                backoff.unreachable(&swarm, now);
                read_locators(dir, net, &rec, now_ms);
            }
        }
    }
}

/// Send an enrollment message to the swarm's owner nodes in turn ([`crate::swarms::owner_targets`]),
/// each with its own proof (`wire_for` the node's peer id), until one answers (fix plan A: failing
/// over to the owner's other node). The last error when none did.
fn dial_owner(
    net: &SwarmClient,
    rec: &SwarmRecord,
    now_ms: u64,
    wire_for: impl Fn(&str) -> Option<openhydra_network::swarm_enroll::EnrollWire>,
) -> Result<openhydra_network::swarm_enroll::EnrollReply, String> {
    let mut last = Err("no owner node known".to_string());
    for (node, addrs) in crate::swarms::owner_targets(rec, now_ms) {
        let Some(wire) = wire_for(&node) else { continue };
        last = net.enroll(&node, &addrs, wire);
        if last.is_ok() {
            break;
        }
    }
    last
}

/// Answer enrollment messages reaching this node (an owner's), on their own thread.
pub fn spawn_enroll_handler(dir: PathBuf, me: String, inbox: openhydra_network::handle::EnrollInbox) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("swarm-enroll".into())
        .spawn(move || loop {
            if let Some(msg) = inbox.poll(Duration::from_secs(5)) {
                let reply = crate::swarms::handle_enroll(&dir, msg.wire, &me, &msg.peer, crate::swarms::now_unix_ms());
                tracing::debug!(peer = %msg.peer, status = ?reply.status, "swarm enrollment answered");
                inbox.respond(msg.token, reply);
            }
        })
        .expect("spawn the swarm-enroll thread")
}

/// The identity this process files its blobs under.
fn uploader(role: &SyncRole) -> Option<&Identity> {
    role.provider.as_ref().map(|(i, _)| i).or(role.consumer.as_ref())
}

/// The newest epoch notice among `blobs` that the swarm's root signed: (epoch, owner's node).
fn epoch_notice_of(rec: &SwarmRecord, keys: &openhydra_network::swarm_blob::SwarmKeys, blobs: &[openhydra_network::swarm_blob::SealedBlob]) -> Option<(u32, String)> {
    let root = rec.keychain.view().map(|v| v.current_root).unwrap_or_else(|| rec.swarm_public_key.clone());
    blobs
        .iter()
        .filter(|b| b.kind == KIND_EPOCH)
        .filter_map(|b| open_blob(keys, b).ok())
        .filter_map(|p| serde_json::from_slice::<EpochNotice>(&p).ok())
        .filter(|n| verify_epoch_notice(n, &rec.swarm_public_key, &root).is_ok())
        .max_by_key(|n| n.epoch)
        .map(|n| (n.epoch, n.owner_peer_id))
}

/// The record's revocation list (each part) and key sets, sealed under `keys`, and what didn't fit,
/// for the owner's app (fix plan B: "a list too large to send shows in the owner's app"). The key sets
/// are the newest [`MAX_PUBLISHED_SETS`] (fix plan C), fewer when they don't fit in one blob: a member
/// further behind renews with the owner, whose reply carries the whole chain.
fn sealed_lists(
    keys: &openhydra_network::swarm_blob::SwarmKeys,
    me: &Identity,
    rec: &SwarmRecord,
    now_ms: u64,
) -> (Vec<openhydra_network::swarm_blob::SealedBlob>, Option<String>) {
    use openhydra_network::swarm_blob::seal_blob_part;
    let peer = &me.libp2p_peer_id;
    let mut out = Vec::new();
    let mut problem = None;
    for part in &rec.revocations.parts {
        let Ok(plain) = serde_json::to_vec(part) else { continue };
        match seal_blob_part(keys, KIND_REVOCATIONS, part.part, part.parts, peer, now_ms, &pack(&plain)) {
            Ok(b) => out.push(b),
            Err(e) => {
                problem = Some(format!(
                    "part {} of the revocation list (version {}) is too large to send ({e}); members can't learn of these revocations from the bootstraps",
                    part.part + 1,
                    part.version
                ))
            }
        }
    }
    let held = rec.keychain.sets.len().min(MAX_PUBLISHED_SETS);
    for n in (1..=held).rev() {
        let Ok(plain) = serde_json::to_vec(&rec.keychain.newest(n)) else { break };
        if let Ok(b) = seal_blob(keys, KIND_KEYSET, peer, now_ms, &pack(&plain)) {
            out.push(b);
            if n < held {
                problem.get_or_insert(format!(
                    "only the newest {n} of the swarm's key sets fit to send; members further behind than that renew with you directly"
                ));
            }
            break;
        }
        if n == 1 {
            problem = Some("the swarm's key set is too large to send; members can't learn of key changes from the bootstraps".into());
        }
    }
    // Fix plan D: the catalogue, with the lists.
    if let Some(c) = rec.catalogue.as_ref() {
        match serde_json::to_vec(c).map_err(|e| e.to_string()).and_then(|p| seal_blob(keys, KIND_CATALOGUE, peer, now_ms, &pack(&p)).map_err(|e| e.to_string())) {
            Ok(b) => out.push(b),
            Err(e) => problem = Some(format!("the swarm's catalogue is too large to send ({e})")),
        }
    }
    (out, problem)
}

/// Put the record's revocation list (each part) and key sets up under `keys`' tag, when due (hourly,
/// and at once when either changes). `scope` names the tag in `uploads`. Returns none when not due,
/// else what didn't fit ([`sealed_lists`]; none when everything did).
#[allow(clippy::too_many_arguments)]
fn put_lists(
    net: &SwarmClient,
    keys: &openhydra_network::swarm_blob::SwarmKeys,
    me: &Identity,
    rec: &SwarmRecord,
    now_ms: u64,
    uploads: &mut Uploads,
    scope: &str,
    now: Instant,
) -> Option<Option<String>> {
    let keyset_version = rec.keychain.sets.last().map_or(0, |s| s.version);
    if rec.revocations.parts.is_empty() && rec.keychain.sets.is_empty() && rec.catalogue.is_none() {
        return Some(None);
    }
    let what = format!("{}/{}/{}", rec.revocations.version(), keyset_version, rec.catalogue.as_ref().map_or(0, |c| c.version));
    if !uploads.due(scope, KIND_REVOCATIONS, &what, LISTS_EVERY, now) {
        return None;
    }
    let (blobs, problem) = sealed_lists(keys, me, rec, now_ms);
    // What didn't fit won't fit next pass either: only failed uploads are tried again soon.
    let all_ok = blobs.into_iter().all(|b| matches!(net.put(b), Ok(ref v) if v == "ok"));
    if all_ok {
        uploads.done(scope, KIND_REVOCATIONS, what, now);
    }
    Some(problem)
}

/// The newest revocation-list and key-set versions among `blobs` (0: none), whoever signed them
/// (only to tell whether an answer lacked what we hold).
fn list_versions_in(keys: &openhydra_network::swarm_blob::SwarmKeys, blobs: &[openhydra_network::swarm_blob::SealedBlob]) -> (u64, u64) {
    let (mut list, mut set) = (0, 0);
    for b in blobs.iter().filter(|b| b.kind == KIND_REVOCATIONS || b.kind == KIND_KEYSET) {
        let Some(plain) = open_blob(keys, b).ok().and_then(|p| unpack(&p).ok()) else { continue };
        if b.kind == KIND_REVOCATIONS {
            if let Ok(l) = serde_json::from_slice::<RevocationList>(&plain) {
                list = list.max(l.version);
            }
        } else if let Ok(c) = serde_json::from_slice::<KeyChain>(&plain) {
            set = set.max(c.sets.last().map_or(0, |s| s.version));
        }
    }
    (list, set)
}

/// Take the key sets and lists among `blobs` into the record (persisted when newer); returns the
/// record as it is now.
fn absorb(
    dir: &std::path::Path,
    rec: SwarmRecord,
    keys: &openhydra_network::swarm_blob::SwarmKeys,
    blobs: &[openhydra_network::swarm_blob::SealedBlob],
) -> SwarmRecord {
    let mut sets = Vec::new();
    let mut lists: Vec<RevocationList> = Vec::new();
    let mut catalogues: Vec<SwarmCatalogue> = Vec::new();
    for b in blobs {
        let Ok(plain) = open_blob(keys, b) else { continue };
        let plain = match b.kind {
            KIND_KEYSET | KIND_REVOCATIONS | KIND_CATALOGUE => match unpack(&plain) {
                Ok(p) => p,
                Err(_) => continue,
            },
            _ => plain,
        };
        match b.kind {
            KIND_KEYSET => {
                if let Ok(chain) = serde_json::from_slice::<KeyChain>(&plain) {
                    sets.extend(chain.sets);
                }
            }
            KIND_REVOCATIONS => {
                if let Ok(l) = serde_json::from_slice::<RevocationList>(&plain) {
                    lists.push(l);
                }
            }
            KIND_CATALOGUE if rec.role == SwarmRole::Member => {
                if let Ok(c) = serde_json::from_slice::<SwarmCatalogue>(&plain) {
                    catalogues.push(c);
                }
            }
            KIND_RECOVERY if rec.role == SwarmRole::Member => {
                let root = rec.keychain.view().map(|v| v.current_root).unwrap_or_else(|| rec.swarm_public_key.clone());
                if let Some(k) = serde_json::from_slice::<RecoveryNotice>(&plain).ok().and_then(|n| verify_recovery(&n, &rec.swarm_public_key, &root).ok()) {
                    crate::swarms::note_recovery_secret(dir, &rec.swarm_public_key, &k);
                }
            }
            KIND_LOCATOR_KEY if rec.role == SwarmRole::Member => {
                let root = rec.keychain.view().map(|v| v.current_root).unwrap_or_else(|| rec.swarm_public_key.clone());
                if let Some(k) = serde_json::from_slice::<LocatorKeyNotice>(&plain).ok().and_then(|n| verify_locator_key(&n, &rec.swarm_public_key, &root).ok()) {
                    crate::swarms::note_locator_key(dir, &rec.swarm_public_key, &k);
                }
            }
            _ => {}
        }
    }
    // The newest catalogue (after the key sets, which say who the root is now).
    let mut caught_catalogue = false;
    if let Some(c) = catalogues.iter().max_by_key(|c| c.version) {
        let _ = crate::swarms::apply_fetched_lists(dir, &rec.swarm_public_key, &sets, &[]);
        caught_catalogue = crate::swarms::apply_catalogue(dir, &rec.swarm_public_key, c);
    }
    if caught_catalogue {
        let _ = crate::swarms::apply_fetched_lists(dir, &rec.swarm_public_key, &sets, &lists);
        return crate::swarms::read_swarm(dir, &rec.swarm_public_key).ok().flatten().unwrap_or(rec);
    }
    match crate::swarms::apply_fetched_lists(dir, &rec.swarm_public_key, &sets, &lists) {
        Ok(true) => {
            tracing::info!(swarm = %rec.swarm_public_key, "swarm key set or revocation list updated");
            crate::swarms::read_swarm(dir, &rec.swarm_public_key).ok().flatten().unwrap_or(rec)
        }
        Ok(false) => rec,
        Err(e) => {
            tracing::warn!(swarm = %rec.swarm_public_key, %e, "swarm lists not saved");
            rec
        }
    }
}

/// Fix plan A: this owner node's locator (its peer id and where it can be reached now, signed by
/// the swarm's current root), under the locator tag: every [`openhydra_network::swarm_blob::LOCATOR_EVERY_MS`],
/// and at once when its addresses (or the locator key) change. Kept in the owner's record too, for
/// the invites it makes.
#[allow(clippy::too_many_arguments)]
fn publish_locator(
    dir: &std::path::Path,
    net: &SwarmClient,
    rec: &SwarmRecord,
    root_secret: &str,
    me: &Identity,
    now_ms: u64,
    uploads: &mut Uploads,
    now: Instant,
) {
    let Some(lk) = crate::swarms::ensure_locator_key(dir, &rec.swarm_public_key) else { return };
    let Ok(addrs) = net.reach_addrs(false) else { return };
    if addrs.is_empty() {
        return;
    }
    let what = format!("{}|{}", hex::encode(lk), addrs.join(" "));
    let every = Duration::from_millis(openhydra_network::swarm_blob::LOCATOR_EVERY_MS);
    if !uploads.due(&rec.swarm_public_key, KIND_LOCATOR, &what, every, now) {
        return;
    }
    let peer = me.libp2p_peer_id.to_string();
    let expires_at = now_ms.saturating_add(LOCATOR_LIFE_MS);
    let unsigned = OwnerLocator {
        swarm_public_key: rec.swarm_public_key.clone(),
        peer_id: peer.clone(),
        addrs: addrs.clone(),
        seq: now_ms,
        issued_at_ms: now_ms,
        expires_at_ms: expires_at,
        signer_key: String::new(),
        signature: String::new(),
    };
    let keys = locator_keys(&lk, &rec.swarm_public_key);
    let sent = sign_locator(unsigned, root_secret)
        .ok()
        .and_then(|l| serde_json::to_vec(&l).ok())
        .and_then(|p| seal_blob(&keys, KIND_LOCATOR, &me.libp2p_peer_id, now_ms, &p).ok())
        .map(|b| net.put(b));
    if matches!(sent, Some(Ok(ref v)) if v == "ok") {
        uploads.done(&rec.swarm_public_key, KIND_LOCATOR, what, now);
        crate::swarms::note_owner_node(dir, &rec.swarm_public_key, &peer, crate::swarms::OwnerNodeSeen { seq: now_ms, addrs, expires_at }, now_ms);
    }
}

/// Fix plan A: this node's locator for each swarm it owns (not while it touches the network lightly:
/// it owns no active swarm then).
fn publish_locators(dir: &std::path::Path, net: &SwarmClient, role: &SyncRole, uploads: &mut Uploads, now_ms: u64, now: Instant) {
    let Some(me_id) = uploader(role) else { return };
    if light_touch(role, dir, now_ms) {
        return;
    }
    for rec in crate::swarms::read_all_swarms(dir).into_iter().filter(|r| r.role == SwarmRole::Owner && !r.restore_pending) {
        if let Some(root) = crate::swarms::current_root_secret(&rec).cloned() {
            publish_locator(dir, net, &rec, &root, me_id, now_ms, uploads, now);
        }
    }
}

/// Fix plan I (D5): members a restore asks, at most.
const RESTORE_MEMBERS: usize = 4;
/// Fix plan I (D5): how long a restore waits for each member it asks.
const RESTORE_MEMBER_WAIT: Duration = Duration::from_secs(12);

/// Fix plan I (D5): a restored owner reads its swarm from each bootstrap on its own, and from the
/// providers they name: the newest lists, key sets, secret epoch and catalogue, under its current tag
/// and every earlier one it kept; [`crate::swarms::finish_restore`] resumes past them once two
/// distinct bootstraps have answered (members are asked too, best effort, and never count for it).
fn restore_sync(dir: &std::path::Path, net: &SwarmClient, rec: &SwarmRecord, now_ms: u64) {
    let mut keyring: Vec<openhydra_network::swarm_blob::SwarmKeys> = rec.swarm_keys().into_iter().collect();
    for (old, epoch) in &rec.prev_secrets {
        if let Some(bytes) = hex::decode(old).ok().and_then(|b| <[u8; 32]>::try_from(b).ok()) {
            keyring.push(swarm_keys(&bytes, *epoch, &rec.swarm_public_key));
        }
    }
    // Fix plan I (D5): and the recovery tag (control blobs only: what the old machine published
    // there after the backup, under a secret this one never had).
    let rtag = rec.recovery_keys().map(|r| {
        let t = r.tag.clone();
        keyring.push(r);
        t
    });
    let tags: Vec<String> = keyring.iter().map(|k| k.tag.clone()).collect();
    if tags.is_empty() {
        return;
    }
    // The bootstraps, each on its own: the gate counts distinct ones that answered.
    let mut answers = net.get_from_each(tags.clone(), Vec::new()).unwrap_or_default();
    let mut seen = BTreeSet::new();
    answers.retain(|(src, _)| seen.insert(src.clone()));
    let bootstraps = answers.len();
    // Members, best effort: the providers the bootstraps' adverts name, then the record's members;
    // at most RESTORE_MEMBERS, asked at once, each given RESTORE_MEMBER_WAIT (one offline doesn't
    // hold the restore up, nor does it hold the gate open).
    let mut candidates: Vec<String> = Vec::new();
    let named = answers.iter().flat_map(|(_, b)| b.iter().filter(|x| x.kind == KIND_ADVERT).map(|x| x.uploader.clone()));
    let known = rec
        .members
        .iter()
        .filter(|m| m.is_active())
        .filter_map(|m| openhydra_network::membership::member_key_peer_id(&m.member_public_key).ok().map(|p| p.to_string()));
    for p in named.chain(known) {
        if !seen.contains(&p) && !candidates.contains(&p) && candidates.len() < RESTORE_MEMBERS {
            candidates.push(p);
        }
    }
    let from_members: Vec<(String, Vec<openhydra_network::swarm_blob::SealedBlob>)> = std::thread::scope(|s| {
        let asks: Vec<_> = candidates
            .iter()
            .map(|p| {
                let (net, tags) = (net.clone(), tags.clone());
                s.spawn(move || net.get_from_peer_within(tags, p, RESTORE_MEMBER_WAIT).ok().map(|b| (p.clone(), b)))
            })
            .collect();
        asks.into_iter().filter_map(|h| h.join().ok().flatten()).collect()
    });
    let members = from_members.len();
    answers.extend(from_members);
    let root = rec.keychain.view().map(|v| v.current_root).unwrap_or_else(|| rec.swarm_public_key.clone());
    let mut f = crate::swarms::RestoreFindings { bootstraps, members, ..Default::default() };
    for (_, blobs) in &answers {
        for b in blobs {
            let Some(k) = keyring.iter().find(|k| k.tag == b.tag) else { continue };
            if rtag.as_deref() == Some(b.tag.as_str()) && !RECOVERY_TAG_KINDS.contains(&b.kind) {
                continue;
            }
            let Ok(plain) = open_blob(k, b) else { continue };
            match b.kind {
                KIND_REVOCATIONS => {
                    if let Some(l) = unpack(&plain).ok().and_then(|p| serde_json::from_slice::<RevocationList>(&p).ok()) {
                        f.lists.push(l);
                    }
                }
                KIND_KEYSET => {
                    if let Some(c) = unpack(&plain).ok().and_then(|p| serde_json::from_slice::<KeyChain>(&p).ok()) {
                        f.keysets.extend(c.sets);
                    }
                }
                KIND_EPOCH => {
                    if let Some(n) = serde_json::from_slice::<EpochNotice>(&plain).ok().filter(|n| verify_epoch_notice(n, &rec.swarm_public_key, &root).is_ok()) {
                        f.epoch = f.epoch.max(n.epoch);
                    }
                }
                KIND_CATALOGUE => {
                    if let Some(c) = unpack(&plain).ok().and_then(|p| serde_json::from_slice::<SwarmCatalogue>(&p).ok()) {
                        if f.catalogue.as_ref().is_none_or(|h| c.version > h.version) {
                            f.catalogue = Some(c);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    match crate::swarms::finish_restore(dir, &rec.swarm_public_key, &f, now_ms) {
        Ok(true) => tracing::info!(swarm = %rec.swarm_public_key, bootstraps = f.bootstraps, members = f.members, "restored swarm caught up"),
        Ok(false) => tracing::info!(swarm = %rec.swarm_public_key, bootstraps = f.bootstraps, members = f.members, "restoring: waiting for two bootstraps to answer"),
        Err(e) => tracing::warn!(swarm = %rec.swarm_public_key, %e, "restore can't finish"),
    }
}

/// Fix plan A: the owner's nodes' locators, read with the locator key: each signed by the swarm's
/// current root and filed in its own node's slot; the newest per node is kept.
fn read_locators(dir: &std::path::Path, net: &SwarmClient, rec: &SwarmRecord, now_ms: u64) {
    let Some(lk) = rec.locator_key.as_deref().and_then(|k| hex::decode(k).ok()).and_then(|b| <[u8; 32]>::try_from(b).ok()) else { return };
    let keys = locator_keys(&lk, &rec.swarm_public_key);
    let Ok(blobs) = net.get_from_bootstraps(vec![keys.tag.clone()], Vec::new()) else { return };
    for (peer, seen) in locators_in(rec, &keys, &blobs, now_ms) {
        crate::swarms::note_owner_node(dir, &rec.swarm_public_key, &peer, seen, now_ms);
    }
}

/// The verified locators among `blobs`, by node.
fn locators_in(
    rec: &SwarmRecord,
    keys: &openhydra_network::swarm_blob::SwarmKeys,
    blobs: &[openhydra_network::swarm_blob::SealedBlob],
    now_ms: u64,
) -> Vec<(String, crate::swarms::OwnerNodeSeen)> {
    let root = rec.keychain.view().map(|v| v.current_root).unwrap_or_else(|| rec.swarm_public_key.clone());
    blobs
        .iter()
        .filter(|b| b.kind == KIND_LOCATOR)
        .filter_map(|b| {
            let l: OwnerLocator = serde_json::from_slice(&open_blob(keys, b).ok()?).ok()?;
            // Filed in its own node's slot only, and the root's.
            (l.peer_id == b.uploader && verify_locator(&l, &rec.swarm_public_key, &root, now_ms).is_ok())
                .then(|| (l.peer_id.clone(), crate::swarms::OwnerNodeSeen { seq: l.seq, addrs: l.addrs, expires_at: l.expires_at_ms }))
        })
        .collect()
}

/// What the swarm lists after this pass. Behind on the secret (told so before, or by a notice in
/// this answer), our tag is an old one, which revoked members can still write: no adverts from it
/// (fix plan B, Sam 2 Dec 2026). What we verified while current stays, less anyone revoked since,
/// until it ages out or we renew.
fn listed_models(
    rec: &SwarmRecord,
    keys: &openhydra_network::swarm_blob::SwarmKeys,
    blobs: &[openhydra_network::swarm_blob::SealedBlob],
    notice: Option<&(u32, String)>,
    directory: &SwarmDirectory,
    now_ms: u64,
) -> Vec<SwarmModel> {
    let behind = rec.role == SwarmRole::Member && (rec.rekey_to > rec.secret_epoch || notice.is_some_and(|(e, _)| *e > rec.secret_epoch));
    if behind {
        directory.held(&rec.swarm_public_key, &rec.all_revoked(), now_ms)
    } else {
        adverts_of(rec, keys, blobs, now_ms)
    }
}

/// The adverts among `blobs` that verify against the record's lists, as directory entries: only for
/// names the swarm's catalogue lists, exactly, and for each name the providers whose declared
/// weights agree ([`digest_pool`]; fix plan D).
fn adverts_of(
    rec: &SwarmRecord,
    keys: &openhydra_network::swarm_blob::SwarmKeys,
    blobs: &[openhydra_network::swarm_blob::SealedBlob],
    now_ms: u64,
) -> Vec<SwarmModel> {
    adverts_and_proposed(rec, keys, blobs, now_ms).0
}

/// [`adverts_of`], and the names adverts list that the catalogue lacks (for the owner to review).
fn adverts_and_proposed(
    rec: &SwarmRecord,
    keys: &openhydra_network::swarm_blob::SwarmKeys,
    blobs: &[openhydra_network::swarm_blob::SealedBlob],
    now_ms: u64,
) -> (Vec<SwarmModel>, Vec<String>) {
    let (all, proposed) = adverts_unfiltered(rec, keys, blobs, now_ms);
    let Some(cat) = rec.catalogue.as_ref() else { return (Vec::new(), proposed) };
    let mut by_name: BTreeMap<String, Vec<(SwarmModel, String)>> = BTreeMap::new();
    for (m, digest) in all {
        if cat.entry(&m.model_id).is_some() {
            by_name.entry(m.model_id.clone()).or_default().push((m, digest));
        }
    }
    let mut out = Vec::new();
    for (name, providers) in by_name {
        let want = cat.entry(&name).map(|e| e.digest.clone()).unwrap_or_default();
        out.extend(digest_pool(&want, &providers).into_iter().cloned());
    }
    (out, proposed)
}

/// Every verified advert's models, with the digest each declares; and the names outside the
/// catalogue.
fn adverts_unfiltered(
    rec: &SwarmRecord,
    keys: &openhydra_network::swarm_blob::SwarmKeys,
    blobs: &[openhydra_network::swarm_blob::SealedBlob],
    now_ms: u64,
) -> (Vec<(SwarmModel, String)>, Vec<String>) {
    let revoked = rec.all_revoked();
    let view = rec.keychain.view();
    let trust = Trust { revoked: &revoked, keys: view.as_ref() };
    let mut out = Vec::new();
    let mut proposed: Vec<String> = Vec::new();
    for b in blobs.iter().filter(|b| b.kind == KIND_ADVERT) {
        let Ok(plain) = open_blob(keys, b) else { continue };
        let Ok(ad) = serde_json::from_slice::<SwarmAdvert>(&plain) else { continue };
        // Filed in its own provider's slot only.
        if ad.provider_peer_id != b.uploader {
            continue;
        }
        if let Err(e) = verify_advert(&ad, &rec.swarm_public_key, now_ms, &trust) {
            tracing::debug!(provider = %ad.provider_peer_id, %e, "swarm advert refused");
            continue;
        }
        for m in &ad.models {
            if rec.catalogue.as_ref().is_none_or(|c| c.entry(m).is_none()) && !proposed.contains(m) {
                proposed.push(m.clone());
            }
            out.push((
                SwarmModel {
                    swarm_public_key: rec.swarm_public_key.clone(),
                    swarm_label: rec.label.clone(),
                    provider_peer_id: ad.provider_peer_id.clone(),
                    provider_key: ad.provide_credential.member_public_key.to_ascii_lowercase(),
                    model_id: m.clone(),
                    until_ms: ad.issued_at_ms.saturating_add(ADVERT_MAX_AGE_MS),
                },
                ad.digests.get(m).cloned().unwrap_or_default(),
            ));
        }
    }
    (out, proposed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::swarms::*;
    use openhydra_network::swarm_blob::SealedBlob;

    fn id() -> Identity {
        Identity::load_or_create(&tempfile::tempdir().unwrap().path().join("k")).unwrap()
    }

    /// An owner and two members' folders, the members with the default grant (Consume + Provide).
    struct World {
        owner: tempfile::TempDir,
        a: tempfile::TempDir,
        b: tempfile::TempDir,
        swarm: String,
        a_id: Identity,
        b_id: Identity,
    }

    fn world() -> World {
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (a_id, b_id) = (id(), id());
        for (d, who) in [(&a, &a_id), (&b, &b_id)] {
            let req = build_enrollment_request(who, &swarm, "m", 2_000).unwrap();
            let ok = approve_member(owner.path(), &swarm, &req.magnet, "m", 3600 * 24 * 365, now()).unwrap();
            accept_credential(d.path(), who, &ok.magnet, "", now()).unwrap();
        }
        // The names these tests advertise, in the owner's catalogue; the members take it (as from
        // the bootstrap): only catalogue names route (fix plan D).
        let names = ["acme-coder", "llama3:8b", "m", "qwen3:8b"];
        crate::swarms::catalogue_change(
            owner.path(),
            &swarm,
            names.iter().map(|n| openhydra_network::swarm_blob::CatalogueEntry { name: n.to_string(), canonical_id: String::new(), digest: String::new() }).collect(),
            &[],
            now(),
        )
        .unwrap();
        let cat = read_swarm(owner.path(), &swarm).unwrap().unwrap().catalogue.unwrap();
        for d in [&a, &b] {
            assert!(crate::swarms::apply_catalogue(d.path(), &swarm, &cat));
        }
        World { owner, a, b, swarm, a_id, b_id }
    }

    fn now() -> u64 {
        crate::swarms::now_unix_ms()
    }

    fn advert_blob(dir: &std::path::Path, swarm: &str, who: &Identity, models: &[&str], at: u64) -> SealedBlob {
        let rec = read_swarm(dir, swarm).unwrap().unwrap();
        let ad = sign_advert(swarm, models.iter().map(|m| m.to_string()).collect(), rec.provide_capable_credential().unwrap().clone(), at, &who.keypair).unwrap();
        seal_blob(&rec.swarm_keys().unwrap(), KIND_ADVERT, &who.libp2p_peer_id, at, &serde_json::to_vec(&ad).unwrap()).unwrap()
    }

    /// Fix plan B (Sam, 2 Dec 2026): behind on the secret, a member's tag is an old one, which revoked
    /// members can still write: it takes no adverts from there, keeps what it verified while current,
    /// and drops from that anyone revoked since.
    #[test]
    fn behind_on_the_secret_no_adverts_are_taken_and_held_ones_drop_when_revoked() {
        let w = world();
        let t = now();
        // A third member, C, whose advert arrives only once B is behind.
        let c = tempfile::tempdir().unwrap();
        let c_id = id();
        let req = build_enrollment_request(&c_id, &w.swarm, "c", t).unwrap();
        let ok = approve_member(w.owner.path(), &w.swarm, &req.magnet, "c", 3600 * 24, t).unwrap();
        accept_credential(c.path(), &c_id, &ok.magnet, "", t).unwrap();
        let from_a = advert_blob(w.a.path(), &w.swarm, &w.a_id, &["qwen3:8b"], t);
        let from_c = advert_blob(c.path(), &w.swarm, &c_id, &["llama3:8b"], t);

        let rec = read_swarm(w.b.path(), &w.swarm).unwrap().unwrap();
        let keys = rec.swarm_keys().unwrap();
        let dir = SwarmDirectory::new();
        let models = |r: &SwarmRecord, blobs: &[SealedBlob], notice: Option<&(u32, String)>| {
            let mut m: Vec<String> = listed_models(r, &keys, blobs, notice, &dir, t).into_iter().map(|m| m.model_id).collect();
            m.sort();
            m
        };
        // Current: A's advert taken.
        let got = listed_models(&rec, &keys, std::slice::from_ref(&from_a), None, &dir, t);
        assert_eq!(got.len(), 1);
        dir.set_swarm(&w.swarm, got);

        // Told (by a notice in this very answer) the secret moved: C's advert under the old tag isn't
        // taken; A's, verified before, stays.
        let notice = (rec.secret_epoch + 1, String::new());
        let both = [from_a.clone(), from_c.clone()];
        assert_eq!(models(&rec, &both, Some(&notice)), vec!["qwen3:8b"]);
        // Already told before (rekey_to): the same.
        let mut behind = rec.clone();
        behind.rekey_to = rec.secret_epoch + 1;
        assert_eq!(models(&behind, &both, None), vec!["qwen3:8b"]);
        // A revoked since: dropped from what's held.
        behind.revoked.insert(keypair_public_hex(&w.a_id.keypair).unwrap());
        assert!(models(&behind, &both, None).is_empty());
        // And held ones age out.
        assert!(dir.held(&w.swarm, &BTreeSet::new(), t + ADVERT_MAX_AGE_MS + 1).is_empty());
        // Not behind (an old notice, or none): both adverts taken, as before.
        let stale = (rec.secret_epoch, String::new());
        assert_eq!(models(&rec, &both, Some(&stale)), vec!["llama3:8b", "qwen3:8b"]);
    }

    #[test]
    fn a_members_advert_reaches_another_member_and_drops_out_once_revoked() {
        let w = world();
        let t = now();
        let blob = advert_blob(w.a.path(), &w.swarm, &w.a_id, &["qwen3:8b"], t);
        // B reads A's advert: A serves qwen3:8b to the swarm.
        let rec_b = read_swarm(w.b.path(), &w.swarm).unwrap().unwrap();
        let keys = rec_b.swarm_keys().unwrap();
        let got = adverts_of(&rec_b, &keys, std::slice::from_ref(&blob), t + 1);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].provider_peer_id, w.a_id.libp2p_peer_id.to_string());
        let dir = SwarmDirectory::new();
        dir.set_swarm(&w.swarm, got);
        let peers = dir.providers_for("qwen3:8b", t + 1);
        assert_eq!(peers.len(), 1);
        assert_eq!(peers[0].swarm_public_key, w.swarm);
        assert!(dir.providers_for("qwen3:8b", t + ADVERT_MAX_AGE_MS + 1).is_empty(), "an advert counts only while fresh");
        // The owner revokes A; the list reaches B (as a blob); A's advert no longer counts.
        let a_pk = keypair_public_hex(&w.a_id.keypair).unwrap();
        revoke_member(w.owner.path(), &w.swarm, &a_pk).unwrap();
        let owner_rec = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap();
        let list = owner_rec.revocations.parts[0].clone();
        let list_blob = seal_blob(&keys, KIND_REVOCATIONS, &id().libp2p_peer_id, t, &pack(&serde_json::to_vec(&list).unwrap())).unwrap();
        let rec_b = absorb(w.b.path(), rec_b, &keys, &[list_blob.clone(), blob.clone()]);
        assert_eq!(rec_b.revocations.version(), 1, "the list was taken and saved");
        assert!(adverts_of(&rec_b, &keys, &[blob], t + 1).is_empty());
        // A list replayed later doesn't count twice, nor lower the version.
        let rec_b = absorb(w.b.path(), rec_b, &keys, &[list_blob]);
        assert_eq!(rec_b.revocations.version(), 1);
    }

    /// Review 2 Dec: a revoke moves the secret, and members still on the old one learn it from the
    /// owner's signed notice (and renew); a swarm model stays pinned across restarts, until every
    /// provider that listed it is revoked.
    #[test]
    fn a_member_learns_the_secret_moved_and_pins_last_until_revoked() {
        let w = world();
        let t = now();
        // A advertises; B notes the pin, and a fresh directory (a restart) still has it.
        let blob = advert_blob(w.a.path(), &w.swarm, &w.a_id, &["acme-coder"], t);
        let rec_b = read_swarm(w.b.path(), &w.swarm).unwrap().unwrap();
        let keys = rec_b.swarm_keys().unwrap();
        let models = adverts_of(&rec_b, &keys, std::slice::from_ref(&blob), t);
        let listed: Vec<(String, String)> = models.iter().map(|m| (m.model_id.clone(), m.provider_key.clone())).collect();
        let pins = crate::swarms::note_swarm_state(w.b.path(), &w.swarm, &listed, None);
        assert!(pins.contains_key("acme-coder"));
        let restarted = SwarmDirectory::new();
        for rec in crate::swarms::read_all_swarms(w.b.path()) {
            restarted.set_pins(&rec.swarm_public_key, rec.pinned.keys());
        }
        assert_eq!(restarted.pinned_swarms("acme-coder"), vec![w.swarm.clone()], "pinned with no provider seen yet");
        // The owner revokes A: the secret moves on; its notice, sealed under the old secret, tells B.
        let a_pk = keypair_public_hex(&w.a_id.keypair).unwrap();
        revoke_member(w.owner.path(), &w.swarm, &a_pk).unwrap();
        let o = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap();
        let (old, old_epoch) = o.prev_secrets.last().cloned().unwrap();
        let old_keys = swarm_keys(&<[u8; 32]>::try_from(hex::decode(old).unwrap()).unwrap(), old_epoch, &w.swarm);
        assert_eq!(old_keys.tag, keys.tag, "the notice goes under the tag B reads");
        let notice = sign_epoch_notice(
            EpochNotice { swarm_public_key: w.swarm.clone(), epoch: o.secret_epoch, issued_at_ms: t, owner_peer_id: "12D3KooWOwner".into(), signer_key: String::new(), signature: String::new() },
            o.group_secret_key.as_deref().unwrap(),
        )
        .unwrap();
        let nb = seal_blob(&old_keys, KIND_EPOCH, &id().libp2p_peer_id, t, &serde_json::to_vec(&notice).unwrap()).unwrap();
        // A notice signed by anyone else is ignored.
        let forged = sign_epoch_notice(notice.clone(), &hex::encode(openhydra_network::swarm_blob::generate_swarm_secret())).unwrap();
        let fb = seal_blob(&old_keys, KIND_EPOCH, &id().libp2p_peer_id, t, &serde_json::to_vec(&forged).unwrap()).unwrap();
        assert!(epoch_notice_of(&rec_b, &keys, &[fb]).is_none());
        let seen = epoch_notice_of(&rec_b, &keys, &[nb]).unwrap();
        assert_eq!(seen.0, o.secret_epoch);
        let list = o.revocations.parts[0].clone();
        let lb = seal_blob(&keys, KIND_REVOCATIONS, &id().libp2p_peer_id, t, &pack(&serde_json::to_vec(&list).unwrap())).unwrap();
        absorb(w.b.path(), rec_b, &keys, &[lb]);
        let pins = crate::swarms::note_swarm_state(w.b.path(), &w.swarm, &[], Some(seen));
        let rec_b = read_swarm(w.b.path(), &w.swarm).unwrap().unwrap();
        assert_eq!(rec_b.rekey_to, o.secret_epoch, "B will renew for the new secret");
        assert!(!pins.contains_key("acme-coder"), "its only provider is revoked: no longer pinned");
    }

    #[test]
    fn an_advert_filed_under_someone_elses_slot_or_by_an_outsider_is_ignored() {
        let w = world();
        let t = now();
        let mut blob = advert_blob(w.a.path(), &w.swarm, &w.a_id, &["m"], t);
        let rec_b = read_swarm(w.b.path(), &w.swarm).unwrap().unwrap();
        let keys = rec_b.swarm_keys().unwrap();
        // Re-filed under B's slot (the seal binds the uploader, so it doesn't even open).
        blob.uploader = w.b_id.libp2p_peer_id.to_string();
        assert!(adverts_of(&rec_b, &keys, &[blob], t).is_empty());
        // An outsider with its own swarm's key: its blob doesn't open with ours.
        let other = create_swarm(w.owner.path(), "Other", 1_000).unwrap().swarm_public_key;
        let other_keys = read_swarm(w.owner.path(), &other).unwrap().unwrap().swarm_keys().unwrap();
        let x = id();
        let junk = seal_blob(&other_keys, KIND_ADVERT, &x.libp2p_peer_id, t, b"{}").unwrap();
        assert!(adverts_of(&rec_b, &keys, &[junk], t).is_empty());
    }

    /// Fix plan B: a list of 1,000 keys goes in parts; a member holding some of them applies nothing
    /// new yet but refuses what they revoke (and what the list before revoked); with all of them the
    /// new version applies. The answer's list version is read, so a member re-sends only what an
    /// answer lacked.
    #[test]
    fn a_long_list_arrives_in_parts_and_fails_closed_until_whole() {
        use openhydra_network::swarm_blob::seal_blob_part;
        let w = world();
        let t = now();
        let a_pk = keypair_public_hex(&w.a_id.keypair).unwrap();
        crate::swarms::revoke_member(w.owner.path(), &w.swarm, &a_pk).unwrap();
        let rec_b = read_swarm(w.b.path(), &w.swarm).unwrap().unwrap();
        let keys = rec_b.swarm_keys().unwrap();
        let blob_of = |l: &RevocationList| {
            seal_blob_part(&keys, KIND_REVOCATIONS, l.part, l.parts, &id().libp2p_peer_id, t, &pack(&serde_json::to_vec(l).unwrap())).unwrap()
        };
        let v1 = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap().revocations.parts;
        let rec_b = absorb(w.b.path(), rec_b, &keys, &v1.iter().map(blob_of).collect::<Vec<_>>());
        assert!(rec_b.revocations.revoked().contains(&a_pk));
        // 1,000 more keys: four parts.
        let many: Vec<String> = (0..1000).map(|i| format!("{:064x}", i + 1)).collect();
        crate::swarms::revoke_members(w.owner.path(), &w.swarm, &many).unwrap();
        let v2 = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap().revocations.parts;
        assert_eq!(v2.len(), 4);
        // Parts 0, 1 and 3 arrive; 2 is withheld.
        let some: Vec<_> = v2.iter().filter(|p| p.part != 2).map(blob_of).collect();
        assert_eq!(list_versions_in(&keys, &some).0, v2[0].version);
        let rec_b = absorb(w.b.path(), rec_b, &keys, &some);
        assert_eq!(rec_b.revocations.version(), v1[0].version, "not applied until whole");
        let refused = rec_b.revocations.revoked();
        assert!(refused.contains(&a_pk), "the version before still holds");
        assert!(v2[0].revoked_members.iter().all(|k| refused.contains(k)), "and the parts that came");
        assert!(!v2[2].revoked_members.iter().any(|k| refused.contains(k)), "not the withheld one's");
        let rec_b = absorb(w.b.path(), rec_b, &keys, &[blob_of(&v2[2])]);
        assert_eq!(rec_b.revocations.version(), v2[0].version);
        assert_eq!(rec_b.revocations.revoked().len(), 1001);
    }

    /// Fix plan B: a Busy answer's retry time is honoured, kept within 5 s to 5 min, with up to a
    /// quarter more at random; the swarm isn't asked again before it, other swarms are.
    /// Fix plan G: an owner that can't be reached is asked 10 s later, then 20, 40… up to 30 minutes
    /// (with up to a quarter more): ten minutes on, under one dial a minute. "Pending" asks every
    /// 15 s; the app's "Try now" (or opening the swarm page) starts over.
    #[test]
    fn an_unreachable_owner_is_asked_less_and_less_until_the_app_says_try_now() {
        let waits: Vec<u64> = (1..=10).map(|n| EnrollBackoff::unreachable_wait(n, 0.0).as_secs()).collect();
        assert_eq!(waits, vec![10, 20, 40, 80, 160, 320, 640, 1280, 1800, 1800]);
        assert_eq!(EnrollBackoff::unreachable_wait(200, 0.0).as_secs(), 1800, "capped");
        assert_eq!(EnrollBackoff::unreachable_wait(1, 1.0).as_millis(), 12_500, "a quarter more at most");
        // The dial times over the first hour, with the least and the most jitter: after ten minutes,
        // a minute or more between dials.
        for jitter in [0.0, 1.0] {
            let (mut at, mut n, mut dials) = (0u64, 0u32, vec![0u64]);
            while at < 3_600_000 {
                n += 1;
                at += EnrollBackoff::unreachable_wait(n, jitter).as_millis() as u64;
                dials.push(at);
            }
            for w in dials.windows(2).filter(|w| w[0] >= 600_000) {
                assert!(w[1] - w[0] >= 60_000, "dials at {} and {} ms (jitter {jitter})", w[0], w[1]);
            }
            assert!(dials.iter().filter(|d| **d < 600_000).count() <= 8);
        }
        // The state machine: misses double the wait; an answer resets it; pending is 15 s; try now
        // clears the wait, once per request.
        let mut b = EnrollBackoff::default();
        let t0 = Instant::now();
        b.unreachable("s", t0);
        assert!(!b.ready("s", t0 + Duration::from_secs(9)));
        assert!(b.ready("s", t0 + Duration::from_secs(13)));
        b.unreachable("s", t0);
        assert!(!b.ready("s", t0 + Duration::from_secs(19)), "the second miss waits 20 s");
        b.try_now("s", 1_000);
        assert!(b.ready("s", t0), "the app said try now");
        b.unreachable("s", t0);
        assert!(!b.ready("s", t0 + Duration::from_secs(9)), "starting over at 10 s");
        b.try_now("s", 1_000);
        assert!(!b.ready("s", t0 + Duration::from_secs(9)), "the same request again does nothing");
        b.pending("s", t0);
        assert!(!b.ready("s", t0 + Duration::from_secs(14)));
        assert!(b.ready("s", t0 + Duration::from_secs(15)));
        assert!(!b.misses.contains_key("s"), "an answer resets the misses");
        // The app's request reaches the record of each member swarm.
        let w = world();
        assert_eq!(crate::swarms::request_retry_now(w.a.path(), None, 5_000).unwrap(), 1);
        assert_eq!(read_swarm(w.a.path(), &w.swarm).unwrap().unwrap().retry_now_at, 5_000);
        crate::swarms::request_retry_now(w.a.path(), Some(&w.swarm), 5_000).unwrap();
        assert_eq!(read_swarm(w.a.path(), &w.swarm).unwrap().unwrap().retry_now_at, 5_001, "always newer");
        assert_eq!(crate::swarms::request_retry_now(w.owner.path(), None, 5_000).unwrap(), 0, "owners have nothing to retry");
    }

    /// Fix plan G (O4): one leader per swarms folder. A provider leads while no gateway runs; a gateway
    /// that starts takes over within a pass; when it stops, the OS frees the lock and a provider leads
    /// again at its next pass; two providers never lead at once; the lock file is never deleted.
    #[test]
    fn one_leader_per_machine_the_gateway_preferred() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().to_path_buf();
        let t = 1_000_000u64;
        let (mut p1, mut p2) = (Leadership::new(dir.clone(), false), Leadership::new(dir.clone(), false));
        assert!(p1.tick(t), "a provider leads while no gateway runs");
        assert!(!p2.tick(t), "one leader");
        let mut g = Leadership::new(dir.clone(), true);
        assert!(!g.tick(t + 1), "the provider still holds it");
        assert!(!p1.tick(t + 10_000), "it hands over on its next pass");
        assert!(g.tick(t + 20_000), "the gateway leads");
        assert!(!p1.tick(t + 30_000) && !p2.tick(t + 30_000));
        // The gateway stops: the lock is free at once, and a provider leads again at its next pass.
        drop(g);
        assert!(p2.tick(t + 40_000), "a provider leads again");
        assert!(!p1.tick(t + 40_001));
        assert!(dir.join(".swarms-leader.lock").exists(), "never deleted");
        // A gateway that restarts takes over again.
        let mut g2 = Leadership::new(dir.clone(), true);
        let t2 = t + 1_000_000;
        assert!(!g2.tick(t2));
        assert!(!p2.tick(t2 + 1));
        assert!(g2.tick(t2 + 2));
    }

    /// Fix plan A: the owner's nodes say where they are, signed by the root, under the locator tag;
    /// a member keeps the newest per node (also on an old secret), takes the locator key from the
    /// owner's notice, and dials its first node then the others; a locator filed in another node's
    /// slot, signed by anyone but the root, or expired, is ignored; a root rotation changes the key.
    #[test]
    fn a_member_finds_the_owners_nodes_through_their_locators() {
        let w = world();
        let t = now();
        let owner_rec = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap();
        let root = crate::swarms::current_root_secret(&owner_rec).unwrap().clone();
        let lk = crate::swarms::ensure_locator_key(w.owner.path(), &w.swarm).unwrap();
        assert_eq!(crate::swarms::ensure_locator_key(w.owner.path(), &w.swarm), Some(lk), "made once");
        let keys = locator_keys(&lk, &w.swarm);
        let (n1, n2) = (id(), id());
        let loc = |who: &Identity, seq: u64, addr: &str, life: u64, by: &str| {
            let l = sign_locator(
                OwnerLocator {
                    swarm_public_key: w.swarm.clone(),
                    peer_id: who.libp2p_peer_id.to_string(),
                    addrs: vec![addr.to_string()],
                    seq,
                    issued_at_ms: t,
                    expires_at_ms: t + life,
                    signer_key: String::new(),
                    signature: String::new(),
                },
                by,
            )
            .unwrap();
            seal_blob(&keys, KIND_LOCATOR, &who.libp2p_peer_id, t, &serde_json::to_vec(&l).unwrap()).unwrap()
        };
        let (_, stranger_root) = openhydra_network::membership::generate_group_keypair_hex().unwrap();
        // n1's locator, sealed into n2's slot (the seal binds the uploader, so it opens: only the
        // slot check refuses it).
        let misfiled = {
            let l = sign_locator(
                OwnerLocator {
                    swarm_public_key: w.swarm.clone(),
                    peer_id: n1.libp2p_peer_id.to_string(),
                    addrs: vec!["/ip4/203.0.113.9/tcp/1".into()],
                    seq: 9,
                    issued_at_ms: t,
                    expires_at_ms: t + 60_000,
                    signer_key: String::new(),
                    signature: String::new(),
                },
                &root,
            )
            .unwrap();
            seal_blob(&keys, KIND_LOCATOR, &n2.libp2p_peer_id, t, &serde_json::to_vec(&l).unwrap()).unwrap()
        };
        let blobs = vec![
            loc(&n1, 1, "/ip4/203.0.113.1/tcp/4001", 60_000, &root),
            loc(&n1, 2, "/ip4/203.0.113.2/tcp/4001", 60_000, &root),
            loc(&n2, 1, "/ip4/203.0.113.3/tcp/4001", 60_000, &root),
            loc(&n2, 5, "/ip4/203.0.113.4/tcp/4001", 60_000, &stranger_root),
            loc(&n2, 6, "/ip4/203.0.113.5/tcp/4001", 0, &root).clone(),
            misfiled,
        ];
        // The member: on an old secret too (the locator tag isn't the secret's).
        let mut rec = read_swarm(w.a.path(), &w.swarm).unwrap().unwrap();
        rec.rekey_to = rec.secret_epoch + 3;
        rec.locator_key = Some(hex::encode(lk));
        crate::swarms::write_swarm(w.a.path(), &rec).unwrap();
        let found = locators_in(&rec, &keys, &blobs, t);
        assert_eq!(found.len(), 3, "the root's, in their own slots, unexpired");
        for (peer, seen) in found {
            crate::swarms::note_owner_node(w.a.path(), &w.swarm, &peer, seen, t);
        }
        let rec = read_swarm(w.a.path(), &w.swarm).unwrap().unwrap();
        assert_eq!(rec.owner_nodes.len(), 2);
        assert_eq!(rec.owner_nodes[&n1.libp2p_peer_id.to_string()].addrs, vec!["/ip4/203.0.113.2/tcp/4001".to_string()], "the newest");
        // An older locator doesn't replace a newer one.
        crate::swarms::note_owner_node(w.a.path(), &w.swarm, &n1.libp2p_peer_id.to_string(), crate::swarms::OwnerNodeSeen { seq: 1, addrs: vec![], expires_at: t + 60_000 }, t);
        assert_eq!(read_swarm(w.a.path(), &w.swarm).unwrap().unwrap().owner_nodes[&n1.libp2p_peer_id.to_string()].seq, 2);
        // Dialled in order: the node it was told of, then the others; none once they've expired.
        let mut rec = read_swarm(w.a.path(), &w.swarm).unwrap().unwrap();
        rec.owner_peer_id = n1.libp2p_peer_id.to_string();
        rec.owner_addrs = vec!["/ip4/198.51.100.1/tcp/1".into()];
        let targets = crate::swarms::owner_targets(&rec, t);
        assert_eq!(targets.len(), 2);
        assert_eq!(targets[0].0, n1.libp2p_peer_id.to_string());
        assert_eq!(targets[0].1, vec!["/ip4/203.0.113.2/tcp/4001".to_string(), "/ip4/198.51.100.1/tcp/1".to_string()], "its locator's addresses first");
        assert_eq!(targets[1].0, n2.libp2p_peer_id.to_string());
        assert_eq!(crate::swarms::owner_targets(&rec, t + 60_000).len(), 1, "only the first, by its invite's addresses");

        // The locator key from the owner's notice under the swarm's tag (root-signed only).
        let fresh = openhydra_network::swarm_blob::generate_swarm_secret();
        let notice = |by: &str| {
            let n = sign_locator_key(LocatorKeyNotice { swarm_public_key: w.swarm.clone(), locator_key: hex::encode(fresh), issued_at_ms: t, signer_key: String::new(), signature: String::new() }, by).unwrap();
            seal_blob(&owner_rec.swarm_keys().unwrap(), KIND_LOCATOR_KEY, &w.b_id.libp2p_peer_id, t, &serde_json::to_vec(&n).unwrap()).unwrap()
        };
        let brec = read_swarm(w.b.path(), &w.swarm).unwrap().unwrap();
        let bkeys = brec.swarm_keys().unwrap();
        absorb(w.b.path(), brec.clone(), &bkeys, &[notice(&stranger_root)]);
        assert_eq!(read_swarm(w.b.path(), &w.swarm).unwrap().unwrap().locator_key, None, "not the root's");
        absorb(w.b.path(), brec, &bkeys, &[notice(&root)]);
        assert_eq!(read_swarm(w.b.path(), &w.swarm).unwrap().unwrap().locator_key, Some(hex::encode(fresh)));

        // Invites carry the key and the owner's other fresh node; the member keeps both.
        crate::swarms::note_owner_node(w.owner.path(), &w.swarm, &n2.libp2p_peer_id.to_string(), crate::swarms::OwnerNodeSeen { seq: t, addrs: vec!["/ip4/203.0.113.7/tcp/4001".into()], expires_at: t + 3_600_000 }, t);
        let inv = create_invite(w.owner.path(), &w.swarm, &n1.libp2p_peer_id.to_string(), &[], 3_600_000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap();
        let parsed = openhydra_network::swarm_enroll::Invite::from_magnet(&inv).unwrap();
        parsed.verify(t).unwrap();
        assert_eq!(parsed.locator_key, hex::encode(lk));
        assert_eq!(parsed.nodes.len(), 1);
        assert_eq!(parsed.nodes[0].peer_id, n2.libp2p_peer_id.to_string());
        let joiner = tempfile::tempdir().unwrap();
        request_join(joiner.path(), &inv, &id(), None, None, "j", t).unwrap();
        let j = read_swarm(joiner.path(), &w.swarm).unwrap().unwrap();
        assert_eq!(j.locator_key, Some(hex::encode(lk)));
        assert_eq!(crate::swarms::owner_targets(&j, t).len(), 2, "both owner nodes");
        // A root rotation brings a new locator key.
        crate::swarms::rotate_root(w.owner.path(), &w.swarm, t).unwrap();
        assert_ne!(crate::swarms::ensure_locator_key(w.owner.path(), &w.swarm), Some(lk));
    }

    /// Fix plan G (Sam, 2 Dec 2026): a gateway touches the network lightly unless it owns an active
    /// swarm; a provider never does. Its watched tags are each swarm's and, for a member, its owner's
    /// locators'. A request for a swarm model reads a stale swarm once (not again within 30 s, and
    /// never a fresh one).
    #[test]
    fn an_idle_gateway_touches_lightly_and_refreshes_on_demand() {
        let w = world();
        let t = now();
        let models: Arc<dyn Fn(&str, bool) -> Vec<String> + Send + Sync> = Arc::new(|_, _| Vec::new());
        let gateway = SyncRole { consumer: Some(id()), provider: None };
        let provider = SyncRole { consumer: None, provider: Some((id(), models)) };
        assert!(light_touch(&gateway, w.a.path(), t), "a member's gateway");
        assert!(!light_touch(&provider, w.a.path(), t), "a provider keeps the member ask");
        assert!(!light_touch(&gateway, w.owner.path(), t), "the owner of an active swarm");
        // Watched: the swarm's tag, and the locators' once the member has the key.
        let mut rec = read_swarm(w.a.path(), &w.swarm).unwrap().unwrap();
        assert_eq!(watch_tags(std::slice::from_ref(&rec)), vec![rec.swarm_keys().unwrap().tag.clone()]);
        let lk = openhydra_network::swarm_blob::generate_swarm_secret();
        rec.locator_key = Some(hex::encode(lk));
        let tags = watch_tags(std::slice::from_ref(&rec));
        assert_eq!(tags.len(), 2);
        assert!(tags.contains(&locator_keys(&lk, &w.swarm).tag));

        // On demand.
        let d = SwarmDirectory::new();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c = calls.clone();
        d.set_refresher(Arc::new(move |_| {
            c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            true
        }));
        let s = vec!["s1".to_string()];
        assert!(d.refresh_if_stale(&s), "never read: read now");
        assert!(!d.refresh_if_stale(&s), "not again so soon");
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        // The status says what was read, when, and that it was (none under way now).
        let st = reconnect_state();
        assert!(st.reconnecting.is_empty());
        let last = st.last.unwrap();
        assert!(last.ok && last.ended_at_ms >= last.started_at_ms);
        d.set_swarm("s2", Vec::new());
        assert!(!d.refresh_if_stale(&["s2".to_string()]), "just read: fresh");
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    /// Fix plan A (Sam, 2 Dec 2026): an owner node's locator goes out on the first pass after it
    /// starts, and again at once when its addresses (a new relay circuit, a network change after a
    /// wake) or the locator key change; unchanged, every 10 minutes. The loop checks every pass
    /// (seconds), not every full pass.
    #[test]
    fn a_locator_goes_out_at_start_and_on_every_address_change() {
        let every = Duration::from_millis(openhydra_network::swarm_blob::LOCATOR_EVERY_MS);
        let mut u = Uploads::default();
        let t0 = Instant::now();
        let what = |key: &str, addrs: &[&str]| format!("{key}|{}", addrs.join(" "));
        let lan = what("k1", &["/ip4/203.0.113.4/tcp/4001"]);
        assert!(u.due("s", KIND_LOCATOR, &lan, every, t0), "at start");
        u.done("s", KIND_LOCATOR, lan.clone(), t0);
        assert!(!u.due("s", KIND_LOCATOR, &lan, every, t0 + Duration::from_secs(10)), "unchanged: not yet");
        let circuit = what("k1", &["/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wQfB4e4Yy3XhQb1fJ1v8RKzMZ6pNnA7c6GmvAEqMq/p2p-circuit", "/ip4/203.0.113.4/tcp/4001"]);
        assert!(u.due("s", KIND_LOCATOR, &circuit, every, t0 + Duration::from_secs(10)), "a relay circuit came: at once");
        u.done("s", KIND_LOCATOR, circuit.clone(), t0 + Duration::from_secs(10));
        assert!(u.due("s", KIND_LOCATOR, &what("k2", &["/ip4/203.0.113.4/tcp/4001"]), every, t0 + Duration::from_secs(20)), "a new key: at once");
        assert!(u.due("s", KIND_LOCATOR, &circuit, every, t0 + Duration::from_secs(10) + every), "unchanged: every 10 minutes");
        // The loop's pass is JOIN_EVERY (10 s), far under the locator's interval.
        assert!(JOIN_EVERY < every);
    }

    /// Fix plan G (Sam, 2 Dec 2026): a provider revoked after its advert was read is refused on the
    /// next lookup, though the advert hasn't expired: the directory checks the revocations held now
    /// (here taken in by another process, the loop not having run), not those of the last read.
    #[test]
    fn a_newly_revoked_provider_is_refused_on_route_before_its_advert_expires() {
        let w = world();
        let t = now();
        let rec_b = read_swarm(w.b.path(), &w.swarm).unwrap().unwrap();
        let keys = rec_b.swarm_keys().unwrap();
        let blob = advert_blob(w.a.path(), &w.swarm, &w.a_id, &["qwen3:8b"], t);
        let d = SwarmDirectory::new();
        d.set_records_dir(w.b.path().to_path_buf());
        apply_answer(w.b.path(), rec_b, &keys, &[blob], &d, t);
        assert_eq!(d.providers_for("qwen3:8b", t).len(), 1);
        // The owner revokes A; B takes the new list in (as its provider process would), and the
        // directory isn't told.
        crate::swarms::revoke_member(w.owner.path(), &w.swarm, &keypair_public_hex(&w.a_id.keypair).unwrap()).unwrap();
        let lists = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap().revocations.parts.clone();
        crate::swarms::apply_fetched_lists(w.b.path(), &w.swarm, &[], &lists).unwrap();
        let until = d.live(t).iter().map(|m| m.until_ms).max();
        assert!(until.is_none(), "refused at once");
        assert!(d.providers_for("qwen3:8b", t + 1).is_empty(), "though its advert lasts until {}", t + ADVERT_MAX_AGE_MS);
        assert!(d.provider_peer_ids(None, t).is_empty(), "nor let through the allowlist");
        assert_eq!(d.pinned_swarms("qwen3:8b"), vec![w.swarm.clone()], "still pinned: the request fails, it doesn't go elsewhere");
        // With no record to read, the lists the loop last saw.
        let d2 = SwarmDirectory::new();
        let rec_b = read_swarm(w.b.path(), &w.swarm).unwrap().unwrap();
        d2.set_swarm(&w.swarm, vec![SwarmModel { swarm_public_key: w.swarm.clone(), swarm_label: String::new(), provider_peer_id: w.a_id.libp2p_peer_id.to_string(), provider_key: keypair_public_hex(&w.a_id.keypair).unwrap(), model_id: "m".into(), until_ms: t + 60_000 }]);
        assert_eq!(d2.providers_for("m", t).len(), 1);
        d2.revoked_seen.write().unwrap().insert(w.swarm.clone(), rec_b.all_revoked());
        assert!(d2.providers_for("m", t).is_empty());
    }

    /// Fix plan D (D2): a member advertising a name outside the catalogue gets nothing routed, and the
    /// owner sees it proposed; added, it routes; removed, it unpins; an older catalogue is refused;
    /// conflicting declared digests split the pool, a declared and an undeclared one don't.
    #[test]
    fn only_catalogue_names_route_and_pins_follow_the_catalogue() {
        use openhydra_network::swarm_blob::{sign_advert_with_digests, CatalogueEntry};
        let w = world();
        let t = now();
        let blob_d = |dir: &std::path::Path, who: &Identity, model: &str, digest: &str| {
            let rec = read_swarm(dir, &w.swarm).unwrap().unwrap();
            let d: BTreeMap<String, String> = if digest.is_empty() { BTreeMap::new() } else { [(model.to_string(), digest.to_string())].into() };
            let ad = sign_advert_with_digests(&w.swarm, vec![model.to_string()], d, rec.provide_capable_credential().unwrap().clone(), t, &who.keypair).unwrap();
            seal_blob(&rec.swarm_keys().unwrap(), KIND_ADVERT, &who.libp2p_peer_id, t, &serde_json::to_vec(&ad).unwrap()).unwrap()
        };
        let rec_b = || read_swarm(w.b.path(), &w.swarm).unwrap().unwrap();
        let keys = rec_b().swarm_keys().unwrap();
        let d = SwarmDirectory::new();
        // A's advert names "public-x", not in the catalogue: nothing routed, nothing pinned.
        let x = blob_d(w.a.path(), &w.a_id, "public-x", "");
        apply_answer(w.b.path(), rec_b(), &keys, std::slice::from_ref(&x), &d, t);
        assert!(d.providers_for("public-x", t).is_empty());
        assert!(rec_b().pinned.get("public-x").is_none());
        // The owner, reading the same, sees it proposed.
        let rec_o = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap();
        apply_answer(w.owner.path(), rec_o, &rec_b().swarm_keys().unwrap(), std::slice::from_ref(&x), &SwarmDirectory::new(), t);
        assert_eq!(read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap().to_view().proposed_models, vec!["public-x".to_string()]);
        let cat_before = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap().catalogue.unwrap();
        // The owner adds it: once B has the new catalogue, it routes and is pinned.
        crate::swarms::catalogue_change(w.owner.path(), &w.swarm, vec![CatalogueEntry { name: "public-x".into(), canonical_id: String::new(), digest: String::new() }], &[], t).unwrap();
        let cat = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap().catalogue.unwrap();
        assert!(read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap().to_view().proposed_models.is_empty(), "no longer proposed");
        assert!(crate::swarms::apply_catalogue(w.b.path(), &w.swarm, &cat));
        apply_answer(w.b.path(), rec_b(), &keys, std::slice::from_ref(&x), &d, t);
        assert_eq!(d.providers_for("public-x", t).len(), 1);
        assert!(rec_b().pinned.contains_key("public-x"));
        // An older catalogue, genuinely signed (the one before), is refused; so is one a member
        // signed itself, though newer.
        assert!(!crate::swarms::apply_catalogue(w.b.path(), &w.swarm, &cat_before));
        let (_, stranger) = openhydra_network::membership::generate_group_keypair_hex().unwrap();
        let forged = openhydra_network::swarm_blob::sign_catalogue(openhydra_network::swarm_blob::SwarmCatalogue { version: cat.version + 10, ..cat.clone() }, &stranger).unwrap();
        assert!(!crate::swarms::apply_catalogue(w.b.path(), &w.swarm, &forged));
        assert_eq!(rec_b().catalogue.unwrap().version, cat.version);
        // Removed: unpinned, not routed.
        crate::swarms::catalogue_change(w.owner.path(), &w.swarm, vec![], &["public-x".to_string()], t).unwrap();
        let cat2 = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap().catalogue.unwrap();
        assert!(cat2.version > cat.version);
        assert!(crate::swarms::apply_catalogue(w.b.path(), &w.swarm, &cat2));
        apply_answer(w.b.path(), rec_b(), &keys, std::slice::from_ref(&x), &d, t);
        assert!(d.providers_for("public-x", t).is_empty());
        assert!(rec_b().pinned.get("public-x").is_none(), "unpinned");

        // Digests, on "m": A declares d1, a third provider C declares d2 — they split; with only
        // A (d1) and C (undeclared), one pool.
        let c_dir = tempfile::tempdir().unwrap();
        let c = id();
        let req = build_enrollment_request(&c, &w.swarm, "c", t).unwrap();
        let ok = approve_member(w.owner.path(), &w.swarm, &req.magnet, "c", 3600, t).unwrap();
        accept_credential(c_dir.path(), &c, &ok.magnet, "", t).unwrap();
        let (a1, c2, cu) = (blob_d(w.a.path(), &w.a_id, "m", "sha256:d1"), blob_d(c_dir.path(), &c, "m", "sha256:d2"), blob_d(c_dir.path(), &c, "m", ""));
        let d2 = SwarmDirectory::new();
        apply_answer(w.b.path(), rec_b(), &keys, &[a1.clone(), c2], &d2, t);
        assert_eq!(d2.providers_for("m", t).len(), 1, "conflicting digests: split");
        let d3 = SwarmDirectory::new();
        apply_answer(w.b.path(), rec_b(), &keys, &[a1, cu], &d3, t);
        assert_eq!(d3.providers_for("m", t).len(), 2, "declared and undeclared: one pool");
    }

    #[test]
    fn a_busy_owner_is_asked_again_only_after_the_time_it_gave() {
        assert_eq!(EnrollBackoff::wait_for(Some(1), 0.0), Duration::from_secs(5));
        assert_eq!(EnrollBackoff::wait_for(None, 0.0), Duration::from_secs(5));
        assert_eq!(EnrollBackoff::wait_for(Some(60), 0.0), Duration::from_secs(60));
        assert_eq!(EnrollBackoff::wait_for(Some(86_400), 0.0), Duration::from_secs(300));
        assert_eq!(EnrollBackoff::wait_for(Some(60), 1.0), Duration::from_secs(75));
        let mut b = EnrollBackoff::default();
        let t0 = Instant::now();
        assert!(b.ready("s1", t0));
        b.busy("s1", Some(30), t0);
        assert!(!b.ready("s1", t0 + Duration::from_secs(29)));
        assert!(b.ready("s2", t0), "another swarm's owner is asked as usual");
        assert!(b.ready("s1", t0 + Duration::from_secs(38)), "within 30 s plus a quarter");
    }

    /// Fix plan B and C: the owner's lists are sealed whole when they fit (1,000 revoked keys: four
    /// parts, each in a blob of its own; the newest 32 key sets); key sets that don't fit shrink to
    /// the newest that do, and what was cut shows in the owner's app; once everything fits again,
    /// the note goes.
    #[test]
    fn what_doesnt_fit_is_reported_and_the_key_sets_shrink_to_fit() {
        use openhydra_network::keyset::{sign_keyset_with_secret_hex, IssuingKey, KeySet};
        let w = world();
        let owner_id = id();
        let many: Vec<String> = (0..1000).map(|i| format!("{:064x}", i + 1)).collect();
        revoke_members(w.owner.path(), &w.swarm, &many).unwrap();
        let mut rec = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap();
        let keys = rec.swarm_keys().unwrap();
        let (blobs, problem) = sealed_lists(&keys, &owner_id, &rec, now());
        assert_eq!(problem, None);
        assert_eq!(blobs.iter().filter(|b| b.kind == KIND_REVOCATIONS).count(), 4);
        // A member takes them all from the blobs.
        let rec_b = read_swarm(w.b.path(), &w.swarm).unwrap().unwrap();
        let rec_b = absorb(w.b.path(), rec_b, &keys, &blobs);
        assert!(many.iter().all(|k| rec_b.revocations.revoked().contains(k)));

        // 40 key sets of 30 fresh issuing keys each: the newest 32 don't fit one blob.
        let secret = rec.group_secret_key.clone().unwrap();
        let mut chain = KeyChain::default();
        for v in 1..=40u64 {
            let mut set = KeySet::new(&w.swarm, v, 1_000 + v);
            for _ in 0..30 {
                set.keys.push(IssuingKey { public_key: keypair_public_hex(&id().keypair).unwrap(), not_before: 0, not_after: u64::MAX / 2, retired_at: 0, label: String::new() });
            }
            chain.add(&w.swarm, &sign_keyset_with_secret_hex(set, &secret).unwrap()).unwrap();
        }
        rec.keychain = chain;
        let (blobs, problem) = sealed_lists(&keys, &owner_id, &rec, now());
        let sets = blobs.iter().find(|b| b.kind == KIND_KEYSET).expect("the newest that fit still go");
        let sent: KeyChain = serde_json::from_slice(&unpack(&open_blob(&keys, sets).unwrap()).unwrap()).unwrap();
        assert!(sent.sets.len() < MAX_PUBLISHED_SETS && !sent.sets.is_empty());
        assert_eq!(sent.sets.last().unwrap().version, 40, "the newest");
        let problem = problem.expect("the cut is reported");
        assert!(problem.contains(&format!("newest {}", sent.sets.len())), "{problem}");
        // It shows in the owner's app, and goes once everything fits.
        crate::swarms::note_publish_problem(w.owner.path(), &w.swarm, Some(&problem));
        let view = |d: &std::path::Path| list_swarms(d).unwrap().into_iter().find(|v| v.swarm_public_key == w.swarm).unwrap();
        assert_eq!(view(w.owner.path()).publish_problem.as_deref(), Some(problem.as_str()));
        crate::swarms::note_publish_problem(w.owner.path(), &w.swarm, None);
        assert_eq!(view(w.owner.path()).publish_problem, None);
    }

    /// Phase 3 (Sam, 2 Dec 2026): an owner's refusal to renew shows as a neutral line with its reason
    /// (cleaned and cut short), never as "stranded"; a later renewal clears it.
    #[test]
    fn a_declined_renewal_shows_the_owners_reason_until_one_succeeds() {
        use openhydra_network::swarm_enroll::{sign_renew, EnrollStatus};
        let w = world();
        let view = || list_swarms(w.a.path()).unwrap().into_iter().find(|v| v.swarm_public_key == w.swarm).unwrap();
        assert_eq!(view().renew_declined, None);
        let t = now();
        crate::swarms::note_renew_refused(w.a.path(), &w.swarm, t, "this membership isn't renewed:\u{1b}[31m ask the owner");
        let v = view();
        assert_eq!(v.renew_declined.as_deref(), Some("this membership isn't renewed:[31m ask the owner"));
        assert!(!v.stranded);
        crate::swarms::note_renew_refused(w.a.path(), &w.swarm, t, &"x".repeat(5_000));
        assert_eq!(view().renew_declined.unwrap().len(), 200);
        crate::swarms::note_renew_refused(w.a.path(), &w.swarm, t, "");
        assert_eq!(view().renew_declined.as_deref(), Some("no reason given"));
        // Renewed: the line goes.
        let rec = read_swarm(w.a.path(), &w.swarm).unwrap().unwrap();
        let cred = rec.credential.clone().unwrap();
        let r = handle_enroll(w.owner.path(), sign_renew(cred, "owner-node", t + 5, &w.a_id.keypair).unwrap(), "owner-node", &w.a_id.libp2p_peer_id.to_string(), t + 5);
        assert_eq!(r.status, EnrollStatus::Approved, "{}", r.message);
        store_online_credentials(w.a.path(), &w.swarm, &r.credentials, r.keychain.as_ref(), &[&w.a_id], "", t + 6).unwrap();
        assert_eq!(view().renew_declined, None);
        // The owner never shows one.
        assert!(list_swarms(w.owner.path()).unwrap().iter().all(|v| v.renew_declined.is_none()));
    }

    /// Fix plan I (D5, Sam 3 Dec): the recovery tag. A member takes the recovery secret only from the
    /// root's notice; under the recovery tag it takes only root-signed control blobs: a list is taken,
    /// an epoch notice moves it to renew (16 behind: not stranded; 17: stranded, as anywhere else);
    /// adverts and catalogues there, and notices signed by anyone but the root, are dropped. An idle
    /// gateway watches the tag.
    #[test]
    fn a_member_takes_only_root_signed_control_blobs_under_the_recovery_tag() {
        use openhydra_network::swarm_blob::{recovery_keys, sign_catalogue};
        let w = world();
        let t = now();
        let dir = SwarmDirectory::new();
        let o = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap();
        let root = crate::swarms::current_root_secret(&o).unwrap().clone();
        let (_, other) = openhydra_network::membership::generate_group_keypair_hex().unwrap();
        let rs_hex = o.recovery_secret.clone().expect("made with the swarm");
        let rs: [u8; 32] = hex::decode(&rs_hex).unwrap().try_into().unwrap();
        let rec = read_swarm(w.a.path(), &w.swarm).unwrap().unwrap();
        let keys = rec.swarm_keys().unwrap();
        assert!(rec.recovery_secret.is_none() && member_recovery_keys(&rec).is_none());
        let peer = w.a_id.libp2p_peer_id;
        let notice = |by: &str| {
            let n = sign_recovery(RecoveryNotice { swarm_public_key: w.swarm.clone(), recovery_secret: rs_hex.clone(), issued_at_ms: t, signer_key: String::new(), signature: String::new() }, by).unwrap();
            seal_blob(&keys, KIND_RECOVERY, &peer, t, &serde_json::to_vec(&n).unwrap()).unwrap()
        };
        apply_answer(w.a.path(), rec, &keys, &[notice(&other)], &dir, t);
        assert!(read_swarm(w.a.path(), &w.swarm).unwrap().unwrap().recovery_secret.is_none(), "not the root's");
        apply_answer(w.a.path(), read_swarm(w.a.path(), &w.swarm).unwrap().unwrap(), &keys, &[notice(&root)], &dir, t);
        let rec = read_swarm(w.a.path(), &w.swarm).unwrap().unwrap();
        assert_eq!(rec.recovery_secret.as_deref(), Some(rs_hex.as_str()));
        let rk = member_recovery_keys(&rec).unwrap();
        assert_eq!(rk.tag, recovery_keys(&rs, &w.swarm).tag);
        assert!(watch_tags(std::slice::from_ref(&rec)).contains(&rk.tag), "an idle gateway watches it");
        assert!(member_recovery_keys(&o).is_none(), "an owner publishes there, doesn't read it");

        // Under the recovery tag: an advert and a newer catalogue (dropped), a forged epoch notice.
        let start = rec.secret_epoch;
        let max = crate::swarms::MAX_PREV_SECRETS as u32;
        let epoch = |e: u32, by: &str| {
            let n = sign_epoch_notice(EpochNotice { swarm_public_key: w.swarm.clone(), epoch: e, issued_at_ms: t, owner_peer_id: peer.to_string(), signer_key: String::new(), signature: String::new() }, by).unwrap();
            seal_blob(&rk, KIND_EPOCH, &peer, t, &serde_json::to_vec(&n).unwrap()).unwrap()
        };
        let ad = sign_advert(&w.swarm, vec!["m".into()], rec.provide_capable_credential().unwrap().clone(), t, &w.a_id.keypair).unwrap();
        let advert = seal_blob(&rk, KIND_ADVERT, &peer, t, &serde_json::to_vec(&ad).unwrap()).unwrap();
        let cat = rec.catalogue.clone().unwrap();
        let newer = sign_catalogue(SwarmCatalogue { version: cat.version + 5, entries: vec![openhydra_network::swarm_blob::CatalogueEntry { name: "sneaky".into(), canonical_id: String::new(), digest: String::new() }], signer_key: String::new(), signature: String::new(), ..cat.clone() }, &root).unwrap();
        let catalogue = seal_blob(&rk, KIND_CATALOGUE, &peer, t, &pack(&serde_json::to_vec(&newer).unwrap())).unwrap();
        let got = apply_recovery(w.a.path(), rec, Some(&rk), &[advert, catalogue, epoch(start + 1, &other)], t);
        assert_eq!(got.rekey_to, 0, "a notice not the root's");
        assert_eq!(got.catalogue.as_ref().unwrap().version, cat.version, "no catalogue from the recovery tag");
        assert!(listed_models(&got, &keys, &[], None, &dir, t).is_empty(), "no adverts from it");
        // The root's notices: 16 behind, it renews; 17, stranded, as under any tag.
        let got = apply_recovery(w.a.path(), got, Some(&rk), &[epoch(start + max, &root)], t);
        assert_eq!(got.rekey_to, start + max);
        assert!(!got.is_stranded());
        let got = apply_recovery(w.a.path(), got, Some(&rk), &[epoch(start + max + 1, &root)], t);
        assert!(got.is_stranded());
        // The owner's lists under it (sealed_lists adds the catalogue: dropped): a revocation taken.
        let bk = keypair_public_hex(&w.b_id.keypair).unwrap();
        crate::swarms::revoke_member(w.owner.path(), &w.swarm, &bk).unwrap();
        let (lists, _) = sealed_lists(&rk, &w.a_id, &read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap(), t);
        assert!(lists.iter().any(|b| b.kind == KIND_CATALOGUE));
        let got = apply_recovery(w.a.path(), got, Some(&rk), &lists, t);
        assert!(got.all_revoked().contains(&bk.to_ascii_lowercase()), "the list, from the recovery tag");
        assert_eq!(got.catalogue.as_ref().unwrap().version, cat.version);
    }

    /// Fix plan B (Sam, 2 Dec 2026): a member is "stranded: re-join" only when renewing can't bring
    /// it back: more than [`crate::swarms::MAX_PREV_SECRETS`] secrets behind. 1 to 16 behind with the
    /// owner away (its renewal refused or unanswered, its held adverts expired, nothing readable), it
    /// retries quietly.
    #[test]
    fn a_member_is_stranded_only_when_it_cant_catch_up() {
        let w = world();
        let mut rec = read_swarm(w.a.path(), &w.swarm).unwrap().unwrap();
        assert!(!rec.is_stranded());
        let max = crate::swarms::MAX_PREV_SECRETS as u32;
        // The owner offline: nothing readable for an hour, a renewal refused, and the adverts it held
        // expired. Anywhere from 1 to 16 behind: not stranded.
        let t = now();
        let dir = SwarmDirectory::new();
        rec.nothing_since = t - 2 * 3_600_000;
        rec.renew_refused_at = t;
        for behind in 1..=max {
            rec.rekey_to = rec.secret_epoch + behind;
            assert!(listed_models(&rec, &rec.swarm_keys().unwrap(), &[], None, &dir, t + ADVERT_MAX_AGE_MS + 1).is_empty());
            assert!(!rec.is_stranded() && !rec.to_view().stranded, "{behind} behind");
        }
        // One more than the owner keeps: renewing can't help, stranded whatever else.
        rec.rekey_to = rec.secret_epoch + max + 1;
        assert!(rec.is_stranded());
        assert!(rec.to_view().stranded);
        rec.renew_refused_at = 0;
        rec.nothing_since = 0;
        assert!(rec.is_stranded());
        // The owner is never stranded.
        let owner = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap();
        assert!(!owner.is_stranded() && !owner.to_view().stranded);
    }

    /// Fix plan B: a member puts its lists up again only when the answer lacked its version, and
    /// never under an old tag (behind on the secret).
    #[test]
    fn a_member_reuploads_only_what_was_missing_and_only_under_the_current_tag() {
        use openhydra_network::swarm_blob::seal_blob_part;
        let w = world();
        revoke_member(w.owner.path(), &w.swarm, &format!("{:064x}", 7)).unwrap();
        let list = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap().revocations.parts;
        let keys = read_swarm(w.a.path(), &w.swarm).unwrap().unwrap().swarm_keys().unwrap();
        let blob = seal_blob_part(&keys, KIND_REVOCATIONS, 0, 1, &id().libp2p_peer_id, now(), &pack(&serde_json::to_vec(&list[0]).unwrap())).unwrap();
        let rec = absorb(w.a.path(), read_swarm(w.a.path(), &w.swarm).unwrap().unwrap(), &keys, &[blob]);
        let v = rec.revocations.version();
        assert!(v > 0);
        assert!(member_reuploads(&rec, v - 1, 0), "the answer lacked our version");
        assert!(!member_reuploads(&rec, v, 0), "it had it");
        let mut behind = rec.clone();
        behind.rekey_to = behind.secret_epoch + 1;
        assert!(!member_reuploads(&behind, 0, 0), "never under an old tag");
        let owner = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap();
        assert!(!member_reuploads(&owner, 0, 0), "the owner puts its own up anyway");
    }
}
