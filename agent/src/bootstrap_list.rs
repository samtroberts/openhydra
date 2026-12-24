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

//! Fetching and keeping the signed list of OpenHydra's bootstraps (bootstrap scaling plan, Phase 3;
//! 7 Dec 2026). The list itself, its checks and how a node uses it are in
//! [`openhydra_network::bootstrap_list`].
//!
//! A node starts from the last good copy it kept (`~/.openhydra/bootstrap-list.json`); with none
//! (its first start), it fetches the list once, waiting at most [`FIRST_FETCH_WAIT`], and otherwise
//! starts from the bootstraps built into this release. While it runs it checks for a newer list every
//! [`REFRESH_EVERY`] and keeps it: a newer list is used from the node's next start, not mid-run (a
//! node's bootstraps, relays and network id are set as it starts). Never on a private deployment
//! (unless it asks for the deposit check alone: [`watch_for_deposits`]).
//!
//! **The deposit gate (payment-channels Mainnet Beta, Phase 3; 23 Dec 2026).** The same list carries
//! the stop switch and an expiry ([`openhydra_network::bootstrap_list::DepositControls`]). Unlike the
//! bootstraps, these act mid-run: every check feeds [`DepositGate`], and
//! [`deposit_check`] (through [`crate::paychan::pin::deposits_allowed`]) allows a new mainnet deposit
//! only when, in this process,
//! - the list was fetched or revalidated (a 304 to its ETag) successfully within
//!   [`DEPOSITS_NEED_CHECK_WITHIN`] (24 hours); checks run every [`REFRESH_EVERY`] (45 minutes,
//!   jittered to 36–54), sooner after a failure, and at once when a deposit finds the list not fresh;
//! - the newest list held is signed for deposits until a time still to come (at most 30 days after it
//!   was issued; a list with no expiry allows none);
//! - and it doesn't carry the stop flag.
//!
//! Devnet deposits look only at the devnet stop flag of the newest list held (none held: allowed),
//! so devnet keeps working while nothing is published. Exits are never gated.
//!
//! What freshness can and can't prove: a 304 is not signed, so whoever answers for
//! dl.openhydra.co (the CDN, or anyone able to pass for it over TLS) could keep a node "fresh" on an
//! old list, or replay an older signed list. The 30-day expiry bounds that; the stop flag reaches a
//! node within one check of its being published, unless that answer is withheld.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use openhydra_network::bootstrap_list::{self, BootstrapList, DepositControls, MAX_LIST_BYTES};

use crate::tokenizer_index::{read_capped, write_atomic};

/// Where nodes fetch the list from: the download bucket, published by
/// `.github/workflows/bootstrap-list.yml` from `agent/data/bootstrap-list.json`.
pub const DEFAULT_URL: &str = "https://dl.openhydra.co/bootstraps/index.json";

/// The oldest list this build accepts, cached or fetched. Signing a list that drops a bootstrap
/// (one retired, or worse, compromised) should raise this in the same commit, so a release made after
/// it can't be handed the older list that still names it.
pub const MIN_SEQUENCE: u64 = 1;

/// How often a running node checks for a newer list (a conditional request): 45 minutes, so the
/// stop switch reaches it within an hour (every wait is jittered by a fifth: 36–54 minutes). Was 6
/// hours before the deposit gate.
pub const REFRESH_EVERY: Duration = Duration::from_secs(45 * 60);
/// How long a node's first start (no list kept yet) waits for the list before starting from the
/// built-in bootstraps.
pub const FIRST_FETCH_WAIT: Duration = Duration::from_secs(3);

/// The file the last good list is kept in.
pub fn cache_path() -> PathBuf {
    crate::tokenizer_index::openhydra_dir().join("bootstrap-list.json")
}

/// [`load_cached`], with the deposit controls signed with it; quietly None when there is none.
fn load_cached_with_controls(path: &Path, pinned: &str) -> Option<(BootstrapList, DepositControls)> {
    let text = std::fs::read_to_string(path).ok()?;
    let (list, controls) = bootstrap_list::verify_with_controls(&text, pinned).ok()?;
    current_enough(list).ok().map(|l| (l, controls))
}

/// The list kept at `path`, if it verifies against `pinned` and isn't older than [`MIN_SEQUENCE`].
pub fn load_cached(path: &Path, pinned: &str) -> Option<BootstrapList> {
    let text = std::fs::read_to_string(path).ok()?;
    match bootstrap_list::verify(&text, pinned).and_then(current_enough) {
        Ok(l) => Some(l),
        Err(e) => {
            tracing::warn!(error = %e, path = %path.display(), "ignoring the kept bootstrap list");
            None
        }
    }
}

fn current_enough(list: BootstrapList) -> Result<BootstrapList, String> {
    if list.sequence < MIN_SEQUENCE {
        return Err(format!("bootstrap list #{} is older than this release accepts (#{MIN_SEQUENCE} or newer)", list.sequence));
    }
    Ok(list)
}

/// The list committed with this release (`agent/data/bootstrap-list.json`, what
/// `.github/workflows/bootstrap-list.yml` publishes), signed with the pinned key.
pub const EMBEDDED: &str = include_str!("../data/bootstrap-list.json");

/// [`EMBEDDED`], if it verifies against `pinned` and isn't older than [`MIN_SEQUENCE`].
pub fn embedded(pinned: &str) -> Option<BootstrapList> {
    match bootstrap_list::verify(EMBEDDED, pinned).and_then(current_enough) {
        Ok(l) => Some(l),
        Err(e) => {
            tracing::warn!(error = %e, "the bootstrap list built into this release doesn't verify");
            None
        }
    }
}

/// Review 7 Dec (A3): the list a private or fenced node keeps away from: of `kept` (the cached list,
/// already verified) and the one built into this release, the newer. Nothing is fetched.
pub fn list_to_keep_away_from(kept: Option<BootstrapList>, pinned: &str) -> Option<BootstrapList> {
    match (kept, embedded(pinned)) {
        (Some(k), Some(e)) => Some(if e.sequence > k.sequence { e } else { k }),
        (k, e) => k.or(e),
    }
}

/// Review 7 Dec (A3): on a private or fenced node (or in a process that runs no node, the desktop
/// app), count the bootstraps of [`list_to_keep_away_from`] as OpenHydra's for keeping away from them
/// only ([`bootstrap_list::set_fence_only`]): never as its bootstraps, never fetched. Returns the
/// sequence used; on any error, logs it and returns `None` (the built-in bootstraps stay fenced).
pub fn keep_away_from_known(kept: Option<BootstrapList>, pinned: &str) -> Option<u64> {
    let list = list_to_keep_away_from(kept, pinned)?;
    let seq = list.sequence;
    match bootstrap_list::set_fence_only(list) {
        Ok(()) => Some(seq),
        Err(e) => {
            tracing::warn!(error = %e, "bootstrap list not used to keep away from OpenHydra's bootstraps");
            None
        }
    }
}

/// How long [`offer`] waits for another process (the desktop runs a provider and a gateway on the
/// same cache) to finish writing the kept list.
const CACHE_LOCK_WAIT: Duration = Duration::from_secs(2);

/// Review 7 Dec (A1): an OS lock on `<cache>.lock` (`flock` on Unix, `LockFileEx` on Windows; the
/// standard library's `File::try_lock`), held while the kept list is read, compared and replaced,
/// and let go when the file is dropped or the process ends, however it ends. On a file system with
/// no locks (`Unsupported`), it goes on unlocked: the re-read in [`offer`] still holds, with the
/// moment between that read and the rename open to another process.
fn lock_cache(cache: &Path) -> Result<std::fs::File, String> {
    if let Some(dir) = cache.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(cache.with_extension("lock"))
        .map_err(|e| format!("couldn't lock the kept bootstrap list: {e}"))?;
    let deadline = std::time::Instant::now() + CACHE_LOCK_WAIT;
    loop {
        match f.try_lock() {
            Ok(()) => return Ok(f),
            Err(std::fs::TryLockError::WouldBlock) if std::time::Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            Err(std::fs::TryLockError::Error(e)) if e.kind() == std::io::ErrorKind::Unsupported => return Ok(f),
            Err(e) => return Err(format!("the kept bootstrap list is being written by another process: {e}")),
        }
    }
}

/// Adopt `published` if it verifies and is newer than `have` (a sequence) and than the list kept at
/// `cache` now: kept there (its ETag beside it). Returns the list when it was kept.
///
/// Review 7 Dec (A1): `have` is what this process loaded at start; another process with the same
/// cache (the desktop's provider and gateway) may have kept a newer list since, and a CDN edge can
/// still serve an older one. So the kept file is read again, under [`lock_cache`], and only a list
/// newer than it replaces it.
pub fn offer(published: &str, etag: Option<&str>, pinned: &str, have: u64, cache: &Path) -> Result<Option<BootstrapList>, String> {
    let list = current_enough(bootstrap_list::verify(published, pinned)?)?;
    if list.sequence <= have {
        return Ok(None);
    }
    let _lock = lock_cache(cache)?;
    let kept = std::fs::read_to_string(cache).ok().and_then(|t| bootstrap_list::verify(&t, pinned).ok());
    if kept.is_some_and(|k| list.sequence <= k.sequence) {
        return Ok(None);
    }
    write_atomic(cache, published.as_bytes()).map_err(|e| format!("couldn't keep the bootstrap list: {e}"))?;
    let _ = write_atomic(&cache.with_extension("etag"), etag.unwrap_or("").as_bytes());
    Ok(Some(list))
}

/// Fetch the list (conditionally, by the ETag kept beside `cache`) and adopt it if newer than `have`.
pub fn fetch(client: &reqwest::blocking::Client, url: &str, pinned: &str, have: u64, cache: &Path, wait: Option<Duration>) -> Result<Option<BootstrapList>, String> {
    if !crate::registry_client::registry_url_allowed(url) {
        return Err(format!("not fetching the bootstrap list over plain http: {url}"));
    }
    let mut req = client.get(url);
    if let Some(w) = wait {
        req = req.timeout(w);
    }
    if have > 0 {
        if let Some(tag) = std::fs::read_to_string(cache.with_extension("etag")).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
            req = req.header(reqwest::header::IF_NONE_MATCH, tag);
        }
    }
    let resp = req.send().map_err(|e| e.to_string())?;
    if resp.status() == reqwest::StatusCode::NOT_MODIFIED {
        return Ok(None);
    }
    if !resp.status().is_success() {
        return Err(format!("bootstrap list: HTTP {}", resp.status()));
    }
    let etag = resp.headers().get(reqwest::header::ETAG).and_then(|v| v.to_str().ok()).map(str::to_string);
    let body = read_capped(resp, MAX_LIST_BYTES as u64)?;
    let text = String::from_utf8(body).map_err(|_| "bootstrap list isn't UTF-8")?;
    offer(&text, etag.as_deref(), pinned, have, cache)
}

/// At start, before any node starts: use the kept list, or (none kept) one fetched within
/// [`FIRST_FETCH_WAIT`], as OpenHydra's bootstraps in this process
/// ([`bootstrap_list::set_signed`]); then keep checking for a newer one in the background. Returns
/// the sequence used (`None`: the built-in bootstraps).
pub fn start(url: &str, pinned: &str) -> Option<u64> {
    let cache = cache_path();
    let kept = load_cached(&cache, pinned);
    start_from(url, pinned, cache, kept)
}

thread_local! {
    /// Set by tests of commands that must not use the network (live run 10 Dec, defect 4).
    static NO_NETWORK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests: from now on, on this thread, starting to fetch the bootstrap list panics.
pub fn forbid_network_on_this_thread() {
    NO_NETWORK.with(|n| n.set(true));
}

/// [`start`] with the kept list already loaded (`kept`, from `cache`): the agent loads it first to
/// decide whether the node is on the public network at all (review 7 Dec, A2), and starts from that
/// same list.
pub fn start_from(url: &str, pinned: &str, cache: PathBuf, kept: Option<BootstrapList>) -> Option<u64> {
    assert!(!NO_NETWORK.with(|n| n.get()), "a command that starts no node fetched the bootstrap list from {url}");
    let (url2, pinned2, cache2) = (url.to_string(), pinned.to_string(), cache.clone());
    let had_kept = kept.is_some();
    let list = first_list(kept, FIRST_FETCH_WAIT, move || {
        crate::hf_tokenizer::download_client().and_then(|c| fetch(&c, &url2, &pinned2, 0, &cache2, Some(FIRST_FETCH_WAIT)))
    });
    let used = list.as_ref().map(|l| l.sequence);
    // The deposit gate: what was kept or fetched; a fetch just now (no list kept) counts as a check.
    let fetched_now = !had_kept && list.is_some();
    configure_watch(url, pinned, &cache);
    {
        let mut gate = lock_gate();
        if let Some((l, c)) = load_cached_with_controls(&cache, pinned) {
            gate.hold(&l, c);
        }
        if fetched_now {
            gate.checked_ok(Instant::now(), now_unix_ms());
        }
    }
    if let Some(l) = list {
        let (seq, n) = (l.sequence, l.bootstraps.len());
        match bootstrap_list::set_signed(l) {
            Ok(()) => eprintln!("openhydra-agent: OpenHydra's bootstraps from signed list #{seq} ({n})"),
            Err(e) => tracing::warn!(error = %e, "bootstrap list not used"),
        }
    }
    spawn_refresher(url.to_string(), pinned.to_string(), cache, used.unwrap_or(0));
    used
}

/// The list a node starts from: `kept` when there is one (nothing is fetched then); else what
/// `fetch` (the first fetch, on a thread of its own: the blocking client can't be made or dropped
/// inside an async runtime, and this may be called from one) brings within `wait` (and a little
/// more); else none (the built-in bootstraps).
fn first_list(
    kept: Option<BootstrapList>,
    wait: Duration,
    fetch: impl FnOnce() -> Result<Option<BootstrapList>, String> + Send + 'static,
) -> Option<BootstrapList> {
    if kept.is_some() {
        return kept;
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = std::thread::Builder::new().name("bootstrap-list-first".into()).spawn(move || {
        let _ = tx.send(fetch());
    });
    match rx.recv_timeout(wait + Duration::from_millis(500)) {
        Ok(Ok(Some(l))) => Some(l),
        Ok(Ok(None)) => None,
        Ok(Err(e)) => {
            tracing::info!(error = %e, "no bootstrap list yet; starting from the built-in bootstraps");
            None
        }
        Err(_) => {
            tracing::info!("bootstrap list not fetched in time; starting from the built-in bootstraps");
            None
        }
    }
}

/// When the first check comes after start (the first start fetched already).
const FIRST_CHECK_AFTER: Duration = Duration::from_secs(60);

/// Review 7 Dec (A4): `d`, 20% shorter to 20% longer by `r` in [0, 1] (0: 0.8 × `d`, 1: 1.2 × `d`),
/// so nodes restarted together (a release, an outage) don't all fetch at the same moments.
fn jittered(d: Duration, r: f64) -> Duration {
    d.mul_f64(0.8 + 0.4 * r.clamp(0.0, 1.0))
}

/// The wait before the next check after `failures` failed checks in a row, before jitter.
fn refresh_wait(failures: u32) -> Duration {
    match failures {
        0 => REFRESH_EVERY,
        1 => Duration::from_secs(5 * 60),
        n => crate::tokenizer_index::refresh_delay(n).min(REFRESH_EVERY),
    }
}

/// Check for a newer list every [`REFRESH_EVERY`] (sooner after a failure, as the seed list does),
/// keeping it for the next start. Every wait is [`jittered`].
fn spawn_refresher(url: String, pinned: String, cache: PathBuf, mut have: u64) {
    if REFRESHING.swap(true, std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    let _ = std::thread::Builder::new().name("bootstrap-list".into()).spawn(move || {
        let Ok(client) = crate::hf_tokenizer::download_client() else { return };
        let mut failures = 0u32;
        std::thread::sleep(jittered(FIRST_CHECK_AFTER, rand::random::<f64>()));
        loop {
            let result = fetch(&client, &url, &pinned, have, &cache, None);
            note_check(&mut lock_gate(), &result, &cache, &pinned, Instant::now(), now_unix_ms());
            match result {
                Ok(Some(l)) => {
                    failures = 0;
                    have = l.sequence;
                    tracing::info!(sequence = l.sequence, bootstraps = l.bootstraps.len(), "a newer bootstrap list was fetched; used from the next start");
                }
                Ok(None) => failures = 0,
                Err(e) => {
                    failures = failures.saturating_add(1);
                    tracing::debug!(error = %e, "bootstrap list not refreshed");
                }
            }
            std::thread::sleep(jittered(refresh_wait(failures), rand::random::<f64>()));
        }
    });
}


// ── The deposit gate: the stop switch and freshness ──

/// New mainnet deposits need a successful fetch or revalidation of the list this recently.
pub const DEPOSITS_NEED_CHECK_WITHIN: Duration = Duration::from_secs(24 * 60 * 60);
/// A deposit that finds the list not fresh checks it at once, at most this often...
const ON_DEMAND_EVERY: Duration = Duration::from_secs(60);
/// ...waiting at most this long for the answer.
const ON_DEMAND_WAIT: Duration = Duration::from_secs(5);

/// Which network a deposit is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepositNetwork {
    Mainnet,
    Devnet,
}

/// Why the signed list refuses a new deposit. [`std::fmt::Display`] is a clause for the user
/// ("New deposits are paused: …").
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ListRefusal {
    /// The newest list held carries the stop flag for this network.
    Stopped,
    /// No check of the list has succeeded in this process yet.
    NeverChecked,
    /// The last successful check was longer ago than [`DEPOSITS_NEED_CHECK_WITHIN`].
    Stale { checked_ago: Duration },
    /// Checked, but no verified list is held (none was ever kept).
    NoList,
    /// The list held was signed before lists carried an expiry.
    NoExpiry,
    /// The list held is past its expiry.
    Expired { ago: Duration },
    /// This process doesn't check the list ([`start_from`] or [`watch_for_deposits`] never ran).
    NotWatched,
}

impl ListRefusal {
    pub fn code(&self) -> &'static str {
        match self {
            ListRefusal::Stopped => "deposits_stopped",
            ListRefusal::NeverChecked => "list_not_checked",
            ListRefusal::Stale { .. } => "list_stale",
            ListRefusal::NoList => "list_missing",
            ListRefusal::NoExpiry => "list_no_expiry",
            ListRefusal::Expired { .. } => "list_expired",
            ListRefusal::NotWatched => "list_not_watched",
        }
    }
}

/// "3 minutes", "25 hours", "31 days".
fn span(d: Duration) -> String {
    let s = d.as_secs();
    let (n, unit) = if s < 2 * 3600 { (s / 60, "minute") } else if s < 3 * 86_400 { (s / 3600, "hour") } else { (s / 86_400, "day") };
    format!("{n} {unit}{}", if n == 1 { "" } else { "s" })
}

impl std::fmt::Display for ListRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ListRefusal::Stopped => write!(f, "OpenHydra has switched new deposits off for now"),
            ListRefusal::NeverChecked => write!(f, "OpenHydra's signed network list couldn't be checked yet (it is checked at least once a day before new deposits)"),
            ListRefusal::Stale { checked_ago } => write!(f, "OpenHydra's signed network list was last checked {} ago, and it must be checked at least once a day", span(*checked_ago)),
            ListRefusal::NoList => write!(f, "no signed network list from OpenHydra is available"),
            ListRefusal::NoExpiry => write!(f, "OpenHydra's signed network list is an older one with no expiry date"),
            ListRefusal::Expired { ago } => write!(f, "OpenHydra's signed network list expired {} ago", span(*ago)),
            ListRefusal::NotWatched => write!(f, "this device doesn't fetch OpenHydra's signed network list (a private network never does), and new mainnet deposits need it"),
        }
    }
}

/// The newest list this process holds, for deposits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HeldList {
    sequence: u64,
    issued_ms: u64,
    controls: DepositControls,
}

/// What this process knows about the list, for deposits: the newest verified list held and when a
/// check last succeeded. Pure: the clocks are passed in (tests use their own).
#[derive(Debug, Default)]
pub struct DepositGate {
    held: Option<HeldList>,
    /// The last successful check, on both clocks: the monotonic one doesn't run while a Mac sleeps,
    /// the wall clock can be set back; the list counts as checked as long ago as the later says.
    last_ok: Option<(Instant, u64)>,
    last_error: Option<String>,
}

impl DepositGate {
    pub const fn new() -> DepositGate {
        DepositGate { held: None, last_ok: None, last_error: None }
    }

    /// Hold `list` (verified) with its `controls`, unless a newer one is held: lists only move
    /// forward, so a stop is lifted only by a newer list, never by an older one replayed.
    pub fn hold(&mut self, list: &BootstrapList, controls: DepositControls) {
        if self.held.is_none_or(|h| list.sequence >= h.sequence) {
            self.held = Some(HeldList { sequence: list.sequence, issued_ms: list.issued_ms, controls });
        }
    }

    /// A check succeeded at `at` (monotonic) / `at_ms` (Unix ms): a verified list was fetched, or
    /// the one kept was revalidated.
    pub fn checked_ok(&mut self, at: Instant, at_ms: u64) {
        self.last_ok = Some(self.last_ok.map_or((at, at_ms), |(t, m)| (t.max(at), m.max(at_ms))));
        self.last_error = None;
    }

    /// A check failed (unreachable, an HTTP error, a list that doesn't verify).
    pub fn check_failed(&mut self, error: String) {
        self.last_error = Some(error);
    }

    /// The sequence of the list held.
    pub fn sequence(&self) -> Option<u64> {
        self.held.map(|h| h.sequence)
    }

    /// Whether a new deposit on `net` is allowed at `now` (monotonic) / `now_ms` (Unix ms, for the
    /// expiry). The stop flag first (it holds whatever the list's age), then, on mainnet, freshness,
    /// then the expiry.
    pub fn verdict(&self, net: DepositNetwork, now: Instant, now_ms: u64) -> Result<(), ListRefusal> {
        match net {
            DepositNetwork::Devnet => {
                if self.held.is_some_and(|h| h.controls.stop_devnet_deposits) {
                    return Err(ListRefusal::Stopped);
                }
                Ok(())
            }
            DepositNetwork::Mainnet => {
                if self.held.is_some_and(|h| h.controls.stop_mainnet_deposits) {
                    return Err(ListRefusal::Stopped);
                }
                let Some((ok, ok_ms)) = self.last_ok else { return Err(ListRefusal::NeverChecked) };
                let ago = now.saturating_duration_since(ok).max(Duration::from_millis(now_ms.saturating_sub(ok_ms)));
                if ago > DEPOSITS_NEED_CHECK_WITHIN {
                    return Err(ListRefusal::Stale { checked_ago: ago });
                }
                let h = self.held.ok_or(ListRefusal::NoList)?;
                let expiry = h.controls.expiry_ms(h.issued_ms).ok_or(ListRefusal::NoExpiry)?;
                if now_ms >= expiry {
                    return Err(ListRefusal::Expired { ago: Duration::from_millis(now_ms - expiry) });
                }
                Ok(())
            }
        }
    }

    /// Whether a check now could help: on mainnet, not fresh (never checked, or stale).
    fn wants_check(&self, net: DepositNetwork, now: Instant, now_ms: u64) -> bool {
        matches!(self.verdict(net, now, now_ms), Err(ListRefusal::NeverChecked | ListRefusal::Stale { .. }))
    }
}

/// Feed one check's `result` (from [`fetch`]) to `gate`. On success the list kept at `cache` is read
/// again for its controls (a 304 means it is current; another process may have kept a newer one than
/// this process fetched) and the check counts. A failure, including a list that doesn't verify,
/// counts as no check.
pub fn note_check(gate: &mut DepositGate, result: &Result<Option<BootstrapList>, String>, cache: &Path, pinned: &str, at: Instant, at_ms: u64) {
    match result {
        Ok(_) => {
            if let Some((l, c)) = load_cached_with_controls(cache, pinned) {
                gate.hold(&l, c);
            }
            gate.checked_ok(at, at_ms);
        }
        Err(e) => gate.check_failed(e.clone()),
    }
}

static GATE: Mutex<DepositGate> = Mutex::new(DepositGate::new());
static REFRESHING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAST_ON_DEMAND: Mutex<Option<Instant>> = Mutex::new(None);

/// Where this process checks the list (set by [`start_from`] or [`watch_for_deposits`]).
#[derive(Debug)]
struct Watch {
    url: String,
    pinned: String,
    cache: PathBuf,
}

static WATCH: OnceLock<Watch> = OnceLock::new();

fn lock_gate() -> std::sync::MutexGuard<'static, DepositGate> {
    GATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn configure_watch(url: &str, pinned: &str, cache: &Path) {
    let _ = WATCH.set(Watch { url: url.to_string(), pinned: pinned.to_string(), cache: cache.to_path_buf() });
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// For a process that doesn't start from the signed list ([`start_from`]) but takes mainnet
/// deposits: a private or fenced deployment, or a process that runs no node. Checks the list at
/// `url` every [`REFRESH_EVERY`] for the deposit gate only (it never becomes this process's
/// bootstraps; a newer list is still kept at `cache`). This contacts `url` (dl.openhydra.co), which
/// a private deployment otherwise never does: without it, its new mainnet deposits are refused
/// ([`ListRefusal::NotWatched`]). Nothing happens if this process already checks the list.
pub fn watch_for_deposits(url: &str, pinned: &str, cache: PathBuf) {
    configure_watch(url, pinned, &cache);
    let kept = load_cached_with_controls(&cache, pinned);
    let have = kept.as_ref().map_or(0, |(l, _)| l.sequence);
    if let Some((l, c)) = kept {
        lock_gate().hold(&l, c);
    }
    spawn_refresher(url.to_string(), pinned.to_string(), cache, have);
}

/// Check the list now, on a thread of its own (the blocking client can't be made or dropped inside
/// an async runtime), waiting at most `wait` for it; the gate is fed either way.
fn check_now(w: &'static Watch, wait: Duration) {
    let have = lock_gate().sequence().unwrap_or(0);
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = std::thread::Builder::new().name("bootstrap-list-now".into()).spawn(move || {
        let result = crate::hf_tokenizer::download_client().and_then(|c| fetch(&c, &w.url, &w.pinned, have, &w.cache, Some(wait)));
        note_check(&mut lock_gate(), &result, &w.cache, &w.pinned, Instant::now(), now_unix_ms());
        let _ = tx.send(());
    });
    let _ = rx.recv_timeout(wait + Duration::from_millis(500));
}

/// Whether the signed list allows a new deposit on `net` now (see the module notes). On mainnet,
/// a list that isn't fresh is checked at once (at most once a minute, waiting at most 5 seconds)
/// before refusing. Exits never ask this.
pub fn deposit_check(net: DepositNetwork) -> Result<(), ListRefusal> {
    #[cfg(test)]
    {
        if let Some(v) = testing::verdict_on_this_thread() {
            return v;
        }
    }
    let verdict = || lock_gate().verdict(net, Instant::now(), now_unix_ms());
    let now = Instant::now();
    if !lock_gate().wants_check(net, now, now_unix_ms()) {
        return verdict();
    }
    let Some(w) = WATCH.get() else { return Err(ListRefusal::NotWatched) };
    let due = {
        let mut last = LAST_ON_DEMAND.lock().unwrap_or_else(|e| e.into_inner());
        let due = last.is_none_or(|t| now.saturating_duration_since(t) >= ON_DEMAND_EVERY);
        if due {
            *last = Some(now);
        }
        due
    };
    if due {
        check_now(w, ON_DEMAND_WAIT);
    }
    verdict()
}

/// Test-only hooks (test plan §3.0: the stop switch is injectable in `#[cfg(test)]` code only).
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        static VERDICT: RefCell<Option<Result<(), ListRefusal>>> = const { RefCell::new(None) };
    }

    /// On this thread, [`deposit_check`] answers `v` (None: the real gate). A chain test that serves
    /// its own list builds a [`DepositGate`] with its own clock and sets its verdicts here.
    pub(crate) fn set_verdict_on_this_thread(v: Option<Result<(), ListRefusal>>) {
        VERDICT.with(|x| *x.borrow_mut() = v);
    }

    pub(crate) fn verdict_on_this_thread() -> Option<Result<(), ListRefusal>> {
        VERDICT.with(|x| x.borrow().clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::SigningKey;
    use openhydra_network::bootstrap_list::{sign, Bootstrap, FORMAT};

    fn key() -> SigningKey {
        SigningKey::from_bytes(&[5; 32])
    }

    fn pinned() -> String {
        hex::encode(key().verifying_key().to_bytes())
    }

    fn list(seq: u64) -> BootstrapList {
        let pid = "12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb";
        BootstrapList {
            format: FORMAT,
            sequence: seq,
            issued_ms: 1,
            bootstraps: vec![Bootstrap { peer_id: pid.into(), addrs: vec![format!("/ip4/45.79.190.172/tcp/4001/p2p/{pid}")], region: "us".into(), label: "us".into() }],
        }
    }

    #[test]
    fn only_a_newer_verified_list_is_kept_and_loaded() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("bootstrap-list.json");
        assert!(load_cached(&cache, &pinned()).is_none(), "nothing kept yet");
        let two = sign(&list(2), &key()).unwrap();
        assert_eq!(offer(&two, Some("\"e2\""), &pinned(), 0, &cache).unwrap().map(|l| l.sequence), Some(2));
        assert_eq!(load_cached(&cache, &pinned()).map(|l| l.sequence), Some(2));
        assert_eq!(std::fs::read_to_string(cache.with_extension("etag")).unwrap(), "\"e2\"");
        // Not newer: not kept.
        let one = sign(&list(1), &key()).unwrap();
        assert_eq!(offer(&one, None, &pinned(), 2, &cache).unwrap(), None);
        assert_eq!(load_cached(&cache, &pinned()).map(|l| l.sequence), Some(2));
        // Another key's: refused, and the kept one stays.
        let theirs = sign(&list(9), &SigningKey::from_bytes(&[6; 32])).unwrap();
        assert!(offer(&theirs, None, &pinned(), 2, &cache).is_err());
        assert_eq!(load_cached(&cache, &pinned()).map(|l| l.sequence), Some(2));
        // A kept file that no longer verifies (another key pinned) is ignored, not trusted.
        assert!(load_cached(&cache, &hex::encode(SigningKey::from_bytes(&[6; 32]).verifying_key().to_bytes())).is_none());
    }

    /// The list committed with this release (what the workflow publishes) verifies against the key
    /// this build pins and isn't older than MIN_SEQUENCE.
    #[test]
    fn the_committed_list_verifies_against_the_pinned_key() {
        let list = bootstrap_list::verify(EMBEDDED, crate::tokenizer_index::PINNED_INDEX_KEY).unwrap();
        assert!(list.sequence >= MIN_SEQUENCE);
        assert!(list.bootstraps.iter().all(|b| !b.region.is_empty()));
        assert_eq!(embedded(crate::tokenizer_index::PINNED_INDEX_KEY), Some(list));
        assert_eq!(embedded(&pinned()), None, "another key pinned: the built-in list isn't trusted");
    }

    /// Review 7 Dec (A1): another process with the same cache (the desktop's provider and gateway)
    /// kept #5; this one loaded #1 at start and is served #4 by a stale CDN edge. #4 is newer than
    /// what this process has, not than the file: it must not replace #5.
    #[test]
    fn a_list_older_than_the_kept_file_is_not_written_whatever_this_process_had() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("bootstrap-list.json");
        let five = sign(&list(5), &key()).unwrap();
        assert!(offer(&five, Some("\"e5\""), &pinned(), 0, &cache).unwrap().is_some());
        let four = sign(&list(4), &key()).unwrap();
        assert_eq!(offer(&four, Some("\"e4\""), &pinned(), 1, &cache).unwrap(), None);
        assert_eq!(load_cached(&cache, &pinned()).map(|l| l.sequence), Some(5));
        assert_eq!(std::fs::read_to_string(cache.with_extension("etag")).unwrap(), "\"e5\"", "the ETag stays the kept list's");
        // The same sequence is not newer either; a higher one is.
        assert_eq!(offer(&five, None, &pinned(), 1, &cache).unwrap(), None);
        let six = sign(&list(6), &key()).unwrap();
        assert_eq!(offer(&six, None, &pinned(), 1, &cache).unwrap().map(|l| l.sequence), Some(6));
        // A kept file that doesn't verify (damaged) doesn't hold a newer list back.
        std::fs::write(&cache, "not a list").unwrap();
        assert_eq!(offer(&four, None, &pinned(), 1, &cache).unwrap().map(|l| l.sequence), Some(4));
    }

    /// Review 7 Dec (A1): while another process holds the cache's lock, nothing is written (the
    /// refresher tries again later); once it is let go, the list is kept.
    #[test]
    fn the_kept_list_is_replaced_only_under_its_lock() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("bootstrap-list.json");
        let held = lock_cache(&cache).unwrap();
        let two = sign(&list(2), &key()).unwrap();
        let err = offer(&two, None, &pinned(), 0, &cache).unwrap_err();
        assert!(err.contains("another process"), "{err}");
        assert!(load_cached(&cache, &pinned()).is_none());
        drop(held);
        assert_eq!(offer(&two, None, &pinned(), 0, &cache).unwrap().map(|l| l.sequence), Some(2));
    }

    /// Review 7 Dec (A3): a private or fenced node keeps away from the newer of the kept list and the
    /// one built into this release; with neither verifying, none.
    #[test]
    fn a_private_node_keeps_away_from_the_newer_of_the_kept_and_built_in_lists() {
        let real = crate::tokenizer_index::PINNED_INDEX_KEY;
        let built_in = embedded(real).unwrap();
        assert_eq!(list_to_keep_away_from(None, real), Some(built_in.clone()), "nothing kept: the built-in list");
        let mut newer = built_in.clone();
        newer.sequence += 1;
        assert_eq!(list_to_keep_away_from(Some(newer.clone()), real), Some(newer), "a newer kept list");
        let mut older = built_in.clone();
        older.sequence = 0;
        assert_eq!(list_to_keep_away_from(Some(older), real), Some(built_in), "a kept list older than this release's");
        assert_eq!(list_to_keep_away_from(None, &pinned()), None, "the built-in list doesn't verify against another key");
        assert_eq!(list_to_keep_away_from(Some(list(3)), &pinned()).map(|l| l.sequence), Some(3));
    }

    /// Review 7 Dec (A4): every wait is 0.8 to 1.2 times its base.
    #[test]
    fn refresh_waits_are_jittered_within_a_fifth() {
        let base = Duration::from_secs(1000);
        assert_eq!(jittered(base, 0.0), Duration::from_secs(800));
        assert_eq!(jittered(base, 0.5), base);
        assert_eq!(jittered(base, 1.0), Duration::from_secs(1200));
        assert_eq!(jittered(base, -3.0), Duration::from_secs(800), "out of range: clamped");
        assert_eq!(jittered(base, 7.0), Duration::from_secs(1200));
        for _ in 0..1000 {
            let w = jittered(REFRESH_EVERY, rand::random::<f64>());
            assert!(w >= REFRESH_EVERY.mul_f64(0.8) && w <= REFRESH_EVERY.mul_f64(1.2));
        }
        assert_eq!(refresh_wait(0), REFRESH_EVERY);
        assert_eq!(refresh_wait(1), Duration::from_secs(300));
        assert_eq!(refresh_wait(2), Duration::from_secs(900));
        assert_eq!(refresh_wait(3), Duration::from_secs(45 * 60), "an hour, capped at REFRESH_EVERY");
        // The stop switch's poll: every 30 to 60 minutes, jitter included.
        assert!(REFRESH_EVERY.mul_f64(0.8) >= Duration::from_secs(30 * 60) && REFRESH_EVERY.mul_f64(1.2) <= Duration::from_secs(60 * 60));
        assert!(refresh_wait(9) <= REFRESH_EVERY);
    }

    /// Review 7 Dec (A5): with a list kept, a start fetches nothing; with none, a source that never
    /// answers is given up on within the wait (and a little more), the node starting from the
    /// built-in bootstraps.
    #[test]
    fn a_start_fetches_only_without_a_kept_list_and_gives_up_in_time() {
        let fetched = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let f = fetched.clone();
        let got = first_list(Some(list(3)), Duration::from_millis(100), move || {
            f.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(Some(list(9)))
        });
        assert_eq!(got.map(|l| l.sequence), Some(3));
        std::thread::sleep(Duration::from_millis(50));
        assert!(!fetched.load(std::sync::atomic::Ordering::SeqCst), "a kept list: nothing fetched");
        // A source that never answers.
        let started = std::time::Instant::now();
        let got = first_list(None, Duration::from_millis(100), || {
            std::thread::sleep(Duration::from_secs(30));
            Ok(Some(list(9)))
        });
        assert_eq!(got, None);
        assert!(started.elapsed() < Duration::from_millis(1500), "gave up after {:?}", started.elapsed());
        // One that answers in time; one that fails.
        assert_eq!(first_list(None, Duration::from_millis(100), || Ok(Some(list(4)))).map(|l| l.sequence), Some(4));
        assert_eq!(first_list(None, Duration::from_millis(100), || Err("HTTP 404".into())), None);
    }

    // ── The deposit gate (test plan §3.15: `list_freshness_*`) ──

    const HOUR: Duration = Duration::from_secs(3600);
    const DAY_MS: u64 = 24 * 3600 * 1000;
    /// A wall-clock start: 23 Dec 2026.
    const W0: u64 = 1_798_000_000_000;

    fn controls(stop: bool, expires_ms: Option<u64>) -> DepositControls {
        DepositControls { stop_mainnet_deposits: stop, stop_devnet_deposits: false, expires_ms }
    }

    fn issued(seq: u64, at_ms: u64) -> BootstrapList {
        BootstrapList { issued_ms: at_ms, ..list(seq) }
    }

    /// A gate holding list #`seq` issued at W0 with `c`, checked at (t0, W0).
    fn gate_with(seq: u64, c: DepositControls, t0: Instant) -> DepositGate {
        let mut g = DepositGate::new();
        g.hold(&issued(seq, W0), c);
        g.checked_ok(t0, W0);
        g
    }

    fn at(g: &DepositGate, t0: Instant, after: Duration) -> Result<(), ListRefusal> {
        g.verdict(DepositNetwork::Mainnet, t0 + after, W0 + after.as_millis() as u64)
    }

    #[test]
    fn list_freshness_a_fresh_signed_list_allows_deposits() {
        let t0 = Instant::now();
        let g = gate_with(3, controls(false, Some(W0 + 30 * DAY_MS)), t0);
        assert_eq!(at(&g, t0, Duration::ZERO), Ok(()));
        assert_eq!(at(&g, t0, HOUR * 23), Ok(()));
        assert_eq!(g.verdict(DepositNetwork::Devnet, t0, W0), Ok(()));
    }

    #[test]
    fn list_freshness_a_list_checked_24_hours_and_a_second_ago_is_stale() {
        let t0 = Instant::now();
        let g = gate_with(3, controls(false, Some(W0 + 30 * DAY_MS)), t0);
        assert_eq!(at(&g, t0, HOUR * 24), Ok(()), "24 hours exactly: still fresh");
        let r = at(&g, t0, HOUR * 24 + Duration::from_secs(1)).unwrap_err();
        assert_eq!(r, ListRefusal::Stale { checked_ago: HOUR * 24 + Duration::from_secs(1) });
        assert_eq!(r.to_string(), "OpenHydra's signed network list was last checked 24 hours ago, and it must be checked at least once a day");
        assert_eq!(r.code(), "list_stale");
        // A Mac that slept: its monotonic clock moved an hour, the wall clock 25.
        assert!(matches!(g.verdict(DepositNetwork::Mainnet, t0 + HOUR, W0 + 25 * 3_600_000), Err(ListRefusal::Stale { .. })));
        // A wall clock set back: the monotonic one still counts.
        assert!(matches!(g.verdict(DepositNetwork::Mainnet, t0 + HOUR * 25, W0 - DAY_MS), Err(ListRefusal::Stale { .. })));
        // Devnet doesn't need a fresh list.
        assert_eq!(g.verdict(DepositNetwork::Devnet, t0 + HOUR * 100, W0 + 100 * 3_600_000), Ok(()));
    }

    #[test]
    fn list_freshness_a_signature_30_days_and_a_second_old_is_expired() {
        let t0 = Instant::now();
        let mut g = gate_with(3, controls(false, Some(W0 + 30 * DAY_MS)), t0);
        let thirty = Duration::from_millis(30 * DAY_MS);
        // Kept fresh by checks (revalidations) all month long.
        g.checked_ok(t0 + thirty, W0 + 30 * DAY_MS);
        assert_eq!(at(&g, t0, thirty - Duration::from_millis(1)), Ok(()));
        let r = at(&g, t0, thirty + Duration::from_secs(1)).unwrap_err();
        assert_eq!(r, ListRefusal::Expired { ago: Duration::from_secs(1) });
        assert_eq!(r.code(), "list_expired");
        // An expiry further out than 30 days counts as 30 days.
        let mut g = gate_with(3, controls(false, Some(W0 + 365 * DAY_MS)), t0);
        g.checked_ok(t0 + thirty, W0 + 30 * DAY_MS);
        assert!(matches!(at(&g, t0, thirty + Duration::from_secs(1)), Err(ListRefusal::Expired { .. })));
        // A list signed before lists had an expiry allows no mainnet deposit, and devnet ones still.
        let g = gate_with(3, DepositControls::default(), t0);
        assert_eq!(at(&g, t0, Duration::ZERO), Err(ListRefusal::NoExpiry));
        assert_eq!(g.verdict(DepositNetwork::Devnet, t0, W0), Ok(()));
    }

    #[test]
    fn list_freshness_the_stop_flag_refuses_and_only_a_newer_list_lifts_it() {
        let t0 = Instant::now();
        let mut g = gate_with(5, controls(true, Some(W0 + 30 * DAY_MS)), t0);
        assert_eq!(at(&g, t0, Duration::ZERO), Err(ListRefusal::Stopped));
        assert_eq!(ListRefusal::Stopped.to_string(), "OpenHydra has switched new deposits off for now");
        assert_eq!(g.verdict(DepositNetwork::Devnet, t0, W0), Ok(()), "the mainnet flag leaves devnet alone");
        // Stopped whatever the list's age: the stop is said first.
        assert_eq!(at(&g, t0, HOUR * 48), Err(ListRefusal::Stopped));
        // An older list without the flag (a replay, a stale CDN edge) doesn't lift it; a newer one does.
        g.hold(&issued(4, W0), controls(false, Some(W0 + 30 * DAY_MS)));
        assert_eq!(at(&g, t0, Duration::ZERO), Err(ListRefusal::Stopped));
        g.hold(&issued(6, W0), controls(false, Some(W0 + 30 * DAY_MS)));
        assert_eq!(at(&g, t0, Duration::ZERO), Ok(()));
        // The devnet flag stops devnet only.
        g.hold(&issued(7, W0), DepositControls { stop_mainnet_deposits: false, stop_devnet_deposits: true, expires_ms: Some(W0 + DAY_MS) });
        assert_eq!(g.verdict(DepositNetwork::Devnet, t0, W0), Err(ListRefusal::Stopped));
        assert_eq!(at(&g, t0, Duration::ZERO), Ok(()));
    }

    #[test]
    fn list_freshness_unreachable_since_a_good_check_counts_for_24_hours() {
        let t0 = Instant::now();
        let mut g = gate_with(3, controls(false, Some(W0 + 30 * DAY_MS)), t0);
        for _ in 0..30 {
            g.check_failed("error sending request: connection refused".into());
        }
        assert_eq!(at(&g, t0, HOUR * 23), Ok(()), "unreachable for 23 hours since the last good check");
        assert!(matches!(at(&g, t0, HOUR * 24 + Duration::from_secs(1)), Err(ListRefusal::Stale { .. })));
        // Reachable again: fresh.
        g.checked_ok(t0 + HOUR * 25, W0 + 25 * 3_600_000);
        assert_eq!(at(&g, t0, HOUR * 25), Ok(()));
        // Never checked at all: refused (mainnet), allowed (devnet).
        let g = DepositGate::new();
        assert_eq!(at(&g, t0, Duration::ZERO), Err(ListRefusal::NeverChecked));
        assert_eq!(g.verdict(DepositNetwork::Devnet, t0, W0), Ok(()));
    }

    /// Feeding real checks: a list that doesn't verify is no check at all; a verified one is held
    /// with its controls; a 304 re-reads the kept file (another process may have kept a newer list,
    /// with the stop flag); a revalidation with nothing kept holds no list.
    #[test]
    fn list_freshness_a_bad_signature_counts_as_no_list() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("bootstrap-list.json");
        let t0 = Instant::now();
        let signed = |seq: u64, c: DepositControls| bootstrap_list::sign_with_controls(&issued(seq, W0), &c, &key()).unwrap();
        // Another key's list, and a tampered one: errors, so not checks.
        let mut g = DepositGate::new();
        let theirs = bootstrap_list::sign_with_controls(&issued(9, W0), &controls(false, Some(W0 + DAY_MS)), &SigningKey::from_bytes(&[6; 32])).unwrap();
        let r = offer(&theirs, None, &pinned(), 0, &cache);
        assert!(r.is_err());
        note_check(&mut g, &r, &cache, &pinned(), t0, W0);
        let mut env: serde_json::Value = serde_json::from_str(&signed(9, controls(true, Some(W0 + DAY_MS)))).unwrap();
        let text = String::from_utf8(base64::Engine::decode(&base64::engine::general_purpose::STANDARD, env["list"].as_str().unwrap()).unwrap()).unwrap();
        env["list"] = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, text.replace("\"stop_mainnet_deposits\":true", "\"stop_mainnet_deposits\":false")).into();
        let r = offer(&env.to_string(), None, &pinned(), 0, &cache);
        assert_eq!(r.as_ref().unwrap_err(), "bad signature");
        note_check(&mut g, &r, &cache, &pinned(), t0, W0);
        assert_eq!(at(&g, t0, Duration::ZERO), Err(ListRefusal::NeverChecked), "a bad signature is no list and no check");
        assert_eq!(g.sequence(), None);
        // A revalidation (304) with nothing kept: checked, but no list.
        note_check(&mut g, &Ok(None), &cache, &pinned(), t0, W0);
        assert_eq!(at(&g, t0, Duration::ZERO), Err(ListRefusal::NoList));
        // A good list: kept, held with its controls.
        let r = offer(&signed(2, controls(false, Some(W0 + 30 * DAY_MS))), Some("\"e2\""), &pinned(), 0, &cache);
        note_check(&mut g, &r, &cache, &pinned(), t0, W0);
        assert_eq!((g.sequence(), at(&g, t0, Duration::ZERO)), (Some(2), Ok(())));
        // Another process keeps #3 with the stop flag; this one's next check is a 304.
        assert!(offer(&signed(3, controls(true, Some(W0 + 30 * DAY_MS))), Some("\"e3\""), &pinned(), 2, &cache).unwrap().is_some());
        note_check(&mut g, &Ok(None), &cache, &pinned(), t0 + HOUR, W0 + 3_600_000);
        assert_eq!((g.sequence(), at(&g, t0, HOUR)), (Some(3), Err(ListRefusal::Stopped)));
        // A list kept from an older release (no expiry) is held, and refuses mainnet deposits.
        let dir2 = tempfile::tempdir().unwrap();
        let cache2 = dir2.path().join("bootstrap-list.json");
        let r = offer(&sign(&issued(4, W0), &key()).unwrap(), None, &pinned(), 0, &cache2);
        let mut g = DepositGate::new();
        note_check(&mut g, &r, &cache2, &pinned(), t0, W0);
        assert_eq!(at(&g, t0, Duration::ZERO), Err(ListRefusal::NoExpiry));
    }

    /// With no watch set up in this process, mainnet deposits are refused as not watched (nothing is
    /// fetched); devnet ones are allowed. Every refusal has a code and a plain sentence.
    #[test]
    fn list_freshness_a_process_that_doesnt_watch_refuses_mainnet_deposits() {
        assert!(WATCH.get().is_none(), "no lib test starts a watch");
        assert_eq!(deposit_check(DepositNetwork::Mainnet), Err(ListRefusal::NotWatched));
        assert_eq!(deposit_check(DepositNetwork::Devnet), Ok(()));
        testing::set_verdict_on_this_thread(Some(Err(ListRefusal::Stopped)));
        assert_eq!(deposit_check(DepositNetwork::Devnet), Err(ListRefusal::Stopped), "the test hook");
        testing::set_verdict_on_this_thread(None);
        let all = [
            ListRefusal::Stopped,
            ListRefusal::NeverChecked,
            ListRefusal::Stale { checked_ago: HOUR * 30 },
            ListRefusal::NoList,
            ListRefusal::NoExpiry,
            ListRefusal::Expired { ago: Duration::from_secs(4 * 86_400) },
            ListRefusal::NotWatched,
        ];
        let codes: std::collections::HashSet<&str> = all.iter().map(|r| r.code()).collect();
        assert_eq!(codes.len(), all.len());
        assert_eq!(all[5].to_string(), "OpenHydra's signed network list expired 4 days ago");
        assert_eq!(span(Duration::from_secs(60)), "1 minute");
        assert_eq!(span(Duration::from_secs(90 * 60)), "90 minutes");
        assert_eq!(span(HOUR * 30), "30 hours");
        assert_eq!(span(Duration::from_secs(86_400 * 3)), "3 days");
    }

    #[test]
    fn only_https_is_fetched() {
        let client = reqwest::blocking::Client::new();
        let dir = tempfile::tempdir().unwrap();
        let err = fetch(&client, "http://dl.openhydra.co/bootstraps/index.json", &pinned(), 0, &dir.path().join("x"), None).unwrap_err();
        assert!(err.contains("plain http"));
    }
}
