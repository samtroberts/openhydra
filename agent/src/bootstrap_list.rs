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
//! node's bootstraps, relays and network id are set as it starts). Never on a private deployment.

use std::path::{Path, PathBuf};
use std::time::Duration;

use openhydra_network::bootstrap_list::{self, BootstrapList, MAX_LIST_BYTES};

use crate::tokenizer_index::{read_capped, write_atomic};

/// Where nodes fetch the list from: the download bucket, published by
/// `.github/workflows/bootstrap-list.yml` from `agent/data/bootstrap-list.json`.
pub const DEFAULT_URL: &str = "https://dl.openhydra.co/bootstraps/index.json";

/// The oldest list this build accepts, cached or fetched. Signing a list that drops a bootstrap
/// (one retired, or worse, compromised) should raise this in the same commit, so a release made after
/// it can't be handed the older list that still names it.
pub const MIN_SEQUENCE: u64 = 1;

/// How often a running node checks for a newer list (a conditional request).
pub const REFRESH_EVERY: Duration = Duration::from_secs(6 * 60 * 60);
/// How long a node's first start (no list kept yet) waits for the list before starting from the
/// built-in bootstraps.
pub const FIRST_FETCH_WAIT: Duration = Duration::from_secs(3);

/// The file the last good list is kept in.
pub fn cache_path() -> PathBuf {
    crate::tokenizer_index::openhydra_dir().join("bootstrap-list.json")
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
    let list = first_list(kept, FIRST_FETCH_WAIT, move || {
        crate::hf_tokenizer::download_client().and_then(|c| fetch(&c, &url2, &pinned2, 0, &cache2, Some(FIRST_FETCH_WAIT)))
    });
    let used = list.as_ref().map(|l| l.sequence);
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
    let _ = std::thread::Builder::new().name("bootstrap-list".into()).spawn(move || {
        let Ok(client) = crate::hf_tokenizer::download_client() else { return };
        let mut failures = 0u32;
        std::thread::sleep(jittered(FIRST_CHECK_AFTER, rand::random::<f64>()));
        loop {
            match fetch(&client, &url, &pinned, have, &cache, None) {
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
        assert_eq!(refresh_wait(3), Duration::from_secs(3600));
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

    #[test]
    fn only_https_is_fetched() {
        let client = reqwest::blocking::Client::new();
        let dir = tempfile::tempdir().unwrap();
        let err = fetch(&client, "http://dl.openhydra.co/bootstraps/index.json", &pinned(), 0, &dir.path().join("x"), None).unwrap_err();
        assert!(err.contains("plain http"));
    }
}
