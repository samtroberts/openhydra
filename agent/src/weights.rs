// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The digest of a model's weights, as `sha256:<hex>` — what log-prob references are matched to
//! (the check tells weights files apart, not quantisation labels).
//!
//! * A file (a GGUF): its sha256.
//! * A directory (an MLX model): the sha256 of a manifest listing `config.json` and the model's
//!   weights files ([`dir_members`]), sorted by name, one `<name>\0<file sha256 hex>\n` line each —
//!   the config is included because it decides how the weights are computed with.

//!
//! Every file's SHA-256 is kept in one file shared by the desktop app and the sharing process
//! ([`HashCache`], `~/.openhydra/weights-hashes.json`), keyed by the file's path, size, modification
//! time and (on Unix) device and inode, so a file is read once, not once per process and launch.
//! [`Hasher`] reads files in the background, one at a time, at background priority, cancellably.

use std::collections::{HashMap, VecDeque};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use sha2::{Digest, Sha256};

/// The sha256 of the file at `path`, as hex: from the shared cache when it has the file as it is
/// now, else read now (and kept in the cache).
fn file_sha256_hex(path: &Path) -> io::Result<String> {
    let cache = default_cache();
    let key = file_key(path)?;
    if let Some(hex) = cache.as_ref().and_then(|c| c.get(&key)) {
        return Ok(hex);
    }
    let never = AtomicBool::new(false);
    let hex = match hash_file(path, &never, &mut |_, _| {}) {
        Ok(h) => h,
        Err(HashError::Io(e)) => return Err(e),
        Err(e) => return Err(io::Error::other(e.to_string())),
    };
    if let Some(c) = cache {
        c.put(&key, &hex);
    }
    Ok(hex)
}

// ── The shared, persistent per-file hash cache ──

/// The most files the shared hash cache remembers (the oldest entry goes first).
pub const HASH_CACHE_MAX: usize = 2048;
/// How much of a file is read at a time.
pub const READ_CHUNK: usize = 4 * 1024 * 1024;
/// The largest hash cache file read (2,048 entries are about 600 KB).
const HASH_CACHE_FILE_MAX: u64 = 4 * 1024 * 1024;

/// What identifies a file's contents without reading them: its canonical path, size, modification
/// time in nanoseconds and, on Unix, its device and inode (0 elsewhere). A file replaced or written
/// to gets another key, so its cached hash no longer applies.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct FileKey {
    pub path: String,
    pub size: u64,
    pub mtime_ns: u64,
    pub dev: u64,
    pub ino: u64,
}

/// The [`FileKey`] of the regular file at `path` (symbolic links followed), as it is now.
pub fn file_key(path: &Path) -> io::Result<FileKey> {
    let canonical = std::fs::canonicalize(path)?;
    let meta = std::fs::metadata(&canonical)?;
    if !meta.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "not a regular file"));
    }
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0);
    #[cfg(unix)]
    let (dev, ino) = {
        use std::os::unix::fs::MetadataExt;
        (meta.dev(), meta.ino())
    };
    #[cfg(not(unix))]
    let (dev, ino) = (0u64, 0u64);
    Ok(FileKey { path: canonical.to_string_lossy().into_owned(), size: meta.len(), mtime_ns, dev, ino })
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
struct HashCacheFile {
    #[serde(default)]
    format: u32,
    #[serde(default)]
    entries: Vec<HashEntry>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct HashEntry {
    #[serde(flatten)]
    key: FileKey,
    sha256: String,
    at_ms: u64,
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Read a JSON file of at most `max` bytes, or `T::default()` when it is missing, too large or not
/// what it should be (a broken cache is an empty one).
pub(crate) fn read_json_file<T: serde::de::DeserializeOwned + Default>(path: &Path, max: u64) -> T {
    let Ok(f) = std::fs::File::open(path) else { return T::default() };
    let mut raw = Vec::new();
    if f.take(max + 1).read_to_end(&mut raw).is_err() || raw.len() as u64 > max {
        return T::default();
    }
    serde_json::from_slice(&raw).unwrap_or_default()
}

/// Change the JSON file at `path` with `f`, holding an advisory lock on `<path>.lock` across the read
/// and the write, so two processes never lose each other's entries. The write is atomic (a temp file
/// renamed over it). Best effort: a cache that can't be written is just not kept.
pub(crate) fn update_json_file<T>(path: &Path, max: u64, f: impl FnOnce(&mut T)) -> io::Result<()>
where
    T: serde::de::DeserializeOwned + serde::Serialize + Default,
{
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let lock_path = path.with_extension("lock");
    let lock = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&lock_path)?;
    lock.lock()?;
    let mut value: T = read_json_file(path, max);
    f(&mut value);
    let json = serde_json::to_vec(&value).map_err(io::Error::other)?;
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    let written = std::fs::write(&tmp, &json).and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    let _ = lock.unlock();
    written
}

/// The shared per-file hash cache (`~/.openhydra/weights-hashes.json`): at most [`HASH_CACHE_MAX`]
/// entries, the oldest dropped first.
#[derive(Debug, Clone)]
pub struct HashCache {
    path: PathBuf,
}

impl HashCache {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The sha256 hex kept for the file as `key` describes it, if any.
    pub fn get(&self, key: &FileKey) -> Option<String> {
        let file: HashCacheFile = read_json_file(&self.path, HASH_CACHE_FILE_MAX);
        file.entries.into_iter().find(|e| &e.key == key).map(|e| e.sha256).filter(|h| is_hex(h, 64))
    }

    /// The files kept with the fingerprint `sha256` (hex) that are still as they were then.
    pub fn files_with(&self, sha256: &str) -> Vec<PathBuf> {
        let file: HashCacheFile = read_json_file(&self.path, HASH_CACHE_FILE_MAX);
        let kept = file.entries.into_iter().filter(|e| e.sha256 == sha256).map(|e| (PathBuf::from(&e.key.path), e.key));
        kept.filter(|(p, key)| file_key(p).is_ok_and(|now| now == *key)).map(|(p, _)| p).collect()
    }

    /// Keep `sha256` (hex) for the file as `key` describes it. Best effort.
    pub fn put(&self, key: &FileKey, sha256: &str) {
        if !is_hex(sha256, 64) {
            return;
        }
        let at_ms = now_ms();
        let _ = update_json_file::<HashCacheFile>(&self.path, HASH_CACHE_FILE_MAX, |file| {
            file.format = 1;
            // An older entry for the same path is for an older file: replaced.
            file.entries.retain(|e| e.key.path != key.path);
            file.entries.push(HashEntry { key: key.clone(), sha256: sha256.to_string(), at_ms });
            if file.entries.len() > HASH_CACHE_MAX {
                file.entries.sort_by_key(|e| std::cmp::Reverse(e.at_ms));
                file.entries.truncate(HASH_CACHE_MAX);
            }
        });
    }
}

pub(crate) fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The cache this process uses: `~/.openhydra/weights-hashes.json` (a file in the temp folder in
/// this crate's own tests, so they never touch the real one).
pub fn default_cache() -> Option<HashCache> {
    #[cfg(test)]
    {
        Some(HashCache::new(std::env::temp_dir().join(format!("oh-weights-hashes-{}.json", std::process::id()))))
    }
    #[cfg(not(test))]
    {
        Some(HashCache::new(crate::tokenizer_index::openhydra_dir().join("weights-hashes.json")))
    }
}

// ── Reading a file ──

/// Why a file's hash didn't come out.
#[derive(Debug)]
pub enum HashError {
    /// The file couldn't be opened or read.
    Io(io::Error),
    /// Stopped on request.
    Cancelled,
    /// The file changed while it was read (its size, modification time or inode): the result is
    /// thrown away.
    Changed,
}

impl std::fmt::Display for HashError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HashError::Io(e) => write!(f, "{e}"),
            HashError::Cancelled => f.write_str("cancelled"),
            HashError::Changed => f.write_str("the file changed while it was read"),
        }
    }
}

/// The sha256 hex of the file at `path`, read [`READ_CHUNK`] at a time. `cancel` is looked at after
/// every read; `progress(done, total)` is called after every read. The file is looked at before and
/// after: if it changed in between, the result is [`HashError::Changed`]. Read only.
pub fn hash_file(path: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, u64)) -> Result<String, HashError> {
    hash_file_with(path, READ_CHUNK, cancel, progress)
}

fn hash_file_with(path: &Path, chunk: usize, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, u64)) -> Result<String, HashError> {
    let before = file_key(path).map_err(HashError::Io)?;
    let mut f = std::fs::File::open(&before.path).map_err(HashError::Io)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; chunk.max(1)];
    let mut done = 0u64;
    loop {
        let n = match f.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(HashError::Io(e)),
        };
        h.update(&buf[..n]);
        done += n as u64;
        progress(done, before.size);
        if cancel.load(Ordering::Relaxed) {
            return Err(HashError::Cancelled);
        }
        if done > before.size {
            return Err(HashError::Changed);
        }
    }
    let after = file_key(path).map_err(HashError::Io)?;
    if after != before || done != before.size {
        return Err(HashError::Changed);
    }
    Ok(hex::encode(h.finalize()))
}

/// Lower this thread's CPU and disk priority (best effort): background QoS on macOS (it throttles
/// disk reads too), nice 19 and the idle I/O class on Linux, background mode on Windows. Only the
/// automatic reader's own thread is lowered, once; it is never raised again (on Linux an
/// unprivileged thread can't lower its nice value back).
fn set_background_priority() {
    #[cfg(target_os = "macos")]
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_BACKGROUND, 0);
    }
    #[cfg(target_os = "linux")]
    unsafe {
        // `who == 0` is the calling thread on Linux (nice is per thread there).
        libc::syscall(libc::SYS_setpriority, libc::PRIO_PROCESS as libc::c_long, 0 as libc::c_long, 19 as libc::c_long);
        // IOPRIO_WHO_PROCESS (1), the calling thread (0), IOPRIO_CLASS_IDLE (3) << IOPRIO_CLASS_SHIFT (13).
        libc::syscall(libc::SYS_ioprio_set, 1 as libc::c_long, 0 as libc::c_long, (3 << 13) as libc::c_long);
    }
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN};
        SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN);
    }
}

/// Make sure this thread runs at normal priority, for reads the user waits for: "user initiated"
/// QoS on macOS, normal priority on Windows. On Linux the thread keeps the priority of the thread
/// that started it (the one asking, never the lowered reader), since raising it back needs a
/// privilege.
fn set_normal_priority() {
    #[cfg(target_os = "macos")]
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INITIATED, 0);
    }
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_NORMAL};
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
    }
}

/// This thread's QoS class on macOS (as its number), for tests and logs; `None` elsewhere.
fn thread_class_now() -> Option<u32> {
    #[cfg(target_os = "macos")]
    unsafe {
        let mut class = libc::qos_class_t::QOS_CLASS_UNSPECIFIED;
        let mut prio: libc::c_int = 0;
        if libc::pthread_get_qos_class_np(libc::pthread_self(), &mut class, &mut prio) == 0 {
            return Some(class as u32);
        }
    }
    None
}

// ── The background hasher ──

/// Which hashes go first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Priority {
    /// The user pressed a button and waits.
    User = 0,
    /// A model this computer shares with everyone.
    Shared = 1,
    /// Anything else.
    Other = 2,
}

/// Which reader runs a job: the user's own reads on a normal-priority thread, the rest on the
/// lowered one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lane {
    /// Normal priority (the user waits).
    User = 0,
    /// Background priority (automatic).
    Background = 1,
}

fn lane_of(p: Priority) -> Lane {
    if p == Priority::User {
        Lane::User
    } else {
        Lane::Background
    }
}

/// Where a file's hash is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HashStatus {
    /// Known: the sha256 hex.
    Done(String),
    /// Being read: bytes done of total.
    Running { done: u64, total: u64 },
    /// Waiting its turn.
    Queued { total: u64 },
    /// The file couldn't be read.
    Failed,
    /// Not known and not asked for.
    Idle,
}

type Notify = Box<dyn FnOnce() + Send>;

struct Job {
    key: FileKey,
    path: PathBuf,
    priority: Priority,
    seq: u64,
    /// The `(engine, model)`s it was asked for, to cancel it when none of them is shared any more.
    tags: Vec<(String, String)>,
    notify: Vec<Notify>,
    retries: u8,
}

struct Running {
    key: FileKey,
    priority: Priority,
    tags: Vec<(String, String)>,
    done: Arc<AtomicU64>,
    cancel: Arc<AtomicBool>,
    notify: Vec<Notify>,
    /// The user asked for this file while the automatic reader had it: stop, and read it again on
    /// the user's reader.
    to_user: bool,
}

/// A job that ran: which file, on which reader, and (macOS) the thread's QoS class while it ran.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ran {
    pub path: PathBuf,
    pub lane: Lane,
    pub os_class: Option<u32>,
}

#[derive(Default)]
struct HasherState {
    queue: Vec<Job>,
    /// By [`Lane`]: what each reader is reading.
    running: [Option<Running>; 2],
    failed: std::collections::HashSet<FileKey>,
    known: HashMap<FileKey, String>,
    workers: [bool; 2],
    seq: u64,
    /// The last few jobs run (newest last).
    ran: VecDeque<Ran>,
}

impl HasherState {
    /// A read the user waits for is queued or running: the automatic reader waits.
    fn user_busy(&self) -> bool {
        self.running[Lane::User as usize].is_some() || self.queue.iter().any(|j| j.priority == Priority::User)
    }
}

/// Reads files in the background, most urgent first ([`Priority`]), and keeps each result in the
/// shared [`HashCache`]. Two readers, started on first use: the user's reads ("Check now") on a
/// normal-priority thread, the automatic ones on a background-priority thread. Still one file at a
/// time: while a user's read is queued or running, the automatic read in progress pauses.
pub struct Hasher {
    cache: HashCache,
    state: Mutex<HasherState>,
    wake: Condvar,
    /// Tests: jobs run only when [`Hasher::run_queued`] is called, on the caller's thread.
    manual: bool,
    /// The automatic reader is waiting for a user's read to end (tests look at it).
    pausing: AtomicBool,
}

/// How many times a file that changed while it was read is queued again.
const CHANGED_RETRIES: u8 = 3;

impl Hasher {
    pub fn new(cache: HashCache) -> Arc<Self> {
        Arc::new(Self { cache, state: Mutex::new(HasherState::default()), wake: Condvar::new(), manual: false, pausing: AtomicBool::new(false) })
    }

    /// A hasher that runs nothing by itself: [`Hasher::run_queued`] runs what is queued (tests).
    pub fn manual(cache: HashCache) -> Arc<Self> {
        Arc::new(Self { cache, state: Mutex::new(HasherState::default()), wake: Condvar::new(), manual: true, pausing: AtomicBool::new(false) })
    }

    pub fn cache(&self) -> &HashCache {
        &self.cache
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HasherState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The last jobs run, newest last (at most 32).
    pub fn recent_runs(&self) -> Vec<Ran> {
        self.lock().ran.iter().cloned().collect()
    }

    /// Where the hash of the file at `path` is, without starting anything.
    pub fn status(&self, path: &Path) -> HashStatus {
        let Ok(key) = file_key(path) else { return HashStatus::Failed };
        self.status_of(&key)
    }

    fn status_of(&self, key: &FileKey) -> HashStatus {
        {
            let s = self.lock();
            if let Some(h) = s.known.get(key) {
                return HashStatus::Done(h.clone());
            }
            if let Some(r) = s.running.iter().flatten().find(|r| &r.key == key) {
                return HashStatus::Running { done: r.done.load(Ordering::Relaxed), total: key.size };
            }
            if s.queue.iter().any(|j| &j.key == key) {
                return HashStatus::Queued { total: key.size };
            }
            if s.failed.contains(key) {
                return HashStatus::Failed;
            }
        }
        // Another process (or an earlier run) may have read it.
        match self.cache.get(key) {
            Some(h) => {
                self.lock().known.insert(key.clone(), h.clone());
                HashStatus::Done(h)
            }
            None => HashStatus::Idle,
        }
    }

    /// Ask for the hash of the file at `path`: its status now, after queueing it if it isn't known,
    /// running or queued. `notify` runs once when the job ends (whatever the result); not at all
    /// when the answer is already known. A file that couldn't be read is tried again only when the
    /// user asks ([`Priority::User`]). The user asking for a file the automatic reader is reading
    /// moves it to the user's reader.
    pub fn request(self: &Arc<Self>, path: &Path, priority: Priority, tag: (String, String), notify: Option<Notify>) -> HashStatus {
        let Ok(key) = file_key(path) else { return HashStatus::Failed };
        match self.status_of(&key) {
            HashStatus::Done(h) => return HashStatus::Done(h),
            HashStatus::Failed if priority != Priority::User => return HashStatus::Failed,
            _ => {}
        }
        let mut s = self.lock();
        s.failed.remove(&key);
        if let Some(r) = s.running.iter_mut().flatten().find(|r| r.key == key) {
            let moved = priority == Priority::User && r.priority != Priority::User;
            if moved {
                r.to_user = true;
                r.cancel.store(true, Ordering::Relaxed);
            }
            r.priority = r.priority.min(priority);
            if !r.tags.contains(&tag) {
                r.tags.push(tag);
            }
            r.notify.extend(notify);
            let done = r.done.load(Ordering::Relaxed);
            if moved {
                self.start_worker(&mut s, Lane::User);
            }
            drop(s);
            self.wake.notify_all();
            return HashStatus::Running { done, total: key.size };
        }
        if let Some(j) = s.queue.iter_mut().find(|j| j.key == key) {
            j.priority = j.priority.min(priority);
            if !j.tags.contains(&tag) {
                j.tags.push(tag);
            }
            j.notify.extend(notify);
            let lane = lane_of(j.priority);
            self.start_worker(&mut s, lane);
            drop(s);
            self.wake.notify_all();
            return HashStatus::Queued { total: key.size };
        }
        s.seq += 1;
        let seq = s.seq;
        s.queue.push(Job { key: key.clone(), path: path.to_path_buf(), priority, seq, tags: vec![tag], notify: notify.into_iter().collect(), retries: 0 });
        self.start_worker(&mut s, lane_of(priority));
        drop(s);
        self.wake.notify_all();
        HashStatus::Queued { total: key.size }
    }

    /// Start `lane`'s reader if it isn't running. It is started from the thread asking (never from
    /// the lowered reader), so the user's reader begins at normal priority on every platform.
    fn start_worker(self: &Arc<Self>, s: &mut HasherState, lane: Lane) {
        if self.manual || s.workers[lane as usize] {
            return;
        }
        s.workers[lane as usize] = true;
        let me = Arc::clone(self);
        let name = if lane == Lane::User { "weights-reader-user" } else { "weights-reader-auto" };
        let started = std::thread::Builder::new().name(name.into()).spawn(move || {
            match lane {
                Lane::User => set_normal_priority(),
                Lane::Background => set_background_priority(),
            }
            me.work(lane);
        });
        if started.is_err() {
            s.workers[lane as usize] = false;
        }
    }

    /// Cancel the automatic jobs ([`Priority::Shared`], queued or running) that were asked for only
    /// for models `still_shared` says no longer are (the model stopped being shared). Jobs the user
    /// asked for, or queued for any other reason, are left alone.
    pub fn cancel_unshared(&self, still_shared: &dyn Fn(&str, &str) -> bool) {
        let gone = |p: Priority, tags: &[(String, String)]| p == Priority::Shared && !tags.iter().any(|(e, m)| still_shared(e, m));
        let mut s = self.lock();
        let mut dropped = Vec::new();
        s.queue.retain_mut(|j| {
            if gone(j.priority, &j.tags) {
                dropped.append(&mut j.notify);
                false
            } else {
                true
            }
        });
        for r in s.running.iter().flatten() {
            if gone(r.priority, &r.tags) {
                r.cancel.store(true, Ordering::Relaxed);
            }
        }
        drop(s);
        self.wake.notify_all();
        for n in dropped {
            n();
        }
    }

    /// Run every queued job on this thread, most urgent first (manual hashers, tests).
    pub fn run_queued(&self) {
        while self.run_one(None) {}
    }

    /// Whether `lane`'s reader may take a job now.
    fn has_work(s: &HasherState, lane: Lane) -> bool {
        match lane {
            Lane::User => s.queue.iter().any(|j| j.priority == Priority::User),
            Lane::Background => !s.user_busy() && s.queue.iter().any(|j| j.priority != Priority::User),
        }
    }

    fn work(&self, lane: Lane) {
        loop {
            {
                let mut s = self.lock();
                while !Self::has_work(&s, lane) {
                    s = self.wake.wait(s).unwrap_or_else(|e| e.into_inner());
                }
            }
            self.run_one(Some(lane));
        }
    }

    /// [`Hasher::run_one`] for other modules' tests.
    #[cfg(test)]
    pub(crate) fn run_one_for_tests(&self) -> bool {
        self.run_one(None)
    }

    /// Run the most urgent queued job for `lane` (any lane: `None`, the manual hasher). False when
    /// there was none.
    fn run_one(&self, lane: Option<Lane>) -> bool {
        let (job, done, cancel, at) = {
            let mut s = self.lock();
            let pick = s
                .queue
                .iter()
                .enumerate()
                .filter(|(_, j)| lane.is_none_or(|l| lane_of(j.priority) == l))
                .min_by_key(|(_, j)| (j.priority, j.seq))
                .map(|(i, _)| i);
            let Some(i) = pick else { return false };
            let mut job = s.queue.remove(i);
            let at = lane_of(job.priority);
            let (done, cancel) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)));
            s.running[at as usize] = Some(Running {
                key: job.key.clone(),
                priority: job.priority,
                tags: job.tags.clone(),
                done: done.clone(),
                cancel: cancel.clone(),
                notify: std::mem::take(&mut job.notify),
                to_user: false,
            });
            if s.ran.len() >= 32 {
                s.ran.pop_front();
            }
            s.ran.push_back(Ran { path: job.path.clone(), lane: at, os_class: thread_class_now() });
            (job, done, cancel, at)
        };
        let started = std::time::Instant::now();
        let pausable = at == Lane::Background && lane.is_some();
        let result = hash_file(&job.path, &cancel, &mut |d, _| {
            done.store(d, Ordering::Relaxed);
            if pausable {
                // A read the user waits for goes first: this one waits, at the end of a chunk.
                let mut s = self.lock();
                while s.user_busy() && !cancel.load(Ordering::Relaxed) {
                    self.pausing.store(true, Ordering::Relaxed);
                    s = self.wake.wait_timeout(s, std::time::Duration::from_millis(200)).map(|(g, _)| g).unwrap_or_else(|e| e.into_inner().0);
                }
                self.pausing.store(false, Ordering::Relaxed);
            }
        });
        let mut s = self.lock();
        let running = s.running[at as usize].take();
        let to_user = running.as_ref().is_some_and(|r| r.to_user);
        let tags = running.as_ref().map(|r| r.tags.clone()).unwrap_or_default();
        let mut notify = running.map(|r| r.notify).unwrap_or_default();
        match result {
            Ok(hex) => {
                tracing::info!(bytes = job.key.size, ms = started.elapsed().as_millis() as u64, "read a model file to check it");
                self.cache.put(&job.key, &hex);
                s.known.insert(job.key.clone(), hex);
            }
            Err(HashError::Cancelled) if to_user => {
                // Read again on the user's reader.
                s.seq += 1;
                let seq = s.seq;
                s.queue.push(Job { priority: Priority::User, seq, tags, notify: std::mem::take(&mut notify), ..job });
            }
            Err(HashError::Changed) if job.retries < CHANGED_RETRIES => {
                // Read again later, under the file's new key.
                if let Ok(key) = file_key(&job.path) {
                    s.seq += 1;
                    let seq = s.seq;
                    s.queue.push(Job { key, seq, retries: job.retries + 1, notify: std::mem::take(&mut notify), ..job });
                }
            }
            Err(HashError::Io(e)) => {
                tracing::debug!(error = %e, "a model file couldn't be read");
                s.failed.insert(job.key.clone());
            }
            Err(_) => {}
        }
        // (A job requeued for the user is taken by the user's reader, started by `request`.)
        drop(s);
        self.wake.notify_all();
        for n in notify {
            n();
        }
        true
    }
}

/// The files of an MLX model directory that go into its digest, sorted by name: `config.json` and
/// the model's weights — the shards its `model.safetensors.index.json` lists when it has one, else
/// its `model*.safetensors` (else every `*.safetensors`). Other files (a LoRA's
/// `adapters.safetensors`, a leftover original checkpoint) don't change the digest, and a member that
/// can't be read (a broken link of a half-downloaded snapshot) is an error, never left out.
pub(crate) fn dir_members(dir: &Path) -> io::Result<Vec<PathBuf>> {
    members_of(dir, true)
}

/// [`dir_members`] without `config.json`: the model's weights files only (the model file check
/// lists a folder whose settings file is missing, and says so).
pub(crate) fn dir_weight_members(dir: &Path) -> io::Result<Vec<PathBuf>> {
    members_of(dir, false)
}

fn members_of(dir: &Path, with_config: bool) -> io::Result<Vec<PathBuf>> {
    let bad = |why: String| io::Error::new(io::ErrorKind::InvalidData, why);
    let mut names: Vec<String> = match std::fs::read(dir.join("model.safetensors.index.json")) {
        Ok(index) => {
            let index: serde_json::Value = serde_json::from_slice(&index).map_err(|e| bad(format!("model.safetensors.index.json: {e}")))?;
            let map = index.get("weight_map").and_then(|m| m.as_object()).ok_or_else(|| bad("index without weight_map".into()))?;
            map.values().filter_map(|v| v.as_str().map(String::from)).collect()
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let all: Vec<String> = std::fs::read_dir(dir)?
                .filter_map(|e| e.ok()?.file_name().into_string().ok())
                .filter(|n| n.ends_with(".safetensors"))
                .collect();
            let model: Vec<String> = all.iter().filter(|n| n.starts_with("model")).cloned().collect();
            if model.is_empty() { all } else { model }
        }
        Err(e) => return Err(e),
    };
    if names.is_empty() {
        return Err(bad("not an MLX model directory (config.json + *.safetensors)".into()));
    }
    if with_config {
        names.push("config.json".into());
    }
    names.sort();
    names.dedup();
    let mut files = Vec::with_capacity(names.len());
    for name in names {
        // Shard names come from a file: plain names in this directory only.
        if name.contains('/') || name.contains('\\') || name == ".." {
            return Err(bad(format!("unexpected weights file name {name:?}")));
        }
        let f = dir.join(&name);
        if !f.is_file() {
            return Err(bad(format!("{name} is missing or unreadable")));
        }
        files.push(f);
    }
    Ok(files)
}

/// The digest of the weights at `path` (file or MLX directory), computed now. For building
/// references; providers use [`weights_digest`], which never blocks.
pub fn digest_now(path: &Path) -> io::Result<String> {
    if path.is_dir() {
        let mut manifest = Sha256::new();
        for f in dir_members(path)? {
            let name = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
            manifest.update(format!("{name}\0{}\n", file_sha256_hex(&f)?).as_bytes());
        }
        Ok(format!("sha256:{}", hex::encode(manifest.finalize())))
    } else {
        Ok(format!("sha256:{}", file_sha256_hex(path)?))
    }
}

/// What a change to the weights shows up as: total size and latest modification time of the
/// file(s) that go into the digest.
fn cache_key(path: &Path) -> Option<(PathBuf, u64, Option<std::time::SystemTime>)> {
    let members = if path.is_dir() { dir_members(path).ok()? } else { vec![path.to_path_buf()] };
    let (mut size, mut latest) = (0u64, None);
    for m in &members {
        let meta = std::fs::metadata(m).ok()?;
        if !meta.is_file() {
            return None;
        }
        size += meta.len();
        latest = latest.max(meta.modified().ok());
    }
    Some((path.to_path_buf(), size, latest))
}

/// The digest of the served weights at `path`, or `""` if they can't be read here (a remote
/// engine, a missing path) **or aren't hashed yet**. Hashing multi-GB weights takes seconds, so it
/// never holds up model detection (and with it the announce): the first call starts it on a
/// background thread and returns `""`; detection re-runs every announce and picks it up then.
/// Cached per process by path, size and modification time, so replaced weights are hashed afresh.
pub fn weights_digest(path: &Path) -> String {
    weights_digest_with(path, |job| {
        std::thread::spawn(job);
    })
}

/// [`weights_digest`] with the way the hashing job is run injected (tests run it inline).
fn weights_digest_with(path: &Path, run: impl FnOnce(Box<dyn FnOnce() + Send>)) -> String {
    type Key = (PathBuf, u64, Option<std::time::SystemTime>);
    /// `None` while a hash is running (so it starts once), `Some("")` if it failed.
    static CACHE: OnceLock<Mutex<HashMap<Key, Option<String>>>> = OnceLock::new();
    if path.as_os_str().is_empty() {
        return String::new();
    }
    let Some(key) = cache_key(path) else { return String::new() };
    let cache = CACHE.get_or_init(Default::default);
    {
        let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
        match c.get(&key) {
            Some(Some(d)) => return d.clone(),
            Some(None) => return String::new(),
            None => {
                c.insert(key.clone(), None);
            }
        }
    }
    let (owned, lookup) = (path.to_path_buf(), key.clone());
    run(Box::new(move || {
        let started = std::time::Instant::now();
        let digest = digest_now(&owned).unwrap_or_default();
        tracing::info!(bytes = key.1, ms = started.elapsed().as_millis() as u64, ok = !digest.is_empty(), "hashed the served weights");
        cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, Some(digest));
    }));
    // Done already when run inline; on a thread, usually not yet.
    cache.lock().unwrap_or_else(|e| e.into_inner()).get(&lookup).cloned().flatten().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("oh-weights-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_file_digest_is_its_sha256_hashed_once_in_the_background() {
        let dir = tmp("file");
        let path = dir.join("m.gguf");
        std::fs::write(&path, b"abc").unwrap();
        let abc = "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert_eq!(digest_now(&path).unwrap(), abc);
        let inline = |job: Box<dyn FnOnce() + Send>| job();
        assert_eq!(weights_digest_with(&path, inline), abc);
        assert_eq!(weights_digest_with(&path, |_| panic!("cached: no second hash")), abc);
        // In the background: nothing yet (detection doesn't wait), started once, then cached.
        let later = dir.join("later.gguf");
        std::fs::write(&later, b"abc").unwrap();
        let mut job = None;
        assert_eq!(weights_digest_with(&later, |j| job = Some(j)), "");
        assert_eq!(weights_digest_with(&later, |_| panic!("already running")), "");
        job.expect("hash started")();
        assert_eq!(weights_digest(&later), abc);
        std::fs::write(&path, b"abcd").unwrap(); // changed weights (another size) are hashed afresh
        assert_ne!(weights_digest_with(&path, inline), abc);
        assert_eq!(weights_digest(Path::new("")), "");
        assert_eq!(weights_digest(Path::new("/nonexistent/m.gguf")), "");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_mlx_directory_digest_covers_its_config_and_model_weights_only() {
        let dir = tmp("mlx");
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        std::fs::write(dir.join("model-00002-of-00002.safetensors"), b"two").unwrap();
        std::fs::write(dir.join("model-00001-of-00002.safetensors"), b"one").unwrap();
        std::fs::write(dir.join("tokenizer.json"), b"not part of it").unwrap();
        let d = digest_now(&dir).unwrap();
        // The documented manifest, by hand.
        let line = |n: &str, c: &[u8]| format!("{n}\0{}\n", hex::encode(Sha256::digest(c)));
        let manifest = [line("config.json", b"{}"), line("model-00001-of-00002.safetensors", b"one"), line("model-00002-of-00002.safetensors", b"two")].concat();
        assert_eq!(d, format!("sha256:{}", hex::encode(Sha256::digest(manifest.as_bytes()))));
        // The tokenizer doesn't count; the config and the weights do.
        std::fs::write(dir.join("tokenizer.json"), b"changed").unwrap();
        assert_eq!(digest_now(&dir).unwrap(), d);
        // Nor does a stray safetensors file next to the model's (a LoRA adapter).
        std::fs::write(dir.join("adapters.safetensors"), b"lora").unwrap();
        assert_eq!(digest_now(&dir).unwrap(), d);
        // With an index, exactly the shards it lists: the same files, the same digest.
        let index = r#"{"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors", "c": "model-00001-of-00002.safetensors"}}"#;
        std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        assert_eq!(digest_now(&dir).unwrap(), d);
        // A listed shard that can't be read (a broken link of a half-finished download): no digest.
        std::fs::remove_file(dir.join("model-00002-of-00002.safetensors")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("nowhere"), dir.join("model-00002-of-00002.safetensors")).unwrap();
        assert!(digest_now(&dir).is_err());
        std::fs::remove_file(dir.join("model-00002-of-00002.safetensors")).ok();
        std::fs::write(dir.join("model-00002-of-00002.safetensors"), b"two").unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map": {"a": "../escape.safetensors"}}"#).unwrap();
        assert!(digest_now(&dir).is_err(), "shard names stay inside the directory");
        std::fs::remove_file(dir.join("model.safetensors.index.json")).unwrap();
        assert_eq!(digest_now(&dir).unwrap(), d);
        std::fs::write(dir.join("config.json"), b"{\"bits\": 8}").unwrap();
        assert_ne!(digest_now(&dir).unwrap(), d);
        // A directory that isn't an MLX model has no digest.
        let empty = tmp("empty");
        assert!(digest_now(&empty).is_err());
        assert_eq!(weights_digest(&empty), "");
        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_dir_all(&empty).ok();
    }

    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    #[test]
    fn a_file_is_read_once_across_two_processes_sharing_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("m.gguf");
        std::fs::write(&file, b"abc").unwrap();
        let cache_file = dir.path().join("weights-hashes.json");
        let tag = || ("ollama".to_string(), "m".to_string());
        // "Process" one reads it.
        let one = Hasher::manual(HashCache::new(cache_file.clone()));
        assert_eq!(one.status(&file), HashStatus::Idle);
        assert_eq!(one.request(&file, Priority::Other, tag(), None), HashStatus::Queued { total: 3 });
        one.run_queued();
        assert_eq!(one.status(&file), HashStatus::Done(ABC.into()));
        // "Process" two, its own handle on the same file: known without reading, nothing queued.
        let two = Hasher::manual(HashCache::new(cache_file.clone()));
        assert_eq!(two.status(&file), HashStatus::Done(ABC.into()));
        assert_eq!(two.request(&file, Priority::User, tag(), Some(Box::new(|| panic!("nothing to run")))), HashStatus::Done(ABC.into()));
        assert!(!two.run_one(None), "nothing was queued");
        // The file changes: its key changes, the old hash doesn't apply.
        std::fs::write(&file, b"abcd").unwrap();
        assert_eq!(two.status(&file), HashStatus::Idle);
        // Only one entry per path is kept (the older file's goes).
        two.request(&file, Priority::Other, tag(), None);
        two.run_queued();
        let kept: HashCacheFile = read_json_file(&cache_file, HASH_CACHE_FILE_MAX);
        assert_eq!(kept.entries.len(), 1);
        assert_ne!(kept.entries[0].sha256, ABC);
    }

    #[test]
    fn a_file_changed_while_it_is_read_is_thrown_away_and_cancel_stops_within_one_read() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("m.gguf");
        std::fs::write(&file, b"0123456789").unwrap();
        let never = AtomicBool::new(false);
        let mut reads = 0;
        let got = hash_file_with(&file, 4, &never, &mut |_, _| {
            reads += 1;
            if reads == 1 {
                std::fs::write(&file, b"0123456789-and-more").unwrap();
            }
        });
        assert!(matches!(got, Err(HashError::Changed)), "{got:?}");
        // Same size, rewritten in place (a new modification time): also thrown away.
        std::fs::write(&file, b"0123456789").unwrap();
        let got = hash_file_with(&file, 4, &never, &mut |done, _| {
            if done == 4 {
                std::thread::sleep(std::time::Duration::from_millis(20));
                std::fs::write(&file, b"9876543210").unwrap();
            }
        });
        assert!(matches!(got, Err(HashError::Changed)), "{got:?}");
        // Cancelled: stops after the read during which it was asked.
        let cancel = AtomicBool::new(false);
        let mut reads = 0;
        let got = hash_file_with(&file, 4, &cancel, &mut |_, _| {
            reads += 1;
            cancel.store(true, Ordering::Relaxed);
        });
        assert!(matches!(got, Err(HashError::Cancelled)));
        assert_eq!(reads, 1);
        // Untouched: the real hash, with progress up to the size.
        let mut last = (0, 0);
        let got = hash_file_with(&file, 4, &never, &mut |d, t| last = (d, t)).unwrap();
        assert_eq!(got, hex::encode(Sha256::digest(b"9876543210")));
        assert_eq!(last, (10, 10));
        assert!(matches!(hash_file(&dir.path().join("missing"), &never, &mut |_, _| {}), Err(HashError::Io(_))));
    }

    #[test]
    fn the_hasher_runs_the_users_request_first_and_drops_jobs_for_models_no_longer_shared() {
        let dir = tempfile::tempdir().unwrap();
        let h = Hasher::manual(HashCache::new(dir.path().join("c.json")));
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let mk = |name: &'static str, body: &[u8]| {
            let p = dir.path().join(name);
            std::fs::write(&p, body).unwrap();
            p
        };
        let (a, b, c, d) = (mk("a", b"a"), mk("b", b"bb"), mk("c", b"ccc"), mk("d", b"dddd"));
        let note = |n: &'static str| -> Option<Notify> {
            let o = order.clone();
            Some(Box::new(move || o.lock().unwrap().push(n)))
        };
        let tag = |m: &str| ("ollama".to_string(), m.to_string());
        h.request(&a, Priority::Other, tag("a"), note("a"));
        h.request(&b, Priority::Shared, tag("b"), note("b"));
        h.request(&c, Priority::User, tag("c"), note("c"));
        h.request(&d, Priority::Shared, tag("d"), note("d"));
        // "d" stops being shared: its automatic job goes (its waiter is told). "a" isn't shared
        // either, but its job wasn't an automatic one: it stays, as do the user's and "b"'s.
        h.cancel_unshared(&|_, m| m == "b");
        assert_eq!(*order.lock().unwrap(), ["d"]);
        assert_eq!(h.status(&d), HashStatus::Idle);
        // The user's first, then shared, then the rest.
        h.run_queued();
        assert_eq!(*order.lock().unwrap(), ["d", "c", "b", "a"]);
        // A file that can't be read: failed, tried again only when the user asks.
        let gone = mk("gone", b"x");
        h.request(&gone, Priority::Other, tag("g"), None);
        std::fs::remove_file(&gone).unwrap();
        h.run_queued();
        assert_eq!(h.status(&gone), HashStatus::Failed);
    }

    /// The user's reads ("Check now") run on the normal-priority reader and go first; the automatic
    /// ones run on the background-priority reader and pause while a user's read is waiting.
    #[test]
    fn a_users_read_runs_at_normal_priority_and_ahead_of_automatic_ones() {
        let dir = tempfile::tempdir().unwrap();
        // Manual: the lane follows the job.
        let h = Hasher::manual(HashCache::new(dir.path().join("m.json")));
        let (auto, mine) = (dir.path().join("auto"), dir.path().join("mine"));
        std::fs::write(&auto, b"auto").unwrap();
        std::fs::write(&mine, b"mine").unwrap();
        let tag = || ("ollama".to_string(), "m".to_string());
        h.request(&auto, Priority::Shared, tag(), None);
        h.request(&mine, Priority::User, tag(), None);
        h.run_queued();
        let lanes: Vec<(PathBuf, Lane)> = h.recent_runs().into_iter().map(|r| (r.path, r.lane)).collect();
        assert_eq!(lanes, [(mine.clone(), Lane::User), (auto.clone(), Lane::Background)], "the user's first, on its own lane");

        // The real readers: a big automatic read is under way when the user asks for a small file.
        let h = Hasher::new(HashCache::new(dir.path().join("r.json")));
        let big = dir.path().join("big");
        std::fs::write(&big, vec![7u8; 48 * 1024 * 1024]).unwrap();
        let small = dir.path().join("small");
        std::fs::write(&small, b"small").unwrap();
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let note = |n: &'static str| -> Option<Notify> {
            let o = order.clone();
            Some(Box::new(move || o.lock().unwrap().push(n)))
        };
        h.request(&big, Priority::Shared, tag(), note("big"));
        while !matches!(h.status(&big), HashStatus::Running { .. }) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        h.request(&small, Priority::User, tag(), note("small"));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while order.lock().unwrap().len() < 2 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(*order.lock().unwrap(), ["small", "big"], "the user's read jumped the automatic one");
        let runs = h.recent_runs();
        let of = |p: &Path| runs.iter().find(|r| r.path == p).cloned().unwrap();
        assert_eq!(of(&small).lane, Lane::User);
        assert_eq!(of(&big).lane, Lane::Background);
        #[cfg(target_os = "macos")]
        {
            assert_eq!(of(&small).os_class, Some(libc::qos_class_t::QOS_CLASS_USER_INITIATED as u32), "normal priority");
            assert_eq!(of(&big).os_class, Some(libc::qos_class_t::QOS_CLASS_BACKGROUND as u32), "background priority");
        }

        // One read at a time: while the user's read runs, the automatic one waits.
        let (bg, mid) = (dir.path().join("bg"), dir.path().join("mid"));
        std::fs::write(&bg, vec![1u8; 48 * 1024 * 1024]).unwrap();
        std::fs::write(&mid, vec![2u8; 160 * 1024 * 1024]).unwrap();
        h.request(&bg, Priority::Shared, tag(), None);
        while !matches!(h.status(&bg), HashStatus::Running { .. }) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        h.request(&mid, Priority::User, tag(), None);
        while !matches!(h.status(&mid), HashStatus::Running { done, .. } if done > 0) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // The automatic reader stops at the end of its chunk and waits while the user's read runs;
        // while it waits, its count doesn't move.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while !h.pausing.load(Ordering::Relaxed) && matches!(h.status(&mid), HashStatus::Running { .. }) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(h.pausing.load(Ordering::Relaxed), "the automatic read paused for the user's");
        let bg_done = |h: &Hasher| match h.status(&bg) { HashStatus::Running { done, .. } => done, other => panic!("{other:?}") };
        let first = bg_done(&h);
        std::thread::sleep(std::time::Duration::from_millis(300));
        if h.pausing.load(Ordering::Relaxed) {
            assert_eq!(bg_done(&h), first, "no reading while paused");
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while !matches!(h.status(&bg), HashStatus::Done(_)) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(matches!(h.status(&bg), HashStatus::Done(_)), "and went on afterwards");

        // The user asks for the file the automatic reader is reading: it moves to the user's reader.
        let other = dir.path().join("other");
        std::fs::write(&other, vec![9u8; 48 * 1024 * 1024]).unwrap();
        h.request(&other, Priority::Shared, tag(), None);
        while !matches!(h.status(&other), HashStatus::Running { .. }) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        h.request(&other, Priority::User, tag(), None);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !matches!(h.status(&other), HashStatus::Done(_)) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let last = h.recent_runs().into_iter().rfind(|r| r.path == other).unwrap();
        assert_eq!(last.lane, Lane::User);
        assert!(matches!(h.status(&other), HashStatus::Done(_)));
    }

    /// Timing, by hand: `OH_TIME_FILE=<a big file> cargo test [--release] -p openhydra-agent --lib
    /// weights::tests::timing -- --ignored --nocapture`. Reads it on each reader (caches in a temp folder).
    #[test]
    #[ignore = "reads a large file named by OH_TIME_FILE"]
    fn timing_of_each_reader() {
        let file = PathBuf::from(std::env::var("OH_TIME_FILE").expect("OH_TIME_FILE"));
        for (name, priority) in [("user (normal priority)", Priority::User), ("automatic (background priority)", Priority::Shared)] {
            let dir = tempfile::tempdir().unwrap();
            let h = Hasher::new(HashCache::new(dir.path().join("c.json")));
            let started = std::time::Instant::now();
            h.request(&file, priority, ("t".into(), "t".into()), None);
            while !matches!(h.status(&file), HashStatus::Done(_)) {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            eprintln!("{name}: {} bytes in {:?}", std::fs::metadata(&file).unwrap().len(), started.elapsed());
        }
    }

    #[test]
    fn the_cache_keeps_the_newest_entries_up_to_its_limit() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.json");
        let entries = (0..HASH_CACHE_MAX as u64)
            .map(|i| HashEntry { key: FileKey { path: format!("/f{i}"), size: i, mtime_ns: 0, dev: 0, ino: 0 }, sha256: ABC.into(), at_ms: i + 1 })
            .collect();
        std::fs::write(&path, serde_json::to_vec(&HashCacheFile { format: 1, entries }).unwrap()).unwrap();
        let cache = HashCache::new(path.clone());
        let new = FileKey { path: "/new".into(), size: 1, mtime_ns: 0, dev: 0, ino: 0 };
        cache.put(&new, ABC);
        let kept: HashCacheFile = read_json_file(&path, HASH_CACHE_FILE_MAX);
        assert_eq!(kept.entries.len(), HASH_CACHE_MAX);
        assert!(!kept.entries.iter().any(|e| e.key.path == "/f0"), "the oldest went");
        assert_eq!(cache.get(&new).as_deref(), Some(ABC));
        // Not a hash: never kept. A broken cache file reads as empty.
        cache.put(&FileKey { path: "/bad".into(), size: 1, mtime_ns: 0, dev: 0, ino: 0 }, "nothex");
        assert!(cache.get(&FileKey { path: "/bad".into(), size: 1, mtime_ns: 0, dev: 0, ino: 0 }).is_none());
        std::fs::write(&path, b"{not json").unwrap();
        assert!(cache.get(&new).is_none());
    }

    #[test]
    fn digest_now_reuses_the_shared_cache() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("m.gguf");
        std::fs::write(&file, b"abc").unwrap();
        assert_eq!(digest_now(&file).unwrap(), format!("sha256:{ABC}"));
        let cache = default_cache().unwrap();
        let key = file_key(&file).unwrap();
        assert_eq!(cache.get(&key).as_deref(), Some(ABC), "kept for the other process");
        // What the cache says for this exact file is used (it is not read again).
        let other = "0".repeat(64);
        cache.put(&key, &other);
        assert_eq!(digest_now(&file).unwrap(), format!("sha256:{other}"));
    }
}
