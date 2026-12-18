// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! **Add it to Ollama** (Models › Discover, contract `discover-contract.md` item 7): a GGUF file that
//! passed the fingerprint check, copied into Ollama through Ollama's own HTTP API
//! (`POST /api/blobs/sha256:<hex>`, then `POST /api/create`). Ollama checks the copy against that
//! fingerprint itself.
//!
//! Nothing is replaced: a model with the same name and another file is refused. The file itself is
//! only read. Nothing here shares the model; the caller decides who can use it.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::Value;

use crate::weights_check::is_local;

/// Left free on the disk after the copy.
pub const ROOM_LEFT: u64 = 1024 * 1024 * 1024;
/// The short requests (names, a model's record).
const SHORT: Duration = Duration::from_secs(20);
/// Making the model from the copied file.
const CREATE: Duration = Duration::from_secs(15 * 60);
/// The largest short answer read.
const ANSWER_CAP: u64 = 8 * 1024 * 1024;

/// What to add.
#[derive(Debug, Clone)]
pub struct Import<'a> {
    /// Ollama's address (`http://127.0.0.1:11434`).
    pub base: &'a str,
    /// `hf.co/<org>/<repo>:<version>`.
    pub name: &'a str,
    pub file: &'a Path,
    /// The file's SHA-256 (64 hex), from the check.
    pub sha256: &'a str,
    pub size: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Imported {
    Created,
    /// Ollama already has this name with this very file: nothing was done.
    AlreadyThere,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportError {
    NotAnswering,
    /// Ollama has a model with this name and another file (or one whose file isn't known).
    NameTaken,
    NoRoom { need: u64, free: u64 },
    Cancelled,
    FileChanged,
    /// The caller couldn't keep the model on this computer only: nothing was created.
    NotKeptPrivate(String),
    /// Ollama's own words, shortened.
    Refused(String),
}

/// Where the import is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Copying { done: u64, total: u64 },
    /// Ollama makes the model; it can't be stopped from here (a few seconds).
    Creating,
}

type Progress = dyn Fn(Step) + Send + Sync;

/// Reads the file for the request's body, counting, and stops with an error once cancelled.
struct Counted {
    file: File,
    done: u64,
    total: u64,
    cancel: Arc<AtomicBool>,
    progress: Arc<Progress>,
}

impl Read for Counted {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(io::Error::other("cancelled"));
        }
        let n = self.file.read(buf)?;
        self.done += n as u64;
        (self.progress)(Step::Copying { done: self.done, total: self.total });
        Ok(n)
    }
}

/// One line of Ollama's, plain and short.
fn words(s: &str) -> String {
    crate::web_search::clean(s, 200)
}

struct Api {
    http: reqwest::blocking::Client,
    base: String,
}

impl Api {
    fn new(base: &str) -> Result<Self, ImportError> {
        let mut b = reqwest::blocking::Client::builder().redirect(reqwest::redirect::Policy::none()).connect_timeout(Duration::from_secs(5)).timeout(None::<Duration>);
        if is_local(base) {
            b = b.no_proxy();
        }
        Ok(Self { http: b.build().map_err(|_| ImportError::NotAnswering)?, base: base.trim().trim_end_matches('/').to_string() })
    }

    fn json(&self, rb: reqwest::blocking::RequestBuilder) -> Option<(u16, Value)> {
        let resp = rb.timeout(SHORT).send().ok()?;
        let status = resp.status().as_u16();
        let mut body = Vec::new();
        resp.take(ANSWER_CAP).read_to_end(&mut body).ok()?;
        Some((status, serde_json::from_slice(&body).unwrap_or(Value::Null)))
    }

    /// The names of the models Ollama has.
    fn names(&self) -> Result<Vec<String>, ImportError> {
        match self.json(self.http.get(format!("{}/api/tags", self.base))) {
            Some((200, v)) if v.get("models").is_some() => {
                Ok(v["models"].as_array().map(|a| a.iter().filter_map(|m| m.get("name").and_then(Value::as_str).map(str::to_string)).collect()).unwrap_or_default())
            }
            _ => Err(ImportError::NotAnswering),
        }
    }

    /// Take the model `name` away again (it couldn't be kept to this computer).
    fn delete(&self, name: &str) {
        let body = serde_json::json!({ "model": name, "name": name }).to_string();
        let _ = self.http.delete(format!("{}/api/delete", self.base)).header("content-type", "application/json").body(body).timeout(SHORT).send();
    }

    fn modelfile(&self, name: &str) -> Option<String> {
        let body = serde_json::json!({ "model": name, "name": name }).to_string();
        match self.json(self.http.post(format!("{}/api/show", self.base)).header("content-type", "application/json").body(body)) {
            Some((200, v)) => v.get("modelfile").and_then(Value::as_str).map(str::to_string),
            _ => None,
        }
    }
}

/// The files a model is made of, as its Modelfile names them (`FROM …/blobs/sha256-<hex>`, and
/// `ADAPTER` the same way): the folder and the fingerprint (`sha256:<hex>`) of each.
fn model_files(modelfile: &str) -> Vec<(PathBuf, String)> {
    let one = |l: &str| {
        let l = l.trim();
        let p = Path::new(l.strip_prefix("FROM ").or_else(|| l.strip_prefix("ADAPTER "))?.trim().trim_matches('"'));
        let hex = p.file_name()?.to_str()?.strip_prefix("sha256-").filter(|h| crate::pirateface::is_sha256_hex(h))?;
        Some((p.parent()?.to_path_buf(), format!("sha256:{hex}")))
    };
    modelfile.lines().filter_map(one).collect()
}

/// The folder Ollama keeps its files in, from a model it has.
fn blobs_folder(modelfile: &str) -> Option<PathBuf> {
    model_files(modelfile).into_iter().map(|(d, _)| d).find(|d| d.is_absolute())
}

/// Where Ollama keeps its models when none of them says: `OLLAMA_MODELS`, the Linux service's
/// folder when there is one, else `~/.ollama/models`.
fn usual_folder() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("OLLAMA_MODELS").filter(|d| !d.is_empty()) {
        return Some(PathBuf::from(d));
    }
    let service = Path::new("/usr/share/ollama");
    if cfg!(target_os = "linux") && service.is_dir() {
        return Some(service.to_path_buf());
    }
    std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(|h| PathBuf::from(h).join(".ollama").join("models"))
}

/// Bytes free for this account on the disk holding `path` (or its nearest folder that exists).
/// `None` when the system doesn't say.
pub fn free_bytes(path: &Path) -> Option<u64> {
    path.ancestors().find_map(free_at)
}

#[cfg(unix)]
#[allow(clippy::unnecessary_cast)] // the field types differ between macOS and Linux
fn free_at(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok().filter(|c| !c.as_bytes().is_empty())?;
    // SAFETY: a NUL-terminated path and a zeroed struct the call fills in; read only when it returned 0.
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(c.as_ptr(), &mut s) == 0).then(|| (s.f_bavail as u64).saturating_mul(s.f_frsize as u64))
    }
}

#[cfg(windows)]
fn free_at(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(dir: *const u16, free_to_caller: *mut u64, total: *mut u64, free: *mut u64) -> i32;
    }
    if path.as_os_str().is_empty() {
        return None;
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut free = 0u64;
    // SAFETY: a NUL-terminated wide path, one valid out-pointer, and two the call allows to be null.
    (unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) } != 0).then_some(free)
}

/// The unfinished copies in Ollama's folder of files: it writes a copy as `sha256-<digits>` and renames
/// it when it is whole.
fn unfinished(folder: &Path) -> std::collections::BTreeSet<PathBuf> {
    let is = |n: &str| n.strip_prefix("sha256-").is_some_and(|d| !d.is_empty() && d.len() < 64 && d.bytes().all(|b| b.is_ascii_digit()));
    std::fs::read_dir(folder).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(is)).collect()
}

/// Take away the unfinished copies in `folder` that weren't there `before` ours began, for a few
/// seconds: Ollama lets go of one only when it notices that we stopped. On Windows it can't remove it
/// itself (it tries while it has the file open, `NewLayer` in Ollama 0.40; gigabytes stayed until some
/// later start, Windows run 17 Dec 2026), and one that is still being written can't be removed there.
fn clear_unfinished(folder: &Path, before: &std::collections::BTreeSet<PathBuf>, wait: Duration) {
    let until = std::time::Instant::now() + wait;
    let mut removed = false;
    loop {
        let left: Vec<PathBuf> = unfinished(folder).difference(before).cloned().collect();
        removed |= left.iter().any(|p| std::fs::remove_file(p).is_ok());
        if (removed && unfinished(folder).is_subset(before)) || std::time::Instant::now() >= until {
            return;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// A model's name as Ollama reads it: host, namespace, model and tag, its defaults filled in.
fn name_parts(name: &str) -> Option<[&str; 4]> {
    let (path, tag) = match name.rsplit_once(':') {
        Some((p, t)) if !t.contains('/') => (p, t),
        _ => (name, "latest"),
    };
    match path.split('/').collect::<Vec<_>>().as_slice() {
        [m] => Some(["registry.ollama.ai", "library", m, tag]),
        [ns, m] => Some(["registry.ollama.ai", ns, m, tag]),
        [h, ns, m] => Some([h, ns, m, tag]),
        _ => None,
    }
}

/// The spelling Ollama gives `name` when it makes a new model under it, from the names it has
/// (`existing`), as its `getExistingName` does (`server/routes.go`, read 17 Dec 2026): the host,
/// namespace and model of the one that matches the most of them in that order, whatever the case;
/// the tag as it is. Where several match as much, which one it takes isn't known here: the name it
/// really gave is read back after.
fn spelled_as_ollama(name: &str, existing: &[String]) -> String {
    let Some(n) = name_parts(name) else { return name.to_string() };
    let mut best: Option<([&str; 4], usize)> = None;
    for e in existing.iter().filter_map(|e| name_parts(e)) {
        let len = (0..3).take_while(|k| e[*k].eq_ignore_ascii_case(n[*k])).count();
        if len > best.map_or(0, |(_, l)| l) {
            best = Some((e, len));
        }
    }
    let Some((e, len)) = best else { return name.to_string() };
    let part = |k: usize| if k < len { e[k] } else { n[k] };
    if name.split('/').count() == 3 { format!("{}/{}/{}:{}", part(0), part(1), part(2), n[3]) } else { name.to_string() }
}

/// Copy `i.file` into Ollama and make the model `i.name` from it. In order: the name is free (or has
/// this very file already), the disk has room for the copy (`free`; only for an Ollama on this
/// computer, and not when Ollama already holds the file), the copy, `keep` (the caller keeps the new
/// model to this computer, under the name given; an error stops it), the model. `cancel` stops the
/// copy. Answers with the name the model has in Ollama, which may spell `i.name` otherwise (17 Dec
/// 2026: Ollama takes the capitals of a model it has from the same repository): kept to this
/// computer under that spelling before this returns.
pub fn import(i: &Import, free: &dyn Fn(&Path) -> Option<u64>, keep: &dyn Fn(&str) -> Result<(), String>, progress: Arc<Progress>, cancel: Arc<AtomicBool>) -> Result<(Imported, String), ImportError> {
    let api = Api::new(i.base)?;
    let digest = format!("sha256:{}", i.sha256);
    let names = api.names()?;
    if let Some(there) = names.iter().find(|n| n.eq_ignore_ascii_case(i.name)) {
        // The same only when it is made of this one file.
        let has = api.modelfile(there).map(|m| model_files(&m)).unwrap_or_default();
        return if matches!(has.as_slice(), [(_, d)] if *d == digest) { Ok((Imported::AlreadyThere, there.clone())) } else { Err(ImportError::NameTaken) };
    }
    let name = spelled_as_ollama(i.name, &names);
    let blob = format!("{}/api/blobs/{digest}", api.base);
    let has_blob = api.http.head(&blob).timeout(SHORT).send().is_ok_and(|r| r.status().as_u16() == 200);
    if !has_blob {
        let mut blobs = None;
        if is_local(i.base) {
            let known = names.iter().take(3).find_map(|n| api.modelfile(n).and_then(|m| blobs_folder(&m)));
            blobs = known.clone().or_else(|| usual_folder().map(|f| f.join("blobs"))).map(|f| (unfinished(&f), f));
            let folder = known.or_else(usual_folder);
            let need = i.size.saturating_add(ROOM_LEFT);
            if let Some(free) = folder.and_then(|f| free(&f)).filter(|f| *f < need) {
                return Err(ImportError::NoRoom { need, free });
            }
        }
        let file = File::open(i.file).map_err(|_| ImportError::FileChanged)?;
        if !file.metadata().is_ok_and(|m| m.is_file() && m.len() == i.size) {
            return Err(ImportError::FileChanged);
        }
        progress(Step::Copying { done: 0, total: i.size });
        let body = Counted { file, done: 0, total: i.size, cancel: Arc::clone(&cancel), progress: Arc::clone(&progress) };
        let sent = api.http.post(&blob).header("content-type", "application/octet-stream").body(reqwest::blocking::Body::sized(body, i.size)).send();
        if let (true, Some((before, folder))) = (cfg!(windows) && (sent.is_err() || cancel.load(Ordering::SeqCst)), blobs) {
            std::thread::spawn(move || clear_unfinished(&folder, &before, Duration::from_secs(20)));
        }
        if cancel.load(Ordering::SeqCst) {
            return Err(ImportError::Cancelled);
        }
        let resp = sent.map_err(|_| ImportError::Refused("the copy stopped before it finished".into()))?;
        if !resp.status().is_success() {
            let mut body = Vec::new();
            let _ = resp.take(4096).read_to_end(&mut body);
            let said = serde_json::from_slice::<Value>(&body).ok().and_then(|v| v.get("error").and_then(Value::as_str).map(words));
            return Err(ImportError::Refused(said.unwrap_or_else(|| "it didn't take the file".into())));
        }
    }
    if cancel.load(Ordering::SeqCst) {
        return Err(ImportError::Cancelled);
    }
    keep(&name).map_err(ImportError::NotKeptPrivate)?;
    progress(Step::Creating);
    let file_name = i.file.file_name().map(|n| n.to_string_lossy().into_owned()).filter(|n| n.to_ascii_lowercase().ends_with(".gguf") && n.is_ascii()).unwrap_or_else(|| "model.gguf".into());
    let mut files = serde_json::Map::new();
    files.insert(file_name, Value::String(digest));
    let body = serde_json::json!({ "model": name, "files": files, "stream": true }).to_string();
    let stopped = |why: &str| ImportError::Refused(why.to_string());
    let resp = api.http.post(format!("{}/api/create", api.base)).timeout(CREATE).header("content-type", "application/json").body(body).send().map_err(|_| stopped("it stopped answering"))?;
    let ok = resp.status().is_success();
    for line in BufReader::new(resp.take(ANSWER_CAP)).lines() {
        let Ok(line) = line else { break };
        let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
        if let Some(e) = v.get("error").and_then(Value::as_str) {
            return Err(ImportError::Refused(words(e)));
        }
        if ok && v.get("status").and_then(Value::as_str) == Some("success") {
            return made_as(&api, &name, keep);
        }
    }
    Err(stopped("it didn't say the model was made"))
}

/// The name the model made as `name` has in Ollama now. Another spelling (two models it has matched
/// alike) is kept to this computer first; if it can't be, the model is taken away again.
fn made_as(api: &Api, name: &str, keep: &dyn Fn(&str) -> Result<(), String>) -> Result<(Imported, String), ImportError> {
    let Some(real) = api.names().ok().and_then(|n| n.into_iter().find(|n| n.eq_ignore_ascii_case(name))) else { return Ok((Imported::Created, name.to_string())) };
    if real != name {
        if let Err(why) = keep(&real) {
            api.delete(&real);
            return Err(ImportError::NotKeptPrivate(why));
        }
    }
    Ok((Imported::Created, real))
}

/// A progress function that passes a [`Step::Copying`] on only every `every` (and the last one).
pub fn calmed(every: Duration, f: impl Fn(Step) + Send + Sync + 'static) -> Arc<Progress> {
    let last: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    Arc::new(move |s| {
        if let Step::Copying { done, total } = s {
            let mut l = last.lock().unwrap_or_else(|e| e.into_inner());
            if done < total && l.is_some_and(|at| at.elapsed() < every) {
                return;
            }
            *l = Some(std::time::Instant::now());
        }
        f(s);
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::Write;
    use std::net::TcpListener;

    const NAME: &str = "hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M";

    fn sha(b: &[u8]) -> String {
        use sha2::Digest;
        hex::encode(sha2::Sha256::digest(b))
    }

    /// A stand-in for Ollama on this computer: the models it has (name → Modelfile), the files it
    /// holds, and every request it got ("POST /api/create", with the body for that one).
    #[derive(Default)]
    struct Ollama {
        models: HashMap<String, String>,
        blobs: HashMap<String, Vec<u8>>,
        log: Vec<String>,
        create_says: Option<String>,
        blob_status: Option<(u16, String)>,
        /// The spelling a model it makes gets (its own pick among names that match alike).
        made_as: Option<String>,
    }

    fn serve(o: Ollama) -> (String, Arc<Mutex<Ollama>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        let o = Arc::new(Mutex::new(o));
        let state = Arc::clone(&o);
        std::thread::spawn(move || {
            for c in l.incoming() {
                let Ok(mut c) = c else { break };
                let mut r = BufReader::new(c.try_clone().unwrap());
                let mut line = String::new();
                if r.read_line(&mut line).unwrap_or(0) == 0 {
                    continue;
                }
                let (mut len, mut h) = (0usize, String::new());
                while r.read_line(&mut h).unwrap_or(0) > 2 {
                    if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap();
                    }
                    h.clear();
                }
                let mut body = vec![0; len];
                let whole = r.read_exact(&mut body).is_ok();
                let req: Vec<&str> = line.split_whitespace().take(2).collect();
                let mut s = state.lock().unwrap();
                s.log.push(if req[1] == "/api/create" { format!("{} {} {}", req[0], req[1], String::from_utf8_lossy(&body)) } else { req.join(" ") });
                let digest = req[1].strip_prefix("/api/blobs/").map(str::to_string);
                let (status, out) = match (req[0], req[1]) {
                    ("GET", "/api/tags") => (200, serde_json::json!({ "models": s.models.keys().map(|n| serde_json::json!({ "name": n })).collect::<Vec<_>>() }).to_string()),
                    ("POST", "/api/show") => {
                        let v: Value = serde_json::from_slice(&body).unwrap();
                        match s.models.get(v["model"].as_str().unwrap()) {
                            Some(m) => (200, serde_json::json!({ "modelfile": m }).to_string()),
                            None => (404, "{}".into()),
                        }
                    }
                    ("HEAD", _) => (if s.blobs.contains_key(&digest.unwrap()) { 200 } else { 404 }, String::new()),
                    ("POST", "/api/create") => {
                        let says = s.create_says.clone().unwrap_or("{\"status\":\"parsing GGUF\"}\n{\"status\":\"success\"}\n".into());
                        if says.contains("success") {
                            let asked: Value = serde_json::from_slice(&body).unwrap();
                            let made = s.made_as.clone().unwrap_or_else(|| asked["model"].as_str().unwrap().to_string());
                            s.models.insert(made, String::new());
                        }
                        (200, says)
                    }
                    ("DELETE", "/api/delete") => {
                        let v: Value = serde_json::from_slice(&body).unwrap();
                        s.models.remove(v["model"].as_str().unwrap());
                        (200, String::new())
                    }
                    ("POST", _) if !whole => continue,
                    ("POST", _) => match s.blob_status.clone() {
                        Some(x) => x,
                        // As Ollama does: the copy must be the fingerprint it was sent under.
                        None if digest.as_deref() == Some(&format!("sha256:{}", sha(&body))) => {
                            s.blobs.insert(digest.unwrap(), body);
                            (201, String::new())
                        }
                        None => (400, "{\"error\":\"digest mismatch\"}".into()),
                    },
                    _ => (404, "{}".into()),
                };
                drop(s);
                let _ = write!(c, "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{out}", out.len());
            }
        });
        (base, o)
    }

    struct Case {
        _dir: tempfile::TempDir,
        file: PathBuf,
        sha: String,
        size: u64,
    }
    fn case(bytes: &[u8]) -> Case {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("m-q4_k_m.gguf");
        std::fs::write(&file, bytes).unwrap();
        Case { _dir: dir, file, sha: sha(bytes), size: bytes.len() as u64 }
    }
    impl Case {
        fn import<'a>(&'a self, base: &'a str) -> Import<'a> {
            Import { base, name: NAME, file: &self.file, sha256: &self.sha, size: self.size }
        }
    }
    const ROOMY: fn(&Path) -> Option<u64> = |_| Some(u64::MAX);
    fn quiet() -> Arc<Progress> {
        Arc::new(|_| {})
    }
    fn go() -> Arc<AtomicBool> {
        Arc::default()
    }

    #[test]
    fn what_an_unfinished_copy_leaves_is_taken_away_and_nothing_else() {
        let dir = tempfile::tempdir().unwrap();
        let at = |n: &str| dir.path().join(n);
        let whole = format!("sha256-{}", "1".repeat(64));
        for n in [whole.as_str(), "sha256-111", "sha256-", "sha256-12ab", "sha256-5-partial-0", "other"] {
            std::fs::write(at(n), "x").unwrap();
        }
        let before = unfinished(dir.path());
        assert_eq!(before, [at("sha256-111")].into());
        std::fs::write(at("sha256-2345"), "x").unwrap();
        clear_unfinished(dir.path(), &before, Duration::from_secs(5));
        assert!(!at("sha256-2345").exists());
        for n in [whole.as_str(), "sha256-111", "sha256-", "sha256-12ab", "sha256-5-partial-0", "other"] {
            assert!(at(n).exists(), "{n}");
        }
        // Nothing there: it gives up after its wait.
        let t = std::time::Instant::now();
        clear_unfinished(&at("nowhere"), &before, Duration::from_millis(100));
        assert!(t.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn a_file_is_copied_then_made_into_a_model_under_its_own_name() {
        let c = case(&vec![7u8; 300_000]);
        let (base, o) = serve(Ollama::default());
        let steps = Arc::new(Mutex::new(Vec::new()));
        let (s2, o2) = (Arc::clone(&steps), Arc::clone(&o));
        let before = move |_: &str| {
            assert!(!o2.lock().unwrap().log.iter().any(|l| l.contains("/api/create")), "kept private before the model exists");
            Ok(())
        };
        let r = import(&c.import(&base), &ROOMY, &before, Arc::new(move |s| s2.lock().unwrap().push(s)), go());
        assert_eq!(r, Ok((Imported::Created, NAME.to_string())));
        let o = o.lock().unwrap();
        assert_eq!(o.blobs.get(&format!("sha256:{}", c.sha)).map(Vec::len), Some(300_000));
        let create = o.log.iter().find_map(|l| l.strip_prefix("POST /api/create ")).unwrap();
        assert_eq!(serde_json::from_str::<Value>(create).unwrap(), serde_json::json!({ "model": NAME, "files": { "m-q4_k_m.gguf": format!("sha256:{}", c.sha) }, "stream": true }));
        let steps = steps.lock().unwrap();
        assert_eq!(steps.first(), Some(&Step::Copying { done: 0, total: 300_000 }));
        assert!(steps.contains(&Step::Copying { done: 300_000, total: 300_000 }));
        assert_eq!(steps.last(), Some(&Step::Creating));
        assert!(c.file.exists(), "the file itself is only read");
    }

    #[test]
    fn a_name_with_another_file_is_refused_and_the_same_file_is_already_there() {
        let c = case(b"gguf");
        let from = |h: &str| format!("FROM /Users/x/.ollama/models/blobs/sha256-{h}\nTEMPLATE x\n");
        for (modelfile, want) in [(from(&c.sha), Ok(Imported::AlreadyThere)), (from(&"0".repeat(64)), Err(ImportError::NameTaken)), ("FROM scratch".into(), Err(ImportError::NameTaken)), (format!("{}ADAPTER /x/blobs/sha256-{}\n", from(&c.sha), "2".repeat(64)), Err(ImportError::NameTaken))] {
            // Ollama takes names whatever their case.
            let (base, o) = serve(Ollama { models: HashMap::from([(NAME.to_lowercase(), modelfile)]), ..Default::default() });
            assert_eq!(import(&c.import(&base), &ROOMY, &|_| panic!("nothing to make"), quiet(), go()).map(|(i, _)| i), want);
            assert!(o.lock().unwrap().log.iter().all(|l| l == "GET /api/tags" || l == "POST /api/show"), "nothing was copied or made");
        }
    }

    #[test]
    fn room_for_the_copy_is_checked_where_ollama_keeps_its_files() {
        let c = case(b"gguf");
        // An absolute path of this system (Windows' has a drive).
        let blobs = if cfg!(windows) { r"D:\Big\ollama\blobs" } else { "/Volumes/Big/ollama/blobs" };
        let file = Path::new(blobs).join(format!("sha256-{}", "1".repeat(64)));
        let models = || HashMap::from([("llama3.2:1b".to_string(), format!("FROM {}\n", file.display()))]);
        let (base, o) = serve(Ollama { models: models(), ..Default::default() });
        let asked = Mutex::new(None);
        let small = |p: &Path| {
            *asked.lock().unwrap() = Some(p.to_path_buf());
            Some(ROOM_LEFT + 3)
        };
        assert_eq!(import(&c.import(&base), &small, &|_| panic!(), quiet(), go()), Err(ImportError::NoRoom { need: ROOM_LEFT + 4, free: ROOM_LEFT + 3 }));
        assert_eq!(asked.lock().unwrap().as_deref(), Some(Path::new(blobs)));
        assert!(!o.lock().unwrap().log.iter().any(|l| l.starts_with("POST /api/blobs")), "nothing copied");
        // Ollama holds the file already: no copy, so no room needed.
        let (base, o) = serve(Ollama { models: models(), blobs: HashMap::from([(format!("sha256:{}", c.sha), b"gguf".to_vec())]), ..Default::default() });
        assert_eq!(import(&c.import(&base), &small, &|_| Ok(()), quiet(), go()).map(|(i, _)| i), Ok(Imported::Created));
        assert!(!o.lock().unwrap().log.iter().any(|l| l.starts_with("POST /api/blobs")));
        // The system doesn't say: Ollama's own answer decides.
        let (base, _) = serve(Ollama::default());
        assert_eq!(import(&c.import(&base), &|_| None, &|_| Ok(()), quiet(), go()).map(|(i, _)| i), Ok(Imported::Created));
    }

    #[test]
    fn cancelling_the_copy_makes_no_model() {
        let c = case(&vec![1u8; 4 * 1024 * 1024]);
        let (base, o) = serve(Ollama::default());
        let cancel = go();
        let c2 = Arc::clone(&cancel);
        let r = import(
            &c.import(&base),
            &ROOMY,
            &|_| panic!("made after a cancel"),
            Arc::new(move |s| {
                if matches!(s, Step::Copying { done, .. } if done > 0) {
                    c2.store(true, Ordering::SeqCst)
                }
            }),
            cancel,
        );
        assert_eq!(r, Err(ImportError::Cancelled));
        {
            let o = o.lock().unwrap();
            assert!(o.blobs.is_empty() && !o.log.iter().any(|l| l.contains("/api/create")));
        }
        // Nothing to copy (Ollama holds the file): a cancel still stops it before the model is made.
        let (base, o) = serve(Ollama { blobs: HashMap::from([(format!("sha256:{}", c.sha), Vec::new())]), ..Default::default() });
        let cancelled = Arc::new(AtomicBool::new(true));
        assert_eq!(import(&c.import(&base), &ROOMY, &|_| Ok(()), quiet(), cancelled), Err(ImportError::Cancelled));
        assert!(!o.lock().unwrap().log.iter().any(|l| l.contains("/api/create")));
    }

    #[test]
    fn failures_are_told_apart() {
        let c = case(b"gguf");
        let run = |o: Ollama| {
            let (base, _) = serve(o);
            import(&c.import(&base), &ROOMY, &|_| Ok(()), quiet(), go()).map(|(i, _)| i)
        };
        // Nothing listens there.
        let free = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        assert_eq!(import(&c.import(&format!("http://{free}")), &ROOMY, &|_| Ok(()), quiet(), go()), Err(ImportError::NotAnswering));
        assert_eq!(run(Ollama { blob_status: Some((500, "{\"error\":\"no space\\nleft\"}".into())), ..Default::default() }), Err(ImportError::Refused("no space left".into())));
        assert_eq!(run(Ollama { create_says: Some("{\"error\":\"unsupported architecture\"}\n".into()), ..Default::default() }), Err(ImportError::Refused("unsupported architecture".into())));
        assert!(matches!(run(Ollama { create_says: Some("{\"status\":\"parsing GGUF\"}\n".into()), ..Default::default() }), Err(ImportError::Refused(_))), "an answer that just ends isn't a success");
        // The model couldn't be kept to this computer: it isn't made.
        let (base, o) = serve(Ollama::default());
        assert_eq!(import(&c.import(&base), &ROOMY, &|_| Err("locked".into()), quiet(), go()), Err(ImportError::NotKeptPrivate("locked".into())));
        assert!(!o.lock().unwrap().log.iter().any(|l| l.contains("/api/create")));
        // Changed since the check: Ollama refuses the copy by its fingerprint; a new size before that.
        std::fs::write(&c.file, b"fugg").unwrap();
        assert!(matches!(run(Ollama::default()), Err(ImportError::Refused(_))));
        std::fs::write(&c.file, b"longer now").unwrap();
        assert_eq!(run(Ollama::default()), Err(ImportError::FileChanged));
    }

    /// Ollama gives a new name the capitals of a model it has from the same place (its
    /// `getExistingName`, 17 Dec 2026): the name kept to this computer is the one it will have.
    #[test]
    fn a_new_name_takes_the_spelling_ollama_will_give_it() {
        let c = case(b"gguf");
        let kept = Arc::new(Mutex::new(Vec::new()));
        let k2 = Arc::clone(&kept);
        let keep = move |n: &str| {
            k2.lock().unwrap().push(n.to_string());
            Ok(())
        };
        let (base, o) = serve(Ollama { models: HashMap::from([("hf.co/qwen/other:Q8_0".to_string(), String::new())]), ..Default::default() });
        let got = import(&c.import(&base), &ROOMY, &keep, quiet(), go()).unwrap();
        let sent: Value = serde_json::from_str(o.lock().unwrap().log.iter().find_map(|l| l.strip_prefix("POST /api/create ")).unwrap()).unwrap();
        assert_eq!(sent["model"], "hf.co/qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M");
        assert_eq!(got, (Imported::Created, "hf.co/qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M".to_string()));
        assert_eq!(*kept.lock().unwrap(), ["hf.co/qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M"]);
        // The longest match decides: the repository too, the tag never.
        let have = ["hf.co/QWEN/x:1".to_string(), "hf.co/qwen/qwen2.5-0.5b-instruct-gguf:q8_0".to_string(), "llama3:8b".to_string()];
        assert_eq!(spelled_as_ollama(NAME, &have), "hf.co/qwen/qwen2.5-0.5b-instruct-gguf:Q4_K_M");
        assert_eq!(spelled_as_ollama(NAME, &["llama3:8b".to_string()]), NAME);
        // Ollama picked another spelling after all: that one is kept here too, before it answers.
        kept.lock().unwrap().clear();
        let other = "hf.co/QWEN/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M";
        let (base, _) = serve(Ollama { made_as: Some(other.into()), ..Default::default() });
        assert_eq!(import(&c.import(&base), &ROOMY, &keep, quiet(), go()).unwrap().1, other);
        assert_eq!(*kept.lock().unwrap(), [NAME, other]);
        // It can't be: the model is taken away again.
        let (base, o) = serve(Ollama { made_as: Some(other.into()), ..Default::default() });
        let only_asked = |n: &str| if n == NAME { Ok(()) } else { Err("locked".to_string()) };
        assert_eq!(import(&c.import(&base), &ROOMY, &only_asked, quiet(), go()), Err(ImportError::NotKeptPrivate("locked".into())));
        assert!(o.lock().unwrap().models.is_empty());
        // Already there under other capitals: its own spelling comes back.
        let from = format!("FROM /x/blobs/sha256-{}\n", c.sha);
        let (base, _) = serve(Ollama { models: HashMap::from([(NAME.to_lowercase(), from)]), ..Default::default() });
        assert_eq!(import(&c.import(&base), &ROOMY, &|_| panic!(), quiet(), go()), Ok((Imported::AlreadyThere, NAME.to_lowercase())));
    }

    #[test]
    fn free_space_is_read_for_a_folder_that_may_not_exist_yet() {
        let dir = tempfile::tempdir().unwrap();
        assert!(free_bytes(&dir.path().join("not/here/yet")).is_some_and(|b| b > 0));
        let blobs = dir.path().join("blobs");
        assert_eq!(blobs_folder(&format!("# x\nFROM {}\n", blobs.join(format!("sha256-{}", "0".repeat(64))).display())), Some(blobs));
        assert_eq!(blobs_folder("FROM llama3\n"), None);
    }
}
