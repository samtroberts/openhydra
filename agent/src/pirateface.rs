// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! **Pirate Face** (pirateface.co), an unrelated index of open model files as torrents: looking a
//! model's files up there, and "Published file, by Pirate Face's record" (contract:
//! `docs/plans-2026-12-11/pirateface-contract.md`).
//!
//! * [`PirateFace::lookup_now`] ("Look it up on Pirate Face") sends the SHA-256 fingerprints the app
//!   already holds for a model's files and reads which repositories list them, how many people seed
//!   the first few, and whether a licence must be accepted on Pirate Face first.
//! * [`PirateFace::check_now`] ("Check with Pirate Face") reads this computer's copy itself (when it
//!   hasn't yet), sends those fingerprints only, and says whether Pirate Face lists them under the
//!   repository the model's source names.
//!
//! **Only on a click.** Nothing here runs by itself: the app calls these two on a button that names
//! Pirate Face, and never in a private deployment. (Models › Discover, `discover.rs`, uses this
//! module's requests and transport too, under its own rules.) [`PirateFace::status`] never asks anyone.
//!
//! **What leaves the computer:** 64-hex SHA-256 fingerprints (at most [`MAX_HASHES`]) and, for a
//! lookup, at most [`MAX_TORRENT_ASKS`] repository names taken from Pirate Face's own answer. Never a
//! name, a path, a peer id or an engine.
//!
//! **Display only.** Nothing that decides trust, routing, reputation, credits, scoring, cards or
//! adverts reads this module (a test below scans those files). Answers are kept in memory only.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Serialize;
use serde_json::Value;

use crate::weights::{HashStatus, Hasher, Priority};
use crate::weights_check::{Located, NetError, Role, WhyNot};

/// The only host asked.
pub const HOST: &str = "pirateface.co";
/// The whole request, redirects included.
pub const TIMEOUT: Duration = Duration::from_secs(10);
/// Redirects followed, each on [`HOST`] only.
pub const MAX_REDIRECTS: usize = 3;
/// The largest answer read.
pub const ANSWER_CAP: usize = 512 * 1024;
/// The most fingerprints sent at once (Pirate Face takes up to 100).
pub const MAX_HASHES: usize = 64;
/// The most listings read for one fingerprint.
pub const MAX_ENTRIES_PER_HASH: usize = 256;
/// The most repositories a lookup shows.
pub const MAX_REPOS_SHOWN: usize = 8;
/// The most repositories whose seeders a lookup asks for.
pub const MAX_TORRENT_ASKS: usize = 3;
/// The most other repositories a check names.
pub const MAX_OTHERS: usize = 5;
/// The User-Agent: the app's name only.
pub const USER_AGENT: &str = "openhydra";
/// The largest count kept (seeders, downloaders).
const MAX_COUNT: u64 = 999_999_999;

// ── Names ──

/// A Hugging Face repository `org/repo`, by the source-link grammar.
pub fn repo_ok(s: &str) -> bool {
    openhydra_network::source_link::parse(&format!("hf:{s}@main")).is_some_and(|l| l.name == s)
}

/// 64 lowercase hex characters.
pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The model's page on Pirate Face, for a valid repository.
pub fn page_url(repo: &str) -> Option<String> {
    repo_ok(repo).then(|| format!("https://{HOST}/{repo}"))
}

/// Plain words: letters, digits, spaces and `.,:;()'&+-/`, 1 to 100 characters.
fn plain_words(s: &str) -> bool {
    let t = s.trim();
    !t.is_empty() && t.chars().count() <= 100 && t.chars().all(|c| c.is_alphanumeric() || " .,:;()'&+-/".contains(c))
}

// ── Requests ──

/// One request to Pirate Face.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PfRequest {
    pub url: String,
    /// A JSON body (`POST`); `None` for a `GET`.
    pub json: Option<String>,
    pub cap: usize,
}

/// Sends a request: the status and at most `cap` bytes of the body.
pub type PfTransport = dyn Fn(&PfRequest) -> Result<(u16, Vec<u8>), NetError> + Send + Sync;

/// `POST /api/files/by-sha256` for `hashes` (each 64 lowercase hex, 1 to [`MAX_HASHES`]).
pub fn by_hash_request(hashes: &[String]) -> Option<PfRequest> {
    if hashes.is_empty() || hashes.len() > MAX_HASHES || !hashes.iter().all(|h| is_sha256_hex(h)) {
        return None;
    }
    Some(PfRequest { url: format!("https://{HOST}/api/files/by-sha256"), json: Some(serde_json::json!({ "hashes": hashes }).to_string()), cap: ANSWER_CAP })
}

/// `GET /api/torrents?repo=<org>/<repo>` for a valid repository (its characters need no escaping).
pub fn torrent_request(repo: &str) -> Option<PfRequest> {
    repo_ok(repo).then(|| PfRequest { url: format!("https://{HOST}/api/torrents?repo={repo}"), json: None, cap: ANSWER_CAP })
}

/// The same for one of the repository's versions (`quant`, an id Pirate Face gave for it: 8 to 64
/// lowercase hex): a GGUF repository has one torrent for each version.
pub fn torrent_version_request(repo: &str, quant: &str) -> Option<PfRequest> {
    let ok = (8..=64).contains(&quant.len()) && quant.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    let mut req = torrent_request(repo).filter(|_| ok)?;
    req.url.push_str("&quant=");
    req.url.push_str(quant);
    Some(req)
}

/// `GET /s/<words>`, Pirate Face's plain-text search (Models › Discover, 16 Dec 2026): the words
/// percent-encoded and joined with `+`. `None` without a word.
pub fn search_request(words: &[String]) -> Option<PfRequest> {
    let enc = |w: &String| w.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect::<String>();
    let q: Vec<String> = words.iter().map(enc).filter(|w| !w.is_empty()).collect();
    // "." and ".." would be read as a path, not a search.
    let q = q.join("+");
    (!q.is_empty() && q != "." && q != "..").then(|| PfRequest { url: format!("https://{HOST}/s/{q}"), json: None, cap: ANSWER_CAP })
}

/// The app's transport: https to [`HOST`] only (no port, no user), same-host redirects only,
/// [`TIMEOUT`], the User-Agent [`USER_AGENT`], no cookies, no `Authorization`, at most `cap` bytes.
pub fn https_transport(req: &PfRequest) -> Result<(u16, Vec<u8>), NetError> {
    let url = reqwest::Url::parse(&req.url).map_err(|_| NetError::Unreachable)?;
    if url.scheme() != "https" || url.port().is_some() || url.host_str() != Some(HOST) || !url.username().is_empty() || url.password().is_some() {
        return Err(NetError::Unreachable);
    }
    send(req, url, true, TIMEOUT)
}

fn send(req: &PfRequest, url: reqwest::Url, https_only: bool, timeout: Duration) -> Result<(u16, Vec<u8>), NetError> {
    let client = reqwest::blocking::Client::builder()
        .redirect(crate::web_search::same_host_redirects(url.clone(), MAX_REDIRECTS))
        .https_only(https_only)
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(5).min(timeout))
        .timeout(timeout)
        .build()
        .map_err(|_| NetError::Unreachable)?;
    let rb = match &req.json {
        Some(body) => client.post(url).header(reqwest::header::CONTENT_TYPE, "application/json").body(body.clone()),
        None => client.get(url),
    }
    .header(reqwest::header::ACCEPT, if req.url.contains("/api/") { "application/json" } else { "text/plain" });
    let until = std::time::Instant::now() + timeout;
    let resp = rb.send().map_err(|e| if crate::web_search::is_off_host(&e) { NetError::OffHost } else { NetError::Unreachable })?;
    let status = resp.status().as_u16();
    // One deadline for the whole answer (18 Dec 2026).
    Ok((status, crate::weights_check::read_body(resp, req.cap, until)?))
}

// ── Answers ──

/// Fingerprint → the repositories listing it (valid names only, each once, in Pirate Face's order),
/// for every asked fingerprint (none listed: empty). `None` when the answer isn't one.
pub fn parse_by_hash(body: &[u8], asked: &[String]) -> Option<BTreeMap<String, Vec<String>>> {
    let v: Value = serde_json::from_slice(body).ok()?;
    let obj = v.as_object()?;
    let mut out = BTreeMap::new();
    for h in asked {
        let mut repos: Vec<String> = Vec::new();
        match obj.get(h.as_str()) {
            None | Some(Value::Null) => {}
            Some(Value::Array(items)) => {
                for it in items.iter().take(MAX_ENTRIES_PER_HASH) {
                    let o = it.as_object()?;
                    let Some(repo) = o.get("repoId").and_then(Value::as_str) else { continue };
                    // A listing of another fingerprint is not this one's.
                    if o.get("sha256").is_some_and(|s| s.as_str() != Some(h.as_str())) {
                        continue;
                    }
                    if repo_ok(repo) && !repos.iter().any(|r| r.eq_ignore_ascii_case(repo)) {
                        repos.push(repo.to_string());
                    }
                }
            }
            Some(_) => return None,
        }
        out.insert(h.clone(), repos);
    }
    Some(out)
}

/// What a repository's torrent answer says.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TorrentInfo {
    pub seeders: Option<u32>,
    pub leechers: Option<u32>,
    /// The licence to accept on Pirate Face first (its download is withheld until then).
    pub terms: Option<String>,
}

/// A count sent as a number or as text: a whole number up to 999,999,999, else `None`.
pub(crate) fn count(v: Option<&Value>) -> Option<u32> {
    let n = match v? {
        Value::Number(n) => n.as_u64()?,
        Value::String(s) if (1..=9).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit()) => s.parse().ok()?,
        _ => return None,
    };
    (n <= MAX_COUNT).then_some(n as u32)
}

/// A licence's words: its name when plain, else its id when plain, else "its licence".
pub(crate) fn terms_words(t: &Value) -> String {
    let id_ok = |s: &str| (1..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b".-_+".contains(&b));
    match (t.get("name").and_then(Value::as_str), t.get("id").and_then(Value::as_str)) {
        (Some(n), _) if plain_words(n) => n.trim().to_string(),
        (_, Some(i)) if id_ok(i) => i.to_string(),
        _ => "its licence".into(),
    }
}

/// The torrent answer for `repo`. `None` when it isn't one (or names another repository).
pub fn parse_torrent(body: &[u8], repo: &str) -> Option<TorrentInfo> {
    let v: Value = serde_json::from_slice(body).ok()?;
    let o = v.as_object()?;
    if !o.get("repoId").and_then(Value::as_str).is_some_and(|r| r.eq_ignore_ascii_case(repo)) {
        return None;
    }
    let withheld = matches!(o.get("magnet"), None | Some(Value::Null));
    let terms = o.get("terms").filter(|t| t.is_object() && withheld).map(terms_words);
    Some(TorrentInfo { seeders: count(o.get("seeders")), leechers: count(o.get("leechers")), terms })
}

/// What Pirate Face said to the by-hash lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Asked {
    Listed(BTreeMap<String, Vec<String>>),
    Unreachable,
    BadAnswer,
}

/// Ask Pirate Face which repositories list `hashes`. One request.
pub fn ask_by_hash(hashes: &[String], get: &PfTransport) -> Asked {
    let Some(req) = by_hash_request(hashes) else { return Asked::BadAnswer };
    match get(&req) {
        Ok((200, body)) if body.len() <= req.cap => parse_by_hash(&body, hashes).map(Asked::Listed).unwrap_or(Asked::BadAnswer),
        Ok((200, _)) | Err(NetError::TooLarge) => Asked::BadAnswer,
        Ok((429 | 500..=599, _)) => Asked::Unreachable,
        Ok(_) => Asked::BadAnswer,
        Err(_) => Asked::Unreachable,
    }
}

/// Ask Pirate Face for `repo`'s torrent. `None` when not listed or not readable.
pub fn ask_torrent(repo: &str, get: &PfTransport) -> Option<TorrentInfo> {
    let req = torrent_request(repo)?;
    match get(&req) {
        Ok((200, body)) if body.len() <= req.cap => parse_torrent(&body, repo),
        _ => None,
    }
}

// ── The model's files and source ──

/// The repository the model's source names, and whether it is a guess (an LM Studio folder).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceRepo {
    pub repo: String,
    pub guessed: bool,
}

/// The Hugging Face repository of `typed` (the source the sharer typed, a link) or, without one, of
/// the source found on this computer. `None` for an Ollama library source or none.
pub fn source_repo(typed: Option<&str>, loc: &Located) -> Option<SourceRepo> {
    use openhydra_network::source_link::{parse, SourceKind};
    let (link, guessed) = match typed.and_then(parse) {
        Some(l) => (l, false),
        None => loc.source.as_ref().and_then(crate::model_source::link_of_any)?,
    };
    (matches!(link.kind, SourceKind::Hf | SourceKind::HfOllama) && repo_ok(&link.name)).then_some(SourceRepo { repo: link.name, guessed })
}

fn plain_hex(d: &str) -> Option<String> {
    let h = d.strip_prefix("sha256:").unwrap_or(d).to_ascii_lowercase();
    is_sha256_hex(&h).then_some(h)
}

/// The files a fingerprint is sent for: weights, vision parts and adapters (never the settings file).
fn weight_files(loc: &Located) -> Vec<(PathBuf, u64, Option<String>)> {
    loc.files.iter().filter(|f| f.role != Role::Config).map(|f| (f.path.clone(), f.size, f.name_digest.as_deref().and_then(plain_hex))).collect()
}

// ── Views ──

/// The lookup's states (contract §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LookupState {
    NotLooked,
    NoFingerprint,
    Listed,
    NotListed,
    Unreachable,
    BadAnswer,
    PrivateDeployment,
}

/// One repository in a lookup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PfRepo {
    pub repo: String,
    pub source: bool,
    pub files: u32,
    pub seeders: Option<u32>,
    pub leechers: Option<u32>,
    pub terms: Option<String>,
}

/// "Look it up on Pirate Face" (contract `PfLookupView`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LookupView {
    pub engine: String,
    pub model: String,
    pub state: LookupState,
    pub label: String,
    pub line: String,
    pub sent: u32,
    pub repos: Vec<PfRepo>,
    pub more: u32,
    pub checked_at_ms: Option<u64>,
    pub can_look: bool,
}

/// The check's states (contract §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckState {
    NotChecked,
    NoSource,
    NoFile,
    Unreadable,
    Hashing,
    Asking,
    /// Every file is listed under the source: "Published file, by Pirate Face's record". Never
    /// "Matches".
    PfListed,
    PfElsewhere,
    PfNotListed,
    Unreachable,
    BadAnswer,
    PrivateDeployment,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
}

/// "Check with Pirate Face" (contract `PfCheckView`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CheckView {
    pub engine: String,
    pub model: String,
    pub state: CheckState,
    pub label: String,
    pub line: String,
    pub source_repo: Option<String>,
    pub guessed: bool,
    pub progress: Option<Progress>,
    pub others: Vec<String>,
    pub more: u32,
    pub checked_at_ms: Option<u64>,
    pub can_check: bool,
}

/// Both, for the page (`pirateface_status`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Status {
    pub lookup: LookupView,
    pub check: CheckView,
}

/// `9 Dec 2026` in `tz`.
fn day_words(ms: u64, tz: &jiff::tz::TimeZone) -> String {
    jiff::Timestamp::from_millisecond(i64::try_from(ms).unwrap_or(i64::MAX)).map(|t| t.to_zoned_datetime(tz.clone()).strftime("%-d %b %Y").to_string()).unwrap_or_default()
}

/// "A", "A and B", "A, B and C", then " and N more".
fn list_words(names: &[String], more: u32) -> String {
    let shown: Vec<&str> = names.iter().take(3).map(String::as_str).collect();
    let rest = more as usize + names.len().saturating_sub(3);
    if rest > 0 {
        return format!("{} and {rest} more", shown.join(", "));
    }
    match shown.as_slice() {
        [] => String::new(),
        [a] => a.to_string(),
        [init @ .., last] => format!("{} and {last}", init.join(", ")),
    }
}

fn repositories(n: usize) -> String {
    format!("{n} repositor{}", if n == 1 { "y" } else { "ies" })
}

const PRIVATE: &str = "Pirate Face is never contacted in a private deployment.";

fn lookup_words(state: LookupState, files: usize, listed_files: usize, repos: usize, at: Option<u64>, tz: &jiff::tz::TimeZone) -> (String, String) {
    let when = at.map(|ms| format!(" Looked up {}.", day_words(ms, tz))).unwrap_or_default();
    let s = |x: &str| x.to_string();
    match state {
        LookupState::NotLooked => (s("Not looked up"), String::new()),
        LookupState::NoFingerprint => (s("No fingerprint yet"), s("This app hasn't worked out this model's file fingerprints yet, so there is nothing to look up.")),
        LookupState::Listed if files <= 1 => (s("Listed on Pirate Face"), format!("Pirate Face lists this model's file under {}.{when}", repositories(repos))),
        LookupState::Listed => (s("Listed on Pirate Face"), format!("Pirate Face lists {listed_files} of this model's {files} files, under {}.{when}", repositories(repos))),
        LookupState::NotListed => (s("Not listed on Pirate Face"), format!("Pirate Face doesn't list this model's file. It lists only some models, so this says nothing about the file.{when}")),
        LookupState::Unreachable => (s("Couldn't reach Pirate Face"), s("Try again later.")),
        LookupState::BadAnswer => (s("Couldn't look it up"), s("Pirate Face sent an answer this app couldn't read.")),
        LookupState::PrivateDeployment => (s("Not looked up"), s(PRIVATE)),
    }
}

/// What a check found, with what its words need.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Judged {
    pub state: CheckState,
    /// Other repositories listing the files (most files first, then by name).
    pub others: Vec<String>,
    /// Some files are listed under the source, not all.
    pub partly: bool,
}

/// Judge the app's own fingerprints `hashes` against Pirate Face's `listed`, for the source `repo`.
pub fn judge(hashes: &[String], listed: &BTreeMap<String, Vec<String>>, repo: &str) -> Judged {
    let empty = Vec::new();
    let repos_of = |h: &String| listed.get(h).unwrap_or(&empty);
    let under = hashes.iter().filter(|h| repos_of(h).iter().any(|r| r.eq_ignore_ascii_case(repo))).count();
    let mut counts: Vec<(String, usize)> = Vec::new();
    for h in hashes {
        for r in repos_of(h).iter().filter(|r| !r.eq_ignore_ascii_case(repo)) {
            match counts.iter_mut().find(|(n, _)| n.eq_ignore_ascii_case(r)) {
                Some(c) => c.1 += 1,
                None => counts.push((r.clone(), 1)),
            }
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase())));
    let others: Vec<String> = counts.into_iter().map(|(n, _)| n).collect();
    let state = if !hashes.is_empty() && under == hashes.len() {
        CheckState::PfListed
    } else if under == 0 && others.is_empty() {
        CheckState::PfNotListed
    } else {
        CheckState::PfElsewhere
    };
    Judged { state, others, partly: under > 0 && under < hashes.len() }
}

#[allow(clippy::too_many_arguments)]
fn check_words(state: CheckState, repo: Option<&SourceRepo>, files: usize, others: &[String], more: u32, partly: bool, pct: u64, at: Option<u64>, tz: &jiff::tz::TimeZone) -> (String, String) {
    let s = |x: &str| x.to_string();
    let repo_words = repo.map(|r| if r.guessed { format!("{} (guessed from the folder it is in)", r.repo) } else { r.repo.clone() }).unwrap_or_default();
    let name = repo.map(|r| r.repo.as_str()).unwrap_or("");
    let when = at.map(|ms| format!(" Checked {}.", day_words(ms, tz))).unwrap_or_default();
    let list = list_words(others, more);
    let not_listed = "Can't be checked with Pirate Face";
    match state {
        CheckState::NotChecked => (s("Not checked with Pirate Face"), String::new()),
        CheckState::NoSource => (s(not_listed), s("Where this model came from on Hugging Face isn't known, so there is no repository to compare with.")),
        CheckState::NoFile => (s(not_listed), s("This app can't tell which file on this computer is this model's.")),
        CheckState::Unreadable => (s(not_listed), s("This computer's copy can't be read by the app, and this check needs the app's own reading of the file.")),
        CheckState::Hashing => (format!("Checking this computer's copy… {pct}%"), String::new()),
        CheckState::Asking => (s("Asking Pirate Face…"), String::new()),
        CheckState::PfListed => {
            let first = if files <= 1 {
                format!("This computer's copy has the same fingerprint as the file Pirate Face lists under {repo_words}, this model's source.")
            } else {
                format!("Every file of this computer's copy has the same fingerprint as a file Pirate Face lists under {repo_words}, this model's source.")
            };
            (
                s("Published file, by Pirate Face's record"),
                format!("{first} The app read the file itself. Pirate Face keeps its own record of the files published there, so this check works even when the publisher's own page is gone or can't be reached.{when}"),
            )
        }
        CheckState::PfElsewhere if partly => {
            let others = if list.is_empty() { String::new() } else { format!(" (others under {list})") };
            (
                s("Listed on Pirate Face, not under this model's source"),
                format!("Pirate Face lists only some of this model's files under {repo_words}{others}. This doesn't show it is the model {name} published.{when}"),
            )
        }
        CheckState::PfElsewhere => {
            let what = if files <= 1 { "this file" } else { "this model's files" };
            (
                s("Listed on Pirate Face, not under this model's source"),
                format!("Pirate Face lists {what} under {list}, not under {repo_words}. It may be a copy or a re-upload; this doesn't show it is the file {name} published.{when}"),
            )
        }
        CheckState::PfNotListed => (
            s("Not listed on Pirate Face"),
            format!("Pirate Face doesn't list this file's fingerprint under any repository. It lists only some models, so this says nothing for or against the file.{when}"),
        ),
        CheckState::Unreachable => (s("Couldn't reach Pirate Face"), s("Try again later.")),
        CheckState::BadAnswer => (s("Couldn't check"), s("Pirate Face sent an answer this app couldn't read.")),
        CheckState::PrivateDeployment => (s("Not checked with Pirate Face"), s(PRIVATE)),
    }
}

// ── The runner the app uses ──

type Spawn = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;
type OnChange = dyn Fn(&str, &str) + Send + Sync;
type Key = (String, String);

/// A check waiting for this computer's reads, or for Pirate Face.
#[derive(Clone)]
struct Pending {
    files: Vec<(PathBuf, u64)>,
    source: SourceRepo,
    /// The request was started (once).
    asked: bool,
}

#[derive(Clone)]
struct CheckRun {
    view: CheckView,
    pending: Option<Pending>,
    about: About,
}

/// What a lookup or a check was about: the model's files as they were then (path, size, and what
/// identifies their contents), Ollama's own record of them, and the source's repository. A result is
/// shown only while the model is still that (18 Dec 2026: after a new pull, or a corrected source, it
/// still named the old file and repository).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct About {
    files: Vec<(PathBuf, u64, Option<crate::weights::FileKey>)>,
    record: Option<Vec<(Role, String)>>,
    source: Option<String>,
}

impl About {
    fn of(loc: &Located, source: Option<&SourceRepo>) -> About {
        let files = weight_files(loc).into_iter().map(|(p, size, _)| {
            let key = crate::weights::file_key(&p).ok();
            (p, size, key)
        });
        About { files: files.collect(), record: loc.record.clone(), source: source.map(|s| s.repo.to_ascii_lowercase()) }
    }
}

/// Looks up and checks, for the app. Results in memory only.
pub struct PirateFace {
    transport: Arc<PfTransport>,
    hasher: Arc<Hasher>,
    spawn: Box<Spawn>,
    on_change: Box<OnChange>,
    tz: jiff::tz::TimeZone,
    lookups: Mutex<HashMap<Key, (About, LookupView)>>,
    checks: Mutex<HashMap<Key, CheckRun>>,
    /// Whether the public network is on, read again immediately before each request (review
    /// finding 3). `None`: as the caller said when the operation started.
    public_now: std::sync::RwLock<Option<Box<PublicNow>>>,
}

/// Reads the public-network setting as it is now.
pub type PublicNow = dyn Fn() -> bool + Send + Sync;

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

impl PirateFace {
    /// Asking through `transport`, reading files with `hasher` (the published-file check's, so a
    /// file is read once for both), running a check's request with `spawn`, and calling
    /// `on_change(engine, model)` when a check moves on.
    pub fn new(transport: Arc<PfTransport>, hasher: Arc<Hasher>, spawn: Box<Spawn>, on_change: Box<OnChange>) -> Arc<Self> {
        Arc::new(Self { transport, hasher, spawn, on_change, tz: jiff::tz::TimeZone::system(), lookups: Mutex::new(HashMap::new()), checks: Mutex::new(HashMap::new()), public_now: std::sync::RwLock::new(None) })
    }

    /// Read the public-network setting with `public_now` immediately before every request to
    /// pirateface.co (review finding 3, 11 Dec 2026): a check whose file read, or a lookup whose
    /// requests, outlast a switch to a private deployment then sends nothing more.
    pub fn with_public_check(self: Arc<Self>, public_now: Box<PublicNow>) -> Arc<Self> {
        *self.public_now.write().unwrap_or_else(|e| e.into_inner()) = Some(public_now);
        self
    }

    /// The same with dates in `tz` (tests).
    pub fn with_time_zone(mut self: Arc<Self>, tz: jiff::tz::TimeZone) -> Arc<Self> {
        if let Some(me) = Arc::get_mut(&mut self) {
            me.tz = tz;
        }
        self
    }

    /// Whether the public network is still on (review finding 3): asked immediately before each
    /// request. Without a reader, what the caller said when the operation started stands.
    fn still_public(&self) -> bool {
        self.public_now.read().unwrap_or_else(|e| e.into_inner()).as_ref().is_none_or(|f| f())
    }

    /// Drop a check that was switched to a private deployment before its request: forgotten (the
    /// page shows the private-deployment state while it lasts, and "not checked" after), nothing sent.
    fn drop_check(&self, engine: &str, model: &str) {
        self.checks.lock().unwrap_or_else(|e| e.into_inner()).remove(&Self::key(engine, model));
        (self.on_change)(engine, model);
    }

    fn key(engine: &str, model: &str) -> Key {
        (engine.to_string(), model.to_string())
    }

    #[allow(clippy::too_many_arguments)] // one view built from its parts; a struct for them would be a refactor
    fn lookup_view(&self, engine: &str, model: &str, state: LookupState, sent: usize, listed_files: usize, repos: Vec<PfRepo>, total_repos: usize, at: Option<u64>) -> LookupView {
        let (label, line) = lookup_words(state, sent, listed_files, total_repos, at, &self.tz);
        LookupView {
            engine: engine.into(),
            model: model.into(),
            state,
            label,
            line,
            sent: sent as u32,
            more: total_repos.saturating_sub(repos.len()) as u32,
            repos,
            checked_at_ms: at,
            can_look: state != LookupState::PrivateDeployment,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_view(&self, engine: &str, model: &str, state: CheckState, source: Option<&SourceRepo>, files: usize, judged: Option<&Judged>, progress: Option<Progress>, at: Option<u64>, can_check: bool) -> CheckView {
        let (others, more, partly) = match judged {
            Some(j) => (j.others.iter().take(MAX_OTHERS).cloned().collect::<Vec<_>>(), j.others.len().saturating_sub(MAX_OTHERS) as u32, j.partly),
            None => (Vec::new(), 0, false),
        };
        let pct = progress.map(|p| if p.total == 0 { 0 } else { p.done.min(p.total) * 100 / p.total }).unwrap_or(0);
        let (label, line) = check_words(state, source, files, &others, more, partly, pct, at, &self.tz);
        CheckView {
            engine: engine.into(),
            model: model.into(),
            state,
            label,
            line,
            source_repo: source.map(|s| s.repo.clone()),
            guessed: source.is_some_and(|s| s.guessed),
            progress: progress.filter(|_| state == CheckState::Hashing),
            others,
            more,
            checked_at_ms: at,
            can_check,
        }
    }

    /// The check's view before any click: why it can't run, or "not checked".
    fn base_check(&self, engine: &str, model: &str, loc: &Located, source: Option<&SourceRepo>) -> CheckView {
        let Some(src) = source else { return self.check_view(engine, model, CheckState::NoSource, None, 0, None, None, None, false) };
        let files = weight_files(loc);
        if files.is_empty() {
            let state = if matches!(loc.why_not, Some(WhyNot::Unreadable | WhyNot::ServiceOwned)) { CheckState::Unreadable } else { CheckState::NoFile };
            return self.check_view(engine, model, state, Some(src), 0, None, None, None, false);
        }
        self.check_view(engine, model, CheckState::NotChecked, Some(src), files.len(), None, None, None, true)
    }

    /// What is known for `model`, asking no one.
    pub fn status(&self, engine: &str, model: &str, loc: &Located, source: Option<&SourceRepo>, public: bool) -> Status {
        if !public {
            return Status {
                lookup: self.lookup_view(engine, model, LookupState::PrivateDeployment, 0, 0, Vec::new(), 0, None),
                check: self.check_view(engine, model, CheckState::PrivateDeployment, source, 0, None, None, None, false),
            };
        }
        let key = Self::key(engine, model);
        let now = About::of(loc, source);
        let lookup = self.lookups.lock().unwrap_or_else(|e| e.into_inner()).get(&key).filter(|(a, _)| *a == now).map(|(_, v)| v.clone());
        let lookup = lookup.unwrap_or_else(|| self.lookup_view(engine, model, LookupState::NotLooked, 0, 0, Vec::new(), 0, None));
        let run = self.checks.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned().filter(|r| r.about == now);
        let check = match run {
            // While reading: the progress as it is now (nothing is started from here).
            Some(CheckRun { view, pending: Some(p), .. }) if view.state == CheckState::Hashing => {
                let progress = self.progress(&p.files);
                self.check_view(engine, model, CheckState::Hashing, Some(&p.source), p.files.len(), None, Some(progress), None, false)
            }
            Some(run) => run.view,
            None => self.base_check(engine, model, loc, source),
        };
        Status { lookup, check }
    }

    fn progress(&self, files: &[(PathBuf, u64)]) -> Progress {
        let mut p = Progress { done: 0, total: 0 };
        for (path, size) in files {
            match self.hasher.status(path) {
                HashStatus::Done(_) => {
                    p.done += size;
                    p.total += size;
                }
                HashStatus::Running { done, total } => {
                    p.done += done;
                    p.total += total;
                }
                HashStatus::Queued { total } => p.total += total,
                _ => p.total += size,
            }
        }
        p
    }

    /// The fingerprints the app already holds for the model's files: its own reads, else the SHA-256
    /// a file's name records; Ollama's own record when its files can't be read. Each once.
    pub fn known_hashes(&self, loc: &Located) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut add = |h: Option<String>| {
            if let Some(h) = h {
                if !out.contains(&h) && out.len() < MAX_HASHES {
                    out.push(h);
                }
            }
        };
        for (path, _, named) in weight_files(loc) {
            let read = match self.hasher.status(&path) {
                HashStatus::Done(h) => plain_hex(&h),
                _ => None,
            };
            add(read.or(named));
        }
        for (role, d) in loc.record.iter().flatten() {
            if *role != Role::Config {
                add(plain_hex(d));
            }
        }
        out
    }

    /// "Look it up on Pirate Face": one by-hash request, then at most [`MAX_TORRENT_ASKS`] torrent
    /// requests. Waits for them. Nothing at all in a private deployment.
    pub fn lookup_now(&self, engine: &str, model: &str, loc: &Located, source: Option<&SourceRepo>, public: bool) -> LookupView {
        if !public {
            return self.lookup_view(engine, model, LookupState::PrivateDeployment, 0, 0, Vec::new(), 0, None);
        }
        let hashes = self.known_hashes(loc);
        let private = || self.lookup_view(engine, model, LookupState::PrivateDeployment, 0, 0, Vec::new(), 0, None);
        let view = if hashes.is_empty() {
            self.lookup_view(engine, model, LookupState::NoFingerprint, 0, 0, Vec::new(), 0, None)
        } else if !self.still_public() {
            // Switched to a private deployment since the click (review finding 3).
            return private();
        } else {
            match ask_by_hash(&hashes, &*self.transport) {
                Asked::Unreachable => self.lookup_view(engine, model, LookupState::Unreachable, hashes.len(), 0, Vec::new(), 0, None),
                Asked::BadAnswer => self.lookup_view(engine, model, LookupState::BadAnswer, hashes.len(), 0, Vec::new(), 0, None),
                Asked::Listed(map) => {
                    let at = Some(now_ms());
                    let listed_files = hashes.iter().filter(|h| map.get(*h).is_some_and(|r| !r.is_empty())).count();
                    let mut counts: Vec<(String, u32)> = Vec::new();
                    for h in &hashes {
                        for r in map.get(h).into_iter().flatten() {
                            match counts.iter_mut().find(|(n, _)| n.eq_ignore_ascii_case(r)) {
                                Some(c) => c.1 += 1,
                                None => counts.push((r.clone(), 1)),
                            }
                        }
                    }
                    if counts.is_empty() {
                        self.lookup_view(engine, model, LookupState::NotListed, hashes.len(), 0, Vec::new(), 0, at)
                    } else {
                        let is_source = |r: &str| source.is_some_and(|s| s.repo.eq_ignore_ascii_case(r));
                        counts.sort_by(|a, b| is_source(&b.0).cmp(&is_source(&a.0)).then(b.1.cmp(&a.1)).then_with(|| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase())));
                        let total = counts.len();
                        let mut repos = Vec::new();
                        for (i, (repo, files)) in counts.into_iter().take(MAX_REPOS_SHOWN).enumerate() {
                            let info = if i < MAX_TORRENT_ASKS {
                                // Each request only while the public network is still on: switched
                                // to a private deployment meanwhile, the lookup is dropped.
                                if !self.still_public() {
                                    return private();
                                }
                                ask_torrent(&repo, &*self.transport).unwrap_or_default()
                            } else {
                                TorrentInfo::default()
                            };
                            repos.push(PfRepo { source: is_source(&repo), repo, files, seeders: info.seeders, leechers: info.leechers, terms: info.terms });
                        }
                        self.lookup_view(engine, model, LookupState::Listed, hashes.len(), listed_files, repos, total, at)
                    }
                }
            }
        };
        self.lookups.lock().unwrap_or_else(|e| e.into_inner()).insert(Self::key(engine, model), (About::of(loc, source), view.clone()));
        view
    }

    /// "Check with Pirate Face": read this computer's copy (when not read yet), then ask Pirate Face
    /// with those reads only. Answers at once; `on_change` follows. Nothing in a private deployment.
    pub fn check_now(self: &Arc<Self>, engine: &str, model: &str, loc: &Located, source: Option<&SourceRepo>, public: bool) -> CheckView {
        if !public {
            return self.check_view(engine, model, CheckState::PrivateDeployment, source, 0, None, None, None, false);
        }
        let base = self.base_check(engine, model, loc, source);
        let (Some(src), true) = (source, base.state == CheckState::NotChecked) else { return base };
        let key = Self::key(engine, model);
        {
            let mut checks = self.checks.lock().unwrap_or_else(|e| e.into_inner());
            let about = About::of(loc, source);
            if let Some(run) = checks.get(&key).filter(|r| r.pending.is_some() && r.about == about) {
                return run.view.clone();
            }
            let files: Vec<(PathBuf, u64)> = weight_files(loc).into_iter().map(|(p, s, _)| (p, s)).collect();
            let view = self.check_view(engine, model, CheckState::Hashing, Some(src), files.len(), None, Some(Progress { done: 0, total: files.iter().map(|f| f.1).sum() }), None, false);
            checks.insert(key.clone(), CheckRun { view, pending: Some(Pending { files, source: src.clone(), asked: false }), about });
        }
        let files = self.checks.lock().unwrap_or_else(|e| e.into_inner()).get(&key).and_then(|r| r.pending.as_ref().map(|p| p.files.clone())).unwrap_or_default();
        for (path, _) in &files {
            let (me, e, m) = (Arc::clone(self), engine.to_string(), model.to_string());
            self.hasher.request(path, Priority::User, (engine.to_string(), model.to_string()), Some(Box::new(move || me.advance(&e, &m))));
        }
        self.advance(engine, model);
        self.checks.lock().unwrap_or_else(|e| e.into_inner()).get(&key).map(|r| r.view.clone()).unwrap_or(base)
    }

    /// Move a pending check on: still reading, can't read, or (once) ask Pirate Face.
    fn advance(self: &Arc<Self>, engine: &str, model: &str) {
        let key = Self::key(engine, model);
        let mut checks = self.checks.lock().unwrap_or_else(|e| e.into_inner());
        let Some(run) = checks.get_mut(&key) else { return };
        let Some(p) = run.pending.clone() else { return };
        let run_about = run.about.clone();
        if p.asked {
            return;
        }
        let statuses: Vec<HashStatus> = p.files.iter().map(|(path, _)| self.hasher.status(path)).collect();
        if statuses.contains(&HashStatus::Idle) {
            // A read was dropped (not by this check): back to "not checked", to press again.
            run.view = self.check_view(engine, model, CheckState::NotChecked, Some(&p.source), p.files.len(), None, None, None, true);
            run.pending = None;
            drop(checks);
            (self.on_change)(engine, model);
            return;
        }
        if statuses.contains(&HashStatus::Failed) {
            run.view = self.check_view(engine, model, CheckState::Unreadable, Some(&p.source), p.files.len(), None, None, None, true);
            run.pending = None;
            drop(checks);
            (self.on_change)(engine, model);
            return;
        }
        let hashes: Vec<String> = statuses.iter().filter_map(|s| if let HashStatus::Done(h) = s { plain_hex(h) } else { None }).collect();
        if hashes.len() < p.files.len() {
            let progress = self.progress(&p.files);
            run.view = self.check_view(engine, model, CheckState::Hashing, Some(&p.source), p.files.len(), None, Some(progress), None, false);
            return;
        }
        // Read through; switched to a private deployment while reading: nothing is sent (review
        // finding 3).
        if !self.still_public() {
            drop(checks);
            self.drop_check(engine, model);
            return;
        }
        run.view = self.check_view(engine, model, CheckState::Asking, Some(&p.source), p.files.len(), None, None, None, false);
        if let Some(pp) = run.pending.as_mut() {
            pp.asked = true;
        }
        drop(checks);
        (self.on_change)(engine, model);
        let (me, e, m, about) = (Arc::clone(self), engine.to_string(), model.to_string(), run_about);
        (self.spawn)(Box::new(move || {
            let mut unique: Vec<String> = Vec::new();
            for h in hashes {
                if !unique.contains(&h) {
                    unique.push(h);
                }
            }
            unique.truncate(MAX_HASHES);
            let n = p.files.len();
            // Immediately before the request, again: the thread may start after a switch.
            if !me.still_public() {
                me.drop_check(&e, &m);
                return;
            }
            let view = match ask_by_hash(&unique, &*me.transport) {
                Asked::Listed(map) => {
                    let j = judge(&unique, &map, &p.source.repo);
                    me.check_view(&e, &m, j.state, Some(&p.source), n, Some(&j), None, Some(now_ms()), true)
                }
                Asked::Unreachable => me.check_view(&e, &m, CheckState::Unreachable, Some(&p.source), n, None, None, None, true),
                Asked::BadAnswer => me.check_view(&e, &m, CheckState::BadAnswer, Some(&p.source), n, None, None, None, true),
            };
            me.checks.lock().unwrap_or_else(|e| e.into_inner()).insert(Self::key(&e, &m), CheckRun { view, pending: None, about });
            (me.on_change)(&e, &m);
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::HashCache;
    use crate::weights_check::{Api, LocalFile, Source, HF_HOST};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const A: &str = "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d";
    const B: &str = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db";
    const C: &str = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe";

    fn s(x: &str) -> String {
        x.to_string()
    }
    fn sha(b: &[u8]) -> String {
        use sha2::Digest;
        hex::encode(sha2::Sha256::digest(b))
    }
    fn utc() -> jiff::tz::TimeZone {
        jiff::tz::TimeZone::UTC
    }

    // A real answer of `POST /api/files/by-sha256` (11 Dec 2026, cut to two listings), and of
    // `GET /api/torrents` for a listed repo and for one whose licence must be accepted first.
    const BY_HASH: &str = r#"{"74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db":[{"repoId":"Qwen/Qwen2.5-0.5B-Instruct-GGUF","infohash":"b33eecf6649839b267bc32e04ea2f4a9a9f7156a","path":"qwen2.5-0.5b-instruct-q4_k_m.gguf","length":491400032,"root":"462868d271e23102b4955c6d8b6a051a7aefa4ca89c968d06a1a8028d9dea985","sha256":"74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"},{"repoId":"myxcoder/xcoder","infohash":"9cdaaaa198a3f769f972cddfa4b7ce31891ba700","path":"qwen2.5-0.5b-instruct-q4_k_m.gguf","length":491400032,"root":"462868d271e23102b4955c6d8b6a051a7aefa4ca89c968d06a1a8028d9dea985","sha256":"74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"}],"0000000000000000000000000000000000000000000000000000000000000000":[]}"#;
    const TORRENT: &str = r#"{"repoId":"Qwen/Qwen2.5-0.5B-Instruct-GGUF","revision":"9217f5db79a29953eb74d5343926648285ec7e67","source":"community","status":"approved","seeders":2,"leechers":0,"files":[{"path":"qwen2.5-0.5b-instruct-q4_k_m.gguf","sha256":"74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"}],"hf":true,"magnet":"magnet:?xt=urn:btih:b33eecf6649839b267bc32e04ea2f4a9a9f7156a","torrent":"/api/torrents/b33eecf6649839b267bc32e04ea2f4a9a9f7156a.torrent"}"#;
    const GATED: &str = r#"{"repoId":"google/gemma-3-1b-it","revision":"dcc83ea841ab6100d6b47a070329e1ba4cf78752","seeders":"0","leechers":"0","files":[],"hf":true,"magnet":null,"terms":{"id":"gemma","name":"Gemma Terms of Use","version":"2026-04-01","termsUrl":"https://ai.google.dev/gemma/terms"},"error":"Accept the Gemma Terms of Use by adding accept_terms=gemma."}"#;

    #[test]
    fn requests_carry_checked_fingerprints_and_names_only() {
        let r = by_hash_request(&[s(A), s(B)]).unwrap();
        assert_eq!(r.url, "https://pirateface.co/api/files/by-sha256");
        assert_eq!(r.json.as_deref(), Some(format!(r#"{{"hashes":["{A}","{B}"]}}"#).as_str()));
        assert!(by_hash_request(&[]).is_none());
        assert!(by_hash_request(&[s(&A.to_uppercase())]).is_none(), "lowercase only");
        assert!(by_hash_request(&[format!("sha256:{A}")]).is_none(), "the bare hex only");
        assert!(by_hash_request(&[s("x\"],\"evil\":[\"")]).is_none());
        assert!(by_hash_request(&vec![s(A); MAX_HASHES + 1]).is_none());
        assert_eq!(torrent_request("Qwen/Qwen2.5-0.5B-Instruct-GGUF").unwrap().url, "https://pirateface.co/api/torrents?repo=Qwen/Qwen2.5-0.5B-Instruct-GGUF");
        for bad in ["", "a", "a/b/c", "a/b&x=1", "a/b#x", "../a", "a/b?x", "a b/c", "<a>/b", "a/b%2e", "a--b/c"] {
            assert!(torrent_request(bad).is_none(), "{bad:?}");
            assert!(page_url(bad).is_none(), "{bad:?}");
        }
        assert_eq!(page_url("google/gemma-3-1b-it").as_deref(), Some("https://pirateface.co/google/gemma-3-1b-it"));
    }

    #[test]
    fn a_real_by_hash_answer_reads_as_its_repositories() {
        let map = parse_by_hash(BY_HASH.as_bytes(), &[s(B), s(A)]).unwrap();
        assert_eq!(map[B], vec![s("Qwen/Qwen2.5-0.5B-Instruct-GGUF"), s("myxcoder/xcoder")], "one fingerprint, several repositories");
        assert!(map[A].is_empty(), "a fingerprint the answer leaves out is listed nowhere");
        assert_eq!(map.len(), 2, "only what was asked");
    }

    #[test]
    fn hostile_and_malformed_by_hash_answers_are_refused_or_cleaned() {
        let asked = [s(A)];
        for bad in ["", "[]", "null", "{", "\"x\"", &format!(r#"{{"{A}":"x"}}"#), &format!(r#"{{"{A}":[1]}}"#), &format!(r#"{{"{A}":{{}}}}"#)] {
            assert!(parse_by_hash(bad.as_bytes(), &asked).is_none(), "{bad:?}");
        }
        // Names that aren't repositories are dropped; a listing of another fingerprint is ignored;
        // the same repository twice (in any case) counts once.
        let body = format!(
            r#"{{"{A}":[{{"repoId":"<script>alert(1)</script>/x","sha256":"{A}"}},{{"repoId":"a/b\"onclick=1","sha256":"{A}"}},{{"repoId":"../../etc","sha256":"{A}"}},{{"repoId":"ok/one","sha256":"{B}"}},{{"repoId":"ok/two","sha256":"{A}"}},{{"repoId":"OK/TWO"}},{{"repoId":42}},{{"nothing":1}}]}}"#
        );
        assert_eq!(parse_by_hash(body.as_bytes(), &asked).unwrap()[A], vec![s("ok/two")]);
        // A very long list: only the first entries are read.
        let many: Vec<String> = (0..MAX_ENTRIES_PER_HASH + 50).map(|i| format!(r#"{{"repoId":"org/r{i}","sha256":"{A}"}}"#)).collect();
        let body = format!(r#"{{"{A}":[{}]}}"#, many.join(","));
        assert_eq!(parse_by_hash(body.as_bytes(), &asked).unwrap()[A].len(), MAX_ENTRIES_PER_HASH);
    }

    #[test]
    fn torrent_answers_give_counts_as_numbers_or_text_and_the_licence_to_accept_first() {
        let t = parse_torrent(TORRENT.as_bytes(), "Qwen/Qwen2.5-0.5B-Instruct-GGUF").unwrap();
        assert_eq!(t, TorrentInfo { seeders: Some(2), leechers: Some(0), terms: None });
        let g = parse_torrent(GATED.as_bytes(), "google/gemma-3-1b-it").unwrap();
        assert_eq!(g, TorrentInfo { seeders: Some(0), leechers: Some(0), terms: Some(s("Gemma Terms of Use")) }, "counts sent as text; the magnet withheld");
        // Another repository's answer isn't this one's.
        assert!(parse_torrent(TORRENT.as_bytes(), "someone/else").is_none());
        // Counts that aren't whole numbers up to 999,999,999 are not known.
        for (v, want) in [("-1", None), ("1.5", None), ("\"12a\"", None), ("\"\"", None), ("1e3", None), ("\"0004\"", Some(4)), ("999999999", Some(999_999_999)), ("1000000000", None), ("\"9999999999\"", None), ("null", None), ("[1]", None)] {
            let body = format!(r#"{{"repoId":"a/b","seeders":{v},"magnet":"m"}}"#);
            assert_eq!(parse_torrent(body.as_bytes(), "a/b").unwrap().seeders, want, "{v}");
        }
        // A licence name with markup or too long is replaced by its id, else by "its licence".
        let gated = |terms: &str| parse_torrent(format!(r#"{{"repoId":"a/b","magnet":null,"terms":{terms}}}"#).as_bytes(), "a/b").unwrap().terms;
        assert_eq!(gated(r#"{"id":"gemma","name":"<img src=x onerror=alert(1)>"}"#).as_deref(), Some("gemma"));
        assert_eq!(gated(&format!(r#"{{"id":"x","name":"{}"}}"#, "a".repeat(101))).as_deref(), Some("x"));
        assert_eq!(gated(r#"{"id":"<b>","name":"\u0007bell"}"#).as_deref(), Some("its licence"));
        // Terms with the magnet given: nothing to accept first.
        assert_eq!(parse_torrent(br#"{"repoId":"a/b","magnet":"magnet:?x","terms":{"id":"gemma"}}"#, "a/b").unwrap().terms, None);
        for bad in ["", "[]", "{\"repoId\":5}", "{"] {
            assert!(parse_torrent(bad.as_bytes(), "a/b").is_none(), "{bad:?}");
        }
    }

    fn reply(status: u16, body: &'static str) -> impl Fn(&PfRequest) -> Result<(u16, Vec<u8>), NetError> {
        move |_| Ok((status, body.as_bytes().to_vec()))
    }

    #[test]
    fn statuses_failures_and_oversized_answers_have_their_outcomes() {
        let hs = [s(B)];
        assert!(matches!(ask_by_hash(&hs, &reply(200, BY_HASH)), Asked::Listed(_)));
        assert_eq!(ask_by_hash(&hs, &reply(200, "<html>")), Asked::BadAnswer);
        assert_eq!(ask_by_hash(&hs, &reply(404, r#"{"error":"not listed"}"#)), Asked::BadAnswer);
        assert_eq!(ask_by_hash(&hs, &reply(503, "")), Asked::Unreachable);
        assert_eq!(ask_by_hash(&hs, &reply(429, "")), Asked::Unreachable);
        assert_eq!(ask_by_hash(&hs, &|_: &PfRequest| Err(NetError::TooLarge)), Asked::BadAnswer);
        assert_eq!(ask_by_hash(&hs, &|_: &PfRequest| Err(NetError::OffHost)), Asked::Unreachable);
        assert_eq!(ask_by_hash(&hs, &|_: &PfRequest| Err(NetError::Unreachable)), Asked::Unreachable);
        let big: &'static str = Box::leak(format!("{{\"x\":\"{}\"}}", "a".repeat(ANSWER_CAP)).into_boxed_str());
        assert_eq!(ask_by_hash(&hs, &reply(200, big)), Asked::BadAnswer, "an answer over the cap");
        // The torrent: 404 "not listed" is none; so is anything else unreadable.
        assert_eq!(ask_torrent("a/b", &reply(404, r#"{"error":"not listed"}"#)), None);
        assert_eq!(ask_torrent("a/b", &reply(500, "")), None);
        assert_eq!(ask_torrent("<x>/b", &|_: &PfRequest| panic!("an invalid name is never sent")), None);
    }

    /// A local HTTP server answering each connection with the next reply; its base URL.
    fn serve(replies: Vec<String>) -> String {
        use std::io::Write;
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://127.0.0.1:{}", l.local_addr().unwrap().port());
        std::thread::spawn(move || {
            for reply in replies {
                let Ok((mut c, _)) = l.accept() else { return };
                let mut buf = [0u8; 8192];
                let _ = std::io::Read::read(&mut c, &mut buf);
                let _ = c.write_all(reply.as_bytes());
            }
        });
        base
    }
    fn http(status: &str, headers: &str, body: &str) -> String {
        format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{headers}\r\n{body}", body.len())
    }

    #[test]
    fn the_transport_goes_to_pirateface_only_follows_same_host_redirects_and_caps_the_answer() {
        let req = |url: &str, cap: usize| PfRequest { url: url.into(), json: None, cap };
        let t = Duration::from_secs(5);
        // A redirect to another host (localhost is not 127.0.0.1): refused.
        let base = serve(vec![http("302 Found", "Location: http://localhost:9/x\r\n", "")]);
        assert_eq!(send(&req(&base, 1024), reqwest::Url::parse(&base).unwrap(), false, t), Err(NetError::OffHost));
        // The same host: followed.
        let base = serve(vec![http("302 Found", "Location: /next\r\n", ""), http("200 OK", "", "{}")]);
        assert_eq!(send(&req(&base, 1024), reqwest::Url::parse(&base).unwrap(), false, t), Ok((200, b"{}".to_vec())));
        // Past the cap: refused.
        let base = serve(vec![http("200 OK", "", &"a".repeat(2000))]);
        assert_eq!(send(&req(&base, 1024), reqwest::Url::parse(&base).unwrap(), false, t), Err(NetError::TooLarge));
        // The app's transport: https://pirateface.co only (refused before any connection).
        for url in ["http://pirateface.co/api/x", "https://pirateface.co:8443/api", "https://user@pirateface.co/api", "https://evil.example/api", "https://pirateface.co.evil.example/api", "https://www.pirateface.co/api", "https://127.0.0.1/"] {
            assert_eq!(https_transport(&req(url, 1024)), Err(NetError::Unreachable), "{url}");
        }
    }

    // ── Located models and the runner ──

    fn file(dir: &std::path::Path, name: &str, bytes: &[u8], named: Option<&str>) -> LocalFile {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        LocalFile { role: Role::Weights, rel_name: name.into(), path, size: bytes.len() as u64, name_digest: named.map(|h| format!("sha256:{h}")) }
    }
    fn hf(files: Vec<LocalFile>, repo: &str, guessed: bool) -> Located {
        Located { files, source: Some(Source { api: Api::HfPathsInfo, host: HF_HOST.into(), name: repo.into(), revision: "main".into(), guessed }), ..Default::default() }
    }

    struct Rig {
        pf: Arc<PirateFace>,
        hasher: Arc<Hasher>,
        asked: Arc<Mutex<Vec<PfRequest>>>,
        changes: Arc<AtomicUsize>,
        _dir: tempfile::TempDir,
    }

    /// A runner whose transport answers `by_hash` (and the torrent answers by repo) and records
    /// every request; reads run only on `run_queued`; a check's request runs inline.
    fn rig(by_hash: impl Fn(&[String]) -> String + Send + Sync + 'static, torrents: Vec<(&'static str, &'static str)>) -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let hasher = Hasher::manual(HashCache::new(dir.path().join("hashes.json")));
        let asked: Arc<Mutex<Vec<PfRequest>>> = Arc::default();
        let log = Arc::clone(&asked);
        let transport = move |r: &PfRequest| -> Result<(u16, Vec<u8>), NetError> {
            log.lock().unwrap().push(r.clone());
            if let Some(json) = &r.json {
                let v: Value = serde_json::from_str(json).unwrap();
                let hs: Vec<String> = v["hashes"].as_array().unwrap().iter().map(|h| h.as_str().unwrap().to_string()).collect();
                return Ok((200, by_hash(&hs).into_bytes()));
            }
            for (repo, body) in &torrents {
                if r.url.ends_with(&format!("repo={repo}")) {
                    return Ok((200, body.as_bytes().to_vec()));
                }
            }
            Ok((404, br#"{"error":"not listed"}"#.to_vec()))
        };
        let changes = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&changes);
        let pf = PirateFace::new(Arc::new(transport), Arc::clone(&hasher), Box::new(|job| job()), Box::new(move |_, _| { c.fetch_add(1, Ordering::SeqCst); })).with_time_zone(utc());
        Rig { pf, hasher, asked, changes, _dir: dir }
    }

    /// An answer listing each fingerprint under the repositories given for it.
    fn listing(map: Vec<(String, Vec<&'static str>)>) -> impl Fn(&[String]) -> String + Send + Sync {
        move |asked| {
            let mut o = serde_json::Map::new();
            for h in asked {
                let repos = map.iter().find(|(k, _)| k == h).map(|(_, r)| r.clone()).unwrap_or_default();
                o.insert(h.clone(), Value::Array(repos.iter().map(|r| serde_json::json!({ "repoId": r, "sha256": h })).collect()));
            }
            Value::Object(o).to_string()
        }
    }

    fn src(repo: &str) -> SourceRepo {
        SourceRepo { repo: repo.into(), guessed: false }
    }

    #[test]
    fn nothing_is_asked_before_a_click_and_never_in_a_private_deployment() {
        let r = rig(|_| panic!("asked"), vec![]);
        let dir = tempfile::tempdir().unwrap();
        let loc = hf(vec![file(dir.path(), "m.gguf", b"weights", Some(&sha(b"weights")))], "org/repo", false);
        let st = r.pf.status("llama.cpp", "m", &loc, Some(&src("org/repo")), true);
        assert_eq!((st.lookup.state, st.check.state), (LookupState::NotLooked, CheckState::NotChecked));
        assert!(st.lookup.can_look && st.check.can_check);
        // A private deployment: both say so, are disabled, and nothing is read or asked.
        let st = r.pf.status("llama.cpp", "m", &loc, Some(&src("org/repo")), false);
        assert_eq!((st.lookup.state, st.check.state), (LookupState::PrivateDeployment, CheckState::PrivateDeployment));
        assert_eq!(st.lookup.line, "Pirate Face is never contacted in a private deployment.");
        assert!(!st.lookup.can_look && !st.check.can_check);
        assert_eq!(r.pf.lookup_now("llama.cpp", "m", &loc, None, false).state, LookupState::PrivateDeployment);
        assert_eq!(r.pf.check_now("llama.cpp", "m", &loc, Some(&src("org/repo")), false).state, CheckState::PrivateDeployment);
        r.hasher.run_queued();
        assert!(r.asked.lock().unwrap().is_empty());
        assert_eq!(r.hasher.status(&loc.files[0].path), HashStatus::Idle, "no file read either");
    }

    /// Review finding 3 (11 Dec 2026): the public-network setting is read again immediately before
    /// every request to pirateface.co, after any file reading, and the work is dropped when it was
    /// turned off meanwhile: a check whose read finishes after the switch, a check whose request
    /// was about to start, and a lookup between its by-hash request and its torrent requests.
    #[test]
    fn review3_switching_to_a_private_deployment_mid_operation_stops_every_request() {
        use std::sync::atomic::AtomicBool;
        let dir = tempfile::tempdir().unwrap();
        let loc = hf(vec![file(dir.path(), "m.gguf", b"weights", Some(A))], "org/repo", false);
        // 1. The read finishes after the switch: nothing is asked.
        let r = rig(listing(vec![]), vec![]);
        let public = Arc::new(AtomicBool::new(true));
        let p = Arc::clone(&public);
        let pf = Arc::clone(&r.pf).with_public_check(Box::new(move || p.load(Ordering::SeqCst)));
        assert_eq!(pf.check_now("llama.cpp", "m", &loc, Some(&src("org/repo")), true).state, CheckState::Hashing);
        public.store(false, Ordering::SeqCst);
        r.hasher.run_queued();
        assert!(r.asked.lock().unwrap().is_empty(), "asked after switching to a private deployment");
        assert_eq!(pf.status("llama.cpp", "m", &loc, Some(&src("org/repo")), false).check.state, CheckState::PrivateDeployment);
        assert_eq!(pf.status("llama.cpp", "m", &loc, Some(&src("org/repo")), true).check.state, CheckState::NotChecked, "dropped: pressed again once public");

        // 2. The switch lands between the read and the request's thread starting.
        let asked: Arc<Mutex<Vec<PfRequest>>> = Arc::default();
        let log = Arc::clone(&asked);
        let jobs: Arc<Mutex<Vec<Box<dyn FnOnce() + Send>>>> = Arc::default();
        let queue = Arc::clone(&jobs);
        let hasher = Hasher::manual(HashCache::new(dir.path().join("h2.json")));
        let public = Arc::new(AtomicBool::new(true));
        let p = Arc::clone(&public);
        let pf = PirateFace::new(
            Arc::new(move |q: &PfRequest| {
                log.lock().unwrap().push(q.clone());
                Ok((200, b"{}".to_vec()))
            }),
            Arc::clone(&hasher),
            Box::new(move |job| queue.lock().unwrap().push(job)),
            Box::new(|_, _| {}),
        )
        .with_public_check(Box::new(move || p.load(Ordering::SeqCst)));
        // Switched while reading: the request isn't even started.
        let loc1 = hf(vec![file(dir.path(), "o.gguf", b"third weights", None)], "org/repo", false);
        pf.check_now("llama.cpp", "o", &loc1, Some(&src("org/repo")), true);
        public.store(false, Ordering::SeqCst);
        hasher.run_queued();
        assert!(jobs.lock().unwrap().is_empty(), "no request started after the switch");
        public.store(true, Ordering::SeqCst);
        let loc2 = hf(vec![file(dir.path(), "n.gguf", b"other weights", None)], "org/repo", false);
        pf.check_now("llama.cpp", "n", &loc2, Some(&src("org/repo")), true);
        hasher.run_queued();
        assert_eq!(jobs.lock().unwrap().len(), 1, "the request is about to start");
        public.store(false, Ordering::SeqCst);
        for job in jobs.lock().unwrap().drain(..) {
            job();
        }
        assert!(asked.lock().unwrap().is_empty(), "asked after switching to a private deployment");
        assert_eq!(pf.status("llama.cpp", "n", &loc2, Some(&src("org/repo")), true).check.state, CheckState::NotChecked, "dropped");

        // 3. A lookup: switched off once the by-hash answer is in, so no torrent request follows.
        let public = Arc::new(AtomicBool::new(true));
        let (p, off) = (Arc::clone(&public), Arc::clone(&public));
        let r = rig(
            move |hs| {
                off.store(false, Ordering::SeqCst);
                listing(vec![(s(A), vec!["org/repo", "other/repo"])])(hs)
            },
            vec![("org/repo", TORRENT)],
        );
        let pf = Arc::clone(&r.pf).with_public_check(Box::new(move || p.load(Ordering::SeqCst)));
        let v = pf.lookup_now("llama.cpp", "m", &loc, Some(&src("org/repo")), true);
        assert_eq!(r.asked.lock().unwrap().len(), 1, "only the request sent before the switch");
        assert_eq!(v.state, LookupState::PrivateDeployment);
        // Switched off before the click reached the backend's check: nothing at all.
        r.asked.lock().unwrap().clear();
        assert_eq!(pf.lookup_now("llama.cpp", "m", &loc, None, true).state, LookupState::PrivateDeployment);
        assert!(r.asked.lock().unwrap().is_empty());
    }

    #[test]
    fn a_lookup_sends_the_known_fingerprints_and_shows_repositories_seeders_and_licences() {
        let dir = tempfile::tempdir().unwrap();
        // Two files whose names record their fingerprints (B, A); the second one is read later, and
        // then its reading wins over its name.
        let read = file(dir.path(), "b.gguf", b"read-me", Some(A));
        let loc = hf(vec![file(dir.path(), "a.gguf", b"x", Some(B)), read.clone()], "Qwen/Qwen2.5-0.5B-Instruct-GGUF", false);
        let mine = sha(b"read-me");
        let r = rig(listing(vec![(s(B), vec!["myxcoder/xcoder", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "google/gemma-3-1b-it"])]), vec![("Qwen/Qwen2.5-0.5B-Instruct-GGUF", TORRENT), ("google/gemma-3-1b-it", GATED)]);
        // Nothing read yet: the names' fingerprints.
        let v = r.pf.lookup_now("llama.cpp", "m", &loc, Some(&src("qwen/qwen2.5-0.5b-instruct-gguf")), true);
        let first = r.asked.lock().unwrap()[0].clone();
        assert_eq!(first.json.as_deref(), Some(format!(r#"{{"hashes":["{B}","{A}"]}}"#).as_str()), "only fingerprints, and only known ones");
        assert_eq!(v.state, LookupState::Listed);
        assert_eq!(v.sent, 2);
        assert_eq!(v.repos.iter().map(|r| r.repo.as_str()).collect::<Vec<_>>(), ["Qwen/Qwen2.5-0.5B-Instruct-GGUF", "google/gemma-3-1b-it", "myxcoder/xcoder"], "the source first");
        assert!(v.repos[0].source && !v.repos[1].source);
        assert_eq!((v.repos[0].seeders, v.repos[0].leechers, v.repos[0].terms.as_deref()), (Some(2), Some(0), None));
        assert_eq!(v.repos[1].terms.as_deref(), Some("Gemma Terms of Use"), "a licence to accept first");
        assert_eq!((v.repos[2].seeders, v.repos[2].leechers), (None, None), "not listed as a torrent: not known");
        assert!(v.line.starts_with("Pirate Face lists 1 of this model's 2 files, under 3 repositories. Looked up "), "{}", v.line);
        let one = r.pf.lookup_view("e", "m", LookupState::Listed, 1, 1, Vec::new(), 1, None);
        assert_eq!(one.line, "Pirate Face lists this model's file under 1 repository.");
        // The requests: one by-hash, then the torrents of the first three.
        let urls: Vec<String> = r.asked.lock().unwrap().iter().map(|q| q.url.clone()).collect();
        assert_eq!(urls.len(), 1 + 3);
        assert!(urls.iter().all(|u| u.starts_with("https://pirateface.co/api/")));
        // Once the second file is read, its own fingerprint goes too.
        r.hasher.request(&read.path, Priority::User, (s("e"), s("m")), None);
        r.hasher.run_queued();
        r.asked.lock().unwrap().clear();
        let v = r.pf.lookup_now("llama.cpp", "m", &loc, None, true);
        assert_eq!(r.asked.lock().unwrap()[0].json.as_deref(), Some(format!(r#"{{"hashes":["{B}","{mine}"]}}"#).as_str()));
        assert!(v.line.starts_with("Pirate Face lists 1 of this model's 2 files, under 3 repositories."), "{}", v.line);
        // Kept for the page.
        assert_eq!(r.pf.status("llama.cpp", "m", &loc, None, true).lookup, v);
    }

    #[test]
    fn a_lookup_with_no_fingerprint_sends_nothing_and_a_listing_with_none_says_not_listed() {
        let dir = tempfile::tempdir().unwrap();
        let r = rig(listing(vec![]), vec![]);
        let loc = hf(vec![file(dir.path(), "a.gguf", b"x", None)], "o/r", false);
        let v = r.pf.lookup_now("vllm", "m", &loc, None, true);
        assert_eq!((v.state, v.label.as_str()), (LookupState::NoFingerprint, "No fingerprint yet"));
        assert!(r.asked.lock().unwrap().is_empty());
        // The settings file's id is never sent, nor is anything for a folder's combined value.
        let mut cfg = file(dir.path(), "config.json", b"{}", Some(A));
        cfg.role = Role::Config;
        assert_eq!(r.pf.lookup_now("vllm", "m", &hf(vec![cfg], "o/r", false), None, true).state, LookupState::NoFingerprint);
        let loc = hf(vec![file(dir.path(), "b.gguf", b"x", Some(A))], "o/r", false);
        let v = r.pf.lookup_now("vllm", "m", &loc, None, true);
        assert_eq!((v.state, v.label.as_str()), (LookupState::NotListed, "Not listed on Pirate Face"));
        // Ollama's own record is used when the files can't be read.
        let rec = Located { why_not: Some(WhyNot::ServiceOwned), record: Some(vec![(Role::Weights, format!("sha256:{C}"))]), ..Default::default() };
        assert_eq!(r.pf.known_hashes(&rec), vec![s(C)]);
    }

    #[test]
    fn a_check_reads_the_file_first_sends_only_its_own_reading_and_says_published_by_pirate_faces_record() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = b"the published weights";
        let mine = sha(bytes);
        // The name says A, but only the app's own reading may be sent.
        let loc = hf(vec![file(dir.path(), "m.gguf", bytes, Some(A))], "bartowski/SmolLM2-135M-Instruct-GGUF", false);
        let r = rig(listing(vec![(mine.clone(), vec!["dheerubhadoria/Geog-Q4_K_M", "bartowski/SmolLM2-135M-Instruct-GGUF"])]), vec![]);
        let source = source_repo(None, &loc);
        assert_eq!(source, Some(src("bartowski/SmolLM2-135M-Instruct-GGUF")));
        let v = r.pf.check_now("llama.cpp", "m", &loc, source.as_ref(), true);
        assert_eq!(v.state, CheckState::Hashing);
        assert_eq!(v.label, "Checking this computer's copy… 0%");
        assert!(r.asked.lock().unwrap().is_empty(), "nothing asked before the read");
        // A second click while it reads starts nothing new.
        assert_eq!(r.pf.check_now("llama.cpp", "m", &loc, source.as_ref(), true).state, CheckState::Hashing);
        r.hasher.run_queued();
        let asked = r.asked.lock().unwrap().clone();
        assert_eq!(asked.len(), 1, "one request, once");
        assert_eq!(asked[0].json.as_deref(), Some(format!(r#"{{"hashes":["{mine}"]}}"#).as_str()));
        let v = r.pf.status("llama.cpp", "m", &loc, source.as_ref(), true).check;
        assert_eq!(v.state, CheckState::PfListed);
        assert_eq!(v.label, "Published file, by Pirate Face's record");
        assert_eq!(v.line, format!("This computer's copy has the same fingerprint as the file Pirate Face lists under bartowski/SmolLM2-135M-Instruct-GGUF, this model's source. The app read the file itself. Pirate Face keeps its own record of the files published there, so this check works even when the publisher's own page is gone or can't be reached. Checked {}.", day_words(v.checked_at_ms.unwrap(), &utc())));
        assert_eq!(v.others, vec![s("dheerubhadoria/Geog-Q4_K_M")]);
        assert!(r.changes.load(Ordering::SeqCst) >= 2, "the page is told when it asks and when it is done");
        let json = serde_json::to_value(&v).unwrap();
        assert_eq!(json["state"], "pf_listed");
        assert!(!json.to_string().contains("\"matches\""), "never the published check's 'matches'");
    }

    /// 18 Dec 2026: a check and a lookup are about the files and the source they read; after a new
    /// pull, a changed file or a corrected source they are "not checked" again.
    #[test]
    fn a_result_is_shown_only_while_the_model_is_what_it_was_about() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = b"the published weights";
        let loc = hf(vec![file(dir.path(), "m.gguf", bytes, None)], "bartowski/SmolLM2-135M-Instruct-GGUF", false);
        let source = source_repo(None, &loc);
        let r = rig(listing(vec![(sha(bytes), vec!["bartowski/SmolLM2-135M-Instruct-GGUF"])]), vec![]);
        r.pf.check_now("llama.cpp", "m", &loc, source.as_ref(), true);
        r.hasher.run_queued();
        r.pf.lookup_now("llama.cpp", "m", &loc, source.as_ref(), true);
        let st = r.pf.status("llama.cpp", "m", &loc, source.as_ref(), true);
        assert_eq!((st.check.state, st.lookup.state), (CheckState::PfListed, LookupState::Listed));
        // Another source typed for it.
        let other = src("someone/else");
        let st = r.pf.status("llama.cpp", "m", &loc, Some(&other), true);
        assert_eq!((st.check.state, st.lookup.state), (CheckState::NotChecked, LookupState::NotLooked));
        // A new file in its place (a new pull), and the same name rewritten.
        let loc2 = hf(vec![file(dir.path(), "n.gguf", b"a newer file", None)], "bartowski/SmolLM2-135M-Instruct-GGUF", false);
        assert_eq!(r.pf.status("llama.cpp", "m", &loc2, source.as_ref(), true).check.state, CheckState::NotChecked);
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&loc.files[0].path, b"the published weightz").unwrap();
        let st = r.pf.status("llama.cpp", "m", &loc, source.as_ref(), true);
        assert_eq!((st.check.state, st.lookup.state), (CheckState::NotChecked, LookupState::NotLooked));
    }

    #[test]
    fn one_fingerprint_under_other_repositories_only_is_reported_as_exactly_that() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = b"a re-upload";
        let mine = sha(bytes);
        let loc = hf(vec![file(dir.path(), "m.gguf", bytes, None)], "someone/model-GGUF", false);
        let r = rig(listing(vec![(mine.clone(), vec!["a/one", "b/two", "c/three", "d/four", "e/five", "f/six", "g/seven"])]), vec![]);
        r.pf.check_now("llama.cpp", "m", &loc, source_repo(None, &loc).as_ref(), true);
        r.hasher.run_queued();
        let v = r.pf.status("llama.cpp", "m", &loc, source_repo(None, &loc).as_ref(), true).check;
        assert_eq!(v.state, CheckState::PfElsewhere);
        assert_eq!(v.label, "Listed on Pirate Face, not under this model's source");
        assert_eq!((v.others.len(), v.more), (MAX_OTHERS, 2));
        assert!(v.line.starts_with("Pirate Face lists this file under a/one, b/two, c/three and 4 more, not under someone/model-GGUF. It may be a copy or a re-upload; this doesn't show it is the file someone/model-GGUF published."), "{}", v.line);
        // Nothing listed anywhere.
        let r = rig(listing(vec![]), vec![]);
        r.pf.check_now("llama.cpp", "m", &loc, source_repo(None, &loc).as_ref(), true);
        r.hasher.run_queued();
        let v = r.pf.status("llama.cpp", "m", &loc, source_repo(None, &loc).as_ref(), true).check;
        assert_eq!((v.state, v.label.as_str()), (CheckState::PfNotListed, "Not listed on Pirate Face"));
    }

    #[test]
    fn judging_several_files_needs_every_one_under_the_source() {
        let (h1, h2) = (s(A), s(B));
        let map = |a: Vec<&str>, b: Vec<&str>| BTreeMap::from([(h1.clone(), a.into_iter().map(s).collect()), (h2.clone(), b.into_iter().map(s).collect())]);
        let hs = [h1.clone(), h2.clone()];
        assert_eq!(judge(&hs, &map(vec!["Org/Repo"], vec!["org/repo", "x/y"]), "org/repo").state, CheckState::PfListed, "names compared without regard to case");
        let j = judge(&hs, &map(vec!["org/repo"], vec!["x/y"]), "org/repo");
        assert_eq!((j.state, j.partly, j.others.clone()), (CheckState::PfElsewhere, true, vec![s("x/y")]));
        assert_eq!(judge(&hs, &map(vec![], vec![]), "org/repo").state, CheckState::PfNotListed);
        assert_eq!(judge(&[], &BTreeMap::new(), "org/repo").state, CheckState::PfNotListed);
        // Several files' words.
        let pf = rig(listing(vec![]), vec![]).pf;
        let v = pf.check_view("e", "m", CheckState::PfElsewhere, Some(&src("org/repo")), 2, Some(&j), None, None, true);
        assert_eq!(v.line, "Pirate Face lists only some of this model's files under org/repo (others under x/y). This doesn't show it is the model org/repo published.");
        let v = pf.check_view("e", "m", CheckState::PfListed, Some(&SourceRepo { repo: s("lmstudio-community/x"), guessed: true }), 2, None, None, None, true);
        assert!(v.line.starts_with("Every file of this computer's copy has the same fingerprint as a file Pirate Face lists under lmstudio-community/x (guessed from the folder it is in), this model's source."), "{}", v.line);
    }

    #[test]
    fn a_check_needs_a_hugging_face_source_and_a_file_it_can_read() {
        let dir = tempfile::tempdir().unwrap();
        let r = rig(|_| panic!("asked"), vec![]);
        let f = file(dir.path(), "m.gguf", b"x", None);
        // An Ollama library model: no Hugging Face repository.
        let ollama = Located { files: vec![f.clone()], source: Some(Source { api: Api::OllamaManifest, host: crate::weights_check::OLLAMA_HOST.into(), name: s("library/qwen2.5"), revision: s("0.5b"), guessed: false }), ..Default::default() };
        assert_eq!(source_repo(None, &ollama), None);
        let v = r.pf.check_now("ollama", "qwen2.5:0.5b", &ollama, None, true);
        assert_eq!((v.state, v.can_check), (CheckState::NoSource, false));
        // A typed source wins over a found one, and an hf.co Ollama model names its repository.
        assert_eq!(source_repo(Some("hf:unsloth/gemma-3-4b-it-GGUF@main"), &ollama), Some(src("unsloth/gemma-3-4b-it-GGUF")));
        assert_eq!(source_repo(Some("hf-ollama:unsloth/gemma-3-4b-it-GGUF@Q4_K_M"), &Located::default()), Some(src("unsloth/gemma-3-4b-it-GGUF")));
        assert_eq!(source_repo(Some("ollama:library/qwen2.5@0.5b"), &Located::default()), None);
        assert_eq!(source_repo(None, &hf(vec![], "lmstudio-community/x", true)), Some(SourceRepo { repo: s("lmstudio-community/x"), guessed: true }));
        // No file, or one the app can't read.
        let none = r.pf.check_now("exo", "m", &Located::why(WhyNot::NoFile), Some(&src("o/r")), true);
        assert_eq!((none.state, none.can_check), (CheckState::NoFile, false));
        let owned = r.pf.check_now("ollama", "m", &Located::why(WhyNot::ServiceOwned), Some(&src("o/r")), true);
        assert_eq!((owned.state, owned.can_check), (CheckState::Unreadable, false));
        let gone = LocalFile { path: dir.path().join("missing.gguf"), ..f };
        let gone = hf(vec![gone], "o/r", false);
        let v = r.pf.check_now("llama.cpp", "m", &gone, Some(&src("o/r")), true);
        r.hasher.run_queued();
        let after = r.pf.status("llama.cpp", "m", &gone, Some(&src("o/r")), true).check;
        assert!(matches!(v.state, CheckState::Unreadable | CheckState::Hashing));
        assert_eq!((after.state, after.can_check), (CheckState::Unreadable, true), "a file that can't be read: try again");
        assert!(r.asked.lock().unwrap().is_empty());
    }

    #[test]
    fn failures_have_their_words() {
        let dir = tempfile::tempdir().unwrap();
        let loc = hf(vec![file(dir.path(), "m.gguf", b"x", Some(A))], "o/r", false);
        for (status, state, label) in [(503u16, LookupState::Unreachable, "Couldn't reach Pirate Face"), (200, LookupState::BadAnswer, "Couldn't look it up")] {
            let r = rig(|_| s("not json"), vec![]);
            let pf = PirateFace::new(Arc::new(move |_: &PfRequest| Ok((status, b"not json".to_vec()))), Arc::clone(&r.hasher), Box::new(|j| j()), Box::new(|_, _| {}));
            let v = pf.lookup_now("e", "m", &loc, None, true);
            assert_eq!((v.state, v.label.as_str()), (state, label));
            assert!(v.can_look);
        }
        let pf = PirateFace::new(Arc::new(|_: &PfRequest| Err(NetError::Unreachable)), Hasher::manual(HashCache::new(dir.path().join("h.json"))), Box::new(|j| j()), Box::new(|_, _| {}));
        let hasher = Arc::clone(&pf.hasher);
        pf.check_now("e", "m", &loc, Some(&src("o/r")), true);
        hasher.run_queued();
        let v = pf.status("e", "m", &loc, Some(&src("o/r")), true).check;
        assert_eq!((v.state, v.label.as_str(), v.line.as_str(), v.can_check), (CheckState::Unreachable, "Couldn't reach Pirate Face", "Try again later.", true));
    }

    #[test]
    fn list_words_read_naturally() {
        let n = |xs: &[&str]| xs.iter().map(|x| s(x)).collect::<Vec<_>>();
        assert_eq!(list_words(&n(&["a"]), 0), "a");
        assert_eq!(list_words(&n(&["a", "b"]), 0), "a and b");
        assert_eq!(list_words(&n(&["a", "b", "c"]), 0), "a, b and c");
        assert_eq!(list_words(&n(&["a", "b", "c", "d"]), 0), "a, b, c and 1 more");
        assert_eq!(list_words(&n(&["a"]), 3), "a and 3 more");
        assert_eq!(list_words(&n(&["a", "b"]), 2), "a, b and 2 more");
    }

    /// Live (by hand): a model `pf download` put in a Hugging Face cache is found with its source, read
    /// by the app, and checked with Pirate Face for real (one by-hash request, one lookup and its
    /// torrent requests). `OH_PF_LIVE_FILE=<the snapshot's .gguf path> cargo test -p openhydra-agent
    /// --lib pirateface::tests::live -- --ignored --nocapture`.
    #[test]
    #[ignore = "asks pirateface.co"]
    fn live_a_downloaded_model_is_found_read_and_checked_with_pirate_face() {
        let path = PathBuf::from(std::env::var("OH_PF_LIVE_FILE").expect("OH_PF_LIVE_FILE"));
        let loc = crate::weights_check::locate_path(&path, None);
        println!("located: source {:?}, files {:?}", loc.source, loc.files.iter().map(|f| (&f.rel_name, f.size, &f.name_digest)).collect::<Vec<_>>());
        let source = source_repo(None, &loc);
        println!("source repo: {source:?}; link {:?}", loc.source.as_ref().and_then(crate::model_source::link_of).map(|l| l.to_link()));
        let dir = tempfile::tempdir().unwrap();
        let hasher = Hasher::manual(HashCache::new(dir.path().join("hashes.json")));
        let pf = PirateFace::new(Arc::new(https_transport), Arc::clone(&hasher), Box::new(|j| j()), Box::new(|_, _| {}));
        let first = pf.check_now("llama.cpp", "live", &loc, source.as_ref(), true);
        println!("check, at once: {} / {}", first.label, first.line);
        hasher.run_queued();
        let v = pf.status("llama.cpp", "live", &loc, source.as_ref(), true);
        println!("check: {:?} / {} / {} / others {:?} +{}", v.check.state, v.check.label, v.check.line, v.check.others, v.check.more);
        let l = pf.lookup_now("llama.cpp", "live", &loc, source.as_ref(), true);
        println!("lookup: {:?} / {} / {}", l.state, l.label, l.line);
        for r in &l.repos {
            println!("  {} source={} files={} seeders={:?} leechers={:?} terms={:?}", r.repo, r.source, r.files, r.seeders, r.leechers, r.terms);
        }
        assert_eq!(v.check.state, CheckState::PfListed);
    }

    /// Display only: nothing that decides trust, routing, reputation, credits, cards or adverts
    /// reads Pirate Face's answers.
    #[test]
    fn nothing_that_decides_trust_routing_or_credit_reads_pirate_face() {
        for (path, src) in [
            ("protocol/src/trust.rs", include_str!("../../protocol/src/trust.rs")),
            ("protocol/src/router.rs", include_str!("../../protocol/src/router.rs")),
            ("protocol/src/credit.rs", include_str!("../../protocol/src/credit.rs")),
            ("protocol/src/receipts.rs", include_str!("../../protocol/src/receipts.rs")),
            ("protocol/src/verify.rs", include_str!("../../protocol/src/verify.rs")),
            ("agent/src/consumer.rs", include_str!("consumer.rs")),
            ("agent/src/gateway.rs", include_str!("gateway.rs")),
            ("agent/src/provider.rs", include_str!("provider.rs")),
            ("agent/src/cards.rs", include_str!("cards.rs")),
            ("agent/src/receipt.rs", include_str!("receipt.rs")),
            ("agent/src/swarm_sync.rs", include_str!("swarm_sync.rs")),
            ("agent/src/weights_check.rs", include_str!("weights_check.rs")),
        ] {
            for word in ["pirateface", "PirateFace", "pf_listed"] {
                assert!(!src.contains(word), "{path} mentions {word}");
            }
        }
    }
}
