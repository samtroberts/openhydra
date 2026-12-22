// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! **Models › Discover**: finding a model to download on Hugging Face and Pirate Face, the torrent of
//! one of its versions, and checking a downloaded file (contract:
//! `docs/plans-2026-12-11/discover-contract.md`). Nothing here downloads a model: the desktop app does,
//! with Pirate Face's own tool, from a [`Plan`] made here.
//!
//! * [`Discover::search_hf`] / [`Discover::search_pf`]: one request each, for the words the person
//!   searched for.
//! * [`Discover::files`]: a repository's versions and their sizes, from Hugging Face's file list.
//! * [`Discover::model`]: the dialog: the versions, and which of them Pirate Face has (one lookup).
//! * [`Discover::magnet`]: a version's magnet link, read from Pirate Face and checked strictly
//!   ([`check_magnet`]). The page names a repository and a version, never an address.
//! * [`Discover::check_files`]: a file the person chose, compared with the fingerprint Hugging Face
//!   publishes. A mismatch is refused.
//! * [`Discover::check_download`]: every file of a download, compared with what Hugging Face publishes
//!   for the commit it is of: the SHA-256 of a large file, the git blob id of a small one.
//! * Only what Hugging Face's own list gives a fingerprint for is downloaded in the app
//!   ([`Version::checkable`]); a model behind a licence there ([`Model::gated`]) never is.
//!
//! **Never in a private deployment**: the setting is read again immediately before every request.
//! **Search words are never logged**, and nothing here writes to a log at all (a test looks). What an
//! answer says is untrusted: names pass the source-link grammar, everything else is a number, a
//! fingerprint or a fixed word.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::Value;

use crate::pirateface::{self, is_sha256_hex, repo_ok, PfRequest, PfTransport};
use crate::weights::{self, FileKey, HashError};
use crate::weights_check::{self, rel_path_ok, Api, Lookup, NetError, Request, Source, Transport, HF_HOST};

/// The models asked of Hugging Face for one search.
pub const HF_ROWS: usize = 30;
/// The most rows read from one Pirate Face search (it answered exactly 30 on 16 Dec 2026).
pub const PF_ROWS: usize = 100;
/// The largest Hugging Face answer read (a search, a file list).
pub const HF_CAP: usize = 2 * 1024 * 1024;
/// The most characters and words of a search sent.
pub const MAX_QUERY_CHARS: usize = 100;
pub const MAX_QUERY_WORDS: usize = 8;
/// The models asked of Hugging Face for the list shown before a search ([`Discover::popular`]): more
/// than are shown, as some of them are of kinds no engine of the app runs (speech, video).
pub const POPULAR_ASK: usize = 60;
/// How long that list is used again: for the run, an hour at most.
const POPULAR_KEEP: Duration = Duration::from_secs(60 * 60);
/// What Hugging Face says a model in that list does, for one the app's engines can run: chat, chat
/// that also reads pictures, or not said. A decision model is one too, whatever its tag says.
const POPULAR_PIPELINES: [&str; 2] = ["text-generation", "image-text-to-text"];
/// How long a file list and a Pirate Face answer are used again.
const FILES_KEEP: Duration = Duration::from_secs(30 * 60);
const TORRENT_KEEP: Duration = Duration::from_secs(2 * 60);
const KEEP_MAX: usize = 256;
/// The most versions shown for one repository.
const MAX_VERSIONS: usize = 64;

// ── Answers ──

/// What a source said.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Answer {
    Ok,
    /// The source doesn't have it (or it isn't public).
    NotListed,
    Unreachable,
    /// The source asked the app to slow down.
    Busy,
    BadAnswer,
    /// Never asked in a private deployment.
    PrivateDeployment,
    /// The person switched this source off.
    Off,
}

/// The kind of files a model comes as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    Gguf,
    Mlx,
    Safetensors,
}

/// One model Hugging Face found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HfRow {
    pub repo: String,
    /// Downloads in the last 30 days.
    pub downloads: Option<u64>,
    /// The licence's id (`apache-2.0`).
    pub license: Option<String>,
    pub format: Option<Format>,
    /// What the model does, as Hugging Face tags it (`text-generation`, `image-to-image`): the page
    /// says a text engine runs it only for a text model.
    pub pipeline: Option<String>,
    /// The repository's tag `decision-model` (exactly): a model that answers yes or no with a
    /// probability, picks a label or scores, asked through Ollama's `/v1/systemone`, not by chatting.
    pub decision: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HfFound {
    pub state: Answer,
    pub rows: Vec<HfRow>,
}

/// One model Pirate Face found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PfRow {
    pub repo: String,
    pub seeders: u32,
    /// The size of all it lists for the repository (every version), as it rounds it.
    pub size: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PfFound {
    pub state: Answer,
    pub rows: Vec<PfRow>,
}

/// The version of Pirate Face's download tool (`pf`, PyPI `pirateface`) the desktop app runs.
pub const PF_TOOL: &str = "0.3.5";

/// [`PF_TOOL`] never takes a file from a torrent that holds only that file: it says "not in the
/// torrent" and fetches it from Hugging Face (its `client/files.py`, `_relative`; contract, measured
/// facts). With this, the app says so before the download. Set it to `false` together with a
/// [`PF_TOOL`] that has the fix, and the notice goes.
const PF_TOOL_SKIPS_ONE_FILE_TORRENTS: bool = true;

/// One version of a model: the file, or the set of files, that would be downloaded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Version {
    /// Names the version in a command; also its Ollama tag (letters, digits, `.`, `_`, `-`).
    pub id: String,
    /// What the list shows: `Q4_K_M`, or the file's name when two versions share a label.
    pub label: String,
    /// Bytes to download; `None` when not known.
    pub size: Option<u64>,
    /// How many files the model's weights are in.
    pub parts: u32,
    /// Pirate Face has exactly these files; `None`: not asked, or no answer.
    pub on_pf: Option<bool>,
    /// People sharing it there, when that answer was about this version.
    pub seeders: Option<u32>,
    /// Where the app's own download gets it. `Some(true)`: Pirate Face's tool takes it from the swarm;
    /// `Some(false)`: the tool joins the swarm and still fetches it from Hugging Face; `None`: not
    /// through Pirate Face at all, plainly from Hugging Face.
    pub swarm: Option<bool>,
    /// Its files are in this computer's Hugging Face cache and were checked before, also in an
    /// earlier run of the app: it can be used without a download.
    pub here: bool,
    /// Hugging Face's own list gives a fingerprint for every file a download takes: only then is it
    /// downloaded in the app, since only then can what arrives be checked (owner, 18 Dec 2026).
    pub checkable: bool,
    #[serde(skip)]
    format: Option<Format>,
    /// The weights files: path in the repository, SHA-256 (64 hex).
    #[serde(skip)]
    files: Vec<(String, String)>,
    /// Every file a download fetches: the weights and the small files an engine needs beside them.
    #[serde(skip)]
    take: Vec<RepoFile>,
    /// Pirate Face's id for this version.
    #[serde(skip)]
    quant: Option<String>,
}

impl Version {
    /// One GGUF file: what can be added to Ollama.
    pub fn one_gguf(&self) -> bool {
        matches!(self.files.as_slice(), [(path, _)] if path.ends_with(".gguf"))
    }

    /// What its files are: Safetensors or MLX as its repository is called ([`versions_of`]).
    pub fn format(&self) -> Option<Format> {
        self.format
    }

    /// Its name in llama.cpp: the published file's, without the part number of a split one. The name
    /// `llama-server` gives a model by itself, so it is the same when it is started by hand. Except
    /// where only `repo`'s name says the model is uncensored (17 Dec 2026: 52 of the 182 most
    /// downloaded such GGUF repositories have files whose names don't): `-uncensored` is added, so
    /// sharing it asks for the agreement and its cards say so.
    pub fn llama_name(&self, repo: &str) -> Option<String> {
        let stem = base_name(&self.files.first()?.0).strip_suffix(".gguf")?;
        let name = shard(stem).0;
        // Only letters, digits, `.`, `_` and `-`: no comma, which would make it two names.
        let name = if crate::share_policy::is_uncensored_name(repo) && !crate::share_policy::is_uncensored_name(name) { format!("{name}-uncensored") } else { name.to_string() };
        (rel_path_ok(&name) && id_ok(&name)).then_some(name)
    }

    /// The file `llama-server` is started with: the one file, or the first part of a split version,
    /// whose other parts it finds beside it by their published names. `None` when they aren't there.
    pub fn llama_file(&self, v: &Verified) -> Option<PathBuf> {
        if self.one_gguf() {
            return v.files.first().map(|f| f.0.clone());
        }
        let first = &self.files.first().filter(|f| f.0.ends_with(".gguf"))?.0;
        let folder = v.files.first()?.0.parent()?;
        let there = |p: &str| v.files.iter().any(|(f, _)| *f == folder.join(base_name(p)));
        self.files.iter().all(|f| there(&f.0)).then(|| folder.join(base_name(first)))
    }
}

/// What a download of one version fetches (`Discover::plan`). Its names passed the checks for a
/// repository's name ([`repo_ok`]) and for a file's path ([`rel_path_ok`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub repo: String,
    /// Every file, the weights first.
    pub files: Vec<RepoFile>,
    /// The weights' paths, among `files`: what is compared with the published fingerprints.
    pub weights: Vec<String>,
    /// As [`Version::swarm`].
    pub swarm: Option<bool>,
    /// As [`Version::checkable`].
    pub checkable: bool,
}

impl Plan {
    /// Bytes to download; `None` when a size isn't known.
    pub fn size(&self) -> Option<u64> {
        known_size(self.files.iter().map(|f| f.size))
    }
}

/// A repository's versions (`discover_files`): what the list shows for size and format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Files {
    pub repo: String,
    pub state: Answer,
    pub format: Option<Format>,
    pub versions: Vec<Version>,
}

/// "Check" on a row: is this one model on Pirate Face?
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Listed {
    pub state: Answer,
    pub seeders: Option<u32>,
}

/// The dialog (`discover_model`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Model {
    pub repo: String,
    pub hf: Answer,
    pub pf: Answer,
    pub format: Option<Format>,
    pub versions: Vec<Version>,
    /// The licence to accept on Pirate Face first (it gives out no link until then).
    pub terms: Option<String>,
    /// Hugging Face hides its fingerprints: its licence must be accepted there first, with an account
    /// the app doesn't use. The versions' fingerprints are then Pirate Face's, where it has them.
    pub gated: bool,
    /// A GGUF repository with a separate image part (`mmproj`), which a download leaves out.
    pub vision: bool,
    /// What the model does, as Hugging Face tags it (`pipeline_tag`); `None` when it has no tag or
    /// Hugging Face wasn't asked ([`Model::kind_known`]).
    pub pipeline: Option<String>,
    /// The repository's tag `decision-model` (exactly), as Hugging Face lists it.
    pub decision: bool,
    /// Hugging Face was asked what this model is and answered (when it was opened, or in a search of
    /// this run): only then are `pipeline` and `decision` its word. Without it, nothing may be said of
    /// whether it fits, works with an engine, or is a decision model.
    pub kind_known: bool,
}

/// What Hugging Face says a model is: its `pipeline_tag`, and whether it carries the tag
/// `decision-model`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct Kind {
    pipeline: Option<String>,
    decision: bool,
}

/// A model's kind from one entry of Hugging Face's answer (a search row, or a model's own answer).
/// The tags are a stranger's words: at most 256 of them, each short; only ever compared, never shown.
fn kind_of(m: &Value) -> Kind {
    let tags: Vec<&str> = m.get("tags").and_then(Value::as_array).map(|t| t.iter().take(256).filter_map(Value::as_str).filter(|s| s.len() <= 128).collect()).unwrap_or_default();
    Kind { pipeline: m.get("pipeline_tag").and_then(Value::as_str).and_then(short_id), decision: tags.contains(&"decision-model") }
}

/// What asking for a version's magnet link found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MagnetAnswer {
    Ok(Magnet),
    /// Pirate Face doesn't have this version.
    NotListed,
    /// Its licence must be accepted on Pirate Face first.
    Terms(String),
    /// The link it gave didn't pass [`check_magnet`].
    Refused,
    /// No usable answer.
    Failed(Answer),
}

// ── The search ──

/// The words of a search: control characters out, at most [`MAX_QUERY_CHARS`] and
/// [`MAX_QUERY_WORDS`]. Empty when there is less than two letters or digits to search for.
pub fn query_words(query: &str) -> Vec<String> {
    let q = crate::web_search::clean(query, MAX_QUERY_CHARS);
    let words: Vec<String> = q.split_whitespace().take(MAX_QUERY_WORDS).map(str::to_string).collect();
    if words.iter().flat_map(|w| w.chars()).filter(|c| c.is_alphanumeric()).count() < 2 {
        return Vec::new();
    }
    words
}

/// `GET https://huggingface.co/api/models?search=…`: the most downloaded models for the words.
pub fn hf_search_request(words: &[String]) -> Option<Request> {
    if words.is_empty() {
        return None;
    }
    let mut url = reqwest::Url::parse(&format!("https://{HF_HOST}/api/models")).ok()?;
    url.query_pairs_mut().append_pair("search", &words.join(" ")).append_pair("limit", &HF_ROWS.to_string()).append_pair("sort", "downloads").append_pair("direction", "-1");
    Some(Request { url: url.to_string(), accept: Some("application/json"), form: None, cap: HF_CAP })
}

/// `GET https://huggingface.co/api/models?filter=gguf&sort=downloads&direction=-1&limit=60`: the most
/// downloaded models with GGUF files (what Ollama, llama.cpp and LM Studio run). No words of anyone's.
/// By downloads, not "trending": trending is the last days' new repositories (on 18 Dec 2026, 26 of
/// its first 30 were under three weeks old, many of them copies of one model), and downloads is
/// the order a search shows too.
pub fn hf_popular_request() -> Request {
    let url = format!("https://{HF_HOST}/api/models?filter=gguf&sort=downloads&direction=-1&limit={POPULAR_ASK}");
    Request { url, accept: Some("application/json"), form: None, cap: HF_CAP }
}

/// The popular list's rows: GGUF models the app's engines can run ([`POPULAR_PIPELINES`]), at most
/// [`HF_ROWS`], in Hugging Face's order.
pub fn parse_hf_popular(body: &[u8]) -> Option<Vec<HfRow>> {
    let rows = parse_hf_rows(body, POPULAR_ASK)?;
    let runs = |r: &HfRow| r.decision || r.pipeline.as_deref().is_none_or(|p| POPULAR_PIPELINES.contains(&p));
    Some(rows.into_iter().filter(|r| r.format == Some(Format::Gguf) && runs(r)).take(HF_ROWS).collect())
}

/// A short id in an answer (a licence's): lowercase letters, digits and `.-_+`.
fn short_id(s: &str) -> Option<String> {
    ((1..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b".-_+".contains(&b))).then(|| s.to_string())
}

/// Hugging Face's search answer: public models with a valid name, each once, in its order.
pub fn parse_hf_search(body: &[u8]) -> Option<Vec<HfRow>> {
    parse_hf_rows(body, HF_ROWS)
}

/// Hugging Face's list of models: at most `max` public models with a valid name, each once.
fn parse_hf_rows(body: &[u8], max: usize) -> Option<Vec<HfRow>> {
    let v: Value = serde_json::from_slice(body).ok()?;
    let mut rows: Vec<HfRow> = Vec::new();
    for m in v.as_array()? {
        let Some(repo) = m.get("id").and_then(Value::as_str).filter(|r| repo_ok(r)) else { continue };
        if m.get("private").and_then(Value::as_bool) == Some(true) || rows.iter().any(|r| r.repo.eq_ignore_ascii_case(repo)) {
            continue;
        }
        // A stranger's words: at most 256 of them, each short; only ever compared, never shown.
        let tags: Vec<&str> = m.get("tags").and_then(Value::as_array).map(|t| t.iter().take(256).filter_map(Value::as_str).filter(|s| s.len() <= 128).collect()).unwrap_or_default();
        let has = |t: &str| tags.iter().any(|x| x.eq_ignore_ascii_case(t));
        let format = if has("gguf") {
            Some(Format::Gguf)
        } else if has("mlx") || m.get("library_name").and_then(Value::as_str) == Some("mlx") {
            Some(Format::Mlx)
        } else if has("safetensors") {
            Some(Format::Safetensors)
        } else {
            None
        };
        let kind = kind_of(m);
        rows.push(HfRow {
            repo: repo.to_string(),
            downloads: m.get("downloads").and_then(Value::as_u64),
            license: tags.iter().find_map(|t| t.strip_prefix("license:")).and_then(short_id),
            format,
            pipeline: kind.pipeline,
            decision: kind.decision,
        });
        if rows.len() >= max {
            break;
        }
    }
    Some(rows)
}

/// `2.9 GiB`, `953 MiB` as bytes.
fn size_words(n: &str, unit: &str) -> Option<u64> {
    let n: f64 = n.parse().ok().filter(|n: &f64| n.is_finite() && (0.0..1e6).contains(n))?;
    let mult = match unit {
        "B" => 1.0,
        "KiB" => 1024.0,
        "MiB" => 1024f64.powi(2),
        "GiB" => 1024f64.powi(3),
        "TiB" => 1024f64.powi(4),
        _ => return None,
    };
    Some((n * mult) as u64)
}

/// Pirate Face's plain-text search answer: a line for each model (name, size or `-`, `N seeds`,
/// magnet link). Lines that aren't one are left out; an answer with no such line is one only when it
/// says nothing matched. The links in it are never used: a version's is read when it is asked for.
pub fn parse_pf_search(body: &[u8]) -> Option<Vec<PfRow>> {
    let text = std::str::from_utf8(body).ok()?;
    let mut rows: Vec<PfRow> = Vec::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let (repo, size, n, seeds, rest) = match f.as_slice() {
            [repo, "-", n, seeds, rest @ ..] => (*repo, None, *n, *seeds, rest),
            [repo, s, unit, n, seeds, rest @ ..] if size_words(s, unit).is_some() => (*repo, size_words(s, unit), *n, *seeds, rest),
            _ => continue,
        };
        let Some(n) = pirateface::count(Some(&Value::String(n.into()))) else { continue };
        if !repo_ok(repo) || !matches!(seeds, "seeds" | "seed") || !rest.first().is_some_and(|m| m.starts_with("magnet:?")) || rows.iter().any(|r| r.repo.eq_ignore_ascii_case(repo)) {
            continue;
        }
        rows.push(PfRow { repo: repo.to_string(), seeders: n, size });
        if rows.len() >= PF_ROWS {
            break;
        }
    }
    (!rows.is_empty() || text.trim_start().starts_with("No torrents match")).then_some(rows)
}

// ── A repository's versions ──

/// One file of a repository.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RepoFile {
    pub path: String,
    pub size: u64,
    /// The SHA-256 (64 hex) of a large file.
    pub sha256: Option<String>,
    /// The git blob id (40 hex) Hugging Face gives each file: what a small file is compared with.
    pub git_oid: Option<String>,
    /// Hugging Face hides the large file's SHA-256 (64 `*`): a model whose licence must be accepted
    /// there first (seen 17 Dec 2026 for `meta-llama/…` and `google/gemma-3-1b-it`).
    pub masked: bool,
    /// Its fingerprints are Hugging Face's own, from its file list; not another's word.
    pub from_hf: bool,
}

/// `GET https://huggingface.co/api/models/<repo>`: what the model is (its `pipeline_tag`, its tags).
pub fn hf_model_request(repo: &str) -> Option<Request> {
    repo_ok(repo).then(|| Request { url: format!("https://{HF_HOST}/api/models/{repo}"), accept: Some("application/json"), form: None, cap: HF_CAP })
}

/// Hugging Face's answer about one model, when it is about `repo` and public.
fn parse_hf_model(body: &[u8], repo: &str) -> Option<Kind> {
    let v: Value = serde_json::from_slice(body).ok()?;
    let about = v.get("id").and_then(Value::as_str).is_some_and(|id| id.eq_ignore_ascii_case(repo));
    (about && v.get("private").and_then(Value::as_bool) != Some(true)).then(|| kind_of(&v))
}

/// `GET https://huggingface.co/api/models/<repo>/tree/main?recursive=true`.
pub fn hf_files_request(repo: &str) -> Option<Request> {
    repo_ok(repo).then(|| Request { url: format!("https://{HF_HOST}/api/models/{repo}/tree/main?recursive=true"), accept: Some("application/json"), form: None, cap: HF_CAP })
}

/// A fingerprint Hugging Face hides: 64 asterisks, where an account hasn't accepted the licence.
pub fn is_masked(h: &str) -> bool {
    h.len() == 64 && h.bytes().all(|b| b == b'*')
}

/// Hugging Face's file list. Files whose path isn't a plain one are left out.
pub fn parse_hf_files(body: &[u8]) -> Option<Vec<RepoFile>> {
    let v: Value = serde_json::from_slice(body).ok()?;
    let files = v.as_array()?.iter().filter(|e| e.get("type").and_then(Value::as_str) == Some("file"));
    Some(
        files
            .filter_map(|e| {
                let path = e.get("path")?.as_str().filter(|p| rel_path_ok(p))?;
                let lfs = e.get("lfs").and_then(|l| l.get("oid")).and_then(Value::as_str);
                let sha256 = lfs.filter(|h| is_sha256_hex(h)).map(str::to_string);
                let masked = lfs.is_some_and(is_masked);
                let git_oid = e.get("oid").and_then(Value::as_str).filter(|h| weights::is_hex(h, 40)).map(str::to_ascii_lowercase);
                Some(RepoFile { path: path.to_string(), size: e.get("size")?.as_u64()?, sha256, git_oid, masked, from_hf: true })
            })
            .collect(),
    )
}

/// `…-00001-of-00004` at the end of a file's stem: the stem without it, the part, and of how many.
fn shard(stem: &str) -> (&str, Option<(u32, u32)>) {
    let n5 = |s: &str| (s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse::<u32>().ok()).flatten();
    let parts = || {
        let (rest, of) = stem.rsplit_once("-of-")?;
        let (base, at) = rest.rsplit_once('-')?;
        let (at, of) = (n5(at)?, n5(of)?);
        (at >= 1 && at <= of && of <= 999).then_some((base, (at, of)))
    };
    match parts() {
        Some((base, p)) => (base, Some(p)),
        None => (stem, None),
    }
}

/// Whether `t` (uppercase) names a quantisation: `Q4_K_M`, `IQ3_XS`, `Q8_0`, `BF16`.
fn is_quant(t: &str) -> bool {
    if matches!(t, "F16" | "FP16" | "BF16" | "F32" | "FP32") {
        return true;
    }
    let Some(rest) = ["IQ", "TQ", "Q"].iter().find_map(|p| t.strip_prefix(p)) else { return false };
    let mut segs = rest.split('_');
    let n = segs.next().unwrap_or("");
    (1..=2).contains(&n.len()) && n.bytes().all(|b| b.is_ascii_digit()) && segs.all(|s| (1..=3).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric()))
}

/// The quantisation a GGUF file's name states (its last one), uppercase; `UD-` kept in front.
fn quant_label(stem: &str) -> Option<String> {
    let up = stem.to_ascii_uppercase();
    let tokens: Vec<&str> = up.split(['-', '.']).collect();
    tokens.iter().enumerate().rev().find_map(|(i, t)| {
        let q = std::iter::once(0).chain(t.match_indices('_').map(|(at, _)| at + 1)).map(|at| &t[at..]).find(|s| is_quant(s))?;
        Some(if q.len() == t.len() && i > 0 && tokens[i - 1] == "UD" { format!("UD-{q}") } else { q.to_string() })
    })
}

/// A version's id: an Ollama tag and part of a command, so letters, digits and `._-` only. Never
/// ending in `.gguf`: the share policy reads such a name as a file's path and keys it by another name
/// (`share_policy::migrate_key`), so a choice made for the model wouldn't be the model's.
fn id_ok(s: &str) -> bool {
    let b = s.as_bytes();
    !s.to_ascii_lowercase().ends_with(".gguf") && (1..=128).contains(&b.len()) && b[0].is_ascii_alphanumeric() && b.iter().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(c)) && !s.contains("..")
}

/// The versions offered first, best balance of size and quality first.
const PREFERRED: [&str; 12] = ["Q4_K_M", "UD-Q4_K_M", "UD-Q4_K_XL", "Q4_K_S", "Q4_0", "IQ4_XS", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q3_K_M", "Q3_K_L"];

fn base_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// A GGUF file that isn't the model itself: a vision part, the table quantising used, or a draft
/// head for speculative decoding (`MTP/mtp-…-Q4_K.gguf`, `MTP/dflash-…-Q4_K_M.gguf`: a few hundred
/// megabytes, named with a quant like a version). Seen 18 Dec 2026 on Hugging Face's most
/// downloaded GGUF repository: the 240 MB draft head was taken for the 35B model's Q4_K_M, so the
/// list said "240 MB, Runs well" and a download would have fetched the helper, not the model.
fn is_side_file(path: &str) -> bool {
    let n = base_name(path).to_ascii_lowercase();
    let draft_name = ["mtp-", "mtp_", "mtp.", "dflash-", "dflash_", "dflash."].iter().any(|p| n.starts_with(p));
    let draft_folder = path.rsplit_once('/').is_some_and(|(dir, _)| dir.split('/').any(|d| ["mtp", "dflash", "draft", "drafts"].contains(&d.to_ascii_lowercase().as_str())));
    n.contains("mmproj") || n.contains("imatrix") || draft_name || draft_folder
}

fn gguf_versions(files: &[RepoFile]) -> Vec<Version> {
    // Grouped by the file's path without its part number.
    let mut groups: Vec<(String, u32, Vec<&RepoFile>)> = Vec::new();
    for f in files {
        let Some(stem) = f.path.strip_suffix(".gguf").filter(|_| !is_side_file(&f.path)) else { continue };
        let (base, part) = shard(stem);
        let of = part.map_or(1, |p| p.1);
        match groups.iter_mut().find(|g| g.0 == base && g.1 == of) {
            Some(g) => g.2.push(f),
            None => groups.push((base.to_string(), of, vec![f])),
        }
    }
    // Every part, each with the fingerprint Hugging Face gives large files, or hides behind a licence.
    groups.retain(|g| g.2.len() == g.1 as usize && g.2.iter().all(|f| f.sha256.is_some() || f.masked));
    let labels: Vec<Option<String>> = groups.iter().map(|g| quant_label(base_name(&g.0))).collect();
    let mut out: Vec<Version> = Vec::new();
    for (i, (base, of, fs)) in groups.iter().enumerate() {
        let alone = labels[i].as_ref().filter(|l| labels.iter().filter(|x| x.as_ref() == Some(*l)).count() == 1);
        // Two versions with one label (a repository of several models): the file's own name.
        let (id, label) = match alone {
            Some(l) => (l.clone(), l.clone()),
            None => (base_name(base).to_string(), base_name(base).to_string()),
        };
        if !id_ok(&id) || out.iter().any(|v| v.id.eq_ignore_ascii_case(&id)) {
            continue;
        }
        let mut list: Vec<(String, String)> = fs.iter().map(|f| (f.path.clone(), f.sha256.clone().unwrap_or_default())).collect();
        list.sort();
        let mut take: Vec<RepoFile> = fs.iter().map(|f| (*f).clone()).collect();
        take.sort_by(|a, b| a.path.cmp(&b.path));
        let checkable = checkable(&take);
        out.push(Version { id, label, size: known_size(fs.iter().map(|f| f.size)), parts: *of, on_pf: None, seeders: None, swarm: None, here: false, checkable, format: None, files: list, take, quant: None });
    }
    let first = PREFERRED.iter().find_map(|p| out.iter().position(|v| v.label == *p));
    let first = first.map(|i| out.remove(i));
    out.sort_by(|a, b| a.size.unwrap_or(u64::MAX).cmp(&b.size.unwrap_or(u64::MAX)).then_with(|| a.id.cmp(&b.id)));
    out.into_iter().fold(first.into_iter().collect::<Vec<_>>(), |mut v, x| {
        v.push(x);
        v
    })
}

/// Whether every file of a download has a fingerprint from Hugging Face's own list: the SHA-256 of a
/// large file, the git blob id of a small one. Only then can a download of it be checked.
fn checkable(take: &[RepoFile]) -> bool {
    !take.is_empty() && take.iter().all(|f| f.from_hf && !f.masked && (f.sha256.is_some() || f.git_oid.is_some()))
}

/// The sum, or `None` when a size isn't known (0: Pirate Face's answer carries none).
fn known_size(sizes: impl Iterator<Item = u64>) -> Option<u64> {
    let v: Vec<u64> = sizes.collect();
    (!v.is_empty() && !v.contains(&0)).then(|| v.iter().sum())
}

/// The one version of a Safetensors or MLX repository: its weights, with the small files an engine
/// needs beside them. Other formats of the same weights, and copies in folders, aren't counted.
fn folder_version(files: &[RepoFile]) -> Option<Version> {
    let top = |f: &&RepoFile| !f.path.contains('/');
    let weights: Vec<&RepoFile> = files.iter().filter(top).filter(|f| f.path.ends_with(".safetensors")).collect();
    // Mistral's repositories hold the same weights twice; the model's own parts are the ones used.
    let own: Vec<&RepoFile> = weights.iter().copied().filter(|f| !f.path.starts_with("consolidated")).collect();
    let weights = if own.is_empty() { weights } else { own };
    if weights.is_empty() || weights.iter().any(|f| f.sha256.is_none() && !f.masked) {
        return None;
    }
    const OTHER: [&str; 12] = [".safetensors", ".bin", ".pt", ".pth", ".h5", ".msgpack", ".onnx", ".gguf", ".ot", ".tflite", ".png", ".jpg"];
    let small: Vec<&RepoFile> = files.iter().filter(top).filter(|f| !f.path.starts_with('.') && !OTHER.iter().any(|x| f.path.ends_with(x))).collect();
    let size = known_size(weights.iter().map(|f| f.size)).map(|w| w + small.iter().map(|f| f.size).sum::<u64>());
    let mut list: Vec<(String, String)> = weights.iter().map(|f| (f.path.clone(), f.sha256.clone().unwrap_or_default())).collect();
    list.sort();
    let mut take: Vec<RepoFile> = weights.iter().map(|f| (*f).clone()).collect();
    take.sort_by(|a, b| a.path.cmp(&b.path));
    take.extend(small.into_iter().cloned());
    let checkable = checkable(&take);
    Some(Version { id: "all".into(), label: "All files".into(), size, parts: list.len() as u32, on_pf: None, seeders: None, swarm: None, here: false, checkable, format: None, files: list, take, quant: None })
}

/// The format and the versions of `repo` with `files`. GGUF when it has a GGUF model.
pub fn versions_of(repo: &str, files: &[RepoFile]) -> (Option<Format>, Vec<Version>) {
    let (format, mut versions) = format_and_versions(repo, files);
    versions.iter_mut().for_each(|v| v.format = format);
    (format, versions)
}

fn format_and_versions(repo: &str, files: &[RepoFile]) -> (Option<Format>, Vec<Version>) {
    let mut v = gguf_versions(files);
    if !v.is_empty() {
        v.truncate(MAX_VERSIONS);
        return (Some(Format::Gguf), v);
    }
    match folder_version(files) {
        // Hugging Face's list doesn't say MLX; those repositories' names do.
        Some(v) => (Some(if repo.to_ascii_lowercase().contains("mlx") { Format::Mlx } else { Format::Safetensors }), vec![v]),
        None => (None, Vec::new()),
    }
}

// ── Pirate Face's answer for one model ──

/// One torrent Pirate Face lists for a repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PfVersion {
    pub quant: String,
    /// Path and SHA-256 of each file.
    pub files: Vec<(String, String)>,
    /// How many files the torrent holds, also ones whose path isn't a plain one.
    pub count: usize,
}

/// Pirate Face's answer for one repository (and, when asked, one version).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PfModel {
    pub seeders: Option<u32>,
    pub terms: Option<String>,
    /// The version the seeders and the link are about.
    pub quant: Option<String>,
    pub versions: Vec<PfVersion>,
    infohash: Option<String>,
    magnet: Option<String>,
}

fn quant_id(v: Option<&Value>) -> Option<String> {
    v.and_then(Value::as_str).filter(|q| (8..=64).contains(&q.len()) && q.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))).map(str::to_string)
}

/// The torrent answer for `repo`. `None` when it isn't one (or names another repository).
pub fn parse_pf_model(body: &[u8], repo: &str) -> Option<PfModel> {
    let v: Value = serde_json::from_slice(body).ok()?;
    let o = v.as_object()?;
    if !o.get("repoId").and_then(Value::as_str).is_some_and(|r| r.eq_ignore_ascii_case(repo)) {
        return None;
    }
    let files = |v: Option<&Value>| -> Vec<(String, String)> {
        let item = |f: &Value| Some((f.get("path")?.as_str().filter(|p| rel_path_ok(p))?.to_string(), f.get("sha256")?.as_str().filter(|h| is_sha256_hex(h))?.to_string()));
        v.and_then(Value::as_array).map(|a| a.iter().take(1024).filter_map(item).collect()).unwrap_or_default()
    };
    let count = |v: Option<&Value>| v.and_then(Value::as_array).map_or(0, Vec::len);
    let quant = quant_id(o.get("quant"));
    let mut versions: Vec<PfVersion> = o
        .get("quants")
        .and_then(Value::as_array)
        .map(|a| a.iter().take(MAX_VERSIONS).filter_map(|q| Some(PfVersion { quant: quant_id(q.get("quant"))?, files: files(q.get("files")), count: count(q.get("files")) })).collect())
        .unwrap_or_default();
    if let Some(q) = quant.as_ref().filter(|q| !versions.iter().any(|v| v.quant == **q)) {
        versions.push(PfVersion { quant: q.clone(), files: files(o.get("files")), count: count(o.get("files")) });
    }
    versions.retain(|v| !v.files.is_empty());
    let magnet = o.get("magnet").and_then(Value::as_str).map(str::to_string);
    let terms = o.get("terms").filter(|t| t.is_object() && magnet.is_none()).map(pirateface::terms_words);
    Some(PfModel { seeders: pirateface::count(o.get("seeders")), terms, quant, versions, infohash: o.get("infohash").and_then(Value::as_str).map(str::to_ascii_lowercase), magnet })
}

/// Mark which of `versions` Pirate Face has: the torrent holding every one of the version's files,
/// with the same fingerprints. An older or changed copy is not this version.
fn mark_versions(versions: &mut [Version], pf: &PfModel) {
    for v in versions.iter_mut() {
        let has = |t: &&PfVersion| !v.files.is_empty() && v.files.iter().all(|(_, sha)| !sha.is_empty() && t.files.iter().any(|(_, s)| s == sha));
        // The one the answer is about first: its seeders are known.
        let found = pf.versions.iter().filter(has).max_by_key(|t| pf.quant.as_deref() == Some(t.quant.as_str()));
        v.on_pf = Some(found.is_some());
        v.quant = found.map(|t| t.quant.clone());
        v.seeders = found.filter(|t| pf.quant.as_deref() == Some(t.quant.as_str())).and(pf.seeders);
        // The tool asks Pirate Face for the repository only, so it joins the torrent that answer is
        // about: another version isn't in it. Behind a licence it gets no torrent at all.
        v.swarm = match found {
            Some(_) if pf.terms.is_some() => None,
            Some(t) => Some(pf.quant.as_deref() == Some(t.quant.as_str()) && !(PF_TOOL_SKIPS_ONE_FILE_TORRENTS && t.count == 1)),
            None => None,
        };
    }
}

// ── Magnet links ──

/// The longest link accepted (a real one is about 450 characters).
pub const MAGNET_MAX: usize = 4096;
/// The most trackers, and the most web addresses, in one link.
const MAGNET_HOSTS_MAX: usize = 16;

/// A magnet link that passed [`check_magnet`]: the only kind the app opens or copies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Magnet {
    link: String,
    btih: Option<String>,
}

impl Magnet {
    pub fn as_str(&self) -> &str {
        &self.link
    }
}

/// `s` with its `%xx` decoded, when that is all valid.
fn percent_decoded(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hex = s.get(i + 1..i + 3).filter(|h| h.bytes().all(|c| c.is_ascii_hexdigit()))?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok().filter(|s| !s.chars().any(char::is_control))
}

/// Whether `addr` is an address on Pirate Face's own host (or a name under it) with one of `schemes`.
fn on_pirate_face(addr: &str, schemes: &[&str]) -> bool {
    // Plain characters only, so nothing (a backslash, an `@`) can read as another host elsewhere.
    if !addr.bytes().all(|b| b.is_ascii_alphanumeric() || b":/._-".contains(&b)) {
        return false;
    }
    let Ok(u) = reqwest::Url::parse(addr) else { return false };
    let host = u.host_str().unwrap_or("").to_ascii_lowercase();
    schemes.contains(&u.scheme()) && u.username().is_empty() && u.password().is_none() && (host == pirateface::HOST || host.ends_with(&format!(".{}", pirateface::HOST)))
}

/// A magnet link from Pirate Face, checked strictly before it is handed to another program:
/// `magnet:?`, at most [`MAGNET_MAX`] plain characters, only the parameters `xt`, `dn`, `tr` and `ws`,
/// one fingerprint of each kind at most (`urn:btih:` + 40 hex, `urn:btmh:1220` + 64 hex) and at least
/// one, trackers and web addresses on pirateface.co only. `None` for anything else.
pub fn check_magnet(link: &str) -> Option<Magnet> {
    let rest = link.strip_prefix("magnet:?").filter(|r| !r.is_empty())?;
    if link.len() > MAGNET_MAX || !link.bytes().all(|b| b.is_ascii_alphanumeric() || b":?&=%.-_~+/".contains(&b)) {
        return None;
    }
    let hex = |s: &str, n: usize| s.len() == n && s.bytes().all(|b| b.is_ascii_hexdigit());
    let (mut btih, mut btmh, mut dn, mut tr, mut ws) = (None, None, 0usize, 0usize, 0usize);
    for part in rest.split('&') {
        let (key, raw) = part.split_once('=')?;
        let value = percent_decoded(raw)?;
        match key {
            "xt" => {
                if let Some(h) = value.strip_prefix("urn:btih:").filter(|h| hex(h, 40) && btih.is_none()) {
                    btih = Some(h.to_ascii_lowercase());
                } else if let Some(h) = value.strip_prefix("urn:btmh:1220").filter(|h| hex(h, 64) && btmh.is_none()) {
                    btmh = Some(h.to_ascii_lowercase());
                } else {
                    return None;
                }
            }
            "dn" if dn == 0 && value.chars().count() <= 255 => dn += 1,
            "tr" if tr < MAGNET_HOSTS_MAX && on_pirate_face(&value, &["udp", "http", "https"]) => tr += 1,
            "ws" if ws < MAGNET_HOSTS_MAX && on_pirate_face(&value, &["https"]) => ws += 1,
            _ => return None,
        }
    }
    (btih.is_some() || btmh.is_some()).then(|| Magnet { link: link.to_string(), btih })
}

// ── Checking a downloaded file ──

/// What checking the chosen file found (`discover_choose_file`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FileState {
    /// Every file matches the fingerprint Hugging Face publishes.
    Done,
    /// Not the published file: refused.
    Mismatch,
    /// Smaller than the published file: refused.
    Incomplete,
    /// Nothing to compare with, or the file couldn't be read.
    Failed,
    /// Hugging Face couldn't be asked just now (no connection, a timeout, 408, 429, 5xx, an answer
    /// that couldn't be read): nothing is known either way, so a download is kept, unchecked, to be
    /// checked again (`check_download` only; 18 Dec 2026).
    Unanswered,
    /// The person stopped it (or chose no file).
    Cancelled,
    PrivateDeployment,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FileCheck {
    pub state: FileState,
    /// What to tell the person; "" for `Done` and `Cancelled`.
    pub why: String,
}

impl FileCheck {
    pub fn new(state: FileState, why: &str) -> Self {
        Self { state, why: why.into() }
    }
}

/// Files that passed the check, kept in memory until the app quits, and only while none of them has
/// changed ([`Discover::verified`]).
#[derive(Debug, Clone)]
pub struct Verified {
    /// The weights.
    pub files: Vec<(PathBuf, FileKey)>,
    /// The SHA-256 (64 hex) of each, in the same order.
    pub sha256: Vec<String>,
    /// The small files checked with them (a folder model's settings and tokenizer).
    pub others: Vec<(PathBuf, FileKey)>,
}

/// The largest file without a published SHA-256 that is read whole for its git blob id (Hugging Face
/// keeps larger files in LFS, with a SHA-256; its git files are at most about 10 MB).
const GIT_FILE_MAX: u64 = 64 * 1024 * 1024;

/// The git blob id of a file of at most [`GIT_FILE_MAX`] bytes; `None` when it is larger or can't be
/// read.
fn git_id_of(path: &std::path::Path) -> Option<String> {
    use std::io::Read;
    let mut b = Vec::new();
    std::fs::File::open(path).ok()?.take(GIT_FILE_MAX + 1).read_to_end(&mut b).ok()?;
    (b.len() as u64 <= GIT_FILE_MAX).then(|| weights_check::git_blob_id(&b))
}

const REFUSED: &str = "Nothing was moved or deleted.";
/// Hugging Face answers a model behind a licence with 401 to an app without an account.
const GATED_CHECK: &str = "Hugging Face shows this model's fingerprints only to accounts that accepted its licence. OpenHydra doesn't use your Hugging Face account, so it can't check the file.";

// ── The runner the app uses ──

type Key = (String, String);
fn key(repo: &str, second: &str) -> Key {
    (repo.to_ascii_lowercase(), second.to_string())
}

/// Something kept with when it was read.
type Kept<K, T> = Mutex<HashMap<K, (Instant, T)>>;

fn kept<K: std::hash::Hash + Eq, T: Clone>(m: &Kept<K, T>, k: &K, for_: Duration) -> Option<T> {
    m.lock().unwrap_or_else(|e| e.into_inner()).get(k).filter(|(at, _)| at.elapsed() < for_).map(|(_, v)| v.clone())
}

fn keep<K: std::hash::Hash + Eq, T>(m: &Kept<K, T>, k: K, v: T, for_: Duration) {
    let mut m = m.lock().unwrap_or_else(|e| e.into_inner());
    if m.len() >= KEEP_MAX {
        m.retain(|_, (at, _)| at.elapsed() < for_);
        if m.len() >= KEEP_MAX {
            m.clear();
        }
    }
    m.insert(k, (Instant::now(), v));
}


/// Searches, looks up and checks, for the app. Everything it learns stays in memory.
pub struct Discover {
    hf: Arc<Transport>,
    pf: Arc<PfTransport>,
    public_now: Box<pirateface::PublicNow>,
    /// Hugging Face's file lists, as it gave them.
    files: Kept<String, Vec<RepoFile>>,
    /// What Hugging Face said each model is, in a search or when it was opened.
    kinds: Kept<String, Kind>,
    /// The popular list ([`Discover::popular`]), as it was last read.
    popular: Kept<(), Vec<HfRow>>,
    torrents: Kept<Key, PfModel>,
    /// The versions the dialog last showed, by repository: what a later command's version names.
    shown: Kept<String, Vec<Version>>,
    verified: Mutex<HashMap<Key, Verified>>,
    running: Mutex<HashMap<Key, Arc<AtomicBool>>>,
    /// The Hugging Face cache folder looked in for files that are here already; none: not looked.
    hub: Option<PathBuf>,
}

/// A file check or an import under way for one version; ends when dropped.
pub struct Running<'a> {
    owner: &'a Discover,
    key: Key,
    pub cancel: Arc<AtomicBool>,
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.owner.running.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.key);
    }
}

impl Discover {
    /// Asking Hugging Face through `hf` and Pirate Face through `pf`; `public_now` reads the
    /// public-network setting, immediately before every request.
    pub fn new(hf: Arc<Transport>, pf: Arc<PfTransport>, public_now: Box<pirateface::PublicNow>) -> Self {
        Self {
            hf,
            pf,
            public_now,
            files: Mutex::default(),
            kinds: Mutex::default(),
            popular: Mutex::default(),
            torrents: Mutex::default(),
            shown: Mutex::default(),
            verified: Mutex::default(),
            running: Mutex::default(),
            hub: None,
        }
    }

    fn outcome(r: Result<(u16, Vec<u8>), NetError>, cap: usize) -> Result<Vec<u8>, Answer> {
        match r {
            Ok((200, body)) if body.len() <= cap => Ok(body),
            Ok((200, _)) | Err(NetError::TooLarge) => Err(Answer::BadAnswer),
            Ok((401 | 403 | 404, _)) => Err(Answer::NotListed),
            Ok((429, _)) => Err(Answer::Busy),
            _ => Err(Answer::Unreachable),
        }
    }

    fn ask_hf(&self, req: Option<Request>) -> Result<Vec<u8>, Answer> {
        let req = req.ok_or(Answer::BadAnswer)?;
        if !(self.public_now)() {
            return Err(Answer::PrivateDeployment);
        }
        Self::outcome((self.hf)(&req), req.cap)
    }

    fn ask_pf(&self, req: Option<PfRequest>) -> Result<Vec<u8>, Answer> {
        let req = req.ok_or(Answer::BadAnswer)?;
        if !(self.public_now)() {
            return Err(Answer::PrivateDeployment);
        }
        match (self.pf)(&req) {
            // Only "not found" means not listed there.
            Ok((401 | 403, _)) => Err(Answer::Unreachable),
            r => Self::outcome(r, req.cap),
        }
    }

    /// Search Hugging Face. One request; none without words.
    pub fn search_hf(&self, query: &str) -> HfFound {
        let words = query_words(query);
        if words.is_empty() {
            return HfFound { state: Answer::Ok, rows: Vec::new() };
        }
        match self.ask_hf(hf_search_request(&words)).and_then(|b| parse_hf_search(&b).ok_or(Answer::BadAnswer)) {
            Ok(rows) => {
                for r in &rows {
                    keep(&self.kinds, r.repo.to_ascii_lowercase(), Kind { pipeline: r.pipeline.clone(), decision: r.decision }, FILES_KEEP);
                }
                HfFound { state: Answer::Ok, rows }
            }
            Err(state) => HfFound { state, rows: Vec::new() },
        }
    }

    /// The most downloaded GGUF models on Hugging Face that the app's engines can run, for Discover
    /// before anything is typed: one request, kept for an hour, so opening the tab again asks
    /// nothing. Only Hugging Face is asked. A failed answer isn't kept: the next opening asks again.
    pub fn popular(&self) -> HfFound {
        if let Some(rows) = kept(&self.popular, &(), POPULAR_KEEP) {
            // Kept from before a switch to a private deployment: nothing is shown either way.
            return if (self.public_now)() { HfFound { state: Answer::Ok, rows } } else { HfFound { state: Answer::PrivateDeployment, rows: Vec::new() } };
        }
        match self.ask_hf(Some(hf_popular_request())).and_then(|b| parse_hf_popular(&b).ok_or(Answer::BadAnswer)) {
            Ok(rows) => {
                for r in &rows {
                    keep(&self.kinds, r.repo.to_ascii_lowercase(), Kind { pipeline: r.pipeline.clone(), decision: r.decision }, FILES_KEEP);
                }
                keep(&self.popular, (), rows.clone(), POPULAR_KEEP);
                HfFound { state: Answer::Ok, rows }
            }
            Err(state) => HfFound { state, rows: Vec::new() },
        }
    }

    /// Search Pirate Face. One request; none without words.
    pub fn search_pf(&self, query: &str) -> PfFound {
        // Names there are "org/model": a slash only separates words.
        let words: Vec<String> = query_words(query).iter().flat_map(|w| w.split('/')).filter(|w| !w.is_empty()).map(str::to_string).collect();
        if words.is_empty() {
            return PfFound { state: Answer::Ok, rows: Vec::new() };
        }
        match self.ask_pf(pirateface::search_request(&words)).and_then(|b| parse_pf_search(&b).ok_or(Answer::BadAnswer)) {
            Ok(rows) => PfFound { state: Answer::Ok, rows },
            Err(state) => PfFound { state, rows: Vec::new() },
        }
    }

    fn file_list(&self, repo: &str) -> Result<Vec<RepoFile>, Answer> {
        let k = repo.to_ascii_lowercase();
        if let Some(l) = kept(&self.files, &k, FILES_KEEP) {
            // Kept from before a switch to a private deployment: nothing is sent either way.
            return if (self.public_now)() { Ok(l) } else { Err(Answer::PrivateDeployment) };
        }
        let files = self.ask_hf(hf_files_request(repo)).and_then(|b| parse_hf_files(&b).ok_or(Answer::BadAnswer))?;
        keep(&self.files, k, files.clone(), FILES_KEEP);
        Ok(files)
    }

    /// What Hugging Face says `repo` is: from a search of this run, else asked (one request; kept).
    /// `None` when it couldn't be asked or gave no usable answer.
    fn kind(&self, repo: &str) -> Option<Kind> {
        let k = repo.to_ascii_lowercase();
        if let Some(kind) = kept(&self.kinds, &k, FILES_KEEP) {
            return (self.public_now)().then_some(kind);
        }
        let kind = self.ask_hf(hf_model_request(repo)).ok().and_then(|b| parse_hf_model(&b, repo))?;
        keep(&self.kinds, k, kind.clone(), FILES_KEEP);
        Some(kind)
    }

    /// A repository's versions and sizes, from Hugging Face (at most one request; kept).
    pub fn files(&self, repo: &str) -> Files {
        match self.file_list(repo) {
            Ok(files) => {
                let (format, versions) = versions_of(repo, &files);
                Files { repo: repo.into(), state: Answer::Ok, format, versions }
            }
            Err(state) => Files { repo: repo.into(), state, format: None, versions: Vec::new() },
        }
    }

    /// Pirate Face's answer for `repo`, or for its version `quant` (at most one request; kept for
    /// two minutes).
    fn torrent(&self, repo: &str, quant: Option<&str>) -> Result<PfModel, Answer> {
        let k = key(repo, quant.unwrap_or(""));
        if let Some(t) = kept(&self.torrents, &k, TORRENT_KEEP) {
            return if (self.public_now)() { Ok(t) } else { Err(Answer::PrivateDeployment) };
        }
        let req = match quant {
            Some(q) => pirateface::torrent_version_request(repo, q),
            None => pirateface::torrent_request(repo),
        };
        let t = self.ask_pf(req).and_then(|b| parse_pf_model(&b, repo).ok_or(Answer::BadAnswer))?;
        if let Some(q) = &t.quant {
            keep(&self.torrents, key(repo, q), t.clone(), TORRENT_KEEP);
        }
        keep(&self.torrents, k, t.clone(), TORRENT_KEEP);
        Ok(t)
    }

    /// "Check" on one row: is this model on Pirate Face? One request.
    pub fn check(&self, repo: &str) -> Listed {
        match self.torrent(repo, None) {
            Ok(t) => Listed { state: Answer::Ok, seeders: t.seeders },
            Err(state) => Listed { state, seeders: None },
        }
    }

    /// The dialog: the versions (Hugging Face's file list when `hf`), what Hugging Face says the model
    /// is (when it lists it and no search of this run said so already: one request), and which of the
    /// versions Pirate Face has (one lookup, when `pf`). Without Hugging Face's list, the versions
    /// Pirate Face lists. With `pf` off nothing is asked of Pirate Face.
    pub fn model(&self, repo: &str, hf: bool, pf: bool) -> Model {
        let list = if hf { self.file_list(repo) } else { Err(Answer::Off) };
        let kind = if list.is_ok() { self.kind(repo) } else { None };
        let torrent = if pf { self.torrent(repo, None) } else { Err(Answer::Off) };
        let hf_state = list.as_ref().err().copied().unwrap_or(Answer::Ok);
        let pf_state = torrent.as_ref().err().copied().unwrap_or(Answer::Ok);
        let pf_file = |path: &str| torrent.as_ref().ok().and_then(|t| t.versions.iter().flat_map(|v| v.files.iter()).find(|(p, _)| p == path).map(|(_, h)| h.clone()));
        let gated = list.as_ref().is_ok_and(|l| l.iter().any(|f| f.masked));
        let vision = list.as_ref().is_ok_and(|l| l.iter().any(|f| f.path.ends_with(".gguf") && base_name(&f.path).to_ascii_lowercase().contains("mmproj")));
        let (format, mut versions) = match (&list, &torrent) {
            // Behind a licence on Hugging Face: its paths and sizes, and Pirate Face's fingerprints
            // where it has the file (never taken for Hugging Face's own).
            (Ok(l), _) if gated => {
                let filled: Vec<RepoFile> = l.iter().map(|f| match pf_file(&f.path).filter(|_| f.masked) {
                    Some(h) => RepoFile { sha256: Some(h), masked: false, from_hf: false, ..f.clone() },
                    None => f.clone(),
                }).collect();
                versions_of(repo, &filled)
            }
            (Ok(l), _) => versions_of(repo, l),
            (Err(_), Ok(t)) => {
                let all: Vec<RepoFile> = t.versions.iter().flat_map(|v| v.files.iter()).map(|(p, h)| RepoFile { path: p.clone(), size: 0, sha256: Some(h.clone()), ..RepoFile::default() }).collect();
                versions_of(repo, &all)
            }
            _ => (None, Vec::new()),
        };
        match &torrent {
            Ok(t) => mark_versions(&mut versions, t),
            Err(Answer::NotListed) => versions.iter_mut().for_each(|v| v.on_pf = Some(false)),
            Err(_) => {}
        }
        for v in &mut versions {
            // A check is about the files it read: a version whose fingerprints are others now (the
            // publisher changed it) isn't the one that was checked.
            let mut sums: Vec<&String> = v.files.iter().map(|f| &f.1).collect();
            sums.sort();
            let same = |ver: &Verified| {
                let mut had: Vec<&String> = ver.sha256.iter().collect();
                had.sort();
                had == sums
            };
            {
                let mut kept = self.verified.lock().unwrap_or_else(|e| e.into_inner());
                if kept.get(&key(repo, &v.id)).is_some_and(|ver| !same(ver)) {
                    kept.remove(&key(repo, &v.id));
                }
            }
            if self.verified(repo, &v.id).is_none() {
                if let Some(f) = self.checked_before(repo, v) {
                    self.verified.lock().unwrap_or_else(|e| e.into_inner()).insert(key(repo, &v.id), f);
                }
            }
            v.here = self.verified(repo, &v.id).is_some();
        }
        keep(&self.shown, repo.to_ascii_lowercase(), versions.clone(), FILES_KEEP);
        let kind_known = kind.is_some();
        let Kind { pipeline, decision } = kind.unwrap_or_default();
        Model { repo: repo.into(), hf: hf_state, pf: pf_state, format, versions, terms: torrent.ok().and_then(|t| t.terms), gated, vision, pipeline, decision, kind_known }
    }

    /// Also look in the Hugging Face cache `hub` for versions that are on this computer already.
    pub fn with_cache(mut self, hub: PathBuf) -> Self {
        self.hub = Some(hub);
        self
    }

    /// The files of `v` in the Hugging Face cache, when this app checked each weights file before and
    /// none has changed since (the fingerprints it keeps), and each small file beside them is the one
    /// Hugging Face lists (its git blob id, read now: they are small). Only with Hugging Face's own
    /// list: a fingerprint kept by the app records a reading, and another source's list is its word.
    fn checked_before(&self, repo: &str, v: &Version) -> Option<Verified> {
        if !v.checkable {
            return None;
        }
        let dir = self.hub.as_ref().filter(|_| repo_ok(repo))?.join(format!("models--{}", repo.replace('/', "--")));
        let commit = std::fs::read_to_string(dir.join("refs").join("main")).ok().map(|c| c.trim().to_string()).filter(|c| weights::is_hex(c, 40))?;
        let snap = dir.join("snapshots").join(&commit);
        let hashes = weights::default_cache()?;
        let one = |(path, sha): &(String, String)| {
            let file = snap.join(Some(path).filter(|p| rel_path_ok(p))?);
            let key = weights::file_key(&file).ok()?;
            (hashes.get(&key)? == *sha).then(|| ((file, key), sha.clone()))
        };
        let (files, sha256) = v.files.iter().map(one).collect::<Option<Vec<_>>>().filter(|f| !f.is_empty())?.into_iter().unzip();
        let small = |f: &RepoFile| {
            let file = snap.join(Some(&f.path).filter(|p| rel_path_ok(p))?);
            let key = weights::file_key(&file).ok().filter(|k| k.size == f.size)?;
            (git_id_of(&file)? == *f.git_oid.as_ref()?).then_some((file, key))
        };
        let others = v.take.iter().filter(|f| !v.files.iter().any(|w| w.0 == f.path)).map(small).collect::<Option<Vec<_>>>()?;
        Some(Verified { files, sha256, others })
    }

    /// The version `id` of `repo` as the dialog last showed it.
    pub fn version(&self, repo: &str, id: &str) -> Option<Version> {
        self.shown.lock().unwrap_or_else(|e| e.into_inner()).get(&repo.to_ascii_lowercase()).and_then(|(_, v)| v.iter().find(|v| v.id == id).cloned())
    }

    /// What a download of the version `id` of `repo`, as the dialog last showed it, fetches.
    pub fn plan(&self, repo: &str, id: &str) -> Option<Plan> {
        let v = self.version(repo, id)?;
        let ok = repo_ok(repo) && !v.take.is_empty() && v.take.iter().all(|f| rel_path_ok(&f.path));
        ok.then(|| Plan { repo: repo.into(), weights: v.files.iter().map(|f| f.0.clone()).collect(), files: v.take, swarm: v.swarm, checkable: v.checkable })
    }

    /// The magnet link of a version the dialog showed, read from Pirate Face (at most one request)
    /// and checked.
    pub fn magnet(&self, repo: &str, id: &str) -> MagnetAnswer {
        let Some(v) = self.version(repo, id) else { return MagnetAnswer::Failed(Answer::BadAnswer) };
        let Some(quant) = v.quant.as_deref() else { return MagnetAnswer::NotListed };
        let t = match self.torrent(repo, Some(quant)) {
            Ok(t) => t,
            Err(Answer::NotListed) => return MagnetAnswer::NotListed,
            Err(a) => return MagnetAnswer::Failed(a),
        };
        if let Some(terms) = t.terms {
            return MagnetAnswer::Terms(terms);
        }
        // The answer must be about this version, with this version's files.
        let same = t.quant.as_deref() == Some(quant)
            && t.versions.iter().any(|x| x.quant == quant && v.files.iter().all(|(_, sha)| x.files.iter().any(|(_, s)| s == sha)));
        match t.magnet.as_deref().and_then(check_magnet) {
            // And its link the torrent it names.
            Some(m) if same && (m.btih.is_none() || t.infohash.is_none() || m.btih == t.infohash) => MagnetAnswer::Ok(m),
            _ => MagnetAnswer::Refused,
        }
    }

    /// Start a file check or an import for a version; `None` while one runs for it.
    pub fn begin(&self, repo: &str, id: &str) -> Option<Running<'_>> {
        let k = key(repo, id);
        let mut r = self.running.lock().unwrap_or_else(|e| e.into_inner());
        if r.contains_key(&k) {
            return None;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        r.insert(k.clone(), Arc::clone(&cancel));
        Some(Running { owner: self, key: k, cancel })
    }

    /// Stop what runs for a version. Whether anything did.
    pub fn cancel(&self, repo: &str, id: &str) -> bool {
        match self.running.lock().unwrap_or_else(|e| e.into_inner()).get(&key(repo, id)) {
            Some(c) => {
                c.store(true, std::sync::atomic::Ordering::SeqCst);
                true
            }
            None => false,
        }
    }

    /// Check the files the person chose against what Hugging Face publishes for this version: one
    /// request, then the app's own reading of every file. Only files whose SHA-256 is the published
    /// one are kept ([`Discover::verified`]). Reads the files; moves and deletes nothing.
    pub fn check_files(&self, repo: &str, id: &str, chosen: &[PathBuf], progress: &mut dyn FnMut(u64, u64), cancel: &AtomicBool) -> FileCheck {
        self.verified.lock().unwrap_or_else(|e| e.into_inner()).remove(&key(repo, id));
        let fail = |why: &str| FileCheck::new(FileState::Failed, why);
        let Some(v) = self.version(repo, id) else { return fail("Open this model again, then choose the file.") };
        if !(self.public_now)() {
            return FileCheck::new(FileState::PrivateDeployment, "Nothing is checked with Hugging Face in a private deployment.");
        }
        if chosen.len() != v.files.len() {
            return fail(&match v.files.len() {
                1 => "Choose one file.".to_string(),
                n => format!("This version is {n} files. Choose all of them together."),
            });
        }
        let paths: Vec<String> = v.files.iter().map(|f| f.0.clone()).collect();
        let source = Source { api: Api::HfPathsInfo, host: HF_HOST.into(), name: repo.into(), revision: "main".into(), guessed: false };
        let set = match weights_check::lookup(&source, &paths, &*self.hf) {
            Lookup::Published { set } => set,
            Lookup::NotListed => return fail("Hugging Face doesn't list this model, so the file can't be checked."),
            Lookup::NotPublic => return fail(GATED_CHECK),
            Lookup::Unreachable => return fail("Couldn't reach Hugging Face to check the file. Try again."),
            Lookup::BadAnswer => return fail("Hugging Face sent an answer this app couldn't read. Try again later."),
        };
        let mut published: Vec<(String, u64)> = Vec::new();
        for f in &set.files {
            match f.sha256.as_deref().and_then(|s| s.strip_prefix("sha256:")) {
                Some(h) if f.present => published.push((h.to_string(), f.size)),
                _ => return fail("Hugging Face doesn't publish a fingerprint for this file, so it can't be checked."),
            }
        }
        let mut keys: Vec<FileKey> = Vec::new();
        for p in chosen {
            match weights::file_key(p) {
                Ok(k) if std::fs::metadata(p).is_ok_and(|m| m.is_file()) => keys.push(k),
                _ => return fail("That file couldn't be read."),
            }
        }
        // Sizes first: a wrong one needs no reading.
        let total: u64 = keys.iter().map(|k| k.size).sum();
        let mut want: Vec<u64> = published.iter().map(|p| p.1).collect();
        let mut have: Vec<u64> = keys.iter().map(|k| k.size).collect();
        want.sort_unstable();
        have.sort_unstable();
        if want != have {
            return if total < want.iter().sum() {
                FileCheck::new(FileState::Incomplete, &format!("This file is smaller than the one Hugging Face publishes, so it wasn't accepted. It may still be downloading. {REFUSED}"))
            } else {
                FileCheck::new(FileState::Mismatch, &format!("This isn't the file Hugging Face publishes: its size is different, so it wasn't accepted. {REFUSED}"))
            };
        }
        let mut sums: Vec<String> = Vec::new();
        let mut before = 0u64;
        for (p, k) in chosen.iter().zip(&keys) {
            match weights::hash_file(p, cancel, &mut |done, _| progress(before + done, total)) {
                Ok(h) => sums.push(h),
                Err(HashError::Cancelled) => return FileCheck::new(FileState::Cancelled, ""),
                Err(HashError::Changed) => return fail("The file changed while it was being read. It may still be downloading: try again when it has finished."),
                Err(HashError::Io(_)) => return fail("That file couldn't be read."),
            }
            before += k.size;
        }
        // Each published file once, whatever the chosen files are called.
        let (mut a, mut b) = (sums.clone(), published.iter().map(|p| p.0.clone()).collect::<Vec<_>>());
        a.sort_unstable();
        b.sort_unstable();
        if a != b {
            return FileCheck::new(
                FileState::Mismatch,
                &format!("This isn't the file Hugging Face publishes: its fingerprint is different, so it wasn't accepted. It may be damaged, changed or still downloading. {REFUSED}"),
            );
        }
        // Kept with the app's other fingerprints: a copy of this file in LM Studio is then recognised,
        // and it isn't read again for "matches the published file".
        if let Some(kept) = weights::default_cache() {
            keys.iter().zip(&sums).for_each(|(k, s)| kept.put(k, s));
        }
        let v = Verified { files: chosen.iter().cloned().zip(keys).collect(), sha256: sums, others: Vec::new() };
        self.verified.lock().unwrap_or_else(|e| e.into_inner()).insert(key(repo, id), v);
        FileCheck::new(FileState::Done, "")
    }

    /// The files that passed [`Discover::check_files`] or [`Discover::check_download`] for a version,
    /// when none of them has changed since. One that has is forgotten.
    pub fn verified(&self, repo: &str, id: &str) -> Option<Verified> {
        let mut all = self.verified.lock().unwrap_or_else(|e| e.into_inner());
        let v = all.get(&key(repo, id)).cloned()?;
        if v.files.iter().chain(&v.others).all(|(p, k)| weights::file_key(p).is_ok_and(|now| now == *k)) {
            return Some(v);
        }
        all.remove(&key(repo, id));
        None
    }

    /// Check a download of `plan` in the Hugging Face cache: every file of it in `snapshot`, the
    /// folder of the commit `commit`, against what Hugging Face publishes for that very commit, asked
    /// now through the app's own requests (never the download tool's): the SHA-256 of a large file,
    /// the git blob id of a small one. Only when every file is the published one is the version
    /// checked ([`Discover::verified`]: its weights, and the small files beside them). Reads; moves
    /// and deletes nothing.
    pub fn check_download(&self, plan: &Plan, id: &str, snapshot: &std::path::Path, commit: &str, progress: &mut dyn FnMut(u64, u64), cancel: &AtomicBool) -> FileCheck {
        self.verified.lock().unwrap_or_else(|e| e.into_inner()).remove(&key(&plan.repo, id));
        let fail = |why: &str| FileCheck::new(FileState::Failed, why);
        if !(self.public_now)() {
            return FileCheck::new(FileState::PrivateDeployment, "Nothing is checked with Hugging Face in a private deployment.");
        }
        if !plan.checkable || plan.files.iter().any(|f| !rel_path_ok(&f.path)) {
            return fail("Hugging Face doesn't publish a fingerprint for every file of this version, so it can't be checked.");
        }
        if !weights::is_hex(commit, 40) {
            return fail("The download didn't say which version of the model it is.");
        }
        let source = Source { api: Api::HfPathsInfo, host: HF_HOST.into(), name: plan.repo.clone(), revision: commit.into(), guessed: false };
        let mut published = Vec::new();
        for part in plan.files.chunks(weights_check::MAX_DIR_FILES) {
            let paths: Vec<String> = part.iter().map(|f| f.path.clone()).collect();
            match weights_check::lookup(&source, &paths, &*self.hf) {
                Lookup::Published { set } => published.extend(set.files),
                Lookup::NotListed => return fail("Hugging Face doesn't know the version of the model that arrived, so it can't be checked."),
                Lookup::NotPublic => return fail(GATED_CHECK),
                Lookup::Unreachable => return FileCheck::new(FileState::Unanswered, "Hugging Face couldn't be reached to check the files."),
                Lookup::BadAnswer => return FileCheck::new(FileState::Unanswered, "Hugging Face sent an answer this app couldn't read."),
            }
        }
        let total: u64 = plan.files.iter().map(|f| f.size).sum();
        let (mut before, mut weights_out, mut others) = (0u64, Vec::new(), Vec::new());
        for (f, p) in plan.files.iter().zip(&published) {
            let file = snapshot.join(&f.path);
            let name = base_name(&f.path);
            if !p.present {
                return fail(&format!("Hugging Face doesn't list {name} in this version of the model, so it can't be checked."));
            }
            let Ok(key) = weights::file_key(&file) else { return FileCheck::new(FileState::Incomplete, &format!("{name} didn't arrive.")) };
            if key.size != p.size {
                return if key.size < p.size {
                    FileCheck::new(FileState::Incomplete, &format!("{name} is smaller than the one Hugging Face publishes."))
                } else {
                    FileCheck::new(FileState::Mismatch, &format!("{name} isn't the file Hugging Face publishes: its size is different."))
                };
            }
            let differs = || FileCheck::new(FileState::Mismatch, &format!("{name} isn't the file Hugging Face publishes: its fingerprint is different."));
            match (p.sha256.as_deref().and_then(|h| h.strip_prefix("sha256:")), p.git_oid.as_deref()) {
                (Some(want), _) => match weights::hash_file(&file, cancel, &mut |done, _| progress(before + done, total)) {
                    Ok(h) if h == want => {
                        if plan.weights.contains(&f.path) {
                            weights_out.push((f.path.clone(), (file, key), h));
                        } else {
                            others.push((file, key));
                        }
                    }
                    Ok(_) => return differs(),
                    Err(HashError::Cancelled) => return FileCheck::new(FileState::Cancelled, ""),
                    Err(HashError::Changed) => return fail(&format!("{name} changed while it was being read.")),
                    Err(HashError::Io(_)) => return fail(&format!("{name} couldn't be read.")),
                },
                (None, Some(want)) if !plan.weights.contains(&f.path) => {
                    if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                        return FileCheck::new(FileState::Cancelled, "");
                    }
                    match git_id_of(&file) {
                        Some(h) if h == want => {}
                        Some(_) => return differs(),
                        None => return fail(&format!("{name} couldn't be read.")),
                    }
                    // Unchanged while it was read.
                    if weights::file_key(&file).ok().as_ref() != Some(&key) {
                        return fail(&format!("{name} changed while it was being read."));
                    }
                    others.push((file, key));
                }
                _ => return fail(&format!("Hugging Face doesn't publish a fingerprint for {name}, so it can't be checked.")),
            }
            before += f.size;
            progress(before, total);
        }
        // The weights in the plan's order, as a chosen file's are.
        let mut files = Vec::new();
        let mut sha256 = Vec::new();
        for w in &plan.weights {
            let Some((_, fk, h)) = weights_out.iter().find(|(p, _, _)| p == w) else { return fail("A weights file of this version wasn't checked.") };
            files.push(fk.clone());
            sha256.push(h.clone());
        }
        if let Some(kept) = weights::default_cache() {
            files.iter().zip(&sha256).for_each(|((_, k), s)| kept.put(k, s));
        }
        // Published since the list was read (the commit is newer): the list is read again next time.
        let listed = self.version(&plan.repo, id).map(|v| v.files.iter().map(|f| f.1.clone()).collect::<Vec<_>>());
        if listed.is_some_and(|l| l.iter().any(|h| !sha256.contains(h))) {
            self.files.lock().unwrap_or_else(|e| e.into_inner()).remove(&plan.repo.to_ascii_lowercase());
        }
        self.verified.lock().unwrap_or_else(|e| e.into_inner()).insert(key(&plan.repo, id), Verified { files, sha256, others });
        FileCheck::new(FileState::Done, "")
    }
}

/// The Ollama name of a version, as `ollama pull hf.co/…` would name it: `hf.co/<org>/<repo>:<version>`.
/// Never typed by anyone. `None` when it isn't a valid name.
pub fn ollama_name(repo: &str, id: &str) -> Option<String> {
    let name = format!("hf.co/{repo}:{id}");
    (repo_ok(repo) && id_ok(id) && weights_check::parse_ollama_name(&name).is_some()).then_some(name)
}

/// The source link of a version: Hugging Face's repository, and the version.
pub fn source_link(repo: &str, id: &str) -> Option<String> {
    openhydra_network::source_link::parse(&format!("hf-ollama:{repo}@{id}")).map(|l| l.to_link())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    // Real answers of 16 Dec 2026 (the searches cut to a few models).
    const HF_SEARCH: &str = include_str!("discover_fixtures/hf_search_qwen2.5.json");
    const PF_SEARCH: &str = include_str!("discover_fixtures/pf_search_qwen2.5.txt");
    const TREE_GGUF: &str = include_str!("discover_fixtures/hf_tree_gguf.json");
    const TREE_SPLIT: &str = include_str!("discover_fixtures/hf_tree_gguf_split.json");
    const TREE_ST: &str = include_str!("discover_fixtures/hf_tree_safetensors.json");
    const PF_GGUF: &str = include_str!("discover_fixtures/pf_torrent_gguf.json");
    const PF_GGUF_Q8: &str = include_str!("discover_fixtures/pf_torrent_gguf_q8.json");
    const PF_ST: &str = include_str!("discover_fixtures/pf_torrent_safetensors.json");
    /// A real answer of 17 Dec 2026 for a model behind a licence (`meta-llama/Llama-3.2-1B-Instruct`,
    /// its top folder and one file of `original/`): Hugging Face hides each SHA-256 behind 64 `*`.
    const TREE_GATED: &str = include_str!("discover_fixtures/hf_tree_gated.json");
    const R05: &str = "Qwen/Qwen2.5-0.5B-Instruct-GGUF";

    fn words(q: &str) -> Vec<String> {
        query_words(q)
    }

    /// A finder whose two sources answer with `hf(url)` and `pf(url)`; every request is recorded.
    struct Rig {
        d: Arc<Discover>,
        log: Arc<Mutex<Vec<String>>>,
        public: Arc<AtomicBool>,
    }
    fn rig(hf: impl Fn(&str) -> Result<(u16, String), NetError> + Send + Sync + 'static, pf: impl Fn(&str) -> Result<(u16, String), NetError> + Send + Sync + 'static) -> Rig {
        let log: Arc<Mutex<Vec<String>>> = Arc::default();
        let public = Arc::new(AtomicBool::new(true));
        let (l1, l2, p) = (Arc::clone(&log), Arc::clone(&log), Arc::clone(&public));
        let d = Discover::new(
            Arc::new(move |r: &Request| {
                l1.lock().unwrap().push(r.url.clone());
                hf(&r.url).map(|(s, b)| (s, b.into_bytes()))
            }),
            Arc::new(move |r: &PfRequest| {
                l2.lock().unwrap().push(r.url.clone());
                pf(&r.url).map(|(s, b)| (s, b.into_bytes()))
            }),
            Box::new(move || p.load(Ordering::SeqCst)),
        );
        Rig { d: Arc::new(d), log, public }
    }
    fn ok(s: &str) -> Result<(u16, String), NetError> {
        Ok((200, s.to_string()))
    }
    fn none(_: &str) -> Result<(u16, String), NetError> {
        panic!("not asked")
    }
    impl Rig {
        fn asked(&self) -> Vec<String> {
            std::mem::take(&mut *self.log.lock().unwrap())
        }
    }
    /// The 0.5B GGUF repository's file list, with the fingerprints Pirate Face's answer has.
    fn tree_05() -> String {
        let f = |p: &str, size: u64, sha: &str| serde_json::json!({"type":"file","oid":"0".repeat(40),"size":size,"lfs":{"oid":sha,"size":size},"path":p});
        serde_json::json!([
            f("qwen2.5-0.5b-instruct-q4_k_m.gguf", 491400032, "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"),
            f("qwen2.5-0.5b-instruct-q8_0.gguf", 675710816, "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"),
            f("qwen2.5-0.5b-instruct-q2_k.gguf", 415182688, &"1".repeat(64)),
        ])
        .to_string()
    }

    #[test]
    fn real_search_answers_read_as_their_models() {
        let hf = parse_hf_search(HF_SEARCH.as_bytes()).unwrap();
        assert_eq!(hf.len(), 7);
        assert_eq!(hf[0], HfRow { repo: "Qwen/Qwen2.5-7B-Instruct".into(), downloads: Some(4829243), license: Some("apache-2.0".into()), format: Some(Format::Safetensors), pipeline: Some("text-generation".into()), decision: false });
        let g = hf.iter().find(|r| r.repo == "Qwen/Qwen2.5-3B-Instruct-GGUF").unwrap();
        assert_eq!((g.format, g.license.as_deref()), (Some(Format::Gguf), Some("other")));
        assert_eq!(hf.iter().find(|r| r.repo.ends_with("VL-3B-Instruct")).unwrap().license, None, "not stated");

        let pf = parse_pf_search(PF_SEARCH.as_bytes()).unwrap();
        assert_eq!(pf.len(), 7);
        assert_eq!((pf[0].repo.as_str(), pf[0].seeders, pf[0].size), ("Qwen/Qwen2.5-1.5B-Instruct", 9, Some((2.9 * 1024f64.powi(3)) as u64)));
        assert_eq!((pf[3].repo.as_str(), pf[3].size), ("ADITYAKNVS/qwen2.5-3b-text2sql-qlora", None), "a size of -");
        // "No torrents match …" is an answer; a web page isn't.
        assert_eq!(parse_pf_search(b"No torrents match \"zzq\" yet.\nBrowse or submit one: https://pirateface.co/models?q=zzq\n"), Some(vec![]));
        assert_eq!(parse_pf_search(b"<!doctype html><html></html>"), None);
        assert_eq!(parse_pf_search(b""), None);
        assert_eq!(parse_pf_search(b"a/b 1 GiB 1 seed magnet:?xt=urn:btih:00\n").unwrap()[0].seeders, 1, "one seed");
    }

    /// Real answers of 18 Dec 2026: a decision model is the one with the repository tag
    /// `decision-model`, whatever its pipeline tag; never by a word in its name or a looser tag.
    #[test]
    fn a_decision_model_is_its_exact_tag() {
        let rows = parse_hf_search(include_bytes!("discover_fixtures/hf_search_decision.json")).unwrap();
        let of = |r: &str| rows.iter().find(|x| x.repo == r).map(|x| (x.decision, x.pipeline.clone())).unwrap();
        assert_eq!(of("t-tech/T-Decision-1-4B-GGUF"), (true, None));
        assert_eq!(of("farbodtavakkoli/OTel-2.0-Decision-26B-A4B-4bit"), (true, Some("text-generation".into())));
        assert_eq!(of("dbirks/NVIDIA-Nemotron-3.5-Decision-8B-GGUF"), (true, Some("text-classification".into())));
        for (r, p) in [("listeningpost/LP-Decision-4B", None), ("internlm/Sage-Decision-1.5-0.8B", Some("image-text-to-text")), ("jinaai/jina-decision-v1", Some("text-classification"))] {
            assert_eq!(of(r), (false, p.map(str::to_string)), "{r}: \"decision\" in its name, decision-index, decision-making");
        }
        // A tag that is too long, or past the first 256, isn't read.
        let many = serde_json::json!([{"id":"a/b","tags": (0..300).map(|i| if i == 299 { "decision-model".to_string() } else { format!("t{i}") }).collect::<Vec<_>>()}]).to_string();
        assert!(!parse_hf_search(many.as_bytes()).unwrap()[0].decision);
    }

    /// A real answer of 18 Dec 2026 (`hf_popular_request`, 60 models): the 30 most downloaded GGUF
    /// models an engine of the app runs; speech, video and picture models left out.
    #[test]
    fn the_popular_list_is_the_most_downloaded_gguf_models_an_engine_runs() {
        assert_eq!(hf_popular_request().url, "https://huggingface.co/api/models?filter=gguf&sort=downloads&direction=-1&limit=60");
        let body = include_bytes!("discover_fixtures/hf_popular_gguf.json");
        let rows = parse_hf_popular(body).unwrap();
        assert_eq!(rows.len(), HF_ROWS);
        assert_eq!(rows[0], HfRow { repo: "unsloth/Qwen4-35B-A3B-GGUF".into(), downloads: Some(36286946), license: Some("apache-2.0".into()), format: Some(Format::Gguf), pipeline: Some("image-text-to-text".into()), decision: false });
        for gone in ["audio-cpp/audio.cpp-gguf", "handy-computer/Qwen3-ASR-1.7B-gguf", "unsloth/MiniMax-H3-GGUF", "bartowski/TheDrummer_Artemis-31B-v1.2-GGUF"] {
            assert!(!rows.iter().any(|r| r.repo == gone), "{gone}");
        }
        assert!(rows.iter().any(|r| r.repo == "unsloth/Qwen3.8-27B-GGUF" && r.pipeline.is_none()), "no tag: kept");
        assert!(rows.windows(2).all(|w| w[0].downloads >= w[1].downloads), "Hugging Face's order");
        // A decision model is kept whatever its tag; a model without GGUF files isn't.
        let odd = br#"[{"id":"a/d","pipeline_tag":"text-classification","tags":["gguf","decision-model"]},{"id":"a/s","pipeline_tag":"text-generation","tags":["safetensors"]},{"id":"a/t","pipeline_tag":"text-to-speech","tags":["gguf"]}]"#;
        assert_eq!(parse_hf_popular(odd).unwrap().iter().map(|r| r.repo.as_str()).collect::<Vec<_>>(), ["a/d"]);
        assert_eq!(parse_hf_popular(b"{}"), None);
    }

    #[test]
    fn the_popular_list_is_asked_once_an_hour_and_never_in_a_private_deployment() {
        let body = String::from_utf8(include_bytes!("discover_fixtures/hf_popular_gguf.json").to_vec()).unwrap();
        let r = rig(move |_| ok(&body), none);
        assert_eq!(r.d.popular().rows.len(), HF_ROWS);
        assert_eq!(r.asked(), ["https://huggingface.co/api/models?filter=gguf&sort=downloads&direction=-1&limit=60"], "Hugging Face only");
        assert_eq!(r.d.popular().rows.len(), HF_ROWS);
        assert!(r.asked().is_empty(), "kept: opening the tab again asks nothing");
        // What it said a model is, as a search would.
        assert!(r.d.model("unsloth/Qwen4-35B-A3B-GGUF", false, false).pipeline.is_none(), "not asked with Hugging Face off");
        assert_eq!(r.d.kind("unsloth/Qwen4-35B-A3B-GGUF").unwrap().pipeline.as_deref(), Some("image-text-to-text"));
        assert!(r.asked().is_empty());
        // An hour later it is asked again. (Windows counts `Instant` from start-up and panics on a
        // time before that, so on a machine started under an hour ago this step cannot be staged.)
        let an_hour_before = { let m = r.d.popular.lock().unwrap(); m.get(&()).unwrap().0.checked_sub(POPULAR_KEEP) };
        if let Some(at) = an_hour_before {
            r.d.popular.lock().unwrap().get_mut(&()).unwrap().0 = at;
            r.d.popular();
            assert_eq!(r.asked().len(), 1);
        } else {
            eprintln!("skipped the hour-later step: this machine's clock started under an hour ago");
        }
        // Switched to a private deployment: nothing shown, nothing asked.
        r.public.store(false, Ordering::SeqCst);
        assert_eq!(r.d.popular(), HfFound { state: Answer::PrivateDeployment, rows: vec![] });
        r.d.popular.lock().unwrap().clear();
        assert_eq!(r.d.popular(), HfFound { state: Answer::PrivateDeployment, rows: vec![] });
        assert!(r.asked().is_empty());
        // A failed answer says how, and isn't kept.
        for (answer, want) in [(Err(NetError::Unreachable), Answer::Unreachable), (Ok((429, String::new())), Answer::Busy), (ok("<html>"), Answer::BadAnswer)] {
            let a = answer.clone();
            let r = rig(move |_| a.clone(), none);
            assert_eq!(r.d.popular(), HfFound { state: want, rows: vec![] });
            r.d.popular();
            assert_eq!(r.asked().len(), 2, "asked again");
        }
    }

    #[test]
    fn hostile_rows_are_left_out() {
        let text = "<b>x</b>/y 1 GiB 4 seeds magnet:?xt=a\n../../etc 1 GiB 4 seeds magnet:?xt=a\na/b 1 GiB 99999999999 seeds magnet:?xt=a\na/b 1 GiB 4 seeds http://evil\nq/ok 1 GiB 4 seeds magnet:?xt=a\nQ/OK 1 GiB 5 seeds magnet:?xt=a\n";
        let rows = parse_pf_search(text.as_bytes()).unwrap();
        assert_eq!(rows.iter().map(|r| r.repo.as_str()).collect::<Vec<_>>(), ["q/ok"]);
        let hf = r#"[{"id":"<img src=x>/y","tags":[]},{"id":"a/b","private":true,"tags":[]},{"id":"c/d","downloads":"many","tags":["license:<script>","gguf"]},{"id":"C/D","tags":[]},7]"#;
        let rows = parse_hf_search(hf.as_bytes()).unwrap();
        assert_eq!(rows, vec![HfRow { repo: "c/d".into(), downloads: None, license: None, format: Some(Format::Gguf), pipeline: None, decision: false }]);
        assert_eq!(parse_hf_search(b"{\"error\":\"x\"}"), None);
    }

    #[test]
    fn a_search_is_one_request_to_each_source_with_the_words_encoded() {
        let r = rig(|_| ok(HF_SEARCH), |_| ok(PF_SEARCH));
        assert_eq!(r.d.search_pf("  qwen2.5\tcoder ").state, Answer::Ok);
        assert_eq!(r.asked(), ["https://pirateface.co/s/qwen2.5+coder"]);
        assert_eq!(r.d.search_hf("qwen2.5 coder").rows.len(), 7);
        assert_eq!(r.asked(), ["https://huggingface.co/api/models?search=qwen2.5+coder&limit=30&sort=downloads&direction=-1"]);
        // Nothing in the words can become another path, parameter or host.
        r.d.search_pf("a/b?x=1&y#z ../.. %2e");
        assert_eq!(r.asked(), ["https://pirateface.co/s/a+b%3Fx%3D1%26y%23z+..+..+%252e"]);
        r.d.search_hf("a&limit=9999#x");
        assert_eq!(r.asked(), ["https://huggingface.co/api/models?search=a%26limit%3D9999%23x&limit=30&sort=downloads&direction=-1"]);
        // Nothing to search for: nothing asked.
        for q in ["", "  ", "a", "..", "\u{7}\u{8}"] {
            assert_eq!((r.d.search_hf(q).rows.len(), r.d.search_pf(q).rows.len()), (0, 0));
        }
        assert!(r.asked().is_empty());
        assert!(words(&"x ".repeat(500)).len() <= MAX_QUERY_WORDS);
    }

    #[test]
    fn a_failed_source_says_which_way_it_failed() {
        let r = rig(|_| Err(NetError::Unreachable), |_| Ok((429, String::new())));
        assert_eq!((r.d.search_hf("qwen").state, r.d.search_pf("qwen").state), (Answer::Unreachable, Answer::Busy));
        let r = rig(|_| Ok((500, String::new())), |_| ok("<html>"));
        assert_eq!((r.d.search_hf("qwen").state, r.d.search_pf("qwen").state), (Answer::Unreachable, Answer::BadAnswer));
        // "Not on Pirate Face" only after its own "not found".
        for (status, want) in [(404, Answer::NotListed), (403, Answer::Unreachable), (429, Answer::Busy), (502, Answer::Unreachable)] {
            let r = rig(none, move |_| Ok((status, String::new())));
            assert_eq!(r.d.check("a/b").state, want, "{status}");
            assert_eq!(r.asked(), ["https://pirateface.co/api/torrents?repo=a/b"]);
        }
    }

    #[test]
    fn nothing_is_asked_in_a_private_deployment_or_after_switching_to_one() {
        let r = rig(none, none);
        r.public.store(false, Ordering::SeqCst);
        assert_eq!(r.d.search_hf("qwen").state, Answer::PrivateDeployment);
        assert_eq!(r.d.search_pf("qwen").state, Answer::PrivateDeployment);
        assert_eq!(r.d.files("a/b").state, Answer::PrivateDeployment);
        assert_eq!(r.d.check("a/b").state, Answer::PrivateDeployment);
        let m = r.d.model("a/b", true, true);
        assert_eq!((m.hf, m.pf), (Answer::PrivateDeployment, Answer::PrivateDeployment));
        assert!(r.asked().is_empty());

        // Switched while the first of two requests is out: the second is never sent.
        let public = Arc::new(AtomicBool::new(true));
        let (p1, p2) = (Arc::clone(&public), Arc::clone(&public));
        let d = Discover::new(
            Arc::new(move |_: &Request| {
                p1.store(false, Ordering::SeqCst);
                Ok((200, TREE_GGUF.as_bytes().to_vec()))
            }),
            Arc::new(|_: &PfRequest| panic!("sent after the switch")),
            Box::new(move || p2.load(Ordering::SeqCst)),
        );
        assert_eq!(d.model("a/b", true, true).pf, Answer::PrivateDeployment);

        // And the file check, the magnet link: shown before the switch, asked after it.
        let r = rig(|_| ok(&tree_05()), |_| ok(PF_GGUF));
        assert_eq!(r.d.model(R05, true, true).pf, Answer::Ok);
        r.asked();
        r.public.store(false, Ordering::SeqCst);
        assert_eq!(r.d.magnet(R05, "Q4_K_M"), MagnetAnswer::Failed(Answer::PrivateDeployment));
        assert_eq!(r.d.check_files(R05, "Q4_K_M", &["/x".into()], &mut |_, _| {}, &AtomicBool::new(false)).state, FileState::PrivateDeployment);
        assert!(r.asked().is_empty());
    }

    #[test]
    fn a_source_that_is_off_is_not_asked() {
        let r = rig(none, |_| ok(PF_GGUF));
        let m = r.d.model(R05, false, true);
        assert_eq!((m.hf, m.pf, m.format), (Answer::Off, Answer::Ok, Some(Format::Gguf)));
        assert_eq!(m.versions.iter().map(|v| (v.id.as_str(), v.size, v.on_pf)).collect::<Vec<_>>(), [("Q4_K_M", None, Some(true)), ("Q5_K_M", None, Some(true)), ("Q8_0", None, Some(true))], "the versions Pirate Face lists, sizes not known");
        let r = rig(|_| ok(TREE_GGUF), none);
        assert_eq!(r.d.model("a/b", true, false).versions[0].on_pf, None);
    }

    #[test]
    fn a_gguf_repository_is_its_versions_the_balanced_one_first() {
        let (f, v) = versions_of("Qwen/Qwen2.5-1.5B-Instruct-GGUF", &parse_hf_files(TREE_GGUF.as_bytes()).unwrap());
        assert_eq!(f, Some(Format::Gguf));
        assert_eq!(v.iter().map(|v| v.id.as_str()).collect::<Vec<_>>(), ["Q4_K_M", "Q2_K", "Q3_K_M", "Q4_0", "Q5_0", "Q5_K_M", "Q6_K", "Q8_0", "FP16"]);
        assert_eq!((v[0].size, v[0].parts), (Some(1117320736), 1));
        // Split versions: the size of all their parts.
        let (_, v) = versions_of("Qwen/Qwen2.5-7B-Instruct-GGUF", &parse_hf_files(TREE_SPLIT.as_bytes()).unwrap());
        assert_eq!((v[0].id.as_str(), v[0].size, v[0].parts), ("Q4_K_M", Some(3993201344 + 689872288), 2));
        assert!(v.iter().any(|v| v.id == "Q2_K" && v.parts == 1));
        // A version with a part missing isn't offered.
        let mut files = parse_hf_files(TREE_SPLIT.as_bytes()).unwrap();
        files.retain(|f| !f.path.ends_with("q4_k_m-00002-of-00002.gguf"));
        assert!(!versions_of("x/y", &files).1.iter().any(|v| v.id == "Q4_K_M"));
    }

    #[test]
    fn versions_take_their_label_from_the_file_name() {
        for (stem, want) in [
            ("Qwen3-8B-Q4_K_M", Some("Q4_K_M")),
            ("qwen2.5-1.5b-instruct-fp16", Some("FP16")),
            ("Qwen3-30B-A3B-UD-Q4_K_XL", Some("UD-Q4_K_XL")),
            ("gemma-3-4b-it.Q5_K_S", Some("Q5_K_S")),
            ("model_q8_0", Some("Q8_0")),
            ("Llama-3.2-3B-IQ3_XS", Some("IQ3_XS")),
            ("qwen2.5-7b", None),
            ("Q-Star-quality", None),
        ] {
            assert_eq!(quant_label(stem).as_deref(), want, "{stem}");
        }
        let f = |p: &str, size| RepoFile { path: p.into(), size, sha256: Some("a".repeat(64)), ..RepoFile::default() };
        // Two models in one repository: each by its own name; the vision part is never a version.
        let (_, v) = versions_of("x/y", &[f("a-Q4_K_M.gguf", 2), f("b-Q4_K_M.gguf", 1), f("mmproj-a-F16.gguf", 1), f("a.imatrix.gguf", 1)]);
        assert_eq!(v.iter().map(|v| (v.id.as_str(), v.label.as_str())).collect::<Vec<_>>(), [("b-Q4_K_M", "b-Q4_K_M"), ("a-Q4_K_M", "a-Q4_K_M")]);
    }

    /// `unsloth/Qwen4-35B-A3B-GGUF` as Hugging Face listed it on 18 Dec 2026 (paths and sizes; the
    /// most downloaded GGUF repository that day): each quant is a folder of two parts, and `MTP/`
    /// holds small draft heads named with a quant. A draft head is never a version of the model.
    #[test]
    fn a_draft_head_is_not_a_version_of_the_model() {
        let f = |p: &str, size: u64| RepoFile { path: p.into(), size, sha256: Some("a".repeat(64)), ..RepoFile::default() };
        let files = [
            f("MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", 240_400_000),
            f("MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", 431_100_000),
            f("MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf", 250_000_000),
            f("MTP/mtp-Qwen4-35B-A3B-BF16.gguf", 800_000_000),
            f("mmproj-F16.gguf", 900_000_000),
            f("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", 11_000_000_000),
            f("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", 10_400_000_000),
            f("Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", 19_000_000_000),
            f("Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf", 18_100_000_000),
        ];
        let (format, v) = versions_of("unsloth/Qwen4-35B-A3B-GGUF", &files);
        assert_eq!(format, Some(Format::Gguf));
        assert_eq!(v.iter().map(|v| (v.label.as_str(), v.size, v.parts)).collect::<Vec<_>>(), [("UD-Q4_K_M", Some(21_400_000_000), 2), ("Q8_0", Some(37_100_000_000), 2)], "the model's own versions, the real one first");
        assert!(v.iter().all(|v| v.files.iter().all(|(p, _)| !p.starts_with("MTP/"))));
        for side in ["MTP/dflash-x-Q4_K_M.gguf", "mtp-x-Q8_0.gguf", "dflash_x.gguf", "a/Drafts/x-Q4_K_M.gguf", "mmproj-F16.gguf", "x.imatrix.gguf"] {
            assert!(is_side_file(side), "{side}");
        }
        // A model that merely has the letters in its name is a model.
        for model in ["Q4_K_M/model.gguf", "smtp-helper-Q4_K_M.gguf", "mtpx-Q4_K_M.gguf", "Draft-Writer-7B-Q4_K_M.gguf", "dflashy.gguf"] {
            assert!(!is_side_file(model), "{model}");
        }
        // A repository of draft heads alone has no version to offer: said as it is, not guessed.
        let (_, only) = versions_of("x/y", &files[..4]);
        assert!(only.is_empty());
    }

    #[test]
    fn a_safetensors_repository_is_one_download_of_the_files_an_engine_needs() {
        let (f, v) = versions_of("Qwen/Qwen2.5-0.5B-Instruct", &parse_hf_files(TREE_ST.as_bytes()).unwrap());
        assert_eq!((f, v.len(), v[0].id.as_str(), v[0].parts), (Some(Format::Safetensors), 1, "all", 1));
        let small = 11343 + 4917 + 659 + 242 + 1671839 + 7031645 + 7305 + 2776833;
        assert_eq!(v[0].size, Some(988097824 + small));
        assert_eq!(versions_of("mlx-community/x-4bit", &parse_hf_files(TREE_ST.as_bytes()).unwrap()).0, Some(Format::Mlx));
        // The same weights in other forms aren't counted.
        let f = |p: &str, size, sha: bool| RepoFile { path: p.into(), size, sha256: sha.then(|| "a".repeat(64)), ..RepoFile::default() };
        let (_, v) = versions_of("x/y", &[f("model.safetensors", 100, true), f("consolidated.safetensors", 100, true), f("pytorch_model.bin", 100, true), f("onnx/model.onnx", 9, true), f("config.json", 1, false)]);
        assert_eq!(v[0].size, Some(101));
        assert_eq!(versions_of("x/y", &[f("pytorch_model.bin", 100, true)]), (None, vec![]));
    }

    #[test]
    fn the_dialog_asks_once_and_marks_the_versions_pirate_face_has() {
        let r = rig(|_| ok(&tree_05()), |_| ok(PF_GGUF));
        let m = r.d.model(R05, true, true);
        // The file list, what the model is (no search said it: the stand-in's answer isn't one, so it
        // stays unknown), and Pirate Face's lookup.
        assert_eq!(r.asked(), ["https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/main?recursive=true", "https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF", "https://pirateface.co/api/torrents?repo=Qwen/Qwen2.5-0.5B-Instruct-GGUF"]);
        assert!(!m.kind_known && m.pipeline.is_none() && !m.decision);
        r.asked();
        assert_eq!(
            m.versions.iter().map(|v| (v.id.as_str(), v.on_pf, v.seeders)).collect::<Vec<_>>(),
            [("Q4_K_M", Some(true), Some(0)), ("Q2_K", Some(false), None), ("Q8_0", Some(true), None)],
            "seeders are known for the version the answer is about only"
        );
        // Opening it again a moment later asks nobody but what the model is (no answer was kept).
        r.d.model(R05, true, true);
        assert_eq!(r.asked(), ["https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF"]);
        // The same file name with another fingerprint is another file: not this version.
        let other = tree_05().replace("74a4da8c", "00000000");
        let r = rig(move |_| ok(&other), |_| ok(PF_GGUF));
        assert_eq!(r.d.model(R05, true, true).versions[0].on_pf, Some(false));
        // Not listed there at all; couldn't ask.
        let r = rig(|_| ok(&tree_05()), |_| Ok((404, String::new())));
        assert_eq!(r.d.model(R05, true, true).versions[0].on_pf, Some(false));
        let r = rig(|_| ok(&tree_05()), |_| Err(NetError::Unreachable));
        assert_eq!(r.d.model(R05, true, true).versions[0].on_pf, None);
        // A folder model, matched by its weights.
        let r = rig(|_| ok(TREE_ST), |_| ok(PF_ST));
        let m = r.d.model("Qwen/Qwen2.5-0.5B-Instruct", true, true);
        assert_eq!((m.versions[0].on_pf, m.versions[0].seeders), (Some(true), Some(8)));
    }

    /// Where the pinned tool takes a version from (contract, stage 2): said before the download.
    #[test]
    fn where_the_tool_gets_a_version_from_is_known_before_the_download() {
        let swarms = |m: &Model| m.versions.iter().map(|v| (v.id.clone(), v.swarm)).collect::<Vec<_>>();
        let s = |id: &str, v| (id.to_string(), v);
        // One file a torrent: the tool skips its swarm. Not on Pirate Face: not through it.
        let r = rig(|_| ok(&tree_05()), |_| ok(PF_GGUF));
        assert_eq!(swarms(&r.d.model(R05, true, true)), [s("Q4_K_M", Some(false)), s("Q2_K", None), s("Q8_0", Some(false))]);
        // Several files, in the torrent the repository's own lookup answers with: from the swarm.
        let r = rig(|_| ok(TREE_ST), |_| ok(PF_ST));
        assert_eq!(swarms(&r.d.model("Qwen/Qwen2.5-0.5B-Instruct", true, true)), [s("all", Some(true))]);
        // A second file in the torrent counts, also one with a path the app wouldn't use.
        let two = PF_GGUF.replace("\"files\":[{\"path\":\"qwen2.5-0.5b-instruct-q", "\"files\":[{\"path\":\".gitattributes\",\"sha256\":\"x\"},{\"path\":\"qwen2.5-0.5b-instruct-q");
        let r = rig(|_| ok(&tree_05()), move |_| ok(&two));
        assert_eq!(swarms(&r.d.model(R05, true, true)), [s("Q4_K_M", Some(true)), s("Q2_K", None), s("Q8_0", Some(false))], "Q8_0 is in another torrent than the one the tool joins");
        // A licence to accept there first, no answer, or not asked: plainly from Hugging Face.
        let gated = PF_ST.replacen("\"magnet\":\"", "\"terms\":{\"id\":\"gemma\",\"name\":\"Gemma Terms of Use\"},\"magnet\":null,\"was\":\"", 1);
        let r = rig(|_| ok(TREE_ST), move |_| ok(&gated));
        let m = r.d.model("Qwen/Qwen2.5-0.5B-Instruct", true, true);
        assert_eq!((m.versions[0].on_pf, m.versions[0].swarm), (Some(true), None));
        let r = rig(|_| ok(TREE_ST), |_| Err(NetError::Unreachable));
        assert_eq!(r.d.model("Qwen/Qwen2.5-0.5B-Instruct", true, true).versions[0].swarm, None);
        assert_eq!(r.d.model("Qwen/Qwen2.5-0.5B-Instruct", true, false).versions[0].swarm, None);
    }

    #[test]
    fn a_plan_is_one_versions_files_and_never_the_whole_repository() {
        let r = rig(|_| ok(&tree_05()), |_| ok(PF_GGUF));
        assert_eq!(r.d.plan(R05, "Q4_K_M"), None, "not shown yet");
        r.d.model(R05, true, true);
        let p = r.d.plan(R05, "Q4_K_M").unwrap();
        assert_eq!((p.repo.as_str(), p.files.len(), p.files[0].path.as_str(), p.swarm, p.size()), (R05, 1, "qwen2.5-0.5b-instruct-q4_k_m.gguf", Some(false), Some(491400032)));
        assert_eq!(p.weights, ["qwen2.5-0.5b-instruct-q4_k_m.gguf"]);
        assert_eq!(r.d.plan(R05, "all"), None);
        // A folder model: its weights and the small files beside them, no other copy of the weights.
        let r = rig(|_| ok(TREE_ST), none);
        let m = r.d.model("Qwen/Qwen2.5-0.5B-Instruct", true, false);
        let p = r.d.plan("Qwen/Qwen2.5-0.5B-Instruct", "all").unwrap();
        let names: Vec<&str> = p.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(names, ["model.safetensors", "LICENSE", "README.md", "config.json", "generation_config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json"]);
        assert_eq!((p.weights.len(), p.size()), (1, m.versions[0].size));
        // Names that could be an option or a way out of the folder never get this far.
        let hostile = serde_json::json!([
            {"type":"file","size":9,"lfs":{"oid":"1".repeat(64)},"path":"--config-Q4_K_M.gguf"},
            {"type":"file","size":9,"lfs":{"oid":"1".repeat(64)},"path":"../x-Q5_K_M.gguf"},
            {"type":"file","size":9,"lfs":{"oid":"1".repeat(64)},"path":"ok-Q8_0.gguf"}
        ])
        .to_string();
        let r = rig(move |_| ok(&hostile), none);
        assert_eq!(r.d.model("a/b", true, false).versions.iter().map(|v| v.id.as_str()).collect::<Vec<_>>(), ["Q8_0"]);
        let shown = vec![r.d.version("a/b", "Q8_0").unwrap()];
        assert!(r.d.plan("a/b", "Q8_0").is_some());
        keep(&r.d.shown, "--help/x".into(), shown, FILES_KEEP);
        assert_eq!(r.d.plan("--help/x", "Q8_0"), None, "the repository's name is checked again");
    }

    #[test]
    fn a_versions_magnet_link_is_read_from_pirate_face_for_that_version() {
        let r = rig(|_| ok(&tree_05()), |u| if u.ends_with("&quant=e2fd777dc06cf83ed95f0ccb87cb995e") { ok(PF_GGUF_Q8) } else { ok(PF_GGUF) });
        assert_eq!(r.d.magnet(R05, "Q4_K_M"), MagnetAnswer::Failed(Answer::BadAnswer), "nothing shown yet: no version to name");
        r.d.model(R05, true, true);
        r.asked();
        let MagnetAnswer::Ok(m) = r.d.magnet(R05, "Q4_K_M") else { panic!() };
        assert!(m.as_str().starts_with("magnet:?xt=urn:btih:b33eecf6649839b267bc32e04ea2f4a9a9f7156a&"));
        assert!(r.asked().is_empty(), "the dialog's lookup already had it");
        let MagnetAnswer::Ok(m) = r.d.magnet(R05, "Q8_0") else { panic!() };
        assert!(m.as_str().starts_with("magnet:?xt=urn:btih:c2b315b65111a22e27efe76a1c2500c4c5da45e7&"));
        assert_eq!(r.asked(), ["https://pirateface.co/api/torrents?repo=Qwen/Qwen2.5-0.5B-Instruct-GGUF&quant=e2fd777dc06cf83ed95f0ccb87cb995e"]);
        assert_eq!(r.d.magnet(R05, "Q2_K"), MagnetAnswer::NotListed);
        assert_eq!(r.d.magnet(R05, "nope"), MagnetAnswer::Failed(Answer::BadAnswer));
        assert!(r.asked().is_empty());

        // An answer about another version, a link to another torrent or to another host: refused.
        for (from, to) in [("\"quant\":\"e2fd777dc06cf83ed95f0ccb87cb995e\",\"quants\"", "\"quant\":\"0298326ff663d71b9399b38db1b9266d\",\"quants\""), ("\"infohash\":\"c2b3", "\"infohash\":\"0000"), ("tracker.pirateface.co", "tracker.example.com")] {
            assert!(PF_GGUF_Q8.contains(from), "{from}");
            let bad = PF_GGUF_Q8.replace(from, to);
            let r = rig(|_| ok(&tree_05()), move |u| if u.contains("&quant=") { ok(&bad) } else { ok(PF_GGUF) });
            r.d.model(R05, true, true);
            assert_eq!(r.d.magnet(R05, "Q8_0"), MagnetAnswer::Refused, "{to}");
        }
        // A licence to accept there first: no link.
        let gated = PF_GGUF.replacen("\"magnet\":\"", "\"terms\":{\"id\":\"gemma\",\"name\":\"Gemma Terms of Use\"},\"magnet\":null,\"was\":\"", 1);
        let r = rig(|_| ok(&tree_05()), move |_| ok(&gated));
        assert_eq!(r.d.model(R05, true, true).terms.as_deref(), Some("Gemma Terms of Use"));
        assert_eq!(r.d.magnet(R05, "Q4_K_M"), MagnetAnswer::Terms("Gemma Terms of Use".into()));
    }

    #[test]
    fn only_a_plain_magnet_link_to_pirate_faces_own_hosts_passes() {
        let real = |f: &str| serde_json::from_str::<Value>(f).unwrap()["magnet"].as_str().unwrap().to_string();
        for f in [PF_GGUF, PF_GGUF_Q8, PF_ST] {
            assert!(check_magnet(&real(f)).is_some());
        }
        for l in PF_SEARCH.lines() {
            assert!(check_magnet(l.split_whitespace().last().unwrap()).is_some(), "{l}");
        }
        let h = "b33eecf6649839b267bc32e04ea2f4a9a9f7156a";
        let x = format!("magnet:?xt=urn:btih:{h}");
        let v2 = "a".repeat(64);
        assert_eq!(check_magnet(&x).unwrap().as_str(), x);
        assert!(check_magnet(&format!("magnet:?xt=urn:btmh:1220{v2}")).is_some(), "v2 only");
        assert!(check_magnet(&format!("{x}&dn=Qwen2.5%20GGUF&tr=udp%3A%2F%2Ftracker.pirateface.co%3A6969%2Fannounce")).is_some());
        let bad = [
            String::new(),
            "magnet:?".into(),
            "https://pirateface.co/x".into(),
            format!("MAGNET:?xt=urn:btih:{h}"),
            format!(" {x}"),
            format!("{x}\n"),
            format!("{x} --args"),
            format!("{x}\"&calc"),
            format!("{x}&dn='a'"),
            format!("{x}&dn=a%0Ab"),
            format!("{x}&dn=a%00"),
            format!("{x}&dn=%zz"),
            format!("{x}&dn=%e2%28%a1"),
            format!("{x}&dn=a&dn=b"),
            format!("{x}&"),
            format!("{x}&so=0"),
            format!("{x}&xs=https%3A%2F%2Fpirateface.co%2Fa"),
            format!("{x}&as=https%3A%2F%2Fpirateface.co%2Fa"),
            format!("{x}&x.pe=1.2.3.4:5"),
            format!("{x}&tr.1=udp%3A%2F%2Ftracker.pirateface.co"),
            format!("{x}&xt=urn:btih:{h}"),
            format!("{x}&xt=urn:sha1:{h}"),
            "magnet:?xt=urn:btih:abc".into(),
            format!("magnet:?xt=urn:btmh:1114{v2}"),
            "magnet:?dn=only-a-name".into(),
            format!("{x}&tr=udp%3A%2F%2Ftracker.example.com%3A6969"),
            format!("{x}&tr=udp%3A%2F%2Fevilpirateface.co"),
            format!("{x}&tr=udp%3A%2F%2Fpirateface.co.evil.com"),
            format!("{x}&tr=udp%3A%2F%2Fevil.com%5C%40pirateface.co"),
            format!("{x}&tr=https%3A%2F%2Fuser%40pirateface.co"),
            format!("{x}&tr=https%3A%2F%2Fevil.com%23.pirateface.co"),
            format!("{x}&tr=file%3A%2F%2Fpirateface.co%2Fx"),
            format!("{x}&ws=http%3A%2F%2Fpirateface.co%2Fx"),
            format!("{x}&ws=https%3A%2F%2Fcdn.example.com%2Fx"),
            format!("{x}&dn={}", "a".repeat(MAGNET_MAX)),
            format!("{x}{}", "&tr=udp%3A%2F%2Fpirateface.co".repeat(MAGNET_HOSTS_MAX + 1)),
        ];
        for b in &bad {
            assert_eq!(check_magnet(b), None, "{}", b.chars().take(160).collect::<String>().escape_debug());
        }
    }

    // ── Checking a file ──

    fn sha(b: &[u8]) -> String {
        use sha2::Digest;
        hex::encode(sha2::Sha256::digest(b))
    }

    /// A finder for a repository whose versions are `files` (path, bytes); Hugging Face answers the
    /// file list and the fingerprints.
    fn published(files: &'static [(&'static str, &'static [u8])]) -> Rig {
        rig(
            move |u| {
                let list: Vec<Value> = files.iter().map(|(p, b)| serde_json::json!({"type":"file","oid":"0".repeat(40),"size":b.len(),"lfs":{"oid":sha(b),"size":b.len()},"path":p})).collect();
                if u.contains("/paths-info/main") {
                    // Only what was asked for: these tests' repositories have one version.
                    return ok(&serde_json::to_string(&list).unwrap());
                }
                ok(&serde_json::to_string(&list).unwrap())
            },
            none,
        )
    }

    #[test]
    fn only_the_published_file_is_accepted() {
        let dir = tempfile::tempdir().unwrap();
        let put = |n: &str, b: &[u8]| {
            let p = dir.path().join(n);
            std::fs::write(&p, b).unwrap();
            p
        };
        let r = published(&[("m-Q4_K_M.gguf", b"the real file")]);
        r.d.model("a/b", true, false);
        r.asked();
        let go = AtomicBool::new(false);
        let seen = Mutex::new(Vec::new());
        // Renamed: still the file.
        let good = put("my download.bin", b"the real file");
        let c = r.d.check_files("a/b", "Q4_K_M", &[good.clone()], &mut |d, t| seen.lock().unwrap().push((d, t)), &go);
        assert_eq!(c, FileCheck::new(FileState::Done, ""));
        assert_eq!(seen.lock().unwrap().last(), Some(&(13, 13)));
        assert_eq!(r.asked(), ["https://huggingface.co/api/models/a/b/paths-info/main"], "one question to Hugging Face");
        assert_eq!(r.d.verified("a/b", "Q4_K_M").unwrap().sha256, [sha(b"the real file")]);

        // The same length, one byte changed: refused, and what was accepted before is forgotten.
        let c = r.d.check_files("a/b", "Q4_K_M", &[put("x.gguf", b"the reaL file")], &mut |_, _| {}, &go);
        assert_eq!(c.state, FileState::Mismatch);
        assert!(c.why.contains("its fingerprint is different, so it wasn't accepted") && c.why.ends_with(REFUSED), "{}", c.why);
        assert!(r.d.verified("a/b", "Q4_K_M").is_none());
        let c = r.d.check_files("a/b", "Q4_K_M", &[put("y.gguf", b"the re")], &mut |_, _| panic!("read"), &go);
        assert_eq!(c.state, FileState::Incomplete);
        let c = r.d.check_files("a/b", "Q4_K_M", &[put("z.gguf", b"the real file and more")], &mut |_, _| panic!("read"), &go);
        assert_eq!(c.state, FileState::Mismatch);
        assert_eq!(r.d.check_files("a/b", "Q4_K_M", &[dir.path().join("gone")], &mut |_, _| {}, &go).state, FileState::Failed);
        assert_eq!(r.d.check_files("a/b", "Q4_K_M", &[good.clone(), good.clone()], &mut |_, _| {}, &go).state, FileState::Failed);
        assert_eq!(r.d.check_files("a/b", "Q4_K_M", &[good.clone()], &mut |_, _| {}, &AtomicBool::new(true)).state, FileState::Cancelled);
        assert!(r.d.verified("a/b", "Q4_K_M").is_none(), "a cancelled check accepts nothing");

        // Accepted, then changed: no longer accepted.
        assert_eq!(r.d.check_files("a/b", "Q4_K_M", &[good.clone()], &mut |_, _| {}, &go).state, FileState::Done);
        let kept = weights::default_cache().unwrap().get(&weights::file_key(&good).unwrap());
        assert_eq!(kept.as_ref(), Some(&r.d.verified("a/b", "Q4_K_M").unwrap().sha256[0]), "kept, for the published-file check and a copy in LM Studio");
        std::fs::write(&good, b"something else").unwrap();
        assert!(r.d.verified("a/b", "Q4_K_M").is_none());
        assert!(good.exists(), "nothing is deleted");
    }

    #[test]
    fn a_version_of_several_files_needs_every_one() {
        let dir = tempfile::tempdir().unwrap();
        let r = published(&[("m-Q4_K_M-00001-of-00002.gguf", b"part one"), ("m-Q4_K_M-00002-of-00002.gguf", b"part two")]);
        r.d.model("a/b", true, false);
        let (a, b) = (dir.path().join("a"), dir.path().join("b"));
        std::fs::write(&a, b"part one").unwrap();
        std::fs::write(&b, b"part two").unwrap();
        let go = AtomicBool::new(false);
        let c = r.d.check_files("a/b", "Q4_K_M", &[a.clone()], &mut |_, _| {}, &go);
        assert_eq!((c.state, c.why.as_str()), (FileState::Failed, "This version is 2 files. Choose all of them together."));
        assert_eq!(r.d.check_files("a/b", "Q4_K_M", &[a.clone(), a.clone()], &mut |_, _| {}, &go).state, FileState::Mismatch, "one of them twice");
        assert_eq!(r.d.check_files("a/b", "Q4_K_M", &[b, a], &mut |_, _| {}, &go).state, FileState::Done, "in any order");
    }

    /// A file checked in an earlier run of the app, in the Hugging Face cache: used again without a
    /// download or reading it, as long as it hasn't changed.
    #[test]
    fn a_version_checked_before_is_known_to_be_here() {
        let hub = tempfile::tempdir().unwrap();
        let commit = "c".repeat(40);
        let repo = hub.path().join("models--a--b");
        let snap = repo.join("snapshots").join(&commit);
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), &commit).unwrap();
        let file = snap.join("m-Q4_K_M.gguf");
        let r = || {
            let mut r = published(&[("m-Q4_K_M.gguf", b"checked in an earlier run"), ("m-Q8_0.gguf", b"not here")]);
            Arc::get_mut(&mut r.d).unwrap().hub = Some(hub.path().into());
            r
        };
        let here = |r: &Rig| r.d.model("a/b", true, false).versions.iter().map(|v| v.here).collect::<Vec<_>>();
        assert_eq!(here(&r()), [false, false]);
        // There, but never checked by this app: not known to be the published one.
        std::fs::write(&file, b"checked in an earlier run").unwrap();
        assert_eq!(here(&r()), [false, false]);
        let cache = weights::default_cache().unwrap();
        cache.put(&weights::file_key(&file).unwrap(), &sha(b"checked in an earlier run"));
        let next = r();
        assert!(next.d.verified("a/b", "Q4_K_M").is_none(), "only once the dialog is opened");
        assert_eq!(here(&next), [true, false]);
        assert_eq!(next.d.verified("a/b", "Q4_K_M").unwrap().files[0].0, file);
        assert!(next.d.version("a/b", "Q4_K_M").unwrap().here);
        // Changed since, checked and found to be another file, or not looked for.
        std::fs::write(&file, b"something else now").unwrap();
        assert_eq!(here(&next), [false, false]);
        cache.put(&weights::file_key(&file).unwrap(), &sha(b"something else now"));
        assert_eq!(here(&r()), [false, false]);
        std::fs::write(&file, b"checked in an earlier run").unwrap();
        cache.put(&weights::file_key(&file).unwrap(), &sha(b"checked in an earlier run"));
        assert_eq!(here(&published(&[("m-Q4_K_M.gguf", b"checked in an earlier run")])), [false]);
    }

    /// What `llama-server` is given: the one file, or a split version's first part with the others
    /// beside it, and a name that can't be read as two or as an option.
    #[test]
    fn what_llama_cpp_is_started_with() {
        let dir = tempfile::tempdir().unwrap();
        let put = |n: &str, b: &[u8]| {
            let p = dir.path().join(n);
            std::fs::write(&p, b).unwrap();
            p
        };
        let go = AtomicBool::new(false);
        let r = published(&[("q4/m-Q4_K_M-00001-of-00002.gguf", b"part one"), ("q4/m-Q4_K_M-00002-of-00002.gguf", b"part two")]);
        r.d.model("a/b", true, false);
        let v = r.d.version("a/b", "Q4_K_M").unwrap();
        assert_eq!(v.llama_name("a/b").as_deref(), Some("m-Q4_K_M"));
        let (a, b) = (put("m-Q4_K_M-00001-of-00002.gguf", b"part one"), put("m-Q4_K_M-00002-of-00002.gguf", b"part two"));
        r.d.check_files("a/b", "Q4_K_M", &[b.clone(), a.clone()], &mut |_, _| {}, &go);
        assert_eq!(v.llama_file(&r.d.verified("a/b", "Q4_K_M").unwrap()), Some(a.clone()), "the first part, whatever was chosen first");
        // Under other names it can't find the second part.
        let c = put("second.gguf", b"part two");
        r.d.check_files("a/b", "Q4_K_M", &[a, c], &mut |_, _| {}, &go);
        assert_eq!(v.llama_file(&r.d.verified("a/b", "Q4_K_M").unwrap()), None);

        let r = published(&[("M-Q4_K_M.gguf", b"one")]);
        r.d.model("a/b", true, false);
        let v = r.d.version("a/b", "Q4_K_M").unwrap();
        let any = put("my download.bin", b"one");
        r.d.check_files("a/b", "Q4_K_M", std::slice::from_ref(&any), &mut |_, _| {}, &go);
        assert_eq!((v.llama_file(&r.d.verified("a/b", "Q4_K_M").unwrap()), v.llama_name("a/b").as_deref()), (Some(any), Some("M-Q4_K_M")));
        let named = |n: &str| Version { files: vec![(n.into(), String::new())], ..v.clone() }.llama_name("a/b");
        assert_eq!(named("x/y.gguf").as_deref(), Some("y"));
        // Only the repository says it is uncensored (17 Dec 2026): the name says so too.
        let of = |repo: &str, n: &str| Version { files: vec![(n.into(), String::new())], ..v.clone() }.llama_name(repo);
        assert_eq!(of("o/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF", "Qwen3.8-27B-Heretic-Q4_K_M.gguf").as_deref(), Some("Qwen3.8-27B-Heretic-Q4_K_M-uncensored"));
        assert_eq!(of("o/x-abliterated-GGUF", "x-abliterated-Q4_K_M.gguf").as_deref(), Some("x-abliterated-Q4_K_M"), "said already");
        for bad in ["a,b.gguf", "--host.gguf", "a b.gguf", "y.safetensors", "a.gguf.gguf"] {
            assert_eq!(named(bad), None, "{bad}");
        }
    }

    /// 18 Dec 2026: Hugging Face answers a model behind a licence with its files and 64 `*` for each
    /// large file's SHA-256. It is that, not "no files": its versions are shown, with Pirate Face's
    /// fingerprints where it has the files, and none of them counts as Hugging Face's own.
    #[test]
    fn a_model_behind_a_licence_is_recognised_and_never_taken_for_checked() {
        let files = parse_hf_files(TREE_GATED.as_bytes()).unwrap();
        let w = files.iter().find(|f| f.path == "model.safetensors").unwrap();
        assert!(w.masked && w.sha256.is_none() && w.size == 2471645608);
        assert!(files.iter().filter(|f| f.path.ends_with(".json")).all(|f| !f.masked && f.git_oid.is_some()));
        // Not on Pirate Face: the version, its size, and nothing to check it with.
        let r = rig(|_| ok(TREE_GATED), |_| Ok((404, String::new())));
        let m = r.d.model("meta-llama/Llama-3.2-1B-Instruct", true, true);
        assert!(m.gated && m.hf == Answer::Ok && m.format == Some(Format::Safetensors));
        assert_eq!(m.versions.iter().map(|v| (v.id.as_str(), v.on_pf, v.checkable)).collect::<Vec<_>>(), [("all", Some(false), false)]);
        assert!(m.versions[0].size.is_some_and(|s| s > 2471645608));
        assert!(!r.d.plan("meta-llama/Llama-3.2-1B-Instruct", "all").unwrap().checkable, "never downloaded in the app");
        // On Pirate Face: its versions are marked by its own fingerprints, still not checkable.
        let pf = serde_json::json!({"repoId":"meta-llama/Llama-3.2-1B-Instruct","seeders":4,"quant":"0298326ff663d71b9399b38db1b9266d","files":[{"path":"model.safetensors","sha256":"b".repeat(64)}],"terms":{"id":"llama3.2","name":"Llama 3.2 Community License"},"magnet":null}).to_string();
        let r = rig(|_| ok(TREE_GATED), move |_| ok(&pf));
        let m = r.d.model("meta-llama/Llama-3.2-1B-Instruct", true, true);
        assert!(m.gated && m.terms.as_deref() == Some("Llama 3.2 Community License"));
        assert_eq!((m.versions[0].on_pf, m.versions[0].checkable, m.versions[0].swarm), (Some(true), false, None));
        // A GGUF repository behind a licence: its versions, each by name, none checkable.
        let gguf = tree_05().replace("74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db", &"*".repeat(64));
        let r = rig(move |_| ok(&gguf), |_| Ok((404, String::new())));
        let m = r.d.model(R05, true, true);
        assert!(m.gated);
        let q4 = m.versions.iter().find(|v| v.id == "Q4_K_M").unwrap();
        assert!(!q4.checkable && q4.on_pf == Some(false));
        assert!(m.versions.iter().find(|v| v.id == "Q8_0").unwrap().checkable, "a file Hugging Face doesn't hide is its own");
        // Asterisks are never a fingerprint anywhere else.
        assert!(is_masked(&"*".repeat(64)) && !is_masked(&"*".repeat(63)) && !is_masked(&"a".repeat(64)));
    }

    /// A model Hugging Face doesn't list, or a list it didn't give: versions from Pirate Face alone,
    /// never downloaded in the app (owner, 18 Dec 2026), never "here" by the app's kept fingerprints.
    #[test]
    fn what_only_pirate_face_lists_is_never_downloaded_or_counted_as_checked() {
        let r = rig(|_| Ok((401, String::new())), |_| ok(PF_GGUF));
        let m = r.d.model(R05, true, true);
        assert_eq!(m.hf, Answer::NotListed);
        assert!(!m.versions.is_empty() && m.versions.iter().all(|v| !v.checkable));
        assert!(!r.d.plan(R05, "Q4_K_M").unwrap().checkable);
        // Hugging Face switched off: the same.
        let r = rig(none, |_| ok(PF_GGUF));
        assert!(r.d.model(R05, false, true).versions.iter().all(|v| !v.checkable));
        // Hugging Face's own list: checkable.
        let r = rig(|_| ok(&tree_05()), |_| ok(PF_GGUF));
        assert!(r.d.model(R05, true, true).versions.iter().all(|v| v.checkable));
    }

    /// A Hugging Face cache with `files` (path, bytes) in the snapshot of `commit`, `refs/main` naming
    /// it.
    fn cache(files: &[(&str, &[u8])], commit: &str) -> (tempfile::TempDir, PathBuf) {
        let hub = tempfile::tempdir().unwrap();
        let repo = hub.path().join("models--a--b");
        let snap = repo.join("snapshots").join(commit);
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), commit).unwrap();
        for (p, b) in files {
            let f = snap.join(p);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, b).unwrap();
        }
        (hub, snap)
    }

    /// Hugging Face publishing `files` (a `.json` file is a git file, the others LFS), at `main` and at
    /// every commit; `at` changes what a given commit has (`None`: 404, unknown).
    fn publishing(files: Vec<(&'static str, Vec<u8>)>, at: impl Fn(&str) -> Option<Vec<(&'static str, Vec<u8>)>> + Send + Sync + 'static) -> Rig {
        let entry = |p: &str, b: &[u8]| if p.ends_with(".json") { serde_json::json!({"type":"file","oid":weights_check::git_blob_id(b),"size":b.len(),"path":p}) } else { serde_json::json!({"type":"file","oid":"0".repeat(40),"size":b.len(),"lfs":{"oid":sha(b),"size":b.len()},"path":p}) };
        rig(
            move |u| {
                let set = match u.rsplit_once("/paths-info/") {
                    Some((_, "main")) | None => files.clone(),
                    Some((_, commit)) => match at(commit) {
                        Some(f) => f,
                        None => return Ok((404, "{\"error\":\"Invalid rev id\"}".into())),
                    },
                };
                ok(&serde_json::to_string(&set.iter().map(|(p, b)| entry(p, b)).collect::<Vec<_>>()).unwrap())
            },
            none,
        )
    }

    /// A SOCKS5 stand-in on this computer: it notes where each client asked to go (`host:port`, or
    /// `not socks` for anything else) and refuses every connection, so nothing goes further.
    fn socks_stand_in() -> (u16, Arc<std::sync::Mutex<Vec<String>>>) {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let seen: Arc<std::sync::Mutex<Vec<String>>> = Arc::default();
        let noted = Arc::clone(&seen);
        std::thread::spawn(move || {
            for c in l.incoming() {
                let Ok(mut c) = c else { continue };
                let _ = c.set_read_timeout(Some(Duration::from_secs(5)));
                let one = |c: &mut std::net::TcpStream| -> Option<String> {
                    let mut b = [0u8; 2];
                    c.read_exact(&mut b).ok()?;
                    if b[0] != 5 {
                        return Some("not socks".into());
                    }
                    let mut methods = vec![0u8; b[1] as usize];
                    c.read_exact(&mut methods).ok()?;
                    c.write_all(&[5, 0]).ok()?;
                    let mut head = [0u8; 4];
                    c.read_exact(&mut head).ok()?;
                    let host = match head[3] {
                        1 => {
                            let mut a = [0u8; 4];
                            c.read_exact(&mut a).ok()?;
                            std::net::Ipv4Addr::from(a).to_string()
                        }
                        3 => {
                            let mut n = [0u8; 1];
                            c.read_exact(&mut n).ok()?;
                            let mut d = vec![0u8; n[0] as usize];
                            c.read_exact(&mut d).ok()?;
                            String::from_utf8_lossy(&d).to_string()
                        }
                        _ => return Some("other address".into()),
                    };
                    let mut p = [0u8; 2];
                    c.read_exact(&mut p).ok()?;
                    // 5: connection refused.
                    let _ = c.write_all(&[5, 5, 0, 1, 0, 0, 0, 0, 0, 0]);
                    Some(format!("{host}:{}", u16::from_be_bytes(p)))
                };
                let said = one(&mut c).unwrap_or_else(|| "nothing".into());
                noted.lock().unwrap().push(said);
            }
        });
        (port, seen)
    }

    /// An HTTP server on this computer that answers `ok` to everything (an engine, the app's ports).
    fn here_server() -> u16 {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for c in l.incoming() {
                let Ok(mut c) = c else { continue };
                let mut b = [0u8; 4096];
                let _ = c.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = c.read(&mut b);
                let _ = c.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok");
            }
        });
        port
    }

    /// 18 Dec 2026 (Linux run, defect 7): with a SOCKS5 proxy in the environment (`all_proxy`,
    /// `https_proxy`, as `socks5://` and as `socks5h://`), Discover asks Hugging Face and Pirate Face
    /// through it, and nothing on this computer (an engine, the app's own ports) ever goes through a
    /// proxy. Run in a process of its own, whose environment it may change.
    #[test]
    fn discover_goes_through_a_socks_proxy_and_this_computer_never_does() {
        const AS_CHILD: &str = "OPENHYDRA_TEST_SOCKS_CHILD";
        if std::env::var_os(AS_CHILD).is_none() {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", "discover::tests::discover_goes_through_a_socks_proxy_and_this_computer_never_does", "--nocapture", "--test-threads=1"]).env(AS_CHILD, "1");
            for k in ["ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "NO_PROXY", "no_proxy"] {
                cmd.env_remove(k);
            }
            let out = cmd.output().unwrap();
            let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert!(out.status.success() && said.contains("1 passed"), "{said}");
            return;
        }
        let (proxy, seen) = socks_stand_in();
        let here = here_server();
        let q = || Request { url: format!("https://{HF_HOST}/api/models?search=qwen"), accept: Some("application/json"), form: None, cap: 1024 };
        let until_seen = |n: usize| {
            let t = std::time::Instant::now();
            while seen.lock().unwrap().len() < n && t.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(10));
            }
            seen.lock().unwrap().clone()
        };
        for scheme in ["socks5h", "socks5"] {
            let at = format!("{scheme}://127.0.0.1:{proxy}");
            // SAFETY: this process runs this one test, on one thread.
            std::env::set_var("all_proxy", &at);
            std::env::set_var("https_proxy", &at);
            std::env::set_var("http_proxy", &at);
            let before = seen.lock().unwrap().len();
            if scheme == "socks5h" {
                // The names go to the proxy, which looks them up: nothing is looked up here.
                assert_eq!(weights_check::https_transport(&q()), Err(NetError::Unreachable), "the stand-in refuses");
                let pf = crate::pirateface::search_request(&["qwen".to_string()]).unwrap();
                assert_eq!(crate::pirateface::https_transport(&pf).map(|r| r.0), Err(NetError::Unreachable));
                assert_eq!(until_seen(before + 2)[before..], [format!("{HF_HOST}:443"), format!("{}:443", crate::pirateface::HOST)]);
            } else {
                // `socks5://` looks the name up here first: an address stands in for Hugging Face's.
                let url = reqwest::Url::parse("https://192.0.2.7/api/models?search=qwen").unwrap();
                assert_eq!(weights_check::send(&q(), url, true, weights_check::LOOKUP_TIMEOUT), Err(NetError::Unreachable));
                assert_eq!(until_seen(before + 1)[before..], ["192.0.2.7:443".to_string()]);
            }
            // This computer: never through the proxy.
            let n = seen.lock().unwrap().len();
            let engine = crate::http::ReqwestClient::new().unwrap();
            for url in [format!("http://127.0.0.1:{here}/api/tags"), format!("http://localhost:{here}/v1/models")] {
                assert_eq!(crate::adapter::HttpClient::get(&engine, &url).unwrap(), "ok", "{scheme}: {url}");
                let c = crate::http::builder_for(&url).build().unwrap();
                assert_eq!(c.get(&url).send().unwrap().text().unwrap(), "ok", "{scheme}: {url}");
            }
            std::thread::sleep(Duration::from_millis(200));
            assert_eq!(seen.lock().unwrap().len(), n, "{scheme}: a request to this computer reached the proxy");
        }
    }

    /// 18 Dec 2026 (owner): with Pirate Face switched off, a model Hugging Face lists is opened,
    /// planned and checked from Hugging Face alone: Pirate Face is never asked (its stand-in fails the
    /// test if it is), no version is said to be on it, and no download is planned through its swarm.
    #[test]
    fn with_pirate_face_off_everything_comes_from_hugging_face_alone() {
        let commit = "c".repeat(40);
        let files: Vec<(&str, Vec<u8>)> = vec![("model.safetensors", b"tensors".to_vec()), ("config.json", b"{\"a\":1}".to_vec())];
        let f = files.clone();
        let r = publishing(files.clone(), move |c| (c == "c".repeat(40)).then(|| f.clone()));
        let m = r.d.model("a/b-MLX", true, false);
        assert_eq!((m.hf, m.pf), (Answer::Ok, Answer::Off));
        assert!(m.versions.iter().all(|v| v.checkable && v.on_pf.is_none() && v.swarm.is_none() && v.quant.is_none() && v.seeders.is_none()), "{:?}", m.versions);
        let plan = r.d.plan("a/b-MLX", "all").unwrap();
        assert!(plan.checkable && plan.swarm.is_none(), "planned from Hugging Face only");
        assert!(matches!(r.d.magnet("a/b-MLX", "all"), MagnetAnswer::NotListed), "no link is asked for");
        let (_hub, snap) = cache(&files.iter().map(|(p, b)| (*p, b.as_slice())).collect::<Vec<_>>(), &commit);
        assert_eq!(r.d.check_download(&plan, "all", &snap, &commit, &mut |_, _| {}, &AtomicBool::new(false)).state, FileState::Done);
        let asked = r.asked();
        assert!(!asked.is_empty() && asked.iter().all(|u| u.starts_with("https://huggingface.co/")), "{asked:?}");
    }

    /// 18 Dec 2026 (W14, TO-FIX 3): what a model is (`pipeline_tag`, the tag `decision-model`) comes
    /// from Hugging Face: from a search of this run, else asked once when the model is opened. Never
    /// with Hugging Face off, or for an answer about another model; until then it isn't known.
    #[test]
    fn what_a_model_is_comes_from_hugging_face_when_it_is_opened_or_found() {
        let info = |id: &str, tag: &str, tags: &[&str]| serde_json::json!({"id": id, "pipeline_tag": tag, "tags": tags}).to_string();
        let search = serde_json::json!([{"id": "s/found-GGUF", "pipeline_tag": "text-generation", "tags": ["gguf"]}]).to_string();
        let (i1, i2) = (info("o/image-GGUF", "text-to-image", &["gguf", "decision-model"]), info("someone/else", "text-generation", &[]));
        let near = info("o/near-GGUF", "text-generation", &["decision-model-x", "decision"]);
        let r = rig(
            move |u| match u {
                _ if u.contains("/tree/main") => ok(TREE_GGUF),
                _ if u.contains("?search=") => ok(&search),
                "https://huggingface.co/api/models/o/image-GGUF" => ok(&i1),
                "https://huggingface.co/api/models/o/other-GGUF" => ok(&i2),
                "https://huggingface.co/api/models/o/near-GGUF" => ok(&near),
                _ => Ok((404, "{}".into())),
            },
            |_| Ok((404, "{}".into())),
        );
        // Opened, no search said it: asked once, and kept.
        let m = r.d.model("o/image-GGUF", true, false);
        assert_eq!((m.pipeline.as_deref(), m.decision, m.kind_known), (Some("text-to-image"), true, true));
        assert_eq!(r.asked(), ["https://huggingface.co/api/models/o/image-GGUF/tree/main?recursive=true", "https://huggingface.co/api/models/o/image-GGUF"]);
        assert!(r.d.model("o/image-GGUF", true, false).kind_known);
        assert!(r.asked().is_empty(), "kept");
        // Found by a search of this run: not asked again.
        assert_eq!(r.d.search_hf("found").rows.len(), 1);
        r.asked();
        let m = r.d.model("s/found-GGUF", true, false);
        assert_eq!((m.pipeline.as_deref(), m.decision, m.kind_known), (Some("text-generation"), false, true));
        assert_eq!(r.asked(), ["https://huggingface.co/api/models/s/found-GGUF/tree/main?recursive=true"]);
        // An answer about another model, or none: not known.
        let m = r.d.model("o/other-GGUF", true, false);
        assert_eq!((m.pipeline, m.decision, m.kind_known), (None, false, false));
        assert!(!r.d.model("o/missing-GGUF", true, false).kind_known);
        // The tag exactly: neither a longer one nor "decision" alone.
        let m = r.d.model("o/near-GGUF", true, false);
        assert_eq!((m.decision, m.kind_known), (false, true));
        r.asked();
        // Hugging Face off: not asked, not known (Pirate Face's list alone says nothing of it).
        let m = r.d.model("o/fresh-GGUF", false, true);
        assert_eq!((m.pipeline, m.decision, m.kind_known), (None, false, false));
        assert!(r.asked().iter().all(|u| !u.contains("huggingface.co")));
        // A private deployment: nothing asked, and what was kept isn't given out.
        r.public.store(false, Ordering::SeqCst);
        let m = r.d.model("o/image-GGUF", true, false);
        assert!(!m.kind_known && m.pipeline.is_none());
        assert!(r.asked().is_empty());
    }

    /// 18 Dec 2026: every file a download took is compared with what Hugging Face publishes for that
    /// very commit (the SHA-256 of a large file, the git blob id of a small one), asked anew.
    #[test]
    fn a_download_is_checked_file_by_file_against_its_commit() {
        let commit = "c".repeat(40);
        let good: Vec<(&str, Vec<u8>)> = vec![("model.safetensors", b"tensors".to_vec()), ("config.json", b"{\"a\":1}".to_vec()), ("tokenizer_config.json", b"{\"chat\":\"x\"}".to_vec())];
        let go = AtomicBool::new(false);
        let g = good.clone();
        let r = publishing(good.clone(), move |c| (c == "c".repeat(40)).then(|| g.clone()));
        r.d.model("a/b-MLX", true, false);
        let plan = r.d.plan("a/b-MLX", "all").unwrap();
        assert!(plan.checkable && plan.files.len() == 3);
        r.asked();
        let (_hub, snap) = cache(&good.iter().map(|(p, b)| (*p, b.as_slice())).collect::<Vec<_>>(), &commit);
        let c = r.d.check_download(&plan, "all", &snap, &commit, &mut |_, _| {}, &go);
        assert_eq!(c, FileCheck::new(FileState::Done, ""));
        assert_eq!(r.asked(), [format!("https://huggingface.co/api/models/a/b-MLX/paths-info/{commit}")], "one question, about that commit");
        let v = r.d.verified("a/b-MLX", "all").unwrap();
        assert_eq!((v.files.len(), v.others.len(), v.sha256[0].clone()), (1, 2, sha(b"tensors")));
        // A small file changed afterwards: not checked any more.
        std::fs::write(snap.join("config.json"), b"{\"a\":2}").unwrap();
        assert!(r.d.verified("a/b-MLX", "all").is_none());
        // A small file that isn't the published one: refused, whatever the weights are.
        let c = r.d.check_download(&plan, "all", &snap, &commit, &mut |_, _| {}, &go);
        assert_eq!(c.state, FileState::Mismatch);
        assert!(c.why.starts_with("config.json isn't the file Hugging Face publishes"), "{}", c.why);
        std::fs::write(snap.join("config.json"), b"{\"a\":1}").unwrap();
        // One that didn't arrive, or arrived short.
        std::fs::remove_file(snap.join("tokenizer_config.json")).unwrap();
        assert_eq!(r.d.check_download(&plan, "all", &snap, &commit, &mut |_, _| {}, &go).state, FileState::Incomplete);
        std::fs::write(snap.join("tokenizer_config.json"), b"{").unwrap();
        assert_eq!(r.d.check_download(&plan, "all", &snap, &commit, &mut |_, _| {}, &go).state, FileState::Incomplete);
        std::fs::write(snap.join("tokenizer_config.json"), b"{\"chat\":\"x\"}").unwrap();
        // A commit Hugging Face doesn't know (Pirate Face named it): nothing is checked.
        let other = "d".repeat(40);
        let c = r.d.check_download(&plan, "all", &snap, &other, &mut |_, _| {}, &go);
        assert_eq!(c.state, FileState::Failed);
        assert!(c.why.contains("doesn't know the version of the model that arrived"), "{}", c.why);
        assert!(r.d.verified("a/b-MLX", "all").is_none());
        // Not a commit at all.
        assert_eq!(r.d.check_download(&plan, "all", &snap, "main", &mut |_, _| {}, &go).state, FileState::Failed);
        // And all well again.
        assert_eq!(r.d.check_download(&plan, "all", &snap, &commit, &mut |_, _| {}, &go).state, FileState::Done);
        assert_eq!(r.d.check_download(&plan, "all", &snap, &commit, &mut |_, _| {}, &AtomicBool::new(true)).state, FileState::Cancelled);
        // A plan without Hugging Face's fingerprints is never checked.
        let mut p = plan.clone();
        p.checkable = false;
        assert_eq!(r.d.check_download(&p, "all", &snap, &commit, &mut |_, _| {}, &go).state, FileState::Failed);
        // Private: asks nobody.
        r.asked();
        r.public.store(false, Ordering::SeqCst);
        assert_eq!(r.d.check_download(&plan, "all", &snap, &commit, &mut |_, _| {}, &go).state, FileState::PrivateDeployment);
        assert!(r.asked().is_empty());
    }

    /// 18 Dec 2026: the publisher replaced the file while it downloaded. What arrived is the file of
    /// the newer commit, checked against that commit; the list is read again the next time.
    #[test]
    fn a_download_of_a_newer_commit_is_checked_against_that_commit() {
        let newer = "e".repeat(40);
        let r = publishing(vec![("m-Q4_K_M.gguf", b"old file".to_vec())], |_| Some(vec![("m-Q4_K_M.gguf", b"new file".to_vec())]));
        r.d.model("a/b", true, false);
        let plan = r.d.plan("a/b", "Q4_K_M").unwrap();
        let (_hub, snap) = cache(&[("m-Q4_K_M.gguf", b"new file")], &newer);
        r.asked();
        assert_eq!(r.d.check_download(&plan, "Q4_K_M", &snap, &newer, &mut |_, _| {}, &AtomicBool::new(false)).state, FileState::Done);
        assert_eq!(r.d.verified("a/b", "Q4_K_M").unwrap().sha256, [sha(b"new file")]);
        r.asked();
        r.d.model("a/b", true, false);
        // The list is read anew (and what the model is, which the stand-in never said).
        assert_eq!(r.asked(), ["https://huggingface.co/api/models/a/b/tree/main?recursive=true", "https://huggingface.co/api/models/a/b"], "the list is read anew");
    }

    /// 18 Dec 2026: what the app remembers is about the files it checked: when the version's
    /// fingerprints are others now, that version isn't "here"; a kept reading counts only with Hugging
    /// Face's own list.
    #[test]
    fn a_check_counts_only_for_the_fingerprints_it_was_about() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f.gguf");
        std::fs::write(&p, b"one").unwrap();
        let list = Arc::new(Mutex::new(sha(b"one")));
        let l = Arc::clone(&list);
        let r = rig(
            move |_| {
                let h = l.lock().unwrap().clone();
                ok(&serde_json::json!([{"type":"file","oid":"0".repeat(40),"size":3,"lfs":{"oid":h,"size":3},"path":"m-Q4_K_M.gguf"}]).to_string())
            },
            none,
        );
        r.d.model("a/b", true, false);
        assert_eq!(r.d.check_files("a/b", "Q4_K_M", std::slice::from_ref(&p), &mut |_, _| {}, &AtomicBool::new(false)).state, FileState::Done);
        assert!(r.d.model("a/b", true, false).versions[0].here);
        // The publisher changed it; the list is read again (it is kept for half an hour).
        *list.lock().unwrap() = sha(b"two");
        r.d.files.lock().unwrap().clear();
        assert!(!r.d.model("a/b", true, false).versions[0].here);
        assert!(r.d.verified("a/b", "Q4_K_M").is_none(), "forgotten, not just hidden");

        // A file in the cache whose reading the app kept: "here" only with Hugging Face's own list.
        let commit = "c".repeat(40);
        let (hub, snap) = cache(&[("m-Q4_K_M.gguf", b"kept")], &commit);
        weights::default_cache().unwrap().put(&weights::file_key(&snap.join("m-Q4_K_M.gguf")).unwrap(), &sha(b"kept"));
        let pf = serde_json::json!({"repoId":"a/b","seeders":1,"quant":"0298326ff663d71b9399b38db1b9266d","files":[{"path":"m-Q4_K_M.gguf","sha256":sha(b"kept")}]}).to_string();
        let mut r = rig(|_| Err(NetError::Unreachable), move |_| ok(&pf));
        Arc::get_mut(&mut r.d).unwrap().hub = Some(hub.path().into());
        let m = r.d.model("a/b", true, true);
        assert_eq!(m.hf, Answer::Unreachable);
        assert!(!m.versions[0].here, "Pirate Face's word for the fingerprint isn't Hugging Face's");
    }

    #[test]
    fn a_file_that_cannot_be_compared_is_not_accepted() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f.gguf");
        std::fs::write(&p, b"x").unwrap();
        let list = serde_json::json!([{"type":"file","oid":"0".repeat(40),"size":1,"lfs":{"oid":sha(b"x"),"size":1},"path":"m-Q4_K_M.gguf"}]).to_string();
        for (status, body, words) in [(404, "", "doesn't list this model, so"), (401, "", "only to accounts that accepted its licence"), (500, "", "Couldn't reach Hugging Face"), (200, "<html>", "couldn't read"), (200, "[]", "doesn't publish a fingerprint")] {
            let l = list.clone();
            let r = rig(move |u| if u.contains("paths-info") { Ok((status, body.to_string())) } else { ok(&l) }, none);
            r.d.model("a/b", true, false);
            let c = r.d.check_files("a/b", "Q4_K_M", std::slice::from_ref(&p), &mut |_, _| {}, &AtomicBool::new(false));
            assert_eq!(c.state, FileState::Failed, "{status}");
            assert!(c.why.contains(words), "{}", c.why);
            assert!(r.d.verified("a/b", "Q4_K_M").is_none());
        }
    }

    #[test]
    fn one_job_at_a_time_for_a_version_and_it_can_be_cancelled() {
        let r = rig(none, none);
        let run = r.d.begin("A/b", "Q4_K_M").unwrap();
        assert!(r.d.begin("a/B", "Q4_K_M").is_none(), "the same model, whatever the case");
        assert!(r.d.begin("a/b", "Q8_0").is_some());
        assert!(r.d.cancel("a/b", "Q4_K_M") && run.cancel.load(Ordering::SeqCst));
        drop(run);
        assert!(!r.d.cancel("a/b", "Q4_K_M"));
        assert!(r.d.begin("a/b", "Q4_K_M").is_some());
    }

    #[test]
    fn the_ollama_name_and_the_source_come_from_the_repository_and_version() {
        assert_eq!(ollama_name(R05, "Q4_K_M").as_deref(), Some("hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M"));
        assert_eq!(source_link(R05, "Q4_K_M").as_deref(), Some("hf-ollama:Qwen/Qwen2.5-0.5B-Instruct-GGUF@Q4_K_M"));
        for (r, v) in [("../x", "Q4"), ("a/b", "Q4 K"), ("a/b", "../x"), ("a/b", ""), ("a/b:c", "Q4"), ("a/b", "-x"), ("a/b", "x.gguf")] {
            assert_eq!(ollama_name(r, v), None, "{r} {v}");
        }
    }

    /// By hand: one search, one lookup and one version's link, through the app's own transport. The
    /// link is checked, never opened.
    #[test]
    #[ignore = "asks pirateface.co"]
    fn live_pirate_face_answers_a_search_a_lookup_and_a_link() {
        let d = Discover::new(Arc::new(|_: &Request| Err(NetError::Unreachable)), Arc::new(pirateface::https_transport), Box::new(|| true));
        let s = d.search_pf("qwen2.5 gguf");
        println!("search: {:?}, {} rows, first {:?}", s.state, s.rows.len(), s.rows.first());
        assert!(s.state == Answer::Ok && !s.rows.is_empty());
        let m = d.model(R05, false, true);
        println!("model: {:?} {:?}", m.pf, m.versions.iter().map(|v| (&v.id, v.seeders)).collect::<Vec<_>>());
        assert_eq!(m.pf, Answer::Ok);
        assert!(matches!(d.magnet(R05, "Q8_0"), MagnetAnswer::Ok(_)));
    }

    /// Search words are never logged: nothing in this file (or the Ollama import) writes anywhere.
    #[test]
    fn nothing_here_is_logged() {
        for (name, src) in [("discover.rs", include_str!("discover.rs")), ("ollama_import.rs", include_str!("ollama_import.rs"))] {
            let code = &src[..src.find("\n#[cfg(test)]\nmod tests").expect("tests")];
            for w in ["println!", "eprint", "print!", "tracing", "log::", "dbg!", "warn!(", "info!(", "debug!("] {
                assert!(!code.contains(w), "{name}: {w}");
            }
        }
    }
}
