// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! "Weights match the published file": whether a model's file on this computer is the exact file
//! its publisher put out (design: `docs/plans-2026-12-09/weights-match-design.md`; the UI contract:
//! `docs/plans-2026-12-09/weights-match-contract.md`).
//!
//! * [`locate`] finds the model's files on this disk and where they came from (an Ollama manifest,
//!   a Hugging Face cache snapshot, an LM Studio folder, which is only a guess). It asks the engine
//!   on this computer only.
//! * [`lookup`] asks the publisher for the published fingerprints, through an injected transport:
//!   `registry.ollama.ai` for Ollama models, `huggingface.co` for Hugging Face ones. Only the model's
//!   public name (and a version and file names from the publisher's own listing) is sent.
//! * [`compare`] decides the label from the two, reading the local file once ([`crate::weights`]'s
//!   shared cache) so a damaged copy is caught.
//! * [`Checker`] ties them together for the app, with the published answers kept in
//!   `~/.openhydra/weights-published.json`.
//!
//! **Display only**, with one exception. Nothing that decides trust, routing, reputation, credits,
//! scoring or the model-info reply reads anything from this module (tests in `tests` below scan
//! those files). The exception (run 3 follow-up, 11 Dec): whether an Ollama model's source, read from
//! its name, is stated as found on cards and in adverts follows [`published_evidence`], through
//! `model_source` only. The fingerprint that travels stays [`crate::adapter::DetectedModel`]'s
//! `weight_digest`, worked out exactly as before.
//!
//! The settings file of a folder model (`config.json`) is a git file on Hugging Face, published by
//! its git SHA-1; this build has no SHA-1, so it isn't compared (the view says so).

use std::collections::HashSet;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::adapter::HttpClient;
use crate::weights::{self, HashStatus, Hasher, Priority};

/// The Ollama library's registry.
pub const OLLAMA_HOST: &str = "registry.ollama.ai";
/// Hugging Face (also where `hf.co/…` Ollama models come from; `hf.co` itself only redirects here).
pub const HF_HOST: &str = "huggingface.co";
/// The largest manifest read (real ones are under 1 KiB).
pub const MANIFEST_CAP: usize = 64 * 1024;
/// The largest `paths-info` answer read.
pub const PATHS_INFO_CAP: usize = 256 * 1024;
/// The whole request, redirects included.
pub const LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);
/// Redirects followed, each on the same host only.
pub const MAX_REDIRECTS: usize = 3;
/// A published answer for a tag or `main` is asked again after this long.
pub const RECHECK_AFTER_MS: u64 = 7 * 24 * 3600 * 1000;
/// A failed lookup is tried again automatically after this long.
pub const RETRY_AFTER_MS: u64 = 3600 * 1000;
/// The most answers kept.
pub const PUBLISHED_MAX: usize = 1024;
const PUBLISHED_FILE_MAX: u64 = 8 * 1024 * 1024;
const MAX_LAYERS: usize = 32;
pub const MAX_DIR_FILES: usize = 64;
const MAX_SNAPSHOTS: usize = 64;
const MAX_SNAPSHOT_ENTRIES: usize = 4096;
const ACCEPT_MANIFEST: &str = "application/vnd.docker.distribution.manifest.v2+json";
const MT_MODEL: &str = "application/vnd.ollama.image.model";
const MT_PROJECTOR: &str = "application/vnd.ollama.image.projector";

// ── Names ──

/// One part of an Ollama model name (host, namespace, model or tag), as Ollama allows them.
fn ollama_part_ok(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty() && b.len() <= 128 && b[0].is_ascii_alphanumeric() && b.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-')) && !s.contains("..")
}

/// One part of a Hugging Face repo id (`org` or `name`).
fn hf_part_ok(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty() && b.len() <= 96 && b[0].is_ascii_alphanumeric() && b.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-')) && !s.contains("..") && !s.contains("--")
}

/// A Hugging Face repo id: `org/name` (or a legacy `name`).
fn hf_repo_ok(s: &str) -> bool {
    let parts: Vec<&str> = s.split('/').collect();
    (1..=2).contains(&parts.len()) && parts.iter().all(|p| hf_part_ok(p))
}

/// A file's path inside a repo: plain segments only.
pub(crate) fn rel_path_ok(s: &str) -> bool {
    s.len() <= 256
        && s.split('/').all(|seg| {
            let b = seg.as_bytes();
            !b.is_empty() && (b[0].is_ascii_alphanumeric() || b[0] == b'_') && b.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-')) && !seg.contains("..")
        })
}

/// A Hugging Face revision: a 40-hex commit or a branch/tag name.
fn revision_ok(s: &str) -> bool {
    weights::is_hex(s, 40) || ollama_part_ok(s)
}

/// An Ollama model name, `[host/][namespace/]model[:tag]`, as `(host, namespace, model, tag)` with
/// Ollama's defaults (`registry.ollama.ai`, `library`, `latest`). `None` when any part isn't one.
pub fn parse_ollama_name(name: &str) -> Option<(String, String, String, String)> {
    let name = name.trim();
    let slash = name.rfind('/').map(|i| i + 1).unwrap_or(0);
    let (path, tag) = match name[slash..].find(':') {
        Some(i) => (&name[..slash + i], &name[slash + i + 1..]),
        None => (name, "latest"),
    };
    let parts: Vec<&str> = path.split('/').collect();
    let (host, ns, model) = match parts.as_slice() {
        [m] => (OLLAMA_HOST, "library", *m),
        [n, m] => (OLLAMA_HOST, *n, *m),
        [h, n, m] => (*h, *n, *m),
        _ => return None,
    };
    [host, ns, model, tag].iter().all(|p| ollama_part_ok(p)).then(|| (host.to_string(), ns.to_string(), model.to_string(), tag.to_string()))
}

// ── Types ──

/// How a source's published fingerprints are asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Api {
    /// `GET https://<host>/v2/<name>/manifests/<tag>` (the Ollama registry, and Hugging Face for
    /// `hf.co/…` Ollama models).
    OllamaManifest,
    /// `POST https://huggingface.co/api/models/<repo>/paths-info/<revision>`.
    HfPathsInfo,
}

/// Where a model's file was published.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Source {
    pub api: Api,
    /// [`OLLAMA_HOST`] or [`HF_HOST`], never a host read from a file or an answer.
    pub host: String,
    /// `library/qwen2.5` (Ollama: namespace/model) or `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (a repo).
    pub name: String,
    /// A tag (`0.5b`), `main`, or a 40-hex commit.
    pub revision: String,
    /// True when the source is a guess (an LM Studio folder): it can then only say "matches".
    pub guessed: bool,
}

impl Source {
    fn publisher(&self) -> &'static str {
        if self.host == OLLAMA_HOST {
            "the Ollama library"
        } else {
            "Hugging Face"
        }
    }

    fn kind(&self) -> &'static str {
        if self.host == OLLAMA_HOST {
            "ollama"
        } else {
            "huggingface"
        }
    }

    /// A fixed version: its answer never changes.
    pub fn pinned(&self) -> bool {
        self.api == Api::HfPathsInfo && weights::is_hex(&self.revision, 40)
    }

    /// The model's published name in a sentence: `qwen2.5:0.5b`, `someone/model:tag`,
    /// `Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M` (an Ollama `hf.co` model), `Qwen/Repo`.
    fn name_words(&self) -> String {
        match self.api {
            Api::OllamaManifest => {
                let short = self.name.strip_prefix("library/").filter(|_| self.host == OLLAMA_HOST).unwrap_or(&self.name);
                format!("{short}:{}", self.revision)
            }
            Api::HfPathsInfo => self.name.clone(),
        }
    }
}

/// What a file is to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Weights,
    /// A vision part (Ollama's projector layer).
    Projector,
    /// A LoRA adapter.
    Adapter,
    /// The settings file of a folder model (`config.json`).
    Config,
}

impl Role {
    fn word(self) -> &'static str {
        match self {
            Role::Weights => "weights",
            Role::Projector => "vision part",
            Role::Adapter => "adapter",
            Role::Config => "settings",
        }
    }
}

/// One of the model's files on this computer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalFile {
    pub role: Role,
    /// The file's path inside its repo (Hugging Face), or its role word (Ollama).
    pub rel_name: String,
    /// Where to read it (inside the models folder; checked).
    pub path: PathBuf,
    pub size: u64,
    /// The fingerprint its name records (`sha256:<hex>`), when it has one: what the downloader
    /// checked it against. `None`: only a read tells.
    pub name_digest: Option<String>,
}

/// The largest settings file (`config.json`) whose git blob id is worked out. Settings files are a
/// few kilobytes; anything larger isn't compared (and the view says so).
pub const CONFIG_MAX_BYTES: u64 = 256 * 1024;

/// Hugging Face's id for a small (non-LFS) file: git's blob id, the SHA-1 of `"blob <length>\0"`
/// followed by the file's bytes, as lowercase hex.
///
/// SHA-1 is used here **only to match Hugging Face's own identifier** for a small text file (a
/// folder model's settings file); it is not a security check. Weights are always compared by
/// SHA-256. The bytes are hashed exactly as they are on disk (no line-ending or JSON
/// normalisation: a re-saved file is a different file).
pub fn git_blob_id(bytes: &[u8]) -> String {
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA1_FOR_LEGACY_USE_ONLY);
    ctx.update(format!("blob {}\0", bytes.len()).as_bytes());
    ctx.update(bytes);
    hex::encode(ctx.finish().as_ref())
}

/// Why a settings file wasn't compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigNote {
    /// Not on this computer.
    Missing,
    /// Larger than [`CONFIG_MAX_BYTES`].
    TooLarge,
}

impl ConfigNote {
    fn words(self) -> &'static str {
        match self {
            ConfigNote::Missing => "The settings file (config.json) wasn't compared: it isn't on this device.",
            ConfigNote::TooLarge => "The settings file (config.json) wasn't compared: it is larger than a settings file should be.",
        }
    }
}

/// The git blob id of the local settings file at `path`, read only when it is at most
/// [`CONFIG_MAX_BYTES`].
fn local_git_id(path: &Path) -> Result<String, Option<ConfigNote>> {
    // At most one byte past the cap is read, so a large file is never read whole.
    let mut bytes = Vec::new();
    std::fs::File::open(path).and_then(|f| f.take(CONFIG_MAX_BYTES + 1).read_to_end(&mut bytes)).map_err(|_| None)?;
    if bytes.len() as u64 > CONFIG_MAX_BYTES {
        return Err(Some(ConfigNote::TooLarge));
    }
    Ok(git_blob_id(&bytes))
}

/// Why a model can't be checked, found without asking anyone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhyNot {
    /// Where the file came from isn't known.
    UnknownSource,
    /// Its source isn't public (another registry).
    NotPublic,
    /// The engine doesn't say which file it runs.
    NoFile,
    /// The engine runs on another computer.
    Remote,
    /// The file can't be read here.
    Unreadable,
    /// The model files belong to another account (Ollama installed as a service on Linux keeps them
    /// in `/usr/share/ollama`, mode 0750, user `ollama`): this app may not open them.
    ServiceOwned,
    /// The engine didn't answer.
    EngineOff,
    /// The engine doesn't have the model any more.
    EngineLost,
}

/// A model's files on this computer and where they came from.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Located {
    pub files: Vec<LocalFile>,
    pub source: Option<Source>,
    pub why_not: Option<WhyNot>,
    /// A folder model (MLX, safetensors): the single fingerprint is the folder's combined value.
    pub folder: bool,
    /// Ollama's local manifest couldn't be read: only the weights are compared.
    pub fallback: bool,
    /// A folder model without its settings file (`config.json`) on this computer.
    pub config_missing: bool,
    /// Ollama's own record of the model (its layer fingerprints, from `/api/show`), kept only when
    /// the files can't be read because they belong to the Ollama service account
    /// ([`WhyNot::ServiceOwned`]): the check is then "by Ollama's record" (contract, Changed 11 Dec
    /// 2026). `None` whenever the files can be read: the real check runs and wins.
    pub record: Option<Vec<(Role, String)>>,
}

impl Located {
    /// The Hugging Face organisation this computer's copy came from, for its logo: the repository of
    /// a Hugging Face cache snapshot or a vLLM/SGLang repo id (`Qwen` of `Qwen/Qwen2.5-…`), or the
    /// organisation of an Ollama `hf.co/<org>/<repo>` model. `None` for an Ollama library model (the
    /// library is a registry, not a maker), a guessed source (an LM Studio folder), a legacy
    /// repo without an organisation, or no source.
    pub fn link_org(&self) -> Option<String> {
        let s = self.source.as_ref().filter(|s| !s.guessed && s.host == HF_HOST)?;
        let (org, _) = s.name.split_once('/')?;
        hf_part_ok(org).then(|| org.to_string())
    }

    /// Nothing found, for this reason.
    pub fn why(w: WhyNot) -> Self {
        Located { why_not: Some(w), ..Default::default() }
    }
}

/// One published file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PubFile {
    pub role: Role,
    /// Its path in the repo (Hugging Face); `None` for an Ollama layer.
    pub path: Option<String>,
    /// `sha256:<hex>` (an LFS file or an Ollama layer).
    pub sha256: Option<String>,
    /// The git SHA-1 (40 hex) of a git file on Hugging Face.
    pub git_oid: Option<String>,
    pub size: u64,
    /// False when the publisher's listing doesn't have the asked file.
    pub present: bool,
}

/// The publisher's fingerprints for a model.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PublishedSet {
    pub files: Vec<PubFile>,
}

/// Why an answer was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    TooLarge,
    NotJson,
    Wrong(&'static str),
}

// ── Parsing answers ──

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawManifest {
    schema_version: u32,
    layers: Vec<RawLayer>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawLayer {
    media_type: String,
    digest: String,
    size: u64,
}

/// An Ollama-style manifest (the Ollama registry's, Hugging Face's `/v2/…/manifests/<tag>`, or the
/// local copy): the weights layer (exactly one), and any vision-part and adapter layers. Template,
/// system, params and licence layers are text the engine applies, not weights: left out.
pub fn parse_ollama_manifest(bytes: &[u8]) -> Result<PublishedSet, ParseError> {
    if bytes.len() > MANIFEST_CAP {
        return Err(ParseError::TooLarge);
    }
    let m: RawManifest = serde_json::from_slice(bytes).map_err(|e| if e.is_syntax() || e.is_eof() { ParseError::NotJson } else { ParseError::Wrong("manifest fields") })?;
    if m.schema_version != 2 {
        return Err(ParseError::Wrong("schemaVersion"));
    }
    if m.layers.len() > MAX_LAYERS {
        return Err(ParseError::Wrong("too many layers"));
    }
    let mut files = Vec::new();
    for l in &m.layers {
        let digest = l
            .digest
            .strip_prefix("sha256:")
            .filter(|h| weights::is_hex(h, 64))
            .map(|h| format!("sha256:{h}"))
            .ok_or(ParseError::Wrong("layer digest"))?;
        let role = if l.media_type == MT_MODEL {
            Role::Weights
        } else if l.media_type == MT_PROJECTOR {
            Role::Projector
        } else if l.media_type.starts_with("application/vnd.ollama.image.") && l.media_type.ends_with(".adapter") {
            Role::Adapter
        } else {
            continue;
        };
        files.push(PubFile { role, path: None, sha256: Some(digest), git_oid: None, size: l.size, present: true });
    }
    if files.iter().filter(|f| f.role == Role::Weights).count() != 1 {
        return Err(ParseError::Wrong("not exactly one weights layer"));
    }
    Ok(PublishedSet { files })
}

#[derive(Deserialize)]
struct RawPath {
    #[serde(rename = "type")]
    kind: String,
    oid: String,
    size: u64,
    #[serde(default)]
    lfs: Option<RawLfs>,
    path: String,
}

#[derive(Deserialize)]
struct RawLfs {
    oid: String,
    size: u64,
}

/// Hugging Face's `paths-info` answer for the files `asked`, in that order. Every entry must be an
/// asked file, once, of type `file`, with a 40-hex git id and (LFS files) a 64-hex SHA-256 of the
/// same size. An asked file the answer doesn't have is kept with `present: false`.
pub fn parse_hf_paths_info(bytes: &[u8], asked: &[String]) -> Result<PublishedSet, ParseError> {
    if bytes.len() > PATHS_INFO_CAP {
        return Err(ParseError::TooLarge);
    }
    let entries: Vec<RawPath> = serde_json::from_slice(bytes).map_err(|e| if e.is_syntax() || e.is_eof() { ParseError::NotJson } else { ParseError::Wrong("paths-info fields") })?;
    let mut found: Vec<Option<PubFile>> = vec![None; asked.len()];
    for e in entries {
        let Some(i) = asked.iter().position(|a| *a == e.path) else { return Err(ParseError::Wrong("a path not asked for")) };
        if found[i].is_some() {
            return Err(ParseError::Wrong("a path twice"));
        }
        if e.kind != "file" {
            return Err(ParseError::Wrong("not a file"));
        }
        if !weights::is_hex(&e.oid, 40) {
            return Err(ParseError::Wrong("git oid"));
        }
        let sha256 = match &e.lfs {
            Some(l) if weights::is_hex(&l.oid, 64) && l.size == e.size => Some(format!("sha256:{}", l.oid)),
            Some(_) => return Err(ParseError::Wrong("lfs oid")),
            None => None,
        };
        let role = if e.path.rsplit('/').next() == Some("config.json") { Role::Config } else { Role::Weights };
        found[i] = Some(PubFile { role, path: Some(e.path), sha256, git_oid: Some(e.oid), size: e.size, present: true });
    }
    Ok(PublishedSet {
        files: found
            .into_iter()
            .zip(asked)
            .map(|(f, a)| f.unwrap_or(PubFile { role: Role::Weights, path: Some(a.clone()), sha256: None, git_oid: None, size: 0, present: false }))
            .collect(),
    })
}

// ── Asking the publisher ──

/// One request to a publisher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub url: String,
    pub accept: Option<&'static str>,
    /// A form body (`POST`); `None` for a `GET`.
    pub form: Option<String>,
    /// The most bytes of the answer read.
    pub cap: usize,
}

/// Why a request got no answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetError {
    Unreachable,
    TooLarge,
    /// A redirect to another host (refused).
    OffHost,
}

/// Sends a request: the status and at most `cap` bytes of the body.
pub type Transport = dyn Fn(&Request) -> Result<(u16, Vec<u8>), NetError> + Send + Sync;

/// What the publisher said.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Lookup {
    Published { set: PublishedSet },
    NotListed,
    NotPublic,
    Unreachable,
    BadAnswer,
}

/// The request for `source`'s fingerprints of `files` (Hugging Face paths; unused for manifests),
/// built from checked names only. `None` when anything isn't a valid name.
pub fn request_for(source: &Source, files: &[String]) -> Option<Request> {
    match source.api {
        Api::OllamaManifest => {
            let (ns, model) = source.name.split_once('/')?;
            let ok = match source.host.as_str() {
                OLLAMA_HOST => ollama_part_ok(ns) && ollama_part_ok(model),
                HF_HOST => hf_part_ok(ns) && hf_part_ok(model),
                _ => false,
            };
            (ok && ollama_part_ok(&source.revision)).then(|| Request {
                url: format!("https://{}/v2/{ns}/{model}/manifests/{}", source.host, source.revision),
                accept: Some(ACCEPT_MANIFEST),
                form: None,
                cap: MANIFEST_CAP,
            })
        }
        Api::HfPathsInfo => {
            if source.host != HF_HOST || !hf_repo_ok(&source.name) || !revision_ok(&source.revision) || files.is_empty() || files.len() > MAX_DIR_FILES || !files.iter().all(|f| rel_path_ok(f)) {
                return None;
            }
            let mut form = reqwest::Url::parse("https://form.invalid/").ok()?;
            {
                let mut q = form.query_pairs_mut();
                for f in files {
                    q.append_pair("paths", f);
                }
            }
            Some(Request {
                url: format!("https://{HF_HOST}/api/models/{}/paths-info/{}", source.name, source.revision),
                accept: Some("application/json"),
                form: form.query().map(str::to_string),
                cap: PATHS_INFO_CAP,
            })
        }
    }
}

/// Ask the publisher of `source` for the fingerprints of `files` (Hugging Face paths), through
/// `get`. Never more than one request.
pub fn lookup(source: &Source, files: &[String], get: &Transport) -> Lookup {
    let Some(req) = request_for(source, files) else { return Lookup::BadAnswer };
    let (status, body) = match get(&req) {
        Ok(r) => r,
        Err(NetError::TooLarge) => return Lookup::BadAnswer,
        Err(_) => return Lookup::Unreachable,
    };
    if body.len() > req.cap {
        return Lookup::BadAnswer;
    }
    match (status, source.api) {
        (200, Api::OllamaManifest) => parse_ollama_manifest(&body).map(|set| Lookup::Published { set }).unwrap_or(Lookup::BadAnswer),
        (200, Api::HfPathsInfo) => parse_hf_paths_info(&body, files).map(|set| Lookup::Published { set }).unwrap_or(Lookup::BadAnswer),
        (401, _) => Lookup::NotPublic,
        (404, Api::OllamaManifest) if source.host == OLLAMA_HOST => {
            // Only the registry's own "unknown" answer: a 404 page from anything else isn't one.
            let unknown = serde_json::from_slice::<serde_json::Value>(&body)
                .ok()
                .and_then(|v| v.get("errors")?.as_array().cloned())
                .is_some_and(|errs| errs.iter().any(|e| matches!(e.get("code").and_then(|c| c.as_str()), Some("MANIFEST_UNKNOWN" | "NAME_UNKNOWN"))));
            if unknown {
                Lookup::NotListed
            } else {
                Lookup::Unreachable
            }
        }
        (404, _) => Lookup::NotListed,
        _ => Lookup::Unreachable,
    }
}

/// The app's transport: https to [`OLLAMA_HOST`] or [`HF_HOST`] only, at most [`MAX_REDIRECTS`]
/// redirects each on the same host, [`LOOKUP_TIMEOUT`] for the whole request, the app's user agent,
/// no cookies, never an `Authorization` header, at most `cap` bytes read.
pub fn https_transport(req: &Request) -> Result<(u16, Vec<u8>), NetError> {
    let url = reqwest::Url::parse(&req.url).map_err(|_| NetError::Unreachable)?;
    if url.scheme() != "https" || url.port().is_some() || !matches!(url.host_str(), Some(OLLAMA_HOST | HF_HOST)) || !url.username().is_empty() {
        return Err(NetError::Unreachable);
    }
    send(req, url, true, LOOKUP_TIMEOUT)
}

pub(crate) fn send(req: &Request, url: reqwest::Url, https_only: bool, timeout: Duration) -> Result<(u16, Vec<u8>), NetError> {
    let client = reqwest::blocking::Client::builder()
        .redirect(crate::web_search::same_host_redirects(url.clone(), MAX_REDIRECTS))
        .https_only(https_only)
        .user_agent(concat!("openhydra-agent/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(5).min(timeout))
        .timeout(timeout)
        .build()
        .map_err(|_| NetError::Unreachable)?;
    let mut rb = match &req.form {
        Some(form) => client.post(url).header(reqwest::header::CONTENT_TYPE, "application/x-www-form-urlencoded").body(form.clone()),
        None => client.get(url),
    };
    if let Some(a) = req.accept {
        rb = rb.header(reqwest::header::ACCEPT, a);
    }
    let until = std::time::Instant::now() + timeout;
    let resp = rb.send().map_err(|e| if crate::web_search::is_off_host(&e) { NetError::OffHost } else { NetError::Unreachable })?;
    let status = resp.status().as_u16();
    Ok((status, read_body(resp, req.cap, until)?))
}

/// At most `cap` bytes of an answer, read by `until`. The client's own limit starts again at every read
/// of the body (reqwest 0.12 blocking), so an answer that drips in a byte at a time would never end
/// (18 Dec 2026); this one ends one read after `until` at the latest.
pub(crate) fn read_body(mut from: impl Read, cap: usize, until: std::time::Instant) -> Result<Vec<u8>, NetError> {
    let mut body = Vec::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        if std::time::Instant::now() > until {
            return Err(NetError::Unreachable);
        }
        let n = from.read(&mut buf).map_err(|_| NetError::Unreachable)?;
        if n == 0 {
            return Ok(body);
        }
        body.extend_from_slice(&buf[..n]);
        if body.len() > cap {
            return Err(NetError::TooLarge);
        }
    }
}

// ── Finding the files ──

pub(crate) fn is_local(base_url: &str) -> bool {
    reqwest::Url::parse(base_url).ok().and_then(|u| u.host_str().map(str::to_ascii_lowercase)).is_some_and(|h| matches!(h.as_str(), "127.0.0.1" | "localhost" | "[::1]" | "::1"))
}

fn is_not_found(e: &crate::adapter::AdapterError) -> bool {
    let s = e.to_string().to_ascii_lowercase();
    s.contains("404") || s.contains("not found")
}

/// Find `model`'s files for the engine labelled `engine` (as `detect` labels them) at `base_url`,
/// asking that engine only (never an outside service).
pub fn locate<H: HttpClient>(http: &H, engine: &str, base_url: &str, model: &str) -> Located {
    let base = base_url.trim_end_matches('/');
    if !matches!(engine, "ollama" | "llama.cpp" | "lm-studio" | "vllm" | "sglang") {
        return Located::why(WhyNot::NoFile);
    }
    if !is_local(base) {
        return Located::why(WhyNot::Remote);
    }
    match engine {
        "ollama" => {
            let body = serde_json::json!({ "model": model }).to_string();
            let show = match http.post_json(&format!("{base}/api/show"), &body) {
                Ok(s) => s,
                Err(e) if is_not_found(&e) => return Located::why(WhyNot::EngineLost),
                Err(_) => return Located::why(WhyNot::EngineOff),
            };
            let v: serde_json::Value = serde_json::from_str(&show).unwrap_or_default();
            let blob = v["modelfile"]
                .as_str()
                .unwrap_or("")
                .lines()
                .filter_map(|l| l.trim().strip_prefix("FROM "))
                .map(|p| PathBuf::from(p.trim()))
                .find(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("sha256-")));
            match blob {
                Some(b) => {
                    let mut l = locate_ollama(model, &b);
                    // The files belong to the Ollama service account: what Ollama itself records
                    // of the model is all there is to go on.
                    if l.why_not == Some(WhyNot::ServiceOwned) {
                        l.record = v["modelfile"].as_str().and_then(ollama_record);
                    }
                    l
                }
                None => Located::why(WhyNot::Unreadable),
            }
        }
        "llama.cpp" => {
            let props = match http.get(&format!("{base}/props")) {
                Ok(p) => p,
                Err(_) => return Located::why(WhyNot::EngineOff),
            };
            let v: serde_json::Value = serde_json::from_str(&props).unwrap_or_default();
            match v["model_path"].as_str().filter(|p| !p.is_empty()) {
                Some(p) => locate_path(Path::new(p), None),
                None => Located::why(WhyNot::NoFile),
            }
        }
        "lm-studio" => match crate::lmstudio::weights_path(model) {
            Some(p) => locate_path(&p, crate::lmstudio::models_root()),
            None => Located::why(WhyNot::NoFile),
        },
        _ => {
            // vLLM / SGLang: `/v1/models` `root` is the `--model` value: a path or a repo id.
            let models = match http.get(&format!("{base}/v1/models")) {
                Ok(m) => m,
                Err(_) => return Located::why(WhyNot::EngineOff),
            };
            let v: serde_json::Value = serde_json::from_str(&models).unwrap_or_default();
            let Some(entry) = v["data"].as_array().and_then(|d| d.iter().find(|e| e["id"].as_str() == Some(model))) else {
                return Located::why(WhyNot::EngineLost);
            };
            let Some(root) = entry["root"].as_str().filter(|r| !r.is_empty()) else { return Located::why(WhyNot::NoFile) };
            if Path::new(root).is_absolute() {
                locate_path(Path::new(root), None)
            } else if hf_repo_ok(root) && root.contains('/') {
                locate_repo_main(root, &hf_cache_root())
            } else {
                Located::why(WhyNot::NoFile)
            }
        }
    }
}

/// [`locate`] against the engine labelled `engine` at its standard address on this computer
/// ([`crate::detect::engine_url`]).
pub fn locate_local(engine: &str, model: &str) -> Located {
    let url = crate::detect::engine_url(engine).unwrap_or("");
    match crate::http::ReqwestClient::with_connect_timeout(Duration::from_secs(1)) {
        Ok(c) => locate(&c, engine, url, model),
        Err(_) => Located::why(WhyNot::EngineOff),
    }
}

/// The Hugging Face cache folder: `HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`.
pub fn hf_cache_root() -> PathBuf {
    if let Some(c) = std::env::var_os("HF_HUB_CACHE").filter(|v| !v.is_empty()) {
        return PathBuf::from(c);
    }
    if let Some(h) = std::env::var_os("HF_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(h).join("hub");
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_default();
    home.join(".cache").join("huggingface").join("hub")
}

/// A repo id served from the local cache: the snapshot its `refs/main` names (the engine's
/// `--revision` isn't reported, so only that one can be identified).
fn locate_repo_main(repo: &str, cache_root: &Path) -> Located {
    let repo_dir = cache_root.join(format!("models--{}", repo.replace('/', "--")));
    let commit = read_capped(&repo_dir.join("refs").join("main"), 64).and_then(|b| String::from_utf8(b).ok()).map(|s| s.trim().to_string());
    match commit.filter(|c| weights::is_hex(c, 40)) {
        Some(c) => locate_path(&repo_dir.join("snapshots").join(c), None),
        None => Located::why(WhyNot::Unreadable),
    }
}

/// At most `cap` bytes of the regular file at `path` (not a link), or `None`.
fn read_capped(path: &Path, cap: usize) -> Option<Vec<u8>> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if !meta.is_file() || meta.len() > cap as u64 {
        return None;
    }
    let mut out = Vec::new();
    std::fs::File::open(path).ok()?.take(cap as u64 + 1).read_to_end(&mut out).ok()?;
    (out.len() <= cap).then_some(out)
}

/// The canonical form of `path` when it is a regular file inside `root` (already canonical).
fn contained_file(path: &Path, root: &Path) -> Option<(PathBuf, u64)> {
    let c = std::fs::canonicalize(path).ok()?;
    let meta = std::fs::metadata(&c).ok()?;
    (c.starts_with(root) && meta.is_file()).then_some((c, meta.len()))
}

/// An Ollama model whose weights are the blob at `blob` (from its Modelfile's `FROM`): its files
/// from the local manifest, and the registry it came from.
pub fn locate_ollama(model: &str, blob: &Path) -> Located {
    let Some(hex) = blob.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix("sha256-")).filter(|h| weights::is_hex(h, 64)).map(str::to_string) else {
        return Located::why(WhyNot::Unreadable);
    };
    let Some(root) = blob.parent().filter(|p| p.file_name().is_some_and(|n| n == "blobs")).and_then(Path::parent) else {
        return Located::why(WhyNot::Unreadable);
    };
    // Where it came from is in its name: known even when its files can't be read (Linux run 10 Dec,
    // B3: the logo and "Where it came from" were lost with the check). The check asks for the
    // published file under that name; as a statement of where the files came from it is only a guess
    // (run 3, 11 Dec): see `model_source::link_of`.
    let Some((host, ns, name, tag)) = parse_ollama_name(model) else { return Located::why(WhyNot::UnknownSource) };
    let source = match host.as_str() {
        OLLAMA_HOST => Source { api: Api::OllamaManifest, host: OLLAMA_HOST.into(), name: format!("{ns}/{name}"), revision: tag.clone(), guessed: false },
        "hf.co" | HF_HOST if hf_part_ok(&ns) && hf_part_ok(&name) => Source { api: Api::OllamaManifest, host: HF_HOST.into(), name: format!("{ns}/{name}"), revision: tag.clone(), guessed: false },
        _ => return Located::why(WhyNot::NotPublic),
    };
    let unreadable = |at: &Path| Located { source: Some(source.clone()), ..Located::why(if permission_denied(at) { WhyNot::ServiceOwned } else { WhyNot::Unreadable }) };
    let Ok(canon_root) = std::fs::canonicalize(root) else { return unreadable(root) };
    let file_for = |role: Role, digest: &str| -> Option<LocalFile> {
        let h = digest.strip_prefix("sha256:")?;
        let (path, size) = contained_file(&canon_root.join("blobs").join(format!("sha256-{h}")), &canon_root)?;
        Some(LocalFile { role, rel_name: role.word().into(), path, size, name_digest: Some(digest.to_string()) })
    };
    let manifest_path = root.join("manifests").join(&host).join(&ns).join(&name).join(&tag);
    let manifest = read_capped(&manifest_path, MANIFEST_CAP)
        .filter(|_| std::fs::canonicalize(&manifest_path).is_ok_and(|c| c.starts_with(&canon_root)))
        .and_then(|b| parse_ollama_manifest(&b).ok())
        .filter(|set| set.files.iter().any(|f| f.role == Role::Weights && f.sha256.as_deref() == Some(&format!("sha256:{hex}"))));
    let (files, fallback) = match manifest {
        Some(set) => {
            let files: Option<Vec<LocalFile>> = set.files.iter().map(|f| file_for(f.role, f.sha256.as_deref().unwrap_or(""))).collect();
            match files {
                Some(f) => (f, false),
                None => return unreadable(blob),
            }
        }
        // The manifest can't be read (a service install's folder): the weights alone, by the blob's name.
        None => match file_for(Role::Weights, &format!("sha256:{hex}")) {
            Some(f) => (vec![f], true),
            None => return unreadable(blob),
        },
    };
    Located { files, source: Some(source), why_not: None, folder: false, fallback, config_missing: false, record: None }
}

/// Whether `path` (or the folder on the way to it) may not be opened by this account.
fn permission_denied(path: &Path) -> bool {
    matches!(std::fs::metadata(path), Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied)
}

/// Ollama's own record of a model, from the Modelfile its `/api/show` returns: the fingerprint in
/// each blob's name (`…/blobs/sha256-<64 hex>`, which Ollama checked when it downloaded it). The
/// first blob `FROM` is the weights, a later blob `FROM` a vision part (Ollama writes the model,
/// then its adapters, then its projectors), a blob `ADAPTER` an adapter. Nothing is read from disk.
/// `None` without a weights blob.
pub fn ollama_record(modelfile: &str) -> Option<Vec<(Role, String)>> {
    let blob = |path: &str| {
        let name = path.trim().rsplit(['/', '\\']).next()?;
        name.strip_prefix("sha256-").filter(|h| weights::is_hex(h, 64)).map(|h| format!("sha256:{h}"))
    };
    let mut out: Vec<(Role, String)> = Vec::new();
    for line in modelfile.lines().map(str::trim) {
        let (role, path) = if let Some(p) = line.strip_prefix("FROM ") {
            (if out.iter().any(|(r, _)| *r == Role::Weights) { Role::Projector } else { Role::Weights }, p)
        } else if let Some(p) = line.strip_prefix("ADAPTER ") {
            (Role::Adapter, p)
        } else {
            continue;
        };
        if let Some(d) = blob(path) {
            out.push((role, d));
        }
        if out.len() > MAX_LAYERS {
            return None;
        }
    }
    out.iter().any(|(r, _)| *r == Role::Weights).then_some(out)
}

/// What the person can do so the app can read the files itself.
fn service_owned_todo() -> &'static str {
    if cfg!(target_os = "linux") {
        "To let it check the file itself, add your account to the ollama group (sudo usermod -aG ollama $USER), then sign out and back in."
    } else {
        "To let it check the file itself, give your account permission to read Ollama's model folder."
    }
}

/// Whether `loc` is checked by Ollama's record: its files belong to the Ollama service account and
/// Ollama's record of it is known.
fn by_record(loc: &Located) -> bool {
    loc.why_not == Some(WhyNot::ServiceOwned) && loc.record.is_some() && loc.source.is_some()
}

/// Ollama's record against the publisher's `set`, role by role: the same fingerprints, as many of
/// each. One row per recorded layer, then one per published layer the record lacks.
fn compare_record(record: &[(Role, String)], set: &PublishedSet) -> Compared {
    let mut used = vec![false; set.files.len()];
    let mut rows = Vec::new();
    let mut same_all = true;
    for (role, digest) in record {
        let hit = (0..set.files.len()).find(|&j| !used[j] && set.files[j].role == *role && set.files[j].present && set.files[j].sha256.as_deref() == Some(digest.as_str()));
        let other = hit.or_else(|| (0..set.files.len()).find(|&j| !used[j] && set.files[j].role == *role && set.files[j].present));
        if let Some(j) = other {
            used[j] = true;
        }
        same_all &= hit.is_some();
        rows.push(FileRow { name: role.word().into(), role: *role, size: 0, local: Some(digest.clone()), published: other.and_then(|j| set.files[j].sha256.clone()), same: Some(hit.is_some()), id_kind: IdKind::Sha256 });
    }
    for (_, p) in set.files.iter().enumerate().filter(|(j, p)| !used[*j] && p.present && p.role != Role::Config) {
        same_all = false;
        rows.push(FileRow { name: p.role.word().into(), role: p.role, size: 0, local: None, published: p.sha256.clone(), same: Some(false), id_kind: IdKind::Sha256 });
    }
    Compared { state: if same_all { State::RecordMatches } else { State::RecordDiffers }, rows, need: Vec::new(), progress: (0, 0), config_note: None }
}

/// What the page says for model files that belong to another account, and what the person can do.
fn service_owned_line() -> String {
    let todo = if cfg!(target_os = "linux") {
        "To let it check them, add your account to the ollama group (sudo usermod -aG ollama $USER), then sign out and back in."
    } else {
        "To let it check them, give your account permission to read Ollama's model folder."
    };
    format!("The model files belong to the Ollama service account, so this app can't read them. {todo}")
}

/// A model file or folder at `path`: from a Hugging Face cache snapshot, also through a link to it
/// (reliable source), an LM Studio folder under `lmstudio_root` (a guessed source, unless its
/// fingerprint is that of a file in the Hugging Face cache), or anywhere else (unknown source).
pub fn locate_path(path: &Path, lmstudio_root: Option<PathBuf>) -> Located {
    locate_path_in(path, lmstudio_root, &hf_cache_root, &weights::default_cache)
}

fn locate_path_in(path: &Path, lmstudio_root: Option<PathBuf>, hub: &dyn Fn() -> PathBuf, hashes: &dyn Fn() -> Option<weights::HashCache>) -> Located {
    if !path.is_absolute() || path.components().any(|c| matches!(c, Component::ParentDir | Component::CurDir)) {
        return Located::why(WhyNot::Unreadable);
    }
    if let Some(l) = locate_hf_cache(path) {
        return l;
    }
    // A link into that cache, as `lms import --symbolic-link` makes: the file is the cache's.
    let real = std::fs::canonicalize(path).ok().filter(|r| r != path);
    if let Some(l) = real.and_then(|r| locate_hf_cache(&r)).filter(|l| l.why_not.is_none()) {
        return l;
    }
    if let Some(l) = lmstudio_root.and_then(|root| locate_lmstudio(path, &root)) {
        return hashes().and_then(|h| cached_twin(&l, &hub(), &h)).unwrap_or(l);
    }
    Located::why(WhyNot::UnknownSource)
}

/// The most repositories of the Hugging Face cache looked at by [`cached_twin`].
const MAX_REPOS: usize = 4096;

/// `l`, a model file guessed from its folder, with the source of the file in the Hugging Face cache
/// `hub` that has the same fingerprint: a hard link or a copy of it, which is all Windows makes
/// without developer mode, and which points nowhere. Only with fingerprints this computer knows
/// already (nothing is read here). The folder's own repository first; of several others, none.
fn cached_twin(l: &Located, hub: &Path, hashes: &weights::HashCache) -> Option<Located> {
    let guess = l.source.as_ref().filter(|s| s.guessed && l.why_not.is_none() && !l.folder)?;
    let hub = std::fs::canonicalize(hub).ok()?;
    let repo_of = |dir: &str| dir.strip_prefix("models--").map(|r| r.replace("--", "/")).filter(|r| hf_repo_ok(r) && r.contains('/'));
    // Where each file is in the cache: repository, commit, path in it.
    let mut places: Option<Vec<(String, String)>> = None;
    let mut names: Vec<Vec<(String, String, String)>> = Vec::new();
    for f in &l.files {
        let hex = hashes.get(&weights::file_key(&f.path).ok()?)?;
        let mut at: Vec<(String, String, String)> = Vec::new();
        for e in std::fs::read_dir(&hub).ok()?.take(MAX_REPOS).flatten() {
            let Some(repo) = e.file_name().to_str().and_then(repo_of) else { continue };
            if e.path().join("blobs").join(&hex).exists() {
                at.extend(find_snapshot_entry(&e.path(), &hex).map(|(commit, rel)| (repo, commit, rel)));
            }
        }
        // Windows keeps the files themselves in `snapshots`: found by the fingerprint kept for them.
        for p in hashes.files_with(&hex) {
            let parts = p.strip_prefix(&hub).map(normal_parts).unwrap_or_default();
            if let [dir, snapshots, commit, rel @ ..] = parts.as_slice() {
                if let (Some(repo), "snapshots", true, false) = (repo_of(dir), snapshots.as_str(), weights::is_hex(commit, 40), rel.is_empty()) {
                    at.push((repo, commit.clone(), rel.join("/")));
                }
            }
        }
        let here: Vec<(String, String)> = at.iter().map(|(r, c, _)| (r.clone(), c.clone())).collect();
        places = Some(match places {
            None => here,
            Some(all) => all.into_iter().filter(|p| here.contains(p)).collect(),
        });
        names.push(at);
    }
    let mut places = places?;
    places.sort();
    places.dedup();
    let main = |repo: &str| read_capped(&hub.join(format!("models--{}", repo.replace('/', "--"))).join("refs").join("main"), 64).and_then(|b| String::from_utf8(b).ok()).map(|s| s.trim().to_string());
    // The main version first, then any.
    places.sort_by_key(|(r, c)| main(r).as_ref() != Some(c));
    let own = places.iter().find(|(r, _)| r.eq_ignore_ascii_case(&guess.name));
    let (repo, commit) = own.or_else(|| places.first().filter(|(r, _)| places.iter().all(|(o, _)| o == r)))?.clone();
    let files: Vec<LocalFile> = l
        .files
        .iter()
        .zip(&names)
        .map(|(f, at)| at.iter().find(|(r, c, _)| *r == repo && *c == commit).map(|(_, _, rel)| LocalFile { rel_name: rel.clone(), ..f.clone() }))
        .collect::<Option<_>>()?;
    // The folder's guess proved right for the version that is the main one: the same source, and the
    // answer the check already has for it.
    let revision = if repo.eq_ignore_ascii_case(&guess.name) && main(&repo).as_ref() == Some(&commit) { guess.revision.clone() } else { commit };
    Some(Located { source: Some(Source { name: repo, revision, guessed: false, ..guess.clone() }), files, ..l.clone() })
}

/// The fingerprint a snapshot entry's link records: exactly `../../blobs/<64 hex>`, with one more
/// `../` per folder the entry is in (`depth`). A 40-hex target is a git file (SHA-1): none.
fn link_digest(target: &Path, depth: usize) -> Option<String> {
    let comps: Vec<Component> = target.components().collect();
    if comps.len() != depth + 4 || !comps[..depth + 2].iter().all(|c| matches!(c, Component::ParentDir)) {
        return None;
    }
    match (&comps[depth + 2], &comps[depth + 3]) {
        (Component::Normal(b), Component::Normal(h)) if *b == "blobs" => h.to_str().filter(|h| weights::is_hex(h, 64)).map(|h| format!("sha256:{h}")),
        _ => None,
    }
}

fn normal_parts(path: &Path) -> Vec<String> {
    path.components().filter_map(|c| if let Component::Normal(s) = c { s.to_str().map(str::to_string) } else { None }).collect()
}

/// The snapshot entry (commit, path in the repo) that links to blob `hex` in `repo_dir`, `refs/main`'s
/// snapshot first. Bounded: [`MAX_SNAPSHOTS`] snapshots, [`MAX_SNAPSHOT_ENTRIES`] entries each.
fn find_snapshot_entry(repo_dir: &Path, hex: &str) -> Option<(String, String)> {
    let main = read_capped(&repo_dir.join("refs").join("main"), 64).and_then(|b| String::from_utf8(b).ok()).map(|s| s.trim().to_string());
    let mut commits: Vec<String> = std::fs::read_dir(repo_dir.join("snapshots"))
        .ok()?
        .take(MAX_SNAPSHOTS)
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| weights::is_hex(n, 40))
        .collect();
    commits.sort_by_key(|c| Some(c) != main.as_ref());
    let want = format!("sha256:{hex}");
    for commit in commits {
        let snap = repo_dir.join("snapshots").join(&commit);
        let mut stack = vec![(snap.clone(), String::new(), 0usize)];
        let mut seen = 0usize;
        while let Some((dir, prefix, depth)) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else { continue };
            for e in rd.flatten() {
                seen += 1;
                if seen > MAX_SNAPSHOT_ENTRIES {
                    break;
                }
                let Ok(name) = e.file_name().into_string() else { continue };
                let rel = if prefix.is_empty() { name.clone() } else { format!("{prefix}/{name}") };
                let Ok(ft) = e.file_type() else { continue };
                if ft.is_symlink() {
                    if std::fs::read_link(e.path()).ok().and_then(|t| link_digest(&t, depth)).as_deref() == Some(want.as_str()) {
                        return Some((commit, rel));
                    }
                } else if ft.is_dir() && depth < 4 {
                    stack.push((e.path(), rel, depth + 1));
                }
            }
        }
    }
    None
}

fn locate_hf_cache(path: &Path) -> Option<Located> {
    let parts = normal_parts(path);
    let i = parts.iter().position(|p| p.starts_with("models--"))?;
    let repo = parts[i]["models--".len()..].replace("--", "/");
    if !hf_repo_ok(&repo) || parts[i]["models--".len()..].split("--").count() != repo.split('/').count() {
        return Some(Located::why(WhyNot::UnknownSource));
    }
    // The folder holding `models--…` as the path spells it (prefix and root kept).
    let mut repo_dir = PathBuf::new();
    let mut seen = 0;
    for c in path.components() {
        repo_dir.push(c.as_os_str());
        if matches!(c, Component::Normal(_)) {
            if seen == i {
                break;
            }
            seen += 1;
        }
    }
    let (commit, rest) = match parts.get(i + 1).map(String::as_str) {
        Some("snapshots") => {
            let commit = parts.get(i + 2).filter(|c| weights::is_hex(c, 40))?.clone();
            (commit, parts[(i + 3).min(parts.len())..].join("/"))
        }
        Some("blobs") => {
            let hex = parts.get(i + 2).filter(|h| weights::is_hex(h, 64))?;
            match find_snapshot_entry(&repo_dir, hex) {
                Some(found) => found,
                None => return Some(Located::why(WhyNot::UnknownSource)),
            }
        }
        _ => return Some(Located::why(WhyNot::UnknownSource)),
    };
    let snapshot = repo_dir.join("snapshots").join(&commit);
    let Some(cache_root) = repo_dir.parent().and_then(|p| std::fs::canonicalize(p).ok()) else { return Some(Located::why(WhyNot::Unreadable)) };
    let target = if rest.is_empty() { snapshot.clone() } else { snapshot.join(&rest) };
    let hf_file = |rel: &str, role: Role| -> Option<LocalFile> {
        if !rel_path_ok(rel) {
            return None;
        }
        let entry = snapshot.join(rel);
        let (canonical, size) = contained_file(&entry, &cache_root)?;
        let depth = rel.matches('/').count();
        let name_digest = std::fs::symlink_metadata(&entry).ok().filter(|m| m.file_type().is_symlink()).and_then(|_| std::fs::read_link(&entry).ok()).and_then(|t| link_digest(&t, depth));
        Some(LocalFile { role, rel_name: rel.to_string(), path: canonical, size, name_digest })
    };
    let source = Source { api: Api::HfPathsInfo, host: HF_HOST.into(), name: repo, revision: commit, guessed: false };
    Some(build_located(&target, &rest, source, hf_file))
}

/// The files of the file or folder `target` (`rest` = its path in the repo), each through `file`.
fn build_located(target: &Path, rest: &str, source: Source, file: impl Fn(&str, Role) -> Option<LocalFile>) -> Located {
    let join = |name: &str| if rest.is_empty() { name.to_string() } else { format!("{rest}/{name}") };
    if target.is_dir() {
        // A folder whose settings file is missing is still listed (its weights are compared, and
        // the view says the settings file wasn't).
        let config_missing = !target.join("config.json").exists();
        let members = if config_missing { weights::dir_weight_members(target) } else { weights::dir_members(target) };
        let Ok(members) = members else { return Located::why(WhyNot::Unreadable) };
        if members.len() > MAX_DIR_FILES {
            return Located::why(WhyNot::Unreadable);
        }
        let mut files = Vec::new();
        for m in members {
            let Some(name) = m.file_name().and_then(|n| n.to_str()) else { return Located::why(WhyNot::Unreadable) };
            let role = if name == "config.json" { Role::Config } else { Role::Weights };
            match file(&join(name), role) {
                Some(f) => files.push(f),
                None => return Located::why(WhyNot::Unreadable),
            }
        }
        Located { files, source: Some(source), why_not: None, folder: true, fallback: false, config_missing, record: None }
    } else if target.is_file() && !rest.is_empty() {
        match file(rest, Role::Weights) {
            Some(f) => Located { files: vec![f], source: Some(source), why_not: None, folder: false, fallback: false, config_missing: false, record: None },
            None => Located::why(WhyNot::Unreadable),
        }
    } else {
        Located::why(WhyNot::Unreadable)
    }
}

/// An LM Studio model at `path` under its models folder `root`: `<root>/<publisher>/<repo>/…` is
/// taken as Hugging Face's `publisher/repo` at `main`, **a guess** (it can only ever say "matches").
fn locate_lmstudio(path: &Path, root: &Path) -> Option<Located> {
    let canon_root = std::fs::canonicalize(root).ok()?;
    let canon = std::fs::canonicalize(path).ok()?;
    let rel = canon.strip_prefix(&canon_root).ok()?;
    let parts = normal_parts(rel);
    if parts.len() < 2 {
        return None;
    }
    let repo = format!("{}/{}", parts[0], parts[1]);
    if !hf_part_ok(&parts[0]) || !hf_part_ok(&parts[1]) {
        return Some(Located::why(WhyNot::UnknownSource));
    }
    let rest = parts[2..].join("/");
    let repo_dir = canon_root.join(&parts[0]).join(&parts[1]);
    let file = |rel: &str, role: Role| -> Option<LocalFile> {
        if !rel_path_ok(rel) {
            return None;
        }
        let (canonical, size) = contained_file(&repo_dir.join(rel), &canon_root)?;
        Some(LocalFile { role, rel_name: rel.to_string(), path: canonical, size, name_digest: None })
    };
    let source = Source { api: Api::HfPathsInfo, host: HF_HOST.into(), name: repo, revision: "main".into(), guessed: true };
    Some(build_located(&canon, &rest, source, file))
}

// ── Comparing ──

/// What is known of a local file's own fingerprint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HashLook {
    /// `sha256:<hex>`.
    Done(String),
    Pending { done: u64, total: u64 },
    Unknown,
    Failed,
}

/// The states of the label (the contract's table).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Matches,
    Differs,
    Damaged,
    NotListed,
    UnknownSource,
    GuessUnmatched,
    NotPublic,
    NoFile,
    Unreadable,
    EngineOff,
    NotChecked,
    PrivateDeployment,
    Hashing,
    Asking,
    Unreachable,
    BadAnswer,
    /// The files can't be read, but Ollama's own record of the model names the published
    /// fingerprints. Never "Matches" (contract, Changed 11 Dec 2026).
    RecordMatches,
    /// The files can't be read, and Ollama's own record of the model doesn't name the published
    /// fingerprints.
    RecordDiffers,
}

/// What kind of identifier a row's `local` and `published` are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IdKind {
    /// `sha256:<64 hex>`: the file's fingerprint.
    Sha256,
    /// `<40 hex>`: Hugging Face's git blob id of a small text file (a settings file). Not a
    /// fingerprint of the weights.
    GitBlob,
}

/// One row of the per-file table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FileRow {
    pub name: String,
    pub role: Role,
    pub size: u64,
    pub local: Option<String>,
    pub published: Option<String>,
    pub same: Option<bool>,
    pub id_kind: IdKind,
}

/// The outcome of [`compare`]: the state, the table, and the files that still need reading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Compared {
    pub state: State,
    pub rows: Vec<FileRow>,
    /// Indexes into `located.files` whose fingerprint is needed and not known yet.
    pub need: Vec<usize>,
    pub progress: (u64, u64),
    /// Why the settings file wasn't compared, when it wasn't.
    pub config_note: Option<ConfigNote>,
}

/// Pair each local file with its published one.
fn pair<'a>(loc: &Located, set: &'a PublishedSet) -> (Vec<Option<&'a PubFile>>, bool) {
    let source_api = loc.source.as_ref().map(|s| s.api);
    let mut used = vec![false; set.files.len()];
    let mut out = vec![None; loc.files.len()];
    if source_api == Some(Api::HfPathsInfo) {
        for (i, f) in loc.files.iter().enumerate() {
            if let Some(j) = set.files.iter().position(|p| p.path.as_deref() == Some(f.rel_name.as_str())) {
                out[i] = Some(&set.files[j]);
                used[j] = true;
            }
        }
        return (out, false);
    }
    // Ollama layers: by role; within a role, the same digest first, then in order.
    let mut extra = false;
    for role in [Role::Weights, Role::Projector, Role::Adapter] {
        if role != Role::Weights && loc.fallback {
            continue; // the local manifest couldn't be read: only the weights are compared
        }
        let locals: Vec<usize> = (0..loc.files.len()).filter(|&i| loc.files[i].role == role).collect();
        let pubs: Vec<usize> = (0..set.files.len()).filter(|&j| set.files[j].role == role).collect();
        if locals.len() != pubs.len() {
            extra = true;
        }
        for &i in &locals {
            if let Some(&j) = pubs.iter().find(|&&j| !used[j] && set.files[j].sha256 == loc.files[i].name_digest) {
                out[i] = Some(&set.files[j]);
                used[j] = true;
            }
        }
        for &i in &locals {
            if out[i].is_none() {
                if let Some(&j) = pubs.iter().find(|&&j| !used[j]) {
                    out[i] = Some(&set.files[j]);
                    used[j] = true;
                }
            }
        }
    }
    (out, extra)
}

/// The label for `loc` against the publisher's `set`, given what `hash` knows of each local file.
/// Decided without reading when it can be: a name fingerprint other than the published one is
/// "differs" whatever the bytes; a size other than the published one too. "Matches" needs the read.
pub fn compare(loc: &Located, set: &PublishedSet, hash: &dyn Fn(&LocalFile) -> HashLook) -> Compared {
    let guessed = loc.source.as_ref().is_some_and(|s| s.guessed);
    let (pairs, extra) = pair(loc, set);
    let (mut differs, mut damaged, mut missing, mut unreadable) = (extra, false, false, false);
    let mut config_note = if loc.config_missing { Some(ConfigNote::Missing) } else { None };
    let mut need = Vec::new();
    let mut progress = (0u64, 0u64);
    let mut rows = Vec::new();
    for (i, f) in loc.files.iter().enumerate() {
        let mut row = FileRow { name: f.rel_name.clone(), role: f.role, size: f.size, local: f.name_digest.clone(), published: None, same: None, id_kind: IdKind::Sha256 };
        if f.role == Role::Config {
            // The settings file. Listed as a git file (the usual case): compared by git blob id.
            // Listed as an LFS file: by SHA-256, like the weights, below.
            match pairs[i].filter(|p| p.present) {
                None => {
                    missing = true;
                    rows.push(row);
                    continue;
                }
                Some(p) if p.sha256.is_none() => {
                    row.id_kind = IdKind::GitBlob;
                    row.local = None;
                    row.published = p.git_oid.clone();
                    match local_git_id(&f.path) {
                        Ok(id) => {
                            let same = Some(&id) == p.git_oid.as_ref();
                            differs |= !same;
                            row.local = Some(id);
                            row.same = Some(same);
                        }
                        Err(Some(note)) => config_note = Some(note),
                        Err(None) => unreadable = true,
                    }
                    rows.push(row);
                    continue;
                }
                Some(_) => {}
            }
        }
        let Some(p) = pairs[i].filter(|p| p.present && p.sha256.is_some()) else {
            if !(loc.fallback && f.role != Role::Weights) {
                missing = true;
            }
            rows.push(row);
            continue;
        };
        let pd = p.sha256.clone().unwrap_or_default();
        row.published = Some(pd.clone());
        match &f.name_digest {
            Some(nd) if *nd != pd => {
                differs = true;
                row.same = Some(false);
                rows.push(row);
                continue;
            }
            Some(_) if f.size != p.size => {
                damaged = true;
                row.same = Some(false);
                rows.push(row);
                continue;
            }
            None if f.size != p.size => {
                differs = true;
                row.same = Some(false);
                rows.push(row);
                continue;
            }
            _ => {}
        }
        match hash(f) {
            HashLook::Done(h) => {
                row.local = Some(h.clone());
                let expected = f.name_digest.clone().unwrap_or_else(|| pd.clone());
                if h != expected {
                    if f.name_digest.is_some() {
                        damaged = true;
                    } else {
                        differs = true;
                    }
                    row.same = Some(false);
                } else {
                    row.same = Some(true);
                }
            }
            HashLook::Pending { done, total } => {
                need.push(i);
                progress.0 += done;
                progress.1 += total;
            }
            HashLook::Unknown => {
                need.push(i);
                progress.1 += f.size;
            }
            HashLook::Failed => unreadable = true,
        }
        rows.push(row);
    }
    let state = if guessed && (differs || damaged || missing) {
        State::GuessUnmatched
    } else if damaged {
        State::Damaged
    } else if differs {
        State::Differs
    } else if missing {
        State::NotListed
    } else if unreadable {
        State::Unreadable
    } else if !need.is_empty() {
        State::Hashing
    } else {
        State::Matches
    };
    Compared { state, rows, need, progress, config_note }
}

// ── Published answers kept ──

/// One kept answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PubEntry {
    pub key: String,
    pub at_ms: u64,
    /// For a fixed version (a commit): an answer that never changes.
    pub pinned: bool,
    pub outcome: Lookup,
}

impl PubEntry {
    /// Whether it is still good at `now_ms` for an automatic check: a commit's answer forever, a tag's
    /// or `main`'s for [`RECHECK_AFTER_MS`], a failure for [`RETRY_AFTER_MS`].
    pub fn fresh(&self, now_ms: u64) -> bool {
        let age = now_ms.saturating_sub(self.at_ms);
        match self.outcome {
            Lookup::Unreachable | Lookup::BadAnswer => age < RETRY_AFTER_MS,
            Lookup::Published { .. } if self.pinned => true,
            _ => age < RECHECK_AFTER_MS,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PublishedFile {
    #[serde(default)]
    format: u32,
    #[serde(default)]
    entries: Vec<PubEntry>,
}

/// The publishers' answers, `~/.openhydra/weights-published.json`: at most [`PUBLISHED_MAX`].
#[derive(Debug, Clone)]
pub struct PublishedCache {
    path: PathBuf,
}

impl PublishedCache {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub fn get(&self, key: &str) -> Option<PubEntry> {
        let file: PublishedFile = weights::read_json_file(&self.path, PUBLISHED_FILE_MAX);
        file.entries.into_iter().find(|e| e.key == key)
    }

    pub fn put(&self, entry: PubEntry) {
        let _ = weights::update_json_file::<PublishedFile>(&self.path, PUBLISHED_FILE_MAX, |f| {
            f.format = 1;
            f.entries.retain(|e| e.key != entry.key);
            f.entries.push(entry);
            if f.entries.len() > PUBLISHED_MAX {
                f.entries.sort_by_key(|e| std::cmp::Reverse(e.at_ms));
                f.entries.truncate(PUBLISHED_MAX);
            }
        });
    }

    /// Forget the answer for `key`, unless it is a fixed version's (which never changes).
    pub fn forget(&self, key: &str) {
        let _ = weights::update_json_file::<PublishedFile>(&self.path, PUBLISHED_FILE_MAX, |f| {
            f.entries.retain(|e| e.key != key || (e.pinned && matches!(e.outcome, Lookup::Published { .. })));
        });
    }
}

/// What this computer already holds of a file's fingerprint: the kept fingerprints only
/// (`~/.openhydra/weights-hashes.json`, keyed by the file's path, size, modification time and
/// identity, so a fingerprint kept for other files behind the same name doesn't count). Nothing is
/// read or queued.
pub fn kept_look(cache: &weights::HashCache) -> impl Fn(&LocalFile) -> HashLook + '_ {
    move |f| match weights::file_key(&f.path).ok().and_then(|k| cache.get(&k)) {
        Some(h) => HashLook::Done(format!("sha256:{h}")),
        None => HashLook::Unknown,
    }
}

/// Whether this computer holds evidence that `loc`'s files are the ones its source publishes (run 3
/// follow-up, 11 Dec): the check's kept answer for that source ([`PublishedCache`], under the key the
/// check keeps it), compared with what this computer already holds (fingerprints from `look`, or
/// Ollama's own record when the files can't be read), ends in "matches" or "matches by Ollama's
/// record". Asks nobody and reads nothing: only what the check already found under its own rules
/// (so nothing new in a private deployment, where an answer from before still counts for the same
/// files). A differing answer, a name the publisher doesn't list, no answer, or files that changed
/// since: no evidence.
pub fn published_evidence(published: &PublishedCache, look: &dyn Fn(&LocalFile) -> HashLook, loc: &Located) -> bool {
    if loc.why_not.is_some() && !by_record(loc) {
        return false;
    }
    let Some(source) = &loc.source else { return false };
    let Some(entry) = published.get(&answer_key(source, &asked_files(loc))) else { return false };
    let Lookup::Published { set } = &entry.outcome else { return false };
    let state = if by_record(loc) { compare_record(loc.record.as_deref().unwrap_or_default(), set).state } else { compare(loc, set, look).state };
    matches!(state, State::Matches | State::RecordMatches)
}

/// The key an answer is kept under.
pub fn answer_key(source: &Source, files: &[String]) -> String {
    format!("{:?}|{}|{}|{}|{}", source.api, source.host, source.name, source.revision, files.join("\n"))
}

/// The Hugging Face paths a lookup asks for: the files compared (not `config.json`, which isn't).
fn asked_files(loc: &Located) -> Vec<String> {
    match loc.source.as_ref().map(|s| s.api) {
        // The settings file too (D13): it is compared by its git blob id.
        Some(Api::HfPathsInfo) => loc.files.iter().map(|f| f.rel_name.clone()).collect(),
        _ => Vec::new(),
    }
}

// ── The view the app shows ──

/// The source as the page sees it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SourceView {
    pub kind: &'static str,
    pub host: String,
    pub name: String,
    pub revision: String,
    pub file: Option<String>,
    pub guessed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
}

/// What the app shows for one model (the contract's `WeightsCheckView`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct View {
    pub engine: String,
    pub model: String,
    pub state: State,
    pub label: String,
    pub line: String,
    pub mark: Option<&'static str>,
    pub digest: String,
    pub source: Option<SourceView>,
    pub source_text: String,
    pub checked_at_ms: Option<u64>,
    pub progress: Option<Progress>,
    pub files: Vec<FileRow>,
    pub note: String,
    /// The card maker's note for `differs` and `damaged`; `""` otherwise.
    pub card_note: String,
    pub can_check_now: bool,
    pub host: String,
}

fn capitalised(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

/// `9 Dec 2026` in `tz`.
fn day_words(ms: u64, tz: &jiff::tz::TimeZone) -> String {
    jiff::Timestamp::from_millisecond(i64::try_from(ms).unwrap_or(i64::MAX)).map(|t| t.to_zoned_datetime(tz.clone()).strftime("%-d %b %Y").to_string()).unwrap_or_default()
}

/// Where the published file is, in words (`source_text`).
fn source_words(source: &Source, loc: &Located) -> String {
    match source.api {
        Api::OllamaManifest if source.host == OLLAMA_HOST => format!("{} in the Ollama library", source.name_words()),
        Api::OllamaManifest => format!("{} on Hugging Face", source.name_words()),
        Api::HfPathsInfo => {
            let version = if source.pinned() { format!(" (version {})", &source.revision[..7]) } else { String::new() };
            match (loc.folder, loc.files.first()) {
                (false, Some(f)) => format!("{} in {} on Hugging Face{version}", f.rel_name, source.name),
                _ => format!("{} on Hugging Face{version}", source.name),
            }
        }
    }
}

/// The card maker's note (design §6, D9). For `damaged` it doesn't say the card shows the
/// difference: an Ollama model's card states the fingerprint the file was saved under (the
/// published one), not the changed bytes.
fn card_note(state: State) -> &'static str {
    match state {
        State::Differs => "This model's file is different from the published one. The card states its fingerprint, so anyone can see it isn't the published file.",
        State::Damaged => "This model's file is damaged: it no longer matches what was downloaded, so its answers may be wrong. Download the model again before you share it.",
        State::RecordDiffers => "By Ollama's record, this model's file is different from the published one. Download the model again to share the published file.",
        _ => "",
    }
}

/// Said with every result by Ollama's record: the app didn't read the file.
const RELIED: &str = "The model files belong to the Ollama service account, so this app didn't read the file itself: it relied on Ollama's record.";

/// The label and the line under it for `state`.
#[allow(clippy::too_many_arguments)] // every part of the sentence comes in as its own value; a struct for them would be a refactor
fn words(state: State, engine: &str, source: Option<&Source>, loc: &Located, checked_at_ms: Option<u64>, progress: (u64, u64), remote: bool, tz: &jiff::tz::TimeZone) -> (String, String) {
    let publisher = source.map(Source::publisher).unwrap_or("the publisher");
    let name = source.map(Source::name_words).unwrap_or_default();
    let host = source.map(|s| s.host.as_str()).unwrap_or("");
    let s = |x: &str| x.to_string();
    match state {
        State::Matches => (
            s("Matches the published file"),
            format!("Same file as {}. Checked {}.", source.map(|src| source_words(src, loc)).unwrap_or_default(), checked_at_ms.map(|ms| day_words(ms, tz)).unwrap_or_default()),
        ),
        State::Differs => (
            s("Different from the published file"),
            format!("This file isn't the one {publisher} lists for {name} now. It may be an older version or a copy from somewhere else. To get the published file, download the model again."),
        ),
        State::Damaged => (
            s("This device's copy is damaged"),
            s("The file no longer matches the fingerprint it was downloaded with, so part of it has changed. Download the model again."),
        ),
        State::NotListed => (s("Can't be checked: not listed"), capitalised(&format!("{publisher} doesn't list {name}. It may have been made on this device."))),
        State::UnknownSource => (s("Can't be checked"), s("Where this file came from isn't known.")),
        State::GuessUnmatched => (s("Can't be checked"), format!("No published file matching it was found at {}.", source.map(|x| x.name.as_str()).unwrap_or(""))),
        State::NotPublic => (s("Can't be checked"), s("Where it came from isn't public.")),
        State::NoFile if remote => (s("Can't be checked"), s("It runs on another peer.")),
        State::NoFile => (s("Can't be checked"), format!("{} doesn't say which file it runs.", crate::model_facts::engine_words(engine))),
        State::Unreadable => (s("Can't be checked"), s("This device's copy can't be read by the app.")),
        State::EngineOff => (s("Can't be checked"), format!("{} isn't answering on this device.", crate::model_facts::engine_words(engine))),
        State::NotChecked => (s("Not checked"), format!("Asks {host} for the published fingerprint. {host} learns that this device has this model.")),
        State::PrivateDeployment => (s("Not checked"), s("Never checked in a private deployment.")),
        State::Hashing => {
            let pct = if progress.1 == 0 { 0 } else { (progress.0.min(progress.1) * 100 / progress.1) as u32 };
            (format!("Checking this device's copy… {pct}%"), String::new())
        }
        State::Asking => (format!("Asking {publisher}…"), String::new()),
        State::Unreachable => (format!("Couldn't reach {publisher}"), s("Try again later.")),
        State::BadAnswer => (s("Couldn't check"), capitalised(&format!("{publisher} sent an answer this app couldn't read."))),
        State::RecordMatches => (
            s("Published file, by Ollama's record"),
            format!(
                "Ollama's own record of this model lists the same fingerprints as {}. {RELIED} Checked {}. {}",
                source.map(|src| source_words(src, loc)).unwrap_or_default(),
                checked_at_ms.map(|ms| day_words(ms, tz)).unwrap_or_default(),
                service_owned_todo()
            ),
        ),
        State::RecordDiffers => (
            s("Different from the published file, by Ollama's record"),
            format!("Ollama's own record of this model doesn't list the fingerprints {publisher} lists for {name} now. {RELIED} It may be an older version or a copy from somewhere else. To get the published file, download the model again."),
        ),
    }
}

/// The single fingerprint, when known: the name's (or the read's) for a file, the combined value
/// for a folder once every member is read.
fn single_digest(loc: &Located, hash: &dyn Fn(&LocalFile) -> HashLook) -> String {
    if loc.folder {
        let mut lines = Vec::new();
        for f in &loc.files {
            let Some(name) = f.path.file_name().and_then(|n| n.to_str()) else { return String::new() };
            let name = f.rel_name.rsplit('/').next().unwrap_or(name);
            let hex = match (&f.name_digest, hash(f)) {
                (_, HashLook::Done(h)) => h,
                (Some(nd), _) if f.role != Role::Config => nd.clone(),
                _ => return String::new(),
            };
            lines.push((name.to_string(), hex.trim_start_matches("sha256:").to_string()));
        }
        lines.sort();
        use sha2::Digest;
        let mut m = sha2::Sha256::new();
        for (n, h) in lines {
            m.update(format!("{n}\0{h}\n").as_bytes());
        }
        return format!("sha256:{}", hex::encode(m.finalize()));
    }
    if loc.files.is_empty() && by_record(loc) {
        // Ollama's record: the weights fingerprint Ollama names (nothing was read).
        return loc.record.iter().flatten().find(|(r, _)| *r == Role::Weights).map(|(_, d)| d.clone()).unwrap_or_default();
    }
    loc.files
        .iter()
        .find(|f| f.role == Role::Weights)
        .map(|f| match (&f.name_digest, hash(f)) {
            (Some(nd), _) => nd.clone(),
            (None, HashLook::Done(h)) => h,
            _ => String::new(),
        })
        .unwrap_or_default()
}

/// Build the view for a decided `state`.
#[allow(clippy::too_many_arguments)]
fn make_view(engine: &str, model: &str, loc: &Located, state: State, entry: Option<&PubEntry>, compared: Option<&Compared>, public: bool, hash: &dyn Fn(&LocalFile) -> HashLook, tz: &jiff::tz::TimeZone) -> View {
    let source = loc.source.as_ref();
    let checked_at_ms = entry.filter(|_| state == State::Matches || compared.is_some()).map(|e| e.at_ms);
    let progress = compared.map(|c| c.progress).unwrap_or((0, 0));
    let (label, line) = words(state, engine, source, loc, checked_at_ms, progress, loc.why_not == Some(WhyNot::Remote), tz);
    let in_progress = matches!(state, State::Hashing | State::Asking);
    let can_check_now = public
        && source.is_some()
        && (loc.why_not.is_none() || by_record(loc))
        && !in_progress
        && !matches!(state, State::NotPublic | State::Unreadable | State::PrivateDeployment);
    let files = match compared {
        Some(c) => c.rows.clone(),
        None => loc
            .files
            .iter()
            .map(|f| FileRow { name: f.rel_name.clone(), role: f.role, size: f.size, local: f.name_digest.clone(), published: None, same: None, id_kind: IdKind::Sha256 })
            .collect(),
    };
    View {
        engine: engine.to_string(),
        model: model.to_string(),
        state,
        label,
        line,
        mark: match state {
            State::Matches => Some("match"),
            State::Differs | State::Damaged | State::RecordDiffers => Some("warn"),
            _ => None,
        },
        digest: single_digest(loc, hash),
        source: source.map(|s| SourceView {
            kind: s.kind(),
            host: s.host.clone(),
            name: s.name.clone(),
            revision: s.revision.clone(),
            file: (s.api == Api::HfPathsInfo && !loc.folder).then(|| loc.files.first().map(|f| f.rel_name.clone())).flatten(),
            guessed: s.guessed,
        }),
        source_text: source.map(|s| source_words(s, loc)).unwrap_or_default(),
        checked_at_ms,
        progress: (state == State::Hashing).then_some(Progress { done: progress.0, total: progress.1 }),
        files,
        note: match (compared.and_then(|c| c.config_note), loc.config_missing) {
            (Some(n), _) => n.words().into(),
            (None, true) => ConfigNote::Missing.words().into(),
            _ => String::new(),
        },
        card_note: card_note(state).into(),
        can_check_now,
        host: source.map(|s| s.host.clone()).unwrap_or_default(),
    }
}

// ── The checker the app runs ──

/// What the caller knows about the app's settings for this model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Context {
    /// The public network is on (off = a private deployment: nothing is ever looked up).
    pub public_network: bool,
    /// An automatic lookup is allowed for this model: the `weights_lookup` setting is on, sharing is
    /// on, and the model is shared with everyone.
    pub automatic: bool,
    pub now_ms: u64,
}

/// Why a view is asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trigger {
    /// The cache only: nothing queued (list marks).
    CacheOnly,
    /// A look at the model: a due automatic lookup may start, and a due local read.
    Look,
    /// The user pressed "Check now".
    User,
}

type Spawn = dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync;
type OnChange = dyn Fn(&str, &str) + Send + Sync;

/// Looks up, reads and remembers, for the app.
pub struct Checker {
    published: PublishedCache,
    hasher: Arc<Hasher>,
    transport: Arc<Transport>,
    spawn: Box<Spawn>,
    asking: Mutex<HashSet<String>>,
    on_change: Box<OnChange>,
    tz: jiff::tz::TimeZone,
}

impl Checker {
    /// A checker keeping answers in `published`, reading files with `hasher`, asking publishers with
    /// `transport`, running lookups with `spawn`, and calling `on_change(engine, model)` when
    /// background work for a model ends.
    pub fn new(published: PublishedCache, hasher: Arc<Hasher>, transport: Arc<Transport>, spawn: Box<Spawn>, on_change: Box<OnChange>) -> Arc<Self> {
        Arc::new(Self { published, hasher, transport, spawn, asking: Mutex::new(HashSet::new()), on_change, tz: jiff::tz::TimeZone::system() })
    }

    /// The same with dates shown in `tz` (tests).
    pub fn with_time_zone(mut self: Arc<Self>, tz: jiff::tz::TimeZone) -> Arc<Self> {
        if let Some(me) = Arc::get_mut(&mut self) {
            me.tz = tz;
        }
        self
    }

    pub fn hasher(&self) -> &Arc<Hasher> {
        &self.hasher
    }

    fn look(&self, f: &LocalFile) -> HashLook {
        match self.hasher.status(&f.path) {
            HashStatus::Done(h) => HashLook::Done(format!("sha256:{h}")),
            HashStatus::Running { done, total } => HashLook::Pending { done, total },
            HashStatus::Queued { total } => HashLook::Pending { done: 0, total },
            HashStatus::Failed => HashLook::Failed,
            HashStatus::Idle => HashLook::Unknown,
        }
    }

    fn notify(self: &Arc<Self>, engine: &str, model: &str) -> Box<dyn FnOnce() + Send> {
        let (me, e, m) = (Arc::clone(self), engine.to_string(), model.to_string());
        Box::new(move || (me.on_change)(&e, &m))
    }

    /// Queue the reads `compared` needs (and, for a folder, its settings file, for the combined
    /// fingerprint).
    fn queue_reads(self: &Arc<Self>, engine: &str, model: &str, loc: &Located, compared: &Compared, priority: Priority) {
        let mut want: Vec<&LocalFile> = compared.need.iter().map(|&i| &loc.files[i]).collect();
        if loc.folder && !compared.need.is_empty() {
            want.extend(loc.files.iter().filter(|f| f.role == Role::Config));
        }
        for f in want {
            self.hasher.request(&f.path, priority, (engine.to_string(), model.to_string()), Some(self.notify(engine, model)));
        }
    }

    /// The view for `model` (on `engine`), found at `loc`. Never asks anyone itself: a lookup it
    /// starts runs through `spawn`, and reads through the hasher.
    pub fn view(self: &Arc<Self>, engine: &str, model: &str, loc: &Located, ctx: Context, trigger: Trigger) -> View {
        let look = |f: &LocalFile| self.look(f);
        if !ctx.public_network {
            return make_view(engine, model, loc, State::PrivateDeployment, None, None, false, &look, &self.tz);
        }
        if let Some(w) = loc.why_not.filter(|_| !by_record(loc)) {
            let state = match w {
                WhyNot::UnknownSource => State::UnknownSource,
                WhyNot::NotPublic => State::NotPublic,
                WhyNot::NoFile | WhyNot::Remote => State::NoFile,
                WhyNot::Unreadable | WhyNot::ServiceOwned => State::Unreadable,
                WhyNot::EngineOff | WhyNot::EngineLost => State::EngineOff,
            };
            let mut v = make_view(engine, model, loc, state, None, None, true, &look, &self.tz);
            if w == WhyNot::EngineLost {
                v.line = format!("{} doesn't have this model any more.", crate::model_facts::engine_words(engine));
            }
            if w == WhyNot::ServiceOwned {
                v.line = service_owned_line();
            }
            return v;
        }
        let Some(source) = loc.source.clone() else { return make_view(engine, model, loc, State::UnknownSource, None, None, true, &look, &self.tz) };
        let files = asked_files(loc);
        let key = answer_key(&source, &files);
        if self.asking.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
            return make_view(engine, model, loc, State::Asking, None, None, true, &look, &self.tz);
        }
        let entry = self.published.get(&key);
        let pinned_answer = entry.as_ref().is_some_and(|e| e.pinned && matches!(e.outcome, Lookup::Published { .. }));
        let start = match trigger {
            Trigger::User => !pinned_answer,
            Trigger::Look => ctx.automatic && !entry.as_ref().is_some_and(|e| e.fresh(ctx.now_ms)),
            Trigger::CacheOnly => false,
        };
        let priority = match trigger {
            Trigger::User => Priority::User,
            _ if ctx.automatic => Priority::Shared,
            _ => Priority::Other,
        };
        if start {
            self.start_lookup(engine, model, loc, source, files, key, priority);
            return make_view(engine, model, loc, State::Asking, None, None, true, &look, &self.tz);
        }
        let Some(entry) = entry else { return make_view(engine, model, loc, State::NotChecked, None, None, true, &look, &self.tz) };
        let state = match &entry.outcome {
            Lookup::NotListed | Lookup::NotPublic if source.guessed => State::GuessUnmatched,
            Lookup::NotListed => State::NotListed,
            Lookup::NotPublic => State::NotPublic,
            Lookup::Unreachable => State::Unreachable,
            Lookup::BadAnswer => State::BadAnswer,
            Lookup::Published { set } if by_record(loc) => {
                let compared = compare_record(loc.record.as_deref().unwrap_or_default(), set);
                return make_view(engine, model, loc, compared.state, Some(&entry), Some(&compared), true, &look, &self.tz);
            }
            Lookup::Published { set } => {
                let mut compared = compare(loc, set, &look);
                if compared.state == State::Unreadable && trigger == Trigger::User {
                    // The user asks again: a file that couldn't be read is tried again.
                    for f in loc.files.iter().filter(|f| look(f) == HashLook::Failed) {
                        self.hasher.request(&f.path, Priority::User, (engine.to_string(), model.to_string()), Some(self.notify(engine, model)));
                    }
                    compared = compare(loc, set, &look);
                }
                if compared.state == State::Hashing && trigger != Trigger::CacheOnly {
                    self.queue_reads(engine, model, loc, &compared, priority);
                    compared = compare(loc, set, &look);
                }
                return make_view(engine, model, loc, compared.state, Some(&entry), Some(&compared), true, &look, &self.tz);
            }
        };
        make_view(engine, model, loc, state, Some(&entry), None, true, &look, &self.tz)
    }

    /// "Check now": forget the kept answer (unless it is a fixed version's, which never changes) and
    /// check again, reading a file that couldn't be read before again too. In a private deployment,
    /// nothing.
    pub fn check_now(self: &Arc<Self>, engine: &str, model: &str, loc: &Located, ctx: Context) -> View {
        if ctx.public_network && (loc.why_not.is_none() || by_record(loc)) {
            if let Some(source) = &loc.source {
                self.published.forget(&answer_key(source, &asked_files(loc)));
            }
        }
        self.view(engine, model, loc, ctx, Trigger::User)
    }

    #[allow(clippy::too_many_arguments)]
    fn start_lookup(self: &Arc<Self>, engine: &str, model: &str, loc: &Located, source: Source, files: Vec<String>, key: String, priority: Priority) {
        self.asking.lock().unwrap_or_else(|e| e.into_inner()).insert(key.clone());
        let (me, engine, model, loc) = (Arc::clone(self), engine.to_string(), model.to_string(), loc.clone());
        (self.spawn)(Box::new(move || {
            let outcome = lookup(&source, &files, &*me.transport);
            let at_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
            me.published.put(PubEntry { key: key.clone(), at_ms, pinned: source.pinned(), outcome: outcome.clone() });
            me.asking.lock().unwrap_or_else(|e| e.into_inner()).remove(&key);
            // (By Ollama's record nothing is read.)
            if let (Lookup::Published { set }, false) = (&outcome, by_record(&loc)) {
                let compared = compare(&loc, set, &|f| me.look(f));
                if compared.state == State::Hashing {
                    me.queue_reads(&engine, &model, &loc, &compared, priority);
                }
            }
            (me.on_change)(&engine, &model);
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::Digest;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const A1: &[u8] = include_bytes!("weights_check_fixtures/ollama_local_qwen2.5_0.5b.json");
    const A2: &[u8] = include_bytes!("weights_check_fixtures/ollama_registry_llava_7b.json");
    const A3: &[u8] = include_bytes!("weights_check_fixtures/ollama_registry_gemma3_4b.json");
    const A4: &[u8] = include_bytes!("weights_check_fixtures/ollama_registry_unknown_tag_404.json");
    const B1: &[u8] = include_bytes!("weights_check_fixtures/hf_paths_info_qwen2.5_0.5b_gguf.json");
    const B2: &[u8] = include_bytes!("weights_check_fixtures/hf_tree_main_two_entries.json");
    const B3: &[u8] = include_bytes!("weights_check_fixtures/hf_private_or_missing_401.json");
    const B4: &[u8] = include_bytes!("weights_check_fixtures/hf_v2_manifest_qwen2.5_0.5b_q4_k_m.json");
    const QWEN_OLLAMA: &str = "sha256:c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515";
    const QWEN_HF: &str = "sha256:74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db";
    const GGUF: &str = "qwen2.5-0.5b-instruct-q4_k_m.gguf";
    const COMMIT: &str = "9217f5db79a29953eb74d5343926648285ec7e67";

    fn sha(b: &[u8]) -> String {
        hex::encode(sha2::Sha256::digest(b))
    }
    fn s(x: &str) -> String {
        x.to_string()
    }


    #[test]
    fn every_real_capture_parses() {
        let a1 = parse_ollama_manifest(A1).unwrap();
        assert_eq!(a1.files, vec![PubFile { role: Role::Weights, path: None, sha256: Some(QWEN_OLLAMA.into()), git_oid: None, size: 397_807_936, present: true }], "template/system/licence layers left out");
        let a2 = parse_ollama_manifest(A2).unwrap();
        assert_eq!(a2.files.iter().map(|f| f.role).collect::<Vec<_>>(), [Role::Weights, Role::Projector]);
        assert_eq!(a2.files[1].size, 624_434_368);
        let a3 = parse_ollama_manifest(A3).unwrap();
        assert_eq!(a3.files.iter().map(|f| f.role).collect::<Vec<_>>(), [Role::Weights, Role::Projector], "extra fields from/runner/format ignored");
        assert!(parse_ollama_manifest(A4).is_err(), "an error answer isn't a manifest");
        let b4 = parse_ollama_manifest(B4).unwrap();
        assert_eq!(b4.files[0].sha256.as_deref(), Some(QWEN_HF), "Hugging Face's manifest: the LFS SHA-256");
        let b1 = parse_hf_paths_info(B1, &[s(GGUF)]).unwrap();
        assert_eq!(b1.files, vec![PubFile { role: Role::Weights, path: Some(s(GGUF)), sha256: Some(QWEN_HF.into()), git_oid: Some("a0ee18ee2bcb22c2b6c95360b292c2c40a2d7a03".into()), size: 491_400_032, present: true }]);
        // The tree listing has the same entry shape: a git file (no LFS) and an LFS file.
        let b2 = parse_hf_paths_info(B2, &[s("LICENSE"), s(GGUF), s("missing.gguf")]).unwrap();
        assert_eq!(b2.files[0].sha256, None);
        assert_eq!(b2.files[0].git_oid.as_deref(), Some("6634c8cc3133b3848ec74b9f275acaaa1ea618ab"));
        assert_eq!(b2.files[1].sha256.as_deref(), Some(QWEN_HF));
        assert!(!b2.files[2].present, "an asked file the listing doesn't have");
        assert!(parse_hf_paths_info(B3, &[s(GGUF)]).is_err());
    }

    #[test]
    fn malformed_answers_are_refused() {
        let a1 = std::str::from_utf8(A1).unwrap();
        let b1 = std::str::from_utf8(B1).unwrap();
        let hf = |t: String| parse_hf_paths_info(t.as_bytes(), &[s(GGUF)]);
        let ol = |t: String| parse_ollama_manifest(t.as_bytes());
        // A 63-hex layer digest.
        assert!(ol(a1.replacen("c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515", "c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab051", 1)).is_err());
        // A digest without its "sha256:".
        assert!(ol(a1.replacen("sha256:c5396e06", "c5396e06", 1)).is_err());
        // Two weights layers; none.
        assert!(ol(a1.replace("application/vnd.ollama.image.system", "application/vnd.ollama.image.model")).is_err());
        assert!(ol(a1.replace("application/vnd.ollama.image.model", "application/vnd.ollama.image.other")).is_err());
        // schemaVersion 1; a size that isn't a number; too many layers; past 64 KiB.
        assert!(ol(a1.replace("\"schemaVersion\":2", "\"schemaVersion\":1")).is_err());
        assert!(ol(a1.replace("\"size\":397807936", "\"size\":\"397807936\"")).is_err());
        let layer = r#"{"mediaType":"application/vnd.ollama.image.license","digest":"sha256:832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e","size":1}"#;
        assert!(ol(a1.replacen("\"layers\":[", &format!("\"layers\":[{},", vec![layer; 32].join(",")), 1)).is_err());
        let big = a1.replacen("{", &format!("{{\"pad\":\"{}\",", "a".repeat(65 * 1024)), 1);
        assert_eq!(ol(big), Err(ParseError::TooLarge));
        // An upper-case LFS oid; one with "sha256:"; a path not asked for; one twice; past 256 KiB.
        assert!(hf(b1.replace("74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db", "74A4DA8C9FDBCD15BD1F6D01D621410D31C6FC00986F5EB687824E7B93D7A9DB")).is_err());
        assert!(hf(b1.replace("\"oid\":\"74a4", "\"oid\":\"sha256:74a4")).is_err());
        assert!(hf(b1.replace(&format!("\"path\":\"{GGUF}\""), "\"path\":\"other.gguf\"")).is_err());
        let twice = format!("[{0},{0}]", &b1[1..b1.len() - 1]);
        assert!(hf(twice).is_err());
        assert!(hf(b1.replace("\"type\":\"file\"", "\"type\":\"directory\"")).is_err());
        assert!(hf(b1.replace("\"size\":491400032,\"lfs\"", "\"size\":1,\"lfs\"")).is_err(), "LFS size must be the file's");
        let big = b1.replacen("{", &format!("{{\"pad\":\"{}\",", "a".repeat(PATHS_INFO_CAP)), 1);
        assert_eq!(hf(big), Err(ParseError::TooLarge));
        assert_eq!(hf(s("not json")), Err(ParseError::NotJson));
    }

    #[test]
    fn ollama_names_parse_as_ollama_does_and_nothing_else() {
        let p = |n: &str| parse_ollama_name(n).map(|(h, ns, m, t)| format!("{h}|{ns}|{m}|{t}"));
        assert_eq!(p("qwen2.5:0.5b").as_deref(), Some("registry.ollama.ai|library|qwen2.5|0.5b"));
        assert_eq!(p("llama3.2").as_deref(), Some("registry.ollama.ai|library|llama3.2|latest"));
        assert_eq!(p("someone/model:tag").as_deref(), Some("registry.ollama.ai|someone|model|tag"));
        assert_eq!(p("hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M").as_deref(), Some("hf.co|Qwen|Qwen2.5-0.5B-Instruct-GGUF|Q4_K_M"));
        for bad in ["", "../x", "a/../b", "a/b/c/d", "x:..", "x:a/b", "a b", "-x", "x:", "/x", "a..b"] {
            assert_eq!(p(bad), None, "{bad}");
        }
    }

    fn ollama_source() -> Source {
        Source { api: Api::OllamaManifest, host: OLLAMA_HOST.into(), name: "library/qwen2.5".into(), revision: "0.5b".into(), guessed: false }
    }
    fn hf_source(rev: &str, guessed: bool) -> Source {
        Source { api: Api::HfPathsInfo, host: HF_HOST.into(), name: "Qwen/Qwen2.5-0.5B-Instruct-GGUF".into(), revision: rev.into(), guessed }
    }

    #[test]
    fn requests_are_built_from_checked_names_only() {
        let r = request_for(&ollama_source(), &[]).unwrap();
        assert_eq!(r.url, "https://registry.ollama.ai/v2/library/qwen2.5/manifests/0.5b");
        assert_eq!((r.accept, r.form.as_deref(), r.cap), (Some(ACCEPT_MANIFEST), None, MANIFEST_CAP));
        let r = request_for(&hf_source(COMMIT, false), &[s(GGUF), s("sub/a b.gguf")]);
        assert!(r.is_none(), "a file name with a space isn't asked for");
        let r = request_for(&hf_source(COMMIT, false), &[s(GGUF), s("sub/model-00001.safetensors")]).unwrap();
        assert_eq!(r.url, format!("https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/paths-info/{COMMIT}"));
        assert_eq!(r.form.as_deref(), Some("paths=qwen2.5-0.5b-instruct-q4_k_m.gguf&paths=sub%2Fmodel-00001.safetensors"));
        let hfm = Source { host: HF_HOST.into(), name: "Qwen/Qwen2.5-0.5B-Instruct-GGUF".into(), revision: "Q4_K_M".into(), ..ollama_source() };
        assert_eq!(request_for(&hfm, &[]).unwrap().url, "https://huggingface.co/v2/Qwen/Qwen2.5-0.5B-Instruct-GGUF/manifests/Q4_K_M");
        // Never another host, never a path in a name.
        for bad in [
            Source { host: "evil.example".into(), ..ollama_source() },
            Source { name: "library/../x".into(), ..ollama_source() },
            Source { name: "a/b/c".into(), ..ollama_source() },
            Source { revision: "../x".into(), ..ollama_source() },
            Source { host: OLLAMA_HOST.into(), ..hf_source("main", false) },
            Source { name: "Qwen/../x".into(), ..hf_source("main", false) },
            Source { revision: "main/../x".into(), ..hf_source("main", false) },
        ] {
            assert!(request_for(&bad, &[s(GGUF)]).is_none(), "{bad:?}");
        }
        assert!(request_for(&hf_source("main", false), &[s("../x")]).is_none());
        assert!(request_for(&hf_source("main", false), &[]).is_none());
    }

    fn answer(status: u16, body: &'static [u8]) -> impl Fn(&Request) -> Result<(u16, Vec<u8>), NetError> {
        move |_| Ok((status, body.to_vec()))
    }

    #[test]
    fn lookups_say_what_the_publisher_said() {
        let o = ollama_source();
        assert!(matches!(lookup(&o, &[], &answer(200, A1)), Lookup::Published { .. }));
        assert_eq!(lookup(&o, &[], &answer(404, A4)), Lookup::NotListed);
        assert_eq!(lookup(&o, &[], &answer(404, b"<html>not found</html>")), Lookup::Unreachable, "only the registry's own unknown answer");
        assert_eq!(lookup(&o, &[], &answer(401, B3)), Lookup::NotPublic);
        assert_eq!(lookup(&o, &[], &answer(500, b"")), Lookup::Unreachable);
        assert_eq!(lookup(&o, &[], &answer(429, b"")), Lookup::Unreachable);
        assert_eq!(lookup(&o, &[], &answer(200, b"<html>")), Lookup::BadAnswer);
        assert_eq!(lookup(&o, &[], &|_: &Request| Err(NetError::TooLarge)), Lookup::BadAnswer);
        assert_eq!(lookup(&o, &[], &|_: &Request| Err(NetError::OffHost)), Lookup::Unreachable);
        assert_eq!(lookup(&o, &[], &|_: &Request| Err(NetError::Unreachable)), Lookup::Unreachable);
        let h = hf_source(COMMIT, false);
        assert!(matches!(lookup(&h, &[s(GGUF)], &answer(200, B1)), Lookup::Published { .. }));
        assert_eq!(lookup(&h, &[s(GGUF)], &answer(401, B3)), Lookup::NotPublic);
        assert_eq!(lookup(&h, &[s(GGUF)], &answer(404, b"{}")), Lookup::NotListed);
        // A name that isn't one: nothing is sent.
        let never = |_: &Request| -> Result<(u16, Vec<u8>), NetError> { panic!("nothing is sent for a bad name") };
        assert_eq!(lookup(&Source { name: "x/../y".into(), ..h }, &[s(GGUF)], &never), Lookup::BadAnswer);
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
    fn the_transport_follows_same_host_redirects_only_and_caps_the_answer() {
        let req = |url: &str, cap: usize| Request { url: url.into(), accept: Some(ACCEPT_MANIFEST), form: None, cap };
        let t = Duration::from_secs(5);
        // Another host (localhost is not 127.0.0.1): refused.
        let base = serve(vec![http("302 Found", "Location: http://localhost:9/x\r\n", "")]);
        assert_eq!(send(&req(&base, 1024), reqwest::Url::parse(&base).unwrap(), false, t), Err(NetError::OffHost));
        // The same host: followed.
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        drop(l);
        let _ = port;
        let base = serve(vec![http("302 Found", "Location: /next\r\n", ""), http("200 OK", "", "{}")]);
        assert_eq!(send(&req(&base, 1024), reqwest::Url::parse(&base).unwrap(), false, t), Ok((200, b"{}".to_vec())));
        // Past the cap: refused.
        let base = serve(vec![http("200 OK", "", &"a".repeat(2000))]);
        assert_eq!(send(&req(&base, 1024), reqwest::Url::parse(&base).unwrap(), false, t), Err(NetError::TooLarge));
        // The app's transport goes to its two hosts over https only (refused before any connection).
        for url in ["http://registry.ollama.ai/v2/x/y/manifests/z", "https://evil.example/v2/x", "https://registry.ollama.ai:8443/v2/x", "https://user@huggingface.co/api", "https://127.0.0.1/"] {
            assert_eq!(https_transport(&req(url, 1024)), Err(NetError::Unreachable), "{url}");
        }
    }

    // ── Locating, in temp folders ──

    struct OllamaTree {
        _dir: tempfile::TempDir,
        root: PathBuf,
        blob: PathBuf,
        digest: String,
    }

    /// An Ollama models folder with one model `m:tag` (namespace `ns`) whose weights are `weights`.
    fn ollama_tree(host: &str, ns: &str, model: &str, tag: &str, weights: &[u8], projector: Option<&[u8]>) -> OllamaTree {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("models");
        std::fs::create_dir_all(root.join("blobs")).unwrap();
        let mut layers = Vec::new();
        let mut add = |kind: &str, body: &[u8]| {
            let h = sha(body);
            std::fs::write(root.join("blobs").join(format!("sha256-{h}")), body).unwrap();
            layers.push(format!(r#"{{"mediaType":"application/vnd.ollama.image.{kind}","digest":"sha256:{h}","size":{}}}"#, body.len()));
            h
        };
        let h = add("model", weights);
        if let Some(p) = projector {
            add("projector", p);
        }
        add("template", b"{{ .Prompt }}");
        let manifest = format!(r#"{{"schemaVersion":2,"mediaType":"x","config":{{"digest":"sha256:{}","size":1}},"layers":[{}]}}"#, "0".repeat(64), layers.join(","));
        let mdir = root.join("manifests").join(host).join(ns).join(model);
        std::fs::create_dir_all(&mdir).unwrap();
        std::fs::write(mdir.join(tag), manifest).unwrap();
        let blob = root.join("blobs").join(format!("sha256-{h}"));
        OllamaTree { _dir: dir, root, blob, digest: format!("sha256:{h}") }
    }

    #[test]
    fn an_ollama_model_is_found_from_its_blob_and_local_manifest() {
        let t = ollama_tree(OLLAMA_HOST, "library", "m", "tag", b"weights!", Some(b"vision"));
        let l = locate_ollama("m:tag", &t.blob);
        assert_eq!(l.why_not, None);
        assert_eq!(l.source, Some(Source { api: Api::OllamaManifest, host: OLLAMA_HOST.into(), name: "library/m".into(), revision: "tag".into(), guessed: false }));
        assert_eq!(l.files.iter().map(|f| (f.role, f.size)).collect::<Vec<_>>(), [(Role::Weights, 8), (Role::Projector, 6)], "the template isn't a file compared");
        assert_eq!(l.files[0].name_digest.as_deref(), Some(t.digest.as_str()));
        assert!(!l.fallback);
        // Without a readable manifest: the weights alone, by the blob's name.
        std::fs::remove_file(t.root.join("manifests").join(OLLAMA_HOST).join("library").join("m").join("tag")).unwrap();
        let l = locate_ollama("m:tag", &t.blob);
        assert!(l.fallback);
        assert_eq!(l.files.len(), 1);
        // Names that aren't Ollama's, another registry, a blob that isn't one.
        assert_eq!(locate_ollama("../m:tag", &t.blob).why_not, Some(WhyNot::UnknownSource));
        assert_eq!(locate_ollama("private.example/ns/m:tag", &t.blob).why_not, Some(WhyNot::NotPublic));
        assert_eq!(locate_ollama("m:tag", &t.root.join("blobs").join("sha256-zz")).why_not, Some(WhyNot::Unreadable));
        assert_eq!(locate_ollama("m:tag", &t.root.join("elsewhere").join(t.blob.file_name().unwrap())).why_not, Some(WhyNot::Unreadable));
        // hf.co models: Hugging Face's manifest.
        let t = ollama_tree("hf.co", "Qwen", "Repo-GGUF", "Q4_K_M", b"w", None);
        let l = locate_ollama("hf.co/Qwen/Repo-GGUF:Q4_K_M", &t.blob);
        assert_eq!(l.source.unwrap(), Source { api: Api::OllamaManifest, host: HF_HOST.into(), name: "Qwen/Repo-GGUF".into(), revision: "Q4_K_M".into(), guessed: false });
    }

    /// Linux run 10 Dec (B3): Ollama installed as a service keeps its models where this app can't
    /// read them (`/usr/share/ollama`, 0750, user `ollama`). The source still comes from the model's
    /// name (for the logo and "Where it came from"), and the line says why it can't be checked and
    /// what to do; never "Matches".
    #[cfg(unix)]
    #[test]
    fn a_store_owned_by_the_ollama_service_still_gives_the_source_and_says_why() {
        use std::os::unix::fs::PermissionsExt;
        let t = ollama_tree("hf.co", "bartowski", "Repo-GGUF", "Q4_K_M", b"w", None);
        let outer = t._dir.path().to_path_buf();
        std::fs::set_permissions(&outer, std::fs::Permissions::from_mode(0o000)).unwrap();
        let readable = std::fs::read_dir(&t.root).is_ok();
        let l = locate_ollama("hf.co/bartowski/Repo-GGUF:Q4_K_M", &t.blob);
        let lib = locate_ollama("qwen2.5:0.5b", &t.blob);
        std::fs::set_permissions(&outer, std::fs::Permissions::from_mode(0o700)).unwrap();
        if readable {
            return; // running as root: nothing is unreadable here
        }
        assert_eq!(l.why_not, Some(WhyNot::ServiceOwned));
        assert_eq!(l.source.as_ref().map(|s| (s.host.as_str(), s.name.as_str())), Some((HF_HOST, "bartowski/Repo-GGUF")), "the organisation is known from the name");
        assert!(l.files.is_empty());
        assert_eq!(lib.source.as_ref().map(|s| s.name.as_str()), Some("library/qwen2.5"));
        // What the page shows: "Can't be checked", with the reason and what to do.
        let r = rig(b"w", None);
        let v = r.checker.view("ollama", "hf.co/bartowski/Repo-GGUF:Q4_K_M", &l, public(false), Trigger::User);
        assert_eq!(v.state, State::Unreadable);
        assert!(v.line.contains("belong to the Ollama service account"), "{}", v.line);
        assert_eq!(v.line.contains("usermod -aG ollama"), cfg!(target_os = "linux"), "the group advice on Linux: {}", v.line);
        assert!(!v.label.contains("Matches"));
    }

    #[cfg(unix)]
    #[test]
    fn links_out_of_the_ollama_folder_are_not_followed() {
        let t = ollama_tree(OLLAMA_HOST, "library", "m", "tag", b"weights!", None);
        let outside = t._dir.path().join("outside.json");
        std::fs::write(&outside, std::fs::read(t.root.join("manifests/registry.ollama.ai/library/m/tag")).unwrap()).unwrap();
        // A manifest that is a link (even to a real manifest): not read; the weights alone.
        let m = t.root.join("manifests/registry.ollama.ai/library/m/tag");
        std::fs::remove_file(&m).unwrap();
        std::os::unix::fs::symlink(&outside, &m).unwrap();
        assert!(locate_ollama("m:tag", &t.blob).fallback);
        // A blob that leads out of the models folder: unreadable.
        let real = t._dir.path().join("elsewhere.bin");
        std::fs::rename(&t.blob, &real).unwrap();
        std::os::unix::fs::symlink(&real, &t.blob).unwrap();
        assert_eq!(locate_ollama("m:tag", &t.blob).why_not, Some(WhyNot::Unreadable));
    }

    #[cfg(unix)]
    struct HfTree {
        _dir: tempfile::TempDir,
        cache: PathBuf,
        repo: PathBuf,
        snap: PathBuf,
    }

    /// A Hugging Face cache with repo `Org/Repo` at [`COMMIT`], each `(path, bytes, lfs)` a snapshot
    /// link into `blobs/` (LFS files by SHA-256, git files by a 40-hex name).
    #[cfg(unix)]
    fn hf_tree(files: &[(&str, &[u8], bool)]) -> HfTree {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("hub");
        let repo = cache.join("models--Org--Repo");
        let snap = repo.join("snapshots").join(COMMIT);
        std::fs::create_dir_all(repo.join("blobs")).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), COMMIT).unwrap();
        for (path, body, lfs) in files {
            let name = if *lfs { sha(body) } else { "1".repeat(40) + &path.len().to_string()[..0] };
            std::fs::write(repo.join("blobs").join(&name), body).unwrap();
            let entry = snap.join(path);
            std::fs::create_dir_all(entry.parent().unwrap()).unwrap();
            let depth = path.matches('/').count();
            let target = format!("{}blobs/{name}", "../".repeat(depth + 2));
            std::os::unix::fs::symlink(target, &entry).unwrap();
        }
        HfTree { _dir: dir, cache, repo, snap }
    }

    #[cfg(unix)]
    #[test]
    fn a_hugging_face_cache_file_is_found_with_its_repo_version_and_name_fingerprint() {
        let t = hf_tree(&[("model-q4.gguf", b"gguf bytes", true)]);
        let l = locate_path(&t.snap.join("model-q4.gguf"), None);
        assert_eq!(l.why_not, None);
        assert_eq!(l.source, Some(Source { api: Api::HfPathsInfo, host: HF_HOST.into(), name: "Org/Repo".into(), revision: COMMIT.into(), guessed: false }));
        assert_eq!(l.files.len(), 1);
        assert_eq!(l.files[0].rel_name, "model-q4.gguf");
        assert_eq!(l.files[0].name_digest, Some(format!("sha256:{}", sha(b"gguf bytes"))));
        assert!(!l.folder);
        // Reported as the blob itself: the snapshot entry that links to it is found.
        let blob = t.repo.join("blobs").join(sha(b"gguf bytes"));
        let l2 = locate_path(&blob, None);
        assert_eq!(l2.files.first().map(|f| f.rel_name.as_str()), Some("model-q4.gguf"));
        assert_eq!(l2.source, l.source);
        // `..` in the path: refused before anything is read.
        assert_eq!(locate_path(&t.snap.join("..").join(COMMIT).join("model-q4.gguf"), None).why_not, Some(WhyNot::Unreadable));
        // Not a snapshot or blob path of a repo; a folder name that isn't a repo id.
        assert_eq!(locate_path(&t.repo.join("refs/main"), None).why_not, Some(WhyNot::UnknownSource));
        assert_eq!(locate_path(Path::new("/x/models--a..b--c/snapshots/1/f.gguf"), None).why_not, Some(WhyNot::UnknownSource));
        // A plain file anywhere else: where it came from isn't known.
        let plain = t._dir.path().join("x.gguf");
        std::fs::write(&plain, b"x").unwrap();
        assert_eq!(locate_path(&plain, None).why_not, Some(WhyNot::UnknownSource));
        assert_eq!(locate_path(Path::new("relative.gguf"), None).why_not, Some(WhyNot::Unreadable));
    }

    #[cfg(unix)]
    #[test]
    fn snapshot_links_are_checked_and_the_shared_store_stays_inside_the_cache() {
        let t = hf_tree(&[("a.gguf", b"aaa", true)]);
        // A link of the wrong depth: no name fingerprint (the file is read instead).
        let entry = t.snap.join("b.gguf");
        std::fs::write(t.repo.join("blobs").join(sha(b"bbb")), b"bbb").unwrap();
        std::os::unix::fs::symlink(format!("../blobs/{}", sha(b"bbb")), &entry).unwrap();
        assert_eq!(locate_path(&entry, None).why_not, Some(WhyNot::Unreadable), "the wrong depth doesn't even reach the blob");
        assert_eq!(link_digest(Path::new(&format!("../blobs/{}", sha(b"bbb"))), 0), None);
        assert_eq!(link_digest(Path::new(&format!("../../blobs/{}", sha(b"bbb"))), 0), Some(format!("sha256:{}", sha(b"bbb"))));
        assert_eq!(link_digest(Path::new(&format!("../../../blobs/{}", sha(b"bbb"))), 1), Some(format!("sha256:{}", sha(b"bbb"))));
        assert_eq!(link_digest(Path::new(&format!("../../../blobs/{}", sha(b"bbb"))), 0), None, "one ../ too many for its depth");
        assert_eq!(link_digest(Path::new(&format!("../../blobs/{}", sha(b"bbb"))), 1), None, "one ../ too few");
        assert_eq!(link_digest(Path::new(&format!("../../blobs/{}", "1".repeat(40))), 0), None, "a git file's SHA-1");
        assert_eq!(link_digest(Path::new("/etc/passwd"), 0), None);
        // The repo blob is a link into the shared store inside the cache: followed for the bytes.
        let store = t.cache.join("blobs").join("ab");
        std::fs::create_dir_all(&store).unwrap();
        let blob = t.repo.join("blobs").join(sha(b"aaa"));
        std::fs::rename(&blob, store.join("xet1")).unwrap();
        std::os::unix::fs::symlink("../../blobs/ab/xet1", &blob).unwrap();
        let l = locate_path(&t.snap.join("a.gguf"), None);
        assert_eq!(l.why_not, None);
        assert_eq!(l.files[0].name_digest, Some(format!("sha256:{}", sha(b"aaa"))));
        assert!(l.files[0].path.ends_with("blobs/ab/xet1"));
        // A link out of the cache: unreadable.
        let outside = t._dir.path().join("outside.bin");
        std::fs::write(&outside, b"aaa").unwrap();
        std::fs::remove_file(&blob).unwrap();
        std::os::unix::fs::symlink(&outside, &blob).unwrap();
        assert_eq!(locate_path(&t.snap.join("a.gguf"), None).why_not, Some(WhyNot::Unreadable));
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_model_lists_its_weights_and_settings_file() {
        let t = hf_tree(&[("config.json", b"{}", false), ("model.safetensors", b"tensors", true), ("tokenizer.json", b"tok", false)]);
        let l = locate_path(&t.snap, None);
        assert_eq!(l.why_not, None);
        assert!(l.folder);
        assert_eq!(l.files.iter().map(|f| (f.rel_name.as_str(), f.role)).collect::<Vec<_>>(), [("config.json", Role::Config), ("model.safetensors", Role::Weights)]);
        assert_eq!(l.files[0].name_digest, None, "a git file: no SHA-256 name");
        assert_eq!(asked_files(&l), ["config.json", "model.safetensors"], "the settings file is asked for too (D13)");
        // A vLLM repo id served from the cache: `refs/main`'s snapshot.
        let l2 = locate_repo_main("Org/Repo", &t.cache);
        assert_eq!(l2.files.len(), 2);
        assert_eq!(locate_repo_main("Org/Other", &t.cache).why_not, Some(WhyNot::Unreadable));
    }

    #[test]
    fn an_lm_studio_folder_is_a_guessed_source() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("models");
        let file = root.join("Qwen/Qwen2.5-0.5B-Instruct-GGUF").join(GGUF);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, b"gguf").unwrap();
        let l = locate_path(&file, Some(root.clone()));
        assert_eq!(l.source, Some(Source { api: Api::HfPathsInfo, host: HF_HOST.into(), name: "Qwen/Qwen2.5-0.5B-Instruct-GGUF".into(), revision: "main".into(), guessed: true }));
        assert_eq!(l.files[0].rel_name, GGUF);
        assert_eq!(l.files[0].name_digest, None);
        let loose = root.join("loose.gguf");
        std::fs::write(&loose, b"x").unwrap();
        assert_eq!(locate_path(&loose, Some(root)).why_not, Some(WhyNot::UnknownSource));
    }

    /// 17 Dec 2026 (Linux run L11, finding 4): `lms import --symbolic-link` makes a link to the file in
    /// the Hugging Face cache. The link says where the file came from, so it is known, not guessed.
    #[cfg(unix)]
    #[test]
    fn an_lm_studio_model_linked_from_the_hugging_face_cache_keeps_its_source() {
        let t = hf_tree(&[("q4/model.gguf", b"gguf bytes", true), ("config.json", b"{}", false), ("model.safetensors", b"tensors", true)]);
        let root = t._dir.path().join("lmstudio").join("models");
        let want = Source { api: Api::HfPathsInfo, host: HF_HOST.into(), name: "Org/Repo".into(), revision: COMMIT.into(), guessed: false };
        // The folder's name is LM Studio's (`--user-repo`), whatever it is.
        for (i, (folder, target)) in [("Org/Repo", t.snap.join("q4/model.gguf")), ("me/other-name", t.repo.join("blobs").join(sha(b"gguf bytes")))].into_iter().enumerate() {
            let link = root.join(folder).join("model.gguf");
            std::fs::create_dir_all(link.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(target, &link).unwrap();
            let l = locate_path(&link, Some(root.clone()));
            assert_eq!((l.why_not, l.source.as_ref()), (None, Some(&want)), "{i}");
            assert_eq!(l.files.iter().map(|f| (f.rel_name.as_str(), f.name_digest.clone())).collect::<Vec<_>>(), [("q4/model.gguf", Some(format!("sha256:{}", sha(b"gguf bytes"))))]);
        }
        // A linked folder (MLX): the snapshot it points to.
        let folder = root.join("Org/Repo-MLX");
        std::os::unix::fs::symlink(&t.snap, &folder).unwrap();
        let l = locate_path(&folder, Some(root.clone()));
        assert_eq!((l.why_not, l.source.as_ref(), l.folder), (None, Some(&want), true));
        // A link to a file that isn't in such a cache says nothing: as before.
        let plain = t._dir.path().join("elsewhere.gguf");
        std::fs::write(&plain, b"x").unwrap();
        let link = root.join("Org/Repo/elsewhere.gguf");
        std::os::unix::fs::symlink(&plain, &link).unwrap();
        assert_eq!(locate_path(&link, Some(root)).why_not, Some(WhyNot::UnknownSource));
    }

    /// A hard link or a copy (all Windows has without developer mode) points nowhere: it is matched by
    /// its fingerprint once that is known, and stays a guess from its folder until then.
    #[test]
    fn an_lm_studio_copy_is_matched_by_its_fingerprint_never_by_a_guess() {
        let dir = tempfile::tempdir().unwrap();
        let (hub, root) = (dir.path().join("hub"), dir.path().join("models"));
        let hashes = weights::HashCache::new(dir.path().join("hashes.json"));
        // The cache as Windows has it: real files in `snapshots`, `blobs` empty.
        let cached = |repo: &str, commit: &str, name: &str, body: &[u8]| {
            let d = hub.join(format!("models--{}", repo.replace('/', "--")));
            let f = d.join("snapshots").join(commit).join(name);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::create_dir_all(d.join("refs")).unwrap();
            std::fs::write(d.join("refs/main"), COMMIT).unwrap();
            std::fs::write(&f, body).unwrap();
            f
        };
        let of_lms = |folder: &str, from: &Path| {
            let f = root.join(folder).join("m.gguf");
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::hard_link(from, &f).unwrap();
            f
        };
        let know = |f: &Path, body: &[u8]| hashes.put(&weights::file_key(f).unwrap(), &sha(body));
        let at = |f: &Path| locate_path_in(f, Some(root.clone()), &|| hub.clone(), &|| Some(hashes.clone()));
        let says = |l: &Located| l.source.as_ref().map(|s| (s.name.clone(), s.revision.clone(), s.guessed)).unwrap();

        let a = cached("Org/Repo", COMMIT, "q4/a.gguf", b"aaaa");
        let la = of_lms("Org/Repo", &a);
        assert_eq!(says(&at(&la)), ("Org/Repo".into(), "main".into(), true), "no fingerprint is known: a guess");
        know(&la, b"aaaa");
        assert_eq!(says(&at(&la)), ("Org/Repo".into(), "main".into(), true), "the cache's file isn't known yet");
        know(&a, b"aaaa");
        let l = at(&la);
        assert_eq!(says(&l), ("Org/Repo".into(), "main".into(), false));
        assert_eq!((l.files[0].rel_name.as_str(), &l.files[0].path), ("q4/a.gguf", &std::fs::canonicalize(&la).unwrap()), "the file LM Studio runs, under its published name");
        // A folder named otherwise; a version that isn't the main one now.
        let old = "0".repeat(40);
        let b = cached("Org/B", &old, "b.gguf", b"bbbb");
        let lb = of_lms("me/mine", &b);
        know(&b, b"bbbb");
        know(&lb, b"bbbb");
        assert_eq!(says(&at(&lb)), ("Org/B".into(), old.clone(), false));
        // The same file in two repositories, neither of them the folder's: which one isn't known.
        let c = cached("Org/B-copy", &old, "c.gguf", b"bbbb");
        know(&c, b"bbbb");
        assert_eq!(says(&at(&lb)), ("me/mine".into(), "main".into(), true));
        let lc = of_lms("Org/B-copy", &c);
        know(&lc, b"bbbb");
        assert_eq!(says(&at(&lc)), ("Org/B-copy".into(), old.clone(), false), "the folder's own is one of them");
        // The cache's file changed since: its kept fingerprint says nothing about it.
        std::fs::remove_file(&a).unwrap();
        std::fs::write(&a, b"other bytes").unwrap();
        assert!(says(&at(&la)).2);
    }

    #[test]
    fn engines_are_asked_on_this_computer_only() {
        use crate::adapter::AdapterError;
        struct Fixed(Option<String>);
        impl HttpClient for Fixed {
            fn get(&self, _: &str) -> Result<String, AdapterError> {
                self.0.clone().ok_or(AdapterError::Http("connection refused".into()))
            }
            fn post_json(&self, _: &str, _: &str) -> Result<String, AdapterError> {
                self.0.clone().ok_or(AdapterError::Http("HTTP 404 Not Found: model not found".into()))
            }
            fn post_stream(&self, _: &str, _: &str) -> Result<Box<dyn Iterator<Item = Result<String, AdapterError>>>, AdapterError> {
                Err(AdapterError::Http("no".into()))
            }
        }
        let none = Fixed(None);
        assert_eq!(locate(&none, "ollama", "http://10.0.0.5:11434", "m").why_not, Some(WhyNot::Remote));
        assert_eq!(locate(&none, "exo", "http://127.0.0.1:52415", "m").why_not, Some(WhyNot::NoFile));
        assert_eq!(locate(&none, "comfyui", "http://127.0.0.1:8188", "m").why_not, Some(WhyNot::NoFile));
        assert_eq!(locate(&none, "ollama", "http://127.0.0.1:11434", "m").why_not, Some(WhyNot::EngineLost));
        assert_eq!(locate(&none, "llama.cpp", "http://localhost:8080", "m").why_not, Some(WhyNot::EngineOff));
        assert_eq!(locate(&Fixed(Some(r#"{"model_path":""}"#.into())), "llama.cpp", "http://localhost:8080", "m").why_not, Some(WhyNot::NoFile));
        let t = ollama_tree(OLLAMA_HOST, "library", "m", "tag", b"w", None);
        let show = serde_json::json!({ "modelfile": format!("# x\nFROM {}\nTEMPLATE x", t.blob.display()) }).to_string();
        let l = locate(&Fixed(Some(show)), "ollama", "http://127.0.0.1:11434", "m:tag");
        assert_eq!(l.files.len(), 1);
        let props = serde_json::json!({ "model_path": t.blob.display().to_string() }).to_string();
        assert_eq!(locate(&Fixed(Some(props)), "llama.cpp", "http://[::1]:8080", "m").why_not, Some(WhyNot::UnknownSource), "a plain -m file");
        let models = serde_json::json!({ "data": [{ "id": "m", "root": "not a repo" }] }).to_string();
        assert_eq!(locate(&Fixed(Some(models)), "vllm", "http://127.0.0.1:8000", "m").why_not, Some(WhyNot::NoFile));
        let models = serde_json::json!({ "data": [{ "id": "other", "root": "/x" }] }).to_string();
        assert_eq!(locate(&Fixed(Some(models)), "vllm", "http://127.0.0.1:8000", "m").why_not, Some(WhyNot::EngineLost));
    }

    /// D13: Hugging Face's id for a small file is git's blob id. Vectors: the empty blob (git's
    /// well-known id) and a settings file hashed with `git hash-object` (9 Dec 2026).
    #[test]
    fn the_settings_files_id_is_gits_blob_id() {
        assert_eq!(git_blob_id(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391");
        let config = b"{\"architectures\": [\"Qwen2ForCausalLM\"],\n \"hidden_size\": 896}\n";
        assert_eq!(git_blob_id(config), "c2ac6948d3c6a992c5ab3ba0c14e975cbfbc9813");
        // No normalising: the same JSON with Windows line endings is another file.
        let crlf = b"{\"architectures\": [\"Qwen2ForCausalLM\"],\r\n \"hidden_size\": 896}\r\n";
        assert_ne!(git_blob_id(crlf), git_blob_id(config));
    }

    /// SHA-1 matches Hugging Face's id for a settings file and nothing else: one use, in
    /// `git_blob_id`; never in the weights code or anywhere else in the agent.
    #[test]
    fn sha1_is_used_only_for_the_settings_files_id() {
        let name = concat!("SHA1_FOR", "_LEGACY_USE_ONLY");
        let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut stack = vec![src_dir];
        let mut uses = Vec::new();
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    let text = std::fs::read_to_string(&p).unwrap();
                    for (i, _) in text.match_indices(name) {
                        uses.push((p.display().to_string(), i, text.clone()));
                    }
                    for word in [concat!("Sha", "1"), concat!("sha1", "::"), concat!("ring::digest::", "SHA1")] {
                        if p.ends_with("weights.rs") {
                            assert!(!text.contains(word), "weights.rs uses {word}");
                        }
                    }
                }
            }
        }
        assert_eq!(uses.len(), 1, "{:?}", uses.iter().map(|(p, i, _)| (p, i)).collect::<Vec<_>>());
        let (path, at, text) = &uses[0];
        assert!(path.ends_with("weights_check.rs"));
        let start = text[..*at].rfind("\npub fn ").unwrap();
        assert!(text[start..].starts_with("\npub fn git_blob_id("), "SHA-1 outside git_blob_id");
    }

    /// 18 Dec 2026: an answer that drips in never ends a request past its deadline.
    #[test]
    fn an_answer_that_drips_in_ends_at_the_deadline() {
        // A byte every 30 ms, 100 of them (3 s): a request with no deadline of its own reads them all.
        struct Drip(u32);
        impl Read for Drip {
            fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
                if self.0 == 0 {
                    return Ok(0);
                }
                self.0 -= 1;
                std::thread::sleep(Duration::from_millis(30));
                b[0] = b'x';
                Ok(1)
            }
        }
        let t0 = std::time::Instant::now();
        assert_eq!(read_body(Drip(100), 1_000_000, t0 + Duration::from_millis(200)), Err(NetError::Unreachable));
        assert!(t0.elapsed() < Duration::from_secs(5));
        assert_eq!(read_body(&b"abc"[..], 3, t0 + Duration::from_secs(60)), Ok(b"abc".to_vec()));
        assert_eq!(read_body(&b"abcd"[..], 3, t0 + Duration::from_secs(60)), Err(NetError::TooLarge));
    }

    /// The settings file of a folder model in the Hugging Face cache, compared against the listing:
    /// the same; one byte different; missing here; missing from the listing; listed as an LFS file;
    /// too large to be a settings file.
    #[cfg(unix)]
    #[test]
    fn a_folder_models_settings_file_is_compared_by_its_git_blob_id() {
        let config = b"{\"hidden_size\": 896}\n".to_vec();
        let tensors = b"tensors".to_vec();
        let t = hf_tree(&[("config.json", &config, false), ("model.safetensors", &tensors, true)]);
        let l = locate_path(&t.snap, None);
        assert_eq!(l.why_not, None);
        let weights_pub = PubFile { role: Role::Weights, path: Some("model.safetensors".into()), sha256: Some(format!("sha256:{}", sha(&tensors))), git_oid: Some("2".repeat(40)), size: tensors.len() as u64, present: true };
        let cfg_pub = |oid: String| PubFile { role: Role::Config, path: Some("config.json".into()), sha256: None, git_oid: Some(oid), size: config.len() as u64, present: true };
        let read = |f: &LocalFile| HashLook::Done(format!("sha256:{}", sha(&std::fs::read(&f.path).unwrap())));
        let row = |c: &Compared| c.rows.iter().find(|r| r.name == "config.json").cloned().unwrap();
        // The same.
        let same = PublishedSet { files: vec![cfg_pub(git_blob_id(&config)), weights_pub.clone()] };
        let c = compare(&l, &same, &read);
        assert_eq!(c.state, State::Matches);
        assert_eq!((row(&c).same, row(&c).id_kind, c.config_note), (Some(true), IdKind::GitBlob, None));
        assert_eq!(row(&c).published.as_deref(), Some(git_blob_id(&config).as_str()));
        // One byte different (the publisher's has 897): "Different", the settings file named.
        let other = PublishedSet { files: vec![cfg_pub(git_blob_id(b"{\"hidden_size\": 897}\n")), weights_pub.clone()] };
        let c = compare(&l, &other, &read);
        assert_eq!(c.state, State::Differs);
        assert_eq!((row(&c).name.as_str(), row(&c).same), ("config.json", Some(false)));
        // The listing has no settings file at that version: not listed.
        let lacking = parse_hf_paths_info(
            format!(r#"[{{"type":"file","oid":"{}","size":{},"lfs":{{"oid":"{}","size":{},"pointerSize":134}},"path":"model.safetensors"}}]"#, "2".repeat(40), tensors.len(), sha(&tensors), tensors.len()).as_bytes(),
            &asked_files(&l),
        )
        .unwrap();
        assert_eq!(compare(&l, &lacking, &read).state, State::NotListed);
        // Listed as an LFS file: compared by SHA-256 instead.
        let lfs = PublishedSet { files: vec![PubFile { sha256: Some(format!("sha256:{}", sha(&config))), ..cfg_pub("3".repeat(40)) }, weights_pub.clone()] };
        let c = compare(&l, &lfs, &read);
        assert_eq!((c.state, row(&c).id_kind, row(&c).same), (State::Matches, IdKind::Sha256, Some(true)));
        let lfs_other = PublishedSet { files: vec![PubFile { sha256: Some(format!("sha256:{}", sha(b"else"))), ..cfg_pub("3".repeat(40)) }, weights_pub.clone()] };
        assert_eq!(compare(&l, &lfs_other, &read).state, State::Differs);
        // Too large to be a settings file: not compared, and said so.
        let big = vec![b' '; CONFIG_MAX_BYTES as usize + 1];
        let tb = hf_tree(&[("config.json", &big, false), ("model.safetensors", &tensors, true)]);
        let lb = locate_path(&tb.snap, None);
        let c = compare(&lb, &PublishedSet { files: vec![cfg_pub(git_blob_id(&big)), weights_pub.clone()] }, &read);
        assert_eq!((c.state, row(&c).same, c.config_note), (State::Matches, None, Some(ConfigNote::TooLarge)));
        let at_cap = vec![b' '; CONFIG_MAX_BYTES as usize];
        let ta = hf_tree(&[("config.json", &at_cap, false), ("model.safetensors", &tensors, true)]);
        let c = compare(&locate_path(&ta.snap, None), &PublishedSet { files: vec![cfg_pub(git_blob_id(&at_cap)), weights_pub.clone()] }, &read);
        assert_eq!((c.state, row(&c).same), (State::Matches, Some(true)), "exactly at the cap: compared");
        // Missing on this computer: the weights are compared, and the view says the settings file wasn't.
        let tm = hf_tree(&[("model.safetensors", &tensors, true)]);
        let lm = locate_path(&tm.snap, None);
        assert!(lm.config_missing && lm.why_not.is_none());
        assert_eq!(asked_files(&lm), ["model.safetensors"]);
        let c = compare(&lm, &same, &read);
        assert_eq!((c.state, c.config_note), (State::Matches, Some(ConfigNote::Missing)));
        let entry = PubEntry { key: String::new(), at_ms: 0, pinned: true, outcome: Lookup::Published { set: same.clone() } };
        let v = make_view("vllm", "Org/Repo", &lm, c.state, Some(&entry), Some(&c), true, &read, &jiff::tz::TimeZone::UTC);
        assert_eq!(v.note, "The settings file (config.json) wasn't compared: it isn't on this device.");
        // Line endings are a real difference.
        let tc = hf_tree(&[("config.json", b"{\"hidden_size\": 896}\r\n", false), ("model.safetensors", &tensors, true)]);
        assert_eq!(compare(&locate_path(&tc.snap, None), &same, &read).state, State::Differs);
    }

    // ── Comparing ──

    fn ollama_located(name_digest: &str, size: u64) -> Located {
        Located {
            files: vec![LocalFile { role: Role::Weights, rel_name: "weights".into(), path: PathBuf::from("/m/blobs/x"), size, name_digest: Some(name_digest.into()) }],
            source: Some(ollama_source()),
            ..Default::default()
        }
    }

    #[test]
    fn compare_reaches_every_published_state() {
        let a1 = parse_ollama_manifest(A1).unwrap();
        let unknown = |_: &LocalFile| HashLook::Unknown;
        // Same name as published, not read yet: it is read before "matches".
        let l = ollama_located(QWEN_OLLAMA, 397_807_936);
        let c = compare(&l, &a1, &unknown);
        assert_eq!((c.state, c.need.clone(), c.progress), (State::Hashing, vec![0], (0, 397_807_936)));
        assert_eq!(compare(&l, &a1, &|_| HashLook::Pending { done: 100, total: 200 }).progress, (100, 200));
        assert_eq!(compare(&l, &a1, &|_| HashLook::Done(QWEN_OLLAMA.into())).state, State::Matches);
        // The bytes aren't what the name says: damaged.
        assert_eq!(compare(&l, &a1, &|_| HashLook::Done(QWEN_HF.into())).state, State::Damaged);
        // A size other than published with the published name: damaged, without reading.
        assert_eq!(compare(&ollama_located(QWEN_OLLAMA, 5), &a1, &|_| panic!("not read")).state, State::Damaged);
        // Another file than published: differs, without reading.
        let other = ollama_located(QWEN_HF, 491_400_032);
        let c = compare(&other, &a1, &|_| panic!("not read"));
        assert_eq!(c.state, State::Differs);
        assert_eq!(c.rows[0].same, Some(false));
        assert_eq!(compare(&l, &a1, &|_| HashLook::Failed).state, State::Unreadable);
        // A projector the local copy doesn't have (or the other way round): differs.
        let a2 = parse_ollama_manifest(A2).unwrap();
        let l2 = ollama_located(a2.files[0].sha256.as_deref().unwrap(), 4_108_916_992);
        assert_eq!(compare(&l2, &a2, &|f| HashLook::Done(f.name_digest.clone().unwrap())).state, State::Differs);
        // ... unless the local manifest couldn't be read: then only the weights are compared.
        let fallback = Located { fallback: true, ..l2 };
        assert_eq!(compare(&fallback, &a2, &|f| HashLook::Done(f.name_digest.clone().unwrap())).state, State::Matches);
    }

    fn hf_located(guessed: bool, name_digest: Option<&str>, size: u64) -> Located {
        Located {
            files: vec![LocalFile { role: Role::Weights, rel_name: GGUF.into(), path: PathBuf::from("/c/f"), size, name_digest: name_digest.map(str::to_string) }],
            source: Some(hf_source(if guessed { "main" } else { COMMIT }, guessed)),
            ..Default::default()
        }
    }

    #[test]
    fn a_guessed_source_never_says_different() {
        let b1 = parse_hf_paths_info(B1, &[s(GGUF)]).unwrap();
        let g = hf_located(true, None, 491_400_032);
        assert_eq!(compare(&g, &b1, &|_| HashLook::Done(QWEN_HF.into())).state, State::Matches);
        assert_eq!(compare(&g, &b1, &|_| HashLook::Done(QWEN_OLLAMA.into())).state, State::GuessUnmatched);
        assert_eq!(compare(&hf_located(true, None, 1), &b1, &|_| panic!("not read")).state, State::GuessUnmatched);
        let missing = parse_hf_paths_info(b"[]", &[s(GGUF)]).unwrap();
        assert_eq!(compare(&g, &missing, &|_| panic!("not read")).state, State::GuessUnmatched);
        // A reliable source: the same cases say different / not listed.
        let r = hf_located(false, None, 491_400_032);
        assert_eq!(compare(&r, &b1, &|_| HashLook::Done(QWEN_OLLAMA.into())).state, State::Differs);
        assert_eq!(compare(&r, &missing, &|_| panic!("not read")).state, State::NotListed);
        // An HF cache file named by the published fingerprint: still read before "matches".
        let named = hf_located(false, Some(QWEN_HF), 491_400_032);
        assert_eq!(compare(&named, &b1, &|_| HashLook::Unknown).state, State::Hashing);
        assert_eq!(compare(&named, &b1, &|_| HashLook::Done(QWEN_HF.into())).state, State::Matches);
    }

    // ── The checker ──

    struct Rig {
        _dir: tempfile::TempDir,
        checker: Arc<Checker>,
        calls: Arc<AtomicUsize>,
        changed: Arc<Mutex<Vec<String>>>,
        tree: OllamaTree,
    }

    /// A checker over a temp Ollama folder holding `m:tag` with `local` as its weights, whose
    /// registry answers `published` (a manifest listing `published_weights`) — or panics on any call
    /// when `published` is `None`.
    fn rig(local: &[u8], published: Option<(u16, Vec<u8>)>) -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let tree = ollama_tree(OLLAMA_HOST, "library", "m", "tag", local, None);
        let calls = Arc::new(AtomicUsize::new(0));
        let c2 = calls.clone();
        let transport: Arc<Transport> = Arc::new(move |req: &Request| {
            let Some((status, body)) = published.clone() else { panic!("an outside request was made: {}", req.url) };
            assert_eq!(req.url, "https://registry.ollama.ai/v2/library/m/manifests/tag");
            c2.fetch_add(1, Ordering::SeqCst);
            Ok((status, body))
        });
        let changed = Arc::new(Mutex::new(Vec::new()));
        let ch = changed.clone();
        let checker = Checker::new(
            PublishedCache::new(dir.path().join("weights-published.json")),
            Hasher::manual(weights::HashCache::new(dir.path().join("weights-hashes.json"))),
            transport,
            Box::new(|job| job()),
            Box::new(move |e, m| ch.lock().unwrap().push(format!("{e}/{m}"))),
        )
        .with_time_zone(jiff::tz::TimeZone::UTC);
        Rig { _dir: dir, checker, calls, changed, tree }
    }

    fn manifest_for(weights: &[u8]) -> Vec<u8> {
        format!(r#"{{"schemaVersion":2,"layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{}","size":{}}}]}}"#, sha(weights), weights.len()).into_bytes()
    }

    fn now() -> u64 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64
    }
    const PRIVATE: Context = Context { public_network: false, automatic: false, now_ms: 0 };
    fn public(automatic: bool) -> Context {
        Context { public_network: true, automatic, now_ms: now() }
    }

    #[test]
    fn defaults_make_zero_outside_requests() {
        // A private deployment: nothing, even when asked, even for a shared model.
        let r = rig(b"weights", None);
        let loc = locate_ollama("m:tag", &r.tree.blob);
        for ctx in [PRIVATE, Context { automatic: true, ..PRIVATE }] {
            for t in [Trigger::CacheOnly, Trigger::Look, Trigger::User] {
                let v = r.checker.view("ollama", "m:tag", &loc, ctx, t);
                assert_eq!(v.state, State::PrivateDeployment);
                assert!(!v.can_check_now);
            }
            assert_eq!(r.checker.check_now("ollama", "m:tag", &loc, ctx).state, State::PrivateDeployment);
        }
        // The public network, a model not shared with everyone: "not checked" until "Check now".
        let v = r.checker.view("ollama", "m:tag", &loc, public(false), Trigger::Look);
        assert_eq!(v.state, State::NotChecked);
        assert!(v.can_check_now);
        assert_eq!(v.line, "Asks registry.ollama.ai for the published fingerprint. registry.ollama.ai learns that this device has this model.");
        assert!(!r.checker.hasher().run_one_for_tests(), "nothing read either");
        assert_eq!(r.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn check_now_looks_up_reads_once_and_says_matches() {
        let r = rig(b"weights", Some((200, manifest_for(b"weights"))));
        let loc = locate_ollama("m:tag", &r.tree.blob);
        assert_eq!(r.checker.view("ollama", "m:tag", &loc, public(false), Trigger::Look).state, State::NotChecked);
        let v = r.checker.check_now("ollama", "m:tag", &loc, public(false));
        assert_eq!(r.calls.load(Ordering::SeqCst), 1);
        // The lookup ran (inline here); the file is queued to be read.
        assert_eq!(v.state, State::Asking, "the first answer");
        let v = r.checker.view("ollama", "m:tag", &loc, public(false), Trigger::CacheOnly);
        assert_eq!(v.state, State::Hashing);
        assert_eq!(v.label, "Checking this device's copy… 0%");
        assert_eq!(v.progress, Some(Progress { done: 0, total: 7 }));
        r.checker.hasher().run_queued();
        let v = r.checker.view("ollama", "m:tag", &loc, public(false), Trigger::CacheOnly);
        assert_eq!(v.state, State::Matches);
        assert_eq!(v.mark, Some("match"));
        assert_eq!(v.digest, r.tree.digest);
        assert_eq!(v.source_text, "m:tag in the Ollama library");
        assert_eq!(v.line, format!("Same file as m:tag in the Ollama library. Checked {}.", day_words(now(), &jiff::tz::TimeZone::UTC)));
        assert_eq!(v.files[0].same, Some(true));
        assert!(r.changed.lock().unwrap().iter().all(|c| c == "ollama/m:tag") && r.changed.lock().unwrap().len() >= 2, "told after the lookup and after the read");
        // Looking again within a week asks nobody, even for a shared model.
        r.checker.view("ollama", "m:tag", &loc, public(true), Trigger::Look);
        assert_eq!(r.calls.load(Ordering::SeqCst), 1);
        // A week later, a shared model is looked up again by itself; an unshared one isn't.
        let later = Context { now_ms: now() + RECHECK_AFTER_MS + 1, ..public(false) };
        r.checker.view("ollama", "m:tag", &loc, later, Trigger::Look);
        assert_eq!(r.calls.load(Ordering::SeqCst), 1);
        r.checker.view("ollama", "m:tag", &loc, Context { automatic: true, ..later }, Trigger::Look);
        assert_eq!(r.calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_shared_model_is_looked_up_by_itself_and_differs_without_a_read() {
        let r = rig(b"local weights", Some((200, A1.to_vec())));
        let loc = locate_ollama("m:tag", &r.tree.blob);
        assert_eq!(r.checker.view("ollama", "m:tag", &loc, public(true), Trigger::Look).state, State::Asking);
        assert_eq!(r.calls.load(Ordering::SeqCst), 1);
        let v = r.checker.view("ollama", "m:tag", &loc, public(true), Trigger::Look);
        assert_eq!(v.state, State::Differs);
        assert_eq!(v.mark, Some("warn"));
        assert_eq!(v.line, "This file isn't the one the Ollama library lists for m:tag now. It may be an older version or a copy from somewhere else. To get the published file, download the model again.");
        assert!(!r.checker.hasher().run_one_for_tests(), "no read needed");
        // The list marks never start anything.
        assert_eq!(r.checker.view("ollama", "m:tag", &loc, public(true), Trigger::CacheOnly).state, State::Differs);
        assert_eq!(r.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_flipped_byte_reads_as_damaged() {
        let r = rig(b"weights", Some((200, manifest_for(b"weights"))));
        // Flip a byte in the blob (its name still says the original fingerprint).
        std::fs::write(&r.tree.blob, b"weightz").unwrap();
        let loc = locate_ollama("m:tag", &r.tree.blob);
        r.checker.check_now("ollama", "m:tag", &loc, public(false));
        r.checker.hasher().run_queued();
        let v = r.checker.view("ollama", "m:tag", &loc, public(false), Trigger::CacheOnly);
        assert_eq!(v.state, State::Damaged);
        assert_eq!((v.label.as_str(), v.mark), ("This device's copy is damaged", Some("warn")));
    }

    #[test]
    fn failures_and_refusals_have_their_states_and_are_retried_after_an_hour() {
        for (status, body, state, label) in [
            (404u16, A4.to_vec(), State::NotListed, "Can't be checked: not listed"),
            (401, B3.to_vec(), State::NotPublic, "Can't be checked"),
            (503, b"".to_vec(), State::Unreachable, "Couldn't reach the Ollama library"),
            (200, b"<html>".to_vec(), State::BadAnswer, "Couldn't check"),
        ] {
            let r = rig(b"w", Some((status, body)));
            let loc = locate_ollama("m:tag", &r.tree.blob);
            r.checker.check_now("ollama", "m:tag", &loc, public(false));
            let v = r.checker.view("ollama", "m:tag", &loc, public(true), Trigger::Look);
            assert_eq!((v.state, v.label.as_str()), (state, label));
            assert_eq!(r.calls.load(Ordering::SeqCst), 1, "{state:?}: not asked again at once");
            let hour = Context { now_ms: now() + RETRY_AFTER_MS + 1, ..public(true) };
            r.checker.view("ollama", "m:tag", &loc, hour, Trigger::Look);
            let expect = if matches!(state, State::Unreachable | State::BadAnswer) { 2 } else { 1 };
            assert_eq!(r.calls.load(Ordering::SeqCst), expect, "{state:?}");
        }
        let r = rig(b"w", Some((404, A4.to_vec())));
        let loc = locate_ollama("m:tag", &r.tree.blob);
        r.checker.check_now("ollama", "m:tag", &loc, public(false));
        let v = r.checker.view("ollama", "m:tag", &loc, public(false), Trigger::CacheOnly);
        assert_eq!(v.line, "The Ollama library doesn't list m:tag. It may have been made on this device.");
        assert!(v.can_check_now);
    }

    #[test]
    fn a_fixed_versions_answer_is_kept_on_check_now() {
        let dir = tempfile::tempdir().unwrap();
        let cache = PublishedCache::new(dir.path().join("p.json"));
        let pinned = hf_source(COMMIT, false);
        let key = answer_key(&pinned, &[s(GGUF)]);
        cache.put(PubEntry { key: key.clone(), at_ms: 0, pinned: true, outcome: Lookup::Published { set: PublishedSet::default() } });
        assert!(cache.get(&key).unwrap().fresh(u64::MAX), "forever");
        cache.forget(&key);
        assert!(cache.get(&key).is_some(), "not forgotten");
        let main = answer_key(&hf_source("main", false), &[s(GGUF)]);
        cache.put(PubEntry { key: main.clone(), at_ms: 0, pinned: false, outcome: Lookup::NotListed });
        assert!(!cache.get(&main).unwrap().fresh(RECHECK_AFTER_MS));
        cache.forget(&main);
        assert!(cache.get(&main).is_none());
    }

    #[test]
    fn views_without_a_file_say_why_in_plain_words() {
        let r = rig(b"w", None);
        let v = |l: Located, engine: &str| r.checker.view(engine, "m", &l, public(true), Trigger::User);
        let x = v(Located::why(WhyNot::NoFile), "exo");
        assert_eq!((x.state, x.line.as_str(), x.can_check_now), (State::NoFile, "Exo doesn't say which file it runs.", false));
        assert_eq!(v(Located::why(WhyNot::Remote), "ollama").line, "It runs on another peer.");
        assert_eq!(v(Located::why(WhyNot::EngineOff), "ollama").line, "Ollama isn't answering on this device.");
        assert_eq!(v(Located::why(WhyNot::EngineLost), "lm-studio").line, "LM Studio doesn't have this model any more.");
        assert_eq!(v(Located::why(WhyNot::EngineLost), "ollama").state, State::EngineOff);
        assert_eq!(v(Located::why(WhyNot::UnknownSource), "llama.cpp").line, "Where this file came from isn't known.");
        assert_eq!(v(Located::why(WhyNot::NotPublic), "ollama").line, "Where it came from isn't public.");
        assert_eq!(v(Located::why(WhyNot::Unreadable), "ollama").line, "This device's copy can't be read by the app.");
        assert_eq!(r.calls.load(Ordering::SeqCst), 0);
        // A folder model: the settings file is compared by its git blob id (D13).
        let files_dir = tempfile::tempdir().unwrap();
        std::fs::write(files_dir.path().join("config.json"), b"{}").unwrap();
        let folder = Located {
            files: vec![
                LocalFile { role: Role::Config, rel_name: "config.json".into(), path: files_dir.path().join("config.json"), size: 2, name_digest: None },
                LocalFile { role: Role::Weights, rel_name: "model.safetensors".into(), path: "/c/m".into(), size: 7, name_digest: Some(format!("sha256:{}", sha(b"tensors"))) },
            ],
            source: Some(Source { name: "Org/Repo".into(), ..hf_source(COMMIT, false) }),
            folder: true,
            ..Default::default()
        };
        let set = PublishedSet {
            files: vec![
                PubFile { role: Role::Config, path: Some("config.json".into()), sha256: None, git_oid: Some(git_blob_id(b"{}")), size: 2, present: true },
                PubFile { role: Role::Weights, path: Some("model.safetensors".into()), sha256: Some(format!("sha256:{}", sha(b"tensors"))), git_oid: Some("1".repeat(40)), size: 7, present: true },
            ],
        };
        let look = |f: &LocalFile| if f.role == Role::Weights { HashLook::Done(f.name_digest.clone().unwrap()) } else { HashLook::Done(format!("sha256:{}", sha(b"{}"))) };
        let c = compare(&folder, &set, &look);
        assert_eq!(c.state, State::Matches);
        let entry = PubEntry { key: String::new(), at_ms: 1_765_238_400_000, pinned: true, outcome: Lookup::Published { set } };
        let view = make_view("vllm", "Org/Repo", &folder, c.state, Some(&entry), Some(&c), true, &look, &jiff::tz::TimeZone::UTC);
        assert_eq!(view.note, "", "compared: no note");
        assert_eq!((view.files[0].same, view.files[0].id_kind), (Some(true), IdKind::GitBlob));
        assert_eq!(view.files[0].local.as_deref(), Some(git_blob_id(b"{}").as_str()));
        assert_eq!(view.source_text, "Org/Repo on Hugging Face (version 9217f5d)");
        assert_eq!(view.line, "Same file as Org/Repo on Hugging Face (version 9217f5d). Checked 9 Dec 2025.");
        // The folder's single value is computed the way `weights::digest_now` does it.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), b"{}").unwrap();
        std::fs::write(dir.path().join("model.safetensors"), b"tensors").unwrap();
        assert_eq!(view.digest, weights::digest_now(dir.path()).unwrap());
        // A single Hugging Face file names itself.
        let one = hf_located(false, Some(QWEN_HF), 491_400_032);
        let words = source_words(one.source.as_ref().unwrap(), &one);
        assert_eq!(words, format!("{GGUF} in Qwen/Qwen2.5-0.5B-Instruct-GGUF on Hugging Face (version 9217f5d)"));
        let g = hf_located(true, None, 1);
        assert_eq!(source_words(g.source.as_ref().unwrap(), &g), format!("{GGUF} in Qwen/Qwen2.5-0.5B-Instruct-GGUF on Hugging Face"));
    }

    #[test]
    fn the_card_maker_notes_and_the_percentage_follow_the_state() {
        assert!(card_note(State::Differs).contains("anyone can see it isn't the published file"));
        let d = card_note(State::Damaged);
        assert!(d.starts_with("This model's file is damaged") && d.contains("Download the model again"));
        assert!(!d.contains("anyone can see"), "an Ollama card states the saved name's fingerprint, not the damaged bytes");
        for st in [State::Matches, State::NotListed, State::Hashing, State::Unreachable] {
            assert_eq!(card_note(st), "");
        }
        // floor(done * 100 / total): the contract's example.
        let l = Located::default();
        let (label, _) = words(State::Hashing, "ollama", None, &l, None, (159_123_174, 397_807_936), false, &jiff::tz::TimeZone::UTC);
        assert_eq!(label, "Checking this device's copy… 39%");
    }

    #[test]
    fn a_located_models_link_names_the_organisation_for_its_logo() {
        let with = |src: Source| Located { source: Some(src), ..Default::default() };
        assert_eq!(with(hf_source(COMMIT, false)).link_org().as_deref(), Some("Qwen"));
        assert_eq!(with(Source { name: "unsloth/gemma-3-4b-it-GGUF".into(), ..hf_source(COMMIT, false) }).link_org().as_deref(), Some("unsloth"));
        assert_eq!(with(hf_source("main", true)).link_org(), None, "an LM Studio folder is a guess");
        assert_eq!(with(Source { name: "gpt2".into(), ..hf_source(COMMIT, false) }).link_org(), None, "no organisation");
        let hf_ollama = Source { host: HF_HOST.into(), name: "bartowski/Repo-GGUF".into(), revision: "Q4_K_M".into(), ..ollama_source() };
        assert_eq!(with(hf_ollama).link_org().as_deref(), Some("bartowski"));
        assert_eq!(with(ollama_source()).link_org(), None, "the Ollama library is a registry");
        assert_eq!(with(Source { name: "someone/model".into(), ..ollama_source() }).link_org(), None);
        assert_eq!(Located::why(WhyNot::UnknownSource).link_org(), None);
    }

    // ── The label is display only (design §8) ──

    /// Files that decide trust, routing, reputation, credits, scoring, cards, adverts or the
    /// model-info reply. None of them may read the check's result.
    #[test]
    fn nothing_that_decides_trust_routing_or_credit_reads_the_check() {
        let mut files: Vec<(&str, &str)> = vec![
            ("protocol/src/trust.rs", include_str!("../../protocol/src/trust.rs")),
            ("protocol/src/router.rs", include_str!("../../protocol/src/router.rs")),
            ("protocol/src/award.rs", include_str!("../../protocol/src/award.rs")),
            ("protocol/src/credit.rs", include_str!("../../protocol/src/credit.rs")),
            ("protocol/src/payout.rs", include_str!("../../protocol/src/payout.rs")),
            ("protocol/src/receipts.rs", include_str!("../../protocol/src/receipts.rs")),
            ("protocol/src/verify.rs", include_str!("../../protocol/src/verify.rs")),
            ("protocol/src/logprob.rs", include_str!("../../protocol/src/logprob.rs")),
            ("protocol/src/refpool.rs", include_str!("../../protocol/src/refpool.rs")),
            ("protocol/src/attest.rs", include_str!("../../protocol/src/attest.rs")),
            ("agent/src/consumer.rs", include_str!("consumer.rs")),
            ("agent/src/gateway.rs", include_str!("gateway.rs")),
            ("agent/src/prompt_score.rs", include_str!("prompt_score.rs")),
            ("agent/src/side_scorer.rs", include_str!("side_scorer.rs")),
            ("agent/src/attest.rs", include_str!("attest.rs")),
            ("agent/src/receipt.rs", include_str!("receipt.rs")),
            ("agent/src/swarm_sync.rs", include_str!("swarm_sync.rs")),
            ("agent/src/provider.rs", include_str!("provider.rs")),
            ("agent/src/cards.rs", include_str!("cards.rs")),
        ];
        // All of the network crate.
        let net = Path::new(env!("CARGO_MANIFEST_DIR")).join("../network/src");
        let mut stack = vec![net];
        let mut owned = Vec::new();
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    owned.push((p.display().to_string(), std::fs::read_to_string(&p).unwrap()));
                }
            }
        }
        assert!(owned.iter().any(|(p, _)| p.ends_with("card.rs")), "the network crate was scanned");
        files.extend(owned.iter().map(|(p, s)| (p.as_str(), s.as_str())));
        for (path, src) in files {
            for word in ["weights_check", "WeightsCheck", "published_digest"] {
                assert!(!src.contains(word), "{path} mentions {word}: the label must not reach trust, routing or credit");
            }
        }
        // And the network and protocol crates can't reach the agent at all.
        for manifest in [include_str!("../../network/Cargo.toml"), include_str!("../../protocol/Cargo.toml")] {
            assert!(!manifest.contains("openhydra-agent"), "a lower crate depends on the agent");
        }
    }

    /// A card and a group advert are the same bytes whatever the check says. (The model-info reply
    /// is built from the detected model's `weight_digest` in `provider.rs`, which the source scan
    /// above keeps free of the check.)
    #[test]
    fn a_card_and_an_advert_are_the_same_whether_the_check_says_matches_or_differs() {
        use crate::adapter::DetectedModel;
        use openhydra_network::membership::{keypair_public_hex, sign_credential, MembershipCredential, CAP_PROVIDE, CAP_SERVE};
        let keys = tempfile::tempdir().unwrap();
        let root = openhydra_network::identity::Identity::generate(&keys.path().join("root.key")).unwrap();
        let provider = openhydra_network::identity::Identity::generate(&keys.path().join("provider.key")).unwrap();
        let swarm = keypair_public_hex(&root.keypair).unwrap();
        let cred = sign_credential(
            MembershipCredential::new_unsigned(keypair_public_hex(&provider.keypair).unwrap(), "", "Acme", 1_000, 4_000_000_000_000).granting(CAP_SERVE | CAP_PROVIDE).schema3(),
            &root.keypair,
        )
        .unwrap();
        let build = || {
            let m = DetectedModel { engine_ref: "m:tag".into(), canonical_id: String::new(), family: "qwen2".into(), params: "0.5B".into(), quant: "Q4_K_M".into(), size_bytes: 7, weight_digest: QWEN_OLLAMA.into(), tool_calling: Default::default(), decision: Default::default() };
            let card = crate::cards::build_card(&m, "m:tag", "12D3KooWtest", 1_000, 3_600, Default::default(), None, None);
            let advert = openhydra_network::swarm_blob::sign_advert(&swarm, vec!["m:tag".into()], cred.clone(), 2_000, &provider.keypair).unwrap();
            (serde_json::to_vec(&card).unwrap(), serde_json::to_vec(&advert).unwrap())
        };
        // The check's caches where the app keeps them in this process (temp files in tests).
        let published = weights::default_cache().unwrap().path().with_file_name(format!("oh-weights-published-{}.json", std::process::id()));
        let cache = PublishedCache::new(published.clone());
        let key = answer_key(&ollama_source(), &[]);
        cache.put(PubEntry { key: key.clone(), at_ms: now(), pinned: false, outcome: Lookup::Published { set: parse_ollama_manifest(A1).unwrap() } });
        let matches = build();
        cache.put(PubEntry { key, at_ms: now(), pinned: false, outcome: Lookup::Published { set: parse_ollama_manifest(B4).unwrap() } });
        let differs = build();
        assert_eq!(matches, differs);
        let _ = std::fs::remove_file(published);
    }

    // ── "Published file, by Ollama's record" (contract, Changed 11 Dec 2026) ──

    /// The digests Ollama's `/api/show` names for a model: the first blob `FROM` is the weights,
    /// later blob `FROM`s vision parts, blob `ADAPTER`s adapters. Comments and non-blob lines don't
    /// count; no weights blob, no record.
    #[test]
    fn ollamas_record_is_the_blob_names_in_its_modelfile() {
        let (w, p, a) = ("a".repeat(64), "b".repeat(64), "c".repeat(64));
        let mf = format!(
            "# Modelfile generated by \"ollama show\"\n# FROM m:tag\nFROM /usr/share/ollama/.ollama/models/blobs/sha256-{w}\nTEMPLATE \"{{{{ .Prompt }}}}\"\nADAPTER /usr/share/ollama/.ollama/models/blobs/sha256-{a}\nFROM C:\\Users\\x\\.ollama\\models\\blobs\\sha256-{p}\nPARAMETER stop \"<|im_end|>\"\nLICENSE \"\"\"FROM /x/blobs/sha256-{a}\"\"\"\n"
        );
        let r = ollama_record(&mf).expect("a record");
        assert_eq!(r, vec![(Role::Weights, format!("sha256:{w}")), (Role::Adapter, format!("sha256:{a}")), (Role::Projector, format!("sha256:{p}"))]);
        assert_eq!(ollama_record(&format!("FROM /m/blobs/sha256-{w}")), Some(vec![(Role::Weights, format!("sha256:{w}"))]));
        assert_eq!(ollama_record("FROM qwen2.5:0.5b\nTEMPLATE x"), None, "no weights blob");
        assert_eq!(ollama_record(&format!("FROM /m/blobs/sha256-{}", "g".repeat(64))), None, "not hex");
        assert_eq!(ollama_record(&format!("ADAPTER /m/blobs/sha256-{a}")), None, "an adapter alone");
        assert_eq!(ollama_record(""), None);
    }

    fn by_record(layers: &[(Role, &[u8])]) -> Located {
        Located {
            source: Some(Source { api: Api::OllamaManifest, host: OLLAMA_HOST.into(), name: "library/m".into(), revision: "tag".into(), guessed: false }),
            why_not: Some(WhyNot::ServiceOwned),
            record: Some(layers.iter().map(|(r, b)| (*r, format!("sha256:{}", sha(b)))).collect()),
            ..Default::default()
        }
    }

    fn manifest_with(layers: &[(&str, &[u8])]) -> Vec<u8> {
        let l: Vec<String> = layers.iter().map(|(k, b)| format!(r#"{{"mediaType":"application/vnd.ollama.image.{k}","digest":"sha256:{}","size":{}}}"#, sha(b), b.len())).collect();
        format!(r#"{{"schemaVersion":2,"layers":[{}]}}"#, l.join(",")).into_bytes()
    }

    /// Item 2 (owner, 11 Dec): the files can't be read, but Ollama's record names the published
    /// fingerprints: "Published file, by Ollama's record", never "Matches", no mark, said plainly.
    #[test]
    fn an_unreadable_store_is_checked_by_ollamas_record_and_never_reads_as_matches() {
        let r = rig(b"w", Some((200, manifest_for(b"w"))));
        let loc = by_record(&[(Role::Weights, b"w")]);
        // Not looked up by itself unless allowed; the button is there.
        let v = r.checker.view("ollama", "m:tag", &loc, public(false), Trigger::Look);
        assert_eq!((v.state, v.can_check_now), (State::NotChecked, true));
        assert_eq!(r.calls.load(Ordering::SeqCst), 0);
        assert_eq!(r.checker.check_now("ollama", "m:tag", &loc, public(false)).state, State::Asking);
        assert_eq!(r.calls.load(Ordering::SeqCst), 1);
        let v = r.checker.view("ollama", "m:tag", &loc, public(false), Trigger::CacheOnly);
        assert_eq!(v.state, State::RecordMatches);
        assert_eq!(v.label, "Published file, by Ollama's record");
        assert!(!v.label.contains("Matches") && v.mark.is_none() && v.card_note.is_empty(), "{v:?}");
        let todo = if cfg!(target_os = "linux") {
            "To let it check the file itself, add your account to the ollama group (sudo usermod -aG ollama $USER), then sign out and back in."
        } else {
            "To let it check the file itself, give your account permission to read Ollama's model folder."
        };
        assert_eq!(
            v.line,
            format!("Ollama's own record of this model lists the same fingerprints as m:tag in the Ollama library. The model files belong to the Ollama service account, so this app didn't read the file itself: it relied on Ollama's record. Checked {}. {todo}", day_words(now(), &jiff::tz::TimeZone::UTC))
        );
        assert_eq!(v.digest, format!("sha256:{}", sha(b"w")));
        assert_eq!(v.files.len(), 1);
        assert_eq!((v.files[0].local.clone(), v.files[0].published.clone(), v.files[0].same, v.files[0].size), (Some(v.digest.clone()), Some(v.digest.clone()), Some(true), 0));
        assert!(v.can_check_now);
        assert!(!r.checker.hasher().run_one_for_tests(), "nothing is read");
        let json = serde_json::to_value(&v).unwrap();
        assert_eq!(json["state"], "record_matches");
        assert_eq!(json["mark"], serde_json::Value::Null);
        // Ollama's record differs from the registry: a mismatch "by Ollama's record".
        let r = rig(b"w", Some((200, manifest_for(b"published"))));
        r.checker.check_now("ollama", "m:tag", &loc, public(false));
        let v = r.checker.view("ollama", "m:tag", &loc, public(false), Trigger::CacheOnly);
        assert_eq!(v.state, State::RecordDiffers);
        assert_eq!(v.label, "Different from the published file, by Ollama's record");
        assert_eq!(v.line, "Ollama's own record of this model doesn't list the fingerprints the Ollama library lists for m:tag now. The model files belong to the Ollama service account, so this app didn't read the file itself: it relied on Ollama's record. It may be an older version or a copy from somewhere else. To get the published file, download the model again.");
        assert_eq!(v.mark, Some("warn"));
        assert_eq!(v.card_note, "By Ollama's record, this model's file is different from the published one. Download the model again to share the published file.");
        assert_eq!(serde_json::to_value(&v).unwrap()["state"], "record_differs");
        // Automatic lookups follow the same rule as for a readable file.
        let r = rig(b"w", Some((200, manifest_for(b"w"))));
        assert_eq!(r.checker.view("ollama", "m:tag", &loc, public(true), Trigger::Look).state, State::Asking);
        assert_eq!(r.calls.load(Ordering::SeqCst), 1);
        assert_eq!(r.checker.view("ollama", "m:tag", &loc, public(true), Trigger::Look).state, State::RecordMatches);
        // The publisher's other answers read as they do for a readable file.
        let r = rig(b"w", Some((404, A4.to_vec())));
        r.checker.check_now("ollama", "m:tag", &loc, public(false));
        assert_eq!(r.checker.view("ollama", "m:tag", &loc, public(false), Trigger::CacheOnly).state, State::NotListed);
    }

    /// A private deployment asks nobody for it, even on a click; without Ollama's record it stays
    /// "Can't be checked" with the service-account line.
    #[test]
    fn the_record_check_keeps_every_existing_rule() {
        let r = rig(b"w", None);
        let loc = by_record(&[(Role::Weights, b"w")]);
        for ctx in [PRIVATE, Context { automatic: true, ..PRIVATE }] {
            for t in [Trigger::CacheOnly, Trigger::Look, Trigger::User] {
                let v = r.checker.view("ollama", "m:tag", &loc, ctx, t);
                assert_eq!((v.state, v.can_check_now), (State::PrivateDeployment, false));
            }
            assert_eq!(r.checker.check_now("ollama", "m:tag", &loc, ctx).state, State::PrivateDeployment);
        }
        // The list marks never start a lookup.
        assert_eq!(r.checker.view("ollama", "m:tag", &loc, public(true), Trigger::CacheOnly).state, State::NotChecked);
        let no_record = Located { record: None, ..loc.clone() };
        let v = r.checker.view("ollama", "m:tag", &no_record, public(true), Trigger::User);
        assert_eq!((v.state, v.can_check_now), (State::Unreadable, false));
        assert!(v.line.contains("belong to the Ollama service account"));
        // A record on any other unreadable model is not used: only the service-owned store.
        let other = Located { why_not: Some(WhyNot::Unreadable), ..loc };
        assert_eq!(r.checker.view("ollama", "m:tag", &other, public(true), Trigger::User).state, State::Unreadable);
        assert_eq!(r.calls.load(Ordering::SeqCst), 0);
    }

    /// Per role: the same fingerprints, as many of each.
    #[test]
    fn the_record_is_compared_layer_by_layer() {
        let check = |layers: &[(Role, &[u8])], published: &[(&str, &[u8])]| {
            let r = rig(b"w", Some((200, manifest_with(published))));
            let loc = by_record(layers);
            r.checker.check_now("ollama", "m:tag", &loc, public(false));
            r.checker.view("ollama", "m:tag", &loc, public(false), Trigger::CacheOnly)
        };
        let v = check(&[(Role::Weights, b"w"), (Role::Projector, b"p")], &[("model", b"w"), ("projector", b"p"), ("template", b"t")]);
        assert_eq!(v.state, State::RecordMatches);
        assert_eq!(v.files.iter().map(|f| (f.name.as_str(), f.same)).collect::<Vec<_>>(), vec![("weights", Some(true)), ("vision part", Some(true))]);
        let v = check(&[(Role::Weights, b"w"), (Role::Projector, b"p")], &[("model", b"w"), ("projector", b"q")]);
        assert_eq!(v.state, State::RecordDiffers);
        assert_eq!(v.files.iter().map(|f| f.same).collect::<Vec<_>>(), vec![Some(true), Some(false)]);
        // A published layer the record doesn't have.
        let v = check(&[(Role::Weights, b"w")], &[("model", b"w"), ("projector", b"p")]);
        assert_eq!(v.state, State::RecordDiffers);
        assert_eq!(v.files.last().map(|f| (f.local.clone(), f.same)), Some((None, Some(false))));
        // A layer the publisher doesn't have.
        assert_eq!(check(&[(Role::Weights, b"w"), (Role::Adapter, b"a")], &[("model", b"w")]).state, State::RecordDiffers);
        assert_eq!(check(&[(Role::Weights, b"w"), (Role::Adapter, b"a")], &[("model", b"w"), ("adapter", b"a")]).state, State::RecordMatches);
    }

    /// The real check wins: a store the app can read never gets a record; one owned by the Ollama
    /// service gets the record from `/api/show`.
    #[cfg(unix)]
    #[test]
    fn the_record_is_made_only_when_the_store_cant_be_read() {
        use crate::adapter::AdapterError;
        use std::os::unix::fs::PermissionsExt;
        struct Show(String);
        impl HttpClient for Show {
            fn get(&self, _: &str) -> Result<String, AdapterError> {
                Err(AdapterError::Http("no".into()))
            }
            fn post_json(&self, _: &str, _: &str) -> Result<String, AdapterError> {
                Ok(self.0.clone())
            }
            fn post_stream(&self, _: &str, _: &str) -> Result<Box<dyn Iterator<Item = Result<String, AdapterError>>>, AdapterError> {
                Err(AdapterError::Http("no".into()))
            }
        }
        let t = ollama_tree(OLLAMA_HOST, "library", "m", "tag", b"w", None);
        let show = Show(serde_json::json!({ "modelfile": format!("FROM {}\n", t.blob.display()) }).to_string());
        let l = locate(&show, "ollama", "http://127.0.0.1:11434", "m:tag");
        assert_eq!((l.why_not, l.record.clone(), l.files.len()), (None, None, 1), "readable: the real check");
        let outer = t._dir.path().to_path_buf();
        std::fs::set_permissions(&outer, std::fs::Permissions::from_mode(0o000)).unwrap();
        let readable = std::fs::read_dir(&t.root).is_ok();
        let l = locate(&show, "ollama", "http://127.0.0.1:11434", "m:tag");
        std::fs::set_permissions(&outer, std::fs::Permissions::from_mode(0o700)).unwrap();
        if readable {
            return; // running as root: nothing is unreadable here
        }
        assert_eq!(l.why_not, Some(WhyNot::ServiceOwned));
        assert_eq!(l.record, Some(vec![(Role::Weights, t.digest.clone())]));
        assert!(l.files.is_empty());
    }

    /// Run 3 follow-up (11 Dec): the evidence that an Ollama model found by its name is the file the
    /// registry publishes under that name: a kept answer of the check, compared from what this
    /// computer already holds (kept fingerprints of the files now behind the name, or Ollama's
    /// record), ends in a match. It asks nobody and reads nothing.
    #[test]
    fn run3_evidence_is_a_kept_match_for_the_files_now_behind_the_name() {
        let ev = |r: &Rig, loc: &Located| {
            let published = PublishedCache::new(r._dir.path().join("weights-published.json"));
            let hashes = weights::HashCache::new(r._dir.path().join("weights-hashes.json"));
            let look = kept_look(&hashes);
            published_evidence(&published, &look, loc)
        };
        // Matches: evidence, once the check has looked it up and read the file.
        let r = rig(b"weights", Some((200, manifest_for(b"weights"))));
        let loc = locate_ollama("m:tag", &r.tree.blob);
        assert!(!ev(&r, &loc), "never checked");
        assert_eq!(r.calls.load(Ordering::SeqCst), 0, "the evidence asks nobody");
        r.checker.check_now("ollama", "m:tag", &loc, public(false));
        assert!(!ev(&r, &loc), "looked up, not read yet");
        r.checker.hasher().run_queued();
        assert!(ev(&r, &loc));
        assert_eq!(r.calls.load(Ordering::SeqCst), 1, "still one lookup: the check's own");
        // Other files behind the name now (another copy, the same size): gone.
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(&r.tree.blob, b"weightz").unwrap();
        assert!(!ev(&r, &locate_ollama("m:tag", &r.tree.blob)), "the kept fingerprint is for the old file");
        assert!(!r.checker.hasher().run_one_for_tests(), "the evidence read nothing");
        // Differs, not listed (a name the registry doesn't have), not published: no evidence.
        for (local, answer) in [(b"local".as_slice(), (200u16, manifest_for(b"published"))), (b"w", (404, A4.to_vec())), (b"w", (401, B3.to_vec()))] {
            let r = rig(local, Some(answer));
            let loc = locate_ollama("m:tag", &r.tree.blob);
            r.checker.check_now("ollama", "m:tag", &loc, public(false));
            r.checker.hasher().run_queued();
            assert!(!ev(&r, &loc));
        }
        // By Ollama's record: the same; a record that differs: none.
        let r = rig(b"w", Some((200, manifest_for(b"w"))));
        let rec = by_record(&[(Role::Weights, b"w")]);
        r.checker.check_now("ollama", "m:tag", &rec, public(false));
        assert!(ev(&r, &rec));
        assert!(!ev(&r, &by_record(&[(Role::Weights, b"other")])), "a record that changed");
        let r = rig(b"w", Some((200, manifest_for(b"published"))));
        r.checker.check_now("ollama", "m:tag", &rec, public(false));
        assert!(!ev(&r, &rec));
        // A file that can't be found or read: none.
        assert!(!ev(&r, &Located::why(WhyNot::EngineOff)));
    }

    /// The weaker result stays on this computer: no other source file names it.
    #[test]
    fn the_record_states_are_named_only_by_the_check() {
        let mut stack = vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), Path::new(env!("CARGO_MANIFEST_DIR")).join("../network/src")];
        let mut seen = 0;
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("weights_check.rs") {
                    let src = std::fs::read_to_string(&p).unwrap();
                    seen += 1;
                    for word in ["RecordMatches", "RecordDiffers", "record_matches", "record_differs", "ollama_record"] {
                        assert!(!src.contains(word), "{} names {word}", p.display());
                    }
                }
            }
        }
        assert!(seen > 50, "the sources were scanned");
    }

    /// Step 9, by hand on a Mac with Ollama running `qwen2.5:0.5b` (asks registry.ollama.ai):
    /// `TMPDIR=<scratch> cargo test -p openhydra-agent --lib weights_check::tests::live -- --ignored --nocapture`.
    /// The real model folder is only read; every cache and copy is in the temp folder.
    #[test]
    #[ignore = "asks registry.ollama.ai and the local Ollama"]
    fn live_ollama_matches_differs_and_damaged() {
        // Reads the engines on their DEFAULT addresses: run only when asked for in so many words
        // (21 Dec: on a developer's machine those are their own engines).
        if std::env::var("OPENHYDRA_LIVE_DEFAULT_ENGINES").as_deref() != Ok("1") {
            eprintln!("skipped: set OPENHYDRA_LIVE_DEFAULT_ENGINES=1 to read the engines on their default addresses");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mk = |name: &str| {
            Checker::new(
                PublishedCache::new(dir.path().join(format!("{name}-published.json"))),
                Hasher::manual(weights::HashCache::new(dir.path().join(format!("{name}-hashes.json")))),
                Arc::new(https_transport),
                Box::new(|job| job()),
                Box::new(|_, _| {}),
            )
        };
        let ctx = Context { public_network: true, automatic: false, now_ms: now() };
        let run = |c: &Arc<Checker>, loc: &Located| {
            let started = std::time::Instant::now();
            let first = c.check_now("ollama", "qwen2.5:0.5b", loc, ctx);
            c.hasher().run_queued();
            let v = c.view("ollama", "qwen2.5:0.5b", loc, ctx, Trigger::CacheOnly);
            eprintln!("first {:?}, then {:?} in {:?}: {} / {}\n  files {:?}", first.state, v.state, started.elapsed(), v.label, v.line, v.files);
            v
        };
        // matches: the real model, found through the running Ollama.
        let real = locate_local("ollama", "qwen2.5:0.5b");
        eprintln!("located: source {:?}, files {:?}, why_not {:?}", real.source, real.files.iter().map(|f| (&f.rel_name, f.size, &f.name_digest)).collect::<Vec<_>>(), real.why_not);
        let v = run(&mk("real"), &real);
        assert_eq!(v.state, State::Matches);
        assert_eq!(v.digest, QWEN_OLLAMA);
        let blob = real.files[0].path.clone();
        // The same read on the app's background worker (background priority): how long it takes.
        let bg = Hasher::new(weights::HashCache::new(dir.path().join("bg-hashes.json")));
        let started = std::time::Instant::now();
        bg.request(&blob, Priority::User, (s("ollama"), s("qwen2.5:0.5b")), None);
        while !matches!(bg.status(&blob), HashStatus::Done(_)) {
            std::thread::sleep(Duration::from_millis(50));
        }
        eprintln!("background-priority read of {} bytes: {:?}", real.files[0].size, started.elapsed());
        let manifest = std::fs::read(blob.parent().unwrap().parent().unwrap().join("manifests/registry.ollama.ai/library/qwen2.5/0.5b")).unwrap();
        // differs: a temp Ollama folder whose manifest (copied, then altered) names another file.
        let other = dir.path().join("differs/models");
        std::fs::create_dir_all(other.join("blobs")).unwrap();
        std::fs::create_dir_all(other.join("manifests/registry.ollama.ai/library/qwen2.5")).unwrap();
        let body = b"not the published weights";
        let h = sha(body);
        std::fs::write(other.join("blobs").join(format!("sha256-{h}")), body).unwrap();
        let altered = String::from_utf8(manifest.clone()).unwrap().replace("c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515", &h).replace("397807936", &body.len().to_string());
        std::fs::write(other.join("manifests/registry.ollama.ai/library/qwen2.5/0.5b"), altered).unwrap();
        let v = run(&mk("differs"), &locate_ollama("qwen2.5:0.5b", &other.join("blobs").join(format!("sha256-{h}"))));
        assert_eq!(v.state, State::Differs);
        // damaged: a temp copy of the real blob with one byte flipped, under its original name.
        let dmg = dir.path().join("damaged/models");
        std::fs::create_dir_all(dmg.join("blobs")).unwrap();
        std::fs::create_dir_all(dmg.join("manifests/registry.ollama.ai/library/qwen2.5")).unwrap();
        std::fs::write(dmg.join("manifests/registry.ollama.ai/library/qwen2.5/0.5b"), &manifest).unwrap();
        let copy = dmg.join("blobs").join(blob.file_name().unwrap());
        std::fs::copy(&blob, &copy).unwrap();
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new().read(true).write(true).open(&copy).unwrap();
            let mut b = [0u8; 1];
            f.seek(SeekFrom::Start(200_000_000)).unwrap();
            std::io::Read::read_exact(&mut f, &mut b).unwrap();
            f.seek(SeekFrom::Start(200_000_000)).unwrap();
            f.write_all(&[b[0] ^ 0x01]).unwrap();
        }
        let v = run(&mk("damaged"), &locate_ollama("qwen2.5:0.5b", &copy));
        assert_eq!(v.state, State::Damaged);
    }


    /// D13, by hand against a real Hugging Face cache folder model (asks huggingface.co):
    /// `OH_LIVE_SNAPSHOT=<…/models--org--name/snapshots/<commit>> cargo test -p openhydra-agent --lib
    /// weights_check::tests::live_folder -- --ignored --nocapture`. The folder is only read; the
    /// changed copies are made in the temp folder.
    #[cfg(unix)]
    #[test]
    #[ignore = "asks huggingface.co about a real folder model"]
    fn live_folder_model_settings_file() {
        let snap = PathBuf::from(std::env::var("OH_LIVE_SNAPSHOT").expect("OH_LIVE_SNAPSHOT"));
        let dir = tempfile::tempdir().unwrap();
        let run = |name: &str, loc: &Located| -> View {
            let c = Checker::new(
                PublishedCache::new(dir.path().join(format!("{name}-published.json"))),
                Hasher::manual(weights::HashCache::new(dir.path().join(format!("{name}-hashes.json")))),
                Arc::new(https_transport),
                Box::new(|job| job()),
                Box::new(|_, _| {}),
            );
            let ctx = Context { public_network: true, automatic: false, now_ms: now() };
            let first = c.check_now("vllm", "m", loc, ctx);
            c.hasher().run_queued();
            let v = c.view("vllm", "m", loc, ctx, Trigger::CacheOnly);
            eprintln!("[{name}] first {:?} then {:?}: {} / {}\n  note {:?}\n  digest {}", first.state, v.state, v.label, v.line, v.note, v.digest);
            for r in &v.files {
                eprintln!("  {} ({:?}, {:?}, {} bytes): local {:?} published {:?} same {:?}", r.name, r.role, r.id_kind, r.size, r.local, r.published, r.same);
            }
            v
        };
        let real = locate_path(&snap, None);
        eprintln!("located: {:?} folder {} files {:?}", real.source, real.folder, real.files.iter().map(|f| (&f.rel_name, f.role, f.size, &f.name_digest)).collect::<Vec<_>>());
        assert_eq!(run("real", &real).state, State::Matches);
        // Copies of the whole cache folder (links kept), one byte changed in one file each.
        let repo = snap.parent().unwrap().parent().unwrap();
        let copy = |tag: &str, file: &str| -> PathBuf {
            let to = dir.path().join(tag).join(repo.file_name().unwrap());
            std::fs::create_dir_all(dir.path().join(tag)).unwrap();
            let st = std::process::Command::new("cp").arg("-RP").arg(repo).arg(&to).status().unwrap();
            assert!(st.success());
            let snap_copy = to.join("snapshots").join(snap.file_name().unwrap());
            let blob = std::fs::canonicalize(snap_copy.join(file)).unwrap();
            assert!(blob.starts_with(std::fs::canonicalize(&to).unwrap()), "the copy's own blob, not the original");
            let mut b = std::fs::read(&blob).unwrap();
            let at = b.len() / 2;
            b[at] ^= 0x01;
            std::fs::write(&blob, b).unwrap();
            snap_copy
        };
        let v = run("config-changed", &locate_path(&copy("cfg", "config.json"), None));
        assert_eq!(v.state, State::Differs);
        assert!(v.files.iter().any(|r| r.name == "config.json" && r.same == Some(false)));
        let v = run("weights-changed", &locate_path(&copy("wts", "model.safetensors"), None));
        assert_eq!(v.state, State::Damaged);
    }

}
