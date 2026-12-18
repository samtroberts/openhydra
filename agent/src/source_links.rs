// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The source links this computer **found** for its models, kept in a small file
//! (`~/.openhydra/model-sources.json`) that the sharing process and `card export` read
//! (model-source-link design §4, pass 2a).
//!
//! Why a file: the code that finds a link (`crate::model_source`, which asks the engine on this
//! computer where its files came from) must stay out of `provider.rs` and `cards.rs`, which a test
//! keeps free of anything that could turn a display label into trust. Those files read only the
//! finished links from here: plain text, checked against the link grammar.
//!
//! Precedence (decision of the source-link design §3.3): a link the sharer **typed** (the share
//! policy's `sources`) wins over a **found** one; a guessed one is never in this file (S10).
//!
//! ```json
//! { "version": 2, "found": { "ollama": { "qwen2.5:0.5b": "ollama:library/qwen2.5@0.5b" } } }
//! ```
//! Keyed by engine (its detection label: `ollama`, `llama.cpp`, `lm-studio`, …), then by the
//! engine's model id: two engines on one computer can serve files of the same name with different
//! sources, and a stated source must be the one of the file actually served (live run 10 Dec,
//! defect 2). A value this build can't read is ignored; a version-1 file (keyed by name alone, which
//! can't say which engine's file it was) is read as none and rewritten at the next scan.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

/// The file's format version.
const VERSION: u32 = 2;

/// Found links: engine label → engine model id → link.
pub type Found = BTreeMap<String, BTreeMap<String, String>>;
/// The largest file read.
const MAX_FILE_BYTES: u64 = 1024 * 1024;
/// Read again at least this often even when its time and size look unchanged.
const RECHECK: Duration = Duration::from_secs(5);

#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct File {
    version: u32,
    #[serde(default)]
    found: Found,
}

/// Keep only links this build reads (and drop engines left with none).
fn readable(found: &Found) -> Found {
    found
        .iter()
        .map(|(e, m)| (e.clone(), m.iter().filter(|(_, l)| openhydra_network::source_link::parse(l).is_some()).map(|(k, v)| (k.clone(), v.clone())).collect::<BTreeMap<_, _>>()))
        .filter(|(_, m)| !m.is_empty())
        .collect()
}

/// The found link for `model` as served by `engine`. With no engine (it can't be told which one
/// serves the name), only a link every engine listing the name agrees on; none when they differ.
pub fn resolve(found: &Found, engine: Option<&str>, model: &str) -> Option<String> {
    match engine {
        Some(e) => found.get(e).and_then(|m| m.get(model)).cloned(),
        None => {
            let mut links = found.values().filter_map(|m| m.get(model));
            let first = links.next()?;
            links.all(|l| l == first).then(|| first.clone())
        }
    }
}

/// The file beside the share policy or the made-cards list: `model-sources.json`.
pub fn default_path(beside: &Path) -> PathBuf {
    beside.with_file_name("model-sources.json")
}

/// The found links at `path`, only those this build reads. A missing or damaged file is none.
pub fn read_file(path: &Path) -> Found {
    if std::fs::metadata(path).map_or(true, |m| m.len() > MAX_FILE_BYTES) {
        return BTreeMap::new();
    }
    std::fs::read(path)
        .ok()
        .and_then(|raw| serde_json::from_slice::<File>(crate::bom::strip_bytes(&raw)).ok())
        .filter(|f| f.version == VERSION)
        .map(|f| readable(&f.found))
        .unwrap_or_default()
}

/// Write `found` to `path` (temporary file, then rename). Only readable links are written.
pub fn write_file(path: &Path, found: &Found) -> Result<(), String> {
    let found = readable(found);
    let json = serde_json::to_vec_pretty(&File { version: VERSION, found }).map_err(|e| e.to_string())?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("Couldn't keep the models' sources: {e}"))?;
    }
    crate::file_access::write_private(path, &json).map_err(|e| format!("Couldn't keep the models' sources: {e}"))
}

/// The link to state for a model: the typed one when it reads, else the found one.
pub fn pick(typed: Option<&str>, found: Option<&str>) -> Option<String> {
    typed
        .filter(|l| openhydra_network::source_link::parse(l).is_some())
        .or(found.filter(|l| openhydra_network::source_link::parse(l).is_some()))
        .map(str::to_string)
}

/// The found links, re-read when the file changes (for the sharing process).
pub struct FoundSources {
    path: Option<PathBuf>,
    state: Mutex<Cache>,
}

#[derive(Default)]
struct Cache {
    stamp: Option<(SystemTime, u64)>,
    read_at: Option<Instant>,
    links: Found,
}

impl FoundSources {
    /// No file: no found links.
    pub fn none() -> Self {
        FoundSources { path: None, state: Mutex::new(Cache::default()) }
    }

    pub fn from_file(path: PathBuf) -> Self {
        FoundSources { path: Some(path), state: Mutex::new(Cache::default()) }
    }

    /// The found link for `engine_ref` as served by `engine` (see [`resolve`]), if any.
    pub fn get(&self, engine: Option<&str>, engine_ref: &str) -> Option<String> {
        let path = self.path.as_ref()?;
        let mut c = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let stamp = std::fs::metadata(path).ok().and_then(|m| Some((m.modified().ok()?, m.len())));
        if stamp != c.stamp || c.read_at.is_none_or(|t| t.elapsed() >= RECHECK) {
            c.links = read_file(path);
            c.stamp = stamp;
            c.read_at = Some(Instant::now());
        }
        resolve(&c.links, engine, engine_ref)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(entries: &[(&str, &str, &str)]) -> Found {
        let mut f = Found::new();
        for (e, m, l) in entries {
            f.entry(e.to_string()).or_default().insert(m.to_string(), l.to_string());
        }
        f
    }

    #[test]
    fn found_links_round_trip_and_typed_ones_win() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model-sources.json");
        let mut m = found(&[("ollama", "qwen2.5:0.5b", "ollama:library/qwen2.5@0.5b"), ("ollama", "bad", "https://evil.example/x")]);
        write_file(&path, &m).unwrap();
        let back = read_file(&path);
        assert_eq!(back["ollama"].len(), 1, "an unreadable link is never written");
        let f = FoundSources::from_file(path.clone());
        assert_eq!(f.get(Some("ollama"), "qwen2.5:0.5b").as_deref(), Some("ollama:library/qwen2.5@0.5b"));
        assert_eq!(f.get(Some("ollama"), "other"), None);
        assert_eq!(FoundSources::none().get(Some("ollama"), "qwen2.5:0.5b"), None);
        // Typed wins; a typed one that doesn't read leaves the found one.
        assert_eq!(pick(Some("hf:a/b@main"), Some("ollama:library/x@1")).as_deref(), Some("hf:a/b@main"));
        assert_eq!(pick(Some("nonsense"), Some("ollama:library/x@1")).as_deref(), Some("ollama:library/x@1"));
        assert_eq!(pick(None, None), None);
        // A changed file is read again.
        m.get_mut("ollama").unwrap().insert("qwen2.5:0.5b".to_string(), "hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF@main".to_string());
        write_file(&path, &m).unwrap();
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(f.get(Some("ollama"), "qwen2.5:0.5b").as_deref(), Some("hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF@main"));
        // A damaged file is none.
        std::fs::write(&path, "{").unwrap();
        assert!(read_file(&path).is_empty());
    }

    /// Live run 10 Dec, defect 2: the same name in two engines. Each engine's own link; with the
    /// serving engine unknown, a link only when they agree; a version-1 file (by name alone) is none.
    #[test]
    fn the_same_name_in_two_engines_keeps_each_engines_own_source() {
        let two = found(&[("ollama", "q", "ollama:library/qwen2.5@0.5b"), ("llama.cpp", "q", "hf:Qwen/Q-GGUF@main")]);
        assert_eq!(resolve(&two, Some("ollama"), "q").as_deref(), Some("ollama:library/qwen2.5@0.5b"));
        assert_eq!(resolve(&two, Some("llama.cpp"), "q").as_deref(), Some("hf:Qwen/Q-GGUF@main"));
        assert_eq!(resolve(&two, Some("vllm"), "q"), None);
        assert_eq!(resolve(&two, None, "q"), None, "can't tell which: none");
        let agree = found(&[("ollama", "q", "hf:Qwen/Q-GGUF@main"), ("llama.cpp", "q", "hf:Qwen/Q-GGUF@main")]);
        assert_eq!(resolve(&agree, None, "q").as_deref(), Some("hf:Qwen/Q-GGUF@main"));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model-sources.json");
        std::fs::write(&path, r#"{"version":1,"found":{"q":"ollama:library/qwen2.5@0.5b"}}"#).unwrap();
        assert!(read_file(&path).is_empty(), "a version-1 file can't say which engine: none");
    }
}
