// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Engine auto-detection (`--engine-kind auto`) and the multi-engine adapter.
//!
//! [`detect_engines`] probes the standard local ports for the engines OpenHydra speaks —
//! each with the engine's *own* adapter, so the readiness check is exactly the fingerprint
//! that adapter uses (`/api/tags`, `/props`, `/v1/models`) and a hit already yields the
//! model list. Probes run concurrently with a short connect timeout so a dead port can't
//! stall startup.
//!
//! [`MultiAdapter`] is the payoff: it *is* an [`EngineAdapter`], so it drops straight into
//! the generic provider with no changes. Its `detect_models` re-runs detection and returns
//! the **union** of every live engine's models (so one node advertises all of them); its
//! `serve_stream` routes each request to the adapter that owns the requested model. Because
//! detection re-runs on every provider re-announce tick, an engine or model started *after*
//! the agent is picked up within one interval — no restart.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use crate::adapter::{AdapterError, DetectedModel, EngineAdapter, InferenceRequest, ServeOutcome};
use crate::adapters::comfyui::{ComfyUiAdapter, DEFAULT_COMFYUI_URL};
use crate::adapters::exo::{ExoAdapter, DEFAULT_EXO_URL};
use crate::adapters::llama_cpp::{LlamaCppAdapter, DEFAULT_LLAMACPP_URL};
use crate::adapters::ollama::{OllamaAdapter, DEFAULT_OLLAMA_URL};
use crate::adapters::openai::{OpenAiAdapter, DEFAULT_LM_STUDIO_URL, DEFAULT_MOEX_URL, DEFAULT_SGLANG_URL, DEFAULT_VLLM_URL};
use crate::http::ReqwestClient;

/// Connect timeout for a detection probe. Localhost refuses instantly when a port is dead,
/// so this only bounds the rare case of a silently-dropping port.
const PROBE_CONNECT_TIMEOUT: Duration = Duration::from_secs(1);

/// A live engine found by [`detect_engines`]: its label, base URL, a ready-to-use adapter,
/// and the models it currently serves.
pub struct DetectedEngine {
    /// Short engine label for logs (`"ollama"`, `"lm-studio"`, `"llama.cpp"`, `"vllm"`, `"exo"`).
    pub label: &'static str,
    /// The base URL it answered on.
    pub url: &'static str,
    /// An adapter bound to `url`, reused for serving (built once, no re-detection cost).
    pub adapter: SharedAdapter,
    /// Models the engine serves right now (possibly empty — the server is up but idle).
    pub models: Vec<DetectedModel>,
}

/// An engine adapter shared between the route table and any in-flight serve (an `Arc` so a
/// serve that's running when detection swaps the table keeps its adapter alive).
pub type SharedAdapter = Arc<dyn EngineAdapter + Send + Sync>;

/// One entry in the probe table: how to reach and build one engine's adapter.
struct ProbeSpec {
    label: &'static str,
    url: &'static str,
    /// Build the adapter. The flag enables auto-identified prompt scoring (Track A2-Logprob) on the
    /// OpenAI-compatible engines; the others can't score and ignore it.
    build: fn(&str, bool) -> Result<SharedAdapter, AdapterError>,
}

fn probe_specs() -> Vec<ProbeSpec> {
    // ollama (/api/tags) and llama.cpp (/props) have unique fingerprints; the rest share
    // /v1/models and are distinguished by their (distinct) default ports.
    vec![
        ProbeSpec { label: "ollama", url: DEFAULT_OLLAMA_URL, build: build_ollama },
        ProbeSpec { label: "llama.cpp", url: DEFAULT_LLAMACPP_URL, build: build_llamacpp },
        ProbeSpec { label: "lm-studio", url: DEFAULT_LM_STUDIO_URL, build: build_lmstudio },
        ProbeSpec { label: "vllm", url: DEFAULT_VLLM_URL, build: build_vllm },
        ProbeSpec { label: "sglang", url: DEFAULT_SGLANG_URL, build: build_sglang },
        ProbeSpec { label: "moex", url: DEFAULT_MOEX_URL, build: build_moex },
        ProbeSpec { label: "exo", url: DEFAULT_EXO_URL, build: build_exo },
        ProbeSpec { label: "comfyui", url: DEFAULT_COMFYUI_URL, build: build_comfyui },
    ]
}

/// The standard local address of the engine labelled `label` (as [`DetectedEngine::label`]), the
/// one detection probes; `None` for a label detection doesn't use.
pub fn engine_url(label: &str) -> Option<&'static str> {
    probe_specs().into_iter().find(|s| s.label == label).map(|s| s.url)
}

fn probe_client() -> Result<ReqwestClient, AdapterError> {
    ReqwestClient::with_connect_timeout(PROBE_CONNECT_TIMEOUT)
}

fn build_ollama(u: &str, _scoring: bool) -> Result<SharedAdapter, AdapterError> {
    Ok(Arc::new(OllamaAdapter::new(u, probe_client()?)))
}
fn build_llamacpp(u: &str, scoring: bool) -> Result<SharedAdapter, AdapterError> {
    let adapter = LlamaCppAdapter::new(u, probe_client()?);
    Ok(Arc::new(if scoring { adapter.with_auto_prompt_scoring() } else { adapter }))
}
/// An OpenAI-compatible engine at `u`. With `scoring`, the prompt-scoring API is identified from the
/// engine itself on the first challenge — port 1234 is LM Studio's default but also mistral.rs's,
/// and the label is only a guess from the port.
fn build_openai(u: &str, name: &'static str, scoring: bool) -> Result<SharedAdapter, AdapterError> {
    let adapter = OpenAiAdapter::new(u, name, probe_client()?);
    Ok(Arc::new(if scoring { adapter.with_auto_prompt_scoring() } else { adapter }))
}
fn build_lmstudio(u: &str, scoring: bool) -> Result<SharedAdapter, AdapterError> {
    build_openai(u, "lm-studio", scoring)
}
fn build_vllm(u: &str, scoring: bool) -> Result<SharedAdapter, AdapterError> {
    build_openai(u, "vllm", scoring)
}
fn build_sglang(u: &str, scoring: bool) -> Result<SharedAdapter, AdapterError> {
    build_openai(u, "sglang", scoring)
}
/// moex returns no `logprobs`, so prompt scoring can't run on it: never enabled, even when asked.
fn build_moex(u: &str, _scoring: bool) -> Result<SharedAdapter, AdapterError> {
    build_openai(u, "moex", false)
}
fn build_comfyui(u: &str, _scoring: bool) -> Result<SharedAdapter, AdapterError> {
    Ok(Arc::new(ComfyUiAdapter::new(u, probe_client()?)))
}
fn build_exo(u: &str, _scoring: bool) -> Result<SharedAdapter, AdapterError> {
    // Exo needs its own adapter (detects placed-and-ready models via /state, not the
    // /v1/models catalog) — see [`crate::adapters::exo`].
    Ok(Arc::new(ExoAdapter::new(u, probe_client()?)))
}

/// Probe every standard engine port concurrently and return the ones that answered, in the
/// [`probe_specs`] order. An engine is "found" when its adapter's `detect_models` succeeds
/// (server up), even if it currently serves zero models.
pub fn detect_engines() -> Vec<DetectedEngine> {
    detect_engines_with(false)
}

/// As [`detect_engines`], with auto-identified prompt scoring enabled on the OpenAI-compatible
/// engines when `scoring` is set.
pub fn detect_engines_with(scoring: bool) -> Vec<DetectedEngine> {
    let handles: Vec<_> = probe_specs()
        .into_iter()
        .map(|spec| std::thread::spawn(move || probe_one(spec, scoring)))
        .collect();
    handles.into_iter().filter_map(|h| h.join().ok().flatten()).collect()
}

/// As [`detect_engines`], with what each engine found says about memory (18 Dec 2026), for the
/// desktop's Engines screen only: each engine's own probe thread asks, after its models, so one slow
/// engine doesn't hold up the rest. The provider never calls this: its detection is unchanged, and the
/// figures never reach an announcement, a card or a status endpoint ([`crate::engine_memory`]).
pub fn detect_engines_with_memory() -> Vec<(DetectedEngine, Option<crate::engine_memory::EngineMemory>)> {
    let handles: Vec<_> = probe_specs()
        .into_iter()
        .map(|spec| {
            std::thread::spawn(move || {
                let engine = probe_one(spec, false)?;
                let memory = crate::http::probing(|| engine.adapter.memory_report());
                Some((engine, memory))
            })
        })
        .collect();
    handles.into_iter().filter_map(|h| h.join().ok().flatten()).collect()
}

fn probe_one(spec: ProbeSpec, scoring: bool) -> Option<DetectedEngine> {
    let adapter = (spec.build)(spec.url, scoring).ok()?;
    // Most ports have no engine: finding nothing there is logged at debug level, not as a warning.
    match crate::http::probing(|| adapter.detect_models()) {
        Ok(models) => Some(DetectedEngine { label: spec.label, url: spec.url, adapter, models }),
        Err(_) => None, // connection refused / wrong service on the port → not this engine
    }
}

/// The routing state built from a set of detected engines: which adapter serves each model
/// id, and the de-duplicated union of models to announce.
struct RouteTable {
    routes: HashMap<String, SharedAdapter>,
    /// The detection label of the engine each model is routed to.
    labels: HashMap<String, &'static str>,
    models: Vec<DetectedModel>,
}

/// Build the route table from detected engines. The union is de-duplicated by model id
/// (`engine_ref`); on a collision the **first** engine in detection order wins (so the more
/// canonical engines — ollama, llama.cpp — take precedence over the generic OpenAI ones).
fn build_routes(engines: &[DetectedEngine]) -> RouteTable {
    let mut routes: HashMap<String, SharedAdapter> = HashMap::new();
    let mut labels: HashMap<String, &'static str> = HashMap::new();
    let mut models = Vec::new();
    for engine in engines {
        for model in &engine.models {
            if routes.contains_key(&model.engine_ref) {
                continue; // first engine to claim this model id keeps it
            }
            routes.insert(model.engine_ref.clone(), engine.adapter.clone());
            labels.insert(model.engine_ref.clone(), engine.label);
            models.push(model.clone());
        }
    }
    RouteTable { routes, labels, models }
}

/// A composite [`EngineAdapter`] over every locally-detected engine: announces the union of
/// their models and routes each serve to the engine that owns the model. Re-detects on every
/// `detect_models` call (the provider calls it on each re-announce tick), so engines/models
/// that appear after startup are absorbed with no restart.
pub struct MultiAdapter {
    table: RwLock<RouteTable>,
    /// Enable auto-identified prompt scoring on the OpenAI-compatible engines it detects.
    scoring: bool,
    /// The engines the last detection found (`None` before the first), so an engine that appears
    /// or stops answering is logged once, not on every scan.
    seen: std::sync::Mutex<Option<Vec<&'static str>>>,
}

/// The engines that appeared and the ones that stopped answering between two detections.
fn engine_changes(before: &[&'static str], now: &[&'static str]) -> (Vec<&'static str>, Vec<&'static str>) {
    let appeared = now.iter().filter(|l| !before.contains(l)).copied().collect();
    let gone = before.iter().filter(|l| !now.contains(l)).copied().collect();
    (appeared, gone)
}

impl MultiAdapter {
    /// An empty multi-adapter; the first `detect_models` populates it by probing.
    pub fn new() -> Self {
        Self { table: RwLock::new(RouteTable { routes: HashMap::new(), labels: HashMap::new(), models: Vec::new() }), scoring: false, seen: Default::default() }
    }

    /// Enable prompt scoring (`provide --engine-kind auto --prompt-scoring auto`): each detected
    /// vLLM / SGLang / patched-mistral.rs engine answers with its own API, identified on first use.
    pub fn with_auto_prompt_scoring(mut self) -> Self {
        self.scoring = true;
        self
    }

    /// Log once when an engine appears or stops answering (the first detection is summed up by the
    /// provider's own "auto-detected" line). Plain lines, like the agent's other status lines, so
    /// the default log filter keeps them.
    fn note_engines(&self, engines: &[DetectedEngine]) {
        let now: Vec<&'static str> = engines.iter().map(|e| e.label).collect();
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(before) = seen.as_deref() {
            let (appeared, gone) = engine_changes(before, &now);
            for label in appeared {
                let url = engines.iter().find(|e| e.label == label).map_or("", |e| e.url);
                eprintln!("openhydra-agent: engine {label} is answering at {url}");
            }
            for label in gone {
                eprintln!("openhydra-agent: engine {label} stopped answering");
            }
        }
        *seen = Some(now);
    }

    #[cfg(test)]
    fn from_engines(engines: Vec<DetectedEngine>) -> Self {
        Self { table: RwLock::new(build_routes(&engines)), scoring: false, seen: Default::default() }
    }
}

impl Default for MultiAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineAdapter for MultiAdapter {
    fn engine_name(&self) -> &'static str {
        "auto"
    }

    fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
        let engines = detect_engines_with(self.scoring);
        self.note_engines(&engines);
        let table = build_routes(&engines);
        let models = table.models.clone();
        // F-C6: recover from a poisoned lock instead of silently skipping the
        // update — otherwise we'd return (and announce) `models` while the route
        // table the serve path reads stays stale, a hard-to-debug mismatch.
        *self.table.write().unwrap_or_else(|e| e.into_inner()) = table;
        Ok(models)
    }

    fn serve_stream(
        &self,
        request: &InferenceRequest,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<ServeOutcome, AdapterError> {
        // Resolve the owning adapter under a short read lock (clone the Arc, then release),
        // so a concurrent re-detection swapping the table can't unmap an in-flight serve.
        let adapter =
            self.table.read().ok().and_then(|t| t.routes.get(&request.model_ref).cloned());
        match adapter {
            Some(adapter) => adapter.serve_stream(request, on_delta),
            None => Err(AdapterError::Http(format!(
                "no local engine serves model '{}' (auto mode)",
                request.model_ref
            ))),
        }
    }

    fn score_prompt(&self, model_ref: &str, token_ids: &[u32]) -> Result<Vec<f32>, AdapterError> {
        let adapter = self.table.read().ok().and_then(|t| t.routes.get(model_ref).cloned());
        match adapter {
            Some(adapter) => adapter.score_prompt(model_ref, token_ids),
            None => Err(AdapterError::Http(format!("no local engine serves model '{model_ref}' (auto mode)"))),
        }
    }

    fn weights_path(&self, model_ref: &str) -> Option<std::path::PathBuf> {
        let adapter = self.table.read().ok().and_then(|t| t.routes.get(model_ref).cloned());
        adapter.and_then(|a| a.weights_path(model_ref))
    }

    /// The prompt count of a stopped answer (fix round 12, P7-1), from the engine that serves it.
    fn count_prompt(&self, request: &InferenceRequest) -> Option<u64> {
        let adapter = self.table.read().ok().and_then(|t| t.routes.get(&request.model_ref).cloned());
        adapter.and_then(|a| a.count_prompt(request))
    }

    /// The engine (detection label) the route table sends `model_ref` to: the first that listed it.
    fn serving_engine(&self, model_ref: &str) -> Option<&'static str> {
        self.table.read().ok().and_then(|t| t.labels.get(model_ref).copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::{ChatMessage, EngineMetrics};

    /// A fake adapter that emits its own tag as the single delta, so a serve test can tell
    /// *which* engine handled the request.
    struct FakeAdapter {
        tag: &'static str,
    }
    impl EngineAdapter for FakeAdapter {
        fn engine_name(&self) -> &'static str {
            self.tag
        }
        fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
            Ok(vec![])
        }
        fn serve_stream(
            &self,
            _request: &InferenceRequest,
            on_delta: &mut dyn FnMut(&str),
        ) -> Result<ServeOutcome, AdapterError> {
            on_delta(self.tag);
            Ok(ServeOutcome { tokens: 1, done: true, engine: EngineMetrics::default(), tool_calls: Vec::new(), hit_token_limit: false })
        }
    }

    fn model(engine_ref: &str) -> DetectedModel {
        DetectedModel {
            engine_ref: engine_ref.into(),
            canonical_id: String::new(),
            family: String::new(),
            params: String::new(),
            quant: String::new(),
            size_bytes: 0,
            weight_digest: String::new(),
            tool_calling: Default::default(),
            decision: Default::default(),
        }
    }

    fn engine(label: &'static str, tag: &'static str, refs: &[&str]) -> DetectedEngine {
        DetectedEngine {
            label,
            url: "http://x",
            adapter: Arc::new(FakeAdapter { tag }),
            models: refs.iter().map(|r| model(r)).collect(),
        }
    }

    fn infer(model_ref: &str) -> InferenceRequest {
        InferenceRequest { stop: Default::default(),
            model_ref: model_ref.into(),
            messages: vec![ChatMessage { role: "user".into(), content: "hi".into(), ..Default::default() }],
            max_tokens: None,
            temperature: None,
            tools: Vec::new(),
            think: None, seed: None,
        }
    }

    #[test]
    fn build_routes_unions_and_first_engine_wins_on_duplicate() {
        let engines = vec![
            engine("ollama", "A", &["m1", "shared"]),
            engine("lm-studio", "B", &["m2", "shared"]),
        ];
        let table = build_routes(&engines);
        let mut ids: Vec<_> = table.models.iter().map(|m| m.engine_ref.clone()).collect();
        ids.sort();
        assert_eq!(ids, vec!["m1", "m2", "shared"]); // union, "shared" kept once
        assert_eq!(table.routes.len(), 3);
    }

    /// Live run 10 Dec, defect 2: in auto mode the engine serving a name is the first that listed
    /// it, and that is the engine whose found source is stated.
    #[test]
    fn auto_mode_says_which_engine_serves_a_shared_name() {
        let multi = MultiAdapter::from_engines(vec![engine("ollama", "A", &["shared", "m1"]), engine("llama.cpp", "B", &["shared", "m2"])]);
        assert_eq!(multi.serving_engine("shared"), Some("ollama"));
        assert_eq!(multi.serving_engine("m2"), Some("llama.cpp"));
        assert_eq!(multi.serving_engine("none"), None);
    }

    #[test]
    fn serve_routes_to_the_owning_engine() {
        let multi = MultiAdapter::from_engines(vec![
            engine("ollama", "A", &["m1"]),
            engine("lm-studio", "B", &["m2"]),
        ]);
        let mut served = String::new();
        multi.serve_stream(&infer("m2"), &mut |d| served.push_str(d)).unwrap();
        assert_eq!(served, "B"); // routed to the second engine's adapter
    }

    #[test]
    fn duplicate_model_id_routes_to_the_first_engine() {
        let multi = MultiAdapter::from_engines(vec![
            engine("ollama", "A", &["shared"]),
            engine("lm-studio", "B", &["shared"]),
        ]);
        let mut served = String::new();
        multi.serve_stream(&infer("shared"), &mut |d| served.push_str(d)).unwrap();
        assert_eq!(served, "A");
    }

    #[test]
    fn unknown_model_errors() {
        let multi = MultiAdapter::from_engines(vec![engine("ollama", "A", &["m1"])]);
        let err = multi.serve_stream(&infer("nope"), &mut |_| {}).unwrap_err();
        assert!(matches!(err, AdapterError::Http(_)));
    }

    #[test]
    fn probe_specs_have_distinct_labels_and_ports() {
        let specs = probe_specs();
        let mut labels: Vec<_> = specs.iter().map(|s| s.label).collect();
        let mut urls: Vec<_> = specs.iter().map(|s| s.url).collect();
        labels.sort();
        labels.dedup();
        urls.sort();
        urls.dedup();
        assert_eq!(labels.len(), specs.len(), "duplicate engine label");
        assert_eq!(urls.len(), specs.len(), "two engines probed on the same port");
        assert!(specs.iter().any(|s| s.label == "moex" && s.url == DEFAULT_MOEX_URL));
    }

    /// Live test 7 Dec (report D defect 8): an engine that appears or goes is said once, by name.
    #[test]
    fn engine_changes_are_found_once() {
        assert_eq!(engine_changes(&["ollama"], &["ollama", "lm-studio"]), (vec!["lm-studio"], vec![]));
        assert_eq!(engine_changes(&["ollama", "vllm"], &["vllm"]), (vec![], vec!["ollama"]));
        assert_eq!(engine_changes(&["ollama"], &["ollama"]), (vec![], vec![]));
        let multi = MultiAdapter::new();
        multi.note_engines(&[engine("ollama", "A", &[])]);
        assert_eq!(multi.seen.lock().unwrap().as_deref(), Some(&["ollama"][..]));
        multi.note_engines(&[]);
        assert_eq!(multi.seen.lock().unwrap().as_deref(), Some(&[][..]));
    }

    #[test]
    fn empty_multi_adapter_serves_nothing() {
        let multi = MultiAdapter::new();
        assert!(multi.serve_stream(&infer("x"), &mut |_| {}).is_err());
    }
}
