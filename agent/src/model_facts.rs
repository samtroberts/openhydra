// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! What a local engine can say about one of its models: size on disk, parameters, quantisation,
//! context, abilities, licence and who made it. Asked of the engine on this computer only, never
//! of any outside service. Each fact says where it came from: the engine, or the model's name
//! (only the parameter count and the quantisation can be read from a name, and only when the name
//! states them). A fact nobody reports is left out, never guessed.
//!
//! Engines (the replies their fixtures in `model_facts_fixtures/` were captured from are noted):
//! * Ollama: `GET /api/tags` + `POST /api/show` (captured from Ollama 0.30.11).
//! * llama.cpp `llama-server`: `GET /props` + `GET /v1/models` (captured from build b10210).
//! * LM Studio: `GET /api/v0/models` (from its documentation; not run here).
//! * vLLM, SGLang, moex: `GET /v1/models` `max_model_len` (vLLM's documentation; not run here).
//! * Exo, ComfyUI: nothing beyond the name.

use serde::Serialize;
use serde_json::Value;

use crate::adapter::{AdapterError, HttpClient};

/// Where a fact came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// The engine on this computer reported it.
    Engine,
    /// The model's name states it.
    Name,
}

/// One fact and where it came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Fact<T> {
    pub value: T,
    pub source: Source,
}

fn engine<T>(value: T) -> Option<Fact<T>> {
    Some(Fact { value, source: Source::Engine })
}

/// The facts known about one model. A fact that isn't known is `None` (left out when serialised).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Facts {
    /// Bytes on disk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<Fact<u64>>,
    /// As stated: `"494.03M"`, `"7B"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Fact<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameter_count: Option<Fact<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<Fact<String>>,
    /// `gguf`, `mlx`, `safetensors`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<Fact<String>>,
    /// The architecture family as the engine names it (`qwen2`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family: Option<Fact<String>>,
    /// The most tokens the model was made for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_max: Option<Fact<u64>>,
    /// The tokens the engine runs it with right now.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_loaded: Option<Fact<u64>>,
    /// From [`ABILITIES`] only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub abilities: Option<Fact<Vec<String>>>,
    /// A short name or the licence text's first line, never the whole text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub licence: Option<Fact<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub licence_link: Option<Fact<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub published_by: Option<Fact<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub based_on: Option<Fact<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub based_on_by: Option<Fact<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub based_on_link: Option<Fact<String>>,
}

/// The abilities a reply may list, in the order they are shown.
pub const ABILITIES: &[&str] = &["completion", "tools", "thinking", "vision", "audio", "embedding", "insert"];

/// How reading the engine went.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadState {
    /// The engine answered for this model.
    Read,
    /// Nothing answered at the engine's address.
    EngineUnreachable,
    /// The engine answered but doesn't have this model.
    ModelNotFound,
    /// This engine can't report facts.
    NotSupported,
    /// A model only other computers run.
    NotLocal,
}

/// The answer for one model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelFacts {
    pub engine: String,
    pub model: String,
    pub state: ReadState,
    /// Plain words for any state other than `read`.
    pub detail: Option<String>,
    /// Set by the caller's cache.
    pub cached: bool,
    pub facts: Facts,
}

/// The longest licence line shown.
const LICENCE_MAX: usize = 80;

/// Ask the engine labelled `engine` (as `detect` labels them), listening at `base_url`, about
/// `model` (its own name for it). Facts the engine doesn't give are filled from the name where the
/// name states them.
pub fn read<H: HttpClient>(http: &H, engine: &str, base_url: &str, model: &str) -> ModelFacts {
    let base = base_url.trim_end_matches('/');
    let (state, mut facts) = match engine {
        "" => (ReadState::NotLocal, Facts::default()),
        "ollama" => ollama(http, base, model),
        "llama.cpp" => llama_cpp(http, base, model),
        "lm-studio" => lm_studio(http, base, model),
        "vllm" | "sglang" | "moex" => openai_models(http, base, model),
        _ => (ReadState::NotSupported, Facts::default()),
    };
    from_name(&mut facts, model);
    let detail = match state {
        ReadState::Read => None,
        ReadState::EngineUnreachable => Some(format!("{} didn't answer on this device, so only what the model's name states is shown.", engine_words(engine))),
        ReadState::ModelNotFound => Some(format!("{} doesn't have this model any more.", engine_words(engine))),
        ReadState::NotSupported => Some(format!("{} doesn't report details about its models.", engine_words(engine))),
        ReadState::NotLocal => Some("Size, context, abilities and licence aren't known for models that only other peers run yet.".into()),
    };
    ModelFacts { engine: engine.into(), model: model.into(), state, detail, cached: false, facts }
}

pub(crate) fn engine_words(label: &str) -> String {
    match label {
        "ollama" => "Ollama".into(),
        "llama.cpp" => "llama.cpp".into(),
        "lm-studio" => "LM Studio".into(),
        "vllm" => "vLLM".into(),
        "sglang" => "SGLang".into(),
        "exo" => "Exo".into(),
        "comfyui" => "ComfyUI".into(),
        "moex" => "moex".into(),
        other => format!("The engine \"{other}\""),
    }
}

/// The longest any one request to the engine may take.
pub const REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(4);

/// A plain blocking client for these reads: a short total timeout on every request, and no warning
/// in the log when an engine isn't running (that is an answer here, not a fault).
struct Quick(reqwest::blocking::Client);

impl HttpClient for Quick {
    fn get(&self, url: &str) -> Result<String, AdapterError> {
        reply(self.0.get(url).send())
    }
    fn post_json(&self, url: &str, body: &str) -> Result<String, AdapterError> {
        reply(self.0.post(url).header(reqwest::header::CONTENT_TYPE, "application/json").body(body.to_string()).send())
    }
    fn post_stream(&self, _: &str, _: &str) -> Result<Box<dyn Iterator<Item = Result<String, AdapterError>>>, AdapterError> {
        Err(AdapterError::Unsupported("not used here".into()))
    }
}

fn reply(r: reqwest::Result<reqwest::blocking::Response>) -> Result<String, AdapterError> {
    let resp = r.map_err(|e| AdapterError::Http(e.without_url().to_string()))?;
    let status = resp.status();
    let body = resp.text().map_err(|e| AdapterError::Http(e.without_url().to_string()))?;
    if status.is_success() {
        Ok(body)
    } else {
        Err(AdapterError::Http(format!("HTTP {status}: {}", body.chars().take(200).collect::<String>())))
    }
}

/// [`read`] over the network to the engine on this computer, at its standard address
/// ([`crate::detect::engine_url`]). Blocking: at most [`REQUEST_TIMEOUT`] per request (two at most).
pub fn read_local(engine: &str, model: &str) -> ModelFacts {
    let url = crate::detect::engine_url(engine).unwrap_or("");
    let client = crate::http::builder_for(url).connect_timeout(std::time::Duration::from_secs(1)).timeout(REQUEST_TIMEOUT).build();
    match client {
        Ok(c) => read(&Quick(c), engine, url, model),
        Err(_) => read(&NoNetwork, engine, url, model),
    }
}

/// Answers nothing (a client that couldn't be built).
struct NoNetwork;
impl HttpClient for NoNetwork {
    fn get(&self, _: &str) -> Result<String, AdapterError> {
        Err(AdapterError::Http("no client".into()))
    }
    fn post_json(&self, _: &str, _: &str) -> Result<String, AdapterError> {
        Err(AdapterError::Http("no client".into()))
    }
    fn post_stream(&self, _: &str, _: &str) -> Result<Box<dyn Iterator<Item = Result<String, AdapterError>>>, AdapterError> {
        Err(AdapterError::Http("no client".into()))
    }
}

// ── reading replies ──

fn text(v: &Value) -> Option<String> {
    v.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string)
}
fn count(v: &Value) -> Option<u64> {
    v.as_u64().filter(|n| *n > 0)
}
/// An https link only.
fn link(v: &Value) -> Option<String> {
    text(v).filter(|s| s.starts_with("https://") && !s.chars().any(|c| c.is_whitespace() || c.is_control()))
}
fn first_line(s: &str) -> Option<String> {
    let line = s.lines().map(str::trim).find(|l| !l.is_empty())?;
    Some(if line.chars().count() > LICENCE_MAX { line.chars().take(LICENCE_MAX - 1).collect::<String>() + "…" } else { line.to_string() })
}
fn abilities(list: impl IntoIterator<Item = String>) -> Option<Fact<Vec<String>>> {
    let got: Vec<String> = list.into_iter().map(|a| a.to_ascii_lowercase()).collect();
    let out: Vec<String> = ABILITIES.iter().filter(|a| got.iter().any(|g| g == *a)).map(|a| a.to_string()).collect();
    if out.is_empty() { None } else { engine(out) }
}
/// Did the request fail because the engine said "no such model" (an HTTP 404 or a body saying so),
/// rather than because nothing answered?
fn is_not_found(e: &AdapterError) -> bool {
    let s = e.to_string().to_ascii_lowercase();
    s.contains("404") || s.contains("not found")
}

// ── Ollama ──

fn ollama<H: HttpClient>(http: &H, base: &str, model: &str) -> (ReadState, Facts) {
    let tags = match http.get(&format!("{base}/api/tags")) {
        Ok(t) => serde_json::from_str::<Value>(&t).unwrap_or(Value::Null),
        Err(_) => return (ReadState::EngineUnreachable, Facts::default()),
    };
    let entry = tags["models"].as_array().and_then(|ms| ms.iter().find(|m| m["name"].as_str() == Some(model) || m["model"].as_str() == Some(model))).cloned();
    let body = serde_json::json!({ "model": model }).to_string();
    let show = http.post_json(&format!("{base}/api/show"), &body).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok());
    // Neither the list nor the engine's own details know it (Ollama answers 404 for an unknown model).
    if entry.is_none() && show.is_none() {
        return (ReadState::ModelNotFound, Facts::default());
    }
    (ReadState::Read, ollama_facts(entry.as_ref().unwrap_or(&Value::Null), show.as_ref().unwrap_or(&Value::Null)))
}

/// Facts from an `/api/tags` entry and an `/api/show` reply (either may be `Null`).
pub fn ollama_facts(entry: &Value, show: &Value) -> Facts {
    let det = |k: &str| {
        let a = &entry["details"][k];
        if a.is_null() { show["details"][k].clone() } else { a.clone() }
    };
    let info = &show["model_info"];
    let arch = info["general.architecture"].as_str().unwrap_or("");
    let context_max = count(&det("context_length")).or_else(|| (!arch.is_empty()).then(|| count(&info[format!("{arch}.context_length")])).flatten());
    let caps = if entry["capabilities"].is_array() { &entry["capabilities"] } else { &show["capabilities"] };
    let licence = text(&info["general.license"]).map(|l| first_line(&l).unwrap_or(l)).or_else(|| show["license"].as_str().and_then(first_line));
    Facts {
        size_bytes: count(&entry["size"]).and_then(engine),
        parameters: text(&det("parameter_size")).and_then(engine),
        parameter_count: count(&info["general.parameter_count"]).and_then(engine),
        quantization: text(&det("quantization_level")).and_then(engine),
        format: text(&det("format")).and_then(engine),
        family: text(&det("family")).and_then(engine),
        context_max: context_max.and_then(engine),
        context_loaded: None,
        abilities: caps.as_array().and_then(|a| abilities(a.iter().filter_map(text))),
        licence: licence.and_then(engine),
        licence_link: link(&info["general.license.link"]).and_then(engine),
        published_by: text(&info["general.organization"]).and_then(engine),
        based_on: text(&info["general.base_model.0.name"]).and_then(engine),
        based_on_by: text(&info["general.base_model.0.organization"]).and_then(engine),
        based_on_link: link(&info["general.base_model.0.repo_url"]).filter(|u| u.starts_with("https://huggingface.co/")).and_then(engine),
    }
}

// ── llama.cpp ──

fn llama_cpp<H: HttpClient>(http: &H, base: &str, model: &str) -> (ReadState, Facts) {
    let props = match http.get(&format!("{base}/props")) {
        Ok(p) => serde_json::from_str::<Value>(&p).unwrap_or(Value::Null),
        Err(_) => return (ReadState::EngineUnreachable, Facts::default()),
    };
    let models = http.get(&format!("{base}/v1/models")).ok().and_then(|m| serde_json::from_str::<Value>(&m).ok()).unwrap_or(Value::Null);
    let data = models["data"].as_array().cloned().unwrap_or_default();
    // The app names a llama-server model by its cleaned id (a path's file name, or a name read from
    // the GGUF header), so an exact match is rare: a server with one model is that model.
    let entry = data
        .iter()
        .find(|m| m["id"].as_str().map(|id| id == model || crate::adapter::normalize_engine_ref(id) == model).unwrap_or(false))
        .or(if data.len() == 1 { data.first() } else { None });
    match entry {
        Some(e) => (ReadState::Read, llama_cpp_facts(&props, e)),
        None if data.is_empty() => (ReadState::Read, llama_cpp_facts(&props, &Value::Null)),
        None => (ReadState::ModelNotFound, Facts::default()),
    }
}

/// Facts from `/props` and one `/v1/models` `data[]` entry (either may be `Null`).
pub fn llama_cpp_facts(props: &Value, entry: &Value) -> Facts {
    let meta = &entry["meta"];
    let ftype = text(&props["model_ftype"]).or_else(|| text(&meta["ftype"]));
    let loaded = count(&props["default_generation_settings"]["n_ctx"]).or_else(|| count(&props["n_ctx"])).or_else(|| count(&meta["n_ctx"]));
    let mut ab: Vec<String> = Vec::new();
    for (k, a) in [("vision", "vision"), ("audio", "audio")] {
        if props["modalities"][k].as_bool() == Some(true) {
            ab.push(a.into());
        }
    }
    let caps = &props["chat_template_caps"];
    if caps["supports_tool_calls"].as_bool() == Some(true) || caps["supports_tools"].as_bool() == Some(true) {
        ab.push("tools".into());
    }
    let any = !props.is_null() || !entry.is_null();
    Facts {
        size_bytes: count(&meta["size"]).and_then(engine),
        parameter_count: count(&meta["n_params"]).and_then(engine),
        quantization: ftype.and_then(|f| crate::adapters::llama_cpp::quant_from_ftype(&f)).and_then(engine),
        format: if any { engine("gguf".to_string()) } else { None },
        context_max: count(&meta["n_ctx_train"]).and_then(engine),
        context_loaded: loaded.and_then(engine),
        abilities: abilities(ab),
        ..Facts::default()
    }
}

// ── LM Studio ──

fn lm_studio<H: HttpClient>(http: &H, base: &str, model: &str) -> (ReadState, Facts) {
    let list = match http.get(&format!("{base}/api/v0/models")) {
        Ok(l) => serde_json::from_str::<Value>(&l).unwrap_or(Value::Null),
        // An older LM Studio (or mistral.rs on the same port) has no native API: only the name.
        Err(e) if is_not_found(&e) => return (ReadState::NotSupported, Facts::default()),
        Err(_) => return (ReadState::EngineUnreachable, Facts::default()),
    };
    match list["data"].as_array().and_then(|d| d.iter().find(|m| m["id"].as_str() == Some(model))) {
        Some(e) => (ReadState::Read, lm_studio_facts(e)),
        None => (ReadState::ModelNotFound, Facts::default()),
    }
}

/// Facts from one LM Studio `/api/v0/models` `data[]` entry (from its documentation).
pub fn lm_studio_facts(e: &Value) -> Facts {
    let mut ab: Vec<String> = Vec::new();
    match e["type"].as_str() {
        Some("vlm") => ab.extend(["completion".into(), "vision".into()]),
        Some("llm") => ab.push("completion".into()),
        Some("embeddings") => ab.push("embedding".into()),
        _ => {}
    }
    if let Some(caps) = e["capabilities"].as_array() {
        if caps.iter().any(|c| c.as_str() == Some("tool_use")) {
            ab.push("tools".into());
        }
    }
    Facts {
        quantization: text(&e["quantization"]).and_then(engine),
        format: text(&e["compatibility_type"]).and_then(engine),
        family: text(&e["arch"]).and_then(engine),
        context_max: count(&e["max_context_length"]).and_then(engine),
        context_loaded: count(&e["loaded_context_length"]).and_then(engine),
        abilities: abilities(ab),
        published_by: text(&e["publisher"]).and_then(engine),
        ..Facts::default()
    }
}

// ── vLLM, SGLang, moex ──

fn openai_models<H: HttpClient>(http: &H, base: &str, model: &str) -> (ReadState, Facts) {
    let list = match http.get(&format!("{base}/v1/models")) {
        Ok(l) => serde_json::from_str::<Value>(&l).unwrap_or(Value::Null),
        Err(_) => return (ReadState::EngineUnreachable, Facts::default()),
    };
    match list["data"].as_array().and_then(|d| d.iter().find(|m| m["id"].as_str() == Some(model))) {
        // `root` and `parent` can be paths on the engine's computer: not used.
        Some(e) => (ReadState::Read, Facts { context_loaded: count(&e["max_model_len"]).and_then(engine), ..Facts::default() }),
        None => (ReadState::ModelNotFound, Facts::default()),
    }
}

// ── from the name ──

/// Fill the parameters and the quantisation from the model's name, where the engine gave none and
/// the name states them (`qwen2.5:0.5b`, `Qwen2.5-7B-Instruct-AWQ`, `…-Q4_K_M.gguf`).
pub fn from_name(facts: &mut Facts, name: &str) {
    if facts.parameters.is_none() && facts.parameter_count.is_none() {
        facts.parameters = params_in_name(name).map(|value| Fact { value, source: Source::Name });
    }
    if facts.quantization.is_none() {
        facts.quantization = quant_in_name(name).map(|value| Fact { value, source: Source::Name });
    }
}

/// A size token: `7b`, `0.5B`, `494M`, as `7B` / `0.5B` / `494M`.
fn params_in_name(name: &str) -> Option<String> {
    name.split(['-', ':', '/', ' ', '_']).find_map(|t| {
        let last = t.chars().last()?;
        let (num, unit) = (&t[..t.len() - last.len_utf8()], last.to_ascii_uppercase().to_string());
        let ok = (unit == "B" || unit == "M")
            && !num.is_empty()
            && num.chars().all(|c| c.is_ascii_digit() || c == '.')
            && num.chars().next().is_some_and(|c| c.is_ascii_digit())
            && num.matches('.').count() <= 1
            && !num.ends_with('.');
        ok.then(|| format!("{num}{unit}"))
    })
}

/// A quantisation the name states: a GGUF tag (`Q4_K_M`, `IQ4_XS`, `F16`), or `AWQ`, `GPTQ`, `FP8`,
/// `INT4`, `INT8`, `4bit` / `8bit`.
fn quant_in_name(name: &str) -> Option<String> {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let base = base.strip_suffix(".gguf").or_else(|| base.strip_suffix(".GGUF")).unwrap_or(base);
    base.split(['-', ':', ' ', '.']).find_map(|t| {
        let u = t.to_ascii_uppercase();
        if (crate::adapters::llama_cpp::is_quant_token(t) && t.len() >= 2) || matches!(u.as_str(), "AWQ" | "GPTQ" | "FP8" | "INT4" | "INT8") {
            Some(u)
        } else if matches!(u.as_str(), "3BIT" | "4BIT" | "5BIT" | "6BIT" | "8BIT") {
            Some(t.to_ascii_lowercase())
        } else {
            None
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;

    // Real replies captured from this computer's engines (8 Dec 2026), with home paths replaced and
    // long arrays and texts shortened. Nothing else changed.
    const OLLAMA_TAGS: &str = include_str!("model_facts_fixtures/ollama_tags.json");
    const OLLAMA_SHOW: &str = include_str!("model_facts_fixtures/ollama_show.json");
    const LLAMACPP_PROPS: &str = include_str!("model_facts_fixtures/llamacpp_props.json");
    const LLAMACPP_MODELS: &str = include_str!("model_facts_fixtures/llamacpp_models.json");

    /// Canned replies by URL suffix; anything else fails like a closed port, or with a 404 body.
    struct Canned {
        get: HashMap<&'static str, Result<String, AdapterError>>,
        post: HashMap<&'static str, Result<String, AdapterError>>,
        calls: RefCell<Vec<String>>,
    }
    impl Canned {
        fn new() -> Self {
            Canned { get: HashMap::new(), post: HashMap::new(), calls: RefCell::new(Vec::new()) }
        }
        fn get(mut self, path: &'static str, body: &str) -> Self {
            self.get.insert(path, Ok(body.into()));
            self
        }
        fn post(mut self, path: &'static str, r: Result<String, AdapterError>) -> Self {
            self.post.insert(path, r);
            self
        }
        fn find(map: &HashMap<&'static str, Result<String, AdapterError>>, url: &str) -> Result<String, AdapterError> {
            map.iter().find(|(k, _)| url.ends_with(*k)).map(|(_, v)| v.clone()).unwrap_or_else(|| Err(AdapterError::Http("error sending request: connection refused".into())))
        }
    }
    impl HttpClient for Canned {
        fn get(&self, url: &str) -> Result<String, AdapterError> {
            self.calls.borrow_mut().push(format!("GET {url}"));
            Self::find(&self.get, url)
        }
        fn post_json(&self, url: &str, body: &str) -> Result<String, AdapterError> {
            self.calls.borrow_mut().push(format!("POST {url} {body}"));
            Self::find(&self.post, url)
        }
        fn post_stream(&self, _: &str, _: &str) -> Result<Box<dyn Iterator<Item = Result<String, AdapterError>>>, AdapterError> {
            Err(AdapterError::Unsupported("no streams".into()))
        }
    }

    fn ollama_ok() -> Canned {
        Canned::new().get("/api/tags", OLLAMA_TAGS).post("/api/show", Ok(OLLAMA_SHOW.into()))
    }

    #[test]
    fn ollama_reports_its_facts_from_real_replies() {
        let http = ollama_ok();
        let r = read(&http, "ollama", "http://127.0.0.1:11434/", "qwen2.5:0.5b");
        assert_eq!(r.state, ReadState::Read);
        assert_eq!(r.detail, None);
        let f = &r.facts;
        assert_eq!(f.size_bytes, engine(397_821_319));
        assert_eq!(f.parameters, engine("494.03M".to_string()));
        assert_eq!(f.parameter_count, engine(494_032_768));
        assert_eq!(f.quantization, engine("Q4_K_M".to_string()));
        assert_eq!(f.format, engine("gguf".to_string()));
        assert_eq!(f.family, engine("qwen2".to_string()));
        assert_eq!(f.context_max, engine(32_768));
        assert_eq!(f.context_loaded, None, "Ollama's reply says nothing about the context it runs with");
        assert_eq!(f.abilities, engine(vec!["completion".to_string(), "tools".to_string()]));
        assert_eq!(f.licence, engine("apache-2.0".to_string()));
        assert_eq!(f.licence_link, engine("https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE".to_string()));
        assert_eq!(f.published_by, None, "the file states no publisher of its own");
        assert_eq!(f.based_on, engine("Qwen2.5 0.5B".to_string()));
        assert_eq!(f.based_on_by, engine("Qwen".to_string()));
        assert_eq!(f.based_on_link, engine("https://huggingface.co/Qwen/Qwen2.5-0.5B".to_string()));
        // The model is asked for by its own name, and only the engine's own address is called.
        let calls = http.calls.borrow();
        assert_eq!(calls.as_slice(), ["GET http://127.0.0.1:11434/api/tags", r#"POST http://127.0.0.1:11434/api/show {"model":"qwen2.5:0.5b"}"#]);
    }

    #[test]
    fn the_serialised_shape_leaves_unknown_facts_out() {
        let r = read(&ollama_ok(), "ollama", "http://x", "qwen2.5:0.5b");
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v["state"], "read");
        assert_eq!(v["facts"]["size_bytes"], serde_json::json!({ "value": 397_821_319u64, "source": "engine" }));
        assert!(v["facts"].get("context_loaded").is_none(), "{v}");
        assert!(v["facts"].get("published_by").is_none(), "{v}");
        assert_eq!(v["cached"], false);
    }

    #[test]
    fn an_ollama_reply_with_fields_missing_gives_only_what_it_says() {
        // An older Ollama: no capabilities, no context_length in tags, no model_info, and a licence
        // only as text.
        let tags = r#"{"models":[{"name":"llama3.2:1b","size":1321098329,"details":{"format":"gguf","family":"llama","parameter_size":"1.2B"}}]}"#;
        let show = r#"{"license":"\n\n  LLAMA 3.2 COMMUNITY LICENSE AGREEMENT\nLlama 3.2 Version Release Date: September 25, 2024\n","details":{"family":"llama"}}"#;
        let http = Canned::new().get("/api/tags", tags).post("/api/show", Ok(show.into()));
        let r = read(&http, "ollama", "http://x", "llama3.2:1b");
        assert_eq!(r.state, ReadState::Read);
        let f = &r.facts;
        assert_eq!(f.size_bytes, engine(1_321_098_329));
        assert_eq!(f.parameters, engine("1.2B".to_string()));
        assert_eq!(f.quantization, None, "no quantisation in the reply or the name");
        assert_eq!(f.context_max, None);
        assert_eq!(f.abilities, None);
        assert_eq!(f.licence, engine("LLAMA 3.2 COMMUNITY LICENSE AGREEMENT".to_string()), "the first line, not the whole text");
        assert_eq!(f.based_on, None);
        // A licence line is kept short.
        let long = format!(r#"{{"license":"{}"}}"#, "x".repeat(300));
        let f = ollama_facts(&Value::Null, &serde_json::from_str(&long).unwrap());
        assert_eq!(f.licence.unwrap().value.chars().count(), LICENCE_MAX);
        // Unknown abilities are dropped; a non-https link is not offered.
        let f = ollama_facts(&serde_json::json!({"capabilities": ["vision", "teleport"]}), &serde_json::json!({"model_info": {"general.license.link": "http://example.com/l", "general.base_model.0.repo_url": "https://example.com/x"}}));
        assert_eq!(f.abilities, engine(vec!["vision".to_string()]));
        assert_eq!(f.licence_link, None);
        assert_eq!(f.based_on_link, None, "only a Hugging Face page");
    }

    #[test]
    fn ollama_without_the_model_or_without_an_answer() {
        let gone = Canned::new().get("/api/tags", OLLAMA_TAGS).post("/api/show", Err(AdapterError::Http("HTTP 404 Not Found: model 'nope' not found".into())));
        let r = read(&gone, "ollama", "http://x", "nope:1b");
        assert_eq!(r.state, ReadState::ModelNotFound);
        assert_eq!(r.facts.parameters, Some(Fact { value: "1B".into(), source: Source::Name }), "the name still says its size");
        let down = Canned::new();
        let r = read(&down, "ollama", "http://x", "qwen2.5:0.5b");
        assert_eq!(r.state, ReadState::EngineUnreachable);
        assert!(r.detail.as_deref().unwrap().starts_with("Ollama didn't answer"), "{:?}", r.detail);
        assert_eq!(r.facts.parameters, Some(Fact { value: "0.5B".into(), source: Source::Name }));
        assert_eq!(r.facts.size_bytes, None);
        // /api/show failing for another reason still gives the list's facts.
        let half = Canned::new().get("/api/tags", OLLAMA_TAGS).post("/api/show", Err(AdapterError::Http("timed out".into())));
        let r = read(&half, "ollama", "http://x", "qwen2.5:0.5b");
        assert_eq!(r.state, ReadState::Read);
        assert_eq!(r.facts.size_bytes, engine(397_821_319));
        assert_eq!(r.facts.context_max, engine(32_768), "the list's own context_length");
        assert_eq!(r.facts.licence, None);
    }

    #[test]
    fn llama_cpp_reports_its_facts_from_real_replies() {
        let http = Canned::new().get("/props", LLAMACPP_PROPS).get("/v1/models", LLAMACPP_MODELS);
        // The app names this blob by a name read from the GGUF header: one model, so it is that one.
        let r = read(&http, "llama.cpp", "http://127.0.0.1:8080", "Qwen2.5-0.5B-Instruct-Q4_K_M");
        assert_eq!(r.state, ReadState::Read);
        let f = &r.facts;
        assert_eq!(f.size_bytes, engine(391_859_712));
        assert_eq!(f.parameter_count, engine(494_032_768));
        assert_eq!(f.parameters, None, "an exact count is given instead");
        assert_eq!(f.quantization, engine("Q4_K_M".to_string()));
        assert_eq!(f.format, engine("gguf".to_string()));
        assert_eq!(f.context_max, engine(32_768));
        assert_eq!(f.context_loaded, engine(2_048));
        assert_eq!(f.abilities, engine(vec!["tools".to_string()]));
        assert_eq!(f.licence, None);
        // Fields missing: an old server with a bare /props and no meta.
        let old = Canned::new().get("/props", r#"{"chat_template":"x"}"#).get("/v1/models", r#"{"data":[{"id":"a.gguf"},{"id":"b.gguf"}]}"#);
        let r = read(&old, "llama.cpp", "http://x", "a");
        assert_eq!(r.state, ReadState::Read);
        assert_eq!(r.facts.size_bytes, None);
        assert_eq!(r.facts.context_loaded, None);
        assert_eq!(r.facts.abilities, None);
        let r = read(&old, "llama.cpp", "http://x", "c");
        assert_eq!(r.state, ReadState::ModelNotFound, "two models, neither this one");
    }

    #[test]
    fn lm_studio_and_vllm_from_their_documented_replies() {
        // LM Studio's documented /api/v0/models shape (not run here).
        let list = r#"{"object":"list","data":[{"id":"qwen2-vl-7b-instruct","object":"model","type":"vlm","publisher":"mlx-community","arch":"qwen2_vl","compatibility_type":"mlx","quantization":"4bit","state":"not-loaded","max_context_length":32768,"capabilities":["tool_use"]}]}"#;
        let http = Canned::new().get("/api/v0/models", list);
        let r = read(&http, "lm-studio", "http://x", "qwen2-vl-7b-instruct");
        assert_eq!(r.state, ReadState::Read);
        let f = &r.facts;
        assert_eq!(f.quantization, engine("4bit".to_string()));
        assert_eq!(f.format, engine("mlx".to_string()));
        assert_eq!(f.published_by, engine("mlx-community".to_string()));
        assert_eq!(f.context_max, engine(32_768));
        assert_eq!(f.abilities, engine(vec!["completion".to_string(), "tools".to_string(), "vision".to_string()]));
        assert_eq!(f.parameters, Some(Fact { value: "7B".into(), source: Source::Name }));
        // An LM Studio without the native API (404) can only say what the name states.
        let mut old = Canned::new();
        old.get.insert("/api/v0/models", Err(AdapterError::Http("HTTP 404 Not Found".into())));
        assert_eq!(read(&old, "lm-studio", "http://x", "m").state, ReadState::NotSupported);

        // vLLM's documented /v1/models (not run here); `root` is a path and is never used.
        let vllm = r#"{"object":"list","data":[{"id":"Qwen/Qwen2.5-7B-Instruct-AWQ","object":"model","root":"/models/qwen","parent":null,"max_model_len":16384}]}"#;
        let r = read(&Canned::new().get("/v1/models", vllm), "vllm", "http://x", "Qwen/Qwen2.5-7B-Instruct-AWQ");
        assert_eq!(r.state, ReadState::Read);
        assert_eq!(r.facts.context_loaded, engine(16_384));
        assert_eq!(r.facts.quantization, Some(Fact { value: "AWQ".into(), source: Source::Name }));
        assert_eq!(r.facts.parameters, Some(Fact { value: "7B".into(), source: Source::Name }));
        assert!(!serde_json::to_string(&r).unwrap().contains("/models/qwen"));
    }

    #[test]
    fn engines_that_report_nothing_and_models_on_other_computers() {
        let http = Canned::new();
        let r = read(&http, "exo", "http://x", "llama-3.2-1b");
        assert_eq!(r.state, ReadState::NotSupported);
        assert!(http.calls.borrow().is_empty(), "nothing is asked of an engine that can't answer");
        let r = read(&http, "", "", "qwen3-8b");
        assert_eq!(r.state, ReadState::NotLocal);
        assert_eq!(r.detail.as_deref(), Some("Size, context, abilities and licence aren't known for models that only other peers run yet."));
        assert_eq!(r.facts, Facts { parameters: Some(Fact { value: "8B".into(), source: Source::Name }), ..Facts::default() });
        assert!(http.calls.borrow().is_empty());
    }

    /// The real client against an Ollama on this computer with `qwen2.5:0.5b` (run by hand:
    /// `cargo test -p openhydra-agent --lib model_facts -- --ignored`).
    #[test]
    #[ignore]
    fn live_local_ollama() {
        // Reads the engines on their DEFAULT addresses: run only when asked for in so many words
        // (21 Dec: on a developer's machine those are their own engines).
        if std::env::var("OPENHYDRA_LIVE_DEFAULT_ENGINES").as_deref() != Ok("1") {
            eprintln!("skipped: set OPENHYDRA_LIVE_DEFAULT_ENGINES=1 to read the engines on their default addresses");
            return;
        }
        let r = read_local("ollama", "qwen2.5:0.5b");
        println!("{}", serde_json::to_string_pretty(&r).unwrap());
        assert_eq!(r.state, ReadState::Read);
        assert!(r.facts.size_bytes.is_some() && r.facts.quantization.is_some() && r.facts.licence.is_some());
        let r = read_local("ollama", "no-such-model:1b");
        assert_eq!(r.state, ReadState::ModelNotFound, "{r:?}");
        let r = read_local("vllm", "x");
        println!("{r:?}");
    }

    #[test]
    fn what_a_name_states() {
        let p = |n: &str| params_in_name(n);
        assert_eq!(p("qwen2.5:0.5b").as_deref(), Some("0.5B"));
        assert_eq!(p("Qwen/Qwen2.5-7B-Instruct").as_deref(), Some("7B"));
        assert_eq!(p("smollm:135m").as_deref(), Some("135M"));
        assert_eq!(p("qwen3-30b-a3b").as_deref(), Some("30B"));
        assert_eq!(p("tinyllama:latest"), None);
        assert_eq!(p("gpt-oss"), None);
        assert_eq!(p("model-b"), None);
        let q = |n: &str| quant_in_name(n);
        assert_eq!(q("qwen2.5:0.5b-instruct-q4_K_M").as_deref(), Some("Q4_K_M"));
        assert_eq!(q("/m/Qwen2.5-7B-Instruct.Q8_0.gguf").as_deref(), Some("Q8_0"));
        assert_eq!(q("Llama-3.2-3B-Instruct-4bit").as_deref(), Some("4bit"));
        assert_eq!(q("Qwen/Qwen2.5-7B-Instruct-AWQ").as_deref(), Some("AWQ"));
        assert_eq!(q("qwen2.5:0.5b"), None);
        assert_eq!(q("Qwen2.5-7B-Instruct"), None);
        // The engine's word wins over the name's.
        let mut f = Facts { quantization: engine("Q8_0".into()), ..Facts::default() };
        from_name(&mut f, "x-q4_K_M");
        assert_eq!(f.quantization, engine("Q8_0".to_string()));
    }
}
