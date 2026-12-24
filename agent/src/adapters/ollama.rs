// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Ollama engine adapter (protocol plan M3.1).
//!
//! Detects the models a local Ollama instance serves and maps each to a protocol
//! canonical id, so a machine running Ollama can advertise + serve them without any
//! OpenHydra model files. Detection reads two endpoints:
//!
//! * `GET  /api/tags`  — the model list, with `details.{family, parameter_size,
//!   quantization_level}` and on-disk `size`.
//! * `POST /api/show`  — per-model detail; we use its `template` (the chat template) to
//!   compute the canonical id's `template_hash`. A model with no template is advertised
//!   with an empty canonical id (legacy/uncanonicalised — the router still keeps it).
//!
//! Parsing + the canonical mapping are pure; HTTP is injected via
//! [`HttpClient`](crate::adapter::HttpClient).

use serde::Deserialize;

use openhydra_protocol::model_id::{canonical_model_id, chat_template_hash, normalize_chat_template};

use crate::adapter::{
    AdapterError, DetectedModel, EngineAdapter, HttpClient, InferenceRequest, ServeOutcome,
    ToolCall, ToolCallFunction,
};

/// Default local Ollama endpoint.
pub const DEFAULT_OLLAMA_URL: &str = "http://127.0.0.1:11434";

// ── Ollama JSON shapes (only the fields we use; unknown fields ignored) ──

#[derive(Debug, Deserialize)]
struct TagsResponse {
    #[serde(default)]
    models: Vec<TagEntry>,
}

#[derive(Debug, Deserialize)]
struct TagEntry {
    /// The engine handle, e.g. `"qwen2.5:7b"`.
    #[serde(default)]
    name: String,
    #[serde(default)]
    size: u64,
    /// The manifest's digest: changes when the model is replaced under the same name.
    #[serde(default)]
    digest: String,
    /// Recent Ollama lists each model's capabilities here too (`server/model_list.go`, the same
    /// `publicCapabilities` as `/api/show`), when the model can be loaded.
    #[serde(default)]
    capabilities: Option<Vec<String>>,
    #[serde(default)]
    details: TagDetails,
}

#[derive(Debug, Default, Deserialize)]
struct TagDetails {
    #[serde(default)]
    family: String,
    #[serde(default)]
    parameter_size: String,
    #[serde(default)]
    quantization_level: String,
}

#[derive(Debug, Default, Deserialize)]
struct ShowResponse {
    #[serde(default)]
    template: String,
    /// Model capabilities recent Ollama reports, e.g. `["completion","tools","thinking"]`.
    /// We read `"thinking"` to decide whether it's safe to forward the top-level `think`
    /// switch — Ollama `/api/chat` returns a 400 (`"… does not support thinking"`) if `think`
    /// is sent to a model without the capability.
    /// `None` from an Ollama that doesn't report capabilities (or a reply that wasn't read).
    #[serde(default)]
    capabilities: Option<Vec<String>>,
    /// Set once the reply was read (a failed `/api/show` leaves it `false`): tells "the engine reports
    /// nothing" apart from "couldn't ask" for tool-calling evidence.
    #[serde(skip)]
    read: bool,
    /// The model's Modelfile; its `FROM` line names the weights blob (`…/blobs/sha256-<hex>`).
    #[serde(default)]
    modelfile: String,
}

/// The weights blob a Modelfile's `FROM` line names (a local GGUF path), when it is one.
fn weights_blob_path(modelfile: &str) -> Option<std::path::PathBuf> {
    modelfile
        .lines()
        .filter_map(|l| l.trim().strip_prefix("FROM "))
        .map(|p| std::path::PathBuf::from(p.trim()))
        .find(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("sha256-")))
}

/// The weights file's sha256 from a Modelfile's `FROM …/blobs/sha256-<hex>` line, as
/// `sha256:<hex>`. Ollama's blobs are content-addressed, so the name *is* the file's digest — no
/// hashing needed. `""` when the Modelfile doesn't point at a blob.
fn weights_digest_from_modelfile(modelfile: &str) -> String {
    modelfile
        .lines()
        .filter_map(|l| l.trim().strip_prefix("FROM "))
        .filter_map(|path| path.trim().rsplit(['/', '\\']).next())
        .find_map(|name| name.strip_prefix("sha256-").and_then(openhydra_protocol::logprob::normalize_weights_digest))
        .unwrap_or_default()
}

// `/api/chat` streaming chunk (newline-delimited JSON). We read the message delta, the
// `done` flag, and `eval_count` (present on the final chunk — the engine's own
// completion-token count).
#[derive(Debug, Default, Deserialize)]
struct ChatStreamChunk {
    #[serde(default)]
    message: ChatStreamMessage,
    #[serde(default)]
    done: bool,
    /// Why the engine ended, on the final chunk: `"stop"`, or `"length"` at its token limit.
    #[serde(default)]
    done_reason: Option<String>,
    // Engine metrics — all present on the final (`done`) chunk.
    #[serde(default)]
    eval_count: Option<u64>,
    #[serde(default)]
    eval_duration: Option<u64>,
    #[serde(default)]
    total_duration: Option<u64>,
    #[serde(default)]
    load_duration: Option<u64>,
    /// The prompt's tokens, which a priced channel answer's input is billed by (fix round 10). Fix
    /// round 11 (R9-6, read in Ollama's source at v0.1.48, v0.2.0, v0.3.14, v0.4.0, v0.12.0 and
    /// v0.40.25): since v0.2.0 it is the whole prompt, whatever came from Ollama's prompt cache
    /// (v0.40.25: its llama-server's `cache_n + prompt_n`, `llm/llama_server.go`, or the MLX runner's
    /// `len(request.Tokens)`; v0.4 to v0.12: the Go runner's `len(inputs)`; v0.2 and v0.3: its C++
    /// server's `n_prompt_tokens`), with the cached part in `prompt_eval_cached_count` (v0.40; not
    /// needed here). Up to v0.1.48 it counted only the tokens not in the cache, so a repeated prompt
    /// read low (as little as 1): a provider on such an Ollama is paid less than the prompt, never
    /// more. Absent (Ollama leaves out a 0) or 0 is no count: billed at the input bound
    /// (`crate::serve::input_tokens`).
    #[serde(default)]
    prompt_eval_count: Option<u64>,
    #[serde(default)]
    prompt_eval_duration: Option<u64>,
    /// Present when Ollama returns an error mid-stream.
    #[serde(default)]
    error: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ChatStreamMessage {
    #[serde(default)]
    content: String,
    /// Reasoning models (Qwen3-class, DeepSeek-R1, …) return their chain-of-thought here on
    /// recent Ollama — SEPARATE from `content`, which stays empty until (or unless) the final
    /// answer arrives. Serde would silently drop this unknown field, so a model that spends its
    /// whole budget in the thinking phase (the "cleanup/rewrite" case) would look like it
    /// returned nothing. We capture it and re-emit it wrapped in `<think>…</think>` in
    /// [`OllamaAdapter::serve_stream`], mirroring the OpenAI-compat adapter.
    #[serde(default)]
    thinking: Option<String>,
    /// Tool calls the model requested (recent Ollama; may arrive on any chunk, usually the
    /// last). Ollama's shape differs from OpenAI's: no `id`, and `arguments` is a JSON
    /// *object*, not a string — both are normalised in [`OllamaAdapter::serve_stream`].
    #[serde(default)]
    tool_calls: Vec<OllamaToolCall>,
}

#[derive(Debug, Default, Deserialize)]
struct OllamaToolCall {
    /// Present on recent Ollama (≥0.31, live-verified against qwen2.5:7b); absent on older
    /// builds — we use it when non-empty, else synthesise a stable id.
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: OllamaToolCallFunction,
}

#[derive(Debug, Default, Deserialize)]
struct OllamaToolCallFunction {
    #[serde(default)]
    name: String,
    /// Ollama returns the arguments as a structured JSON object (OpenAI uses a string).
    #[serde(default)]
    arguments: serde_json::Value,
}

/// Build the Ollama `/api/chat` request body (always streaming). `max_tokens`/
/// `temperature` map to Ollama's `options.{num_predict,temperature}`; omitted when unset.
///
/// `think` is the *capability-gated* thinking switch — the caller ([`serve_stream`]) passes it
/// through only for a model that advertises the `thinking` capability, so it is never sent to a
/// model that would 400 on it. It is threaded explicitly (not read from `req.think`) so this
/// stays a pure function while the capability probe lives on the adapter.
fn build_chat_body(req: &InferenceRequest, think: Option<bool>) -> String {
    // Map each message, forwarding multi-turn tool state in Ollama's shape: an assistant's
    // `tool_calls` carry `function.{name, arguments}` where **arguments is an object** (the
    // inverse of the string we surface at the gateway — parse it back; fall back to the raw
    // string if it isn't valid JSON), and a `role:"tool"` result carries `tool_name`.
    let messages: Vec<serde_json::Value> = req
        .messages
        .iter()
        .map(|m| {
            let mut msg = serde_json::json!({ "role": m.role, "content": m.content });
            if let Some(tcs) = &m.tool_calls {
                let calls: Vec<serde_json::Value> = tcs
                    .iter()
                    .map(|tc| {
                        let args: serde_json::Value = serde_json::from_str(&tc.function.arguments)
                            .unwrap_or_else(|_| serde_json::Value::String(tc.function.arguments.clone()));
                        serde_json::json!({ "function": { "name": tc.function.name, "arguments": args } })
                    })
                    .collect();
                msg["tool_calls"] = serde_json::Value::Array(calls);
            }
            if let Some(name) = &m.name {
                msg["tool_name"] = serde_json::json!(name);
            }
            msg
        })
        .collect();
    let mut options = serde_json::Map::new();
    if let Some(n) = req.max_tokens {
        options.insert("num_predict".into(), serde_json::json!(n));
    }
    if let Some(t) = req.temperature {
        options.insert("temperature".into(), serde_json::json!(t));
    }
    // Deterministic serve (2b): pin Ollama's RNG seed so a temp=0 generation is reproducible.
    // Omitted when unset so a plain request is byte-identical to before.
    if let Some(seed) = req.seed {
        options.insert("seed".into(), serde_json::json!(seed));
    }
    let mut body = serde_json::json!({
        "model": req.model_ref,
        "messages": messages,
        "stream": true,
    });
    if !options.is_empty() {
        body["options"] = serde_json::Value::Object(options);
    }
    // Ollama's thinking switch is a TOP-LEVEL request key (`think`), not under `options`.
    // `Some(false)` makes a reasoning model answer directly (no chain-of-thought); `Some(true)`
    // forces thinking on. Omitted when `None` so a plain request is byte-identical to before.
    if let Some(think) = think {
        body["think"] = serde_json::json!(think);
    }
    // Forward the caller's OpenAI-shaped `tools` verbatim — Ollama's `/api/chat` accepts the
    // same schema and streams any resulting `message.tool_calls` back (recent Ollama supports
    // tool calls with `stream: true`). Omitted when empty so a plain chat is byte-identical.
    if !req.tools.is_empty() {
        body["tools"] = serde_json::Value::Array(req.tools.clone());
    }
    body.to_string()
}

/// Parse one `/api/chat` chunk line. An `error` field becomes an `AdapterError::Http`
/// (the engine refused / failed mid-stream); malformed JSON is a parse error.
fn parse_chat_chunk(line: &str) -> Result<ChatStreamChunk, AdapterError> {
    let chunk: ChatStreamChunk =
        serde_json::from_str(line).map_err(|e| AdapterError::Parse(e.to_string()))?;
    if let Some(err) = &chunk.error {
        return Err(AdapterError::Http(format!("ollama: {err}")));
    }
    Ok(chunk)
}

/// Compute the canonical id for one Ollama model, or `""` when it can't be determined.
///
/// `canonical_model_id` normalises family/params (lowercase) and quant internally. We
/// only attempt it with a non-empty family, params, *and* chat template — without a
/// template there is no meaningful `template_hash`, so we leave the id empty rather than
/// hash an empty string into a misleading id.
fn canonical_for(family: &str, params: &str, quant: &str, template: &str) -> String {
    if family.trim().is_empty() || params.trim().is_empty() {
        return String::new();
    }
    if normalize_chat_template(template).is_empty() {
        return String::new(); // no chat template → advertise uncanonicalised
    }
    let template_hash = chat_template_hash(template);
    match canonical_model_id(family, params, quant, &template_hash) {
        Ok(c) => format!("{}/{}/{}/{}", c.family, c.params, c.quant, c.template_hash),
        Err(_) => String::new(),
    }
}

fn detected_from(entry: &TagEntry, show: &ShowResponse) -> DetectedModel {
    let template = show.template.as_str();
    DetectedModel {
        engine_ref: entry.name.clone(),
        canonical_id: canonical_for(
            &entry.details.family,
            &entry.details.parameter_size,
            &entry.details.quantization_level,
            template,
        ),
        family: entry.details.family.clone(),
        params: entry.details.parameter_size.clone(),
        quant: entry.details.quantization_level.clone(),
        size_bytes: entry.size,
        // The weights blob's digest (not the manifest's, which changes with the template or system
        // prompt): what log-prob references are matched against, and the card's weight_hash (2c).
        weight_digest: weights_digest_from_modelfile(&show.modelfile),
        tool_calling: tool_evidence(show),
        decision: crate::adapter::DecisionReport { only: decision_of(entry, show), listed_as: entry.digest.clone() },
    }
}

/// Whether Ollama says the model is a decision model only. Ollama 0.35+ lists a decision model's
/// `capabilities` as `["decision"]` (plus `vision` or `audio`), without `completion`, and refuses
/// chat for it (`server/images.go` `publicCapabilities`, `server/routes.go` "does not support
/// chat"). From the `/api/show` reply detection already fetched, else from `/api/tags`' own list;
/// a reply read without capabilities (an older Ollama) says no; `None` when neither was read.
fn decision_of(entry: &TagEntry, show: &ShowResponse) -> Option<bool> {
    if show.read {
        return Some(show.capabilities.as_deref().is_some_and(crate::adapter::decision_only));
    }
    entry.capabilities.as_deref().filter(|c| !c.is_empty()).map(crate::adapter::decision_only)
}

/// Tool-calling as Ollama reports it in `/api/show` `capabilities`: listed → supported; a list without
/// it → not supported (Ollama then refuses `tools` for the model); no list → not reported; a reply
/// that couldn't be read → unknown.
fn tool_evidence(show: &ShowResponse) -> crate::adapter::ToolEvidence {
    use crate::adapter::ToolEvidence;
    match (&show.capabilities, show.read) {
        (_, false) => ToolEvidence::Unknown,
        (Some(c), true) if c.iter().any(|x| x == "tools") => ToolEvidence::Supported,
        (Some(c), true) if !c.is_empty() => ToolEvidence::NotSupported,
        _ => ToolEvidence::NotReported,
    }
}

/// Adapter for a local Ollama instance, generic over the injected HTTP transport.
pub struct OllamaAdapter<H: HttpClient> {
    base_url: String,
    http: H,
}

impl<H: HttpClient> OllamaAdapter<H> {
    /// New adapter against `base_url` (no trailing slash), e.g. [`DEFAULT_OLLAMA_URL`].
    pub fn new(base_url: impl Into<String>, http: H) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            http,
        }
    }

    /// Best-effort fetch of a model's `/api/show` detail (chat template, Modelfile). A failure
    /// yields an empty one: the model is still advertised, just uncanonicalised and without a
    /// weights digest.
    fn fetch_show(&self, model_name: &str) -> ShowResponse {
        let body = serde_json::json!({ "name": model_name }).to_string();
        match self.http.post_json(&format!("{}/api/show", self.base_url), &body) {
            Ok(json) => serde_json::from_str::<ShowResponse>(&json).map(|s| ShowResponse { read: true, ..s }).unwrap_or_default(),
            Err(_) => ShowResponse::default(),
        }
    }

    /// Delete `model_name` from this Ollama (`DELETE /api/delete`): its files are removed from the
    /// computer and can't be brought back except by downloading it again. The caller decides whether
    /// it may (the desktop refuses a shared model and asks the user first); this only does it.
    pub fn delete_model(&self, model_name: &str) -> Result<(), AdapterError> {
        if model_name.trim().is_empty() {
            return Err(AdapterError::Unsupported("no model named".into()));
        }
        // `model` is the current field; `name` the older one (kept for older Ollama versions).
        let body = serde_json::json!({ "model": model_name, "name": model_name }).to_string();
        self.http.delete_json(&format!("{}/api/delete", self.base_url), &body).map(|_| ())
    }

    /// Best-effort check (via `/api/show` `capabilities`) of whether `model_name` supports
    /// thinking. Used to gate the top-level `think` switch: Ollama's `/api/chat` returns a 400
    /// for `think` on a model without the capability, so forwarding it unconditionally would
    /// break otherwise-valid requests. Defaults to `false` on any error or a model that doesn't
    /// advertise the capability — the conservative choice, since dropping `think` never breaks a
    /// request (a non-thinking model ignores it anyway) whereas sending it wrongly can 400.
    /// Consulted only when a caller actually set `think`, so plain serves pay no extra call.
    fn supports_thinking(&self, model_name: &str) -> bool {
        let body = serde_json::json!({ "name": model_name }).to_string();
        match self.http.post_json(&format!("{}/api/show", self.base_url), &body) {
            Ok(json) => serde_json::from_str::<ShowResponse>(&json)
                .map(|s| s.capabilities.unwrap_or_default().iter().any(|c| c == "thinking"))
                .unwrap_or(false),
            Err(_) => false,
        }
    }
}

impl<H: HttpClient> EngineAdapter for OllamaAdapter<H> {
    fn engine_name(&self) -> &'static str {
        "ollama"
    }

    /// `GET /api/ps`: the loaded models only partly on the graphics card (18 Dec 2026). One request,
    /// with the same client and timeout as detection; any failure is "not reported".
    fn memory_report(&self) -> Option<crate::engine_memory::EngineMemory> {
        let json = crate::http::probing(|| self.http.get(&format!("{}/api/ps", self.base_url))).ok()?;
        crate::engine_memory::ollama_partly_on_processor(&json)
    }

    /// The model's blob file, from `/api/show`'s Modelfile, when it exists on this machine (Ollama
    /// running locally) — scored by the side-scorer, since Ollama can't score a prompt itself.
    fn weights_path(&self, model_ref: &str) -> Option<std::path::PathBuf> {
        weights_blob_path(&self.fetch_show(model_ref).modelfile).filter(|p| p.is_file())
    }

    fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
        let tags_json = self.http.get(&format!("{}/api/tags", self.base_url))?;
        let tags: TagsResponse =
            serde_json::from_str(&tags_json).map_err(|e| AdapterError::Parse(e.to_string()))?;
        Ok(tags
            .models
            .iter()
            .map(|m| detected_from(m, &self.fetch_show(&m.name)))
            .collect())
    }

    /// Fix round 12 (P7-1): the prompt's count for an answer stopped before Ollama's final chunk, the
    /// only one that carries it (Ollama 0.40.25, `llm/llama_server.go`: a token's response holds only
    /// its text; `PromptEvalCount` is set on the `Stop` one). A closed request is cancelled, so its
    /// count never comes. So the same request is sent again for one token, not streamed, and its
    /// reply (one final chunk) read: the prompt was just evaluated, so it comes from the prompt cache
    /// (`cache_prompt: true`), and its `prompt_eval_count` is the whole prompt, cached part included.
    /// The thinking switch goes as in [`Self::serve_stream`], so the template builds the same prompt.
    fn count_prompt(&self, request: &InferenceRequest) -> Option<u64> {
        let think = match request.think {
            Some(v) if self.supports_thinking(&request.model_ref) => Some(v),
            _ => None,
        };
        let mut body: serde_json::Value = serde_json::from_str(&build_chat_body(&request.one_token(), think)).ok()?;
        body["stream"] = serde_json::Value::Bool(false);
        let reply = self
            .http
            .post_json_within(&format!("{}/api/chat", self.base_url), &body.to_string(), crate::adapter::PROMPT_RECOUNT_TIMEOUT)
            .map_err(|e| tracing::debug!(model = %request.model_ref, error = %e, "couldn't count a stopped answer's prompt"))
            .ok()?;
        parse_chat_chunk(&reply).ok()?.prompt_eval_count.filter(|n| *n > 0)
    }

    fn serve_stream(
        &self,
        request: &InferenceRequest,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<ServeOutcome, AdapterError> {
        // Capability-gate the thinking switch: only forward `think` to a model that advertises
        // the `thinking` capability, so a `think:true`/`think:false` request that lands on a
        // non-thinking model doesn't 400 (`"… does not support thinking"`). The probe runs only
        // when a caller actually set `think`, so plain serves make no extra `/api/show` call.
        let think = match request.think {
            Some(v) if self.supports_thinking(&request.model_ref) => Some(v),
            _ => None,
        };
        let body = build_chat_body(request, think);
        let lines = self
            .http
            .post_stream(&format!("{}/api/chat", self.base_url), &body)?;

        let mut chunk_tokens = 0u64;
        let mut eval_count = None;
        let mut engine = crate::adapter::EngineMetrics::default();
        let mut done = false;
        let mut hit_token_limit = false;
        let mut first_token_at: Option<std::time::Instant> = None;
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        // Reasoning models stream chain-of-thought in `message.thinking`, separate from
        // `content`. Wrap it in a single `<think>…</think>` block as it streams: open on the
        // first reasoning fragment, close before the first answer token (or at end if the model
        // only ever reasoned). Mirrors `openai.rs` so the native and OpenAI-compat adapters are
        // symmetric — reasoning that would otherwise be silently dropped is surfaced, and the
        // decode-TPS timer anchors on the first REAL generated token (reasoning included).
        let mut reasoning_open = false;
        // Past the answer's output limit, read on to the final chunk (its counts), sending nothing.
        let mut past = crate::adapter::PastLimit::default();
        for line in lines {
            // The caller asked to stop (out of budget, or the consumer left): drop the stream, which
            // makes the engine stop generating, and return what was sent. At the answer's limit (the
            // `num_predict` it was asked for), only once the final chunk is overdue (fix round 10).
            if past.stop_reading(&request.stop) {
                break;
            }
            let line = line?;
            if line.trim().is_empty() {
                continue; // keep-alive / blank framing line
            }
            let mut chunk = parse_chat_chunk(&line)?;
            if let Some(reasoning) = chunk
                .message
                .thinking
                .as_deref()
                .filter(|s| !s.is_empty())
            {
                if first_token_at.is_none() {
                    first_token_at = Some(std::time::Instant::now());
                }
                if past.may_send(&request.stop) {
                    if !reasoning_open {
                        on_delta("<think>");
                        reasoning_open = true;
                    }
                    on_delta(reasoning);
                    chunk_tokens += 1;
                }
            }
            if !chunk.message.content.is_empty() {
                if first_token_at.is_none() {
                    first_token_at = Some(std::time::Instant::now());
                }
                if past.may_send(&request.stop) {
                    // Close the reasoning block before the first answer token.
                    if reasoning_open {
                        on_delta("</think>\n\n");
                        reasoning_open = false;
                    }
                    on_delta(&chunk.message.content);
                    chunk_tokens += 1;
                }
            }
            // Tool calls can ride any chunk (usually the last). Normalise Ollama's shape to
            // OpenAI's: synthesise a stable `id` (Ollama omits it — coding agents match tool
            // results to calls by id) and render `arguments` as a JSON *string*.
            for otc in std::mem::take(&mut chunk.message.tool_calls) {
                let arguments = if otc.function.arguments.is_null() {
                    String::new()
                } else {
                    otc.function.arguments.to_string()
                };
                let id = otc
                    .id
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("call_{}", tool_calls.len() + 1));
                tool_calls.push(ToolCall {
                    id,
                    kind: "function".to_string(),
                    function: ToolCallFunction { name: otc.function.name, arguments },
                });
            }
            // The metrics all arrive together on the final chunk.
            if chunk.eval_count.is_some() {
                eval_count = chunk.eval_count; // authoritative count
                engine.eval_count = chunk.eval_count.unwrap_or(0);
                engine.eval_duration_ns = chunk.eval_duration.unwrap_or(0);
                engine.total_duration_ns = chunk.total_duration.unwrap_or(0);
                engine.load_duration_ns = chunk.load_duration.unwrap_or(0);
                engine.prompt_eval_count = chunk.prompt_eval_count.unwrap_or(0);
                engine.prompt_eval_duration_ns = chunk.prompt_eval_duration.unwrap_or(0);
            }
            if chunk.done {
                done = true;
                hit_token_limit = chunk.done_reason.as_deref() == Some("length");
                break;
            }
        }
        // The model produced only reasoning (no answer — e.g. hit the token cap mid-thought):
        // close the block so the consumer/UI renders the thinking instead of a blank bubble.
        if reasoning_open {
            on_delta("</think>");
        }
        // Anomaly: the engine reports it evaluated tokens but we emitted nothing (no content,
        // no reasoning, no tool calls). This is the silent-empty-response failure mode Fix A
        // targets — surface it rather than returning an invisibly blank serve.
        if chunk_tokens == 0
            && tool_calls.is_empty()
            && eval_count.map(|c| c > 0).unwrap_or(false)
        {
            tracing::warn!(
                eval_count = eval_count.unwrap_or(0),
                model = %request.model_ref,
                "ollama serve produced no output despite eval_count>0 (silent empty response)"
            );
        }
        let tokens = eval_count.unwrap_or(chunk_tokens);
        // Ollama normally reports authoritative eval timing, but occasionally omits
        // eval_duration (or the whole metrics chunk) on an otherwise-normal completion —
        // which would make native gen-TPS a misleading zero. Backfill from the measured
        // decode time (engine is local → first-token→end ≈ decode) and ensure eval_count
        // reflects the tokens actually streamed.
        if engine.eval_duration_ns == 0 && tokens > 0 {
            if let Some(t) = first_token_at {
                engine.eval_duration_ns =
                    std::time::Instant::now().duration_since(t).as_nanos() as u64;
            }
            if engine.eval_count == 0 {
                engine.eval_count = tokens;
            }
        }
        Ok(ServeOutcome { tokens, done, engine, tool_calls, hit_token_limit })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAGS_FIXTURE: &str = r#"{
        "models": [
            {
                "name": "qwen2.5:7b",
                "model": "qwen2.5:7b",
                "size": 4683087332,
                "details": {
                    "format": "gguf",
                    "family": "qwen2",
                    "families": ["qwen2"],
                    "parameter_size": "7.6B",
                    "quantization_level": "Q4_K_M"
                }
            },
            {
                "name": "llama3.2:1b",
                "model": "llama3.2:1b",
                "size": 1321098329,
                "details": {
                    "family": "llama",
                    "parameter_size": "1.2B",
                    "quantization_level": "Q8_0"
                }
            }
        ]
    }"#;

    const SHOW_FIXTURE: &str = r#"{
        "template": "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n<|im_start|>assistant\n",
        "parameters": "stop \"<|im_end|>\""
    }"#;

    /// Inject canned `/api/tags` + `/api/show` bodies and `/api/chat` stream lines (no
    /// network). The chat stream is a lazy iterator over fixture lines.
    #[derive(Default)]
    struct MockHttp {
        tags: String,
        show: String,
        stream_lines: Vec<String>,
        /// Captures the last `/api/chat` request body so tests can assert what the adapter sent
        /// (e.g. that the capability gate did/didn't include the top-level `think` key).
        last_chat_body: std::cell::RefCell<Option<String>>,
        /// Counts `/api/show` calls so tests can assert the capability probe runs only when a
        /// caller set `think` (a plain serve must pay no extra round-trip).
        show_calls: std::cell::RefCell<u32>,
    }

    impl HttpClient for MockHttp {
        fn get(&self, url: &str) -> Result<String, AdapterError> {
            if url.ends_with("/api/tags") {
                Ok(self.tags.clone())
            } else {
                Err(AdapterError::Http(format!("unexpected GET {url}")))
            }
        }
        fn post_json(&self, url: &str, _body: &str) -> Result<String, AdapterError> {
            if url.ends_with("/api/show") {
                *self.show_calls.borrow_mut() += 1;
                Ok(self.show.clone())
            } else {
                Err(AdapterError::Http(format!("unexpected POST {url}")))
            }
        }
        fn post_stream(
            &self,
            url: &str,
            body: &str,
        ) -> Result<Box<dyn Iterator<Item = Result<String, AdapterError>>>, AdapterError> {
            if url.ends_with("/api/chat") {
                *self.last_chat_body.borrow_mut() = Some(body.to_string());
                Ok(Box::new(self.stream_lines.clone().into_iter().map(Ok)))
            } else {
                Err(AdapterError::Http(format!("unexpected POST {url}")))
            }
        }
    }

    /// Share models › Delete (8 Dec): the delete is `DELETE /api/delete` naming the model, sent by
    /// the real transport (checked against a fake Ollama on a local port, never a real engine); an
    /// error status is an error; a transport without DELETE (every mock) deletes nothing.
    #[test]
    fn delete_model_sends_one_delete_to_the_engine() {
        use std::io::{Read, Write};
        let fake = |status: &'static str| {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let seen = std::thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                s.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                // Read the head, then the body by its Content-Length.
                loop {
                    let n = s.read(&mut chunk).unwrap();
                    buf.extend_from_slice(&chunk[..n]);
                    let text = String::from_utf8_lossy(&buf).to_string();
                    if let Some(head_end) = text.find("\r\n\r\n") {
                        let len = text.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap())).unwrap_or(0);
                        if buf.len() >= head_end + 4 + len || n == 0 {
                            break;
                        }
                    }
                }
                s.write_all(format!("HTTP/1.1 {status}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n").as_bytes()).unwrap();
                String::from_utf8_lossy(&buf).to_string()
            });
            (url, seen)
        };
        let (url, seen) = fake("200 OK");
        let a = OllamaAdapter::new(url, crate::http::ReqwestClient::new().unwrap());
        a.delete_model("qwen2.5:0.5b").unwrap();
        let req = seen.join().unwrap();
        assert!(req.starts_with("DELETE /api/delete HTTP/1.1"), "{req}");
        let body = &req[req.find("\r\n\r\n").unwrap() + 4..];
        let v: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(v["model"], "qwen2.5:0.5b");
        // Ollama answers 404 for a model it doesn't have: an error, not a silent success.
        let (url, seen) = fake("404 Not Found");
        let a = OllamaAdapter::new(url, crate::http::ReqwestClient::new().unwrap());
        assert!(a.delete_model("gone:1b").is_err());
        seen.join().unwrap();
        // A transport without DELETE can't delete; an empty name is refused before any call.
        assert!(adapter("{}", "{}").delete_model("qwen2.5:0.5b").is_err());
        assert!(adapter("{}", "{}").delete_model(" ").is_err());
    }

    fn adapter(tags: &str, show: &str) -> OllamaAdapter<MockHttp> {
        OllamaAdapter::new(
            DEFAULT_OLLAMA_URL,
            MockHttp { tags: tags.into(), show: show.into(), ..Default::default() },
        )
    }

    fn serve_adapter(lines: &[&str]) -> OllamaAdapter<MockHttp> {
        OllamaAdapter::new(
            DEFAULT_OLLAMA_URL,
            MockHttp {
                stream_lines: lines.iter().map(|s| s.to_string()).collect(),
                ..Default::default()
            },
        )
    }

    /// A serve adapter whose `/api/show` returns `show` — lets the capability gate see (or not
    /// see) the `thinking` capability.
    fn serve_adapter_with_show(lines: &[&str], show: &str) -> OllamaAdapter<MockHttp> {
        OllamaAdapter::new(
            DEFAULT_OLLAMA_URL,
            MockHttp {
                show: show.into(),
                stream_lines: lines.iter().map(|s| s.to_string()).collect(),
                ..Default::default()
            },
        )
    }

    fn user_req(prompt: &str) -> InferenceRequest {
        InferenceRequest { stop: Default::default(),
            model_ref: "qwen2.5:7b".into(),
            messages: vec![crate::adapter::ChatMessage { role: "user".into(), content: prompt.into(), ..Default::default() }],
            max_tokens: Some(128),
            temperature: Some(0.7),
            tools: Vec::new(),
            think: None, seed: None,
        }
    }

    #[test]
    fn detects_models_with_canonical_ids() {
        let models = adapter(TAGS_FIXTURE, SHOW_FIXTURE).detect_models().unwrap();
        assert_eq!(models.len(), 2);

        let qwen = &models[0];
        assert_eq!(qwen.engine_ref, "qwen2.5:7b"); // engine handle preserved for serving
        assert_eq!(qwen.size_bytes, 4683087332);
        // canonical id: family/params lowercased, quant normalised, 16-hex template hash.
        let parts: Vec<&str> = qwen.canonical_id.split('/').collect();
        assert_eq!(parts.len(), 4, "canonical id should have 4 components: {}", qwen.canonical_id);
        assert_eq!(parts[0], "qwen2");
        assert_eq!(parts[1], "7.6b");
        assert!(!parts[2].is_empty(), "quant component present");
        assert_eq!(parts[3].len(), 16, "template hash is 16 hex chars");
    }

    #[test]
    fn distinct_models_get_distinct_engine_refs() {
        let models = adapter(TAGS_FIXTURE, SHOW_FIXTURE).detect_models().unwrap();
        assert_eq!(models[1].engine_ref, "llama3.2:1b");
        assert_eq!(models[1].family, "llama");
        assert_ne!(models[0].engine_ref, models[1].engine_ref);
    }

    #[test]
    fn no_template_yields_empty_canonical_id_but_still_detected() {
        // /api/show returns no template → uncanonicalised, but the model is still listed
        // (engine_ref/family/quant retained) so the router can keep it as legacy.
        let models = adapter(TAGS_FIXTURE, r#"{"parameters": "x"}"#).detect_models().unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].canonical_id, "");
        assert_eq!(models[0].engine_ref, "qwen2.5:7b");
        assert_eq!(models[0].family, "qwen2");
    }

    #[test]
    fn empty_model_list_is_ok() {
        let models = adapter(r#"{"models": []}"#, SHOW_FIXTURE).detect_models().unwrap();
        assert!(models.is_empty());
    }

    #[test]
    fn item8_tool_calling_is_what_api_show_capabilities_reports() {
        use crate::adapter::ToolEvidence;
        let tc = |show: &str| adapter(TAGS_FIXTURE, show).detect_models().unwrap()[0].tool_calling;
        assert_eq!(tc(r#"{"template":"t","capabilities":["completion","tools"]}"#), ToolEvidence::Supported);
        assert_eq!(tc(r#"{"template":"t","capabilities":["completion","vision"]}"#), ToolEvidence::NotSupported);
        // An Ollama that reports no capabilities: nothing reliable, not "not supported".
        assert_eq!(tc(SHOW_FIXTURE), ToolEvidence::NotReported);
        assert_eq!(tc(r#"{"template":"t","capabilities":[]}"#), ToolEvidence::NotReported);
        // A reply that can't be read: couldn't ask.
        assert_eq!(tc("not json"), ToolEvidence::Unknown);
    }

    /// Decision models (18 Dec 2026): Ollama 0.35+ `/api/show` for one says `"capabilities":
    /// ["decision"]` (plus `vision`/`audio` it declares) and leaves `completion` out
    /// (`server/images.go` `publicCapabilities`); only that marks a model, read from the reply
    /// detection already fetched. A reply read says yes or no; one that wasn't read says nothing.
    #[test]
    fn a_decision_model_is_what_api_show_capabilities_says_and_nothing_else() {
        let dec = |show: &str| adapter(TAGS_FIXTURE, show).detect_models().unwrap()[0].decision.only;
        // Ollama's own shapes for a decision model, with the fields it sends beside them.
        assert_eq!(dec(r#"{"license":"","modelfile":"FROM /x/blobs/sha256-ab","template":"","details":{"format":"gguf","family":"kev"},"model_info":{},"capabilities":["decision"],"modified_at":"2026-12-14T10:00:00Z"}"#), Some(true));
        assert_eq!(dec(r#"{"template":"","capabilities":["decision","vision"]}"#), Some(true));
        // A chat model, an embedding model, and one that both decides and chats: read, not decision only.
        assert_eq!(dec(r#"{"template":"t","capabilities":["completion","tools","thinking"]}"#), Some(false));
        assert_eq!(dec(r#"{"template":"","capabilities":["embedding"]}"#), Some(false));
        assert_eq!(dec(r#"{"template":"t","capabilities":["completion","decision"]}"#), Some(false));
        // An older Ollama (no capabilities) and an empty list were read: no.
        assert_eq!(dec(SHOW_FIXTURE), Some(false));
        assert_eq!(dec(r#"{"template":"t","capabilities":[]}"#), Some(false));
        // A reply that can't be read: not read.
        assert_eq!(dec("not json"), None);
        // A name is never evidence, whatever it says.
        let named = r#"{"models":[{"name":"nemotron-3.5-decision:latest","size":1,"details":{"family":"nemotron"}}]}"#;
        assert!(!adapter(named, SHOW_FIXTURE).detect_models().unwrap()[0].decision_only());
    }

    /// A failed `/api/show` (the engine refused or timed out) reads nothing: `None`, unless
    /// `/api/tags` itself lists the model's capabilities (recent Ollama, `server/model_list.go`).
    /// The manifest digest from `/api/tags` is kept either way.
    #[test]
    fn a_failed_api_show_reads_nothing_unless_api_tags_says() {
        struct NoShow(&'static str);
        impl HttpClient for NoShow {
            fn get(&self, _url: &str) -> Result<String, AdapterError> {
                Ok(self.0.into())
            }
            fn post_json(&self, _url: &str, _body: &str) -> Result<String, AdapterError> {
                Err(AdapterError::Http("ollama: 500 Internal Server Error".into()))
            }
            fn post_stream(&self, _u: &str, _b: &str) -> Result<Box<dyn Iterator<Item = Result<String, AdapterError>>>, AdapterError> {
                Err(AdapterError::Http("unused".into()))
            }
        }
        let models = OllamaAdapter::new("http://x", NoShow(TAGS_FIXTURE)).detect_models().unwrap();
        assert_eq!(models.len(), 2);
        assert!(models.iter().all(|m| m.decision.only.is_none() && !m.decision_only()));
        let tags = r#"{"models":[{"name":"d3:latest","model":"d3:latest","size":1500000000,"digest":"9a1f00","capabilities":["decision"],"details":{"family":"d3"}},{"name":"qwen3:0.6b","digest":"77aa","capabilities":["completion","tools"],"details":{}},{"name":"old:1b","digest":"55bb","details":{}}]}"#;
        let models = OllamaAdapter::new("http://x", NoShow(tags)).detect_models().unwrap();
        let got: Vec<_> = models.iter().map(|m| (m.engine_ref.as_str(), m.decision.only, m.decision.listed_as.as_str())).collect();
        assert_eq!(got, [("d3:latest", Some(true), "9a1f00"), ("qwen3:0.6b", Some(false), "77aa"), ("old:1b", None, "55bb")]);
    }

    #[test]
    fn malformed_tags_json_is_a_parse_error() {
        let err = adapter("not json", SHOW_FIXTURE).detect_models().unwrap_err();
        assert!(matches!(err, AdapterError::Parse(_)));
    }

    #[test]
    fn canonical_for_is_deterministic_and_template_sensitive() {
        let a = canonical_for("qwen2", "7.6B", "Q4_K_M", "template-A");
        let b = canonical_for("qwen2", "7.6B", "Q4_K_M", "template-A");
        let c = canonical_for("qwen2", "7.6B", "Q4_K_M", "template-B");
        assert_eq!(a, b);
        assert_ne!(a, c, "a different chat template → a different canonical id");
        assert_eq!(canonical_for("", "7.6B", "Q4_K_M", "t"), ""); // missing family
        assert_eq!(canonical_for("qwen2", "7.6B", "Q4_K_M", ""), ""); // missing template
    }

    #[test]
    fn the_weights_digest_is_the_model_blob_named_in_the_modelfile() {
        // The weights blob's digest (content-addressed), not the manifest digest /api/tags reports.
        let blob = "c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515";
        let json = r#"{"models":[{"name":"qwen2.5:0.5b","size":123,"digest":"a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67",
            "details":{"family":"qwen2","parameter_size":"494.03M","quantization_level":"Q4_K_M"}}]}"#;
        let tags: TagsResponse = serde_json::from_str(json).unwrap();
        let show: ShowResponse = serde_json::from_value(serde_json::json!({
            "template": "the-chat-template",
            "modelfile": format!("# Modelfile generated by \"ollama show\"\nFROM /Users/x/.ollama/models/blobs/sha256-{blob}\nTEMPLATE \"\"\"…\"\"\"\n"),
        }))
        .unwrap();
        let d = detected_from(&tags.models[0], &show);
        assert_eq!(d.weight_digest, format!("sha256:{blob}"));
        assert_eq!(d.engine_ref, "qwen2.5:0.5b");
        // Windows paths, and a Modelfile that doesn't point at a blob (or no /api/show at all).
        assert_eq!(weights_digest_from_modelfile(&format!("FROM C:\\Users\\x\\.ollama\\models\\blobs\\sha256-{blob}")), format!("sha256:{blob}"));
        assert_eq!(weights_digest_from_modelfile("FROM ./local.gguf"), "");
        assert!(detected_from(&tags.models[0], &ShowResponse::default()).weight_digest.is_empty());
        // An older Ollama that omits `digest` still parses.
        let legacy: TagsResponse = serde_json::from_str(r#"{"models":[{"name":"m","size":0,"details":{}}]}"#).unwrap();
        assert!(detected_from(&legacy.models[0], &show).weight_digest.starts_with("sha256:"));
    }

    // ── streaming completion proxy ──

    #[test]
    fn build_chat_body_has_stream_messages_and_options() {
        let body = build_chat_body(&user_req("hi there"), None);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["model"], "qwen2.5:7b");
        assert_eq!(v["stream"], true);
        assert_eq!(v["messages"][0]["role"], "user");
        assert_eq!(v["messages"][0]["content"], "hi there");
        assert_eq!(v["options"]["num_predict"], 128);
        assert_eq!(v["options"]["temperature"], 0.7);
        assert!(v.get("tools").is_none(), "no tools field on a plain chat");
        assert!(v.get("think").is_none(), "no think field when unset (byte-identical to before)");
    }

    #[test]
    fn build_chat_body_pins_seed_for_a_deterministic_serve() {
        // Deterministic serve (2b): a set seed appears under `options.seed`; unset ⇒ no key
        // (byte-identical to before).
        let mut req = user_req("hi");
        req.seed = Some(7);
        let v: serde_json::Value = serde_json::from_str(&build_chat_body(&req, None)).unwrap();
        assert_eq!(v["options"]["seed"], 7);

        let plain: serde_json::Value =
            serde_json::from_str(&build_chat_body(&user_req("hi"), None)).unwrap();
        assert!(plain["options"].get("seed").is_none(), "no seed key when unset");
    }

    #[test]
    fn build_chat_body_emits_top_level_think_when_set() {
        // `think` is passed explicitly (the capability-gated value the serve loop resolves).
        let req = user_req("2+2?");
        let v: serde_json::Value =
            serde_json::from_str(&build_chat_body(&req, Some(false))).unwrap();
        // Ollama's thinking switch is a TOP-LEVEL key, not under `options`.
        assert_eq!(v["think"], false);
        assert!(v["options"].get("think").is_none(), "think must not be nested under options");

        let v: serde_json::Value =
            serde_json::from_str(&build_chat_body(&req, Some(true))).unwrap();
        assert_eq!(v["think"], true);

        // None ⇒ no key (a plain request, byte-identical to pre-thinking behaviour).
        let v: serde_json::Value = serde_json::from_str(&build_chat_body(&req, None)).unwrap();
        assert!(v.get("think").is_none());
    }

    #[test]
    fn build_chat_body_forwards_tools_verbatim() {
        let mut req = user_req("what's the weather?");
        req.tools = vec![serde_json::json!({
            "type": "function",
            "function": { "name": "get_weather", "parameters": { "type": "object" } }
        })];
        let v: serde_json::Value = serde_json::from_str(&build_chat_body(&req, None)).unwrap();
        assert_eq!(v["tools"][0]["function"]["name"], "get_weather");
    }

    #[test]
    fn build_chat_body_forwards_multi_turn_tool_messages_in_ollama_shape() {
        use crate::adapter::{ChatMessage, ToolCall, ToolCallFunction};
        let mut req = user_req("weather?");
        req.messages = vec![
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: Some(vec![ToolCall {
                    id: "call_1".into(),
                    kind: "function".into(),
                    function: ToolCallFunction { name: "get_weather".into(), arguments: r#"{"city":"SF"}"#.into() },
                }]),
                ..Default::default()
            },
            ChatMessage { role: "tool".into(), content: "72F".into(), name: Some("get_weather".into()), ..Default::default() },
        ];
        let v: serde_json::Value = serde_json::from_str(&build_chat_body(&req, None)).unwrap();
        // Ollama wants arguments as an OBJECT (we parse our string back), and no id/type.
        assert_eq!(v["messages"][0]["tool_calls"][0]["function"]["name"], "get_weather");
        assert_eq!(v["messages"][0]["tool_calls"][0]["function"]["arguments"]["city"], "SF");
        assert!(v["messages"][0]["tool_calls"][0]["function"]["arguments"].is_object());
        // Tool result carries tool_name (Ollama's field), not tool_call_id.
        assert_eq!(v["messages"][1]["role"], "tool");
        assert_eq!(v["messages"][1]["tool_name"], "get_weather");
    }

    #[test]
    fn serve_stream_parses_tool_calls_into_openai_shape() {
        // Ollama emits a tool call on the final chunk: no `id`, `arguments` as an object.
        let lines = [
            r#"{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"SF"}}}]},"done":true,"eval_count":9}"#,
        ];
        let mut out = String::new();
        let outcome = serve_adapter(&lines)
            .serve_stream(&user_req("weather in SF?"), &mut |d| out.push_str(d))
            .unwrap();
        assert!(out.is_empty(), "a tool-call turn streams no text");
        assert_eq!(outcome.tool_calls.len(), 1);
        let tc = &outcome.tool_calls[0];
        assert_eq!(tc.id, "call_1", "a stable id is synthesised (Ollama omits it)");
        assert_eq!(tc.kind, "function");
        assert_eq!(tc.function.name, "get_weather");
        // arguments normalised to a JSON *string* (OpenAI convention).
        let args: serde_json::Value = serde_json::from_str(&tc.function.arguments).unwrap();
        assert_eq!(args["city"], "SF");
    }

    #[test]
    fn serve_stream_mixes_text_then_tool_call() {
        // A model may narrate, then call a tool across two chunks; ids increment per call.
        let lines = [
            r#"{"message":{"content":"Let me check. "},"done":false}"#,
            r#"{"message":{"content":"","tool_calls":[{"function":{"name":"a","arguments":{}}}]},"done":false}"#,
            r#"{"message":{"content":"","tool_calls":[{"function":{"name":"b","arguments":{"x":1}}}]},"done":true,"eval_count":5}"#,
        ];
        let mut out = String::new();
        let outcome = serve_adapter(&lines)
            .serve_stream(&user_req("hi"), &mut |d| out.push_str(d))
            .unwrap();
        assert_eq!(out, "Let me check. ");
        assert_eq!(outcome.tool_calls.len(), 2);
        assert_eq!(outcome.tool_calls[0].id, "call_1");
        assert_eq!(outcome.tool_calls[0].function.name, "a");
        assert_eq!(outcome.tool_calls[1].id, "call_2");
        assert_eq!(outcome.tool_calls[1].function.name, "b");
    }

    #[test]
    fn a_length_done_reason_is_reported_as_the_engine_s_token_limit() {
        let serve = |reason: &str| {
            let last = format!(r#"{{"message":{{"role":"assistant","content":""}},"done":true,"done_reason":"{reason}","eval_count":2}}"#);
            let lines = [r#"{"message":{"role":"assistant","content":"Hi"},"done":false}"#, last.as_str()];
            serve_adapter(&lines).serve_stream(&user_req("hi"), &mut |_| {}).unwrap()
        };
        assert!(serve("length").hit_token_limit);
        assert!(!serve("stop").hit_token_limit);
    }

    #[test]
    fn serve_stream_concatenates_deltas_and_reports_engine_token_count() {
        let lines = [
            r#"{"message":{"role":"assistant","content":"Hello"},"done":false}"#,
            r#"{"message":{"role":"assistant","content":", "},"done":false}"#,
            r#"{"message":{"role":"assistant","content":"world"},"done":false}"#,
            r#"{"message":{"role":"assistant","content":""},"done":true,"eval_count":7}"#,
        ];
        let mut out = String::new();
        let outcome = serve_adapter(&lines)
            .serve_stream(&user_req("hi"), &mut |d| out.push_str(d))
            .unwrap();
        assert_eq!(out, "Hello, world");
        assert!(outcome.done);
        assert_eq!(outcome.tokens, 7, "uses Ollama's authoritative eval_count");
    }

    #[test]
    fn serve_stream_surfaces_thinking_wrapped_before_content() {
        // A Qwen3-class thinking model streams its chain-of-thought in `message.thinking`
        // (content empty) before the answer. Fix A: it must be surfaced, wrapped in a single
        // `<think>…</think>` block, then the answer — not silently dropped.
        let lines = [
            r#"{"message":{"role":"assistant","content":"","thinking":"The user asks 2+2. "},"done":false}"#,
            r#"{"message":{"content":"","thinking":"That is 4."},"done":false}"#,
            r#"{"message":{"content":"The answer is 4."},"done":false}"#,
            r#"{"message":{"content":""},"done":true,"eval_count":12}"#,
        ];
        let mut out = String::new();
        let outcome = serve_adapter(&lines)
            .serve_stream(&user_req("2+2?"), &mut |d| out.push_str(d))
            .unwrap();
        assert_eq!(
            out, "<think>The user asks 2+2. That is 4.</think>\n\nThe answer is 4.",
            "reasoning is wrapped and closed before the answer"
        );
        assert!(outcome.done);
        assert_eq!(outcome.tokens, 12, "uses Ollama's authoritative eval_count");
    }

    // Capability gate for the `think` switch (Fix 2): forward it only to a model that
    // advertises the `thinking` capability, else drop it (a non-thinking model 400s on `think`).
    const SHOW_THINKING: &str = r#"{"template":"t","capabilities":["completion","tools","thinking"]}"#;
    const SHOW_NO_THINKING: &str = r#"{"template":"t","capabilities":["completion","tools"]}"#;

    #[test]
    fn serve_stream_forwards_think_for_thinking_capable_model() {
        let lines = [r#"{"message":{"content":"9"},"done":true,"eval_count":1}"#];
        let adapter = serve_adapter_with_show(&lines, SHOW_THINKING);
        let mut req = user_req("2+2?");
        req.think = Some(false);
        let mut out = String::new();
        adapter.serve_stream(&req, &mut |d| out.push_str(d)).unwrap();
        let body: serde_json::Value =
            serde_json::from_str(adapter.http.last_chat_body.borrow().as_deref().unwrap()).unwrap();
        assert_eq!(body["think"], false, "think forwarded to a thinking-capable model");
        assert_eq!(*adapter.http.show_calls.borrow(), 1, "capability probed once when think set");
    }

    #[test]
    fn serve_stream_drops_think_for_non_thinking_model() {
        // The regression guard: a `think` request that lands on a non-thinking model must NOT
        // reach the engine (Ollama 400s on it) — the gate strips it so the serve still succeeds.
        let lines = [r#"{"message":{"content":"hi"},"done":true,"eval_count":1}"#];
        let adapter = serve_adapter_with_show(&lines, SHOW_NO_THINKING);
        let mut req = user_req("hi");
        req.think = Some(true);
        let mut out = String::new();
        adapter.serve_stream(&req, &mut |d| out.push_str(d)).unwrap();
        let body: serde_json::Value =
            serde_json::from_str(adapter.http.last_chat_body.borrow().as_deref().unwrap()).unwrap();
        assert!(body.get("think").is_none(), "think dropped for a non-thinking model (avoids 400)");
    }

    #[test]
    fn serve_stream_makes_no_capability_probe_when_think_unset() {
        // A plain serve (think:None) must not incur the /api/show capability call — the mock's
        // empty `show` would parse-fail, but we simply never call it. Body carries no think key.
        let lines = [r#"{"message":{"content":"hi"},"done":true,"eval_count":1}"#];
        let adapter = serve_adapter(&lines); // empty show
        let out_req = user_req("hi"); // think defaults to None
        let mut out = String::new();
        adapter.serve_stream(&out_req, &mut |d| out.push_str(d)).unwrap();
        let body: serde_json::Value =
            serde_json::from_str(adapter.http.last_chat_body.borrow().as_deref().unwrap()).unwrap();
        assert!(body.get("think").is_none());
        assert_eq!(out, "hi");
        assert_eq!(*adapter.http.show_calls.borrow(), 0, "no capability probe on a plain serve");
    }

    #[test]
    fn serve_stream_closes_think_block_when_only_reasoning() {
        // The failing "cleanup/rewrite" case: the model spends its whole budget thinking and
        // emits no `content`. The reasoning must still surface (closed `<think>` block) rather
        // than a silent empty response.
        let lines = [
            r#"{"message":{"content":"","thinking":"Let me reconsider… "},"done":false}"#,
            r#"{"message":{"content":"","thinking":"still unsure."},"done":true,"eval_count":8}"#,
        ];
        let mut out = String::new();
        let outcome = serve_adapter(&lines)
            .serve_stream(&user_req("hard question"), &mut |d| out.push_str(d))
            .unwrap();
        assert_eq!(out, "<think>Let me reconsider… still unsure.</think>");
        assert!(outcome.done);
        assert!(!out.is_empty(), "reasoning-only serve is never silently empty");
    }

    #[test]
    fn serve_stream_falls_back_to_chunk_count_without_eval_count() {
        let lines = [
            r#"{"message":{"content":"a"},"done":false}"#,
            r#"{"message":{"content":"b"},"done":false}"#,
            r#"{"message":{"content":""},"done":true}"#, // no eval_count
        ];
        let mut out = String::new();
        let outcome = serve_adapter(&lines)
            .serve_stream(&user_req("hi"), &mut |d| out.push_str(d))
            .unwrap();
        assert_eq!(out, "ab");
        assert_eq!(outcome.tokens, 2); // 2 non-empty content chunks
        // Backfill: with no metrics chunk, eval_count is filled from the streamed tokens so
        // native gen-TPS is computable rather than a degenerate zero.
        assert_eq!(outcome.engine.eval_count, 2);
    }

    #[test]
    fn serve_stream_backfills_eval_duration_when_ollama_omits_it() {
        // The observed quirk: a normal completion with eval_count but no eval_duration.
        // Without the backfill, native gen-TPS would be a misleading zero.
        let lines = [
            r#"{"message":{"content":"a"},"done":false}"#,
            r#"{"message":{"content":"b"},"done":true,"eval_count":2}"#, // no eval_duration
        ];
        let mut out = String::new();
        let outcome = serve_adapter(&lines)
            .serve_stream(&user_req("hi"), &mut |d| out.push_str(d))
            .unwrap();
        assert_eq!(outcome.tokens, 2);
        assert_eq!(outcome.engine.eval_count, 2);
        // eval_duration is now the measured decode time (> 0), not the engine's missing 0.
        assert!(outcome.engine.eval_duration_ns > 0);
    }

    #[test]
    fn serve_stream_stops_at_done_and_skips_blank_lines() {
        let lines = [
            "",
            r#"{"message":{"content":"x"},"done":false}"#,
            r#"{"message":{"content":""},"done":true,"eval_count":1}"#,
            r#"{"message":{"content":"LEAKED"},"done":false}"#, // after done — must be ignored
        ];
        let mut out = String::new();
        serve_adapter(&lines)
            .serve_stream(&user_req("hi"), &mut |d| out.push_str(d))
            .unwrap();
        assert_eq!(out, "x", "nothing after the done chunk is emitted");
    }

    /// Fix round 10 (P5-1): stopped at the answer's output limit, the adapter reads on to Ollama's final
    /// chunk, whose `prompt_eval_count` the answer is billed by, and sends nothing past the limit (here
    /// an engine a token over). Stopped now, it drops the stream before the next line, as before.
    #[test]
    fn at_its_limit_the_final_chunks_counts_are_read_and_nothing_more_is_sent() {
        let lines = [
            r#"{"message":{"content":"a"},"done":false}"#,
            r#"{"message":{"content":"b"},"done":false}"#,
            r#"{"message":{"content":"c"},"done":false}"#,
            r#"{"message":{"content":""},"done":true,"done_reason":"length","prompt_eval_count":50,"eval_count":3}"#,
        ];
        for at_limit in [true, false] {
            let req = user_req("hi");
            let stop = req.stop.clone();
            let mut out = String::new();
            let o = serve_adapter(&lines)
                .serve_stream(&req, &mut |d| {
                    out.push_str(d);
                    if out.len() == 2 {
                        if at_limit { stop.set_at_limit() } else { stop.set() }
                    }
                })
                .unwrap();
            assert_eq!(out, "ab", "nothing past the limit is sent");
            if at_limit {
                assert_eq!((o.engine.prompt_eval_count, o.done, o.hit_token_limit), (50, true, true));
            } else {
                assert_eq!((o.engine.prompt_eval_count, o.done), (0, false), "dropped before its final chunk");
            }
        }
    }

    /// Fix round 10 (P5-1): an engine that runs on past the limit it was asked for is dropped once
    /// LIMIT_OVERRUN_PIECES pieces past it have come (none of them sent), so its count never comes.
    #[test]
    fn an_engine_that_runs_on_past_its_limit_is_dropped() {
        let mut lines = vec![r#"{"message":{"content":"x"},"done":false}"#; 200];
        lines.push(r#"{"message":{"content":""},"done":true,"prompt_eval_count":50,"eval_count":201}"#);
        let req = user_req("hi");
        let stop = req.stop.clone();
        let mut out = String::new();
        let o = serve_adapter(&lines)
            .serve_stream(&req, &mut |d| {
                out.push_str(d);
                if out.len() == 4 {
                    stop.set_at_limit();
                }
            })
            .unwrap();
        assert_eq!(out, "xxxx");
        assert_eq!((o.engine.prompt_eval_count, o.done), (0, false));
    }

    #[test]
    fn serve_stream_surfaces_engine_error_chunk() {
        let lines = [r#"{"error":"model 'ghost' not found"}"#];
        let err = serve_adapter(&lines)
            .serve_stream(&user_req("hi"), &mut |_| {})
            .unwrap_err();
        assert!(matches!(err, AdapterError::Http(_)));
    }

    #[test]
    fn serve_stream_malformed_chunk_is_a_parse_error() {
        let lines = [r#"{"message":{"content":"ok"},"done":false}"#, "not json"];
        let err = serve_adapter(&lines)
            .serve_stream(&user_req("hi"), &mut |_| {})
            .unwrap_err();
        assert!(matches!(err, AdapterError::Parse(_)));
    }

    /// Live end-to-end check against a real Ollama. Ignored by default (CI/this env have
    /// no engine); run manually with `cargo test -p openhydra-agent -- --ignored` on a
    /// machine with Ollama up and ≥1 model pulled.
    #[test]
    #[ignore = "requires a live Ollama named by OPENHYDRA_TEST_OLLAMA with >=1 model"]
    fn live_smoke_detect_and_serve() {
        // Only an Ollama named for tests, never whatever answers on 11434 (21 Dec: on a developer's
        // Mac that is their own, and this test chats with it, loading a model).
        let Some(url) = std::env::var("OPENHYDRA_TEST_OLLAMA").ok().filter(|u| !u.is_empty()) else {
            eprintln!("skipped: OPENHYDRA_TEST_OLLAMA is not set");
            return;
        };
        let agent = crate::live_ollama(&url).unwrap();
        let models = agent.detect_models().unwrap();
        assert!(!models.is_empty(), "no Ollama models found");

        let req = InferenceRequest { stop: Default::default(),
            model_ref: models[0].engine_ref.clone(),
            messages: vec![crate::adapter::ChatMessage {
                role: "user".into(),
                content: "Reply with one word.".into(),
                ..Default::default()
            }],
            max_tokens: Some(16),
            temperature: Some(0.0),
            tools: Vec::new(),
            think: None, seed: None,
        };
        let mut out = String::new();
        let outcome = agent.serve_stream(&req, &mut |d| out.push_str(d)).unwrap();
        assert!(!out.is_empty(), "engine streamed no text");
        assert!(outcome.tokens > 0);
    }

    // ── engine memory (18 Dec 2026) ──

    #[test]
    fn memory_is_read_from_api_ps() {
        let answer = r#"{"models":[{"name":"qwen3:32b","model":"qwen3:32b","size":21474836480,"digest":"2ae6","details":{"format":"gguf"},"expires_at":"2026-12-18T14:38:31Z","size_vram":10737418240,"context_length":4096},
            {"name":"mistral:latest","model":"mistral:latest","size":5137025024,"digest":"2ae6","details":{},"expires_at":"2026-12-18T14:38:31Z","size_vram":5137025024}]}"#;
        let adapter = OllamaAdapter::new(DEFAULT_OLLAMA_URL, crate::engine_memory::OneAnswer::new("/api/ps", Ok(answer.into())));
        assert_eq!(adapter.memory_report().unwrap().partly_on_processor, ["qwen3:32b"]);
        assert_eq!(adapter.http.calls(), 1, "one request");
    }

    #[test]
    fn memory_not_reported_on_a_failure_or_an_unreadable_answer() {
        for answer in [Err(AdapterError::Http("timed out".into())), Ok("nope".into()), Ok(r#"{"models":"x"}"#.into())] {
            let adapter = OllamaAdapter::new(DEFAULT_OLLAMA_URL, crate::engine_memory::OneAnswer::new("/api/ps", answer));
            assert_eq!(adapter.memory_report(), None);
        }
    }

    /// Fix round 12 (P7-1): a stopped answer's prompt is counted by sending Ollama the same request
    /// for one token, not streamed (never `num_predict` 0: Ollama 0.40.25 leaves a 0 out, and its
    /// llama-server then has no limit), and reading its final chunk's `prompt_eval_count`. The
    /// thinking switch goes only to a model that has it, as for the serve, so the prompt is the same.
    /// No count (refused, a 0, an error in the reply) is None.
    #[test]
    fn a_stopped_answers_prompt_is_counted_with_one_token_of_the_same_request() {
        struct Recount {
            answer: Result<String, AdapterError>,
            thinking: bool,
            asked: std::cell::RefCell<Vec<(String, serde_json::Value)>>,
        }
        impl HttpClient for Recount {
            fn get(&self, url: &str) -> Result<String, AdapterError> {
                Err(AdapterError::Http(format!("unexpected GET {url}")))
            }
            fn post_json(&self, url: &str, body: &str) -> Result<String, AdapterError> {
                if url.ends_with("/api/show") {
                    return Ok(if self.thinking { r#"{"capabilities":["completion","thinking"]}"# } else { r#"{"capabilities":["completion"]}"# }.into());
                }
                self.asked.borrow_mut().push((url.to_string(), serde_json::from_str(body).unwrap()));
                self.answer.clone()
            }
            fn post_stream(&self, url: &str, _: &str) -> Result<Box<dyn Iterator<Item = Result<String, AdapterError>>>, AdapterError> {
                Err(AdapterError::Http(format!("unexpected stream {url}")))
            }
        }
        let request = InferenceRequest {
            model_ref: "qwen3:8b".into(),
            messages: vec![crate::adapter::ChatMessage { role: "user".into(), content: "Count to 1000".into(), ..Default::default() }],
            max_tokens: Some(947),
            temperature: Some(0.7),
            tools: vec![serde_json::json!({ "type": "function", "function": { "name": "f", "parameters": {} } })],
            think: Some(false),
            ..Default::default()
        };
        request.stop.set();
        let final_chunk = r#"{"model":"qwen3:8b","message":{"role":"assistant","content":"1"},"done":true,"done_reason":"length","prompt_eval_count":50,"prompt_eval_cached_count":49,"eval_count":1}"#;
        for thinking in [true, false] {
            let http = Recount { answer: Ok(final_chunk.into()), thinking, asked: Default::default() };
            let adapter = OllamaAdapter::new(DEFAULT_OLLAMA_URL, http);
            assert_eq!(adapter.count_prompt(&request), Some(50), "the whole prompt, its cached part included");
            let asked = adapter.http.asked.borrow();
            assert_eq!(asked.len(), 1);
            let (url, body) = &asked[0];
            assert!(url.ends_with("/api/chat"), "{url}");
            let served: serde_json::Value = serde_json::from_str(&build_chat_body(&request, thinking.then_some(false))).unwrap();
            assert_eq!((&body["messages"], &body["tools"], &body["think"]), (&served["messages"], &served["tools"], &served["think"]), "the same prompt as the serve");
            assert_eq!((body["stream"].as_bool(), body["options"]["num_predict"].as_u64()), (Some(false), Some(1)));
        }
        for (answer, why) in [
            (Err(AdapterError::Http("timed out".into())), "refused or too slow"),
            (Ok(r#"{"message":{"content":""},"done":true,"prompt_eval_count":0}"#.to_string()), "a 0"),
            (Ok(r#"{"message":{"content":""},"done":true}"#.to_string()), "none"),
            (Ok(r#"{"error":"model is loading"}"#.to_string()), "an error"),
            (Ok("not json".to_string()), "unreadable"),
        ] {
            let adapter = OllamaAdapter::new(DEFAULT_OLLAMA_URL, Recount { answer, thinking: false, asked: Default::default() });
            assert_eq!(adapter.count_prompt(&request), None, "{why}");
        }
    }
}
