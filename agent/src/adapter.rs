// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The engine-adapter abstraction (BYO-engine).
//!
//! Every supported engine implements [`EngineAdapter`]: it can *detect* the models the
//! engine currently serves (mapped to canonical ids for swarm advertisement) and —
//! later — *serve* an inbound request by proxying it to the engine. HTTP I/O is
//! injected via [`HttpClient`] so the pure detection/mapping logic is testable without a
//! live engine.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// An error from talking to, or interpreting, an engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdapterError {
    /// The HTTP transport failed (connection refused, timeout, non-2xx, …).
    Http(String),
    /// A response could not be parsed into the expected shape.
    Parse(String),
    /// The engine (or this adapter) doesn't offer the requested capability.
    Unsupported(String),
    /// Temporarily unable (e.g. a prompt scorer still loading its model); retry shortly.
    Busy(String),
    /// Nobody to route the request to: no provider of the model, or none meeting the buyer's
    /// floor. Shown as the message alone (review E1).
    Route(String),
    /// An error the serving provider reported (its own message, engine errors included).
    Provider(String),
    /// Reaching the provider failed (dial, relay, poll, timeout), not the engine.
    Network(String),
    /// The caller stopped the request (its client left).
    Cancelled(String),
    /// The provider was too busy to take the request (its serve pool full); try another.
    Overloaded(String),
    /// The provider isn't taking requests for this model now (paused, off by schedule, no longer
    /// shared, or its private group's gate refused): try another, and leave this one alone until it
    /// announces again. The text is its reason. Costs it nothing.
    Closed(String),
    /// A model an imported card pins couldn't be served by the card's providers, and no fallback
    /// was allowed (a private card never falls back; a public one only when the caller lets it).
    CardUnavailable(Box<CardUnavailable>),
}

/// Why a card's model wasn't served ([`AdapterError::CardUnavailable`]): the message for people,
/// and the details a client (the app) acts on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CardUnavailable {
    /// What happened, in a sentence or two.
    #[serde(skip)]
    pub message: String,
    pub model: String,
    /// The card is private: the request never leaves its swarm, so nothing else is offered.
    pub private: bool,
    /// `offline` (couldn't be reached), `overloaded` (it shed the request), `refused` (it answered
    /// with an error), `closed` (paused, or not at this hour), `not_sharing` (it said it doesn't share
    /// the model now; 18 Dec 2026) or `expired` (the card).
    pub reason: String,
    /// The card providers' short ids (the last characters of their peer ids).
    pub providers: Vec<String>,
    /// Other providers announcing the same exact version (public cards only).
    pub alternatives: usize,
    /// The fallback choice that applied: `ask`, `same-version` or `never`.
    pub fallback: String,
    /// The provider refused this node's swarm membership (no or a revoked credential, another swarm),
    /// rather than the request itself: what `auto` remembers (review 11 Nov). Not sent to clients.
    #[serde(skip)]
    pub membership_refused: bool,
}

impl fmt::Display for AdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AdapterError::Http(m) => write!(f, "engine http error: {m}"),
            AdapterError::Parse(m) => write!(f, "engine response parse error: {m}"),
            AdapterError::Unsupported(m) => write!(f, "engine capability unsupported: {m}"),
            AdapterError::Busy(m) => write!(f, "engine busy: {m}"),
            AdapterError::Route(m) => f.write_str(m),
            AdapterError::Provider(m) => write!(f, "provider: {m}"),
            AdapterError::Network(m) => write!(f, "network: {m}"),
            AdapterError::Cancelled(m) => write!(f, "cancelled: {m}"),
            AdapterError::Overloaded(m) => write!(f, "provider overloaded: {m}"),
            AdapterError::Closed(m) => write!(f, "provider closed: {m}"),
            AdapterError::CardUnavailable(c) => f.write_str(&c.message),
        }
    }
}

impl AdapterError {
    /// The message without the kind's prefix.
    pub fn message(&self) -> &str {
        match self {
            AdapterError::Http(m)
            | AdapterError::Parse(m)
            | AdapterError::Unsupported(m)
            | AdapterError::Busy(m)
            | AdapterError::Route(m)
            | AdapterError::Provider(m)
            | AdapterError::Network(m)
            | AdapterError::Cancelled(m)
            | AdapterError::Overloaded(m)
            | AdapterError::Closed(m) => m,
            AdapterError::CardUnavailable(c) => &c.message,
        }
    }
}

/// What a provider tells whoever asked when the engine that had the model doesn't answer at all
/// (nothing listens where it was: it was stopped) or the model is gone from what its engines list:
/// it isn't running there now (18 Dec 2026). An error the engine gave itself keeps its own meaning.
pub const NOT_RUNNING_THERE: &str = "that computer doesn't have this model running now";

impl AdapterError {
    /// The engine serving the model isn't there any more: nothing answers at its address, or the model
    /// is no longer in what this computer's engines list. Not an answer of the engine's own.
    pub fn engine_gone(&self) -> bool {
        matches!(self, AdapterError::Http(m) if m.starts_with(crate::http::NOT_LISTENING) || m.starts_with("no local engine serves"))
    }

    /// An engine's failure as the person who asked is told it: what it means for them, not the
    /// engine's own words. Those say which engine this computer runs, which it doesn't tell others
    /// (decision of 9 Dec 2026; a card holder was sent llama.cpp's raw JSON, Linux run 17 Dec 2026).
    /// The details go to this computer's own log.
    pub fn for_others(&self) -> &'static str {
        let m = self.message().to_ascii_lowercase();
        let has = |words: &[&str]| words.iter().any(|w| m.contains(w));
        if self.engine_gone() {
            NOT_RUNNING_THERE
        } else if has(&["tool choice", "tool_choice", "tool-call-parser"]) {
            "this computer isn't set up for tool calls: send the request without tools, or choose another model"
        } else if has(&["support tools", "take tool calls"]) {
            "this model can't take tool calls: choose another for a request with tools"
        } else if has(&["too long", "too many tokens", "longer than"]) || (m.contains("context") && has(&["length", "window", "size", "exceed"])) {
            "this is longer than the model can take on that computer: shorten it, or start a new chat"
        } else if has(&["out of memory", "insufficient memory", "more system memory", "outofmemory"]) {
            "that computer doesn't have enough free memory for this model now"
        } else if has(&["(404", "model not found"]) {
            "that computer doesn't have this model ready any more"
        } else if m.contains("client error (4") {
            "the model didn't accept this request"
        } else {
            "that computer couldn't finish the answer. Try again in a moment"
        }
    }
}

impl std::error::Error for AdapterError {}

/// A minimal, synchronous HTTP transport the adapters call. Injected so detection is
/// unit-testable against fixtures; the live `reqwest`-backed implementation lands with
/// the streaming completion proxy (which will add the async surface separately).
pub trait HttpClient {
    /// `GET {url}` → response body as a string.
    fn get(&self, url: &str) -> Result<String, AdapterError>;
    /// `GET {url}` → just the HTTP status, **including** error statuses (a 404 or 405 is an answer
    /// here, not an error). Used to fingerprint engines by which routes they have. The default
    /// can only tell success from failure; the live client returns the real status.
    fn get_status(&self, url: &str) -> Result<u16, AdapterError> {
        self.get(url).map(|_| 200)
    }
    /// `POST {url}` with a JSON `body` → response body as a string.
    fn post_json(&self, url: &str, body: &str) -> Result<String, AdapterError>;
    /// `POST {url}` with a JSON `body`, streaming the response as a **lazy** iterator of
    /// raw chunk lines (e.g. Ollama's newline-delimited JSON). The iterator owns its
    /// reader so it can be pulled as tokens arrive — the point of streaming, not a
    /// buffered `Vec`. The live impl wraps `reqwest` in a `BufReader::lines()`; tests
    /// hand back fixture lines.
    fn post_stream(
        &self,
        url: &str,
        body: &str,
    ) -> Result<Box<dyn Iterator<Item = Result<String, AdapterError>>>, AdapterError>;

    /// `DELETE {url}` with a JSON `body` → response body as a string. Only Ollama's model delete
    /// uses it; the default refuses, so a transport (or mock) that doesn't implement it can never
    /// delete anything.
    fn delete_json(&self, url: &str, body: &str) -> Result<String, AdapterError> {
        let _ = (url, body);
        Err(AdapterError::Unsupported("DELETE not supported by this transport".into()))
    }

    /// `GET {url}` → raw response bytes — for engines whose outputs are binary (ComfyUI
    /// images). Default errors so text-only mocks/transports are untouched; the live
    /// transport overrides it.
    fn get_bytes(&self, url: &str) -> Result<Vec<u8>, AdapterError> {
        let _ = url;
        Err(AdapterError::Http("binary GET not supported by this transport".into()))
    }

    /// `GET {url}` with extra request `headers` — e.g. an auth header for a hosted BYOK
    /// backend (Anthropic `x-api-key`, Gemini `x-goog-api-key`). The default drops the
    /// headers and calls [`get`](Self::get); the live transport overrides it so a key is
    /// actually sent. (Local engines need no auth, so existing adapters/mocks are untouched.)
    fn get_with_headers(
        &self,
        url: &str,
        _headers: &[(&str, &str)],
    ) -> Result<String, AdapterError> {
        self.get(url)
    }

    /// `POST {url}` (non-streaming JSON) with extra request `headers` — used by the hosted
    /// embeddings adapters (an `Authorization: Bearer` key). Default delegates to
    /// [`post_json`](Self::post_json); the live transport overrides it to send them.
    fn post_json_with_headers(
        &self,
        url: &str,
        body: &str,
        _headers: &[(&str, &str)],
    ) -> Result<String, AdapterError> {
        self.post_json(url, body)
    }

    /// `POST {url}` streaming with extra request `headers`. Default delegates to
    /// [`post_stream`](Self::post_stream); the live transport overrides it to send them.
    fn post_stream_with_headers(
        &self,
        url: &str,
        body: &str,
        _headers: &[(&str, &str)],
    ) -> Result<Box<dyn Iterator<Item = Result<String, AdapterError>>>, AdapterError> {
        self.post_stream(url, body)
    }
}

/// One chat message in an inference request. Serializable — it crosses the swarm as
/// part of a serve request (see [`crate::serve`]).
///
/// `content` tolerates an explicit JSON `null` on deserialize (OpenAI sends
/// `content: null` on an assistant turn that only made tool calls) → the empty string, so
/// a coding-agent request never 400s on a well-formed tool-call turn.
///
/// `tool_calls` / `tool_call_id` / `name` carry a multi-turn tool exchange across the wire:
/// an assistant turn that requested tools (`tool_calls`), and the `role:"tool"` result
/// messages that answer them (`tool_call_id` + `content`). All three are absent on an
/// ordinary user/assistant message and `skip_serializing_if`-elided, so a plain message
/// serialises exactly as before (older providers see an unchanged shape).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "de_string_or_null")]
    pub content: String,
    /// Assistant turn: the tool calls the model previously requested (OpenAI `tool_calls`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// `role:"tool"` message: which tool call this is the result of (OpenAI `tool_call_id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Optional author / tool name (OpenAI `name`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    /// A plain text message (no tool-call state) — the common case.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self { role: role.into(), content: content.into(), ..Default::default() }
    }
}

/// Deserialize an OpenAI message `content` into a plain string, accepting every shape a client
/// may send it as:
/// - a string (the common case),
/// - JSON `null` (an assistant tool-call turn) → `""`,
/// - an **array of content parts** (`[{ "type": "text", "text": "…" }, …]`) → the text parts
///   concatenated. This is valid OpenAI spec — modern clients (e.g. Pi) send even plain text this
///   way — and the gateway would otherwise 400 with "invalid type: sequence, expected a string".
///   Non-text parts (image_url, etc.) are dropped: the downstream text engines can't consume them.
///
/// `#[serde(default)]` alone only covers an *absent* key; this also maps present null/array values.
fn de_string_or_null<'de, D>(de: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(flatten_content(&serde_json::Value::deserialize(de)?))
}

/// Flatten an OpenAI `content` value (string | null | content-parts array) to a plain string.
fn flatten_content(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                // A content part is `{ "type": "text", "text": "…" }`; keep its text. Some clients
                // send bare strings in the array — keep those too. Anything else (image_url, …) drops.
                p.get("text").and_then(|t| t.as_str()).or_else(|| p.as_str())
            })
            .collect::<Vec<_>>()
            .join(""),
        // null (and any other unexpected shape) → empty.
        _ => String::new(),
    }
}

/// One OpenAI tool call the model requested (`type: "function"`). `arguments` is the raw
/// JSON *string* the model emitted (the OpenAI wire shape) — passed through verbatim so we
/// never reshape or lose what the model produced. Terminal, structured data: it rides the
/// [`ServeOutcome`] return value, not the text `on_delta` stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "tool_call_type_function")]
    pub kind: String,
    pub function: ToolCallFunction,
}

/// The `function` payload of a [`ToolCall`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    /// JSON-encoded argument object, kept as a string (OpenAI convention).
    #[serde(default)]
    pub arguments: String,
}

fn tool_call_type_function() -> String {
    "function".to_string()
}

/// A flag a serve's caller sets to stop it early (see [`InferenceRequest::stop`]). Clones share it.
#[derive(Debug, Clone, Default)]
pub struct StopSignal(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl StopSignal {
    pub fn set(&self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn is_set(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Requests compare by content: a stop flag is control state, not part of the request.
impl PartialEq for StopSignal {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// A request to serve a streaming chat completion from an engine.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InferenceRequest {
    /// The engine's handle for the model (e.g. Ollama's `"qwen2.5:7b"`) — i.e.
    /// [`DetectedModel::engine_ref`].
    pub model_ref: String,
    pub messages: Vec<ChatMessage>,
    /// Cap on generated tokens, if any.
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
    /// OpenAI `tools` specs, forwarded opaquely to the engine (empty ⇒ no tools). Carried
    /// as raw JSON so the adapter hands the engine exactly what the client sent.
    pub tools: Vec<Value>,
    /// Deterministic thinking-mode control for reasoning models: `Some(false)` disables the
    /// chain-of-thought, `Some(true)` forces it, `None` uses the engine's default. Adapters
    /// that support it map it to their native switch (Ollama's top-level `think`); adapters
    /// with no thinking control ignore it.
    pub think: Option<bool>,
    /// Fixed RNG seed for a **deterministic serve** (temp=0 + this seed), or `None` for the
    /// engine's default sampling. Set by [`crate::serve::handle_serve_request_parsed`] from the
    /// request's `deterministic` params so the same `(model, quant, prompt, seed)` reproduces the
    /// same output — the precondition that makes a fingerprint / redundant-exec check meaningful
    /// (PROOF_OF_INFERENCE §12 Phase 1). Adapters that support it map it to their native seed
    /// (Ollama `options.seed`, OpenAI-family `seed`); adapters with no seed control ignore it.
    pub seed: Option<u64>,
    /// Set by the caller to stop the serve early: the adapter stops reading the engine's stream
    /// (dropping it, so the engine stops generating) and returns what was sent so far.
    pub stop: StopSignal,
}

/// Raw counters/timings the engine itself reports for one request — Ollama's
/// `total_duration` / `load_duration` / `prompt_eval_*` / `eval_*`. All durations are
/// nanoseconds; 0 where the engine reports nothing. This is the **provider-local ground
/// truth**: the pipeline cannot change these numbers, only add transport overhead on top.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineMetrics {
    /// Whole-request time on the engine (load + prefill + generation + its own overhead).
    pub total_duration_ns: u64,
    /// Time to load the model into memory/VRAM (large on a cold start, ~0 when warm).
    pub load_duration_ns: u64,
    /// Prompt (input) tokens.
    pub prompt_eval_count: u64,
    /// Prefill time — evaluating the prompt before the first output token.
    pub prompt_eval_duration_ns: u64,
    /// Generated (output) tokens.
    pub eval_count: u64,
    /// Generation time for the output tokens (the basis for native gen-TPS).
    pub eval_duration_ns: u64,
}

/// The result of a served stream, after the last token.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServeOutcome {
    /// Completion tokens generated — the engine's own count where it reports one (Ollama
    /// `eval_count`), else the number of non-empty content chunks emitted. Feeds the
    /// co-signed receipt's token count.
    pub tokens: u64,
    /// Whether the engine signalled a clean end-of-stream (vs the stream just ending).
    pub done: bool,
    /// The engine's own per-request metrics (Ollama `eval_*`/`prompt_eval_*`/`load_*`).
    pub engine: EngineMetrics,
    /// Tool calls the model requested this turn (OpenAI `tool_calls`), empty when none.
    /// Terminal structured data — carried on the return value, not via `on_delta` (which is
    /// text-only). The provider relays these back as a [`ServeChunk::ToolCalls`] frame.
    pub tool_calls: Vec<ToolCall>,
    /// The engine ended the reply because it reached its token limit (`max_tokens`, or the room
    /// left in its context), not because the model finished: the answer is cut short. Only as the
    /// engine itself reports it (OpenAI `finish_reason: "length"`, Ollama `done_reason: "length"`,
    /// …); `false` where the engine doesn't say.
    pub hit_token_limit: bool,
}

/// A model an engine currently serves, ready to advertise to the swarm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedModel {
    /// How the *engine* names this model (e.g. Ollama's `"qwen2.5:7b"`) — the handle the
    /// adapter uses to address it when serving. Distinct from the canonical id.
    pub engine_ref: String,
    /// The protocol canonical id `family/params/quant/template_hash`, or `""` when it
    /// can't be determined (e.g. the engine exposes no chat template). An empty id is
    /// advertised as a legacy/uncanonicalised provider — the router still keeps it.
    pub canonical_id: String,
    /// Best-effort family / params / quant as reported by the engine (pre-canonicalisation),
    /// kept for observability and capability records.
    pub family: String,
    pub params: String,
    pub quant: String,
    /// On-disk size in bytes, if the engine reports it (0 otherwise).
    pub size_bytes: u64,
    /// sha256 of the **weights file** the engine serves, as `sha256:<hex>` (Ollama's content-addressed
    /// model blob; the GGUF a llama.cpp server loaded, hashed locally), else `""`. Log-prob references
    /// are matched to it (the check tells weights files apart, not quantisation labels), and it is
    /// disclosed on the signed `.openhydra` card's `weight_hash` (UNIFIED_TRUST_STACK 2c). On its own
    /// it is only **disclosed**: it raises nothing until a log-prob round against that file passes.
    pub weight_digest: String,
    /// What the engine itself reports about the model's tool-calling support (11 Dec 2026): read at
    /// detection from the engine's own model details, never by sending a request, never from the
    /// name. See [`ToolEvidence`].
    pub tool_calling: ToolEvidence,
    /// What the engine itself says of the model being a **decision model only** ([`decision_only`]):
    /// it answers yes/no, picks a label or gives a score, and doesn't chat. Such a model is never
    /// shared or offered for chat (decision models, 18 Dec 2026). Never guessed from a name.
    pub decision: DecisionReport,
}

impl DetectedModel {
    /// The engine was read and says this is a decision model only.
    pub fn decision_only(&self) -> bool {
        self.decision.only == Some(true)
    }
}

/// What detection learnt of a model being a decision model only (18 Dec 2026).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DecisionReport {
    /// `Some(true)`: the engine was read and says it only decides. `Some(false)`: it was read and
    /// doesn't say so (an older engine that reports nothing counts as read). `None`: the engine's
    /// description of the model wasn't read this time (a failed or timed-out request), so what was
    /// known before stands (the provider keeps it, [`crate::provider`] `note_decision_only`).
    pub only: Option<bool>,
    /// What the engine's own list identifies the model's files by now (Ollama's manifest `digest`
    /// in `/api/tags`), `""` where it says nothing: a model replaced under the same name while its
    /// description can't be read is kept from sharing until it is.
    pub listed_as: String,
}

impl DecisionReport {
    /// Read: the engine said `only`.
    pub fn read(only: bool) -> Self {
        Self { only: Some(only), listed_as: String::new() }
    }
}

/// The one answer to "is it a decision model only?" (18 Dec 2026), from what the engine itself
/// reports about one model: Ollama's `/api/show` `capabilities` (`"decision"` / `"completion"`),
/// `llama-server`'s `/v1/models` `architecture.output_modalities` (`"decisions"` / `"text"`), or LM
/// Studio's model `type` (`"decision"` / `"llm"`). True only when the engine says it does decisions
/// **and** says nothing of chat or text: a model that does both (llama.cpp's `["text",
/// "decisions"]`) is an ordinary chat model, and an engine that says nothing (an older Ollama,
/// vLLM, SGLang, a failed or unread reply) changes nothing.
pub fn decision_only<S: AsRef<str>>(reported: &[S]) -> bool {
    let has = |words: &[&str]| reported.iter().any(|r| words.iter().any(|w| r.as_ref().eq_ignore_ascii_case(w)));
    has(&["decision", "decisions"]) && !has(&["completion", "text", "llm", "chat"])
}

/// What an engine reports about a model's tool-calling support (cards contract, 11 Dec 2026 §2).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolEvidence {
    /// The engine answered but says nothing reliable about it.
    NotReported,
    /// The engine reports that the model supports tool-calling.
    Supported,
    /// The engine reports that it doesn't.
    NotSupported,
    /// Couldn't ask (the engine's model details didn't answer), or a value from a newer build.
    #[default]
    #[serde(other)]
    Unknown,
}

impl ToolEvidence {
    /// What a card states for it: only the engine's own yes; anything else is not stated. ("Not
    /// supported" stays on this computer: only some engines say it, so on a card it would tell which
    /// engine the maker runs, review finding 2, 11 Dec 2026.)
    pub fn card_statement(self) -> Option<openhydra_network::card::ToolCalling> {
        match self {
            ToolEvidence::Supported => Some(openhydra_network::card::ToolCalling::Supported),
            ToolEvidence::NotSupported | ToolEvidence::NotReported | ToolEvidence::Unknown => None,
        }
    }

    pub fn is_unknown(&self) -> bool {
        *self == ToolEvidence::Unknown
    }
}

/// Does `s` end in a `.gguf` extension, case-insensitively? Byte-based so it never panics on a
/// non-char boundary — the last 5 bytes of a `.gguf` suffix are ASCII, so slicing at `len-5` is safe.
fn ends_with_gguf(s: &str) -> bool {
    s.len() >= 5 && s.as_bytes()[s.len() - 5..].eq_ignore_ascii_case(b".gguf")
}

/// Normalise an engine handle into a clean, path-free id to advertise (and to key the share policy
/// on). `llama-server` reports the model id as whatever it was launched with — frequently the
/// absolute `-m` path (`/home/alice/models/Qwen3.5-9B-Q4_K_M.gguf`), which would leak the operator's
/// home dir + OS username onto the network and read as an unreadable name. Reduce a genuine
/// filesystem path (a `.gguf` file, or an absolute / home / drive path) to its GGUF basename without
/// the extension; a namespaced logical id (an Ollama tag `llama3.2:1b`, an HF `Qwen/Qwen2.5-7B`) has
/// no such marker and passes through untouched. Idempotent: a clean id normalises to itself.
pub fn normalize_engine_ref(id: &str) -> String {
    let bytes = id.as_bytes();
    let is_windows_drive =
        bytes.get(1) == Some(&b':') && matches!(bytes.get(2), Some(b'/') | Some(b'\\'));
    let looks_like_path =
        ends_with_gguf(id) || id.starts_with('/') || id.starts_with('~') || is_windows_drive;
    if !looks_like_path {
        return id.to_string();
    }
    let base = id.rsplit(['/', '\\']).next().unwrap_or(id);
    if ends_with_gguf(base) {
        base[..base.len() - 5].to_string()
    } else {
        base.to_string()
    }
}

/// A wrapper around one local inference engine.
pub trait EngineAdapter {
    /// Short engine name, e.g. `"ollama"`.
    fn engine_name(&self) -> &'static str;

    /// Detect the models the engine currently serves, mapped to canonical ids for
    /// advertisement. Returns an empty list if the engine serves nothing.
    fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError>;

    /// Proxy a streaming chat completion to the engine, invoking `on_delta` with each
    /// text fragment as it arrives, and returning the [`ServeOutcome`] when the stream
    /// ends. `on_delta` is `&mut dyn` (not generic) so the trait stays object-safe — the
    /// gateway holds adapters behind `dyn EngineAdapter`. The caller forwards each delta
    /// to its SSE response and uses `ServeOutcome.tokens` for the receipt.
    fn serve_stream(
        &self,
        request: &InferenceRequest,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<ServeOutcome, AdapterError>;

    /// Teacher-forced prompt scoring (Track A2-Logprob): the engine's log-prob of each
    /// `token_ids[i + 1]` given `token_ids[..=i]`, so one fewer value than ids. Only engines that
    /// expose prompt log-probs can answer (vLLM, SGLang, patched mistral.rs); the default refuses.
    fn score_prompt(&self, model_ref: &str, token_ids: &[u32]) -> Result<Vec<f32>, AdapterError> {
        let _ = (model_ref, token_ids);
        Err(AdapterError::Unsupported(format!("{} does not expose prompt log-probs", self.engine_name())))
    }

    /// The local file holding `model_ref`'s weights (a GGUF), when the engine reveals it and it is
    /// readable here — what a side-scorer scores for an engine that can't score itself. `None` by
    /// default.
    fn weights_path(&self, model_ref: &str) -> Option<std::path::PathBuf> {
        let _ = model_ref;
        None
    }

    /// The engine (its detection label, as [`EngineAdapter::engine_name`]) that serves `model_ref`:
    /// this adapter's own; a composite one says which of its engines (live run 10 Dec, defect 2: a
    /// found source is the serving engine's).
    fn serving_engine(&self, model_ref: &str) -> Option<&'static str> {
        let _ = model_ref;
        Some(self.engine_name())
    }

    /// Whether the engine runs one request at a time (an in-process engine with no batching). The
    /// provider then refuses a serve at once while one is running, so its consumer fails over instead
    /// of queueing, and answers challenges from their own workers. `false` by default: external
    /// engines queue and batch on their own.
    fn one_request_at_a_time(&self) -> bool {
        false
    }

    /// What the engine says about memory, for the desktop's Engines screen only (18 Dec 2026): at most
    /// one cheap, bounded request (none where detection already read it). `None`: not reported (an
    /// engine that says nothing, a failed request, an older engine, an unreadable answer). Never asked
    /// by the provider; nothing of it leaves this computer. See [`crate::engine_memory`].
    fn memory_report(&self) -> Option<crate::engine_memory::EngineMemory> {
        None
    }
}

/// The result of an embeddings request: one vector per input, in input order, plus the
/// backend's prompt-token count (0 if it reports none).
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingResponse {
    pub vectors: Vec<Vec<f32>>,
    pub prompt_tokens: u64,
}

/// A backend that produces embedding vectors (non-streaming — distinct from the chat
/// [`EngineAdapter`]). Implemented by the BYOK embeddings adapters.
pub trait EmbeddingAdapter {
    /// Embed each of `inputs` with `model`, returning one vector per input (in order).
    fn embed(&self, model: &str, inputs: &[String]) -> Result<EmbeddingResponse, AdapterError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 18 Dec 2026 (E1 on Linux and Windows): an engine that was stopped answers nothing at its
    /// address. Through the real transport, each kind of engine's serve then fails as "gone", which
    /// whoever asked is told as "not running there now"; an engine that answers with an error of its
    /// own is not "gone".
    #[test]
    fn a_stopped_engine_is_gone_and_an_engine_that_answers_an_error_is_not() {
        use std::io::{Read, Write};
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let url = format!("http://127.0.0.1:{closed}");
        let req = InferenceRequest { model_ref: "m".into(), messages: vec![ChatMessage { role: "user".into(), content: "hi".into(), ..Default::default() }], max_tokens: Some(4), temperature: None, tools: Vec::new(), think: None, seed: None, stop: Default::default() };
        let serve = |a: &dyn EngineAdapter| a.serve_stream(&req, &mut |_| {}).unwrap_err();
        for e in [serve(&crate::live_llamacpp(&url).unwrap()), serve(&crate::live_ollama(&url).unwrap()), serve(&crate::live_openai(&url, "lm-studio").unwrap())] {
            assert!(e.engine_gone(), "{e}");
            assert_eq!(e.for_others(), NOT_RUNNING_THERE);
        }
        // An engine that is there, and answers with an error of its own.
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for c in l.incoming().take(3) {
                let Ok(mut c) = c else { continue };
                let mut b = [0u8; 8192];
                let _ = c.read(&mut b);
                let body = r#"{"error":{"message":"server is shutting down"}}"#;
                let _ = c.write_all(format!("HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes());
            }
        });
        let e = serve(&crate::live_llamacpp(&format!("http://127.0.0.1:{port}")).unwrap());
        assert!(!e.engine_gone(), "{e}");
        assert_ne!(e.for_others(), NOT_RUNNING_THERE);
    }

    /// Linux run 17 Dec 2026: the raw error named the engine.
    #[test]
    fn others_are_told_what_a_failure_means_never_which_engine_failed() {
        let of = |m: &str| AdapterError::Http(m.into()).for_others();
        for (raw, says) in [
            (r#"openai: {"code":503,"message":"server is shutting down","type":"unavailable_error"}"#, "couldn't finish the answer"),
            ("ollama: model requires more system memory (9.1 GiB) than is available (4.2 GiB)", "enough free memory"),
            (r#"openai: {"message":"the request exceeds the available context size (4096 tokens)"}"#, "shorten it"),
            ("HTTP status client error (400 Bad Request): prompt is too long", "shorten it"),
            ("HTTP status client error (400 Bad Request): \"auto\" tool choice requires --enable-auto-tool-choice (vLLM needs it)", "isn't set up for tool calls"),
            ("HTTP status client error (400 Bad Request): registry.ollama.ai/library/x does not support tools", "can't take tool calls"),
            ("HTTP status client error (404 Not Found) for url (http://127.0.0.1:1234/v1/chat/completions)", "ready any more"),
            ("no local engine serves model 'm' (auto mode)", "running now"),
            ("nothing answers at that address: error sending request", "running now"),
            ("error sending request", "couldn't finish the answer"),
            ("HTTP status client error (400 Bad Request): role", "didn't accept this request"),
        ] {
            let told = of(raw);
            assert!(told.contains(says), "{raw}: {told}");
            for name in ["ollama", "llama", "vllm", "lm studio", "openai", "sglang", "127.0.0.1", "http"] {
                assert!(!told.to_lowercase().contains(name), "{told}");
            }
        }
    }

    #[test]
    fn content_tolerates_explicit_null() {
        // OpenAI sends `content: null` on an assistant turn that only made tool calls — that
        // must deserialize (→ "") rather than 400 the request.
        let m: ChatMessage = serde_json::from_str(r#"{"role":"assistant","content":null}"#).unwrap();
        assert_eq!(m.content, "");
        // An absent `content` key also defaults to empty.
        let m: ChatMessage = serde_json::from_str(r#"{"role":"user"}"#).unwrap();
        assert_eq!(m.content, "");
        // A normal string is preserved unchanged.
        let m: ChatMessage = serde_json::from_str(r#"{"role":"user","content":"hi"}"#).unwrap();
        assert_eq!(m.content, "hi");
    }

    #[test]
    fn content_accepts_openai_content_parts_array() {
        // Modern OpenAI clients (e.g. Pi) send even plain text as a content-parts array. The
        // gateway must flatten the text parts instead of 400ing "invalid type: sequence".
        let m: ChatMessage = serde_json::from_str(
            r#"{"role":"user","content":[{"type":"text","text":"hello "},{"type":"text","text":"world"}]}"#,
        )
        .unwrap();
        assert_eq!(m.content, "hello world");
        // Non-text parts (image_url, …) are dropped; text is kept.
        let m: ChatMessage = serde_json::from_str(
            r#"{"role":"user","content":[{"type":"text","text":"describe"},{"type":"image_url","image_url":{"url":"data:…"}}]}"#,
        )
        .unwrap();
        assert_eq!(m.content, "describe");
        // An empty parts array → empty string (not an error).
        let m: ChatMessage = serde_json::from_str(r#"{"role":"user","content":[]}"#).unwrap();
        assert_eq!(m.content, "");
    }

    #[test]
    fn plain_message_serialises_without_tool_fields() {
        // A plain user message must serialise exactly as before — no null tool_* keys — so
        // older providers see an unchanged shape.
        let v: Value = serde_json::to_value(ChatMessage::new("user", "hi")).unwrap();
        assert_eq!(v, serde_json::json!({ "role": "user", "content": "hi" }));
    }

    #[test]
    fn multi_turn_tool_message_round_trips() {
        // An assistant tool-call turn + a role:"tool" result must round-trip across the wire.
        let assistant = ChatMessage {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: Some(vec![ToolCall {
                id: "call_1".into(),
                kind: "function".into(),
                function: ToolCallFunction { name: "get_weather".into(), arguments: r#"{"city":"SF"}"#.into() },
            }]),
            ..Default::default()
        };
        let tool = ChatMessage {
            role: "tool".into(),
            content: "72F".into(),
            tool_call_id: Some("call_1".into()),
            name: Some("get_weather".into()),
            ..Default::default()
        };
        for m in [assistant, tool] {
            let back: ChatMessage = serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
            assert_eq!(back, m);
        }
    }

    #[test]
    fn tool_call_uses_the_openai_wire_shape() {
        let tc = ToolCall {
            id: "call_1".into(),
            kind: "function".into(),
            function: ToolCallFunction {
                name: "get_weather".into(),
                arguments: r#"{"city":"SF"}"#.into(),
            },
        };
        let v: Value = serde_json::from_str(&serde_json::to_string(&tc).unwrap()).unwrap();
        assert_eq!(v["type"], "function"); // `kind` serializes back out as `type`
        assert_eq!(v["function"]["name"], "get_weather");
        // `arguments` stays a JSON *string*, not a parsed object (the OpenAI convention).
        assert!(v["function"]["arguments"].is_string());

        // A provider may omit `type` and `arguments`; both default sanely on the way in.
        let back: ToolCall = serde_json::from_str(r#"{"id":"c","function":{"name":"f"}}"#).unwrap();
        assert_eq!(back.kind, "function");
        assert_eq!(back.function.arguments, "");
    }

    /// The one rule for "decision only" (18 Dec 2026), on each engine's own words: decisions and
    /// nothing of chat or text. Both kinds stay chat models; nothing said changes nothing.
    #[test]
    fn decision_only_is_decisions_and_no_chat_in_the_engines_own_words() {
        // Ollama `capabilities`.
        assert!(decision_only(&["decision"]));
        assert!(decision_only(&["decision", "vision"]));
        assert!(!decision_only(&["completion", "tools", "thinking"]));
        assert!(!decision_only(&["completion", "decision"]));
        assert!(!decision_only(&["embedding"]));
        // llama.cpp `output_modalities`.
        assert!(decision_only(&["decisions"]));
        assert!(!decision_only(&["text", "decisions"]));
        assert!(!decision_only(&["text"]));
        assert!(!decision_only(&["audio"]));
        // LM Studio `type`.
        assert!(decision_only(&["decision"]));
        assert!(!decision_only(&["llm"]));
        assert!(!decision_only(&["embedding"]));
        // Nothing said.
        assert!(!decision_only::<&str>(&[]));
        assert!(!decision_only(&[""]));
    }
}
