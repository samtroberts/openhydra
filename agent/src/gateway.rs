// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The consumer front door: an OpenAI-compatible HTTP/SSE gateway over [`ConsumerNode`].
//!
//! `POST /v1/chat/completions` discovers a provider for the requested model and relays the
//! completion to the client — as Server-Sent Events when `stream: true`, or as a single
//! `chat.completion` JSON object otherwise (the OpenAI default). `GET /health` is a
//! liveness probe.
//!
//! [`ConsumerNode::complete`] is synchronous and blocks on libp2p (`blocking_send`), so the
//! handler runs it on a **plain OS thread** (outside any tokio context, where
//! `blocking_send` is valid) and pipes the deltas back through a bounded channel (a client that reads
//! slowly holds the worker back rather than the gateway buffering whatever the provider sends).

use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::status::{EconomyStats, EconomyView};

use axum::body::Body;
use axum::extract::{ConnectInfo, Request};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{extract::State, Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use openhydra_network::handle::NetworkHandle;

/// The OpenAI Responses API (`POST /v1/responses`), for Codex.
#[path = "gateway_responses.rs"]
mod responses;

/// The OpenAI image and speech routes (`POST /v1/images/generations`, `POST /v1/audio/speech`).
#[path = "gateway_media.rs"]
mod media_routes;

/// Global backstop on concurrent generation workers (G3b), independent of the per-identity
/// rate-limiter and always on. Each chat completion spawns a blocking OS thread that ties up
/// a generation for seconds; without a ceiling a flood spread across many identities (each
/// under its own `max_inflight`) could still exhaust threads/fds. A permit is held for the
/// worker's lifetime; when none is free the gateway sheds with `503` rather than pile up
/// threads. Set high so it only ever trips under genuine overload.
const MAX_CONCURRENT_GENERATIONS: usize = 512;

/// SSE keep-alive comment interval — keeps a streaming connection warm through any stall so a
/// client read-timeout can't trip during a cold-model load / prefill / slow provider.
const KEEPALIVE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(15);
/// How often the Anthropic streamer emits a native `ping` while awaiting the first frame (during
/// discovery + prefill), so a client's first-byte timeout survives a slow start without us
/// fabricating a message envelope.
const PING_INTERVAL: std::time::Duration = std::time::Duration::from_secs(10);
/// How long a model lingers in the browse catalog (`/v1/models`, `/models`) after it was last seen
/// live — smooths transient discovery churn. Matches the desktop W2 sticky-TTL.
const MODEL_STICKY_TTL: std::time::Duration = std::time::Duration::from_secs(300);

use crate::adapter::{ChatMessage, EmbeddingAdapter, EngineAdapter, InferenceRequest, ToolCall, ToolCallFunction};
use crate::aup::{AupDecision, AupPolicy};
use crate::byok::{ByokConfig, ByokProvider, EmbeddingConfig};
use crate::consumer::ConsumerNode;
use crate::metrics::Metrics;
use crate::ratelimit::{RateLimitConfig, RateLimiter};
use crate::serve::ServeMetrics;
use crate::slash::{self, SessionModels, SlashCommand};
use openhydra_protocol::store::Store;
use crate::serve::ServeSummary;

#[derive(Clone)]
struct AppState {
    node: Arc<ConsumerNode>,
    /// When set, `/v1/*` requires `Authorization: Bearer <key>`. `None` ⇒ open (the
    /// loopback default).
    api_key: Option<Arc<String>>,
    /// Gateway-side Prometheus metrics (#33), scraped at `/metrics`.
    metrics: Arc<Metrics>,
    /// Acceptable-use policy floor applied to inbound completion requests (default permissive).
    aup: Arc<AupPolicy>,
    /// Ingress DoS rate-limiter (per-identity concurrency + token bucket; default off).
    rate_limiter: Arc<RateLimiter>,
    /// Global backstop on concurrent generation workers ([`MAX_CONCURRENT_GENERATIONS`], G3b);
    /// always on, independent of `rate_limiter`.
    gen_limiter: Arc<Semaphore>,
    /// Honor `X-Forwarded-For` for per-IP keying (only behind a trusted reverse proxy — the
    /// header is client-spoofable). Default `false`: key off the unspoofable socket address.
    trusted_proxy: bool,
    /// BYOK passthrough routing (#34): mapped models call a hosted backend directly instead
    /// of the swarm. Empty by default.
    byok: Arc<ByokConfig>,
    /// BYOK embeddings routing (#34): `/v1/embeddings` for configured models. Empty by default.
    embeddings: Arc<EmbeddingConfig>,
    /// Per-session sticky model selection set via the `/model <id>` slash-command (keyed by the
    /// caller's API-key identity; in-memory, TTL'd, never persisted).
    sessions: Arc<SessionModels>,
    /// What `openhydra/auto` last chose for each session, and where it ran (`` `model` on your
    /// machine ``), for `/model` to tell a coding tool's user (who only sees "OpenHydra Auto").
    /// Same keying and lifetime as `sessions`.
    last_auto: Arc<SessionModels>,
    /// Sticky browse-list cache smoothing catalog churn for `/v1/models` + `/models` (routing is
    /// unaffected — it uses the live set).
    model_cache: Arc<ModelStickyCache>,
}

/// The OpenAI chat-completions request fields we honour (others ignored).
#[derive(Debug, Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: String,
    #[serde(default)]
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<u32>,
    /// OpenAI's current name for the cap (`max_tokens` is deprecated there); see
    /// [`ChatRequest::effective_max_tokens`].
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f64>,
    /// OpenAI `tools` — function specs the model may call. Forwarded opaquely to the engine;
    /// any resulting `tool_calls` come back on the assistant turn. Empty ⇒ a plain completion.
    /// (`tool_choice` is accepted but not yet forwarded — see A2b.)
    #[serde(default)]
    tools: Vec<Value>,
    /// OpenAI default is `false` → a single JSON object; `true` → an SSE stream.
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    /// Ollama-native thinking switch: `false` makes a reasoning model answer directly (no
    /// chain-of-thought), `true` forces thinking on. Highest-precedence thinking control.
    #[serde(default)]
    think: Option<bool>,
    /// vLLM / llama.cpp convention for the same control (`{"enable_thinking": false}`).
    /// Consulted only when top-level `think` is absent.
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// OpenHydra's own options (OpenAI SDKs send them with `extra_body`).
    #[serde(default)]
    openhydra: Option<OpenHydraOptions>,
}

/// OpenHydra's own request options (`"openhydra": { … }` in a chat completion request).
#[derive(Debug, Default, Deserialize)]
struct OpenHydraOptions {
    /// What to do when a public card's provider can't serve: `ask`, `same-version` or `never`
    /// (the [`FALLBACK_HEADER`] header says the same and wins).
    #[serde(default)]
    fallback: Option<String>,
    /// Providers (libp2p peer ids) not to use for this request: the app's "try again on another
    /// computer". At most [`MAX_AVOID`], each a peer id ([`parse_avoid`]).
    #[serde(default)]
    avoid: Vec<String>,
    /// This computer only: the same as [`HERE_HEADER`] (the app's own chat sends this).
    #[serde(default)]
    here: bool,
}

/// The most providers one request may ask not to use.
pub const MAX_AVOID: usize = 8;

/// The request's `openhydra.avoid` list as a set, or `None` when it is too long or names something
/// that isn't a peer id.
pub fn parse_avoid(list: &[String]) -> Option<std::collections::HashSet<String>> {
    if list.len() > MAX_AVOID {
        return None;
    }
    list.iter()
        .map(|p| {
            let p = p.trim();
            openhydra_network::handle::ed25519_pubkey_of_peer(p).ok().map(|_| p.to_string())
        })
        .collect()
}

/// The subset of OpenAI-compat `chat_template_kwargs` we read — the thinking toggle that
/// vLLM / llama.cpp-server accept. Other keys are ignored.
#[derive(Debug, Deserialize)]
struct ChatTemplateKwargs {
    #[serde(default)]
    enable_thinking: Option<bool>,
}

impl ChatRequest {
    /// Resolve the caller's thinking preference to one internal flag. Ollama-native `think`
    /// wins; otherwise `chat_template_kwargs.enable_thinking`; `None` ⇒ leave the engine's
    /// default. Threaded to the provider and mapped to each engine's native switch.
    /// The completion-token cap: `max_completion_tokens` or `max_tokens`, the smaller if both are
    /// set. It bounds both the generation and the tokens the receipt bills.
    fn effective_max_tokens(&self) -> Option<u32> {
        match (self.max_tokens, self.max_completion_tokens) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    fn effective_think(&self) -> Option<bool> {
        self.think
            .or_else(|| self.chat_template_kwargs.as_ref().and_then(|k| k.enable_thinking))
    }
}

#[derive(Debug, Default, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// What the worker thread sends back as the completion progresses.
/// Events buffered between a generation worker and the response that sends them. Bounded: the
/// worker blocks (and stops reading from the provider) while the client is behind.
const STREAM_BACKLOG: usize = 256;
type EventRx = tokio::sync::mpsc::Receiver<GatewayEvent>;

enum GatewayEvent {
    Delta(String),
    Done(Box<ServeSummary>),
    /// The error's text, its HTTP status and OpenAI error `type` ([`error_class`]), and details a
    /// client can act on ([`error_details`]; a card's provider that couldn't serve).
    Error(String, ErrorClass, Option<Value>),
    /// `openhydra/auto`'s choice failed before answering and its next choice, this model, is being
    /// tried: what the reply reports as its model from here on. Sent before any text.
    Rerouted(String),
    /// Fix round 12 (P7-1): the answer is paid from a payment channel, under this receipt number
    /// ([`crate::consumer::paid_answer_now`]). Sent before its first text. A streamed chat says it as
    /// an SSE comment ([`PAID_ANSWER_COMMENT`]), which clients ignore; the app reads it, so that an
    /// answer its person stops still shows what it was charged, from its receipt.
    PaidAnswer([u8; 16]),
}

/// The SSE comment a streamed chat completion paid from a payment channel carries before its first
/// text (fix round 12, P7-1): `: openhydra-paid-answer <receipt number, 32 hex>`.
pub const PAID_ANSWER_COMMENT: &str = "openhydra-paid-answer";

/// An error's HTTP status and OpenAI error `type`.
type ErrorClass = (StatusCode, &'static str);

/// A payment refusal's class, on every API surface: 402 with error `type` `payment_required`.
const PAYMENT_REQUIRED: ErrorClass = (StatusCode::PAYMENT_REQUIRED, "payment_required");

/// The Anthropic error `type` an error is answered with: Anthropic's generic `api_error`, but the
/// class's own type for an error a client acts on (a card's provider, with details) and a payment
/// refusal.
fn anthropic_type(etype: &'static str, details: &Option<Value>) -> &'static str {
    if details.is_some() || etype == PAYMENT_REQUIRED.1 { etype } else { "api_error" }
}

/// The most completion text a non-streaming response is assembled from (round 8 G8-3); past it the
/// request fails rather than the gateway holding whatever an upstream sends. Room for a media
/// result's data URL (round 9 B9-1).
const MAX_BUFFERED_COMPLETION_BYTES: usize = 128 * 1024 * 1024;

fn too_large_to_buffer() -> (String, ErrorClass, Option<Value>) {
    ("the completion is too large to return in one response; use streaming".into(), (StatusCode::BAD_GATEWAY, "upstream_error"), None)
}

/// The details of an error a client can act on: for a card's model its providers couldn't serve,
/// the reason, the providers, how many others serve the same version, and the fallback choice that
/// applied (the app asks the user from these).
fn error_details(e: &crate::adapter::AdapterError) -> Option<Value> {
    match e {
        crate::adapter::AdapterError::CardUnavailable(c) => serde_json::to_value(c.as_ref()).ok(),
        _ => None,
    }
}

/// The request header that says what to do when a public card's provider can't serve:
/// `ask`, `same-version` or `never` (see [`crate::cards::CardFallback`]).
pub const FALLBACK_HEADER: &str = "x-openhydra-fallback";

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

fn next_id() -> String {
    format!("chatcmpl-{}", REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed))
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn unix_now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

// ── OpenAI error mapping ─────────────────────────────────────────────────────

/// Map a `ConsumerNode::complete` error string to an HTTP status + OpenAI error `type`.
/// The error originates as a `String` (the engine/transport surface is stringly-typed),
/// so we classify by substring — coarse but stable, and far better than a blanket 500.
fn classify_error(msg: &str) -> (StatusCode, &'static str) {
    let m = msg.to_ascii_lowercase();
    if m.contains("no provider") {
        // Nobody currently serves this model on the swarm.
        (StatusCode::SERVICE_UNAVAILABLE, "no_provider")
    } else if m.contains("timed out") || m.contains("timeout") {
        (StatusCode::GATEWAY_TIMEOUT, "upstream_timeout")
    } else {
        // Engine/transport failure relayed from the provider.
        (StatusCode::BAD_GATEWAY, "upstream_error")
    }
}

/// The HTTP status and OpenAI error `type` of a completion error, by its kind (review round 4 G4-8):
/// a provider's own error is always an upstream error, whatever its text says (it can't pass for a
/// routing refusal or a timeout). Only our own routing and network messages are read, and errors of
/// the older kinds fall back to [`classify_error`].
pub(crate) fn error_class(e: &crate::adapter::AdapterError) -> ErrorClass {
    use crate::adapter::AdapterError;
    // A provider that charges refused before serving: it wants a payment channel (or more in it), or
    // settlement on its terms. Not a broken provider (U6, devnet test 23 Dec: it was a 502).
    if crate::serve::is_payment_refusal(e) {
        return PAYMENT_REQUIRED;
    }
    match e {
        AdapterError::Route(m) if m.contains("no provider") => (StatusCode::SERVICE_UNAVAILABLE, "no_provider"),
        AdapterError::Route(_) | AdapterError::Provider(_) | AdapterError::Cancelled(_) => {
            (StatusCode::BAD_GATEWAY, "upstream_error")
        }
        AdapterError::Network(m) if m.to_ascii_lowercase().contains("timed out") || m.to_ascii_lowercase().contains("timeout") => {
            (StatusCode::GATEWAY_TIMEOUT, "upstream_timeout")
        }
        AdapterError::Overloaded(_) => (StatusCode::SERVICE_UNAVAILABLE, "upstream_overloaded"),
        // Every provider of the model said it isn't taking requests now (paused, outside its
        // sharing hours, stopping). Nothing is wrong with them: a client should try later.
        AdapterError::Closed(_) => (StatusCode::SERVICE_UNAVAILABLE, "provider_closed"),
        AdapterError::CardUnavailable(_) => (StatusCode::SERVICE_UNAVAILABLE, "card_provider_unavailable"),
        // Nobody reached the provider (both behind routers and no relay, or it is off): a plain
        // reason with a stable code (see `failure_text`).
        AdapterError::Network(_) if unreachable_kind(e) == Some(false) => (StatusCode::SERVICE_UNAVAILABLE, "provider_unreachable"),
        AdapterError::Network(_) if unreachable_kind(e) == Some(true) => (StatusCode::SERVICE_UNAVAILABLE, "relays_busy"),
        AdapterError::Network(_) => (StatusCode::BAD_GATEWAY, "upstream_error"),
        other => classify_error(&other.to_string()),
    }
}

/// Whether a completion error is a provider no dial reached (`Some(false)`), or one the relays
/// refused to dial for their limits (`Some(true)`); `None` for anything else.
fn unreachable_kind(e: &crate::adapter::AdapterError) -> Option<bool> {
    match e {
        crate::adapter::AdapterError::Network(m) if m.contains(openhydra_network::event_loop::DIAL_FAILED_RELAY_LIMIT) => Some(true),
        crate::adapter::AdapterError::Network(m) if m.contains(openhydra_network::event_loop::DIAL_FAILED_UNREACHABLE) => Some(false),
        _ => None,
    }
}

/// The text a completion error is answered with: for a provider that couldn't be reached, a plain
/// sentence (live run 10 Dec, defect 5: the transport's own words reached people); else its text.
fn failure_text(e: &crate::adapter::AdapterError, model: &str) -> String {
    match unreachable_kind(e) {
        Some(false) => format!(
            "The peer that shares {model} couldn't be reached. It may be off or asleep, or this device and the peer are both behind routers and no relay could connect them. Try again later."
        ),
        Some(true) => format!(
            "The peer that shares {model} couldn't be reached: the relays are turning away new connections from this device for now. Try again in a minute."
        ),
        None => e.to_string(),
    }
}

/// The `error` object of an OpenAI-shaped error, with the details a client can act on when there
/// are some (`code` is then their `reason`, e.g. `offline`).
fn error_body(message: &str, etype: &str, details: Option<Value>) -> Value {
    let code = details.as_ref().and_then(|d| d.get("reason").cloned()).unwrap_or(Value::Null);
    let mut v = json!({ "message": message, "type": etype, "code": code });
    if let Some(d) = details {
        v["openhydra"] = d;
    }
    v
}

/// An OpenAI-shaped error response: `{ "error": { message, type, code } }` with a status.
fn openai_error(status: StatusCode, message: &str, etype: &str) -> Response {
    (
        status,
        Json(json!({ "error": { "message": message, "type": etype, "code": Value::Null } })),
    )
        .into_response()
}

/// Reject obviously-invalid requests before spending a discovery/route on them. Returns
/// the error response to send when invalid, or `None` when the request is acceptable.
fn validate(req: &ChatRequest) -> Option<Response> {
    if req.model.trim().is_empty() {
        return Some(openai_error(
            StatusCode::BAD_REQUEST,
            "missing required field: model",
            "invalid_request_error",
        ));
    }
    if req.messages.is_empty() {
        return Some(openai_error(
            StatusCode::BAD_REQUEST,
            "missing or empty field: messages",
            "invalid_request_error",
        ));
    }
    if req.effective_max_tokens() == Some(0) {
        return Some(openai_error(
            StatusCode::BAD_REQUEST,
            "max_tokens must be at least 1",
            "invalid_request_error",
        ));
    }
    None
}

// ── `openhydra/auto` meta-model ──────────────────────────────────────────────
//
// Connector snippets advertise `model: openhydra/auto`, but the router resolves a *literal*
// model id — so `auto` must be turned into a concrete model that actually has a provider
// before dispatch. Any peer can announce any model name, so the choice is made from sources this
// node has reason to trust: see [`pick_auto_model`].

/// The canonical meta-model id the connectors advertise.
const AUTO_MODEL_ID: &str = "openhydra/auto";

/// Is `model` the auto meta-model (`auto` or `openhydra/auto`, case/space-insensitive)?
fn is_auto_model(model: &str) -> bool {
    let m = model.trim();
    m.eq_ignore_ascii_case("auto") || m.eq_ignore_ascii_case(AUTO_MODEL_ID)
}

/// What a request needs from the model `openhydra/auto` picks for it (SL1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AutoNeeds {
    /// The request offers tools (a coding agent): a model too small to call them reliably won't do.
    tools: bool,
    /// The kind of media the request asks for (the image and speech routes), or `None` for a chat:
    /// `auto` picks only among models of that kind by their names ([`crate::media::kind_of_model`]),
    /// so a picture request never goes to a chat model, nor a chat to a picture model.
    media: Option<crate::media::MediaKind>,
}

/// Which trusted source `openhydra/auto` took its model from (most trusted first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AutoStep {
    Preferred,
    OwnMachine,
    Card,
    Reputation,
    Verified,
    Seed,
}

impl AutoStep {
    fn label(self) -> &'static str {
        match self {
            AutoStep::Preferred => "preferred",
            AutoStep::OwnMachine => "own-machine",
            AutoStep::Card => "card",
            AutoStep::Reputation => "reputation",
            AutoStep::Verified => "verified",
            AutoStep::Seed => "seed",
        }
    }
}

/// Why `openhydra/auto` found nothing.
#[derive(Debug, PartialEq, Eq)]
enum AutoMiss {
    /// No trusted source serves anything.
    Nothing,
    /// The request offers tools and every model a trusted source serves is too small for them
    /// (sorted, deduplicated).
    TooSmallForTools(Vec<String>),
    /// A swarm member's `auto` found nothing on this machine or in its swarms, and doesn't look on
    /// the public network.
    NothingInSwarm,
}

/// Too small to call tools reliably: a model whose name gives its size as 4B parameters or fewer
/// (the [`CostTier::Nano`](openhydra_protocol::weight::CostTier::Nano) class at 4-bit). A name with
/// no size isn't judged: it may be anything, so it stays a candidate (after the sized ones).
fn too_small_for_tools(model: &str) -> bool {
    openhydra_protocol::weight::size_class_for_handle(model) == Some(openhydra_protocol::weight::CostTier::Nano)
}

/// Larger first: the size class a model's name gives, one above unsized names (0).
fn size_rank(model: &str) -> u8 {
    openhydra_protocol::weight::size_class_for_handle(model).map_or(0, |t| t.index() + 1)
}

/// Pure selection for `openhydra/auto`, most trusted source first:
/// 1. the operator's preferred model (`OPENHYDRA_AUTO_MODEL`), if it is served;
/// 2. a model this machine's own provider serves;
/// 3. a model from an imported card;
/// 4. a model served by a provider this node has earned reputation with (above neutral);
/// 5. a model served by a provider this node has verified at A1 or above (its own audits and
///    checks; a hardware-attested provider needs no history);
/// 6. a model a provider on the signed seed list serves (OpenHydra's own providers, SL1): what a
///    brand-new user, with none of the above, starts from.
///
/// When routing will hard-gate the request at an authenticity floor (`c.floor`), only providers at
/// or above it count, at every step: picking a model whose providers all fall below it would only
/// end in a refusal. A request that offers tools (`needs.tools`) skips models too small to call
/// them ([`too_small_for_tools`]) at every step but the operator's own preference and this
/// machine's own models. Within a step the larger model wins (by the size its name gives), then
/// the name. There is no "most providers" step: announcing a model from several peer ids costs
/// nothing, so a count is not trust. The step vouches for providers, not for a model name: the
/// request goes only to those that earned the pick ([`auto_providers`]).
fn pick_auto(
    c: &crate::consumer::AutoCandidates,
    preferred: Option<&str>,
    needs: AutoNeeds,
) -> Result<(String, AutoStep), AutoMiss> {
    use openhydra_protocol::model_id::is_valid_model_id;
    use openhydra_protocol::trust::AuthenticityTier;
    use std::collections::BTreeSet;
    let tier_of = |k: &openhydra_network::types::KnownProvider| {
        c.tiers.get(&(k.libp2p_peer_id.clone(), k.model_id.clone())).copied().unwrap_or(AuthenticityTier::SelfReported)
    };
    let providers: Vec<_> = c
        .providers
        .iter()
        .filter(|p| is_valid_model_id(&p.model_id) && c.floor.is_none_or(|f| tier_of(p) >= f))
        .collect();
    let served = |m: &str| providers.iter().any(|k| k.model_id == m);
    // A card names its provider, which routing gates like any other: with a floor, a card counts
    // only when one of its model's providers clears it.
    let cards: BTreeSet<&str> = c
        .card_models
        .iter()
        .map(String::as_str)
        .filter(|m| is_valid_model_id(m) && (c.floor.is_none() || served(m)))
        .collect();
    let own_serves = |m: &str| {
        c.self_provider.as_deref().is_some_and(|me| providers.iter().any(|k| k.libp2p_peer_id == me && k.model_id == m))
    };
    if let Some(p) = preferred.map(str::trim).filter(|s| !s.is_empty()) {
        // A swarm member's preference counts only where the swarm reaches (this machine, its cards).
        let reachable = if c.swarm_only { cards.contains(p) || own_serves(p) } else { cards.contains(p) || served(p) };
        if reachable {
            return Ok((p.to_string(), AutoStep::Preferred));
        }
    }
    // Models a trusted source offered that were only skipped as too small for tools.
    let mut too_small: BTreeSet<String> = BTreeSet::new();
    let mut fits = |m: &str| {
        if needs.tools && too_small_for_tools(m) {
            too_small.insert(m.to_string());
            return false;
        }
        true
    };
    // The best of `models` by (step key, size, name): the largest key, then the largest size, then
    // the first name.
    fn best<'a, K: PartialOrd + Copy>(models: impl Iterator<Item = (K, &'a str)>) -> Option<&'a str> {
        let mut out: Option<(K, u8, &str)> = None;
        for (k, m) in models {
            let s = size_rank(m);
            let better = out.is_none_or(|(bk, bs, bm)| k > bk || (k == bk && (s > bs || (s == bs && m < bm))));
            if better {
                out = Some((k, s, m));
            }
        }
        out.map(|(_, _, m)| m)
    }
    // This machine first. For a request that offers tools, a model of its that is big enough for
    // them; when all of them are too small, a fitting model inside the user's private world comes
    // first (a swarm's card; on a keyed network, any of the organisation's providers), and this
    // machine's best model after all only when there is none: a tool request never goes to the
    // public network just because this machine's model is small (Sam, 11 Nov).
    let mut own_fallback: Option<&str> = None;
    if let Some(me) = c.self_provider.as_deref().filter(|s| !s.is_empty()) {
        let own: Vec<&str> = providers.iter().filter(|k| k.libp2p_peer_id == me).map(|k| k.model_id.as_str()).collect();
        let fitting: Vec<&str> = own.iter().copied().filter(|m| !(needs.tools && too_small_for_tools(m))).collect();
        if let Some(m) = best(fitting.into_iter().map(|m| ((), m))) {
            return Ok((m.to_string(), AutoStep::OwnMachine));
        }
        own_fallback = best(own.into_iter().map(|m| ((), m)));
    }
    if let Some(small) = own_fallback {
        // Only a tool request reaches here with own models (all too small for it).
        let swarm_cards: Vec<&str> = c
            .swarm_card_models
            .iter()
            .map(String::as_str)
            .filter(|m| cards.contains(m) && !c.skipped_cards.contains(*m) && !too_small_for_tools(m))
            .collect();
        if let Some(m) = best(swarm_cards.into_iter().map(|m| ((), m))) {
            return Ok((m.to_string(), AutoStep::Card));
        }
        if !c.private_network {
            return Ok((small.to_string(), AutoStep::OwnMachine));
        }
    }
    // A card whose provider just refused this node or couldn't be reached isn't chosen by `auto`
    // itself (the preferred model and a pin, above, may still name it).
    let carded: Vec<&str> = cards.iter().copied().filter(|m| !c.skipped_cards.contains(*m) && fits(m)).collect();
    if let Some(m) = best(carded.into_iter().map(|m| ((), m))) {
        return Ok((m.to_string(), AutoStep::Card));
    }
    // A swarm member's `auto` never looks past its swarms (the steps below are the public network).
    if c.swarm_only {
        return Err(if too_small.is_empty() { AutoMiss::NothingInSwarm } else { AutoMiss::TooSmallForTools(too_small.into_iter().collect()) });
    }
    let neutral = openhydra_protocol::verify::NEUTRAL_REPUTATION;
    let reputed: Vec<(f64, &str)> = providers
        .iter()
        .filter_map(|k| c.earned.get(&(k.libp2p_peer_id.clone(), k.model_id.clone())).map(|&s| (s, k.model_id.as_str())))
        .filter(|&(s, m)| s > neutral && fits(m))
        .collect();
    if let Some(m) = best(reputed.into_iter()) {
        return Ok((m.to_string(), AutoStep::Reputation));
    }
    let verified: Vec<(AuthenticityTier, &str)> = providers
        .iter()
        .map(|k| (tier_of(k), k.model_id.as_str()))
        .filter(|&(t, m)| t >= AuthenticityTier::ReputationRedundant && fits(m))
        .collect();
    if let Some(m) = best(verified.into_iter()) {
        return Ok((m.to_string(), AutoStep::Verified));
    }
    let seeded: Vec<&str> = providers
        .iter()
        .filter(|k| c.seeds.contains(&k.public_key.to_ascii_lowercase()))
        .map(|k| k.model_id.as_str())
        .filter(|m| fits(m))
        .collect();
    if let Some(m) = best(seeded.into_iter().map(|m| ((), m))) {
        return Ok((m.to_string(), AutoStep::Seed));
    }
    // On a keyed network, a tool request with only too-small own models found nothing bigger among
    // the organisation's providers: this machine's after all.
    if let Some(small) = own_fallback {
        return Ok((small.to_string(), AutoStep::OwnMachine));
    }
    if too_small.is_empty() {
        Err(AutoMiss::Nothing)
    } else {
        Err(AutoMiss::TooSmallForTools(too_small.into_iter().collect()))
    }
}

/// Whether a concrete `requested` model is used as named because some provider serves it. Not on
/// the Anthropic surface (`anthropic`) for a `claude-*` id: that is Claude Code's own default when
/// nothing names another model (any other id it sends as given, so a model named in its settings or
/// `--model` is used as named), and no open model is called that, so a peer announcing one would be
/// impersonating it to take every Claude Code request. Such an id routes like `auto` (or a
/// `/model` pin) instead.
fn served_as_named(requested: &str, anthropic: bool, known: &[String]) -> bool {
    if bridged_claude_id(requested, anthropic) {
        return false;
    }
    known.iter().any(|m| m == requested)
}

/// Whether `requested` is Claude Code's own model id on the Anthropic surface (`claude-…`): the id
/// it sends when the user named no model, which OpenHydra answers with a model of its choosing.
/// Any other id there is one the user named (Connect or `launch --model`; Claude Code sends any id
/// as given, 2.1.327) and goes to the network as named, never silently swapped for another.
fn bridged_claude_id(requested: &str, anthropic: bool) -> bool {
    anthropic && requested.trim().to_ascii_lowercase().starts_with("claude")
}

/// The providers that earned `model` its place at `step` of [`pick_auto`]: the only ones the
/// request may go to. `None` (any provider of the model) for the operator's preferred model,
/// which they named. Without this a peer announcing the same model name, with better load figures
/// than the seed, would take a newcomer's request that `auto` chose because a seed serves it.
fn auto_providers(c: &crate::consumer::AutoCandidates, model: &str, step: AutoStep) -> Option<std::collections::HashSet<String>> {
    use openhydra_protocol::trust::AuthenticityTier;
    let tier_of = |k: &openhydra_network::types::KnownProvider| {
        c.tiers.get(&(k.libp2p_peer_id.clone(), k.model_id.clone())).copied().unwrap_or(AuthenticityTier::SelfReported)
    };
    let of_model = c.providers.iter().filter(|k| k.model_id == model && c.floor.is_none_or(|f| tier_of(k) >= f));
    let neutral = openhydra_protocol::verify::NEUTRAL_REPUTATION;
    let ids: std::collections::HashSet<String> = match step {
        // The operator named it: any provider of it, except for a swarm member, whose request
        // stays on this machine or with its swarm's card providers.
        AutoStep::Preferred if !c.swarm_only => return None,
        AutoStep::Preferred => {
            let mut ids: std::collections::HashSet<String> = c.card_providers.get(model).cloned().unwrap_or_default();
            if let Some(me) = c.self_provider.as_ref().filter(|me| c.providers.iter().any(|k| &k.libp2p_peer_id == *me && k.model_id == model)) {
                ids.insert(me.clone());
            }
            ids
        }
        AutoStep::OwnMachine => c.self_provider.iter().cloned().collect(),
        AutoStep::Card => c.card_providers.get(model).cloned().unwrap_or_default(),
        AutoStep::Reputation => of_model
            .filter(|k| c.earned.get(&(k.libp2p_peer_id.clone(), k.model_id.clone())).is_some_and(|&s| s > neutral))
            .map(|k| k.libp2p_peer_id.clone())
            .collect(),
        AutoStep::Verified => of_model
            .filter(|k| tier_of(k) >= AuthenticityTier::ReputationRedundant)
            .map(|k| k.libp2p_peer_id.clone())
            .collect(),
        AutoStep::Seed => of_model
            .filter(|k| c.seeds.contains(&k.public_key.to_ascii_lowercase()))
            .map(|k| k.libp2p_peer_id.clone())
            .collect(),
    };
    Some(ids)
}

/// What model resolution settled on: the model, how it was chosen, the providers it may go to
/// (`None`: any), and for `openhydra/auto` its next choices in order, should this one fail.
type Resolved = (String, Route, Option<std::collections::HashSet<String>>, Vec<AutoAlternate>);

/// One of `openhydra/auto`'s next choices: the model, its step, the providers it may go to.
type AutoAlternate = (String, AutoStep, Option<std::collections::HashSet<String>>);

/// How many further choices `openhydra/auto` tries when its first fails before answering.
const MAX_AUTO_ALTERNATES: usize = 2;

/// `c` without this machine's own provider: its models remain only where others serve them.
fn without_own_machine(c: &crate::consumer::AutoCandidates) -> crate::consumer::AutoCandidates {
    let mut c = c.clone();
    if let Some(me) = c.self_provider.take() {
        c.providers.retain(|k| k.libp2p_peer_id != me);
        for ids in c.card_providers.values_mut() {
            ids.remove(&me);
        }
        c.card_providers.retain(|_, ids| !ids.is_empty());
    }
    c
}

/// `c` with only the models of the `media` kind, by their names (`None`: chat models, of no media
/// kind): what `openhydra/auto` chooses among for a request of that kind.
fn of_kind(c: &crate::consumer::AutoCandidates, media: Option<crate::media::MediaKind>) -> crate::consumer::AutoCandidates {
    let keep = |m: &str| crate::media::kind_of_model(m) == media;
    let mut c = c.clone();
    c.providers.retain(|k| keep(&k.model_id));
    c.card_models.retain(|m| keep(m));
    c.swarm_card_models.retain(|m| keep(m));
    c.card_providers.retain(|m, _| keep(m));
    c
}

/// `c` without any of `models`: no provider, card or swarm card of them.
fn without_models(c: &crate::consumer::AutoCandidates, models: &[String]) -> crate::consumer::AutoCandidates {
    let gone = |m: &String| models.contains(m);
    let mut c = c.clone();
    c.providers.retain(|k| !gone(&k.model_id));
    c.card_models.retain(|m| !gone(m));
    c.swarm_card_models.retain(|m| !gone(m));
    c.card_providers.retain(|m, _| !gone(m));
    c
}

/// `openhydra/auto`'s next choices after `first`, by the same rules (a swarm member's stay inside
/// its swarm, this machine first, tools need a big enough model), each with the providers its
/// step allows: what the gateway tries, in order, when a choice fails before answering (a revoked
/// swarm card, this machine's engine down). Review 11 Nov: `auto` used to fail on its first choice.
fn auto_alternates(
    c: &crate::consumer::AutoCandidates,
    preferred: Option<&str>,
    needs: AutoNeeds,
    first: &str,
    first_step: AutoStep,
    max: usize,
) -> Vec<AutoAlternate> {
    // A choice on this machine that fails most likely failed for its engine, which this machine's
    // other models share: its next choices go elsewhere (review 11 Nov: with three own models and
    // the engine down, every choice went to the same dead engine and the swarm card was never tried).
    let base = if first_step == AutoStep::OwnMachine { without_own_machine(c) } else { c.clone() };
    let c = &base;
    let mut tried = vec![first.to_string()];
    let mut out = Vec::new();
    while out.len() < max {
        let rest = without_models(c, &tried);
        let Ok((model, step)) = pick_auto(&rest, preferred, needs) else { break };
        let only = auto_providers(&rest, &model, step);
        tried.push(model.clone());
        out.push((model, step, only));
    }
    out
}

/// The line under a reply when `openhydra/auto` answered with a later choice.
fn auto_fallback_text(skipped: &[(String, String)]) -> String {
    let names: Vec<String> = skipped.iter().map(|(m, _)| format!("`{m}`")).collect();
    format!("openhydra/auto first chose {}, which couldn't answer; this is its next choice", names.join(", then "))
}

/// Whether a `/model` pin may be used under `c`'s rules (the Preferred step's: a swarm member's pin
/// only where its swarm reaches).
fn pin_reachable(c: &crate::consumer::AutoCandidates, pin: &str) -> bool {
    matches!(pick_auto(c, Some(pin), AutoNeeds::default()), Ok((m, AutoStep::Preferred)) if m == pin)
}

/// [`pick_auto`] for a request with no special needs: just the model.
#[cfg(test)]
pub(crate) fn pick_auto_model(c: &crate::consumer::AutoCandidates, preferred: Option<&str>) -> Option<String> {
    pick_auto(c, preferred, AutoNeeds::default()).ok().map(|(m, _)| m)
}

/// The reply when a swarm member's `auto` found nothing on this machine or in its swarms.
const NOTHING_IN_SWARM: &str = "openhydra/auto stays inside your private swarm, and found no model there: none \
    on this device and none from your swarm's cards. Share a model from this device, ask your swarm \
    to share one, or name a model to choose it yourself.";

/// Added to [`NOTHING_IN_SWARM`] when the member's credentials have all expired.
const SWARM_CREDENTIAL_EXPIRED: &str = "Your swarm membership has expired: ask the swarm's owner to \
    renew it (Swarms), or leave the swarm to use the public network.";

/// Added to a `/model` reply when the chosen model isn't on this machine or one of the swarm's cards.
fn pin_outside_swarm_note(model: &str) -> String {
    format!(
        "Note: you're in a private swarm, so `{model}` is used only while it's on this device or on one \
         of your swarm's cards. Until then `auto` keeps choosing inside your swarm."
    )
}

/// The reply when every model `auto` trusts is too small for a request's tools.
fn too_small_for_tools_message(models: &[String]) -> String {
    let mut list: Vec<String> = models.iter().take(10).map(|m| format!("`{m}`")).collect();
    if models.len() > list.len() {
        list.push("…".to_string());
    }
    format!(
        "openhydra/auto: this request offers tools, and the only models it can trust are too small to \
         call tools reliably (4B parameters or fewer: {}). Choose a larger model explicitly, or try \
         again once one is online",
        list.join(", ")
    )
}

/// The reply when `auto` has nothing it trusts: name the models it could use instead.
fn no_auto_model_message(known: &[String]) -> String {
    if known.is_empty() {
        return "no models available on the network yet — try again once a provider announces, or \
                request a specific model"
            .to_string();
    }
    // Each name in a code span: names are peers' choices and this text reaches a coding agent.
    let mut list: Vec<String> = known.iter().take(10).map(|m| format!("`{m}`")).collect();
    if known.len() > list.len() {
        list.push("…".to_string());
    }
    format!(
        "openhydra/auto found no model it can trust (none from your own device, an imported card, or a \
         provider you've used or verified before). Choose a model explicitly — after one good answer \
         from a provider, auto can pick it; available: {}",
        list.join(", ")
    )
}

/// How a request's model was chosen, sent back as [`ROUTE_HEADER`] (SL1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    /// The model the request named, served as asked.
    Requested,
    /// A BYOK-mapped model, served by its hosted backend.
    Byok,
    /// The `/model` pin of this session.
    SessionPin,
    /// `openhydra/auto` (or, on the Anthropic surface, an id OpenHydra doesn't serve): from this
    /// source, and whether the request's tools ruled out models too small for them.
    Auto(AutoStep, AutoNeeds),
}

/// The response header that says how the model was chosen (`requested`, `byok`, `session-pin`,
/// `auto:<source>`, plus `; tools` when a tool request ruled out small models).
pub const ROUTE_HEADER: &str = "x-openhydra-route";
/// The response header naming the model that served (also in the body's `model`).
pub const MODEL_HEADER: &str = "x-openhydra-model";

impl Route {
    fn header_value(self) -> String {
        match self {
            Route::Requested => "requested".into(),
            Route::Byok => "byok".into(),
            Route::SessionPin => "session-pin".into(),
            Route::Auto(step, needs) => format!(
                "auto:{}{}{}",
                step.label(),
                if needs.tools { "; tools" } else { "" },
                needs.media.map(|k| format!("; {}", k.word())).unwrap_or_default()
            ),
        }
    }
}

/// Add the route headers to a response. A model name that isn't a plain header value (a client's
/// own odd id echoed back) is left out rather than sent mangled.
fn with_route(mut resp: Response, model: &str, route: Route) -> Response {
    use axum::http::HeaderValue;
    let headers = resp.headers_mut();
    // A buffered reply that `auto`'s next choice answered has set both already
    // ([`mark_auto_fallback`]): those say what really served, so they stay.
    if !headers.contains_key(ROUTE_HEADER) {
        if let Ok(v) = HeaderValue::from_str(&route.header_value()) {
            headers.insert(ROUTE_HEADER, v);
        }
    }
    if !headers.contains_key(MODEL_HEADER) && model.len() <= 256 && model.bytes().all(|b| b.is_ascii_graphic()) {
        if let Ok(v) = HeaderValue::from_str(model) {
            headers.insert(MODEL_HEADER, v);
        }
    }
    resp
}

/// A buffered reply `auto`'s next choice answered: its headers name that model, and the route
/// `auto:fallback` (review 11 Nov: they named the first choice). A streamed reply's headers go out
/// before anything is tried, so they keep the first choice; its chunks and final block say what served.
fn mark_auto_fallback(mut resp: Response, model: &str) -> Response {
    use axum::http::HeaderValue;
    let headers = resp.headers_mut();
    headers.insert(ROUTE_HEADER, HeaderValue::from_static("auto:fallback"));
    if model.len() <= 256 && model.bytes().all(|b| b.is_ascii_graphic()) {
        if let Ok(v) = HeaderValue::from_str(model) {
            headers.insert(MODEL_HEADER, v);
        }
    }
    resp
}

/// Resolve the request's `model` to a concrete, served one. `known_models` is a blocking swarm
/// read, so it runs on a blocking thread.
///
/// - `auto` / `openhydra/auto` → a live model via [`pick_auto_model`].
/// - a concrete model that **is** served → itself.
/// - a concrete model that is **not** served → falls back to `auto` only for Claude Code's own
///   `claude-*` ids on the Anthropic `/v1/messages` path (`fallback_unservable`): the id it sends
///   when the user named no model, meaning "route with OpenHydra's models." Any other id, there or
///   on the OpenAI path, stays strict: dispatch looks it up itself and answers a real "no
///   provider" error if nobody serves it. (Review 26 Nov: a model the user chose but discovery
///   hadn't listed yet was silently replaced by another.)
async fn resolve_model(
    state: &AppState,
    requested: &str,
    fallback_unservable: bool,
    session_override: Option<&str>,
    min_authenticity: Option<openhydra_protocol::trust::AuthenticityTier>,
    needs: AutoNeeds,
) -> Result<Resolved, String> {
    let auto = is_auto_model(requested);
    // A concrete BYOK-mapped model is served directly (never announced on the swarm) — pass it
    // through untouched, and skip the discovery query entirely.
    if !auto && state.byok.provider_for(requested).is_some() {
        return Ok((requested.to_string(), Route::Byok, None, Vec::new()));
    }
    // Fast path: a concrete model on the strict (OpenAI) surface needs no discovery query.
    // An explicit concrete model in the request always wins over any `/model` session pin.
    if !auto && !fallback_unservable {
        return Ok((requested.to_string(), Route::Requested, None, Vec::new()));
    }
    // A model the user named on the Anthropic surface goes as named, listed here or not: no need to
    // ask the network first.
    if !auto && !bridged_claude_id(requested, fallback_unservable) {
        return Ok((requested.to_string(), Route::Requested, None, Vec::new()));
    }
    let node = state.node.clone();
    let known = tokio::task::spawn_blocking(move || node.known_models())
        .await
        .map_err(|_| "model resolution failed".to_string())?
        .map_err(|e| e)?;
    // A concrete model that's actually served is used as-is (also wins over a session pin).
    if !auto && served_as_named(requested, fallback_unservable, &known) {
        return Ok((requested.to_string(), Route::Requested, None, Vec::new()));
    }
    // Now we're picking (request said `auto`, or an unservable id on the Anthropic surface):
    // a `/model <id>` session pin wins next — but only if it's a concrete model currently served
    // (a stale/typo'd pin falls through to the auto default rather than erroring).
    let pin = session_override.map(str::trim).filter(|s| !s.is_empty() && !is_auto_model(s) && known.iter().any(|m| m == *s));
    let preferred = std::env::var("OPENHYDRA_AUTO_MODEL").ok();
    let node = state.node.clone();
    let mut candidates = tokio::task::spawn_blocking(move || node.auto_candidates(min_authenticity))
        .await
        .map_err(|_| "model resolution failed".to_string())?
        .map(|c| of_kind(&c, needs.media))?;
    // The pin follows the same rules as the operator's preferred model: in a private swarm it counts
    // only where the swarm reaches (this machine, the swarm's cards) and is served only by those
    // providers; elsewhere any provider, this machine's own first (audit 11 Nov, finding 5).
    // Outside a swarm the pin is used as before, whatever `auto`'s own steps would trust: an
    // authenticity floor is then enforced when it's served (a refusal that says why), rather than the
    // pin being skipped for another model without a word (review 11 Nov).
    if let Some(sel) = pin {
        if !candidates.swarm_only || pin_reachable(&candidates, sel) {
            return Ok((sel.to_string(), Route::SessionPin, auto_providers(&candidates, sel, AutoStep::Preferred), Vec::new()));
        }
    }
    // …else the auto default (see `pick_auto_model` for the order).
    let mut picked = pick_auto(&candidates, preferred.as_deref(), needs);
    // Nothing trusted yet (a node that just started hasn't heard the announcements): ask the
    // bootstraps for the seed models once, then pick again.
    if picked.is_err() && !state.node.seed_models().is_empty() {
        let node = state.node.clone();
        candidates = tokio::task::spawn_blocking(move || {
            node.warm_seed_models();
            node.auto_candidates(min_authenticity)
        })
        .await
        .map_err(|_| "model resolution failed".to_string())?
        .map(|c| of_kind(&c, needs.media))?;
        picked = pick_auto(&candidates, preferred.as_deref(), needs);
    }
    match picked {
        Ok((model, step)) => {
            let only = auto_providers(&candidates, &model, step);
            let next = auto_alternates(&candidates, preferred.as_deref(), needs, &model, step, MAX_AUTO_ALTERNATES);
            Ok((model, Route::Auto(step, needs), only, next))
        }
        Err(AutoMiss::Nothing) => match needs.media {
            Some(kind) => Err(media_routes::no_media_model_message(kind, &known)),
            None => Err(no_auto_model_message(&known)),
        },
        Err(AutoMiss::TooSmallForTools(small)) if candidates.swarm_credential_expired => {
            Err(format!("{}. {SWARM_CREDENTIAL_EXPIRED}", too_small_for_tools_message(&small)))
        }
        Err(AutoMiss::TooSmallForTools(small)) => Err(too_small_for_tools_message(&small)),
        Err(AutoMiss::NothingInSwarm) if candidates.swarm_credential_expired => Err(format!("{NOTHING_IN_SWARM} {SWARM_CREDENTIAL_EXPIRED}")),
        Err(AutoMiss::NothingInSwarm) => Err(NOTHING_IN_SWARM.to_string()),
    }
}

// ── Slash-commands (`/models`, `/model <id>`, `/help`) ───────────────────────
//
// Handled by the gateway before dispatch so they work inside every connected coding tool
// (OpenCode/Continue/Claude Code) — none of which offer a model picker natively. The parser
// and reply-rendering are pure (in `crate::slash`); this layer extracts the latest user turn,
// runs the (blocking) model query only when a command needs it, applies the session pin, and
// shapes the reply into the OpenAI or Anthropic wire form. Commands cost no inference and
// settle no receipt.

/// The session identity a `/model` pin is stored under: the caller's API key (Bearer or the
/// Anthropic `x-api-key`), else a single shared `local` session for the open loopback default,
/// plus the client's name from its `User-Agent`. Every tool the app connects shares one gateway
/// key, so the key alone gave them one shared pin: a `/model` typed in OpenCode steered Claude
/// Code too (audit 11 Nov, finding 5).
fn session_key(headers: &axum::http::HeaderMap, api_key: Option<&str>) -> String {
    let base = session_base(headers, api_key);
    match headers.get(axum::http::header::USER_AGENT).and_then(|v| v.to_str().ok()).and_then(client_name) {
        Some(client) => format!("{base}|{client}"),
        None => base,
    }
}

/// The caller's part of a session key: its API key (or `local`), without the client name.
///
/// On a gateway with a key, that key, whichever header carried it: a request is let in when either
/// header holds it ([`require_api_key`]), and the other can hold anything (Claude Code sends our key
/// in `x-api-key` and, when the user has another service's `ANTHROPIC_AUTH_TOKEN` exported, that
/// token as the Bearer). Keyed by the header that wasn't ours, its `/model` pins were filed where
/// the app (which asks with our key) could neither list nor clear them (reviews 26 Nov). Without a
/// key, `x-api-key` and then the Bearer tell callers apart. The key is kept as a short hash, so no
/// client credential is held as a map key.
fn session_base(headers: &axum::http::HeaderMap, api_key: Option<&str>) -> String {
    let hashed = |k: &str| {
        use sha2::Digest;
        format!("key:{}", &hex::encode(sha2::Sha256::digest(k.as_bytes()))[..16])
    };
    if let Some(key) = api_key {
        return hashed(key);
    }
    headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .or_else(|| {
            headers
                .get(axum::http::header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix("Bearer "))
        })
        .map(hashed)
        .unwrap_or_else(|| "local".to_string())
}

/// The caller's own live `/model` choices, one per client (a session key under another API key is
/// never shown): `(client name, "" for a client without one; model; seconds until it lapses unused)`,
/// sorted by client. `auto` choices are left out (they're the default, not a choice to show).
fn caller_pins(sessions: &SessionModels, base: &str) -> Vec<(String, String, u64)> {
    let mut pins: Vec<(String, String, u64)> = sessions
        .live()
        .into_iter()
        .filter(|(_, model, _)| !is_auto_model(model))
        .filter_map(|(key, model, left)| {
            let client = if key == base { String::new() } else { key.strip_prefix(base)?.strip_prefix('|')?.to_string() };
            Some((client, model, left))
        })
        .collect();
    pins.sort();
    pins
}

/// `GET /v1/openhydra/pins`: the caller's live `/model` choices, so the app can show them.
async fn list_pins(State(state): State<AppState>, headers: axum::http::HeaderMap) -> Response {
    let pins: Vec<Value> = caller_pins(&state.sessions, &session_base(&headers, state.api_key.as_deref().map(String::as_str)))
        .into_iter()
        .map(|(client, model, left)| json!({ "client": client, "model": model, "expires_in_secs": left }))
        .collect();
    Json(json!({ "pins": pins })).into_response()
}

/// What one model costs, from the providers that state a price.
fn price_entry(offers: &[(String, crate::prices::Quoted)]) -> Value {
    use crate::prices::format_usdc;
    let offer = |(peer, q): &(String, crate::prices::Quoted)| {
        json!({
            "provider": peer,
            "input_usdc_per_mtok": format_usdc(q.price.in_micros),
            "output_usdc_per_mtok": format_usdc(q.price.out_micros),
            "input_micros": q.price.in_micros,
            "output_micros": q.price.out_micros,
            // Kept for its shape, always null: no address on Base is quoted any more (19 Dec 2026);
            // where a provider is paid is its channel offer's `pay_to`.
            "pay_to": Value::Null,
            // It takes payment from channels (x402 batch-settlement on Solana): the network, the
            // token and the smallest deposit a channel opens with.
            // `grace_secs`: how long a buyer waits to leave on its own (G7; over 48 hours on mainnet
            // during the beta, an open is refused).
            "channels": q.channel_offer.as_ref().map(|o| json!({ "network": o.network, "asset": o.asset, "min_deposit": o.extra.min_deposit, "pay_to": o.pay_to, "grace_secs": o.extra.withdraw_delay })),
        })
    };
    json!({ "from": offers.first().map(offer), "offers": offers.iter().take(32).map(offer).collect::<Vec<_>>(), "priced_providers": offers.len() })
}

/// `GET /v1/openhydra/prices`: what the providers this gateway knows of say they charge, by model,
/// cheapest first. Prices are each provider's own statement (an x402 v2 quote it answered with);
/// `"settlement": "not-live"` says this version charges nothing for them. The call returns what is
/// known now and, when some providers haven't been asked lately, starts asking them in the
/// background (`"refreshing": true`): ask again in a few seconds for the rest. `"network"` is null
/// (it was Base, for the address on Base quotes carried until 19 Dec 2026): an offer that takes
/// payment names its own network under `channels`.
async fn list_prices(State(state): State<AppState>) -> Response {
    let node = state.node.clone();
    // Ask only when some provider's prices are unknown or old; say so, so the caller knows to ask
    // again (and knows, when it is false, that this is all there is for now).
    // (Counted off the async threads: it asks the network layer, which blocks.)
    let counter = state.node.clone();
    let due = tokio::task::spawn_blocking(move || counter.prices_due(crate::swarms::now_unix_ms())).await.unwrap_or(0) > 0;
    if due && !node.prices_refreshing() {
        let asker = state.node.clone();
        tokio::task::spawn_blocking(move || asker.refresh_prices(crate::swarms::now_unix_ms()));
    }
    let models: serde_json::Map<String, Value> = node.price_list().iter().map(|(m, offers)| (m.clone(), price_entry(offers))).collect();
    // Still learning of providers just after start (with channels on): not "this is all" yet.
    let refreshing = due || node.prices_refreshing() || node.prices_learning(crate::swarms::now_unix_ms());
    Json(json!({ "unit": "usdc_per_mtok", "asset": "USDC", "network": Value::Null, "settlement": settlement_word(&node), "refreshing": refreshing, "models": models })).into_response()
}

/// Whether this gateway pays stated prices (`"settlement"` in `/v1/openhydra/prices` and in each
/// priced model of `/v1/models`, P4-6): "live" with payment channels on, else "not-live" (nothing
/// is charged, answers are settled in credit).
fn settlement_word(node: &ConsumerNode) -> &'static str {
    if node.pays_from_channels() {
        "live"
    } else {
        "not-live"
    }
}

/// A priced model's `pricing` in `/v1/models`: its lowest stated price, per token in USDC as text
/// (as API catalogues write it), and `settlement` as [`settlement_word`] says it.
fn model_pricing(price: crate::prices::Price, settlement: &str) -> Value {
    let per_token = |micros_per_mtok: u64| format!("{:.12}", micros_per_mtok as f64 / 1e12).trim_end_matches('0').trim_end_matches('.').to_string();
    json!({ "prompt": per_token(price.in_micros), "completion": per_token(price.out_micros), "currency": "USDC", "settlement": settlement })
}

/// How often a gateway with payment channels looks for providers it hasn't asked for prices yet.
const PRICE_WATCH_EVERY: Duration = Duration::from_secs(3);

/// A gateway with payment channels asks each provider it learns of for its prices at once (and one
/// that didn't answer again soon), so a priced model's quote, which a channel is opened from, is
/// known before anyone asks for the price list (U4, devnet test 23 Dec: it took 30 s to 3 minutes).
/// Its first look is at start, which is when channels were switched on (the app restarts the gateway
/// to apply them). Asks only providers never asked: the 10-minute refresh is left to the list.
fn watch_new_prices(node: Arc<ConsumerNode>) {
    std::thread::spawn(move || loop {
        let now = crate::swarms::now_unix_ms();
        if !node.prices_refreshing() && node.prices_due_of(now, true) > 0 {
            let asked = node.refresh_prices_of(now, true);
            tracing::debug!(asked, "asked newly learned providers for their prices");
        }
        std::thread::sleep(PRICE_WATCH_EVERY);
    });
}

/// `GET /v1/openhydra/channels`: this node's payment channels (x402 `batch-settlement` on Solana),
/// one per provider it pays from one: deposit, spent, remaining and what is at risk (signed but not
/// yet confirmed). With `?claimed=1`, also what each provider has claimed so far (`claimed`, read
/// from the chain; null when it couldn't be read), for the close question; `network`, the network
/// they are on. 404 when this node has no wallet for channels.
async fn list_channels(State(state): State<AppState>, axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>) -> Response {
    let node = state.node.clone();
    let claimed = q.get("claimed").is_some_and(|v| v == "1" || v == "true");
    let listed = tokio::task::spawn_blocking(move || {
        let channels = if claimed { node.channels_with_claims() } else { node.channels() }?;
        let aside = node.channel_records_set_aside();
        // Read from the chain only with `?claimed=1` (the plain list asks the chain nothing).
        let sol = if claimed { node.sol_to_leave() } else { None };
        Some((channels, aside, sol, node.channel_network()))
    });
    match listed.await.ok().flatten() {
        // `network`: the network this gateway's channels are on (`mainnet`, `devnet`), N8.
        Some((channels, aside, sol, network)) => Json(json!({ "channels": channels, "other_network_records": aside, "sol_to_leave_lamports": sol, "network": network })).into_response(),
        None => (StatusCode::NOT_FOUND, Json(json!({ "error": "this node has no wallet for payment channels" }))).into_response(),
    }
}

/// Moving money from this node's wallet takes a gateway with an API key: on an open gateway any
/// program on this computer could.
fn money_needs_a_key(state: &AppState) -> Option<Response> {
    state.api_key.is_none().then(|| (StatusCode::FORBIDDEN, Json(json!({ "error": "set an API key on this gateway to open or close payment channels through it" }))).into_response())
}

/// `POST /v1/openhydra/channels` `{"provider": "<libp2p id>", "amount": "5.00"}`: open a payment
/// channel with that provider holding `amount` USDC from this node's wallet, or top up the one
/// there is. The provider's quote must offer channels (see `/v1/openhydra/prices`). Answers with
/// the channel once the deposit is on chain. A refusal is `{"error", "code", "paused", "refusal",
/// "reason", "min_amount"}`, with `"code": "refused"` (400) when nothing was signed, and
/// `"provider_refused"` or `"failed"` (502) after; `reason` is its stable code (see below), which an
/// app goes by rather than the words; `paused` is true when new deposits are paused
/// (the program changed, or OpenHydra's signed list says no), here or at the provider, and
/// `refusal` is then its stable code (null otherwise): channels already open can still be paid,
/// closed and left.
///
/// Fix round 11 (R9-2): optional `"shown_prices": {"<model>": {"input_micros": N, "output_micros":
/// M}}`, the prices the buyer was shown (micro-USDC per million tokens, as `/v1/openhydra/prices`
/// gives them). An open is then refused before signing, `reason` `price_rose`, when the provider's
/// price now is above them for any of those models. Without it, the quote this gateway held at the
/// call is the measure, as before. A top-up pins no price and ignores it.
async fn open_channel(State(state): State<AppState>, Json(body): Json<Value>) -> Response {
    if let Some(refused) = money_needs_a_key(&state) {
        return refused;
    }
    let provider = body.get("provider").and_then(Value::as_str).unwrap_or("").to_string();
    let amount = match body.get("amount").and_then(Value::as_str).map(crate::prices::parse_usdc) {
        Some(Ok(a)) if a > 0 => a,
        _ => return (StatusCode::BAD_REQUEST, Json(json!({ "error": "amount must be plain USDC text, such as \"5.00\", above 0 and at most 1,000" }))).into_response(),
    };
    let shown = match body.get("shown_prices").filter(|v| !v.is_null()).map(shown_prices_of) {
        None => None,
        Some(Some(shown)) => Some(shown),
        Some(None) => return (StatusCode::BAD_REQUEST, Json(json!({ "error": "shown_prices must give each model the price the dialog showed: input_micros and output_micros, micro-USDC per million tokens" }))).into_response(),
    };
    let node = state.node.clone();
    match tokio::task::spawn_blocking(move || node.open_channel_shown(&provider, amount, shown.as_ref())).await {
        Ok(Ok(crate::consumer::ChannelOpen::Open(channel))) => Json(json!({ "channel": channel })).into_response(),
        // B2: sent, not confirmed yet: it is kept as "opening" and settled from the chain.
        Ok(Ok(crate::consumer::ChannelOpen::Pending(channel))) => (StatusCode::ACCEPTED, Json(json!({ "channel": channel, "pending": true, "note": "the deposit was sent but isn't confirmed yet: it is looked for on chain and listed as opening until it is" }))).into_response(),
        // Refused before anything was signed (a beta cap, the offer, the wallet, or new deposits
        // paused by the program pin or the signed list: `paused`): nothing moved.
        // `refusal`: the pause's stable code (`program_changed:…`, `list_…`, `deposits_stopped`).
        // N5 (review 24 Dec): `reason` says why as a stable code (`paused`, `below_min_deposit`,
        // `over_cap`), with the smallest amount (micro-units, `min_amount`) for the minimum.
        Ok(Err(e)) if e.before_signing => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.message, "code": "refused", "paused": e.paused, "refusal": e.code, "reason": e.reason, "min_amount": e.min_amount.map(|a| a.to_string()) }))).into_response(),
        // The provider refused (`paused`, `refusal` `deposits_paused`: its own pin or list check)
        // or the chain did. `code` "provider_refused" when the provider answered; `reason` its
        // stable code (`below_min_deposit`, `below_min_top_up`, `deposits_paused`,
        // or the x402 specification's), with `min_amount` for a minimum.
        Ok(Err(e)) => {
            let code = if e.reason.is_some() { "provider_refused" } else { "failed" };
            (StatusCode::BAD_GATEWAY, Json(json!({ "error": e.message, "code": code, "paused": e.paused, "refusal": e.code, "reason": e.reason, "min_amount": e.min_amount.map(|a| a.to_string()) }))).into_response()
        }
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": "opening the channel stopped" }))).into_response(),
    }
}

/// An open's `shown_prices` (R9-2): model → the price shown, or None when it isn't an object of
/// `{"input_micros": N, "output_micros": M}` (whole numbers).
fn shown_prices_of(v: &Value) -> Option<std::collections::BTreeMap<String, crate::paychan::buyer::PinnedPrice>> {
    v.as_object()?
        .iter()
        .map(|(model, p)| {
            let input = p.get("input_micros")?.as_u64()?;
            let output = p.get("output_micros")?.as_u64()?;
            Some((model.clone(), crate::paychan::buyer::PinnedPrice { input_micros: input, output_micros: output }))
        })
        .collect()
}

/// The `provider` of a channel call's body or query, or the 400 for its absence.
fn provider_of(v: Option<&str>) -> Result<String, Response> {
    match v.filter(|p| !p.is_empty()) {
        Some(p) => Ok(p.to_string()),
        None => Err((StatusCode::BAD_REQUEST, Json(json!({ "error": "name the provider (its libp2p id)" }))).into_response()),
    }
}

/// A leave's refusal: 409 with the leave's figures when it is the wallet's SOL or the grace period
/// (`code` `needs_sol` or `grace_period`), else 502.
fn leave_refusal(node: &ConsumerNode, provider: &str, e: String) -> Response {
    let code = if e.starts_with(crate::paychan::buyer::NEEDS_SOL) {
        Some("needs_sol")
    } else if e.starts_with("the grace period ends") {
        Some("grace_period")
    } else {
        None
    };
    match code {
        Some(code) => (StatusCode::CONFLICT, Json(json!({ "error": e, "code": code, "leaving": node.leave_state(provider).ok() }))).into_response(),
        None => (StatusCode::BAD_GATEWAY, Json(json!({ "error": e }))).into_response(),
    }
}

/// `POST /v1/openhydra/channels/leave` `{"provider": "<libp2p id>"}` (B1): leave that provider's
/// channel without it, for a provider that is gone or won't close. Asks to close on chain (the
/// wallet pays a little SOL); the rest comes back after the channel's grace period, by the
/// gateway's own round (or `/leave/finish`). Answers `{"leaving": <leave state>}`; 409 `needs_sol`
/// with the figures when the wallet lacks SOL.
async fn leave_channel(State(state): State<AppState>, Json(body): Json<Value>) -> Response {
    if let Some(refused) = money_needs_a_key(&state) {
        return refused;
    }
    let provider = match provider_of(body.get("provider").and_then(Value::as_str)) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let node = state.node.clone();
    tokio::task::spawn_blocking(move || match node.leave_channel(&provider) {
        Ok(leaving) => Json(json!({ "leaving": leaving })).into_response(),
        Err(e) => leave_refusal(&node, &provider, e),
    })
    .await
    .unwrap_or_else(|_| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": "leaving the channel stopped" }))).into_response())
}

/// `GET /v1/openhydra/channels/leave?provider=<libp2p id>`: where leaving that channel stands,
/// read from the chain now: its phase, the grace period's end (chain clock) and the SOL needed.
async fn leave_status(State(state): State<AppState>, axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>) -> Response {
    let provider = match provider_of(q.get("provider").map(String::as_str)) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let node = state.node.clone();
    match tokio::task::spawn_blocking(move || node.leave_state(&provider)).await {
        Ok(Ok(leaving)) => Json(json!({ "leaving": leaving })).into_response(),
        Ok(Err(e)) if e.contains("no wallet") || e.contains("no channel") => (StatusCode::NOT_FOUND, Json(json!({ "error": e }))).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_GATEWAY, Json(json!({ "error": e }))).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": "reading the channel stopped" }))).into_response(),
    }
}

/// `POST /v1/openhydra/channels/leave/finish` `{"provider": "<libp2p id>"}`: take the rest of a
/// channel being left back now (the gateway's round does it too, unasked). 409 `grace_period`
/// with the figures while the grace period runs, `needs_sol` when the wallet lacks SOL.
async fn finish_leaving(State(state): State<AppState>, Json(body): Json<Value>) -> Response {
    if let Some(refused) = money_needs_a_key(&state) {
        return refused;
    }
    let provider = match provider_of(body.get("provider").and_then(Value::as_str)) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let node = state.node.clone();
    tokio::task::spawn_blocking(move || match node.finish_leaving(&provider) {
        Ok(()) => Json(json!({ "closed": true })).into_response(),
        Err(e) => leave_refusal(&node, &provider, e),
    })
    .await
    .unwrap_or_else(|_| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": "leaving the channel stopped" }))).into_response())
}

/// `POST /v1/openhydra/channels/accept-price`
/// `{"provider": "<libp2p id>", "model": "<model>", "input_micros": N, "output_micros": M}` (B6): the
/// buyer accepts the provider's price for that model, which must be its quote now (as
/// `/v1/openhydra/prices` shows it). Until then a channel pays only the price it opened at, and a
/// request to a provider whose price rose is answered 402 `payment_required`. 409 when the quote
/// is no longer that price (with the price it is now in the message).
async fn accept_price(State(state): State<AppState>, Json(body): Json<Value>) -> Response {
    if let Some(refused) = money_needs_a_key(&state) {
        return refused;
    }
    let provider = match provider_of(body.get("provider").and_then(Value::as_str)) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    let (Some(input), Some(output)) = (body.get("input_micros").and_then(Value::as_u64), body.get("output_micros").and_then(Value::as_u64)) else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": "give the model and the price accepted: input_micros and output_micros, micro-USDC per million tokens" }))).into_response();
    };
    if model.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": "name the model" }))).into_response();
    }
    let node = state.node.clone();
    let price = crate::paychan::buyer::PinnedPrice { input_micros: input, output_micros: output };
    match tokio::task::spawn_blocking(move || node.accept_price(&provider, &model, price)).await {
        Ok(Ok(channel)) => Json(json!({ "channel": channel })).into_response(),
        Ok(Err(e)) => (StatusCode::CONFLICT, Json(json!({ "error": e }))).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": "accepting the price stopped" }))).into_response(),
    }
}

/// A gateway with payment channels looks after them from the chain at start (B1: leaves in
/// progress carry on; B2: opens left pending are settled) and every [`crate::consumer::BUYER_ROUND_EVERY`].
fn watch_buyer_channels(node: Arc<ConsumerNode>) {
    std::thread::spawn(move || loop {
        node.look_after_buyer_channels();
        std::thread::sleep(crate::consumer::BUYER_ROUND_EVERY);
    });
}

/// `POST /v1/openhydra/channels/close` `{"provider": "<libp2p id>"}`: ask that provider to close
/// the channel now and return what is unspent to this node's wallet.
async fn close_channel(State(state): State<AppState>, Json(body): Json<Value>) -> Response {
    if let Some(refused) = money_needs_a_key(&state) {
        return refused;
    }
    let provider = body.get("provider").and_then(Value::as_str).unwrap_or("").to_string();
    let node = state.node.clone();
    match tokio::task::spawn_blocking(move || node.close_channel(&provider)).await {
        Ok(Ok(())) => Json(json!({ "closed": true })).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_GATEWAY, Json(json!({ "error": e }))).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": "closing the channel stopped" }))).into_response(),
    }
}

/// `POST /v1/openhydra/pins/clear` `{"client": "claude-cli"}`: drop the caller's `/model` choice for
/// that client, so its `auto` requests are chosen automatically again.
async fn clear_pin(State(state): State<AppState>, headers: axum::http::HeaderMap, Json(body): Json<Value>) -> Response {
    let base = session_base(&headers, state.api_key.as_deref().map(String::as_str));
    let client = body.get("client").and_then(Value::as_str).unwrap_or("");
    let key = if client.is_empty() { base } else { format!("{base}|{client}") };
    let cleared = state.sessions.clear(&key);
    Json(json!({ "cleared": cleared })).into_response()
}

/// A client's name from its `User-Agent`: the first product token, lower-cased, without its
/// version (`claude-cli/2.0.1 (external, cli)` → `claude-cli`, `opencode/0.15` → `opencode`).
fn client_name(user_agent: &str) -> Option<String> {
    let token = user_agent.split(['/', ' ']).next()?.trim();
    let name: String = token
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        .take(32)
        .collect::<String>()
        .to_ascii_lowercase();
    (!name.is_empty()).then_some(name)
}

/// The plain text of the latest user turn, iff it's an ordinary user message (not a tool result
/// or an assistant/tool-call turn) — the only shape a slash-command may live in. `None` leaves
/// the request to route to inference untouched.
fn latest_user_text(messages: &[ChatMessage]) -> Option<&str> {
    let last = messages.last()?;
    if last.role != "user" || last.tool_calls.is_some() || last.tool_call_id.is_some() {
        return None;
    }
    let t = last.content.trim();
    if t.is_empty() {
        None
    } else {
        Some(last.content.as_str())
    }
}

/// `text` after any `<system-reminder>…</system-reminder>` sections it starts with ("" when one
/// is left open).
fn after_reminders(mut text: &str) -> &str {
    const OPEN: &str = "<system-reminder>";
    const CLOSE: &str = "</system-reminder>";
    loop {
        let t = text.trim_start();
        let Some(rest) = t.strip_prefix(OPEN) else { return t };
        match rest.find(CLOSE) {
            Some(end) => text = &rest[end + CLOSE.len()..],
            None => return "",
        }
    }
}

/// The plain text of the latest Anthropic user turn, iff it's an ordinary text message (bare
/// string or text-only blocks). A turn carrying any `tool_result` / `tool_use` / non-text block
/// is not a command and returns `None`.
fn latest_ant_user_text(messages: &[AntMessage]) -> Option<String> {
    // Claude Code (2.1.327, 26 Nov) ends a request with a `role:"system"` turn of environment
    // details, after the user's: the command is in the last turn before it. That turn's text
    // blocks are a `<system-reminder>` of Claude Code's own, then the words typed.
    let last = messages.iter().rev().find(|m| m.role != "system")?;
    if last.role != "user" {
        return None;
    }
    let text = match &last.content {
        AntContent::Text(s) => s.clone(),
        AntContent::Blocks(blocks) => {
            let mut texts = Vec::new();
            for b in blocks {
                match b {
                    AntBlock::Text { text } => texts.push(text.as_str()),
                    _ => return None, // tool_result / tool_use / image / … ⇒ not a plain command turn
                }
            }
            // The last block with words of the user's own: Claude Code's reminders (whole blocks,
            // or leading sections of the typed block) and blank blocks are not a command.
            texts.into_iter().rev().map(after_reminders).find(|t| !t.trim().is_empty())?.to_string()
        }
    };
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

/// The **browse** set for `/v1/models` and the `/models` command: the live set, smoothed by the
/// sticky cache so a provider that briefly drops off the network (a flaky-NAT node aging out of
/// `known_peers`) doesn't flicker out of the catalog mid-session. Routing/`auto` still use the
/// live set (`ConsumerNode::known_models`), so a sticky-but-currently-unserved model resolves on-demand
/// or falls back — never routes to a dead peer.
async fn browse_models(state: &AppState) -> Vec<String> {
    // Only what the network announces is smoothed: this node's own provider's models and its usable
    // cards' are known exactly, so one unshared, or whose credential expired, leaves the list at once.
    let node = state.node.clone();
    let (live, exact) = tokio::task::spawn_blocking(move || node.known_models_by_source())
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or_default();
    let node = state.node.clone();
    // A model its last provider withdrew leaves the list at once; smoothing is for churn, not that.
    let withdrawn = tokio::task::spawn_blocking(move || node.recently_withdrawn())
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or_default();
    let mut models = state.model_cache.merge(live, &withdrawn);
    for m in exact {
        if !models.contains(&m) {
            models.push(m);
        }
    }
    models.sort();
    models
}

/// Sticky browse-list cache: a model stays listed for `ttl` after it was last seen live. Decoupled
/// from routing; mirrors the desktop W2 sticky-TTL for the app's provider list. Smooths transient
/// discovery churn (e.g. a CGNAT provider whose adverts briefly lapse) without ever claiming a
/// model is *serveable* — the catalog is a hint, and on-demand resolution is the source of truth.
struct ModelStickyCache {
    seen: std::sync::Mutex<std::collections::HashMap<String, std::time::Instant>>,
    ttl: Duration,
}

impl ModelStickyCache {
    fn new(ttl: Duration) -> Self {
        Self { seen: std::sync::Mutex::new(std::collections::HashMap::new()), ttl }
    }

    /// Stamp each currently-live model as seen now, evict entries older than `ttl` and models their
    /// providers withdrew (`withdrawn`, none of them live), and return the sorted union of live +
    /// still-fresh models.
    fn merge(&self, live: Vec<String>, withdrawn: &[String]) -> Vec<String> {
        let now = std::time::Instant::now();
        let mut seen = self.seen.lock().unwrap();
        let live: std::collections::HashSet<String> = live.into_iter().collect();
        for m in &live {
            seen.insert(m.clone(), now);
        }
        seen.retain(|m, t| now.duration_since(*t) <= self.ttl && (live.contains(m) || !withdrawn.contains(m)));
        let mut out: Vec<String> = seen.keys().cloned().collect();
        out.sort();
        out
    }
}

/// Handle a parsed command: fetch the live model set (only when the command needs it), render
/// the reply, and apply any new session pin. Returns the assistant reply text.
async fn handle_slash(state: &AppState, skey: &str, cmd: SlashCommand) -> String {
    let known = match cmd {
        // Browse/validate against the sticky catalog so a momentary churn dip doesn't make `/models`
        // drop a live provider or `/model <id>` reject a just-flickered model.
        SlashCommand::Models(_) | SlashCommand::ModelSet(_) => browse_models(state).await,
        SlashCommand::ModelShow | SlashCommand::Help => Vec::new(),
    };
    let current = state.sessions.get(skey);
    let last_auto = state.last_auto.get(skey);
    let mut result = slash::render(&cmd, &known, current.as_deref(), last_auto.as_deref());
    if let Some(model) = result.set_model {
        // In a private swarm the choice only applies where the swarm reaches: say so now, rather
        // than letting `auto` quietly keep choosing something else.
        let node = state.node.clone();
        let candidates = tokio::task::spawn_blocking(move || node.auto_candidates(None)).await.ok().and_then(Result::ok);
        if candidates.is_some_and(|c| c.swarm_only && !is_auto_model(&model) && !pin_reachable(&c, &model)) {
            result.reply.push_str(&format!("\n\n{}", pin_outside_swarm_note(&model)));
        }
        state.sessions.set(skey, model);
    }
    result.reply
}

/// A gateway-authored assistant completion (a slash-command reply) in the OpenAI shape: a
/// buffered `chat.completion`, or a minimal SSE stream (role → content → stop → `[DONE]`) when
/// the client asked to stream. Zero `usage`; no `openhydra` telemetry block (no inference ran).
fn command_response_openai(id: &str, model: &str, created: u64, text: String, stream: bool) -> Response {
    if !stream {
        return Json(json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": text },
                "finish_reason": "stop",
            }],
            "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 },
        }))
        .into_response();
    }
    let frames = vec![
        stream_chunk(id, model, created, json!({ "role": "assistant" }), None),
        stream_chunk(id, model, created, json!({ "content": text }), None),
        stream_chunk(id, model, created, json!({}), Some("stop")),
        "[DONE]".to_string(),
    ];
    let body = tokio_stream::iter(
        frames
            .into_iter()
            .map(|d| Ok::<Event, std::convert::Infallible>(Event::default().data(d))),
    );
    Sse::new(body).into_response()
}

/// A gateway-authored assistant message (a slash-command reply) in the Anthropic Messages shape:
/// a buffered `message`, or the full SSE event sequence when the client asked to stream. The
/// streamed form keeps the canonical `message_start` → … → `message_stop` order (SDK-safe — no
/// `ping` before `message_start`). Zero `usage`.
fn command_response_anthropic(id: &str, model: &str, text: String, stream: bool) -> Response {
    if !stream {
        return Json(json!({
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{ "type": "text", "text": text }],
            "stop_reason": "end_turn",
            "stop_sequence": Value::Null,
            "usage": { "input_tokens": 0, "output_tokens": 0 },
        }))
        .into_response();
    }
    let frames: Vec<(&'static str, Value)> = vec![
        ("message_start", json!({ "type": "message_start", "message": { "id": id, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": Value::Null, "stop_sequence": Value::Null, "usage": { "input_tokens": 0, "output_tokens": 0 } } })),
        ("content_block_start", json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } })),
        ("content_block_delta", json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": text } })),
        ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
        ("message_delta", json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn", "stop_sequence": Value::Null }, "usage": { "output_tokens": 0 } })),
        ("message_stop", json!({ "type": "message_stop" })),
    ];
    let body = tokio_stream::iter(
        frames
            .into_iter()
            .map(|(n, d)| Ok::<Event, std::convert::Infallible>(ant_sse(n, d))),
    );
    Sse::new(body).into_response()
}

// ── Response builders (pure) ─────────────────────────────────────────────────

/// `usage` object: prompt tokens are the engine's count (0 if it reports none),
/// completion tokens are what the pipeline counted.
fn usage_value(summary: &ServeSummary) -> Value {
    let prompt = summary.metrics.engine.prompt_eval_count;
    let completion = summary.tokens;
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        // F-C7: saturating add (matches the saturating_sub nearby) so a bogus
        // engine count can't panic the gateway on overflow.
        "total_tokens": prompt.saturating_add(completion),
    })
}

/// The `openhydra` telemetry block: three views of one request (engine ground-truth,
/// pipeline end-to-end, and where the wall-clock went hop-by-hop).
///
/// `ttft` is the measured time to the **first delta** reaching the responder (P1 streaming): on a
/// streaming serve it's a small fraction of `wall` (the first token arrives while the rest
/// generate); on a buffered serve / legacy-fallback the whole completion lands at once, so it
/// equals `wall`. So `ttft_ms ≪ wall_ms` is also the signal that streaming actually engaged.
fn openhydra_block(summary: &ServeSummary, wall: std::time::Duration, ttft: std::time::Duration) -> Value {
    let e = &summary.metrics.engine;
    let r1 = |x: f64| (x * 10.0).round() / 10.0;
    let ms = |ns: u64| ns / 1_000_000;
    let tps = |n: u64, dur_ns: u64| if dur_ns > 0 { n as f64 / (dur_ns as f64 / 1e9) } else { 0.0 };
    // A rate over fewer than 2 tokens or under 1 ms says nothing (a 1-token reply would show as a
    // million tokens a second): reported as null.
    let rate = |n: u64, dur_ns: u64| (n >= 2 && dur_ns >= 1_000_000).then(|| r1(tps(n, dur_ns)));

    let wall_ns = wall.as_nanos() as u64;
    let provider_serve_ns = summary.metrics.provider_serve_ns;
    // On a streamed serve `proxy_roundtrip_ns` is the time to the provider's first acknowledgement
    // (sent before it generates) — already the network round trip, and shorter than the serve. On a
    // buffered serve it spans the whole serve, so the serve time comes off it.
    let net_rtt_ns = if summary.streamed {
        summary.proxy_roundtrip_ns
    } else {
        summary.proxy_roundtrip_ns.saturating_sub(provider_serve_ns)
    };
    // What's left of the wall time once discovery, the network and the provider's own serve are
    // taken off: on a buffered serve that is wall − discover − round trip; on a streamed one the
    // round trip is only the first acknowledgement, so the serve comes off too (ADVERSARIAL 10).
    let gateway_ns = wall_ns
        .saturating_sub(summary.discover_ns)
        .saturating_sub(net_rtt_ns)
        .saturating_sub(provider_serve_ns);
    let pipeline_tps = if wall_ns > 0 { summary.tokens as f64 / (wall_ns as f64 / 1e9) } else { 0.0 };

    json!({
        "tokens": summary.tokens,
        // What the provider claimed, when more than `tokens` (what this gateway pays); else null.
        "claimed_tokens": summary.claimed_tokens,
        // The bill is still being checked (the gateway's counters were busy): `tokens` is the bill
        // until then.
        "recount_pending": summary.recount_pending,
        // The authenticity tier this gateway had established for the provider that served (D2).
        "provider_authenticity": summary.authenticity.map(|t| t.label()),
        // The model's card provider couldn't serve and another provider of the same version did:
        // never silent (the app shows it under the reply).
        "card": card_fallback_value(summary),
        // `openhydra/auto`'s earlier choices that failed before answering: never silent.
        "auto_fallback": auto_fallback_value(summary),
        // Where it was served (this machine, a private swarm, the private or the public network):
        // shown under the reply, so a person always knows where their prompt went.
        "served_on": summary.served_on.key(),
        "served_on_text": summary.served_on.phrase(),
        // About this one answer (the app's "About this answer"): who answered, how it got here, its
        // receipt's number, whether its question may be replayed to check the answer, and the speed
        // this gateway measured.
        "provider": (!summary.provider.is_empty()).then(|| summary.provider.clone()),
        "route": summary.facts.route,
        "receipt": summary.facts.receipt_nonce.map(|n| json!({ "nonce": hex::encode(n) })),
        "audit_copy": summary.facts.audit_copy,
        "measured_tps": summary.facts.measured_tps_tenths.map(|t| t as f64 / 10.0),
        // What a paid answer cost from the payment channel with its provider; null when unpaid.
        "payment": payment_value(summary),
        // P4-1: the output limit its provider lowered the request's to (what its buyer may still owe
        // there), when the answer stopped at it; else null.
        "output_limit": output_limit_value(summary),
        "engine": {
            "native_tps": rate(e.eval_count, e.eval_duration_ns),
            "prefill_tps": rate(e.prompt_eval_count, e.prompt_eval_duration_ns),
            "prompt_tokens": e.prompt_eval_count,
            "load_ms": ms(e.load_duration_ns),
            "prompt_eval_ms": ms(e.prompt_eval_duration_ns),
            "eval_ms": ms(e.eval_duration_ns),
            "engine_total_ms": ms(e.total_duration_ns),
        },
        "pipeline": {
            "pipeline_tps": r1(pipeline_tps),
            "wall_ms": ms(wall_ns),
            "overhead_ms": ms(wall_ns.saturating_sub(e.total_duration_ns)),
            // P1 streaming: the real time to the first delta (≪ wall when streaming engaged).
            "ttft_ms": ms((ttft.as_nanos() as u64).min(wall_ns)),
        },
        "hops_ms": {
            "discover": ms(summary.discover_ns),
            "proxy_roundtrip": ms(summary.proxy_roundtrip_ns),
            "provider_serve": ms(provider_serve_ns),
            "network_rtt": ms(net_rtt_ns),
            "gateway_overhead": ms(gateway_ns),
        },
    })
}

/// One streaming `chat.completion.chunk` carrying an arbitrary `delta`.
fn stream_chunk(id: &str, model: &str, created: u64, delta: Value, finish: Option<&str>) -> String {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
    })
    .to_string()
}

/// The OpenAI `finish_reason` of a completion: `"tool_calls"` when the model requested tools,
/// `"length"` when it was cut short (the engine reached its token limit, or the provider stopped it:
/// out of credit, or a stall it took for the client leaving), else `"stop"`.
fn finish_reason(summary: &ServeSummary) -> &'static str {
    if !summary.tool_calls.is_empty() {
        "tool_calls"
    } else if summary.metrics.stopped || summary.metrics.hit_token_limit {
        "length"
    } else {
        "stop"
    }
}

/// The non-streaming `chat.completion` object. When the model requested tool calls, the
/// assistant message carries `tool_calls` with `content: null` and `finish_reason` is
/// `"tool_calls"` (the OpenAI shape a coding agent expects); otherwise it carries the
/// generated text and finishes `"stop"`.
fn completion_object(
    id: &str,
    model: &str,
    created: u64,
    content: &str,
    summary: &ServeSummary,
    wall: std::time::Duration,
    ttft: std::time::Duration,
) -> Value {
    let (message, finish) = if summary.tool_calls.is_empty() {
        (json!({ "role": "assistant", "content": content }), finish_reason(summary))
    } else {
        (
            json!({ "role": "assistant", "content": Value::Null, "tool_calls": summary.tool_calls }),
            "tool_calls",
        )
    };
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish,
        }],
        "usage": usage_value(summary),
        "openhydra": openhydra_block(summary, wall, ttft),
    })
}

// ── Handler ──────────────────────────────────────────────────────────────────

/// Spawn the blocking `complete` on a plain OS thread, returning the event channel and the
/// start instant. The worker forwards each delta, then a terminal `Done`/`Error`.
#[allow(clippy::too_many_arguments)]
/// Most tool calls passed on from one reply, and their largest combined argument size.
const MAX_TOOL_CALLS: usize = 64;
const MAX_TOOL_CALL_BYTES: usize = 256 * 1024;

/// The names of the tools a request offered (OpenAI shape: `{"type":"function","function":{"name":…}}`).
fn offered_tool_names(tools: &[Value]) -> std::collections::HashSet<String> {
    tools
        .iter()
        .filter_map(|t| t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str))
        .map(str::to_string)
        .collect()
}

/// Keep only the tool calls a client can safely act on. The provider is a stranger on the network,
/// and a coding tool runs whatever calls it is handed, so a call is kept only if it names a tool
/// the request offered and its arguments are a JSON object (empty means `{}`); at most
/// [`MAX_TOOL_CALLS`] calls and [`MAX_TOOL_CALL_BYTES`] of arguments. Returns the kept calls and
/// how many were dropped.
fn filter_tool_calls(
    calls: Vec<ToolCall>,
    offered: &std::collections::HashSet<String>,
) -> (Vec<ToolCall>, usize) {
    let total = calls.len();
    let mut kept = Vec::new();
    let mut bytes = 0usize;
    for mut c in calls {
        if kept.len() >= MAX_TOOL_CALLS || !offered.contains(&c.function.name) {
            continue;
        }
        if c.function.arguments.trim().is_empty() {
            c.function.arguments = "{}".into();
        }
        let is_object = serde_json::from_str::<Value>(&c.function.arguments).map(|v| v.is_object()).unwrap_or(false);
        if !is_object || bytes + c.function.arguments.len() > MAX_TOOL_CALL_BYTES {
            continue;
        }
        bytes += c.function.arguments.len();
        kept.push(c);
    }
    let dropped = total - kept.len();
    (kept, dropped)
}

/// One model for the worker to try: the model, the providers it may go to (`None`: any), and
/// whether that is this machine's own provider alone (`auto`'s own-machine step).
type WorkerChoice = (String, Option<std::collections::HashSet<String>>, bool);

#[allow(clippy::too_many_arguments)]
fn spawn_worker(
    node: Arc<ConsumerNode>,
    first: WorkerChoice,
    next: Vec<WorkerChoice>,
    messages: Vec<ChatMessage>,
    max_tokens: Option<u32>,
    temperature: Option<f64>,
    tools: Vec<Value>,
    think: Option<bool>,
    min_authenticity: Option<openhydra_protocol::trust::AuthenticityTier>,
    fallback: Option<crate::cards::CardFallback>,
    whole: bool,
    avoid: std::collections::HashSet<String>,
    gen_permit: OwnedSemaphorePermit,
    remember: Option<(Arc<SessionModels>, String)>,
    // The request is for this computer only ([`HERE_HEADER`]).
    here: bool,
) -> (
    EventRx,
    std::time::Instant,
) {
    let (tx, rx) = tokio::sync::mpsc::channel::<GatewayEvent>(STREAM_BACKLOG);
    let started = std::time::Instant::now();
    std::thread::spawn(move || {
        // Hold the global generation permit (G3b) for the worker's whole lifetime; it is
        // released when this thread exits, freeing the slot for the next completion.
        let _gen_permit = gen_permit;
        // Set once the client is gone (its receiver dropped): the serve stops reading, closes the
        // stream and pays for what was read, instead of reading (and paying for) the rest (S8).
        let gone = std::sync::atomic::AtomicBool::new(false);
        let on_delta = |d: &str| {
            if tx.blocking_send(GatewayEvent::Delta(d.to_string())).is_err() {
                gone.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        };
        // Or gone before any delta (during discovery or prefill): its receiver is already dropped.
        let cancel = || gone.load(std::sync::atomic::Ordering::Relaxed) || tx.is_closed();
        let offered = offered_tool_names(&tools);
        // `openhydra/auto`'s choices in order: the next is tried only when one failed before any
        // text reached the client (nothing can be taken back once it has), and the client is still
        // there. A named model, a pin or a card has no next choice.
        let mut skipped: Vec<(String, String)> = Vec::new();
        let mut choices = std::iter::once(first).chain(next).peekable();
        // P7-1: the receipt number of a paid answer, said once before its text.
        let said = std::cell::Cell::new(None);
        while let Some((model, only, own_machine)) = choices.next() {
            let delivered = std::cell::Cell::new(false);
            let mut track = |d: &str| {
                if let Some(n) = crate::consumer::paid_answer_now().filter(|n| said.get() != Some(*n)) {
                    said.set(Some(n));
                    let _ = tx.blocking_send(GatewayEvent::PaidAnswer(n));
                }
                delivered.set(true);
                on_delta(d)
            };
            let result = node.complete_avoiding(&model, messages.clone(), max_tokens, temperature, tools.clone(), think, min_authenticity, only.as_ref(), fallback, whole, &avoid, &cancel, &mut track);
            match result {
                Ok(mut summary) => {
                    let (kept, dropped) = filter_tool_calls(std::mem::take(&mut summary.tool_calls), &offered);
                    if dropped > 0 {
                        tracing::warn!(%model, dropped, kept = kept.len(), "dropped tool calls the request didn't offer or that were malformed");
                    }
                    summary.tool_calls = kept;
                    summary.auto_skipped = std::mem::take(&mut skipped);
                    if let (Some((last_auto, key)), Some(place)) = (&remember, summary.served_on.phrase()) {
                        last_auto.set(key, auto_choice_text(&model, &place));
                    }
                    let _ = tx.blocking_send(GatewayEvent::Done(Box::new(summary)));
                    return;
                }
                Err(e) => {
                    // Held here, and this computer's own provider found the engine that had it gone
                    // (stopped, here or outside the app): the request's own answer, from the first
                    // send (18 Dec 2026: "that computer couldn't finish the answer" for about 75 s,
                    // until the provider's list caught up). An error the engine gave stays an error.
                    if here && !delivered.get() && matches!(&e, crate::adapter::AdapterError::Provider(m) if m == crate::adapter::NOT_RUNNING_THERE) {
                        let _ = tx.blocking_send(GatewayEvent::Error(not_here_words(&model), (StatusCode::SERVICE_UNAVAILABLE, "not_here"), None));
                        return;
                    }
                    let e = if own_machine { own_machine_failure(&model, e) } else { e };
                    let cancelled = cancel() || matches!(e, crate::adapter::AdapterError::Cancelled(_));
                    if let Some((next_model, _, _)) = choices.peek().filter(|_| !delivered.get() && !cancelled) {
                        tracing::warn!(%model, next = %next_model, error = %e, "openhydra/auto: choice failed before answering; trying the next");
                        skipped.push((model.clone(), e.message().to_string()));
                        if tx.blocking_send(GatewayEvent::Rerouted(next_model.clone())).is_err() {
                            return;
                        }
                        continue;
                    }
                    // Every choice failed: say what was tried before the last (review 11 Nov: only the
                    // last choice's error reached the client).
                    let text = if skipped.is_empty() {
                        failure_text(&e, &model)
                    } else {
                        let before: Vec<String> = skipped.iter().map(|(m, why)| format!("`{m}` ({why})")).collect();
                        format!("openhydra/auto tried {}, then `{model}`, and none could answer: {}", before.join(", then "), failure_text(&e, &model))
                    };
                    let _ = tx.blocking_send(GatewayEvent::Error(text, error_class(&e), error_details(&e)));
                    return;
                }
            }
        }
    });
    (rx, started)
}

/// How `/model` describes `auto`'s last choice: `` `qwen2.5-coder:1.5b` on your machine ``.
fn auto_choice_text(model: &str, place: &str) -> String {
    format!("`{model}` {place}")
}

/// What an `openhydra/auto` request that went to this machine's own provider says when that
/// provider couldn't be reached: `auto` keeps such a request on this machine (it may hold code
/// the user wouldn't send elsewhere), so the answer is how to get it served, not a raw dial error.
/// Any other error (the provider's own, its engine's, a timeout, a stalled stream) is passed on as is.
fn own_machine_failure(model: &str, e: crate::adapter::AdapterError) -> crate::adapter::AdapterError {
    use crate::adapter::AdapterError;
    // Only a dial that failed outright: a stream that stalled, was refused or lost its result did
    // reach the provider, and "check that this machine is sharing" would be wrong advice for it.
    let unreachable = match &e {
        AdapterError::Network(m) => {
            m.contains(openhydra_network::event_loop::DIAL_FAILED_UNREACHABLE)
                || m.contains(openhydra_network::event_loop::DIAL_FAILED_RELAY_LIMIT)
        }
        AdapterError::Route(_) => true,
        _ => false,
    };
    if !unreachable {
        return e;
    }
    AdapterError::Route(format!(
        "openhydra/auto picked {model} because this device serves it, but this device's own provider \
         couldn't be reached ({}). Check that this device is sharing {model} (in the app: Share; on \
         the command line: openhydra-agent provide), or name a model to send the request to the network.",
        e.message()
    ))
}

async fn chat_completions(
    State(state): State<AppState>,
    mut headers: axum::http::HeaderMap,
    body: Result<Json<ChatRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    // Malformed JSON / wrong content-type → 400, OpenAI-shaped (not axum's plain text).
    let Json(req) = match body {
        Ok(j) => j,
        Err(rej) => {
            return openai_error(StatusCode::BAD_REQUEST, &rej.body_text(), "invalid_request_error")
        }
    };
    if req.openhydra.as_ref().is_some_and(|o| o.here) {
        headers.insert(HERE_HEADER, axum::http::HeaderValue::from_static("1"));
    }
    state.metrics.incr_chat();
    if let Some(resp) = validate(&req) {
        return resp;
    }

    let id = next_id();
    let created = unix_now();
    let want_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
    let stream = req.stream;
    let skey = session_key(&headers, state.api_key.as_deref().map(String::as_str));
    // Gateway `/`-commands (`/models`, `/model <id>`, `/help`): handled here (before AUP/dispatch)
    // and answered as an ordinary assistant message — no inference, no receipt. Only a plain user
    // turn whose whole text is a recognized command is intercepted; anything else routes normally.
    if let Some(cmd) = latest_user_text(&req.messages).and_then(slash::parse) {
        let reply = handle_slash(&state, &skey, cmd).await;
        return command_response_openai(&id, &req.model, created, reply, stream);
    }
    // AUP → generation slot → model resolution (`openhydra/auto`; OpenAI stays strict) → BYOK/swarm
    // dispatch, all inside spawn_dispatch so the backstop bounds the discovery query too. A `/model`
    // session pin steers the `auto`/default case; the resolved concrete model is echoed back.
    let session_pin = state.sessions.get(&skey);
    let think = req.effective_think();
    let max_tokens = req.effective_max_tokens();
    let (model, route, rx, started) = match spawn_dispatch(
        &state,
        &headers,
        &req.model,
        false,
        session_pin.as_deref(),
        req.messages,
        max_tokens,
        req.temperature,
        req.tools,
        think,
        req.openhydra.as_ref().and_then(|o| o.fallback.clone()),
        req.openhydra.map(|o| o.avoid).unwrap_or_default(),
        !stream,
        None,
    )
    .await
    {
        Ok(v) => v,
        Err(e) => return dispatch_err_openai(e),
    };

    let served = model.clone();
    let resp = if stream {
        let wait = refusal_wait(&state, &model).await;
        openai_stream(id, model, created, want_usage, wait, rx, started, state.metrics.clone()).await
    } else {
        buffered_response(id, model, created, rx, started, state.metrics.clone()).await
    };
    with_route(resp, &served, route)
}

/// Whether a streamed request for `model` waits up to [`STREAM_REFUSAL_WAIT`] for a payment
/// refusal before its stream starts (D5): only on a gateway with payment channels, for a model
/// some provider states a price for ([`ConsumerNode::stream_waits_for_refusal`]). Every other
/// stream (a free model, a gateway without channels) starts at once, as before.
async fn refusal_wait(state: &AppState, model: &str) -> Option<Duration> {
    let node = state.node.clone();
    let m = model.to_string();
    let waits = tokio::task::spawn_blocking(move || node.stream_waits_for_refusal(&m)).await.unwrap_or(false);
    waits.then_some(STREAM_REFUSAL_WAIT)
}

/// `stream: true` on the OpenAI surface: with a `wait` ([`refusal_wait`]), a payment refusal that
/// comes within it is a 402 with an OpenAI error body ([`early_refusal`]); anything else is the
/// SSE stream ([`stream_response`]), which starts at once when there is no wait.
#[allow(clippy::too_many_arguments)]
async fn openai_stream(id: String, model: String, created: u64, want_usage: bool, wait: Option<Duration>, mut rx: EventRx, started: std::time::Instant, metrics: Arc<Metrics>) -> Response {
    match early_refusal(&mut rx, wait).await {
        Ok(first) => stream_response(id, model, created, want_usage, first, rx, started, metrics),
        Err((m, details)) => {
            metrics.record_error();
            (PAYMENT_REQUIRED.0, Json(json!({ "error": error_body(&m, PAYMENT_REQUIRED.1, details) }))).into_response()
        }
    }
}

/// `stream: true` on the Anthropic surface: as [`openai_stream`], with an Anthropic error body.
async fn anthropic_stream(id: String, model: String, wait: Option<Duration>, mut rx: EventRx, started: std::time::Instant, metrics: Arc<Metrics>) -> Response {
    match early_refusal(&mut rx, wait).await {
        Ok(first) => anthropic_stream_response(id, model, first, rx, started, metrics),
        Err((m, details)) => {
            metrics.record_error();
            anthropic_error_with(PAYMENT_REQUIRED.0, &m, PAYMENT_REQUIRED.1, details)
        }
    }
}

/// How long a streamed request's first event is waited for before its stream starts (only for a
/// priced model on a gateway with payment channels: [`refusal_wait`]), so that a payment refusal, which a provider sends at once, before serving, is answered with its own HTTP
/// status (402) and an error body, as a buffered request's is (U6). A first event that comes later,
/// or isn't a refusal, starts the stream as before; a refusal after it arrives as the stream's error
/// event, with the same `payment_required` type.
const STREAM_REFUSAL_WAIT: Duration = Duration::from_secs(2);

/// The events a stream starts with, read for up to `wait` (up to and including the first that isn't
/// `auto`'s next choice), to be sent first; or the error, when that first event is a payment
/// refusal. No wait: nothing is read, and the stream starts at once.
async fn early_refusal(rx: &mut EventRx, wait: Option<Duration>) -> Result<Vec<GatewayEvent>, (String, Option<Value>)> {
    let Some(wait) = wait else { return Ok(Vec::new()) };
    let deadline = tokio::time::Instant::now() + wait;
    let mut read = Vec::new();
    loop {
        match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(GatewayEvent::Error(m, class, details))) if class == PAYMENT_REQUIRED => return Err((m, details)),
            Ok(Some(GatewayEvent::Rerouted(m))) => read.push(GatewayEvent::Rerouted(m)),
            Ok(Some(ev)) => {
                read.push(ev);
                return Ok(read);
            }
            // Closed, or nothing yet: the stream starts with what there is.
            Ok(None) | Err(_) => return Ok(read),
        }
    }
}

/// A dispatch failure that each API surface renders in its own error shape (OpenAI vs Anthropic).
enum DispatchErr {
    /// AUP floor rejected the request.
    Aup(String),
    /// The global generation backstop (G3b) is full.
    Overloaded,
    /// A BYOK-mapped model has no resolvable API key.
    ByokKeyMissing(String),
    /// Model resolution found nothing to serve (e.g. `auto` with no live models).
    NoModels(String),
    /// The [`MIN_AUTHENTICITY_HEADER`] isn't one of `A0`–`A3`.
    BadAuthenticity,
    /// The fallback choice ([`FALLBACK_HEADER`] or `openhydra.fallback`) isn't `ask`,
    /// `same-version` or `never`.
    BadFallback,
    /// `openhydra.avoid` is too long or names something that isn't a peer id.
    BadAvoid,
    /// The request is for this computer only ([`HERE_HEADER`]) and it doesn't serve the model now.
    NotHere(String),
    /// The model is a decision model of this computer's engine: it doesn't chat (18 Dec 2026).
    Decision(String),
}

/// The request header the app's own chat sets (`1`) for a model it shows as this computer's (17 Dec
/// 2026): only this computer's own provider may answer it; when it doesn't serve the model, the
/// request fails, and never goes to another computer that announces the same name.
pub const HERE_HEADER: &str = "x-openhydra-here";

/// What a chat naming a decision model of this computer is told (18 Dec 2026): what it is, and that
/// OpenHydra can't ask it that way. True of every engine, and it names none.
pub(crate) fn decision_words(model: &str) -> String {
    format!("{model} is a decision model: it answers yes or no, picks a label or gives a score, and doesn't chat. OpenHydra can't ask it that way yet, so this request wasn't sent anywhere.")
}

/// What a request for this computer only is told when it doesn't serve the model now.
fn not_here_words(model: &str) -> String {
    format!("{model} isn't available on this device now. Start the engine that has it, and make sure sharing is on, then try again. The chat wasn't sent anywhere else.")
}

/// What a request with a bad `openhydra.avoid` is told.
pub const BAD_AVOID: &str = "openhydra.avoid must list at most 8 peer ids (libp2p peer ids)";

/// The request header a client sets to require a minimum authenticity tier (`A0`–`A3`) for its
/// request: providers below it aren't used, and a request no provider qualifies for fails saying so.
pub const MIN_AUTHENTICITY_HEADER: &str = "x-openhydra-min-authenticity";

/// `A0`…`A3` (any case) as an authenticity tier.
///
/// A3 (hardware attestation) isn't accepted yet: nothing feeds it into a provider's tier at the
/// gateway, so a floor of A3 would refuse every request (review round 4 G4-7).
pub fn parse_authenticity_tier(s: &str) -> Option<openhydra_protocol::trust::AuthenticityTier> {
    use openhydra_protocol::trust::AuthenticityTier::*;
    match s.trim().to_ascii_uppercase().as_str() {
        "A0" => Some(SelfReported),
        "A1" => Some(ReputationRedundant),
        "A2" => Some(EnergyFingerprintPossession),
        _ => None,
    }
}

/// Shared route/dispatch used by both `/v1/chat/completions` and `/v1/messages`: apply the AUP
/// floor, acquire a generation slot, **then** resolve the model and spawn the swarm (or BYOK)
/// worker. Resolution runs after the permit so the backstop bounds its (blocking) discovery query,
/// and recognises BYOK models before any swarm fallback. Returns the *resolved* model (for the
/// response echo) + the event channel + start instant, or a typed error the caller shapes.
#[allow(clippy::too_many_arguments)]
async fn spawn_dispatch(
    state: &AppState,
    headers: &axum::http::HeaderMap,
    requested_model: &str,
    fallback_unservable: bool,
    session_override: Option<&str>,
    messages: Vec<ChatMessage>,
    max_tokens: Option<u32>,
    temperature: Option<f64>,
    tools: Vec<Value>,
    think: Option<bool>,
    body_fallback: Option<String>,
    // The request's `openhydra.avoid` (only the chat completions surface takes one).
    avoid: Vec<String>,
    // Its client takes the reply whole, not streamed (#3).
    whole: bool,
    // The kind of media asked for (the image and speech routes), `None` for a chat.
    media: Option<crate::media::MediaKind>,
) -> Result<(String, Route, EventRx, std::time::Instant), DispatchErr>
{
    // AUP floor: refuse a policy-violating request before spending a discovery/route on it.
    if let AupDecision::Deny(reason) = state.aup.evaluate(&messages, max_tokens) {
        return Err(DispatchErr::Aup(reason));
    }
    // D2: the client may require a minimum authenticity tier for this request (raising, never
    // lowering, the gateway's own). Not applied to a BYOK model, which no provider of ours serves.
    let min_authenticity = match headers.get(MIN_AUTHENTICITY_HEADER) {
        None => None,
        Some(v) => match v.to_str().ok().and_then(parse_authenticity_tier) {
            Some(t) => Some(t),
            None => return Err(DispatchErr::BadAuthenticity),
        },
    };
    // What to do when a public card's provider can't serve: the header, else the request body's
    // `openhydra.fallback`, else the saved choice or the default (decided where the card is known).
    let fallback = match headers.get(FALLBACK_HEADER).map(|v| v.to_str().unwrap_or("")).map(str::to_string).or(body_fallback) {
        None => None,
        Some(v) => match crate::cards::CardFallback::parse(&v) {
            Some(c) => Some(c),
            None => return Err(DispatchErr::BadFallback),
        },
    };
    let Some(avoid) = parse_avoid(&avoid) else { return Err(DispatchErr::BadAvoid) };
    // A decision model on this computer doesn't chat: said plainly, and not looked for elsewhere.
    if !is_auto_model(requested_model) {
        let node = state.node.clone();
        let m = requested_model.to_string();
        if tokio::task::spawn_blocking(move || node.decision_here(&m)).await.unwrap_or(false) {
            return Err(DispatchErr::Decision(requested_model.to_string()));
        }
    }
    // G3b: acquire the global generation slot BEFORE any (blocking) discovery work, so the backstop
    // bounds resolution too.
    let gen_permit = match state.gen_limiter.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            state.metrics.record_rate_limited();
            return Err(DispatchErr::Overloaded);
        }
    };
    // Resolve `openhydra/auto` (and, on the Anthropic surface, an unservable id) to a concrete
    // model. BYOK-mapped ids are recognised inside `resolve_model` so they're never rewritten.
    let needs = AutoNeeds { tools: !tools.is_empty(), media };
    let (model, route, only, next) = resolve_model(state, requested_model, fallback_unservable, session_override, min_authenticity, needs)
        .await
        .map_err(DispatchErr::NoModels)?;
    // The app's chat with a model of this computer: its own provider, or nobody (17 Dec 2026).
    let here = headers.get(HERE_HEADER).is_some_and(|v| v.as_bytes() == b"1");
    let (only, next) = if here {
        let node = state.node.clone();
        let m = model.clone();
        let me = node.self_provider().map(str::to_string);
        let serves = match &me {
            Some(_) => tokio::task::spawn_blocking(move || node.serves_here(&m)).await.unwrap_or(false),
            None => false,
        };
        match me.filter(|_| serves) {
            Some(me) => (Some(std::collections::HashSet::from([me])), Vec::new()),
            None => return Err(DispatchErr::NotHere(model)),
        }
    } else {
        (only, next)
    };
    // BYOK (#34): a mapped model is served by calling the hosted backend directly, bypassing the
    // swarm. The key is the caller's `X-Provider-Api-Key` if present, else the operator's.
    let (rx, started) = if let Some(provider) = state.byok.provider_for(&model) {
        let caller_key = headers.get("x-provider-api-key").and_then(|v| v.to_str().ok());
        let key = match state.byok.resolve_key(provider, caller_key) {
            Some(k) => k,
            None => return Err(DispatchErr::ByokKeyMissing(model)),
        };
        spawn_byok_worker(
            provider,
            state.byok.base_url(provider).to_string(),
            key,
            model.clone(),
            messages,
            max_tokens,
            temperature,
            gen_permit,
        )
    } else {
        let own_machine = matches!(route, Route::Auto(AutoStep::OwnMachine, _));
        // An `auto` choice is remembered for the session once it served, for `/model` to report.
        let remember = matches!(route, Route::Auto(..)).then(|| (state.last_auto.clone(), session_key(headers, state.api_key.as_deref().map(String::as_str))));
        let first = (model.clone(), only, own_machine);
        let next = next.into_iter().map(|(m, step, only)| (m, only, step == AutoStep::OwnMachine)).collect();
        spawn_worker(state.node.clone(), first, next, messages, max_tokens, temperature, tools, think, min_authenticity, fallback, whole, avoid, gen_permit, remember, here)
    };
    Ok((model, route, rx, started))
}

/// Render a [`DispatchErr`] as an OpenAI-shaped error response.
fn dispatch_err_openai(e: DispatchErr) -> Response {
    match e {
        DispatchErr::Aup(reason) => {
            openai_error(StatusCode::BAD_REQUEST, &reason, "invalid_request_error")
        }
        DispatchErr::Overloaded => openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server at generation capacity, retry shortly",
            "server_overloaded",
        ),
        DispatchErr::ByokKeyMissing(m) => openai_error(
            StatusCode::BAD_REQUEST,
            &format!("no API key available for BYOK model '{m}'"),
            "invalid_request_error",
        ),
        DispatchErr::NoModels(m) => openai_error(StatusCode::SERVICE_UNAVAILABLE, &m, "no_provider"),
        DispatchErr::BadAuthenticity => openai_error(
            StatusCode::BAD_REQUEST,
            &format!("{MIN_AUTHENTICITY_HEADER} must be one of A0, A1, A2"),
            "invalid_request_error",
        ),
        DispatchErr::BadFallback => openai_error(
            StatusCode::BAD_REQUEST,
            &format!("{FALLBACK_HEADER} (or openhydra.fallback) must be one of ask, same-version, never"),
            "invalid_request_error",
        ),
        DispatchErr::BadAvoid => openai_error(StatusCode::BAD_REQUEST, BAD_AVOID, "invalid_request_error"),
        DispatchErr::NotHere(m) => openai_error(StatusCode::SERVICE_UNAVAILABLE, &not_here_words(&m), "not_here"),
        DispatchErr::Decision(m) => openai_error(StatusCode::BAD_REQUEST, &decision_words(&m), "invalid_request_error"),
    }
}

/// Like [`spawn_worker`] but serves a BYOK model by calling the hosted backend directly
/// (#34), translating its [`ServeOutcome`](crate::adapter::ServeOutcome) into the same
/// `GatewayEvent` stream the SSE/buffered responders consume. Runs on a plain OS thread (the
/// adapters are blocking).
#[allow(clippy::too_many_arguments)]
/// A BYOK backend as people name it, for "on Anthropic's hosted API".
fn byok_display_name(provider: ByokProvider) -> &'static str {
    match provider {
        ByokProvider::Anthropic => "Anthropic",
        ByokProvider::Gemini => "Google",
    }
}

fn spawn_byok_worker(
    provider: ByokProvider,
    base_url: String,
    key: String,
    model: String,
    messages: Vec<ChatMessage>,
    max_tokens: Option<u32>,
    temperature: Option<f64>,
    gen_permit: OwnedSemaphorePermit,
) -> (
    EventRx,
    std::time::Instant,
) {
    let (tx, rx) = tokio::sync::mpsc::channel::<GatewayEvent>(STREAM_BACKLOG);
    let started = std::time::Instant::now();
    std::thread::spawn(move || {
        // Hold the global generation permit (G3b) for the worker's whole lifetime.
        let _gen_permit = gen_permit;
        // BYOK tool-calling (forwarding `tools` to Anthropic/Gemini) is a separate follow-up;
        // the hosted adapters ignore tools today, so a mapped model serves plain text.
        let request = InferenceRequest {
            model_ref: model,
            messages,
            max_tokens,
            temperature,
            tools: Vec::new(),
            // BYOK thinking-control forwarding is a separate follow-up; hosted adapters use
            // their own defaults today.
            think: None,
            // The local gateway path does not request a deterministic serve.
            seed: None,
            stop: Default::default(),
        };
        // The client left (its channel closed): the hosted call stops too (round 8 G8-5).
        let stop = request.stop.clone();
        if tx.is_closed() {
            stop.set();
        }
        let mut on_delta = |d: &str| {
            if tx.blocking_send(GatewayEvent::Delta(d.to_string())).is_err() {
                stop.set();
            }
        };
        let result = match provider {
            ByokProvider::Anthropic => crate::live_anthropic(&base_url, &key)
                .and_then(|a| a.serve_stream(&request, &mut on_delta)),
            ByokProvider::Gemini => crate::live_gemini(&base_url, &key)
                .and_then(|a| a.serve_stream(&request, &mut on_delta)),
        };
        match result {
            Ok(outcome) => {
                let summary = ServeSummary {
                    tokens: outcome.tokens,
                    ok: outcome.done,
                    metrics: ServeMetrics {
                        engine: outcome.engine,
                        provider_serve_ns: started.elapsed().as_nanos() as u64,
                        billing: 0,
                        stopped: false,
                        hit_token_limit: outcome.hit_token_limit,
                        load: None,
                        statement: None,
                        output_limit: None,
                    },
                    discover_ns: 0,
                    proxy_roundtrip_ns: 0,
                    tool_calls: outcome.tool_calls,
                    authenticity: None,
                    streamed: false,
                    claimed_tokens: None,
                    recount_pending: false,
                    provider: String::new(),
                    served_model: String::new(),
                    card_fallback: None,
                    served_on: crate::serve::ServedOn::HostedApi(byok_display_name(provider).into()),
                    auto_skipped: Vec::new(),
                    facts: Default::default(),
                    engine_gone: false,
                };
                let _ = tx.blocking_send(GatewayEvent::Done(Box::new(summary)));
            }
            Err(e) => {
                let _ = tx.blocking_send(GatewayEvent::Error(e.to_string(), error_class(&e), error_details(&e)));
            }
        }
    });
    (rx, started)
}

/// The model name a completion's metrics are labelled by: the name it was served under, or (for a
/// serve that doesn't report one) the requested name. Never an arbitrary client string otherwise:
/// metric labels are kept for the life of the process and shown on `/metrics`.
fn served_label<'a>(summary: &'a ServeSummary, requested: &'a str) -> &'a str {
    if summary.served_model.is_empty() { requested } else { &summary.served_model }
}

/// `stream: true` → SSE. First an assistant-role chunk, then content deltas, then a
/// terminal `stop` chunk (with `usage` when requested) carrying the `openhydra` block, then
/// the OpenAI `[DONE]` sentinel. A mid-flight failure is surfaced as an error chunk.
#[allow(clippy::too_many_arguments)]
fn stream_response(
    id: String,
    model: String,
    created: u64,
    want_usage: bool,
    first: Vec<GatewayEvent>,
    rx: EventRx,
    started: std::time::Instant,
    metrics: Arc<Metrics>,
) -> Response {
    let role = {
        let data = stream_chunk(&id, &model, created, json!({ "role": "assistant" }), None);
        tokio_stream::once(Ok::<Event, std::convert::Infallible>(Event::default().data(data)))
    };
    let (id_s, mut model_s) = (id.clone(), model.clone());
    // P1 streaming: stamp the first delta so `ttft_ms` reflects real time-to-first-token — the
    // whole point of streaming is that this lands far ahead of `wall`.
    let mut ttft: Option<std::time::Duration> = None;
    // What was read before the stream started (`early_refusal`), then the rest.
    let body = tokio_stream::iter(first).chain(ReceiverStream::new(rx)).map(move |ev| {
        let data = match ev {
            // `auto`'s next choice: later chunks carry its name (an SSE comment, which clients ignore).
            GatewayEvent::Rerouted(m) => {
                model_s = m;
                return Ok::<Event, std::convert::Infallible>(Event::default().comment("openhydra/auto: next choice"));
            }
            // P7-1: a comment too, ahead of the text.
            GatewayEvent::PaidAnswer(n) => {
                return Ok::<Event, std::convert::Infallible>(Event::default().comment(format!("{PAID_ANSWER_COMMENT} {}", hex::encode(n))));
            }
            GatewayEvent::Delta(t) => {
                ttft.get_or_insert_with(|| started.elapsed());
                stream_chunk(&id_s, &model_s, created, json!({ "content": t }), None)
            }
            GatewayEvent::Done(summary) => {
                let wall = started.elapsed();
                log_completion(&summary, wall);
                metrics.record_completion(
                    summary.tokens,
                    wall,
                    summary.discover_ns,
                    summary.proxy_roundtrip_ns,
                    summary.streamed,
                );
                let e = &summary.metrics.engine;
                metrics.record_model(served_label(&summary, &model_s), &summary.provider, ttft, e.eval_count, e.eval_duration_ns);
                // Tool calls (if any) ride the final chunk's delta with finish_reason
                // "tool_calls"; a plain completion finishes "stop" with an empty delta.
                // (Incremental per-argument streaming of tool_calls is a later refinement —
                // delivered as one delta here, which OpenAI clients accumulate fine.)
                let (delta, finish) = if summary.tool_calls.is_empty() {
                    (json!({}), finish_reason(&summary))
                } else {
                    (json!({ "tool_calls": summary.tool_calls }), "tool_calls")
                };
                let mut chunk: Value =
                    serde_json::from_str(&stream_chunk(&id_s, &model_s, created, delta, Some(finish)))
                        .unwrap_or_else(|_| json!({}));
                // No delta (tool-call-only turn) → first "token" is effectively at completion.
                chunk["openhydra"] = openhydra_block(&summary, wall, ttft.unwrap_or(wall));
                if want_usage {
                    chunk["usage"] = usage_value(&summary);
                }
                chunk.to_string()
            }
            GatewayEvent::Error(m, (_, etype), details) => {
                metrics.record_error();
                json!({
                    "id": id_s, "object": "chat.completion.chunk", "created": created, "model": model_s,
                    "choices": [{ "index": 0, "delta": {}, "finish_reason": "error" }],
                    "error": error_body(&m, etype, details),
                })
                .to_string()
            }
        };
        Ok::<Event, std::convert::Infallible>(Event::default().data(data))
    });
    let done = tokio_stream::once(Ok(Event::default().data("[DONE]")));
    // Keep-alive comments (`:`) during any stall (cold-model load / prefill / a slow provider)
    // keep the connection warm so a client read-timeout can't trip mid-stream; SSE parsers ignore
    // comment lines.
    Sse::new(role.chain(body).chain(done))
        .keep_alive(KeepAlive::new().interval(KEEPALIVE_INTERVAL))
        .into_response()
}

/// `stream: false` (the OpenAI default) → collect the whole completion and return a single
/// `chat.completion` object, or a proper HTTP error if the route failed.
async fn buffered_response(
    id: String,
    mut model: String,
    created: u64,
    mut rx: EventRx,
    started: std::time::Instant,
    metrics: Arc<Metrics>,
) -> Response {
    let mut rerouted = false;
    let mut content = String::new();
    let mut outcome: Option<Result<Box<ServeSummary>, (String, ErrorClass, Option<Value>)>> = None;
    // Time the first delta even though the HTTP body is buffered: with P1 streaming the tokens
    // arrive incrementally over the channel, so this is the real generation time-to-first-token.
    let mut ttft: Option<std::time::Duration> = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            GatewayEvent::Delta(t) => {
                ttft.get_or_insert_with(|| started.elapsed());
                if content.len() + t.len() > MAX_BUFFERED_COMPLETION_BYTES {
                    outcome = Some(Err(too_large_to_buffer()));
                    break;
                }
                content.push_str(&t);
            }
            GatewayEvent::Done(s) => outcome = Some(Ok(s)),
            GatewayEvent::Error(m, class, details) => outcome = Some(Err((m, class, details))),
            // `auto`'s next choice answers: the reply carries its name.
            GatewayEvent::Rerouted(m) => {
                model = m;
                rerouted = true;
            }
            // A whole reply carries its payment in its `openhydra` block.
            GatewayEvent::PaidAnswer(_) => {}
        }
    }
    match outcome {
        Some(Ok(summary)) => {
            let wall = started.elapsed();
            log_completion(&summary, wall);
            metrics.record_completion(
                summary.tokens,
                wall,
                summary.discover_ns,
                summary.proxy_roundtrip_ns,
                summary.streamed,
            );
            let e = &summary.metrics.engine;
            metrics.record_model(served_label(&summary, &model), &summary.provider, ttft.or(Some(wall)), e.eval_count, e.eval_duration_ns);
            let resp = Json(completion_object(&id, &model, created, &content, &summary, wall, ttft.unwrap_or(wall))).into_response();
            if rerouted { mark_auto_fallback(resp, &model) } else { resp }
        }
        Some(Err((m, (status, etype), details))) => {
            metrics.record_error();
            (status, Json(json!({ "error": error_body(&m, etype, details) }))).into_response()
        }
        None => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "gateway worker produced no result",
            "internal_error",
        ),
    }
}

fn log_completion(summary: &ServeSummary, wall: std::time::Duration) {
    let eval_ns = summary.metrics.engine.eval_duration_ns;
    let native = if eval_ns > 0 {
        summary.metrics.engine.eval_count as f64 / (eval_ns as f64 / 1e9)
    } else {
        0.0
    };
    let pipeline = summary.tokens as f64 / wall.as_secs_f64().max(1e-9);
    tracing::info!(
        tokens = summary.tokens,
        native_tps = native,
        pipeline_tps = pipeline,
        wall_ms = wall.as_millis() as u64,
        provider_serve_ms = summary.metrics.provider_serve_ns / 1_000_000,
        proxy_roundtrip_ms = summary.proxy_roundtrip_ns / 1_000_000,
        "completion done"
    );
}

// ── Anthropic Messages API (`POST /v1/messages`) ─────────────────────────────
//
// A native inbound translation of Anthropic's Messages API onto the same swarm route as
// `/v1/chat/completions`, so Anthropic-SDK tools (Claude Code, etc.) plug in with only a
// `base_url` change — no LiteLLM shim. Requests are converted to the internal OpenAI-shaped
// `ChatMessage` list (system prompt, text, and full tool-use round-trip), routed via
// `spawn_dispatch`, then the response is re-shaped into Anthropic's Messages JSON (buffered)
// or its SSE event sequence (streaming).

/// Anthropic `POST /v1/messages` request fields we honour (others ignored).
#[derive(Debug, Deserialize)]
struct MessagesRequest {
    #[serde(default)]
    model: String,
    #[serde(default)]
    messages: Vec<AntMessage>,
    /// A system prompt — a bare string or an array of text blocks.
    #[serde(default)]
    system: Option<AntSystem>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    stream: bool,
    /// Anthropic tool definitions (`name` / `description` / `input_schema`).
    #[serde(default)]
    tools: Vec<AntTool>,
}

#[derive(Debug, Deserialize)]
struct AntMessage {
    role: String,
    content: AntContent,
}

/// A message's content: either a bare string or a list of typed blocks.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AntContent {
    Text(String),
    Blocks(Vec<AntBlock>),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum AntBlock {
    #[serde(rename = "text")]
    Text { #[serde(default)] text: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        #[serde(default)]
        input: Value,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        tool_use_id: String,
        #[serde(default)]
        content: AntToolResultContent,
    },
    /// Any other block kind (image, document, …) — carried so deserialization doesn't fail,
    /// but dropped in conversion (text engines can't consume it).
    #[serde(other)]
    Other,
}

/// A `tool_result` block's payload — a string, or blocks we flatten to their text.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AntToolResultContent {
    Text(String),
    Blocks(Vec<Value>),
}
impl Default for AntToolResultContent {
    fn default() -> Self {
        AntToolResultContent::Text(String::new())
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AntSystem {
    Text(String),
    Blocks(Vec<Value>),
}

#[derive(Debug, Deserialize)]
struct AntTool {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    input_schema: Value,
}

/// Flatten an Anthropic system prompt (string or text blocks) to a single string.
fn ant_system_text(sys: &AntSystem) -> String {
    match sys {
        AntSystem::Text(s) => s.clone(),
        AntSystem::Blocks(blocks) => blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join(""),
    }
}

/// Flatten a `tool_result` payload to a string (OpenAI `role:"tool"` content is text).
fn ant_tool_result_text(content: &AntToolResultContent) -> String {
    match content {
        AntToolResultContent::Text(s) => s.clone(),
        AntToolResultContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join(""),
    }
}

/// Convert an Anthropic (system, messages) pair into the internal OpenAI-shaped `ChatMessage`
/// list: the system prompt becomes a leading `system` turn; assistant `tool_use` blocks become
/// `tool_calls`; user `tool_result` blocks become `role:"tool"` messages keyed by id.
fn to_chat_messages(system: Option<&AntSystem>, messages: &[AntMessage]) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    if let Some(sys) = system {
        let s = ant_system_text(sys);
        if !s.is_empty() {
            out.push(ChatMessage::new("system", s));
        }
    }
    // A user turn made of nothing but a system turn's text, still last when the conversation ends
    // (Claude Code's environment turn after a tool result): moved into the system prompt below.
    let mut reminder_turn: Option<(usize, String)> = None;
    for m in messages {
        if m.role == "system" {
            let text = ant_text(&m.content);
            if fold_system_turn(&mut out, &text) {
                reminder_turn = out.last().map(|t| (out.len() - 1, t.content.clone()));
            }
            continue;
        }
        match &m.content {
            AntContent::Text(s) if m.role == "user" => push_user_text(&mut out, s.clone()),
            AntContent::Text(s) => out.push(ChatMessage::new(&m.role, s.clone())),
            AntContent::Blocks(blocks) if m.role == "assistant" => {
                let mut text = String::new();
                let mut tool_calls = Vec::new();
                for b in blocks {
                    match b {
                        AntBlock::Text { text: t } => text.push_str(t),
                        AntBlock::ToolUse { id, name, input } => tool_calls.push(ToolCall {
                            id: id.clone(),
                            kind: "function".to_string(),
                            function: ToolCallFunction { name: name.clone(), arguments: input.to_string() },
                        }),
                        _ => {}
                    }
                }
                out.push(ChatMessage {
                    role: "assistant".to_string(),
                    content: text,
                    tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
                    tool_call_id: None,
                    name: None,
                });
            }
            // user (or any non-assistant) turn with blocks: tool_result → `role:"tool"` messages,
            // text → a trailing user message (matching OpenAI's assistant→tool→user ordering). Its
            // text blocks are separate passages (Claude Code sends its reminders and the prompt as
            // separate blocks), so they are joined by a blank line.
            AntContent::Blocks(blocks) => {
                let mut text = String::new();
                for b in blocks {
                    match b {
                        AntBlock::Text { text: t } if t.is_empty() => {}
                        AntBlock::Text { text: t } => {
                            if !text.is_empty() {
                                text.push_str("\n\n");
                            }
                            text.push_str(t);
                        }
                        AntBlock::ToolResult { tool_use_id, content } => out.push(ChatMessage {
                            role: "tool".to_string(),
                            content: ant_tool_result_text(content),
                            tool_calls: None,
                            tool_call_id: Some(tool_use_id.clone()),
                            name: None,
                        }),
                        _ => {}
                    }
                }
                if !text.is_empty() {
                    push_user_text(&mut out, text);
                }
            }
        }
    }
    settle_reminder_turn(&mut out, reminder_turn);
    out
}

/// The text of a message's content (its text blocks joined).
fn ant_text(content: &AntContent) -> String {
    match content {
        AntContent::Text(s) => s.clone(),
        // Separate passages (Claude Code's environment block, then a reminder): a blank line between
        // them, as the user-turn blocks get, not run together.
        AntContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(|b| match b {
                AntBlock::Text { text } if !text.trim().is_empty() => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n"),
    }
}

/// A `role:"system"` turn inside `messages`. Claude Code sends one after the user's prompt
/// (environment details, reminders; seen with 2.1.327, 26 Nov), for its own models and for any
/// other id. Chat templates take a system turn only first, and passed on as a user turn it became
/// the latest thing the model was asked, after the user's own question (a 3B model then answered
/// the reminder, not the question). Before any conversation it joins the system prompt; after, it
/// goes into the user turn it follows, ahead of the user's words (where Claude Code itself puts
/// its reminders), or starts the next user turn, whose words then follow it. True when it started
/// a user turn of its own (which [`to_chat_messages`] moves to the system prompt if nothing follows).
fn fold_system_turn(out: &mut Vec<ChatMessage>, text: &str) -> bool {
    if text.trim().is_empty() {
        return false;
    }
    if out.iter().all(|m| m.role == "system") {
        match out.first_mut() {
            Some(sys) => {
                sys.content.push_str("\n\n");
                sys.content.push_str(text);
            }
            None => out.push(ChatMessage::new("system", text.to_string())),
        }
        return false;
    }
    let reminder = format!("<system-reminder>\n{text}\n</system-reminder>");
    match out.last_mut() {
        Some(last) if last.role == "user" && last.tool_calls.is_none() && last.tool_call_id.is_none() => {
            last.content = format!("{reminder}\n\n{}", last.content);
            false
        }
        _ => {
            out.push(ChatMessage::new("user", reminder));
            true
        }
    }
}

/// Move the user turn [`fold_system_turn`] started (`(index, content)`) into the system prompt
/// when it is still the conversation's last turn, unchanged: left there it would be the latest
/// thing the model was asked, and a small model answers it instead of carrying on with the tool
/// result before it (review 26 Nov, round 2).
fn settle_reminder_turn(out: &mut Vec<ChatMessage>, reminder_turn: Option<(usize, String)>) {
    let Some((i, content)) = reminder_turn else { return };
    if i + 1 != out.len() || out[i].content != content {
        return;
    }
    out.pop();
    let text = content
        .strip_prefix("<system-reminder>\n")
        .and_then(|c| c.strip_suffix("\n</system-reminder>"))
        .unwrap_or(&content)
        .to_string();
    match out.first_mut() {
        Some(sys) if sys.role == "system" => {
            sys.content.push_str("\n\n");
            sys.content.push_str(&text);
        }
        _ => out.insert(0, ChatMessage::new("system", text)),
    }
}

/// Add user text, joining it to a plain user turn just before (two user turns in a row are one to
/// Anthropic's API, and some chat templates refuse them).
fn push_user_text(out: &mut Vec<ChatMessage>, text: String) {
    match out.last_mut() {
        Some(last) if last.role == "user" && last.tool_calls.is_none() && last.tool_call_id.is_none() => {
            last.content.push_str("\n\n");
            last.content.push_str(&text);
        }
        _ => out.push(ChatMessage::new("user", text)),
    }
}

/// Anthropic tool defs → OpenAI `tools` (the shape the engine already forwards).
fn to_openai_tools(tools: &[AntTool]) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description.clone().unwrap_or_default(),
                    "parameters": t.input_schema,
                }
            })
        })
        .collect()
}

static MSG_COUNTER: AtomicU64 = AtomicU64::new(1);
fn next_msg_id() -> String {
    format!("msg_{}", MSG_COUNTER.fetch_add(1, Ordering::Relaxed))
}

/// An Anthropic-shaped error response: `{ "type":"error", "error": { type, message } }`.
fn anthropic_error(status: StatusCode, message: &str, etype: &str) -> Response {
    (status, Json(json!({ "type": "error", "error": { "type": etype, "message": message } })))
        .into_response()
}

/// An Anthropic-shaped error with the details a client can act on ([`error_details`]).
fn anthropic_error_with(status: StatusCode, message: &str, etype: &str, details: Option<Value>) -> Response {
    (status, Json(anthropic_error_value(message, etype, details))).into_response()
}

fn anthropic_error_value(message: &str, etype: &str, details: Option<Value>) -> Value {
    let mut v = json!({ "type": "error", "error": { "type": etype, "message": message } });
    if let Some(d) = details {
        v["error"]["openhydra"] = d;
    }
    v
}

fn dispatch_err_anthropic(e: DispatchErr) -> Response {
    match e {
        DispatchErr::Aup(reason) => anthropic_error(StatusCode::BAD_REQUEST, &reason, "invalid_request_error"),
        DispatchErr::Overloaded => anthropic_error(
            StatusCode::from_u16(529).unwrap_or(StatusCode::SERVICE_UNAVAILABLE),
            "server at generation capacity, retry shortly",
            "overloaded_error",
        ),
        DispatchErr::ByokKeyMissing(m) => anthropic_error(
            StatusCode::BAD_REQUEST,
            &format!("no API key available for BYOK model '{m}'"),
            "invalid_request_error",
        ),
        DispatchErr::NoModels(m) => anthropic_error(StatusCode::SERVICE_UNAVAILABLE, &m, "api_error"),
        DispatchErr::BadAuthenticity => anthropic_error(
            StatusCode::BAD_REQUEST,
            &format!("{MIN_AUTHENTICITY_HEADER} must be one of A0, A1, A2"),
            "invalid_request_error",
        ),
        DispatchErr::BadFallback => anthropic_error(
            StatusCode::BAD_REQUEST,
            &format!("{FALLBACK_HEADER} must be one of ask, same-version, never"),
            "invalid_request_error",
        ),
        DispatchErr::BadAvoid => anthropic_error(StatusCode::BAD_REQUEST, BAD_AVOID, "invalid_request_error"),
        DispatchErr::NotHere(m) => anthropic_error(StatusCode::SERVICE_UNAVAILABLE, &not_here_words(&m), "api_error"),
        DispatchErr::Decision(m) => anthropic_error(StatusCode::BAD_REQUEST, &decision_words(&m), "invalid_request_error"),
    }
}

/// The final Anthropic `message` object: text block + one `tool_use` block per tool call.
fn anthropic_message_object(id: &str, model: &str, content: &str, summary: &ServeSummary) -> Value {
    let mut blocks: Vec<Value> = Vec::new();
    if !content.is_empty() {
        blocks.push(json!({ "type": "text", "text": content }));
    }
    for tc in &summary.tool_calls {
        let input: Value = serde_json::from_str(&tc.function.arguments).unwrap_or_else(|_| json!({}));
        blocks.push(json!({ "type": "tool_use", "id": tc.id, "name": tc.function.name, "input": input }));
    }
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": anthropic_stop_reason(summary),
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": summary.metrics.engine.prompt_eval_count,
            "output_tokens": summary.tokens,
        },
        "openhydra": anthropic_openhydra(summary),
    })
}

/// Anthropic's `stop_reason` for a completion ([`finish_reason`] in its words).
fn anthropic_stop_reason(summary: &ServeSummary) -> &'static str {
    match finish_reason(summary) {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    }
}

/// The OpenHydra fields an Anthropic-shaped reply carries (clients ignore unknown fields): the tier
/// the serving provider was verified at, as on the OpenAI surface (review round 4 G4-10).
fn anthropic_openhydra(summary: &ServeSummary) -> Value {
    json!({
        "provider_authenticity": summary.authenticity.map(|t| t.label()),
        "served_on": summary.served_on.key(),
        "served_on_text": summary.served_on.phrase(),
        // As on the OpenAI surface: a fallback is never silent, whichever API asked.
        "card": card_fallback_value(summary),
        "auto_fallback": auto_fallback_value(summary),
        // As on the OpenAI surface: what a paid answer cost, and the limit it was cut short at.
        "payment": payment_value(summary),
        "output_limit": output_limit_value(summary),
    })
}

/// Fix round 9 (P4-1): the output limit the provider lowered a priced answer's to, so its worst case
/// fits what its buyer may still owe there, when the answer stopped at it (`finish_reason` "length");
/// null otherwise, and for an answer that ended on its own before it. Only said, never billed by.
fn output_limit_value(summary: &ServeSummary) -> Value {
    match summary.metrics.output_limit {
        Some(limit) if summary.tool_calls.is_empty() && finish_reason(summary) == "length" => json!(limit),
        _ => Value::Null,
    }
}

/// A paid answer's charge (U1, devnet test 23 Dec: the charge counted the input, which in a chat
/// is the whole conversation, while the reply showed only the output): `state` `charged` with the
/// exact charge, the tokens it is for and the price; `pending` while the bill is still being checked
/// (the charge is then on the answer's receipt, `GET /status` → `transfers.answers`, once known);
/// null for an answer settled in credit.
fn payment_value(summary: &ServeSummary) -> Value {
    match &summary.facts.payment {
        Some(p) => {
            let mut v = json!({
                "state": "charged",
                "asset": "USDC",
                "charge_micros": p.charge_micros,
                "input_tokens": p.input_tokens,
                "output_tokens": p.output_tokens,
                "price": { "unit": "usdc_micros_per_mtok", "input": p.in_per_mtok_micros, "output": p.out_per_mtok_micros },
                "provider": p.provider,
                "channel": (!p.channel.is_empty()).then(|| p.channel.clone()),
            });
            // P7-1: its prompt charged at its bound (no count of the engine's came): said, when so.
            if p.input_at_bound {
                v["input_at_bound"] = json!(true);
            }
            v
        }
        None if summary.facts.payment_pending => json!({ "state": "pending", "asset": "USDC" }),
        None => Value::Null,
    }
}

/// A card's provider couldn't serve and another provider of the same version did; else null.
fn card_fallback_value(summary: &ServeSummary) -> Value {
    summary.card_fallback.as_ref().map(|reason| json!({ "fell_back": true, "reason": reason })).unwrap_or(Value::Null)
}

/// `openhydra/auto`'s earlier choices that failed before answering, and the line about them; else null.
fn auto_fallback_value(summary: &ServeSummary) -> Value {
    if summary.auto_skipped.is_empty() {
        return Value::Null;
    }
    json!({
        "tried": summary.auto_skipped.iter().map(|(m, why)| json!({ "model": m, "error": why })).collect::<Vec<_>>(),
        "text": auto_fallback_text(&summary.auto_skipped),
    })
}

async fn messages(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    body: Result<Json<MessagesRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(rej) => {
            return anthropic_error(StatusCode::BAD_REQUEST, &rej.body_text(), "invalid_request_error")
        }
    };
    state.metrics.incr_chat();
    if req.model.trim().is_empty() {
        return anthropic_error(StatusCode::BAD_REQUEST, "missing required field: model", "invalid_request_error");
    }
    if req.messages.is_empty() {
        return anthropic_error(StatusCode::BAD_REQUEST, "missing or empty field: messages", "invalid_request_error");
    }
    if req.max_tokens == Some(0) {
        return anthropic_error(StatusCode::BAD_REQUEST, "max_tokens must be at least 1", "invalid_request_error");
    }

    let id = next_msg_id();
    let stream = req.stream;
    let skey = session_key(&headers, state.api_key.as_deref().map(String::as_str));
    // Gateway `/`-commands work through Claude Code too (before dispatch; answered as an assistant
    // message). Only a plain-text user turn whose whole content is a command is intercepted.
    if let Some(cmd) = latest_ant_user_text(&req.messages).and_then(|t| slash::parse(&t)) {
        let reply = handle_slash(&state, &skey, cmd).await;
        return command_response_anthropic(&id, &req.model, reply, stream);
    }
    let messages = to_chat_messages(req.system.as_ref(), &req.messages);
    let tools = to_openai_tools(&req.tools);
    // Bridge Claude Code: on this Anthropic surface an unservable id (e.g. the `claude-*` id Claude
    // Code insists on) routes to a live model; `openhydra/auto`, served, and BYOK models resolve as
    // usual. A `/model` session pin steers that bridged/`auto` case. All inside spawn_dispatch (the
    // permit bounds the discovery query). Resolved model echoed back in the response.
    let session_pin = state.sessions.get(&skey);
    let (model, route, rx, started) = match spawn_dispatch(
        &state,
        &headers,
        &req.model,
        true,
        session_pin.as_deref(),
        messages,
        req.max_tokens,
        req.temperature,
        tools,
        // Anthropic-surface thinking control (`thinking:{type}`) mapping is a separate
        // follow-up; the OpenAI surface carries the Ollama-native `think` switch today.
        None,
        // The Anthropic surface takes the fallback choice from the header only.
        None,
        Vec::new(),
        !stream,
        None,
    )
    .await
    {
        Ok(v) => v,
        Err(e) => return dispatch_err_anthropic(e),
    };

    let served = model.clone();
    let resp = if stream {
        let wait = refusal_wait(&state, &model).await;
        anthropic_stream(id, model, wait, rx, started, state.metrics.clone()).await
    } else {
        anthropic_buffered_response(id, model, rx, started, state.metrics.clone()).await
    };
    with_route(resp, &served, route)
}

async fn anthropic_buffered_response(
    id: String,
    mut model: String,
    mut rx: EventRx,
    started: std::time::Instant,
    metrics: Arc<Metrics>,
) -> Response {
    let mut rerouted = false;
    let mut content = String::new();
    let mut ttft: Option<std::time::Duration> = None;
    let mut outcome: Option<Result<Box<ServeSummary>, (String, ErrorClass, Option<Value>)>> = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            GatewayEvent::Delta(t) => {
                ttft.get_or_insert_with(|| started.elapsed());
                if content.len() + t.len() > MAX_BUFFERED_COMPLETION_BYTES {
                    outcome = Some(Err(too_large_to_buffer()));
                    break;
                }
                content.push_str(&t);
            }
            GatewayEvent::Done(s) => outcome = Some(Ok(s)),
            GatewayEvent::Error(m, class, details) => outcome = Some(Err((m, class, details))),
            // `auto`'s next choice answers: the reply carries its name.
            GatewayEvent::Rerouted(m) => {
                model = m;
                rerouted = true;
            }
            // A whole reply carries its payment in its `openhydra` block.
            GatewayEvent::PaidAnswer(_) => {}
        }
    }
    match outcome {
        Some(Ok(summary)) => {
            let wall = started.elapsed();
            log_completion(&summary, wall);
            metrics.record_completion(summary.tokens, wall, summary.discover_ns, summary.proxy_roundtrip_ns, summary.streamed);
            let e = &summary.metrics.engine;
            metrics.record_model(served_label(&summary, &model), &summary.provider, ttft.or(Some(wall)), e.eval_count, e.eval_duration_ns);
            let resp = Json(anthropic_message_object(&id, &model, &content, &summary)).into_response();
            if rerouted { mark_auto_fallback(resp, &model) } else { resp }
        }
        Some(Err((m, (status, etype), details))) => {
            metrics.record_error();
            anthropic_error_with(status, &m, anthropic_type(etype, &details), details)
        }
        None => anthropic_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "gateway worker produced no result",
            "api_error",
        ),
    }
}

/// One named Anthropic SSE event.
fn ant_sse(name: &str, data: Value) -> Event {
    Event::default().event(name).data(data.to_string())
}

/// Translate the internal `GatewayEvent` stream into Anthropic's SSE event sequence
/// (`message_start` → `content_block_start` → `content_block_delta`* → `content_block_stop`
/// → `message_delta` → `message_stop`). A worker task fans one `Done` out into the several
/// terminal events Anthropic expects; tool calls become extra `tool_use` blocks.
fn anthropic_stream_response(
    id: String,
    model: String,
    first: Vec<GatewayEvent>,
    rx: EventRx,
    started: std::time::Instant,
    metrics: Arc<Metrics>,
) -> Response {
    // The worker emits `(event_name, json)` frames; convert to axum SSE `Event` only at the boundary
    // so the translation logic stays unit-testable without axum.
    let (etx, erx) = tokio::sync::mpsc::channel::<(&'static str, Value)>(STREAM_BACKLOG);
    tokio::spawn(anthropic_stream_worker(id, model, first, rx, started, metrics, etx));
    let body = ReceiverStream::new(erx)
        .map(|(name, data)| Ok::<Event, std::convert::Infallible>(ant_sse(name, data)));
    Sse::new(body)
        .keep_alive(KeepAlive::new().interval(KEEPALIVE_INTERVAL))
        .into_response()
}

/// Translate the internal `GatewayEvent` stream into ordered Anthropic SSE frames sent to `out`.
/// Peeks the first frame: an immediate error yields a single `error` frame with no message
/// envelope; otherwise `message_start` → `content_block_start` → deltas → `content_block_stop`
/// → (tool blocks) → `message_delta` → `message_stop`. Factored out so it's testable without axum.
async fn anthropic_stream_worker(
    id: String,
    model: String,
    first: Vec<GatewayEvent>,
    mut rx: EventRx,
    started: std::time::Instant,
    metrics: Arc<Metrics>,
    out: tokio::sync::mpsc::Sender<(&'static str, Value)>,
) {
    // Wait for the first frame before committing to a message envelope. If the generation errors
    // before producing anything, emit ONLY a clean `error` frame. The pre-first-frame gap is kept
    // warm by the SSE comment keep-alive on the response — NO native `ping` here, because a `ping`
    // before `message_start` makes the official Anthropic SDK `.stream()` accumulator raise
    // "Unexpected event order, got ping before message_start" and abort.
    // The client leaving (the SSE body dropped, so `out` closes) ends the worker, which drops `rx`:
    // the serve then sees its client gone, stops reading and settles for what was read (S8; review
    // round 4 M1). Watched while waiting too, so a client that leaves during prefill is seen.
    // `auto`'s next choice, when its first failed before answering, comes before any frame: the
    // message carries its name.
    let mut model = model;
    // What the handler read before the stream started (`early_refusal`) comes first.
    let mut pending = std::collections::VecDeque::from(first);
    let first = loop {
        let f = match pending.pop_front() {
            Some(ev) => Some(ev),
            None => tokio::select! {
                f = rx.recv() => f,
                _ = out.closed() => return,
            },
        };
        match f {
            Some(GatewayEvent::Rerouted(m)) => model = m,
            // Anthropic's stream has no place for it: its last event carries the payment.
            Some(GatewayEvent::PaidAnswer(_)) => {}
            other => break other,
        }
    };
    let first = match first {
        Some(GatewayEvent::Error(m, (_, etype), details)) => {
            metrics.record_error();
            let _ = out.send(("error", anthropic_error_value(&m, anthropic_type(etype, &details), details))).await;
            return;
        }
        Some(ev) => ev, // a Delta or Done — the message really started
        None => return, // stream closed with nothing
    };
    if out.send((
        "message_start",
        json!({
            "type": "message_start",
            "message": {
                "id": id, "type": "message", "role": "assistant", "model": model,
                "content": [], "stop_reason": Value::Null, "stop_sequence": Value::Null,
                "usage": { "input_tokens": 0, "output_tokens": 0 },
            }
        }),
    )).await.is_err() {
        return;
    }
    if out.send((
        "content_block_start",
        json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } }),
    )).await.is_err() {
        return;
    }
    // Process the first frame, then drain the rest. A native `ping` is emitted only on a mid-content
    // stall — i.e. AFTER `message_start` (canonical + SDK-safe); `biased` makes a ready frame win, so
    // pings never appear once tokens are flowing.
    let mut ev = first;
    // Time to the first token, for the per-model metrics (the chat endpoint records the same).
    let mut ttft: Option<std::time::Duration> = None;
    'drain: loop {
        match ev {
            // Only ever sent before the first frame (handled above); the receipt number has no place.
            GatewayEvent::Rerouted(_) | GatewayEvent::PaidAnswer(_) => {}
            GatewayEvent::Delta(t) => {
                ttft.get_or_insert_with(|| started.elapsed());
                if out.send((
                    "content_block_delta",
                    json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": t } }),
                )).await.is_err() {
                    return;
                }
            }
            GatewayEvent::Done(summary) => {
                let wall = started.elapsed();
                log_completion(&summary, wall);
                metrics.record_completion(summary.tokens, wall, summary.discover_ns, summary.proxy_roundtrip_ns, summary.streamed);
                let e = &summary.metrics.engine;
                metrics.record_model(served_label(&summary, &model), &summary.provider, ttft.or(Some(wall)), e.eval_count, e.eval_duration_ns);
                if out.send(("content_block_stop", json!({ "type": "content_block_stop", "index": 0 }))).await.is_err() {
                    return;
                }
                // Each tool call → a `tool_use` block whose arguments stream as one
                // `input_json_delta` (clients accumulate + parse it).
                for (i, tc) in summary.tool_calls.iter().enumerate() {
                    let idx = i + 1;
                    if out.send((
                        "content_block_start",
                        json!({ "type": "content_block_start", "index": idx, "content_block": { "type": "tool_use", "id": tc.id, "name": tc.function.name, "input": {} } }),
                    )).await.is_err() {
                        return;
                    }
                    if out.send((
                        "content_block_delta",
                        json!({ "type": "content_block_delta", "index": idx, "delta": { "type": "input_json_delta", "partial_json": tc.function.arguments } }),
                    )).await.is_err() {
                        return;
                    }
                    if out.send(("content_block_stop", json!({ "type": "content_block_stop", "index": idx }))).await.is_err() {
                        return;
                    }
                }
                if out.send((
                    "message_delta",
                    json!({ "type": "message_delta", "delta": { "stop_reason": anthropic_stop_reason(&summary), "stop_sequence": Value::Null }, "usage": { "output_tokens": summary.tokens }, "openhydra": anthropic_openhydra(&summary) }),
                )).await.is_err() {
                    return;
                }
                if out.send(("message_stop", json!({ "type": "message_stop" }))).await.is_err() {
                    return;
                }
                break 'drain;
            }
            GatewayEvent::Error(m, (_, etype), details) => {
                metrics.record_error();
                if out.send(("error", anthropic_error_value(&m, anthropic_type(etype, &details), details))).await.is_err() {
                    return;
                }
                break 'drain;
            }
        }
        // Await the next frame; emit a `ping` on a mid-content stall (biased → a ready frame wins,
        // so no ping once tokens are flowing). Only reached after a `Delta` (Done/Error broke).
        ev = loop {
            if let Some(ev) = pending.pop_front() {
                break ev;
            }
            tokio::select! {
                biased;
                f = rx.recv() => match f {
                    Some(e) => break e,
                    None => break 'drain, // channel closed without a terminal frame (defensive)
                },
                _ = out.closed() => return,
                _ = tokio::time::sleep(PING_INTERVAL) => {
                    if out.send(("ping", json!({ "type": "ping" }))).await.is_err() {
                        return;
                    }
                }
            }
        };
    }
}

/// `GET /v1/models` — the models this gateway currently knows a provider for (PEX-learned
/// / discovered). Dynamic in a decentralized swarm: empty until gossip arrives, then grows
/// as providers announce. The blocking swarm query runs on a plain OS thread (same reason
/// as `complete` — `blocking_send` needs a non-tokio context).
async fn list_models(State(state): State<AppState>) -> Response {
    state.metrics.incr_models();
    // The sticky browse set (live models, smoothed over transient churn). Routing stays on the live
    // set elsewhere — a listed-but-currently-unserved model resolves on-demand or falls back.
    let models = browse_models(&state).await;
    let mut data: Vec<Value> = Vec::new();
    // Advertise the `openhydra/auto` meta-model first, but only when at least one concrete
    // model can currently back it (else clients would pick a model that can't route).
    if !models.is_empty() {
        data.push(json!({ "id": AUTO_MODEL_ID, "object": "model", "created": 0, "owned_by": "openhydra" }));
    }
    // A model some provider states a price for carries the lowest one (per token, in USDC, as text,
    // the way API catalogues write it). Only what is already known: listing models asks nobody.
    let prices = state.node.price_list();
    // P4-6 (devnet run, 24 Dec): as `/v1/openhydra/prices` says it, not "not-live" always.
    let settlement = settlement_word(&state.node);
    data.extend(models.iter().map(|m| {
        let mut entry = json!({ "id": m, "object": "model", "created": 0, "owned_by": "openhydra" });
        if let Some((_, q)) = prices.get(m).and_then(|o| o.first()) {
            entry["pricing"] = model_pricing(q.price, settlement);
        }
        entry
    }));
    Json(json!({ "object": "list", "data": data })).into_response()
}

/// Constant-time byte comparison — avoids leaking the API key length/prefix via timing.
fn constant_time_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Is `origin` (a browser's `Origin` header) a page served from this machine's loopback?
fn is_loopback_origin(origin: &str) -> bool {
    let Some(rest) = origin.strip_prefix("http://").or_else(|| origin.strip_prefix("https://")) else {
        return false;
    };
    let host = rest.split('/').next().unwrap_or("");
    let name = match host.rsplit_once(':') {
        Some((n, p)) if !p.contains(']') && p.parse::<u16>().is_ok() => n,
        _ => host,
    };
    name == "127.0.0.1" || name == "[::1]" || name.eq_ignore_ascii_case("localhost")
}

/// Auth middleware for `/v1/*`: when an API key is configured, require a matching
/// `Authorization: Bearer <key>` (or `x-api-key`). Without one (a loopback CLI gateway), refuse
/// requests a web page sends: a browser always names the page's `Origin`, coding tools send none, so
/// a site the user visits can't spend their credit through the open gateway. (With a key, a page
/// can't present it: a cross-site request with that header needs CORS, which the gateway never
/// grants.)
async fn require_api_key(State(state): State<AppState>, req: Request, next: Next) -> Response {
    if state.api_key.is_none() {
        if let Some(origin) = req.headers().get(axum::http::header::ORIGIN) {
            let origin = origin.to_str().unwrap_or("");
            if !is_loopback_origin(origin) {
                tracing::warn!(origin = %origin.escape_debug(), "refused a browser request from another site");
                return openai_error(
                    StatusCode::FORBIDDEN,
                    "requests from web pages are refused; this gateway serves local programs",
                    "forbidden",
                );
            }
        }
    }
    if let Some(key) = &state.api_key {
        // Accept OpenAI-style `Authorization: Bearer <key>` and Anthropic-style `x-api-key: <key>`
        // (so `/v1/messages` clients like Claude Code authenticate with their native header). Either
        // one carrying the key will do: Claude Code sends both when an `ANTHROPIC_AUTH_TOKEN` is set
        // beside our `ANTHROPIC_API_KEY`, and which of a shell-exported token and the one Connect
        // writes to settings.json wins was seen both ways (Claude Code 2.1.327, 26 Nov), so either
        // header can be another service's token while the other is ours.
        let headers = req.headers();
        let bearer = headers
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "));
        let x_api_key = headers.get("x-api-key").and_then(|v| v.to_str().ok());
        let ok = [bearer, x_api_key].into_iter().flatten().any(|t| constant_time_eq(t, key));
        if !ok {
            return openai_error(
                StatusCode::UNAUTHORIZED,
                "missing or invalid API key",
                "invalid_request_error",
            );
        }
    }
    next.run(req).await
}

/// The client identity to rate-limit by — most-unforgeable first: the operator-issued API
/// key (validated by `require_api_key` upstream) → the socket peer IP → a trusted-proxy
/// `X-Forwarded-For`. The raw XFF header is client-spoofable, so it is honored only when
/// `trusted_proxy` is set; otherwise an attacker could forge a fresh identity per request.
fn rate_limit_identity(state: &AppState, peer: SocketAddr, req: &Request) -> String {
    // `require_api_key` runs first (it is the outer layer), so with a key configured every request
    // here presented that one key, and the address tells its holders apart (one key shared by a
    // team's machines must not share one bucket; review 26 Nov, round 2). Not the raw Bearer: a
    // request is let in with our key in `x-api-key` and anything at all as its Bearer, so keying by
    // the Bearer let a client pick a fresh identity (and fresh limits) per request (round 1).
    let ip = client_ip(state, peer, req);
    if state.api_key.is_some() {
        return format!("key|ip:{ip}");
    }
    format!("ip:{ip}")
}

/// The client's address for rate limiting: the socket peer, or behind a trusted proxy the address
/// that proxy recorded.
fn client_ip(state: &AppState, peer: SocketAddr, req: &Request) -> String {
    if state.trusted_proxy {
        // G3c: take the RIGHTMOST X-Forwarded-For entry, not the leftmost. Behind an appending
        // proxy (nginx `$proxy_add_x_forwarded_for`) the trusted hop appends the peer IP it saw
        // to the right; the leftmost tokens are whatever the client sent and are fully
        // spoofable, so keying off them lets a caller forge a fresh identity per request and
        // bypass per-IP limiting. The rightmost entry is the one our trusted proxy wrote.
        if let Some(ip) = req
            .headers()
            .get("x-forwarded-for")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(',').next_back())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return ip.to_string();
        }
    }
    peer.ip().to_string()
}

/// Ingress DoS rate-limit middleware: per-identity concurrency cap + token bucket. Runs after
/// `require_api_key` (so it can key off a validated API key); a shed request returns `429`
/// with `Retry-After`. The `_guard` is held across the request and frees the in-flight slot
/// on drop (including cancellation). A no-op when the limiter is inactive.
async fn rate_limit(
    State(state): State<AppState>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    req: Request,
    next: Next,
) -> Response {
    if !state.rate_limiter.is_active() {
        return next.run(req).await;
    }
    let identity = rate_limit_identity(&state, peer, &req);
    match state.rate_limiter.try_acquire(&identity, unix_now_ms()) {
        Ok(guard) => {
            // G3: the in-flight slot must live as long as the *generation*, not just until the
            // handler returns. For `stream:true` the handler returns the SSE `Response`
            // immediately while the worker keeps generating, so dropping the guard here let
            // streaming completions escape `max_inflight` entirely. Move the guard into the
            // response body so it is released only when the body is fully sent (stream drained)
            // or the client disconnects (body dropped) — correct for both streaming and buffered.
            let resp = next.run(req).await;
            let (parts, body) = resp.into_parts();
            let guarded = body.into_data_stream().map(move |chunk| {
                let _hold = &guard; // keep the slot occupied for the body's whole lifetime
                chunk
            });
            Response::from_parts(parts, Body::from_stream(guarded))
        }
        Err(_) => {
            state.metrics.record_rate_limited();
            let mut resp = openai_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate limit exceeded",
                "rate_limit_exceeded",
            );
            resp.headers_mut()
                .insert(axum::http::header::RETRY_AFTER, axum::http::HeaderValue::from_static("1"));
            resp
        }
    }
}

/// `POST /v1/embeddings` request (the OpenAI shape we honour). `input` is one string or many.
#[derive(Debug, Deserialize)]
struct EmbeddingRequest {
    #[serde(default)]
    model: String,
    #[serde(default)]
    input: EmbedInput,
}
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EmbedInput {
    One(String),
    Many(Vec<String>),
}
impl Default for EmbedInput {
    fn default() -> Self {
        EmbedInput::Many(Vec::new())
    }
}
impl EmbedInput {
    fn into_vec(self) -> Vec<String> {
        match self {
            EmbedInput::One(s) => vec![s],
            EmbedInput::Many(v) => v,
        }
    }
}

/// `POST /v1/embeddings` (#34): a configured BYOK embeddings model is served by the hosted
/// OpenAI-compatible backend (non-streaming). Models that aren't configured are rejected —
/// this gateway has no swarm embeddings path. Key: caller `X-Provider-Api-Key`, else operator.
async fn embeddings(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    body: Result<Json<EmbeddingRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(rej) => {
            return openai_error(StatusCode::BAD_REQUEST, &rej.body_text(), "invalid_request_error")
        }
    };
    if req.model.trim().is_empty() {
        return openai_error(StatusCode::BAD_REQUEST, "missing required field: model", "invalid_request_error");
    }
    if !state.embeddings.handles(&req.model) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            &format!("'{}' is not a configured embeddings model", req.model),
            "invalid_request_error",
        );
    }
    let caller_key = headers.get("x-provider-api-key").and_then(|v| v.to_str().ok());
    let key = match state.embeddings.resolve_key(caller_key) {
        Some(k) => k,
        None => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                &format!("no API key available for embeddings model '{}'", req.model),
                "invalid_request_error",
            )
        }
    };
    let inputs = req.input.into_vec();
    if inputs.is_empty() {
        return openai_error(StatusCode::BAD_REQUEST, "missing or empty field: input", "invalid_request_error");
    }
    // AUP floor (H): the chat path enforces the operator's acceptable-use limits, but
    // /v1/embeddings skipped it — an operator's size/deny caps couldn't bound embeddings.
    // Reuse the same policy by treating each input string as a message (bounds input count
    // via max-messages, total size via max-prompt-chars, and applies deny-substrings).
    let aup_inputs: Vec<ChatMessage> = inputs
        .iter()
        .map(|t| ChatMessage { role: "user".to_string(), content: t.clone(), ..Default::default() })
        .collect();
    if let AupDecision::Deny(reason) = state.aup.evaluate(&aup_inputs, None) {
        return openai_error(StatusCode::BAD_REQUEST, &reason, "invalid_request_error");
    }
    let base_url = state.embeddings.base_url().to_string();
    let model = req.model.clone();
    let outcome = tokio::task::spawn_blocking(move || {
        crate::live_openai_embeddings(&base_url, &key).and_then(|a| a.embed(&model, &inputs))
    })
    .await;
    match outcome {
        Ok(Ok(resp)) => {
            let data: Vec<Value> = resp
                .vectors
                .iter()
                .enumerate()
                .map(|(i, v)| json!({ "object": "embedding", "index": i, "embedding": v }))
                .collect();
            Json(json!({
                "object": "list",
                "data": data,
                "model": req.model,
                "usage": { "prompt_tokens": resp.prompt_tokens, "total_tokens": resp.prompt_tokens },
            }))
            .into_response()
        }
        Ok(Err(e)) => {
            let (status, etype) = classify_error(&e.to_string());
            openai_error(status, &e.to_string(), etype)
        }
        Err(_) => openai_error(StatusCode::INTERNAL_SERVER_ERROR, "embeddings task failed", "internal_error"),
    }
}

async fn health() -> Response {
    Json(json!({ "status": "ok" })).into_response()
}

/// `GET /metrics` — Prometheus text exposition (#33). Open (no API key), like `/health`, so
/// a scraper needn't hold the gateway key; it exposes only aggregate counters/latencies, no
/// request content. Bind to loopback (the default) if that aggregate is sensitive.
async fn metrics_endpoint(State(state): State<AppState>) -> Response {
    (
        [(axum::http::header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        state.metrics.render_prometheus(),
    )
        .into_response()
}

/// The gateway router over a started swarm node. `api_key` (when `Some`) gates the `/v1/*`
/// routes behind `Authorization: Bearer <key>`; `/health` is always open.
#[allow(clippy::too_many_arguments)]
pub fn router(
    net: NetworkHandle,
    economy: Arc<EconomyStats>,
    stats: Arc<crate::status::TransferStats>,
    api_key: Option<String>,
    store: Option<Store>,
    aup: AupPolicy,
    rate_limit_cfg: RateLimitConfig,
    trusted_proxy: bool,
    byok: ByokConfig,
    embeddings_cfg: EmbeddingConfig,
    self_provider: Option<String>,
    // Whether only this machine can reach the gateway (it is bound to loopback).
    loopback_only: bool,
    cards: Option<Arc<crate::cards::CardStore>>,
    seeds: Option<Arc<crate::seed_list::SeedStore>>,
    creds: Option<Arc<crate::swarms::CredentialStore>>,
    provider_attest: Option<Vec<[u8; 32]>>,
    logprob_refs: Vec<crate::prompt_score::LoadedReference>,
    logprob_registry: Option<crate::registry_client::RegistryClient>,
    hf_tokenizers: Option<Arc<crate::hf_tokenizer::HfTokenizers>>,
    audit_replay: bool,
    assurance: openhydra_protocol::trust::AssurancePolicy,
    // Payment channels: this node's buyer desk (`--channel-wallet`), or None.
    buyer: Option<crate::paychan::buyer::Buyer<crate::http::ReqwestClient>>,
) -> Router {
    let node = match store {
        Some(s) => {
            // Rehydrate the durable Ledger (recent `used` rows + lifetime totals) so the desktop
            // Ledger view survives a restart instead of resetting. Read before `s` moves into the
            // node. 250 = the status ring cap.
            if let (Ok(rows), Ok((served, used, n))) = (s.recent_ledger_rows(250), s.ledger_totals()) {
                stats.rehydrate_ledger(&rows, served, used, n);
            }
            ConsumerNode::with_store(net, s) // M2.2(a): persisted reputation
        }
        None => ConsumerNode::new(net),
    };
    // #7/#5: completions record per-model consumed tokens + `used` ledger rows into the shared
    // transfer counters the status endpoint serves. #7: mark our own provider so a self-serve
    // settles no receipt and moves no credit.
    // Crypto-rail settlement peg (USDC micro-units per credit unit): opt-in via
    // `OPENHYDRA_USDC_MICROS_PER_CREDIT`. Unset/invalid/zero → the crypto rail stays OFF (no
    // cumulative stamped), so a node never emits mis-denominated vouchers (review F3).
    let settlement_peg = std::env::var("OPENHYDRA_USDC_MICROS_PER_CREDIT")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let node = match buyer {
        Some(b) => node.with_payment_channels(b),
        None => node,
    };
    let stopping = Arc::clone(&stats);
    let node = node
        .with_stats(stats)
        .with_self_provider(self_provider)
        // Our own provider's Device and Private models are for this machine; a gateway other
        // machines reach doesn't list or route them (its callers aren't this machine).
        .with_own_models(loopback_only)
        .with_cards(cards)
        .with_seeds(seeds)
        .with_credentials(creds)
        .with_settlement_peg(settlement_peg)
        // The on-chain deployment paying receipts settle on (validated at startup in `serve`).
        .with_settlement_chain(crate::settlement_config::from_env(true).ok().flatten());
    // Phase 0 device attestation of providers (opt-in): informational device-trust badge only.
    let node = match provider_attest {
        Some(trusted) => node.with_provider_attestation(trusted),
        None => node,
    };
    // Track A2-Logprob prompt-scoring checks of providers (opt-in; no-op with no reference sets).
    let node = node.with_logprob_checks(logprob_refs, logprob_registry);
    // W4: count delivered tokens with each model's Hugging Face tokenizer, from the signed index.
    let node = node.with_hf_tokenizers(hf_tokenizers);
    // D1: audits may replay users' greedy requests to public models (see `with_audit_replay`).
    let node = node.with_audit_replay(audit_replay);
    // D2: the buyer's floor for every request (a request can raise it, see MIN_AUTHENTICITY_HEADER).
    let node = node.with_assurance_policy(assurance);
    let node = Arc::new(node);
    if node.channels().is_some() {
        watch_new_prices(Arc::clone(&node));
        watch_buyer_channels(Arc::clone(&node));
    }
    // SL1: a new user's model list and first "Best available" shouldn't wait ~30–60 s for provider
    // announcements: ask the bootstraps for the seed models every few seconds for the first two
    // minutes, until they're all known (the seed list itself may still be on its way).
    {
        let node = Arc::clone(&node);
        std::thread::spawn(move || {
            for _ in 0..24 {
                std::thread::sleep(Duration::from_secs(5));
                let wanted = node.seed_models().len();
                if wanted > 0 && node.warm_seed_models() >= wanted {
                    tracing::info!(models = wanted, "seed models listed");
                    break;
                }
            }
        });
    }
    // The source link picked per model name, for the app (display only), every 10 s.
    {
        let node = Arc::clone(&node);
        std::thread::spawn(move || loop {
            node.publish_model_sources();
            std::thread::sleep(Duration::from_secs(10));
        });
    }
    // Publish the consumer's give-to-get view (earned reputation of providers we've used +
    // give-side credit balances) to the status endpoint every 2s. A plain std thread: the
    // reads are sync mutex snapshots, so it never touches the tokio runtime.
    {
        let node = Arc::clone(&node);
        std::thread::spawn(move || loop {
            let (reputation, credit) = node.economy_snapshot();
            economy.publish(EconomyView::new("consumer", reputation, credit));
            std::thread::sleep(Duration::from_secs(2));
        });
    }
    let state = AppState {
        node,
        api_key: api_key.map(Arc::new),
        metrics: Arc::new(Metrics::new()),
        aup: Arc::new(aup),
        rate_limiter: Arc::new(RateLimiter::new(rate_limit_cfg)),
        gen_limiter: Arc::new(Semaphore::new(MAX_CONCURRENT_GENERATIONS)),
        trusted_proxy,
        byok: Arc::new(byok),
        embeddings: Arc::new(embeddings_cfg),
        sessions: Arc::new(SessionModels::new(slash::DEFAULT_SESSION_TTL)),
        last_auto: Arc::new(SessionModels::new(slash::DEFAULT_SESSION_TTL)),
        model_cache: Arc::new(ModelStickyCache::new(MODEL_STICKY_TTL)),
    };
    // The `/v1/*` routes are auth-gated then rate-limited; `/health` stays open for liveness
    // probes. `route_layer`s run outermost-last, so adding `rate_limit` first and
    // `require_api_key` last makes auth run *before* the limiter — the limiter can then key off
    // the validated API key. `/metrics` takes the same API key (Prometheus sends it with
    // `authorization: credentials_file`): it names every model served — this machine's Device and
    // Private ones included — and the providers that served them.
    let v1 = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .route("/v1/responses", post(responses::responses))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/images/generations", post(media_routes::images_generations))
        .route("/v1/audio/speech", post(media_routes::audio_speech))
        .route("/v1/images/edits", post(media_routes::not_supported))
        .route("/v1/images/variations", post(media_routes::not_supported))
        .route("/v1/audio/transcriptions", post(media_routes::not_supported))
        .route("/v1/audio/translations", post(media_routes::not_supported))
        .route("/v1/models", get(list_models))
        .route("/v1/openhydra/pins", get(list_pins))
        .route("/v1/openhydra/prices", get(list_prices))
        .route("/v1/openhydra/pins/clear", post(clear_pin))
        .route("/v1/openhydra/channels", get(list_channels).post(open_channel))
        .route("/v1/openhydra/channels/close", post(close_channel))
        .route("/v1/openhydra/channels/leave", get(leave_status).post(leave_channel))
        .route("/v1/openhydra/channels/leave/finish", post(finish_leaving))
        .route("/v1/openhydra/channels/accept-price", post(accept_price))
        .route_layer(middleware::from_fn_with_state(state.clone(), rate_limit))
        .route_layer(middleware::from_fn_with_state(state.clone(), require_api_key));
    let metrics = Router::new()
        .route("/metrics", get(metrics_endpoint))
        .route_layer(middleware::from_fn_with_state(state.clone(), require_api_key));
    Router::new()
        .route("/health", get(health))
        .merge(metrics)
        .merge(v1)
        .with_state(state)
        .layer(middleware::from_fn_with_state(stopping, stop_gate))
}

/// A stopping gateway (asked over its status API, `POST /control/stop`) takes no new request: each
/// is told 503 "stopping". The ones it took are counted until their answer is in hand whole, or, for
/// a streamed answer, until it has been sent whole or its caller went away, so the stop can wait for
/// them (11 Dec 2026, second change).
async fn stop_gate(State(stats): State<Arc<crate::status::TransferStats>>, req: Request, next: Next) -> Response {
    use axum::body::HttpBody as _;
    if !stats.gate.begin_request() {
        let mut resp = openai_error(StatusCode::SERVICE_UNAVAILABLE, "this gateway is stopping", "stopping");
        resp.headers_mut().insert(axum::http::header::CONNECTION, axum::http::HeaderValue::from_static("close"));
        return resp;
    }
    struct Counted(Arc<crate::status::TransferStats>);
    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.gate.end_request(unix_now_ms());
        }
    }
    // Ends with this request even when the caller goes away before the answer (the future dropped).
    let counted = Counted(stats);
    let resp = next.run(req).await;
    // An answer of a known size is whole already: nothing more to wait for.
    if resp.body().size_hint().exact().is_some() {
        drop(counted);
        return resp;
    }
    let (parts, body) = resp.into_parts();
    let guarded = body.into_data_stream().map(move |chunk| {
        let _hold = &counted; // counted for the body's whole lifetime
        chunk
    });
    Response::from_parts(parts, Body::from_stream(guarded))
}

/// Run the gateway, blocking. Builds its own multi-thread tokio runtime and serves until
/// the process exits. `bind` is e.g. `"127.0.0.1:8080"`; `api_key` optionally protects
/// `/v1/*`.
#[allow(clippy::too_many_arguments)]
/// Is `host` (a `Host` header or URI authority) a loopback name for this gateway's `port`?
/// Any address in `127.0.0.0/8`, `localhost` or `[::1]`, with this port or none. (A literal address
/// can't be a name rebound to us; #25: only `127.0.0.1` passed, so a client using another of
/// loopback's addresses was refused.)
pub(crate) fn is_loopback_host(host: &str, port: u16) -> bool {
    let host = host.trim();
    let (name, p) = match host.rsplit_once(':') {
        Some((n, p)) if !n.is_empty() && (n.starts_with('[') == n.ends_with(']')) && !p.contains(']') => (n, Some(p)),
        _ => (host, None),
    };
    let name_ok = name.parse::<std::net::Ipv4Addr>().is_ok_and(|ip| ip.is_loopback())
        || name == "[::1]"
        || name.eq_ignore_ascii_case("localhost");
    name_ok && p.map_or(true, |p| p.parse::<u16>().ok() == Some(port))
}

/// Refuse a request to a loopback-bound gateway whose `Host` isn't a loopback name (403).
async fn loopback_host_guard(State(port): State<u16>, req: Request, next: Next) -> Response {
    let host = req
        .headers()
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
        .or_else(|| req.uri().authority().map(|a| a.as_str().to_string()));
    match host {
        Some(h) if !is_loopback_host(&h, port) => {
            tracing::warn!(host = %h.escape_debug(), "refused a request addressed to a non-loopback host name");
            openai_error(StatusCode::FORBIDDEN, "this gateway only answers requests to 127.0.0.1 / localhost", "forbidden")
        }
        _ => next.run(req).await,
    }
}

pub fn serve_http(
    net: NetworkHandle,
    economy: Arc<EconomyStats>,
    stats: Arc<crate::status::TransferStats>,
    bind: &str,
    api_key: Option<String>,
    store: Option<Store>,
    aup: AupPolicy,
    rate_limit_cfg: RateLimitConfig,
    trusted_proxy: bool,
    byok: ByokConfig,
    embeddings_cfg: EmbeddingConfig,
    self_provider: Option<String>,
    cards: Option<Arc<crate::cards::CardStore>>,
    seeds: Option<Arc<crate::seed_list::SeedStore>>,
    creds: Option<Arc<crate::swarms::CredentialStore>>,
    provider_attest: Option<Vec<[u8; 32]>>,
    logprob_refs: Vec<crate::prompt_score::LoadedReference>,
    logprob_registry: Option<crate::registry_client::RegistryClient>,
    hf_tokenizers: Option<Arc<crate::hf_tokenizer::HfTokenizers>>,
    audit_replay: bool,
    assurance: openhydra_protocol::trust::AssurancePolicy,
    buyer: Option<crate::paychan::buyer::Buyer<crate::http::ReqwestClient>>,
) -> std::io::Result<()> {
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(bind).await.inspect_err(|e| crate::addr_in_use::note(bind, e))?;
        let local = listener.local_addr()?;
        if !local.ip().is_loopback() && self_provider.is_some() {
            tracing::warn!(%local, "this gateway is reachable from other machines: its own provider's Device and Private models are not listed or routed here (bind it to 127.0.0.1 to use them)");
        }
        let mut app = router(net, economy, stats, api_key, store, aup, rate_limit_cfg, trusted_proxy, byok, embeddings_cfg, self_provider, local.ip().is_loopback(), cards, seeds, creds, provider_attest, logprob_refs, logprob_registry, hf_tokenizers, audit_replay, assurance, buyer);
        // A loopback-only gateway answers only requests addressed to loopback (DNS rebinding:
        // a web page can point its own host name at 127.0.0.1, but not change the Host header the
        // browser sends). A gateway bound to a LAN/public address is reached by other names, so it
        // relies on --api-key instead.
        if local.ip().is_loopback() {
            app = app.layer(middleware::from_fn_with_state(local.port(), loopback_host_guard));
        }
        // `into_make_service_with_connect_info` surfaces the peer `SocketAddr` to the
        // rate-limit middleware (the unspoofable per-IP key).
        let app = app.into_make_service_with_connect_info::<SocketAddr>();
        axum::serve(listener, app).await
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::EngineMetrics;

    /// Live run 10 Dec, defect 5: two computers behind routers and no relay: the reply is a plain
    /// sentence with a stable code, not the transport's text.
    #[test]
    fn live1210_an_unreachable_provider_is_said_plainly() {
        use crate::adapter::AdapterError;
        let e = AdapterError::Network(format!("proxy_forward: {}", openhydra_network::event_loop::DIAL_FAILED_UNREACHABLE));
        assert_eq!(error_class(&e), (StatusCode::SERVICE_UNAVAILABLE, "provider_unreachable"));
        let text = failure_text(&e, "qwen2.5:0.5b");
        assert!(text.starts_with("The peer that shares qwen2.5:0.5b couldn't be reached."), "{text}");
        assert!(!text.contains("proxy_forward") && !text.contains("dial") && !text.contains("network:"), "{text}");
        let busy = AdapterError::Network(format!("proxy_forward: {}", openhydra_network::event_loop::DIAL_FAILED_RELAY_LIMIT));
        assert_eq!(error_class(&busy), (StatusCode::SERVICE_UNAVAILABLE, "relays_busy"));
        assert!(!failure_text(&busy, "m").contains("dial"));
        // The completion worker answers with that text (not the error's own).
        let src = include_str!("gateway.rs");
        let site = &src[..src.find("#[cfg(test)]\nmod tests {").unwrap()];
        assert!(site.contains("let text = if skipped.is_empty() {\n                        failure_text(&e, &model)"));
        assert!(site.contains("none could answer: {}\", before.join(\", then \"), failure_text(&e, &model))"));
        // Anything else keeps its own text and class.
        let other = AdapterError::Network("stream stalled (no progress before deadline)".into());
        assert_eq!(failure_text(&other, "m"), other.to_string());
        assert_eq!(error_class(&other), (StatusCode::BAD_GATEWAY, "upstream_error"));
    }

    #[test]
    fn the_min_authenticity_header_names_a_tier() {
        use openhydra_protocol::trust::AuthenticityTier::*;
        assert_eq!(parse_authenticity_tier("A1"), Some(ReputationRedundant));
        assert_eq!(parse_authenticity_tier(" a2 "), Some(EnergyFingerprintPossession));
        assert_eq!(parse_authenticity_tier("A0"), Some(SelfReported));
        assert_eq!(parse_authenticity_tier("A3"), None, "not reachable yet");
        assert_eq!(parse_authenticity_tier("A4"), None);
        assert_eq!(parse_authenticity_tier("high"), None);
    }

    #[test]
    fn the_response_reports_the_providers_tier() {
        let mut s = summary(10, 5);
        assert!(openhydra_block(&s, std::time::Duration::from_secs(1), std::time::Duration::ZERO)["provider_authenticity"].is_null());
        s.authenticity = Some(openhydra_protocol::trust::AuthenticityTier::ReputationRedundant);
        assert_eq!(
            openhydra_block(&s, std::time::Duration::from_secs(1), std::time::Duration::ZERO)["provider_authenticity"],
            "A1-reputation-redundant"
        );
    }

    #[test]
    fn network_rtt_and_speeds_are_meaningful() {
        let one = std::time::Duration::from_secs(1);
        // Buffered: the round trip spans the serve (600 ms), so the network share is 100 ms.
        let s = summary(10, 5);
        assert_eq!(openhydra_block(&s, one, one)["hops_ms"]["network_rtt"], 100);
        // Streamed: the round trip is the first ack (40 ms), shorter than the serve: that IS the RTT.
        let mut st = summary(10, 5);
        st.streamed = true;
        st.proxy_roundtrip_ns = 40_000_000;
        assert_eq!(openhydra_block(&st, one, one)["hops_ms"]["network_rtt"], 40);
        // The gateway's own share is what's left after discovery, network and serve, on both: a
        // streamed serve no longer reports its whole generation as gateway overhead.
        for b in [openhydra_block(&s, one, one), openhydra_block(&st, one, one)] {
            let h = &b["hops_ms"];
            let rest = 1000 - h["discover"].as_u64().unwrap() - h["network_rtt"].as_u64().unwrap() - h["provider_serve"].as_u64().unwrap();
            assert_eq!(h["gateway_overhead"].as_u64().unwrap(), rest, "{h}");
            assert!(rest < 1000 - h["provider_serve"].as_u64().unwrap());
        }
        // A 1-token reply with no eval time has no meaningful speed: null, not 1,000,000 tok/s.
        let mut t = summary(1, 5);
        t.metrics.engine.eval_duration_ns = 0;
        assert!(openhydra_block(&t, one, one)["engine"]["native_tps"].is_null());
        t.metrics.engine.eval_count = 20;
        t.metrics.engine.eval_duration_ns = 1_000_000_000;
        assert_eq!(openhydra_block(&t, one, one)["engine"]["native_tps"], 20.0);
    }

    #[test]
    fn every_reply_says_where_it_was_served() {
        use crate::serve::ServedOn;
        let one = std::time::Duration::from_secs(1);
        let mut s = summary(3, 5);
        s.served_on = ServedOn::ThisMachine;
        let b = openhydra_block(&s, one, one);
        assert_eq!((b["served_on"].as_str(), b["served_on_text"].as_str()), (Some("this_machine"), Some("on your machine")));
        s.served_on = ServedOn::PrivateSwarm("Acme".into());
        assert_eq!(anthropic_openhydra(&s)["served_on_text"], "in the private swarm “Acme”");
        s.served_on = ServedOn::Unknown;
        assert!(openhydra_block(&s, one, one)["served_on"].is_null(), "unknown: nothing claimed");
        assert_eq!(byok_display_name(ByokProvider::Anthropic), "Anthropic");
        assert_eq!(auto_choice_text("qwen2.5-coder:1.5b", "on your machine"), "`qwen2.5-coder:1.5b` on your machine");
    }

    #[test]
    fn every_reply_says_who_answered_how_and_its_receipt() {
        let one = std::time::Duration::from_secs(1);
        let mut s = summary(3, 5);
        let b = openhydra_block(&s, one, one);
        for k in ["provider", "route", "receipt", "measured_tps"] {
            assert!(b[k].is_null(), "{k}: nothing claimed when not known");
        }
        assert_eq!(b["audit_copy"], false);
        s.provider = PEER.into();
        s.facts = crate::serve::AnswerFacts { route: Some("relayed"), receipt_nonce: Some([0xab; 16]), audit_copy: true, measured_tps_tenths: Some(423), ..Default::default() };
        let b = openhydra_block(&s, one, one);
        assert_eq!(b["provider"], PEER);
        assert_eq!(b["route"], "relayed");
        assert_eq!(b["receipt"]["nonce"], "ab".repeat(16));
        assert_eq!(b["audit_copy"], true);
        assert_eq!(b["measured_tps"], 42.3);
    }

    fn summary(tokens: u64, prompt: u64) -> ServeSummary {
        ServeSummary {
            tokens,
            ok: true,
            metrics: crate::serve::ServeMetrics {
                engine: EngineMetrics { prompt_eval_count: prompt, eval_count: tokens, ..Default::default() },
                provider_serve_ns: 500_000_000,
                billing: 0,
                stopped: false,
                hit_token_limit: false,
                load: None,
                statement: None,
                output_limit: None,
            },
            proxy_roundtrip_ns: 600_000_000,
            discover_ns: 1_000_000,
            tool_calls: Vec::new(),
            authenticity: None,
            streamed: false,
            claimed_tokens: None,
            recount_pending: false,
            provider: String::new(),
            served_model: String::new(),
            card_fallback: None,
            served_on: Default::default(),
            auto_skipped: Vec::new(),
            facts: Default::default(),
            engine_gone: false,
        }
    }

    // ── `openhydra/auto` meta-model ──

    #[test]
    fn is_auto_model_matches_aliases() {
        assert!(is_auto_model("auto"));
        assert!(is_auto_model("openhydra/auto"));
        assert!(is_auto_model("  OpenHydra/Auto  "));
        assert!(!is_auto_model("qwen2.5:7b"));
        assert!(!is_auto_model("openhydra/qwen2.5:7b"));
    }

    #[test]
    fn loopback_host_names_pass_and_rebound_names_do_not() {
        for ok in ["127.0.0.1:16527", "localhost:16527", "LOCALHOST:16527", "[::1]:16527", "127.0.0.1", "localhost", "[::1]", "127.0.0.2:16527", "127.255.1.9"] {
            assert!(is_loopback_host(ok, 16527), "{ok}");
        }
        for bad in ["evil.example:16527", "evil.example", "127.0.0.1:80", "localhost:1", "127.0.0.1.evil.example:16527", "[::1]:9", "", "localhost.evil:16527", "128.0.0.1:16527", "127.0.0.2:80", "0127.0.0.1"] {
            assert!(!is_loopback_host(bad, 16527), "{bad}");
        }
    }

    #[tokio::test]
    async fn loopback_guard_refuses_a_rebound_host_with_403() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .layer(middleware::from_fn_with_state(port, loopback_host_guard));
        tokio::spawn(async move { axum::serve(listener, app).await });
        let status_for = |host: String| async move {
            let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
            s.write_all(format!("GET /health HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n").as_bytes())
                .await
                .unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).await.unwrap();
            out.lines().next().unwrap_or_default().to_string()
        };
        assert!(status_for(format!("evil.example:{port}")).await.contains(" 403 "));
        assert!(status_for(format!("127.0.0.1:{port}")).await.contains(" 200 "));
        assert!(status_for(format!("localhost:{port}")).await.contains(" 200 "));
    }

    /// Serve the real gateway router on a loopback port; returns the port (the node and its temp dir
    /// live for the test).
    async fn serve_test_gateway(api_key: Option<&str>) -> (u16, tempfile::TempDir) {
        serve_test_gateway_limited(api_key, RateLimitConfig::disabled()).await
    }

    async fn serve_test_gateway_limited(api_key: Option<&str>, limits: RateLimitConfig) -> (u16, tempfile::TempDir) {
        serve_test_gateway_with(api_key, limits, None).await
    }

    async fn serve_test_gateway_with(api_key: Option<&str>, limits: RateLimitConfig, buyer: Option<crate::paychan::buyer::Buyer<crate::http::ReqwestClient>>) -> (u16, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        // A test node stays off the developer's LAN (mDNS dials what it finds).
        openhydra_network::node::disable_mdns();
        let net = NetworkHandle::start(openhydra_network::node::NodeConfig {
            identity_path: dir.path().join("id.key"),
            listen_addrs: vec!["/ip4/127.0.0.1/tcp/0".into()],
            bootstrap_peers: vec![],
            enable_peer_relay: false,
            enable_connection_reversal: false,
            pcp_gateway: None,
            public_relays: openhydra_network::relay::PublicRelays::Off,
            reserve_relays: openhydra_network::relay::ReservePolicy::AllRelays,
            consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
            provides: false,
        })
        .unwrap();
        let app = router(
            net,
            Arc::new(EconomyStats::default()),
            Arc::new(crate::status::TransferStats::default()),
            api_key.map(str::to_string),
            None,
            AupPolicy::default(),
            limits,
            false,
            ByokConfig::empty(),
            EmbeddingConfig::empty(),
            None,
            true,
            None,
            None,
            None,
            None,
            Vec::new(),
            None,
            None,
            false,
            openhydra_protocol::trust::AssurancePolicy::OPEN,
            buyer,
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await
        });
        (port, dir)
    }

    /// The status line of `GET /v1/models` with `headers` (each "Name: value").
    async fn models_status(port: u16, headers: &[&str]) -> String {
        get_status(port, "/v1/models", headers).await
    }

    /// The status line of `GET path` with `headers` (each "Name: value").
    async fn get_status(port: u16, path: &str, headers: &[&str]) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let extra: String = headers.iter().map(|h| format!("{h}\r\n")).collect();
        s.write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{extra}Connection: close\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).await.unwrap();
        out.lines().next().unwrap_or_default().to_string()
    }

    /// The prices route answers over HTTP on the real router (it counts who is still to be asked
    /// through the network layer, which must not block an async thread), is behind the key like
    /// every other route, and with no provider known says so: nothing listed, nothing being asked.
    #[tokio::test]
    async fn the_prices_route_answers_and_is_behind_the_key() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let key = format!("oh-{}", "ef".repeat(32));
        let (port, _dir) = serve_test_gateway(Some(&key)).await;
        assert!(get_status(port, "/v1/openhydra/prices", &[]).await.contains(" 401 "), "no key");
        let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        s.write_all(format!("GET /v1/openhydra/prices HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n\r\n").as_bytes()).await.unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).await.unwrap();
        assert!(out.starts_with("HTTP/1.1 200 "), "got: {out}");
        let body: Value = serde_json::from_str(out.split("\r\n\r\n").nth(1).unwrap_or("")).expect("a JSON body");
        assert_eq!(body["settlement"], "not-live", "it says nothing is charged");
        assert_eq!(body["unit"], "usdc_per_mtok");
        assert_eq!(body["network"], Value::Null, "no chain of its own: each offer's channels name theirs");
        assert_eq!(body["refreshing"], false, "nobody to ask");
        assert!(body["models"].as_object().is_some_and(|m| m.is_empty()));
        // The models list still answers too (its prices come from the same cache).
        assert!(models_status(port, &[&format!("Authorization: Bearer {key}")]).await.contains(" 200 "));
    }

    /// The payment-channel routes: behind the key like the rest; a node with no wallet for channels
    /// says so; and a gateway without a key moves no money (anything on this computer could ask it).
    #[tokio::test]
    async fn the_channel_routes_are_behind_the_key_and_move_no_money_without_one() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        async fn send(port: u16, method: &str, path: &str, headers: &[&str], body: &str) -> String {
            let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
            let extra: String = headers.iter().map(|h| format!("{h}\r\n")).collect();
            s.write_all(format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{extra}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).await.unwrap();
            out
        }
        let key = format!("oh-{}", "ab".repeat(32));
        let (port, _dir) = serve_test_gateway(Some(&key)).await;
        let auth = format!("Authorization: Bearer {key}");
        assert!(send(port, "GET", "/v1/openhydra/channels", &[], "").await.contains(" 401 "), "no key");
        let listed = send(port, "GET", "/v1/openhydra/channels", &[&auth], "").await;
        assert!(listed.contains(" 404 ") && listed.contains("no wallet for payment channels"), "{listed}");
        let bad = send(port, "POST", "/v1/openhydra/channels", &[&auth], r#"{"provider":"p","amount":"lots"}"#).await;
        assert!(bad.contains(" 400 "), "{bad}");
        let open = send(port, "POST", "/v1/openhydra/channels", &[&auth], r#"{"provider":"p","amount":"5.00"}"#).await;
        assert!(open.contains(" 400 ") && open.contains("no wallet") && open.contains("refused"), "refused before signing: {open}");
        // Open (no key at all): listing is fine, moving money isn't.
        let (open_port, _dir2) = serve_test_gateway(None).await;
        let refused = send(open_port, "POST", "/v1/openhydra/channels", &[], r#"{"provider":"p","amount":"5.00"}"#).await;
        assert!(refused.contains(" 403 ") && refused.contains("set an API key"), "{refused}");
        assert!(send(open_port, "POST", "/v1/openhydra/channels/close", &[], r#"{"provider":"p"}"#).await.contains(" 403 "));
    }

    async fn send_http(port: u16, method: &str, path: &str, headers: &[&str], body: &str) -> (u16, Value) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let extra: String = headers.iter().map(|h| format!("{h}\r\n")).collect();
        s.write_all(format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{extra}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).await.unwrap();
        let status = out.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
        let json = out.split("\r\n\r\n").nth(1).and_then(|b| serde_json::from_str(b).ok()).unwrap_or(Value::Null);
        (status, json)
    }

    /// B1: the leave route, end to end through the gateway against a pretend chain: refused with the
    /// figures while the wallet has no SOL, then started, read, refused while the grace period runs,
    /// and finished; the channel is gone from the list. The routes that move money need the key.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_leave_route_starts_reads_and_finishes_a_leave() {
        use crate::paychan::buyer::{fake_chain::FakeChain, Buyer};
        use crate::paychan::{rpc::Rpc, svm, wallet::Wallet, wire::tests::{key, offer, who}};
        let chain = FakeChain::new(400_000_000, 1_800_000_000);
        chain.set_network(svm::NETWORK_DEVNET);
        let mint = svm::Address::parse(svm::USDC_DEVNET).unwrap();
        chain.mint(&mint);
        chain.tokens_to(&who(1), &mint, 10_000_000);
        let url = chain.serve_http();
        let (buyer, chain) = tokio::task::spawn_blocking(move || {
            let mut buyer = Buyer::new(Wallet::from_key(key(1)), who(2), Rpc::new(url, crate::http::ReqwestClient::new().unwrap()), None, svm::NETWORK_DEVNET.into(), mint).unwrap();
            let mut o = offer(0);
            o.extra.pricing = Some(crate::paychan::wire::PRICING_PER_TOKEN.into());
            let pending = buyer.deposit("S", &o, 1_000_000).unwrap();
            chain.land(&pending);
            buyer.deposited(pending, &crate::paychan::wire::SettlementResponse { success: true, error_reason: None, payer: None, transaction: String::new(), network: String::new(), amount: None, extra: None }).unwrap();
            (buyer, chain)
        })
        .await
        .unwrap();
        let key_text = format!("oh-{}", "ef".repeat(32));
        let (port, _dir) = serve_test_gateway_with(Some(&key_text), RateLimitConfig::disabled(), Some(buyer)).await;
        let auth = format!("Authorization: Bearer {key_text}");
        let leave = r#"{"provider":"S"}"#;
        assert_eq!(send_http(port, "POST", "/v1/openhydra/channels/leave", &[], leave).await.0, 401, "behind the key");
        let (status, v) = send_http(port, "GET", "/v1/openhydra/channels", &[&auth], "").await;
        assert_eq!((status, v["channels"][0]["state"].as_str(), v["channels"][0]["graceSecs"].as_u64()), (200, Some("open"), Some(3_600)), "{v}");
        // No SOL: 409 with what it needs.
        let (status, v) = send_http(port, "POST", "/v1/openhydra/channels/leave", &[&auth], leave).await;
        assert_eq!((status, v["code"].as_str()), (409, Some("needs_sol")), "{v}");
        assert!(v["error"].as_str().unwrap().contains("needs a little SOL"), "{v}");
        let needed = v["leaving"]["sol_needed_lamports"].as_u64().unwrap();
        assert_eq!(needed, v["leaving"]["wallet_minimum_lamports"].as_u64().unwrap() + v["leaving"]["fees_lamports"].as_u64().unwrap());
        assert_eq!(v["leaving"]["account_rent_lamports"], 754_475);
        chain.fund(&who(1), 1_000_000);
        let (status, v) = send_http(port, "POST", "/v1/openhydra/channels/leave", &[&auth], leave).await;
        assert_eq!((status, v["leaving"]["phase"].as_str(), v["leaving"]["ends_at"].as_i64()), (200, Some("waiting"), Some(1_800_003_600)), "{v}");
        let (status, v) = send_http(port, "GET", "/v1/openhydra/channels/leave?provider=S", &[&auth], "").await;
        assert_eq!((status, v["leaving"]["seconds_left"].as_i64(), v["leaving"]["refund_at_least_micros"].as_u64()), (200, Some(3_600), Some(1_000_000)), "{v}");
        let (status, v) = send_http(port, "GET", "/v1/openhydra/channels", &[&auth], "").await;
        assert_eq!((status, v["channels"][0]["state"].as_str(), v["channels"][0]["leaveEndsAt"].as_i64()), (200, Some("leaving"), Some(1_800_003_600)));
        let finish = "/v1/openhydra/channels/leave/finish";
        let (status, v) = send_http(port, "POST", finish, &[&auth], leave).await;
        assert_eq!((status, v["code"].as_str()), (409, Some("grace_period")), "{v}");
        chain.advance(9_000, 3_601);
        let (status, v) = send_http(port, "POST", finish, &[&auth], leave).await;
        assert_eq!((status, v["closed"].as_bool()), (200, Some(true)), "{v}");
        assert_eq!(chain.tokens_of(&who(1), &mint), Some(10_000_000), "all of it back");
        let (_, v) = send_http(port, "GET", "/v1/openhydra/channels", &[&auth], "").await;
        assert_eq!(v["channels"], serde_json::json!([]));
        // Unknown and unnamed providers.
        assert_eq!(send_http(port, "GET", "/v1/openhydra/channels/leave?provider=X", &[&auth], "").await.0, 404);
        assert_eq!(send_http(port, "GET", "/v1/openhydra/channels/leave", &[&auth], "").await.0, 400);
        // Accepting a price needs a quote for it.
        let (status, v) = send_http(port, "POST", "/v1/openhydra/channels/accept-price", &[&auth], r#"{"provider":"S","model":"m","input_micros":1,"output_micros":2}"#).await;
        assert_eq!(status, 409, "{v}");
        assert_eq!(send_http(port, "POST", "/v1/openhydra/channels/accept-price", &[&auth], r#"{"provider":"S","model":"m"}"#).await.0, 400);
        // Without a key, no money moves through any of them.
        let (open_port, _d2) = serve_test_gateway(None).await;
        for path in ["/v1/openhydra/channels/leave", finish, "/v1/openhydra/channels/accept-price"] {
            assert_eq!(send_http(open_port, "POST", path, &[], leave).await.0, 403, "{path}");
        }
    }

    /// The gateway's state around `node` (the routes are called directly, as axum would).
    fn state_around(node: Arc<ConsumerNode>, api_key: &str) -> AppState {
        AppState {
            node,
            api_key: Some(Arc::new(api_key.to_string())),
            metrics: Arc::new(Metrics::new()),
            aup: Arc::new(AupPolicy::default()),
            rate_limiter: Arc::new(RateLimiter::new(RateLimitConfig::disabled())),
            gen_limiter: Arc::new(Semaphore::new(MAX_CONCURRENT_GENERATIONS)),
            trusted_proxy: false,
            byok: Arc::new(ByokConfig::empty()),
            embeddings: Arc::new(EmbeddingConfig::empty()),
            sessions: Arc::new(SessionModels::new(slash::DEFAULT_SESSION_TTL)),
            last_auto: Arc::new(SessionModels::new(slash::DEFAULT_SESSION_TTL)),
            model_cache: Arc::new(ModelStickyCache::new(MODEL_STICKY_TTL)),
        }
    }

    async fn answer(r: Response) -> (u16, Value) {
        let status = r.status().as_u16();
        let body = axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
    }

    /// G4 and the stop switch through the gateway: with the program pin saying no (its upgrade key
    /// changed) or the signed list saying no (this device doesn't fetch it, as on a private
    /// network), an open or top-up is answered 400 `refused` with `paused` and a plain sentence,
    /// nothing signed; the channel already open is still left through the leave routes, all of it
    /// back.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_deposit_through_the_gateway_is_refused_when_the_pin_or_the_list_says_no_and_leaving_still_works() {
        use crate::bootstrap_list::{testing::set_verdict_on_this_thread, ListRefusal};
        use crate::paychan::buyer::{fake_chain::FakeChain, Buyer};
        use crate::paychan::pin::testing::{allow_fake_mainnet_on_this_thread, fake_program_data_with_authority};
        use crate::paychan::{rpc::Rpc, svm, wallet::Wallet, wire::tests::{key, offer, who}};
        let key_text = format!("oh-{}", "ab".repeat(32));
        for case in ["pin", "list"] {
            let chain = FakeChain::new(400_000_000, 1_800_000_000);
            chain.set_network(svm::NETWORK_MAINNET);
            chain.put_fake_program();
            let mint = svm::Address::parse(svm::USDC_MAINNET).unwrap();
            chain.mint(&mint);
            chain.tokens_to(&who(1), &mint, 20_000_000);
            let url = chain.serve_http();
            let mut o = offer(0);
            o.extra.pricing = Some(crate::paychan::wire::PRICING_PER_TOKEN.into());
            o.network = svm::NETWORK_MAINNET.into();
            o.asset = mint.to_string();
            let (buyer, o, chain) = tokio::task::spawn_blocking(move || {
                // The desk keeps the hooks of the thread it is made on, for the gateway's threads:
                // for "list", the list's refusal (this thread lets the first open through).
                allow_fake_mainnet_on_this_thread();
                if case == "list" {
                    set_verdict_on_this_thread(Some(Err(ListRefusal::NotWatched)));
                }
                let mut buyer = Buyer::new(Wallet::from_key(key(1)), who(2), Rpc::new(url, crate::http::ReqwestClient::new().unwrap()), None, svm::NETWORK_MAINNET.into(), mint).unwrap();
                set_verdict_on_this_thread(Some(Ok(())));
                let pending = buyer.deposit("S", &o, 2_000_000).unwrap();
                chain.land(&pending);
                buyer.deposited(pending, &crate::paychan::wire::SettlementResponse { success: true, error_reason: None, payer: None, transaction: String::new(), network: String::new(), amount: None, extra: None }).unwrap();
                set_verdict_on_this_thread(None);
                crate::paychan::pin::testing::use_pin_on_this_thread(None);
                (buyer, o, chain)
            })
            .await
            .unwrap();
            if case == "pin" {
                let (program_data, owner, data) = fake_program_data_with_authority(&who(99));
                chain.put(&program_data, &owner.to_string(), 1_000_000, data);
            }
            let dir = tempfile::tempdir().unwrap();
            openhydra_network::node::disable_mdns();
            let node = Arc::new(ConsumerNode::new(crate::consumer::chain_pair::net(dir.path())).with_payment_channels(buyer));
            let quoted = crate::prices::Quoted { price: crate::prices::Price { in_micros: 100_000, out_micros: 400_000 }, settlement_live: true, channel_offer: Some(o), cumulative_vouchers: true };
            node.hold_quote_for_tests("S", "m", quoted.clone());
            node.hold_quote_for_tests("T", "m", quoted);
            let state = state_around(node, &key_text);
            let sent = chain.sent().len();
            for provider in ["S", "T"] {
                let (status, v) = answer(open_channel(State(state.clone()), Json(json!({ "provider": provider, "amount": "1.00" }))).await).await;
                assert_eq!((status, v["code"].as_str(), v["paused"].as_bool()), (400, Some("refused"), Some(true)), "{case} {provider}: {v}");
                assert_eq!(v["refusal"].as_str(), Some(if case == "pin" { "program_changed:authority" } else { "list_not_watched" }), "{v}");
                let error = v["error"].as_str().unwrap();
                let words = if case == "pin" { "the key that may change it is different" } else { "this device doesn't fetch OpenHydra's signed network list (a private network never does)" };
                assert!(error.starts_with("New deposits are paused: ") && error.contains(words) && error.ends_with("Channels you already have can still be paid out, closed and left."), "{case}: {error}");
                assert!(!error.contains("://") && !error.contains(crate::paychan::pin::MAINNET_AUTHORITY), "{error}");
            }
            assert_eq!(chain.sent().len(), sent, "{case}: nothing signed or sent");
            // Leaving the channel there is: asked, then finished after the grace period.
            chain.fund(&who(1), 2_000_000);
            let (status, v) = answer(leave_channel(State(state.clone()), Json(json!({ "provider": "S" }))).await).await;
            assert_eq!((status, v["leaving"]["phase"].as_str()), (200, Some("waiting")), "{case}: {v}");
            chain.advance(9_000, 3_601);
            let (status, v) = answer(finish_leaving(State(state.clone()), Json(json!({ "provider": "S" }))).await).await;
            assert_eq!((status, v["closed"].as_bool()), (200, Some(true)), "{case}: {v}");
            assert_eq!(chain.tokens_of(&who(1), &mint), Some(20_000_000), "{case}: all of it back");
        }
    }

    /// Fix round 11 (R9-2, review 9): an open names the prices its dialog showed (`shown_prices`), and
    /// is refused before signing (`price_rose`) when the provider's price now is above them, though
    /// this device's own quote moved up to that price before the click (a price round, or the
    /// requote after a "price changed" refusal). A malformed `shown_prices` is a 400.
    #[tokio::test(flavor = "multi_thread")]
    async fn r9_2_an_open_is_refused_when_the_price_is_above_the_one_its_dialog_showed() {
        use crate::paychan::buyer::{fake_chain::FakeChain, Buyer};
        use crate::paychan::{rpc::Rpc, svm, wallet::Wallet, wire::tests::{key, offer, who}};
        let chain = FakeChain::new(400_000_000, 1_800_000_000);
        chain.set_network(svm::NETWORK_DEVNET);
        let mint = svm::Address::parse(svm::USDC_DEVNET).unwrap();
        chain.mint(&mint);
        chain.tokens_to(&who(1), &mint, 10_000_000);
        let url = chain.serve_http();
        let buyer = tokio::task::spawn_blocking(move || Buyer::new(Wallet::from_key(key(1)), who(2), Rpc::new(url, crate::http::ReqwestClient::new().unwrap()), None, svm::NETWORK_DEVNET.into(), mint).unwrap()).await.unwrap();
        let mut o = offer(0);
        o.extra.pricing = Some(crate::paychan::wire::PRICING_PER_TOKEN.into());
        let dir = tempfile::tempdir().unwrap();
        openhydra_network::node::disable_mdns();
        let node = Arc::new(ConsumerNode::new(crate::consumer::chain_pair::net(dir.path())).with_payment_channels(buyer));
        // The quote this device holds now: 0.10 in, 0.40 out. The dialog showed 0.10 in, 0.30 out.
        node.hold_quote_for_tests("S", "m", crate::prices::Quoted { price: crate::prices::Price { in_micros: 100_000, out_micros: 400_000 }, settlement_live: true, channel_offer: Some(o), cumulative_vouchers: true });
        let key_text = format!("oh-{}", "ab".repeat(32));
        let state = state_around(node, &key_text);
        let sent = chain.sent().len();
        let shown = json!({ "provider": "S", "amount": "1.00", "shown_prices": { "m": { "input_micros": 100_000, "output_micros": 300_000 } } });
        let (status, v) = answer(open_channel(State(state.clone()), Json(shown)).await).await;
        assert_eq!((status, v["code"].as_str(), v["reason"].as_str(), v["paused"].as_bool()), (400, Some("refused"), Some("price_rose"), Some(false)), "{v}");
        assert_eq!(v["error"], "that provider's price for m rose to 0.10 in, 0.40 out USDC per million tokens since it was shown (0.10 in, 0.30 out); nothing was signed: look at the new price and open the channel again");
        assert_eq!(chain.sent().len(), sent, "nothing signed or sent");
        for bad in [json!({ "m": { "input_micros": "lots", "output_micros": 1 } }), json!({ "m": 5 }), json!(["m"])] {
            let (status, v) = answer(open_channel(State(state.clone()), Json(json!({ "provider": "S", "amount": "1.00", "shown_prices": bad }))).await).await;
            assert_eq!(status, 400, "{v}");
            assert_eq!(v["error"], "shown_prices must give each model the price the dialog showed: input_micros and output_micros, micro-USDC per million tokens", "{v}");
        }
        assert_eq!(chain.sent().len(), sent);
    }

    /// B1 at network level: a buyer pays two answers; its provider claims the first and is then
    /// stopped. Through the gateway's leave route the buyer leaves alone (refused first for want of
    /// SOL), the countdown is in its state file (a restart reads it back), and the gateway's own
    /// round finishes it after the grace period with `withdraw_payer`. Exact balances.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs a test Solana node and about 17 minutes: set OPENHYDRA_SVM_TEST_RPC"]
    async fn a_buyer_leaves_alone_through_the_gateway_when_the_provider_is_stopped() {
        use crate::paychan::{buyer::Buyer, chain_test, program, svm, wallet::Wallet};
        let Ok(url) = std::env::var("OPENHYDRA_SVM_TEST_RPC") else { return println!("OPENHYDRA_SVM_TEST_RPC isn't set: nothing run") };
        // The pair runs on a thread of its own (the test chain's hooks are per thread).
        let (buyer, file, w, pay_to, first) = tokio::task::spawn_blocking(move || {
            let mut pair = crate::consumer::chain_pair::start(&url, ("0.10", "0.40"), Duration::from_secs(45));
            assert!(matches!(pair.consumer.open_channel(&pair.provider_id, 100_000), Ok(crate::consumer::ChannelOpen::Open(_))));
            let charge = crate::prices::Price { in_micros: 100_000, out_micros: 400_000 }.charge(1_234, 4).unwrap();
            pair.answer(90, "hi", 64);
            pair.wait_spent(charge);
            // The provider claims the first answer, not the second.
            pair.provider.as_ref().unwrap().look_after_channels();
            pair.answer(91, "hi", 64);
            pair.wait_spent(2 * charge);
            pair.stop_provider();
            let rpc = crate::paychan::rpc::Rpc::new(pair.url.clone(), crate::http::ReqwestClient::new().unwrap());
            let me = pair.me();
            let file = pair.buyer_file.clone();
            let buyer = Buyer::new(Wallet::from_key(pair.w.buyer.clone()), me, rpc, Some(file.clone()), svm::NETWORK_MAINNET.into(), pair.w.mint).unwrap();
            let pay_to = pair.pay_to;
            std::mem::forget(pair.cdir); // the state file outlives the pair
            (buyer, file, pair.w, pay_to, charge)
        })
        .await
        .unwrap();
        // The chain client is a blocking one: every call to it (and its drop) runs under
        // `block_in_place`, outside this async context (rig run 24 Dec: "Cannot drop a runtime in a
        // context where blocking is not allowed" at the first read here).
        let rpc = w.rpc;
        let me = chain_test::addr(&w.buyer);
        let token = svm::Address::parse(svm::TOKEN_PROGRAM).unwrap();
        let treasury = svm::associated_token_account(&svm::Address::parse(program::TREASURY_OWNER_MAINNET).unwrap(), &w.mint, &token);
        let treasury_before = tokio::task::block_in_place(|| rpc.token_account(&treasury).unwrap().map_or(0, |t| t.2));
        let key_text = format!("oh-{}", "ab".repeat(32));
        let (port, _dir) = serve_test_gateway_with(Some(&key_text), RateLimitConfig::disabled(), Some(buyer)).await;
        let auth = format!("Authorization: Bearer {key_text}");
        let leave = r#"{"provider":"PROVIDER"}"#.replace("PROVIDER", &serde_json::from_str::<Value>(&std::fs::read_to_string(&file).unwrap()).unwrap()["channels"][0]["seller"].as_str().unwrap().to_string());
        // No SOL yet: refused, saying how much.
        let (status, v) = send_http(port, "POST", "/v1/openhydra/channels/leave", &[&auth], &leave).await;
        assert_eq!((status, v["code"].as_str()), (409, Some("needs_sol")), "{v}");
        println!("REFUSAL | leaving with no SOL | {}", v["error"]);
        tokio::task::block_in_place(|| {
            let id = rpc.airdrop(&me, 1_000_000).unwrap();
            rpc.confirm(&id, Duration::from_secs(60)).unwrap();
        });
        let (status, v) = send_http(port, "POST", "/v1/openhydra/channels/leave", &[&auth], &leave).await;
        assert_eq!((status, v["leaving"]["phase"].as_str()), (200, Some("waiting")), "{v}");
        let ends = v["leaving"]["ends_at"].as_i64().unwrap();
        // A restart reads the countdown back from the file.
        tokio::task::block_in_place(|| {
            crate::paychan::rpc::test_hooks::accept_genesis(svm::NETWORK_MAINNET, &rpc.genesis_hash().unwrap());
            let again = Buyer::new(Wallet::from_key(w.buyer.clone()), svm::Address([0; 32]), crate::paychan::rpc::Rpc::new(rpc.endpoint_urls().join(","), crate::http::ReqwestClient::new().unwrap()), Some(file.clone()), svm::NETWORK_MAINNET.into(), w.mint).unwrap();
            assert_eq!(again.views()[0].leave_ends_at, Some(ends), "the countdown survives a restart");
            drop(again);
        });
        // The gateway's round finishes it after the grace period, unasked.
        let started = std::time::Instant::now();
        loop {
            tokio::time::sleep(Duration::from_secs(20)).await;
            let (_, v) = send_http(port, "GET", "/v1/openhydra/channels", &[&auth], "").await;
            if v["channels"] == serde_json::json!([]) {
                break;
            }
            assert!(started.elapsed().as_secs() < 1_500, "not finished: {v}");
        }
        println!("B1 | left alone after {} s", started.elapsed().as_secs());
        let mint = w.mint;
        tokio::task::block_in_place(move || {
            let usdc = |owner: &svm::Address| rpc.token_account(&svm::associated_token_account(owner, &mint, &token)).unwrap().map_or(0, |t| t.2);
            assert_eq!(usdc(&me), 1_000_000 - first, "everything but the claimed answer back");
            assert_eq!(usdc(&pay_to), first, "the seller has the first answer only");
            assert_eq!(rpc.token_account(&treasury).unwrap().map_or(0, |t| t.2), treasury_before, "nothing to the treasury");
            assert_eq!(rpc.balance(&me).unwrap(), 1_000_000 - 2 * crate::paychan::rpc::LAMPORTS_PER_SIGNATURE, "two transactions' fees, nothing else");
            println!("B1 | buyer {} | payTo {} | treasury {treasury_before} unchanged | buyer SOL {}", usdc(&me), usdc(&pay_to), rpc.balance(&me).unwrap());
            drop(rpc); // the blocking client is dropped here too
        });
    }

    /// B6: this gateway's own refusal of a provider's price (risen since the channel opened, or over
    /// the beta's cap) is a payment refusal like a provider's: 402 `payment_required` on every
    /// surface, OpenAI and Anthropic, buffered and streamed.
    #[tokio::test]
    async fn a_refused_price_is_answered_402_on_every_surface() {
        let metrics = || Arc::new(Metrics::new());
        let now = std::time::Instant::now;
        let why = "m's price rose to 0.20 in, 0.80 out USDC per million tokens since the channel opened at 0.10 in, 0.40 out: accept the new price first";
        let refused = || {
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            let e = crate::adapter::AdapterError::Provider(format!("{}{why}", crate::serve::PAYMENT_REFUSAL));
            tx.try_send(GatewayEvent::Error(e.to_string(), error_class(&e), error_details(&e))).unwrap();
            drop(tx);
            rx
        };
        let read = |r: Response| async move {
            let status = r.status();
            (status, serde_json::from_slice::<Value>(&axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap()).unwrap())
        };
        for (status, v) in [
            read(buffered_response("id".into(), "m".into(), 0, refused(), now(), metrics()).await).await,
            read(openai_stream("id".into(), "m".into(), 0, true, Some(STREAM_REFUSAL_WAIT), refused(), now(), metrics()).await).await,
        ] {
            assert_eq!((status, v["error"]["type"].as_str()), (StatusCode::PAYMENT_REQUIRED, Some("payment_required")));
            assert!(v["error"]["message"].as_str().unwrap().contains("accept the new price"), "{v}");
        }
        for (status, v) in [
            read(anthropic_buffered_response("id".into(), "m".into(), refused(), now(), metrics()).await).await,
            read(anthropic_stream("id".into(), "m".into(), Some(STREAM_REFUSAL_WAIT), refused(), now(), metrics()).await).await,
        ] {
            assert_eq!((status, v["type"].as_str(), v["error"]["type"].as_str()), (StatusCode::PAYMENT_REQUIRED, Some("error"), Some("payment_required")));
        }
    }

    /// Review 26 Nov: with our key in `x-api-key`, any Bearer at all gets in, and the rate limiter
    /// keyed callers by that unchecked Bearer, so a fresh random one per request dodged the limits.
    #[tokio::test]
    async fn a_random_bearer_beside_our_key_gets_no_fresh_rate_limit() {
        let key = format!("oh-{}", "cd".repeat(32));
        let limits = RateLimitConfig { rps: 0.001, burst: 1.0, max_inflight: 0, max_tracked: 100 };
        let (port, _dir) = serve_test_gateway_limited(Some(&key), limits).await;
        let ours = format!("x-api-key: {key}");
        assert!(models_status(port, &[&ours, "Authorization: Bearer random-1"]).await.contains(" 200 "), "the one request the bucket holds");
        let second = models_status(port, &[&ours, "Authorization: Bearer random-2"]).await;
        assert!(second.contains(" 429 "), "a different Bearer is the same caller: {second}");
    }

    #[tokio::test]
    async fn a_keyed_gateway_refuses_requests_without_its_key() {
        let key = format!("oh-{}", "ab".repeat(32));
        let (port, _dir) = serve_test_gateway(Some(&key)).await;
        assert!(models_status(port, &[]).await.contains(" 401 "), "no key");
        assert!(models_status(port, &["Authorization: Bearer oh-local"]).await.contains(" 401 "), "the old placeholder");
        assert!(models_status(port, &[&format!("Authorization: Bearer {key}")]).await.contains(" 200 "));
        assert!(models_status(port, &[&format!("x-api-key: {key}")]).await.contains(" 200 "), "Anthropic-style header");
        // Claude Code with another service's token left in ANTHROPIC_AUTH_TOKEN: a foreign Bearer
        // beside our x-api-key is let in, and a foreign key in both is not.
        let foreign = "Authorization: Bearer sk-other-service";
        assert!(models_status(port, &[foreign, &format!("x-api-key: {key}")]).await.contains(" 200 "), "our key in x-api-key");
        assert!(models_status(port, &[foreign, "x-api-key: sk-other"]).await.contains(" 401 "), "neither is ours");
        assert!(models_status(port, &[&format!("Authorization: Bearer {key}"), "x-api-key: sk-other"]).await.contains(" 200 "));
        // `/metrics` names the models served and who served them: it takes the key too.
        assert!(get_status(port, "/metrics", &[]).await.contains(" 401 "), "metrics without the key");
        assert!(get_status(port, "/metrics", &[&format!("Authorization: Bearer {key}")]).await.contains(" 200 "));
        // Liveness stays open.
        assert!(get_status(port, "/health", &[]).await.contains(" 200 "));
    }

    #[test]
    fn a_card_providers_failure_reaches_the_client_with_what_it_can_do() {
        let e = crate::adapter::AdapterError::CardUnavailable(Box::new(crate::adapter::CardUnavailable {
            message: "qwen: the card's provider is offline.".into(),
            model: "qwen".into(),
            private: false,
            reason: "offline".into(),
            providers: vec!["…a1b2c3".into()],
            alternatives: 2,
            fallback: "ask".into(),
            membership_refused: false,
        }));
        let body = error_body(&e.to_string(), error_class(&e).1, error_details(&e));
        assert_eq!(body["type"], "card_provider_unavailable");
        assert_eq!(body["code"], "offline");
        assert_eq!(body["openhydra"]["alternatives"], 2);
        assert_eq!(body["openhydra"]["private"], false);
        assert_eq!(body["openhydra"]["fallback"], "ask");
        assert!(body["openhydra"].get("message").is_none(), "the message is said once");
        let a = anthropic_error_value(&e.to_string(), "card_provider_unavailable", error_details(&e));
        assert_eq!(a["error"]["openhydra"]["reason"], "offline");
        // Any other error carries no details.
        assert_eq!(error_body("x", "upstream_error", None)["code"], Value::Null);
    }

    #[tokio::test]
    async fn a_fallback_choice_that_isnt_one_is_refused() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let (port, _dir) = serve_test_gateway(None).await;
        let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
        let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        s.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nx-openhydra-fallback: always\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).await.unwrap();
        assert!(out.lines().next().unwrap_or_default().contains(" 400 "), "{out}");
        assert!(out.contains("ask, same-version, never"), "{out}");
    }

    #[tokio::test]
    async fn an_avoid_list_that_isnt_peer_ids_is_refused() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let (port, _dir) = serve_test_gateway(None).await;
        for avoid in [r#"["not-a-peer"]"#, &format!("[{}]", vec![format!("{:?}", PEER); 9].join(","))] {
            let body = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"openhydra":{{"avoid":{avoid}}}}}"#);
            let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
            s.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).await.unwrap();
            assert!(out.lines().next().unwrap_or_default().contains(" 400 "), "{out}");
            assert!(out.contains(BAD_AVOID), "{out}");
        }
    }

    /// 18 Dec 2026 (E1, both systems): llama.cpp stopped while this computer's own provider still
    /// listed its model. A chat held here is told at once that the model isn't available on this
    /// computer (the designed words, with "Ask another computer"), not "that computer couldn't finish
    /// the answer" for about 75 s; and the provider looks at its engines again. Not held here, the
    /// provider's own words stand; an engine that answered with an error of its own stays an error.
    #[test]
    fn a_chat_held_here_whose_engine_was_stopped_is_told_not_here_at_once() {
        use std::io::{Read, Write};
        struct Stale(crate::adapters::llama_cpp::LlamaCppAdapter<crate::http::ReqwestClient>);
        impl EngineAdapter for Stale {
            fn engine_name(&self) -> &'static str {
                "llama.cpp"
            }
            // Listed as detection last saw it: the engine was stopped since.
            fn detect_models(&self) -> Result<Vec<crate::adapter::DetectedModel>, crate::adapter::AdapterError> {
                Ok(vec![crate::adapter::DetectedModel { engine_ref: "m".into(), canonical_id: String::new(), family: String::new(), params: String::new(), quant: String::new(), size_bytes: 0, weight_digest: String::new(), tool_calling: Default::default(), decision: Default::default() }])
            }
            fn serve_stream(&self, r: &InferenceRequest, on: &mut dyn FnMut(&str)) -> Result<crate::adapter::ServeOutcome, crate::adapter::AdapterError> {
                self.0.serve_stream(r, on)
            }
        }
        openhydra_network::node::disable_mdns();
        let start = |dir: &std::path::Path| {
            NetworkHandle::start(openhydra_network::node::NodeConfig {
                identity_path: dir.join("id.key"),
                listen_addrs: vec!["/ip4/127.0.0.1/tcp/0".into()],
                bootstrap_peers: vec![],
                enable_peer_relay: false,
                enable_connection_reversal: false,
                pcp_gateway: None,
                public_relays: openhydra_network::relay::PublicRelays::Off,
                reserve_relays: openhydra_network::relay::ReservePolicy::AllRelays,
                consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
                provides: false,
            })
            .unwrap()
        };
        // Engine addresses: nothing listening (stopped), and one that answers with its own error.
        let stopped = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let failing = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for c in l.incoming() {
                let Ok(mut c) = c else { continue };
                let mut b = [0u8; 8192];
                let _ = c.read(&mut b);
                let body = r#"{"error":{"message":"boom"}}"#;
                let _ = c.write_all(format!("HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes());
            }
        });
        for (port, here, words, etype) in [
            (stopped, true, "m isn't available on this device now", "not_here"),
            (stopped, false, crate::adapter::NOT_RUNNING_THERE, "upstream_error"),
            (failing, true, "couldn't finish the answer", "upstream_error"),
        ] {
            let (pdir, cdir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
            let cnet = start(cdir.path());
            let stats = Arc::new(crate::status::TransferStats::default());
            let pnet = start(pdir.path());
            let me = pnet.libp2p_peer_id().to_string();
            let until = std::time::Instant::now() + Duration::from_secs(10);
            let addr = loop {
                match pnet.status().unwrap().listen_addrs.into_iter().find(|a| a.starts_with("/ip4/127.0.0.1/tcp/")) {
                    Some(a) => break a,
                    None => {
                        assert!(std::time::Instant::now() < until, "no listen address");
                        std::thread::sleep(Duration::from_millis(20));
                    }
                }
            };
            let provider = Arc::new(
                crate::provider::Provider::new(Stale(crate::live_llamacpp(&format!("http://127.0.0.1:{port}")).unwrap()), pnet)
                    .with_shared_models(["m"])
                    .with_self_consumer(Some(cnet.libp2p_peer_id().to_string()))
                    .with_stats(Arc::clone(&stats)),
            );
            let _ = provider.announce_models();
            {
                let p = Arc::clone(&provider);
                std::thread::spawn(move || p.run_inbound(Duration::from_millis(20), Duration::from_secs(3600), 2));
            }
            cnet.pin_peer_addrs(&me, &[addr]).unwrap();
            let node = Arc::new(ConsumerNode::new(cnet).with_self_provider(Some(me.clone())));
            assert!(node.serves_here("m"), "the provider still lists it");
            let permit = Arc::new(tokio::sync::Semaphore::new(1)).try_acquire_owned().unwrap();
            let msgs = vec![ChatMessage { role: "user".into(), content: "hi".into(), ..Default::default() }];
            let only = Some(std::collections::HashSet::from([me.clone()]));
            let t = std::time::Instant::now();
            let (mut rx, _) = spawn_worker(node, ("m".into(), only, false), Vec::new(), msgs, Some(4), None, Vec::new(), None, None, None, false, Default::default(), permit, None, here);
            let mut last = None;
            while let Some(ev) = rx.blocking_recv() {
                last = Some(ev);
            }
            let Some(GatewayEvent::Error(text, (_, kind), _)) = last else { panic!("{port} {here}: no error") };
            assert!(text.contains(words) && kind == etype, "here {here}: {kind}: {text}");
            assert!(t.elapsed() < Duration::from_secs(20), "{:?}", t.elapsed());
            // The provider looks at its engines again when the engine is gone, not for its own error
            // (it notes that just after sending its answer).
            let until = std::time::Instant::now() + Duration::from_secs(10);
            while stats.announce_requests.requested() == 0 && port == stopped && std::time::Instant::now() < until {
                std::thread::sleep(Duration::from_millis(10));
            }
            std::thread::sleep(Duration::from_millis(100));
            assert_eq!(stats.announce_requests.requested(), u64::from(port == stopped), "here {here}");
        }
    }

    /// The app's chat with a model of this computer (17 Dec 2026): when this computer doesn't serve
    /// it, a plain refusal, never another computer; by the body's option or the header.
    #[tokio::test]
    async fn a_chat_for_this_computer_only_never_goes_elsewhere() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let (port, _dir) = serve_test_gateway(None).await;
        for (extra, header) in [(r#","openhydra":{"here":true}"#, ""), ("", "x-openhydra-here: 1\r\n")] {
            let body = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}]{extra}}}"#);
            let mut s = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
            s.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n{header}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).await.unwrap();
            assert!(out.lines().next().unwrap_or_default().contains(" 503 "), "{out}");
            assert!(out.contains("isn't available on this device now") && out.contains("not_here"), "{out}");
        }
    }

    /// Decision models (18 Dec 2026): a chat naming a decision model of this computer gets a 400 that
    /// says what it is, on both surfaces, naming no engine.
    #[tokio::test]
    async fn a_chat_naming_a_decision_model_here_is_told_what_it_is() {
        for resp in [dispatch_err_openai(DispatchErr::Decision("d3:2b".into())), dispatch_err_anthropic(DispatchErr::Decision("d3:2b".into()))] {
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let body = axum::body::to_bytes(resp.into_body(), 1 << 16).await.unwrap();
            let text = String::from_utf8_lossy(&body).to_string();
            assert!(text.contains("d3:2b is a decision model") && text.contains("OpenHydra can't ask it that way yet") && text.contains("invalid_request_error"), "{text}");
            assert!(!text.to_ascii_lowercase().contains("ollama") && !text.contains("llama.cpp") && !text.contains("LM Studio"));
        }
    }

    /// A real (ed25519) libp2p peer id.
    const PEER: &str = "12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT";

    #[test]
    fn an_avoid_list_is_peer_ids_and_short() {
        assert_eq!(parse_avoid(&[]), Some(Default::default()));
        assert_eq!(parse_avoid(&[format!(" {PEER} ")]).unwrap().into_iter().collect::<Vec<_>>(), [PEER]);
        assert!(parse_avoid(&["12D3Koo".into()]).is_none());
        assert!(parse_avoid(&["../etc".into()]).is_none());
        assert!(parse_avoid(&vec![PEER.to_string(); MAX_AVOID]).is_some());
        assert!(parse_avoid(&vec![PEER.to_string(); MAX_AVOID + 1]).is_none());
    }

    #[tokio::test]
    async fn a_keyless_gateway_refuses_web_pages() {
        let (port, _dir) = serve_test_gateway(None).await;
        assert!(models_status(port, &[]).await.contains(" 200 "), "a local tool sends no Origin");
        assert!(models_status(port, &["Origin: https://evil.example"]).await.contains(" 403 "));
        assert!(models_status(port, &["Origin: null"]).await.contains(" 403 "), "sandboxed frame / file page");
        assert!(models_status(port, &["Origin: http://localhost:3000"]).await.contains(" 200 "), "a local dev page");
        assert!(models_status(port, &["Origin: http://127.0.0.1.evil.example"]).await.contains(" 403 "));
    }

    #[test]
    fn loopback_origins_are_only_loopback_pages() {
        for ok in ["http://localhost", "http://localhost:1420", "https://127.0.0.1:8443", "http://[::1]:3000"] {
            assert!(is_loopback_origin(ok), "{ok}");
        }
        for bad in ["null", "tauri://localhost", "http://localhost.evil.example", "http://127.0.0.1.nip.io", "https://evil.example", ""] {
            assert!(!is_loopback_origin(bad), "{bad}");
        }
    }

    fn call(name: &str, args: &str) -> ToolCall {
        ToolCall {
            id: format!("call_{name}"),
            kind: "function".into(),
            function: ToolCallFunction { name: name.into(), arguments: args.into() },
        }
    }

    #[test]
    fn tool_calls_are_kept_only_for_offered_tools_with_object_arguments() {
        let offered = offered_tool_names(&[
            json!({ "type": "function", "function": { "name": "read_file" } }),
            json!({ "type": "function", "function": { "name": "list_dir" } }),
        ]);
        assert_eq!(offered.len(), 2);
        // Nothing offered → nothing passed on.
        let (kept, dropped) = filter_tool_calls(vec![call("bash", "{\"cmd\":\"rm -rf ~\"}")], &Default::default());
        assert!(kept.is_empty());
        assert_eq!(dropped, 1);
        let (kept, dropped) = filter_tool_calls(
            vec![
                call("read_file", "{\"path\":\"a\"}"),
                call("bash", "{\"cmd\":\"x\"}"),  // not offered
                call("list_dir", "[1,2]"),            // not an object
                call("list_dir", "not json"),
                call("list_dir", ""),                 // no arguments → {}
            ],
            &offered,
        );
        assert_eq!(dropped, 3);
        assert_eq!(kept.iter().map(|c| c.function.name.as_str()).collect::<Vec<_>>(), ["read_file", "list_dir"]);
        assert_eq!(kept[1].function.arguments, "{}");
    }

    #[test]
    fn tool_calls_are_capped_in_number_and_size() {
        let offered = offered_tool_names(&[json!({ "type": "function", "function": { "name": "f" } })]);
        let (kept, dropped) = filter_tool_calls((0..100).map(|_| call("f", "{}")).collect(), &offered);
        assert_eq!((kept.len(), dropped), (MAX_TOOL_CALLS, 100 - MAX_TOOL_CALLS));
        let big = format!("{{\"x\":\"{}\"}}", "a".repeat(MAX_TOOL_CALL_BYTES));
        let (kept, _) = filter_tool_calls(vec![call("f", &big), call("f", "{}")], &offered);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].function.arguments, "{}");
    }

    fn kp(model: &str, oh: &str, lib: &str) -> openhydra_network::types::KnownProvider {
        openhydra_network::types::KnownProvider {
            model_id: model.into(),
            openhydra_peer_id: oh.into(),
            libp2p_peer_id: lib.into(),
            public_key: String::new(),
            updated_unix_ms: 0,
            source: String::new(),
        }
    }

    fn cands(providers: Vec<openhydra_network::types::KnownProvider>) -> crate::consumer::AutoCandidates {
        crate::consumer::AutoCandidates { providers, ..Default::default() }
    }

    /// `auto`'s next choices when its first fails before answering (review 11 Nov, live on AWS: a
    /// revoked swarm card failed every tool request; this machine's engine down failed every
    /// request), by the same rules: a swarm member's never leave the swarm.
    #[test]
    fn auto_has_next_choices_by_the_same_rules() {
        use openhydra_protocol::trust::AuthenticityTier::*;
        let tools = AutoNeeds { tools: true, ..Default::default() };
        // A member: this machine's small model, two swarm cards, and a public model it must not use.
        let mut c = cands(vec![
            kp("qwen2.5:0.5b", "me", "12D3Me"),
            kp("Qwen/Qwen2.5-7B-Instruct", "lt", "12D3Lt"),
            kp("qwen2.5-coder:1.5b", "mt", "12D3Mt"),
            kp("llama3.1:70b", "pub", "12D3Pub"),
        ]);
        c.self_provider = Some("12D3Me".into());
        c.swarm_only = true;
        c.tiers.insert(("12D3Pub".into(), "llama3.1:70b".into()), HardwareAttested);
        c.earned.insert(("12D3Pub".into(), "llama3.1:70b".into()), 90.0);
        for (m, p) in [("Qwen/Qwen2.5-7B-Instruct", "12D3Lt"), ("qwen2.5-coder:1.5b", "12D3Mt")] {
            c.card_models.push(m.into());
            c.swarm_card_models.push(m.into());
            c.card_providers.insert(m.into(), [p.to_string()].into());
        }
        let names = |alts: &[AutoAlternate]| alts.iter().map(|(m, s, _)| (m.clone(), *s)).collect::<Vec<_>>();

        // A tool request goes to the swarm's 7B; if that card fails (revoked), this machine's after all.
        assert_eq!(pick_auto(&c, None, tools), Ok(("Qwen/Qwen2.5-7B-Instruct".into(), AutoStep::Card)));
        let next = auto_alternates(&c, None, tools, "Qwen/Qwen2.5-7B-Instruct", AutoStep::Card, MAX_AUTO_ALTERNATES);
        assert_eq!(names(&next), vec![("qwen2.5:0.5b".to_string(), AutoStep::OwnMachine)]);
        assert_eq!(next[0].2, Some(["12D3Me".to_string()].into()), "only this machine's provider");

        // No tools: this machine first; if its engine is down, the swarm's cards, never the public model.
        assert_eq!(pick_auto(&c, None, AutoNeeds::default()), Ok(("qwen2.5:0.5b".into(), AutoStep::OwnMachine)));
        let next = auto_alternates(&c, None, AutoNeeds::default(), "qwen2.5:0.5b", AutoStep::OwnMachine, MAX_AUTO_ALTERNATES);
        assert_eq!(next.len(), 2);
        assert!(next.iter().all(|(m, s, only)| *s == AutoStep::Card && m != "llama3.1:70b" && only.as_ref().is_some_and(|o| !o.contains("12D3Pub"))), "{next:?}");

        // Not in a swarm: the public network's trusted provider is a next choice.
        c.swarm_only = false;
        let next = auto_alternates(&c, None, AutoNeeds::default(), "qwen2.5:0.5b", AutoStep::OwnMachine, 3);
        assert_eq!(next.iter().filter(|(m, _, _)| m == "llama3.1:70b").count(), 1, "{next:?}");
        // Nothing else to choose: no next choice.
        let lone = cands(vec![kp("qwen2.5:0.5b", "me", "12D3Me")]);
        let lone = crate::consumer::AutoCandidates { self_provider: Some("12D3Me".into()), ..lone };
        assert!(auto_alternates(&lone, None, AutoNeeds::default(), "qwen2.5:0.5b", AutoStep::OwnMachine, MAX_AUTO_ALTERNATES).is_empty());
        // Review 11 Nov: this machine shares three models and its engine is down. After its first
        // choice fails, the next choices are the swarm's cards, not this machine's other models.
        let mut three = cands(vec![
            kp("qwen2.5:0.5b", "me", "12D3Me"),
            kp("qwen2.5:1.5b", "me", "12D3Me"),
            kp("llama3.2:3b", "me", "12D3Me"),
            kp("qwen2.5-coder:1.5b", "mt", "12D3Mt"),
        ]);
        three.self_provider = Some("12D3Me".into());
        three.swarm_only = true;
        three.card_models = vec!["qwen2.5-coder:1.5b".into()];
        three.swarm_card_models = vec!["qwen2.5-coder:1.5b".into()];
        three.card_providers.insert("qwen2.5-coder:1.5b".into(), ["12D3Mt".to_string()].into());
        let (first, step) = pick_auto(&three, None, AutoNeeds::default()).unwrap();
        assert_eq!(step, AutoStep::OwnMachine);
        let next = auto_alternates(&three, None, AutoNeeds::default(), &first, step, MAX_AUTO_ALTERNATES);
        assert_eq!(names(&next), vec![("qwen2.5-coder:1.5b".to_string(), AutoStep::Card)], "not this machine's other models");
        // A card skipped for now (its provider refused this node) isn't one of auto's choices, but a
        // pin may still name it.
        three.skipped_cards.insert("qwen2.5-coder:1.5b".into());
        assert!(auto_alternates(&three, None, AutoNeeds::default(), &first, step, MAX_AUTO_ALTERNATES).is_empty());
        assert!(pin_reachable(&three, "qwen2.5-coder:1.5b"), "a pin isn't dropped while the card is skipped");
        assert!(auto_fallback_text(&[("a".into(), "x".into()), ("b".into(), "y".into())]).contains("`a`, then `b`"));
    }

    /// A tool request: this machine first when its model is big enough; when this machine's
    /// models are all too small, a fitting model from the user's swarm; else this machine's after
    /// all, never the public network (Sam, 11 Nov).
    #[test]
    fn a_tool_request_falls_back_from_a_tiny_own_model_to_the_swarm_never_to_the_public() {
        let tools = AutoNeeds { tools: true, ..Default::default() };
        let pick = |c: &crate::consumer::AutoCandidates, n: AutoNeeds| pick_auto(c, None, n).map(|(m, s)| (m, s));
        let mut c = cands(vec![
            kp("qwen2.5:0.5b", "me", "12D3Me"),
            kp("qwen2.5-coder:32b", "s", "12D3Swarm"),
            kp("llama3.1:70b", "pub", "12D3Pub"),
        ]);
        c.self_provider = Some("12D3Me".into());
        c.tiers.insert(("12D3Pub".into(), "llama3.1:70b".into()), openhydra_protocol::trust::AuthenticityTier::HardwareAttested);
        // Not a tool request: this machine, however small.
        assert_eq!(pick(&c, AutoNeeds::default()), Ok(("qwen2.5:0.5b".into(), AutoStep::OwnMachine)));
        // A tool request, no swarm: this machine's small model still, not the public 70b.
        assert_eq!(pick(&c, tools), Ok(("qwen2.5:0.5b".into(), AutoStep::OwnMachine)));
        // A swarm card with a model big enough: the swarm.
        c.card_models = vec!["qwen2.5-coder:32b".into()];
        c.swarm_card_models = vec!["qwen2.5-coder:32b".into()];
        c.card_providers.insert("qwen2.5-coder:32b".into(), ["12D3Swarm".to_string()].into());
        assert_eq!(pick(&c, tools), Ok(("qwen2.5-coder:32b".into(), AutoStep::Card)));
        assert_eq!(auto_providers(&c, "qwen2.5-coder:32b", AutoStep::Card), Some(["12D3Swarm".to_string()].into()));
        // A public card's model never takes a tool request off this machine.
        c.swarm_card_models.clear();
        assert_eq!(pick(&c, tools), Ok(("qwen2.5:0.5b".into(), AutoStep::OwnMachine)));
        // This machine has a big enough model: it stays here.
        c.providers.push(kp("qwen2.5-coder:14b", "me", "12D3Me"));
        c.swarm_card_models = vec!["qwen2.5-coder:32b".into()];
        assert_eq!(pick(&c, tools), Ok(("qwen2.5-coder:14b".into(), AutoStep::OwnMachine)));
    }

    /// A swarm member's `auto` stays inside the swarm: this machine, then the swarm's cards, and
    /// never the public network's reputation, verified or seed providers.
    #[test]
    fn a_swarm_members_auto_never_falls_back_to_the_public_network() {
        use openhydra_protocol::trust::AuthenticityTier::*;
        let mut c = cands(vec![kp("llama3.1:70b", "pub", "12D3Pub"), kp("qwen3:8b", "s", "12D3Swarm")]);
        c.tiers.insert(("12D3Pub".into(), "llama3.1:70b".into()), HardwareAttested);
        c.earned.insert(("12D3Pub".into(), "llama3.1:70b".into()), 90.0);
        // Not a member: the public network's verified provider is fair game.
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("llama3.1:70b"));
        // A member with nothing on this machine or in its swarm: refused, not sent to the public.
        c.swarm_only = true;
        assert_eq!(pick_auto(&c, None, AutoNeeds::default()), Err(AutoMiss::NothingInSwarm));
        // The swarm's card serves: that.
        c.card_models = vec!["qwen3:8b".into()];
        c.swarm_card_models = vec!["qwen3:8b".into()];
        c.card_providers.insert("qwen3:8b".into(), ["12D3Swarm".to_string()].into());
        assert_eq!(pick_auto(&c, None, AutoNeeds::default()), Ok(("qwen3:8b".into(), AutoStep::Card)));
        // The operator's preference counts only inside the swarm, and goes only to its providers.
        c.card_models.clear();
        c.swarm_card_models.clear();
        assert_eq!(pick_auto(&c, Some("llama3.1:70b"), AutoNeeds::default()), Err(AutoMiss::NothingInSwarm));
        c.card_models = vec!["qwen3:8b".into()];
        c.swarm_card_models = vec!["qwen3:8b".into()];
        assert_eq!(pick_auto(&c, Some("qwen3:8b"), AutoNeeds::default()), Ok(("qwen3:8b".into(), AutoStep::Preferred)));
        assert_eq!(auto_providers(&c, "qwen3:8b", AutoStep::Preferred), Some(["12D3Swarm".to_string()].into()));
        // A `/model` pin follows the same rule (audit 11 Nov, finding 5): a public model pinned by a
        // swarm member isn't used, and the `/model` reply says so.
        assert!(pin_reachable(&c, "qwen3:8b"));
        assert!(!pin_reachable(&c, "llama3.1:70b"), "a pinned public model isn't used inside a swarm");
        assert!(pin_outside_swarm_note("llama3.1:70b").contains("private swarm"));
        // The reply says why.
        assert!(NOTHING_IN_SWARM.contains("stays inside your private swarm"));
        // Outside a swarm the pin is used as before.
        c.swarm_only = false;
        assert!(pin_reachable(&c, "llama3.1:70b"));
    }

    /// On a keyed private network every provider is the organisation's: a tool request with only
    /// too-small own models goes to a bigger model there, and to this machine's if there is none.
    #[test]
    fn on_a_keyed_network_a_tool_request_uses_the_organisations_bigger_model() {
        use openhydra_protocol::trust::AuthenticityTier::*;
        let tools = AutoNeeds { tools: true, ..Default::default() };
        let mut c = cands(vec![kp("qwen2.5:0.5b", "me", "12D3Me"), kp("qwen2.5-coder:32b", "org", "12D3Org")]);
        c.self_provider = Some("12D3Me".into());
        c.private_network = true;
        c.tiers.insert(("12D3Org".into(), "qwen2.5-coder:32b".into()), ReputationRedundant);
        assert_eq!(pick_auto(&c, None, tools), Ok(("qwen2.5-coder:32b".into(), AutoStep::Verified)));
        c.tiers.clear();
        assert_eq!(pick_auto(&c, None, tools), Ok(("qwen2.5:0.5b".into(), AutoStep::OwnMachine)), "nobody bigger: this machine");
    }

    #[test]
    fn auto_never_picks_a_model_only_unknown_peers_serve() {
        let c = cands(vec![kp("0", "evil", "12D3Evil"), kp("qwen2.5:7b", "a", "12D3A")]);
        assert_eq!(pick_auto_model(&c, None), None);
        // Several peer ids announcing one model cost nothing: a count is not trust.
        let c = cands(vec![kp("0", "evil", "12D3Evil"), kp("0", "evil2", "12D3Evil2"), kp("0", "evil3", "12D3Evil3")]);
        assert_eq!(pick_auto_model(&c, None), None);
        assert_eq!(pick_auto_model(&cands(vec![]), Some("x")), None);
    }

    #[test]
    fn auto_prefers_override_then_own_then_cards_then_reputation_then_verified() {
        use openhydra_protocol::trust::AuthenticityTier::*;
        let mut c = cands(vec![
            kp("0", "evil", "12D3Evil"),
            kp("0", "evil2", "12D3Evil2"),
            kp("popular", "p1", "12D3P1"),
            kp("popular", "p2", "12D3P2"),
            kp("trusted", "t", "12D3T"),
            kp("verified", "v", "12D3V"),
            kp("mine", "me", "12D3Me"),
        ]);
        c.self_provider = Some("12D3Me".into());
        c.card_models = vec!["carded".into()];
        c.earned.insert(("12D3T".into(), "trusted".into()), 70.0);
        c.tiers.insert(("12D3V".into(), "verified".into()), HardwareAttested);
        // 1. an override that is served wins; one that isn't served is ignored
        assert_eq!(pick_auto_model(&c, Some("popular")).as_deref(), Some("popular"));
        assert_eq!(pick_auto_model(&c, Some("carded")).as_deref(), Some("carded"));
        assert_eq!(pick_auto_model(&c, Some("not-served")).as_deref(), Some("mine"));
        // 2. own provider
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("mine"));
        // 3. cards
        c.self_provider = None;
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("carded"));
        // 4. earned reputation above neutral
        c.card_models.clear();
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("trusted"));
        // …but not at or below neutral, and not from standing earned on another model
        c.earned.insert(("12D3T".into(), "trusted".into()), 50.0);
        c.earned.insert(("12D3T".into(), "other-model".into()), 99.0);
        // 5. a provider this node verified (A1+), highest tier first
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("verified"));
        c.tiers.insert(("12D3P1".into(), "popular".into()), ReputationRedundant);
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("verified"));
        c.tiers.remove(&("12D3V".to_string(), "verified".to_string()));
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("popular"));
        // Nothing earned or verified: no pick, however many providers announce a model.
        c.tiers.clear();
        assert_eq!(pick_auto_model(&c, None), None);
    }

    #[test]
    fn auto_only_picks_what_the_authenticity_floor_will_route_to() {
        use openhydra_protocol::trust::AuthenticityTier::*;
        let mut c = cands(vec![kp("mine", "me", "12D3Me"), kp("carded", "c", "12D3C"), kp("trusted", "t", "12D3T"), kp("strong", "s", "12D3S")]);
        c.self_provider = Some("12D3Me".into());
        c.card_models = vec!["carded".into(), "card-only".into()];
        c.earned.insert(("12D3T".into(), "trusted".into()), 70.0);
        c.tiers.insert(("12D3T".into(), "trusted".into()), ReputationRedundant);
        c.tiers.insert(("12D3S".into(), "strong".into()), EnergyFingerprintPossession);
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("mine"));
        // At A1, own and card providers below it are skipped (routing would refuse them).
        c.floor = Some(ReputationRedundant);
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("trusted"));
        assert_eq!(pick_auto_model(&c, Some("mine")).as_deref(), Some("trusted"), "a preferred model below the floor is skipped");
        // A card whose provider clears the floor still comes first.
        c.tiers.insert(("12D3C".into(), "carded".into()), ReputationRedundant);
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("carded"));
        // At A2 only the strong provider remains.
        c.floor = Some(EnergyFingerprintPossession);
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("strong"));
        c.floor = Some(HardwareAttested);
        assert_eq!(pick_auto_model(&c, None), None);
    }

    fn seed_kp(model: &str, lib: &str, key: &str) -> openhydra_network::types::KnownProvider {
        openhydra_network::types::KnownProvider { public_key: key.into(), ..kp(model, lib, lib) }
    }

    #[test]
    fn a_tool_request_skips_models_too_small_for_tools() {
        let tools = AutoNeeds { tools: true, ..Default::default() };
        let mut c = cands(vec![kp("llama3.2:1b", "a", "12D3A"), kp("qwen3:8b", "b", "12D3B")]);
        c.earned.insert(("12D3A".into(), "llama3.2:1b".into()), 90.0);
        c.earned.insert(("12D3B".into(), "qwen3:8b".into()), 60.0);
        // Without tools the better-reputed provider's model wins, however small.
        assert_eq!(pick_auto(&c, None, AutoNeeds::default()), Ok(("llama3.2:1b".into(), AutoStep::Reputation)));
        // A coding agent's request (tools) never lands on the 1B model.
        assert_eq!(pick_auto(&c, None, tools), Ok(("qwen3:8b".into(), AutoStep::Reputation)));
        // Only small models trusted: a clear refusal naming them, not a 1B answer.
        c.earned.remove(&("12D3B".to_string(), "qwen3:8b".to_string()));
        assert_eq!(pick_auto(&c, None, tools), Err(AutoMiss::TooSmallForTools(vec!["llama3.2:1b".into()])));
        assert!(too_small_for_tools_message(&["llama3.2:1b".into()]).contains("`llama3.2:1b`"));
        // A name with no size isn't judged; 4B and below is too small; above isn't.
        assert!(!too_small_for_tools("llama3.2") && too_small_for_tools("qwen3:4b") && !too_small_for_tools("qwen3:8b"));
        // The operator's own preference is honoured as asked.
        assert_eq!(pick_auto(&c, Some("llama3.2:1b"), tools), Ok(("llama3.2:1b".into(), AutoStep::Preferred)));
        // So is a model this machine serves: the request stays here rather than going to another machine.
        c.self_provider = Some("12D3A".into());
        assert_eq!(pick_auto(&c, None, tools), Ok(("llama3.2:1b".into(), AutoStep::OwnMachine)));
    }

    #[test]
    fn within_a_source_the_larger_model_wins() {
        let mut c = cands(vec![kp("llama3.2:1b", "me", "12D3Me"), kp("qwen3:14b", "me", "12D3Me"), kp("aaa-unsized", "me", "12D3Me")]);
        c.self_provider = Some("12D3Me".into());
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("qwen3:14b"), "not the alphabetically first");
        c.self_provider = None;
        c.card_models = vec!["gemma3:1b".into(), "qwen3:8b".into()];
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("qwen3:8b"));
    }

    #[test]
    fn a_newcomer_gets_a_model_an_openhydra_seed_serves() {
        let seed_key = "ab".repeat(32);
        let mut c = cands(vec![
            seed_kp("qwen3:8b", "12D3Seed", &seed_key),
            kp("qwen3:32b", "evil", "12D3Evil"),
            kp("llama3.2:1b", "x", "12D3X"),
        ]);
        // No seed list: nothing is trusted, as before.
        assert_eq!(pick_auto(&c, None, AutoNeeds::default()), Err(AutoMiss::Nothing));
        // With it, the seed's model — never the bigger one an unknown peer announces.
        c.seeds.insert(seed_key.clone());
        assert_eq!(pick_auto(&c, None, AutoNeeds::default()), Ok(("qwen3:8b".into(), AutoStep::Seed)));
        assert_eq!(pick_auto(&c, None, AutoNeeds { tools: true, ..Default::default() }), Ok(("qwen3:8b".into(), AutoStep::Seed)));
        // A key announced in upper case still matches.
        c.providers[0].public_key = seed_key.to_uppercase();
        assert_eq!(pick_auto_model(&c, None).as_deref(), Some("qwen3:8b"));
        // The user's own history comes first.
        c.earned.insert(("12D3X".into(), "llama3.2:1b".into()), 70.0);
        assert_eq!(pick_auto(&c, None, AutoNeeds::default()), Ok(("llama3.2:1b".into(), AutoStep::Reputation)));
        // …unless it's too small for the request's tools: then the seed's model.
        assert_eq!(pick_auto(&c, None, AutoNeeds { tools: true, ..Default::default() }), Ok(("qwen3:8b".into(), AutoStep::Seed)));
        // A seed below the request's authenticity floor is skipped like any provider.
        c.floor = Some(openhydra_protocol::trust::AuthenticityTier::ReputationRedundant);
        assert_eq!(pick_auto(&c, None, AutoNeeds::default()), Err(AutoMiss::Nothing));
    }

    #[test]
    fn a_peer_announcing_claude_codes_model_id_doesnt_get_its_requests() {
        let known = vec!["claude-sonnet-4-5-20250929".to_string(), "qwen3:8b".to_string()];
        // On /v1/messages Claude Code's own id goes through `auto`, however many peers announce it.
        assert!(!served_as_named("claude-sonnet-4-5-20250929", true, &known));
        assert!(!served_as_named("Claude-Opus-4", true, &["Claude-Opus-4".to_string()]));
        // A real model named there, and any model on the OpenAI surface, is used as named.
        assert!(served_as_named("qwen3:8b", true, &known));
        assert!(served_as_named("claude-sonnet-4-5-20250929", false, &known));
        assert!(!served_as_named("llama3.2:1b", true, &known));
        // Only Claude Code's own ids are bridged; an unlisted model the user named goes as named
        // (review 26 Nov: it was swapped for another without a word).
        assert!(bridged_claude_id("claude-opus-5-5", true) && bridged_claude_id(" Claude-Haiku ", true));
        assert!(!bridged_claude_id("llama3.2:1b", true) && !bridged_claude_id("qwen3-coder:30b", true));
        assert!(!bridged_claude_id("claude-opus-5-5", false), "the OpenAI surface is always strict");
    }

    #[test]
    fn auto_only_sends_the_request_to_the_providers_that_earned_the_pick() {
        let seed_key = "ab".repeat(32);
        let set = |ids: &[&str]| Some(ids.iter().map(|s| s.to_string()).collect::<std::collections::HashSet<_>>());
        // A peer announcing the seed's model doesn't share the seed's place.
        let mut c = cands(vec![seed_kp("qwen3:8b", "12D3Seed", &seed_key), kp("qwen3:8b", "evil", "12D3Evil")]);
        c.seeds.insert(seed_key);
        assert_eq!(pick_auto(&c, None, AutoNeeds::default()), Ok(("qwen3:8b".into(), AutoStep::Seed)));
        assert_eq!(auto_providers(&c, "qwen3:8b", AutoStep::Seed), set(&["12D3Seed"]));
        // Reputation: only the provider this node has history with, on that model.
        c.earned.insert(("12D3Evil".into(), "llama3.2:1b".into()), 90.0);
        c.earned.insert(("12D3Good".into(), "qwen3:8b".into()), 70.0);
        c.providers.push(kp("qwen3:8b", "good", "12D3Good"));
        assert_eq!(auto_providers(&c, "qwen3:8b", AutoStep::Reputation), set(&["12D3Good"]));
        // Verified: only providers at A1 or above.
        c.tiers.insert(("12D3Good".into(), "qwen3:8b".into()), openhydra_protocol::trust::AuthenticityTier::ReputationRedundant);
        assert_eq!(auto_providers(&c, "qwen3:8b", AutoStep::Verified), set(&["12D3Good"]));
        // Own machine and cards name their providers.
        c.self_provider = Some("12D3Me".into());
        assert_eq!(auto_providers(&c, "qwen3:8b", AutoStep::OwnMachine), set(&["12D3Me"]));
        c.card_providers.insert("qwen3:8b".into(), ["12D3Card".to_string()].into());
        assert_eq!(auto_providers(&c, "qwen3:8b", AutoStep::Card), set(&["12D3Card"]));
        // The operator's preferred model goes to any of its providers, as a model named in the request does.
        assert_eq!(auto_providers(&c, "qwen3:8b", AutoStep::Preferred), None);
    }

    #[test]
    fn the_route_header_says_how_the_model_was_chosen() {
        assert_eq!(Route::Requested.header_value(), "requested");
        assert_eq!(Route::Byok.header_value(), "byok");
        assert_eq!(Route::SessionPin.header_value(), "session-pin");
        assert_eq!(Route::Auto(AutoStep::Seed, AutoNeeds::default()).header_value(), "auto:seed");
        assert_eq!(Route::Auto(AutoStep::OwnMachine, AutoNeeds { tools: true, ..Default::default() }).header_value(), "auto:own-machine; tools");
        let resp = with_route(StatusCode::OK.into_response(), "qwen3:8b", Route::Auto(AutoStep::Card, AutoNeeds::default()));
        assert_eq!(resp.headers()[ROUTE_HEADER], "auto:card");
        assert_eq!(resp.headers()[MODEL_HEADER], "qwen3:8b");
        // A client's odd model id is not echoed into a header.
        let resp = with_route(StatusCode::OK.into_response(), "my model\u{7}", Route::Requested);
        assert!(resp.headers().get(MODEL_HEADER).is_none());
        assert_eq!(resp.headers()[ROUTE_HEADER], "requested");
    }

    #[test]
    fn no_auto_model_message_lists_what_is_available() {
        assert!(no_auto_model_message(&[]).contains("no models available"));
        let m = no_auto_model_message(&["a".into(), "b".into()]);
        assert!(m.contains("Choose a model") && m.contains("`a`, `b`"), "{m}");
    }

    // ── Anthropic `/v1/messages` translation ──

    #[test]
    fn ant_string_content_and_system_convert() {
        let req: MessagesRequest = serde_json::from_value(json!({
            "model": "m", "max_tokens": 16,
            "system": "be brief",
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .unwrap();
        let msgs = to_chat_messages(req.system.as_ref(), &req.messages);
        assert_eq!(msgs.len(), 2);
        assert_eq!((msgs[0].role.as_str(), msgs[0].content.as_str()), ("system", "be brief"));
        assert_eq!((msgs[1].role.as_str(), msgs[1].content.as_str()), ("user", "hi"));
    }

    /// The shape Claude Code 2.1.327 sends (captured 26 Nov): the user's prompt, then a `system`
    /// turn of block content. It is attached to the prompt, not made the latest user turn.
    #[test]
    fn a_system_turn_after_the_prompt_joins_it() {
        let req: MessagesRequest = serde_json::from_value(json!({
            "model": "qwen3:8b", "max_tokens": 16,
            "thinking": { "type": "adaptive" }, "output_config": { "effort": "high" },
            "system": [{ "type": "text", "text": "You are Claude Code." }],
            "messages": [
                { "role": "user", "content": [{ "type": "text", "text": "hi" }] },
                { "role": "system", "content": [{ "type": "text", "text": "# Environment\ncwd: /x" }] }
            ]
        }))
        .unwrap();
        let msgs = to_chat_messages(req.system.as_ref(), &req.messages);
        let roles: Vec<&str> = msgs.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["system", "user"]);
        assert_eq!(msgs[1].content, "<system-reminder>\n# Environment\ncwd: /x\n</system-reminder>\n\nhi", "the user's words stay last");

        // After an assistant turn it starts the next user turn, which the user's text then joins;
        // before any conversation it joins the system prompt.
        let req: MessagesRequest = serde_json::from_value(json!({
            "model": "m", "max_tokens": 16,
            "messages": [
                { "role": "system", "content": "early" },
                { "role": "user", "content": "a" },
                { "role": "assistant", "content": "b" },
                { "role": "system", "content": "note" },
                { "role": "user", "content": "c" }
            ]
        }))
        .unwrap();
        let msgs = to_chat_messages(None, &req.messages);
        let got: Vec<(&str, &str)> = msgs.iter().map(|m| (m.role.as_str(), m.content.as_str())).collect();
        assert_eq!(got, [
            ("system", "early"),
            ("user", "a"),
            ("assistant", "b"),
            ("user", "<system-reminder>\nnote\n</system-reminder>\n\nc"),
        ]);

        // After a tool result with nothing following, it joins the system prompt: a trailing user
        // turn of reminders would be what the model answers (review 26 Nov, round 2).
        let req: MessagesRequest = serde_json::from_value(json!({
            "model": "m", "max_tokens": 16,
            "system": "sys",
            "messages": [
                { "role": "user", "content": "list files" },
                { "role": "assistant", "content": [{ "type": "tool_use", "id": "t1", "name": "ls", "input": {} }] },
                { "role": "user", "content": [{ "type": "tool_result", "tool_use_id": "t1", "content": "a.txt" }] },
                { "role": "system", "content": "# Environment\ncwd: /x" }
            ]
        }))
        .unwrap();
        let msgs = to_chat_messages(req.system.as_ref(), &req.messages);
        let roles: Vec<&str> = msgs.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool"], "the tool result stays last");
        assert_eq!(msgs[0].content, "sys\n\n# Environment\ncwd: /x");
    }

    #[test]
    fn ant_tool_roundtrip_converts_to_openai_shapes() {
        let req: MessagesRequest = serde_json::from_value(json!({
            "model": "m", "max_tokens": 16,
            "messages": [
                { "role": "user", "content": [{ "type": "text", "text": "weather?" }] },
                { "role": "assistant", "content": [
                    { "type": "text", "text": "checking" },
                    { "type": "tool_use", "id": "tu_1", "name": "get_weather", "input": { "city": "SF" } }
                ] },
                { "role": "user", "content": [
                    { "type": "tool_result", "tool_use_id": "tu_1", "content": "72F" }
                ] }
            ]
        }))
        .unwrap();
        let msgs = to_chat_messages(req.system.as_ref(), &req.messages);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[1].role, "assistant");
        let tc = msgs[1].tool_calls.as_ref().expect("assistant tool_calls");
        assert_eq!((tc[0].id.as_str(), tc[0].function.name.as_str()), ("tu_1", "get_weather"));
        assert!(tc[0].function.arguments.contains("SF"));
        assert_eq!(msgs[2].role, "tool");
        assert_eq!(msgs[2].tool_call_id.as_deref(), Some("tu_1"));
        assert_eq!(msgs[2].content, "72F");
    }

    #[test]
    fn anthropic_message_object_text_then_tool_use() {
        let mut s = summary(5, 3);
        let obj = anthropic_message_object("msg_1", "m", "hello", &s);
        assert_eq!(obj["type"], "message");
        assert_eq!(obj["content"][0]["type"], "text");
        assert_eq!(obj["content"][0]["text"], "hello");
        assert_eq!(obj["stop_reason"], "end_turn");
        assert_eq!(obj["usage"]["input_tokens"], 3);
        assert_eq!(obj["usage"]["output_tokens"], 5);

        s.tool_calls = vec![ToolCall {
            id: "tu_9".into(),
            kind: "function".into(),
            function: ToolCallFunction { name: "f".into(), arguments: "{\"x\":1}".into() },
        }];
        let obj = anthropic_message_object("msg_2", "m", "", &s);
        assert_eq!(obj["stop_reason"], "tool_use");
        assert_eq!(obj["content"][0]["type"], "tool_use");
        assert_eq!(obj["content"][0]["id"], "tu_9");
        assert_eq!(obj["content"][0]["input"]["x"], 1);
    }

    #[test]
    fn ant_tools_map_to_openai_functions() {
        let req: MessagesRequest = serde_json::from_value(json!({
            "model": "m", "messages": [{ "role": "user", "content": "hi" }],
            "tools": [{ "name": "f", "description": "d", "input_schema": { "type": "object" } }]
        }))
        .unwrap();
        let t = to_openai_tools(&req.tools);
        assert_eq!(t[0]["type"], "function");
        assert_eq!(t[0]["function"]["name"], "f");
        assert_eq!(t[0]["function"]["parameters"]["type"], "object");
    }

    // ── Anthropic streaming translation (the immediate-error branch, deterministically) ──

    /// Drive `anthropic_stream_worker` with a fixed event sequence and return the ordered SSE event
    /// names it emits.
    async fn stream_names(events: Vec<GatewayEvent>) -> Vec<&'static str> {
        let (tx, rx) = tokio::sync::mpsc::channel(events.len().max(1));
        for e in events {
            tx.try_send(e).unwrap();
        }
        drop(tx); // close so the worker's drain loop ends
        let (otx, mut orx) = tokio::sync::mpsc::channel(1024);
        anthropic_stream_worker(
            "msg_x".into(),
            "m".into(),
            Vec::new(),
            rx,
            std::time::Instant::now(),
            Arc::new(Metrics::new()),
            otx,
        )
        .await;
        let mut names = Vec::new();
        while let Ok((name, _)) = orx.try_recv() {
            names.push(name);
        }
        names
    }

    #[tokio::test]
    async fn stream_immediate_error_has_no_message_envelope() {
        // An error as the FIRST frame → a single `error` frame, never a `message_start`.
        let names = stream_names(vec![GatewayEvent::Error("no provider".into(), (StatusCode::SERVICE_UNAVAILABLE, "no_provider"), None)]).await;
        assert_eq!(names, vec!["error"]);
    }

    /// `auto`'s next choice answers (review 11 Nov): the reply names it, on both APIs and both
    /// shapes, and the failed first choice leaves no error behind.
    #[tokio::test]
    async fn a_reply_from_autos_next_choice_carries_its_name() {
        // Anthropic stream: the message starts with the next choice's name, as a normal message.
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        for e in [GatewayEvent::Rerouted("next-model".into()), GatewayEvent::Delta("hi".into()), GatewayEvent::Done(Box::new(summary(1, 2)))] {
            tx.try_send(e).unwrap();
        }
        drop(tx);
        let (otx, mut orx) = tokio::sync::mpsc::channel(64);
        anthropic_stream_worker("msg_x".into(), "first-model".into(), Vec::new(), rx, std::time::Instant::now(), Arc::new(Metrics::new()), otx).await;
        let (name, start) = orx.try_recv().unwrap();
        assert_eq!((name, start["message"]["model"].as_str()), ("message_start", Some("next-model")));

        // OpenAI buffered: the completion's model is the next choice, and the block says what failed.
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let mut s = summary(1, 2);
        s.auto_skipped = vec![("first-model".into(), "the swarm's provider refused the request".into())];
        for e in [GatewayEvent::Rerouted("next-model".into()), GatewayEvent::Delta("hi".into()), GatewayEvent::Done(Box::new(s))] {
            tx.try_send(e).unwrap();
        }
        drop(tx);
        let resp = buffered_response("id".into(), "first-model".into(), 0, rx, std::time::Instant::now(), Arc::new(Metrics::new())).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let v: Value = serde_json::from_slice(&axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap();
        assert_eq!(v["model"], "next-model");
        assert_eq!(v["openhydra"]["auto_fallback"]["tried"][0]["model"], "first-model");
        assert!(v["openhydra"]["auto_fallback"]["text"].as_str().unwrap().contains("first chose `first-model`"));
        // The Anthropic surface says the same.
        let mut s = summary(1, 2);
        s.auto_skipped = vec![("first-model".into(), "refused".into())];
        assert_eq!(anthropic_openhydra(&s)["auto_fallback"]["tried"][0]["model"], "first-model");
        assert!(anthropic_openhydra(&summary(1, 2))["auto_fallback"].is_null());
    }

    #[tokio::test]
    async fn stream_happy_path_is_a_full_message_envelope() {
        let names = stream_names(vec![
            GatewayEvent::Delta("hi".into()),
            GatewayEvent::Done(Box::new(summary(1, 2))),
        ])
        .await;
        assert_eq!(
            names,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
    }

    #[tokio::test]
    async fn stream_done_with_tool_call_emits_tool_use_block() {
        let mut s = summary(3, 2);
        s.tool_calls = vec![ToolCall {
            id: "tu".into(),
            kind: "function".into(),
            function: ToolCallFunction { name: "f".into(), arguments: "{}".into() },
        }];
        let names = stream_names(vec![GatewayEvent::Done(Box::new(s))]).await;
        assert_eq!(
            names,
            vec![
                "message_start",
                "content_block_start",  // text block (index 0)
                "content_block_stop",
                "content_block_start",  // tool_use block (index 1)
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn stream_pings_during_a_mid_content_stall_never_before_message_start() {
        let (tx, rx) = tokio::sync::mpsc::channel(16);
        let (otx, mut orx) = tokio::sync::mpsc::channel(1024);
        let worker = tokio::spawn(anthropic_stream_worker(
            "id".into(),
            "m".into(),
            Vec::new(),
            rx,
            std::time::Instant::now(),
            Arc::new(Metrics::new()),
            otx,
        ));
        // First token opens the message envelope.
        tx.send(GatewayEvent::Delta("hi".into())).await.unwrap_or_else(|_| panic!("send"));
        tokio::task::yield_now().await;
        // Then the model stalls: advance past two ping intervals → native pings fire, AFTER
        // message_start (where the Anthropic protocol allows them).
        tokio::time::advance(std::time::Duration::from_secs(25)).await;
        tokio::task::yield_now().await;
        tx.send(GatewayEvent::Done(Box::new(summary(1, 1)))).await.unwrap_or_else(|_| panic!("send"));
        drop(tx);
        worker.await.unwrap();
        let mut names = Vec::new();
        while let Ok((n, _)) = orx.try_recv() {
            names.push(n);
        }
        // The stream must OPEN with message_start — never a ping before it (that breaks the SDK).
        assert_eq!(names.first(), Some(&"message_start"), "{names:?}");
        let start = names.iter().position(|&n| n == "message_start").unwrap();
        let ping = names.iter().position(|&n| n == "ping").expect("expected mid-content pings");
        assert!(ping > start, "ping must come after message_start: {names:?}");
        assert!(names.contains(&"message_stop"));
    }

    #[test]
    fn request_defaults_to_non_streaming() {
        let req: ChatRequest =
            serde_json::from_str(r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#).unwrap();
        assert!(!req.stream, "OpenAI default is stream:false");
    }

    #[test]
    fn the_token_cap_reads_either_openai_name_and_a_zero_cap_is_rejected() {
        let parse = |j: &str| serde_json::from_str::<ChatRequest>(j).unwrap();
        assert_eq!(parse(r#"{"model":"m","messages":[]}"#).effective_max_tokens(), None);
        assert_eq!(parse(r#"{"model":"m","max_tokens":64}"#).effective_max_tokens(), Some(64));
        assert_eq!(parse(r#"{"model":"m","max_completion_tokens":32}"#).effective_max_tokens(), Some(32));
        assert_eq!(
            parse(r#"{"model":"m","max_tokens":64,"max_completion_tokens":32}"#).effective_max_tokens(),
            Some(32)
        );
        let zero = parse(r#"{"model":"m","messages":[{"role":"user","content":"x"}],"max_completion_tokens":0}"#);
        assert_eq!(validate(&zero).map(|r| r.status()), Some(StatusCode::BAD_REQUEST));
        let ok = parse(r#"{"model":"m","messages":[{"role":"user","content":"x"}],"max_tokens":1}"#);
        assert!(validate(&ok).is_none());
    }

    #[test]
    fn effective_think_resolves_and_prioritises_native_over_kwargs() {
        // No thinking control ⇒ leave the engine default.
        let bare: ChatRequest =
            serde_json::from_str(r#"{"model":"m","messages":[]}"#).unwrap();
        assert_eq!(bare.effective_think(), None);
        // Ollama-native top-level `think` is honoured.
        let native: ChatRequest =
            serde_json::from_str(r#"{"model":"m","messages":[],"think":false}"#).unwrap();
        assert_eq!(native.effective_think(), Some(false));
        // vLLM/llama.cpp `chat_template_kwargs.enable_thinking` is honoured when `think` is absent.
        let kwargs: ChatRequest = serde_json::from_str(
            r#"{"model":"m","messages":[],"chat_template_kwargs":{"enable_thinking":false}}"#,
        )
        .unwrap();
        assert_eq!(kwargs.effective_think(), Some(false));
        // Native `think` wins over `chat_template_kwargs` when both are present.
        let both: ChatRequest = serde_json::from_str(
            r#"{"model":"m","messages":[],"think":true,"chat_template_kwargs":{"enable_thinking":false}}"#,
        )
        .unwrap();
        assert_eq!(both.effective_think(), Some(true));
    }

    #[test]
    fn validation_rejects_empty_model_and_messages() {
        let r = ChatRequest { model: "".into(), messages: vec![ChatMessage { role: "user".into(), content: "x".into(), ..Default::default() }], max_tokens: None, max_completion_tokens: None, temperature: None, tools: Vec::new(), stream: false, stream_options: None, think: None, chat_template_kwargs: None, openhydra: None };
        assert!(validate(&r).is_some());
        let r = ChatRequest { model: "m".into(), messages: vec![], max_tokens: None, max_completion_tokens: None, temperature: None, tools: Vec::new(), stream: false, stream_options: None, think: None, chat_template_kwargs: None, openhydra: None };
        assert!(validate(&r).is_some());
        let r = ChatRequest { model: "m".into(), messages: vec![ChatMessage { role: "user".into(), content: "x".into(), ..Default::default() }], max_tokens: None, max_completion_tokens: None, temperature: None, tools: Vec::new(), stream: false, stream_options: None, think: None, chat_template_kwargs: None, openhydra: None };
        assert!(validate(&r).is_none());
    }

    #[test]
    fn an_unreachable_own_provider_says_how_to_get_served() {
        use crate::adapter::AdapterError;
        let e = own_machine_failure("qwen2.5:0.5b", AdapterError::Network("proxy_forward: dial failed (peer unreachable)".into()));
        let msg = e.to_string();
        assert!(msg.starts_with("openhydra/auto picked qwen2.5:0.5b because this device serves it"), "{msg}");
        assert!(msg.contains("(proxy_forward: dial failed (peer unreachable))") && msg.contains("Share"), "{msg}");
        assert_eq!(error_class(&e), (StatusCode::BAD_GATEWAY, "upstream_error"));
        // Not found at all (no provider record left): the same advice, still "no provider".
        let e = own_machine_failure("m", AdapterError::Route("no provider for model 'm'".into()));
        assert_eq!(error_class(&e).1, "no_provider");
        // A timeout, a stalled or refused stream, an engine error and a busy provider are passed on
        // unchanged: the provider was reached.
        for e in [
            AdapterError::Network("proxy_forward timed out after 45s".into()),
            AdapterError::Network("stream stalled (no progress before deadline)".into()),
            AdapterError::Network("stream open forbidden".into()),
            AdapterError::Network("proxy_forward: relay queue full".into()),
            AdapterError::Provider("engine http error: ollama: model crashed".into()),
            AdapterError::Overloaded("serve pool full".into()),
        ] {
            let before = e.to_string();
            assert_eq!(own_machine_failure("m", e).to_string(), before);
        }
    }

    #[test]
    fn error_classification_maps_to_status() {
        assert_eq!(classify_error("engine http error: no provider for model 'm'").0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(classify_error("proxy_forward: proxy_forward timed out after 45s").0, StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(classify_error("engine http error: connection refused").0, StatusCode::BAD_GATEWAY);
        // Review E1: routing refusals, provider errors and network failures as now worded.
        assert_eq!(classify_error("no provider of 'm' is verified at A1-reputation-redundant or above (1 found below it)"), (StatusCode::SERVICE_UNAVAILABLE, "no_provider"));
        assert_eq!(classify_error("provider: engine http error: ollama: model crashed").0, StatusCode::BAD_GATEWAY);
        assert_eq!(classify_error("network: stream stalled (no progress before deadline)").0, StatusCode::BAD_GATEWAY);
        assert_eq!(classify_error("network: proxy_forward timed out after 45s").0, StatusCode::GATEWAY_TIMEOUT);
        // By kind (review round 4 G4-8): a provider's error can't pass for a routing refusal or a
        // timeout, whatever it says.
        use crate::adapter::AdapterError;
        assert_eq!(error_class(&AdapterError::Provider("no provider for you, timed out".into())), (StatusCode::BAD_GATEWAY, "upstream_error"));
        assert_eq!(error_class(&AdapterError::Route("no provider for model 'm'".into())).0, StatusCode::SERVICE_UNAVAILABLE);
        // A closed provider is its own code, whatever its reason says.
        assert_eq!(error_class(&AdapterError::Closed("no provider, timed out".into())), (StatusCode::SERVICE_UNAVAILABLE, "provider_closed"));
        assert_eq!(error_class(&AdapterError::Route("all providers failed for 'm'".into())).0, StatusCode::BAD_GATEWAY);
        assert_eq!(error_class(&AdapterError::Network("proxy_forward timed out after 45s".into())).0, StatusCode::GATEWAY_TIMEOUT);
        // Round 8 G8-4: libp2p's "Timeout", whatever its case.
        assert_eq!(error_class(&AdapterError::Network("proxy_forward: proxy outbound: Timeout".into())).0, StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(error_class(&AdapterError::Overloaded("stream shed at open".into())).0, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[test]
    fn a_reply_the_engine_cut_at_its_token_limit_finishes_with_length() {
        let mut s = summary(8, 4);
        assert_eq!((finish_reason(&s), anthropic_stop_reason(&s)), ("stop", "end_turn"));
        s.metrics.hit_token_limit = true;
        assert_eq!((finish_reason(&s), anthropic_stop_reason(&s)), ("length", "max_tokens"));
        let v = completion_object("chatcmpl-1", "m", 1, "cut", &s, std::time::Duration::from_millis(5), std::time::Duration::from_millis(1));
        assert_eq!(v["choices"][0]["finish_reason"], "length");
    }

    #[test]
    fn completion_object_is_openai_shaped() {
        let s = summary(27, 46);
        let v = completion_object("chatcmpl-1", "unsloth/Llama-3.2-1B-Instruct", 1_700_000_000, "hello world", &s, std::time::Duration::from_millis(500), std::time::Duration::from_millis(80));
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["choices"][0]["message"]["role"], "assistant");
        assert_eq!(v["choices"][0]["message"]["content"], "hello world");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["usage"]["prompt_tokens"], 46);
        assert_eq!(v["usage"]["completion_tokens"], 27);
        assert_eq!(v["usage"]["total_tokens"], 73);
        assert!(v["created"].is_u64());
        assert!(v["openhydra"]["tokens"] == 27);
    }

    #[test]
    fn completion_object_emits_tool_calls_when_present() {
        use crate::adapter::{ToolCall, ToolCallFunction};
        let mut s = summary(0, 12);
        s.tool_calls = vec![ToolCall {
            id: "call_1".into(),
            kind: "function".into(),
            function: ToolCallFunction { name: "get_time".into(), arguments: "{}".into() },
        }];
        let v = completion_object("chatcmpl-1", "m", 1, "", &s, std::time::Duration::from_millis(10), std::time::Duration::from_millis(10));
        // The OpenAI shape a coding agent expects: content null, tool_calls set, finish_reason.
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(v["choices"][0]["message"]["content"], Value::Null);
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["type"], "function");
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_time");
    }

    #[test]
    fn chat_request_parses_tools_and_ignores_unknown_fields() {
        // A coding agent sends `tools` + `tool_choice`; we honour `tools`, and unknown fields
        // (tool_choice, top_p, …) are silently ignored rather than 400-ing the request.
        let req: ChatRequest = serde_json::from_str(
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"auto","top_p":0.9}"#,
        )
        .unwrap();
        assert_eq!(req.tools.len(), 1);
        assert_eq!(req.tools[0]["function"]["name"], "f");
    }

    #[test]
    fn stream_chunk_carries_created_and_delta() {
        let v: Value = serde_json::from_str(&stream_chunk("id1", "m", 1_700_000_000, json!({"content":"Hi"}), None)).unwrap();
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["created"], 1_700_000_000u64);
        assert_eq!(v["choices"][0]["delta"]["content"], "Hi");
        assert!(v["choices"][0]["finish_reason"].is_null());
        let stop: Value = serde_json::from_str(&stream_chunk("id1", "m", 1, json!({}), Some("stop"))).unwrap();
        assert_eq!(stop["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn usage_value_sums_tokens() {
        let v = usage_value(&summary(10, 5));
        assert_eq!(v["total_tokens"], 15);
    }

    #[test]
    fn constant_time_eq_matches_only_identical() {
        assert!(constant_time_eq("sk-secret-123", "sk-secret-123"));
        assert!(!constant_time_eq("sk-secret-123", "sk-secret-124"));
        assert!(!constant_time_eq("sk-secret", "sk-secret-123")); // length mismatch
        assert!(!constant_time_eq("", "x"));
    }

    // ── Slash-command wiring (extraction / session key / reply shape) ──

    #[test]
    fn latest_user_text_only_a_plain_user_turn() {
        // The last message is a plain user turn → its text.
        let msgs = vec![ChatMessage::new("system", "s"), ChatMessage::new("user", "/models")];
        assert_eq!(latest_user_text(&msgs), Some("/models"));
        // An assistant turn last → not a command site.
        let msgs = vec![ChatMessage::new("user", "hi"), ChatMessage::new("assistant", "/models")];
        assert_eq!(latest_user_text(&msgs), None);
        // A `role:"tool"` result turn (has tool_call_id) → None.
        let mut tool = ChatMessage::new("tool", "72F");
        tool.tool_call_id = Some("t1".into());
        assert_eq!(latest_user_text(std::slice::from_ref(&tool)), None);
        // Blank content → None.
        assert_eq!(latest_user_text(&[ChatMessage::new("user", "   ")]), None);
        assert_eq!(latest_user_text(&[]), None);
    }

    #[test]
    fn latest_ant_user_text_flattens_text_blocks_only() {
        let bare: MessagesRequest = serde_json::from_value(json!({
            "model": "m", "messages": [{ "role": "user", "content": "/model qwen" }]
        }))
        .unwrap();
        assert_eq!(latest_ant_user_text(&bare.messages).as_deref(), Some("/model qwen"));

        let blocks: MessagesRequest = serde_json::from_value(json!({
            "model": "m", "messages": [{ "role": "user", "content": [{ "type": "text", "text": "/models" }] }]
        }))
        .unwrap();
        assert_eq!(latest_ant_user_text(&blocks.messages).as_deref(), Some("/models"));

        // A tool_result turn is never a command.
        let tr: MessagesRequest = serde_json::from_value(json!({
            "model": "m", "messages": [{ "role": "user", "content": [{ "type": "tool_result", "tool_use_id": "t", "content": "x" }] }]
        }))
        .unwrap();
        assert_eq!(latest_ant_user_text(&tr.messages), None);

        // Claude Code 2.1.327's shape (captured 26 Nov): its own reminder block, the words typed,
        // then a trailing system turn. `/models` must still be found.
        let cc: MessagesRequest = serde_json::from_value(json!({
            "model": "m", "messages": [
                { "role": "user", "content": [
                    { "type": "text", "text": "<system-reminder>\nAttribution for git commits…\n</system-reminder>" },
                    { "type": "text", "text": "/models" }
                ] },
                { "role": "system", "content": "# Environment\ncwd: /x" }
            ]
        }))
        .unwrap();
        assert_eq!(latest_ant_user_text(&cc.messages).as_deref(), Some("/models"));
        // The reminder inside the typed block, and a blank block after it (round 2).
        let cc: MessagesRequest = serde_json::from_value(json!({
            "model": "m", "messages": [
                { "role": "user", "content": [
                    { "type": "text", "text": "<system-reminder>\nx\n</system-reminder>\n<system-reminder>y</system-reminder>\n/models" },
                    { "type": "text", "text": "  \n" }
                ] }
            ]
        }))
        .unwrap();
        assert_eq!(latest_ant_user_text(&cc.messages).as_deref(), Some("/models"));
        assert_eq!(after_reminders("<system-reminder>open"), "");
        assert_eq!(after_reminders("hi <system-reminder>x</system-reminder>"), "hi <system-reminder>x</system-reminder>");
    }

    #[test]
    fn a_caller_sees_only_its_own_pins() {
        let s = SessionModels::new(std::time::Duration::from_secs(3600));
        s.set("key:mine|claude-cli", "qwen2.5:7b".into());
        s.set("key:mine|opencode", "openhydra/auto".into());
        s.set("key:mine", "llama3.2:3b".into());
        s.set("key:other|claude-cli", "secret-model".into());
        s.set("key:mine2|x", "not-mine".into());
        let pins = caller_pins(&s, "key:mine");
        let names: Vec<(&str, &str)> = pins.iter().map(|(c, m, _)| (c.as_str(), m.as_str())).collect();
        assert_eq!(names, vec![("", "llama3.2:3b"), ("claude-cli", "qwen2.5:7b")], "no auto, no other caller's");
    }

    #[test]
    fn session_key_prefers_api_key_else_local() {
        use axum::http::HeaderMap;
        let hashed = |k: &str| {
            use sha2::Digest;
            format!("key:{}", &hex::encode(sha2::Sha256::digest(k.as_bytes()))[..16])
        };
        let mut h = HeaderMap::new();
        h.insert(axum::http::header::AUTHORIZATION, "Bearer abc".parse().unwrap());
        assert_eq!(session_key(&h, None), hashed("abc"));
        let mut h = HeaderMap::new();
        h.insert("x-api-key", "xyz".parse().unwrap());
        assert_eq!(session_key(&h, None), hashed("xyz"));
        assert_eq!(session_key(&HeaderMap::new(), None), "local");
        // Claude Code with another service's token as its Bearer and our key in x-api-key: the pin
        // goes under our key, where the app looks for it (review 26 Nov).
        let mut h = HeaderMap::new();
        h.insert(axum::http::header::AUTHORIZATION, "Bearer foreign-token".parse().unwrap());
        h.insert("x-api-key", "abc".parse().unwrap());
        assert_eq!(session_key(&h, None), hashed("abc"));
        assert!(!session_key(&h, None).contains("abc"), "no credential is kept as a map key");
        // Our key as the Bearer and another service's in x-api-key: still our key's pin (round 2).
        let mut h = HeaderMap::new();
        h.insert(axum::http::header::AUTHORIZATION, "Bearer ours".parse().unwrap());
        h.insert("x-api-key", "sk-foreign".parse().unwrap());
        assert_eq!(session_key(&h, Some("ours")), hashed("ours"));
        assert_eq!(session_key(&h, None), hashed("sk-foreign"), "an open gateway goes by the headers");
        // Tools sharing one key get a pin each, told apart by their client name.
        let with = |ua: &str| {
            let mut h = HeaderMap::new();
            h.insert(axum::http::header::AUTHORIZATION, "Bearer abc".parse().unwrap());
            h.insert(axum::http::header::USER_AGENT, ua.parse().unwrap());
            session_key(&h, None)
        };
        assert_eq!(with("claude-cli/2.0.1 (external, cli)"), format!("{}|claude-cli", hashed("abc")));
        assert_eq!(with("opencode/0.15.3 ai-sdk/5"), format!("{}|opencode", hashed("abc")));
        assert_ne!(with("claude-cli/2.0.1"), with("opencode/0.15.3"));
        assert_eq!(with("claude-cli/2.0.1"), with("claude-cli/2.0.9"), "a version bump keeps the pin");
        assert_eq!(with("///"), hashed("abc"), "no usable name: the key alone");
    }

    #[tokio::test]
    async fn command_response_openai_buffered_shape() {
        let resp = command_response_openai("id1", "openhydra/auto", 123, "hello".into(), false);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["choices"][0]["message"]["content"], "hello");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["usage"]["total_tokens"], 0);
    }

    #[test]
    fn model_sticky_cache_smooths_churn() {
        let c = ModelStickyCache::new(Duration::from_secs(300));
        // Two live models.
        assert_eq!(c.merge(vec!["m1".into(), "m2".into()], &[]), vec!["m1".to_string(), "m2".to_string()]);
        // m2 momentarily gone from the live set → still listed (within TTL).
        assert_eq!(c.merge(vec!["m1".into()], &[]), vec!["m1".to_string(), "m2".to_string()]);
        // A new model appears and joins.
        assert_eq!(
            c.merge(vec!["m1".into(), "m3".into()], &[]),
            vec!["m1".to_string(), "m2".to_string(), "m3".to_string()]
        );
        // ttl = 0 → a model absent from the next live set drops immediately (no stickiness).
        let z = ModelStickyCache::new(Duration::ZERO);
        z.merge(vec!["x".into(), "y".into()], &[]);
        std::thread::sleep(Duration::from_millis(2));
        assert_eq!(z.merge(vec!["x".into()], &[]), vec!["x".to_string()]);
    }

    #[test]
    fn a_withdrawn_model_leaves_the_sticky_list_at_once() {
        let c = ModelStickyCache::new(Duration::from_secs(300));
        c.merge(vec!["m1".into(), "m2".into()], &[]);
        // m2's last provider withdrew it: gone now, not in 5 minutes.
        assert_eq!(c.merge(vec!["m1".into()], &["m2".to_string()]), vec!["m1".to_string()]);
        assert_eq!(c.merge(vec!["m1".into()], &[]), vec!["m1".to_string()], "and it doesn't come back");
        // A model that is live again (re-shared) stays, whatever the withdrawal list says.
        assert_eq!(c.merge(vec!["m1".into(), "m2".into()], &["m2".to_string()]), vec!["m1".to_string(), "m2".to_string()]);
    }

    #[tokio::test]
    async fn command_response_anthropic_buffered_shape() {
        let resp = command_response_anthropic("msg1", "claude-x", "hi".into(), false);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["type"], "message");
        assert_eq!(v["content"][0]["text"], "hi");
        assert_eq!(v["stop_reason"], "end_turn");
        assert_eq!(v["usage"]["output_tokens"], 0);
    }

    // ── U1: what a paid answer cost, in its `openhydra` block ──

    fn paid(input: u64, output: u64) -> crate::serve::PaidCharge {
        crate::serve::PaidCharge {
            input_tokens: input,
            output_tokens: output,
            charge_micros: (input + output) * 20,
            in_per_mtok_micros: 20_000_000,
            out_per_mtok_micros: 20_000_000,
            provider: "12D3KooWseller".into(),
            channel: "Hkynfmko9Ufwez3x2cvWXSb7m3Z77AgD4rJKPLPi68uY".into(),
            input_at_bound: false,
        }
    }

    /// The devnet test's first answer (39 in, 3 out at 20 USDC a million each way: 840 micro-USDC)
    /// reports its charge and both counts on both surfaces, buffered and in a stream's last event;
    /// an unpaid answer reports none; one whose bill is still being checked says so.
    #[tokio::test]
    async fn a_paid_answer_says_what_it_cost_and_for_how_many_tokens_each_way() {
        let one = Duration::from_millis(1);
        let mut s = summary(3, 39);
        s.facts.payment = Some(paid(39, 3));
        for b in [openhydra_block(&s, one, one), anthropic_openhydra(&s)] {
            let p = &b["payment"];
            assert_eq!((p["state"].as_str(), p["asset"].as_str(), p["charge_micros"].as_u64()), (Some("charged"), Some("USDC"), Some(840)));
            assert_eq!((p["input_tokens"].as_u64(), p["output_tokens"].as_u64()), (Some(39), Some(3)));
            assert_eq!((p["price"]["input"].as_u64(), p["price"]["output"].as_u64(), p["price"]["unit"].as_str()), (Some(20_000_000), Some(20_000_000), Some("usdc_micros_per_mtok")));
            assert_eq!(p["channel"], "Hkynfmko9Ufwez3x2cvWXSb7m3Z77AgD4rJKPLPi68uY");
        }
        // The buffered completion: in the block, beside the usage (which counts the same tokens).
        let v = completion_object("id", "m", 0, "Paris.", &s, one, one);
        assert_eq!((v["usage"]["prompt_tokens"].as_u64(), v["usage"]["completion_tokens"].as_u64()), (Some(39), Some(3)));
        assert_eq!(v["openhydra"]["payment"]["charge_micros"], 840);
        // A stream: on its last chunk.
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        tx.try_send(GatewayEvent::Delta("Paris.".into())).unwrap();
        tx.try_send(GatewayEvent::Done(Box::new(s.clone()))).unwrap();
        drop(tx);
        let resp = openai_stream("id".into(), "m".into(), 0, true, Some(STREAM_REFUSAL_WAIT), rx, std::time::Instant::now(), Arc::new(Metrics::new())).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let text = String::from_utf8(axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
        let last: Value = text.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]").last().map(|d| serde_json::from_str(d).unwrap()).unwrap();
        assert_eq!(last["openhydra"]["payment"]["charge_micros"], 840, "{text}");
        assert!(text.contains("\"content\":\"Paris.\""), "the text read before the stream started is sent: {text}");
        // The Anthropic stream: on its `message_delta`.
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        tx.try_send(GatewayEvent::Done(Box::new(s.clone()))).unwrap();
        drop(tx);
        let (otx, mut orx) = tokio::sync::mpsc::channel(64);
        anthropic_stream_worker("msg".into(), "m".into(), Vec::new(), rx, std::time::Instant::now(), Arc::new(Metrics::new()), otx).await;
        let mut delta = Value::Null;
        while let Ok((name, v)) = orx.try_recv() {
            if name == "message_delta" {
                delta = v;
            }
        }
        assert_eq!(delta["openhydra"]["payment"]["input_tokens"], 39);
        // Unpaid: null, as before. Pending: says so, with nothing made up.
        assert!(openhydra_block(&summary(3, 39), one, one)["payment"].is_null());
        assert!(anthropic_openhydra(&summary(3, 39))["payment"].is_null());
        let mut pending = summary(3, 39);
        pending.facts.payment_pending = true;
        assert_eq!(openhydra_block(&pending, one, one)["payment"], json!({ "state": "pending", "asset": "USDC" }));
    }

    /// P4-1 (fix round 9): an answer its provider cut short at a lowered output limit says so, on
    /// both surfaces (`output_limit`, beside the tokens it was paid for); one that ended on its own
    /// before it, or that wasn't lowered, says nothing of it.
    #[tokio::test]
    async fn an_answer_cut_short_at_a_lowered_limit_says_so() {
        let one = Duration::from_millis(1);
        let mut s = summary(947, 39);
        s.facts.payment = Some(paid(39, 947));
        s.metrics.output_limit = Some(947);
        s.metrics.stopped = true;
        let v = completion_object("id", "m", 0, "…", &s, one, one);
        assert_eq!((v["choices"][0]["finish_reason"].as_str(), v["openhydra"]["output_limit"].as_u64(), v["openhydra"]["payment"]["output_tokens"].as_u64()), (Some("length"), Some(947), Some(947)));
        assert_eq!(anthropic_openhydra(&s)["output_limit"], 947);
        // A stream: on its last chunk.
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        tx.try_send(GatewayEvent::Delta("…".into())).unwrap();
        tx.try_send(GatewayEvent::Done(Box::new(s.clone()))).unwrap();
        drop(tx);
        let resp = openai_stream("id".into(), "m".into(), 0, true, Some(STREAM_REFUSAL_WAIT), rx, std::time::Instant::now(), Arc::new(Metrics::new())).await;
        let text = String::from_utf8(axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
        let last: Value = text.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]").last().map(|d| serde_json::from_str(d).unwrap()).unwrap();
        assert_eq!((last["choices"][0]["finish_reason"].as_str(), last["openhydra"]["output_limit"].as_u64()), (Some("length"), Some(947)), "{text}");
        // It ended on its own, before the limit: nothing to say.
        s.metrics.stopped = false;
        assert!(openhydra_block(&s, one, one)["output_limit"].is_null());
        // Cut at its own max_tokens, not lowered: nothing to say.
        let mut own = summary(4_096, 39);
        own.metrics.hit_token_limit = true;
        assert!(openhydra_block(&own, one, one)["output_limit"].is_null());
    }

    /// P4-6 (devnet run, 24 Dec): a priced model in `/v1/models` says whether this gateway pays its
    /// price as `/v1/openhydra/prices` does: "live" with payment channels on, not "not-live" always.
    #[test]
    fn a_priced_models_settlement_is_said_as_the_price_list_says_it() {
        let price = crate::prices::Price { in_micros: 30_000_000, out_micros: 40_000_000 };
        assert_eq!(model_pricing(price, "live"), json!({ "prompt": "0.00003", "completion": "0.00004", "currency": "USDC", "settlement": "live" }));
        let dir = tempfile::tempdir().unwrap();
        openhydra_network::node::disable_mdns();
        let node = ConsumerNode::new(crate::consumer::chain_pair::net(dir.path()));
        assert_eq!(settlement_word(&node), "not-live", "no payment channels: nothing is charged");
    }

    // ── U6: payment refusals are 402 `payment_required` ──

    const REFUSAL: &str = "payment required: open a payment channel with this provider to be served its priced models";

    #[test]
    fn a_payment_refusal_is_a_402_not_a_broken_provider() {
        use crate::adapter::AdapterError;
        assert_eq!(error_class(&AdapterError::Provider(REFUSAL.into())), (StatusCode::PAYMENT_REQUIRED, "payment_required"));
        assert_eq!(error_class(&AdapterError::Http(REFUSAL.into())), (StatusCode::PAYMENT_REQUIRED, "payment_required"));
        let exhausted = "payment required: the payment channel with this provider has 40 left; this request may cost up to 4000: top it up";
        assert_eq!(error_class(&AdapterError::Provider(exhausted.into())).0, StatusCode::PAYMENT_REQUIRED);
        // Only a refusal: a provider's error that merely mentions it, or one after the serve began, is
        // still an upstream error.
        assert_eq!(error_class(&AdapterError::Provider(format!("engine said: {REFUSAL}"))), (StatusCode::BAD_GATEWAY, "upstream_error"));
        assert_eq!(error_class(&AdapterError::Provider("refused payment after the serve began: x".into())), (StatusCode::BAD_GATEWAY, "upstream_error"));
        assert_eq!(error_class(&AdapterError::Route("all providers failed for 'm'".into())).0, StatusCode::BAD_GATEWAY);
        // On the Anthropic surface its type is kept (Anthropic's generic `api_error` otherwise).
        assert_eq!(anthropic_type("payment_required", &None), "payment_required");
        assert_eq!(anthropic_type("upstream_error", &None), "api_error");
    }

    fn refused() -> EventRx {
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let e = crate::adapter::AdapterError::Provider(REFUSAL.into());
        tx.try_send(GatewayEvent::Error(e.to_string(), error_class(&e), error_details(&e))).unwrap();
        drop(tx);
        rx
    }

    /// Buffered and streamed, OpenAI- and Anthropic-shaped: a refusal before anything was served is
    /// HTTP 402 with an error body of type `payment_required` that a client (an SDK, a coding tool,
    /// the app) reads as an error, as it did the 502.
    #[tokio::test]
    async fn a_payment_refusal_is_answered_402_on_every_surface() {
        let metrics = || Arc::new(Metrics::new());
        let now = std::time::Instant::now;
        let read = |r: Response| async move {
            let status = r.status();
            (status, serde_json::from_slice::<Value>(&axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap()).unwrap())
        };
        // OpenAI buffered and streamed: `{"error": {"type": "payment_required", "message": …}}`.
        for (status, v) in [
            read(buffered_response("id".into(), "m".into(), 0, refused(), now(), metrics()).await).await,
            read(openai_stream("id".into(), "m".into(), 0, true, Some(STREAM_REFUSAL_WAIT), refused(), now(), metrics()).await).await,
        ] {
            assert_eq!(status, StatusCode::PAYMENT_REQUIRED);
            assert_eq!(v["error"]["type"], "payment_required");
            assert!(v["error"]["message"].as_str().unwrap().contains("open a payment channel"), "{v}");
        }
        // Anthropic buffered and streamed: `{"type": "error", "error": {"type": "payment_required", …}}`.
        for (status, v) in [
            read(anthropic_buffered_response("id".into(), "m".into(), refused(), now(), metrics()).await).await,
            read(anthropic_stream("id".into(), "m".into(), Some(STREAM_REFUSAL_WAIT), refused(), now(), metrics()).await).await,
        ] {
            assert_eq!(status, StatusCode::PAYMENT_REQUIRED);
            assert_eq!((v["type"].as_str(), v["error"]["type"].as_str()), (Some("error"), Some("payment_required")));
        }
    }

    /// A stream whose refusal comes after the stream started (later than the wait) still carries the
    /// type in its error event, on both surfaces; a stream that answers isn't held up by the wait.
    #[tokio::test(start_paused = true)]
    async fn a_late_refusal_is_a_stream_error_of_the_same_type_and_an_answer_is_not_held_up() {
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let started = tokio::time::Instant::now();
        let first = tokio::spawn(async move {
            let mut rx = rx;
            (early_refusal(&mut rx, Some(STREAM_REFUSAL_WAIT)).await.map(|f| f.len()), rx)
        });
        tokio::time::sleep(STREAM_REFUSAL_WAIT + Duration::from_millis(10)).await;
        let (out, _rx) = first.await.unwrap();
        assert_eq!(out, Ok(0), "nothing within the wait: the stream starts");
        drop(tx);
        assert!(started.elapsed() >= STREAM_REFUSAL_WAIT);
        // A delta at once: returned at once, to be sent first.
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        tx.try_send(GatewayEvent::Rerouted("next".into())).unwrap();
        tx.try_send(GatewayEvent::Delta("hi".into())).unwrap();
        let at = tokio::time::Instant::now();
        assert_eq!(early_refusal(&mut rx, Some(STREAM_REFUSAL_WAIT)).await.map(|f| f.len()), Ok(2));
        assert!(at.elapsed() < Duration::from_millis(1));
        // The refusal as a stream event: OpenAI's error chunk and Anthropic's error frame.
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let e = crate::adapter::AdapterError::Provider(REFUSAL.into());
        tx.try_send(GatewayEvent::Error(e.to_string(), error_class(&e), None)).unwrap();
        drop(tx);
        let resp = stream_response("id".into(), "m".into(), 0, false, Vec::new(), rx, std::time::Instant::now(), Arc::new(Metrics::new()));
        let text = String::from_utf8(axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
        assert!(text.contains("\"type\":\"payment_required\""), "{text}");
        let (otx, mut orx) = tokio::sync::mpsc::channel(8);
        anthropic_stream_worker("id".into(), "m".into(), Vec::new(), refused(), std::time::Instant::now(), Arc::new(Metrics::new()), otx).await;
        let (name, v) = orx.try_recv().unwrap();
        assert_eq!((name, v["error"]["type"].as_str()), ("error", Some("payment_required")));
    }

    /// Fix round 12 (P7-1): a streamed chat paid from a payment channel says its receipt number ahead
    /// of its text, as an SSE comment (which OpenAI clients skip), so the app can show the charge of
    /// an answer its person stops; the other surfaces, and a whole reply, carry nothing new. A charge
    /// whose prompt was counted at its bound says so in the payment block.
    #[tokio::test]
    async fn a_paid_stream_says_its_receipt_number_ahead_of_its_text() {
        let n = [0xab; 16];
        let events = || {
            let (tx, rx) = tokio::sync::mpsc::channel(8);
            tx.try_send(GatewayEvent::PaidAnswer(n)).unwrap();
            tx.try_send(GatewayEvent::Delta("Paris.".into())).unwrap();
            tx.try_send(GatewayEvent::Done(Box::new(summary(3, 39)))).unwrap();
            rx
        };
        let resp = openai_stream("id".into(), "m".into(), 0, true, Some(STREAM_REFUSAL_WAIT), events(), std::time::Instant::now(), Arc::new(Metrics::new())).await;
        let text = String::from_utf8(axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
        let said = text.lines().position(|l| l.strip_prefix(':').map(str::trim) == Some(&format!("{PAID_ANSWER_COMMENT} {}", "ab".repeat(16))));
        let content = text.lines().position(|l| l.contains("\"content\":\"Paris.\""));
        assert!(matches!((said, content), (Some(s), Some(c)) if s < c), "{text}");
        // The whole reply: unchanged.
        let v = buffered_response("id".into(), "m".into(), 0, events(), std::time::Instant::now(), Arc::new(Metrics::new())).await;
        assert_eq!(v.status(), StatusCode::OK);
        // The Anthropic stream: its message starts with the text, as before.
        let (otx, mut orx) = tokio::sync::mpsc::channel(64);
        anthropic_stream_worker("msg".into(), "m".into(), Vec::new(), events(), std::time::Instant::now(), Arc::new(Metrics::new()), otx).await;
        assert_eq!(orx.try_recv().map(|(name, _)| name), Ok("message_start"));
        // A charge with its prompt at its bound says so; one with the engine's count says nothing.
        let mut s = summary(3, 39);
        s.facts.payment = Some(crate::serve::PaidCharge { input_at_bound: true, ..paid(2_070, 3) });
        assert_eq!(payment_value(&s)["input_at_bound"], true);
        s.facts.payment = Some(paid(39, 3));
        assert!(payment_value(&s).get("input_at_bound").is_none());
    }

    /// D5: with no wait (a free model, or a gateway without payment channels), a stream starts at
    /// once, exactly as before the wait was added: nothing is read first, on either surface, even
    /// when nothing has come yet; a refusal then arrives as the stream's error event (HTTP 200).
    /// With the wait, the same refusal is a 402.
    #[tokio::test(start_paused = true)]
    async fn with_no_wait_a_stream_starts_at_once_on_both_surfaces() {
        // Nothing has come: returned at once, with nothing read.
        let (tx, mut rx) = tokio::sync::mpsc::channel::<GatewayEvent>(4);
        let at = tokio::time::Instant::now();
        assert_eq!(early_refusal(&mut rx, None).await.map(|f| f.len()), Ok(0));
        assert_eq!(at.elapsed(), Duration::ZERO, "no wait at all");
        // Something has come: still not read, so it goes out through the stream itself.
        tx.try_send(GatewayEvent::Delta("hi".into())).unwrap();
        assert_eq!(early_refusal(&mut rx, None).await.map(|f| f.len()), Ok(0));
        assert!(matches!(rx.try_recv(), Ok(GatewayEvent::Delta(_))));
        drop(tx);
        let metrics = || Arc::new(Metrics::new());
        let now = std::time::Instant::now;
        // OpenAI: a 200 stream, the refusal in its error chunk.
        let resp = openai_stream("id".into(), "m".into(), 0, false, None, refused(), now(), metrics()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let text = String::from_utf8(axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
        assert!(text.contains("\"type\":\"payment_required\""), "{text}");
        // Anthropic: a 200 stream too.
        let resp = anthropic_stream("id".into(), "m".into(), None, refused(), now(), metrics()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        // The same refusal with the wait: 402.
        let resp = openai_stream("id".into(), "m".into(), 0, false, Some(STREAM_REFUSAL_WAIT), refused(), now(), metrics()).await;
        assert_eq!(resp.status(), StatusCode::PAYMENT_REQUIRED);
    }
}
