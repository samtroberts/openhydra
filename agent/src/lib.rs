// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! OpenHydra agent — the pure-protocol host (M3.1+).
//!
//! OpenHydra does **not** run models. A provider's agent proxies inference to whatever
//! engine that operator already runs locally (Ollama, vLLM, LM Studio, llama.cpp) over
//! the engine's HTTP API, advertises those models to the swarm by their canonical id
//! ([`openhydra_protocol::model_id`]), and streams results back over libp2p. This crate
//! holds the **engine adapters** and (later) the HTTP/SSE gateway.
//!
//! Each engine is wrapped by an [`adapter::EngineAdapter`], gathered under [`adapters`]:
//! [`adapters::ollama::OllamaAdapter`] (Ollama's native API) and
//! [`adapters::openai::OpenAiAdapter`] (any OpenAI-compatible server — vLLM, LM Studio,
//! Exo, …). Adapters keep their *pure* logic (parse the engine's responses → canonical
//! ids) separate from I/O: HTTP is injected via [`adapter::HttpClient`], so detection +
//! mapping are unit-tested against fixtures with no live engine.

// Printing never panics in this crate (see `protocol/src/quiet_out.rs`): these shadow `std`'s print macros in every
// module declared below. Keep them above the first `mod`; `quiet_out_guard` checks it. Not in test
// builds, so the test harness still captures what tests print.
#[allow(unused_macros)]
#[cfg(not(test))]
macro_rules! print {
    ($($arg:tt)*) => { ::openhydra_protocol::quiet_out::out(::std::format_args!($($arg)*)) };
}
#[allow(unused_macros)]
#[cfg(not(test))]
macro_rules! println {
    () => { ::openhydra_protocol::quiet_out::out_line(::std::format_args!("")) };
    ($($arg:tt)*) => { ::openhydra_protocol::quiet_out::out_line(::std::format_args!($($arg)*)) };
}
#[allow(unused_macros)]
#[cfg(not(test))]
macro_rules! eprint {
    ($($arg:tt)*) => { ::openhydra_protocol::quiet_out::err(::std::format_args!($($arg)*)) };
}
#[allow(unused_macros)]
#[cfg(not(test))]
macro_rules! eprintln {
    () => { ::openhydra_protocol::quiet_out::err_line(::std::format_args!("")) };
    ($($arg:tt)*) => { ::openhydra_protocol::quiet_out::err_line(::std::format_args!($($arg)*)) };
}

pub mod adapter;
#[cfg(test)]
mod quiet_out_guard;
/// A helper that can't listen because the address is taken: its exit status and marker line.
pub mod addr_in_use;
pub mod attest;
pub mod audit_prompts;
pub mod adapters;
pub mod cards;
pub mod card_drift;
/// Opt-in engine autostart (starts LM Studio / Ollama when down). Feature-gated so the lean
/// build carries no process-spawning code.
#[cfg(feature = "engine-autostart")]
pub mod autostart;
pub mod aup;
/// Whether an engine runs as a Linux system service (Ollama's `ollama.service`): then OpenHydra
/// never starts a second copy of it, it says how to start the service.
pub mod engine_service;
/// Engine auto-detection (`--engine-kind auto`) + the multi-engine union adapter.
pub mod detect;
/// What a local engine says about memory, read for the desktop's Engines screen only (18 Dec 2026).
pub mod engine_memory;
pub mod byok;
pub mod codex_catalog;
pub mod connect;
mod connect_wsl;
pub mod consumer;
pub mod gateway;
pub mod gateway_key;
pub mod hardening;
pub mod hf_tokenizer;
pub mod http;
pub mod lmstudio;
/// Discover's "Add it to LM Studio": a checked GGUF file, linked (or copied) into LM Studio.
pub mod lmstudio_import;
pub mod media;
/// Create keeps what you make: pictures, sounds and clips kept on this computer only.
pub mod created;
pub mod metrics;
pub mod probe;
pub mod prompt_score;
pub mod provider;
pub mod ratelimit;
pub mod receipt;
pub mod registry_client;
pub mod seed_list;
pub mod bootstrap_list;
pub mod bom;
pub mod serve;
pub mod settlement_config;
pub mod share_policy;
pub mod side_scorer;
pub mod slash;
/// M3: swarm membership glue — persist owner/member swarm state and drive enroll → approve → accept
/// on top of the pure credential crypto in `openhydra_network::membership`.
pub mod swarms;
pub mod swarm_sync;
/// Whether a string is a libp2p peer id (for callers that don't link the network crate themselves).
pub use openhydra_network::fence::is_peer_id;
pub mod gate;
/// The desktop app's helpers an earlier run of it left behind, and the start-up sweep that stops
/// them. Unix only: on Windows the app's job object ends its helpers with it.
#[cfg(unix)]
pub mod leftovers;
pub mod made_cards;
/// Holder cards on the provider: the accepted keys (read from the made-cards list) and use counts.
pub mod holder_gate;
/// Finding a model's source link on this computer (the only bridge to the weights check).
pub mod model_source;
/// The found source links file read by the sharing process and `card export`.
pub mod source_links;
/// One source link per model name, for the app's lists (display only).
pub mod source_pick;
pub mod model_logos;
pub mod model_facts;
pub mod power;
pub mod proc;
pub mod paychan;
/// Models › Discover: searching Hugging Face and Pirate Face, magnet links, checking a downloaded file.
pub mod discover;
/// Adding a checked GGUF file to the Ollama on this computer.
pub mod ollama_import;
pub mod pirateface;
pub mod prices;
pub mod schedule;
pub mod swarm_backup;
pub mod file_access;
/// P0 introspection: the `--status-bind` endpoint (network snapshot + transfer counters).
pub mod status;
pub mod telemetry;
/// P7: counting a delivered completion's tokens with the model's tokenizer (vocabulary-only GGUF).
pub mod token_count;
pub mod tokenizer_index;
pub mod weights;
pub mod weights_check;
pub mod web_search;
pub mod workpool;

pub use adapter::{
    AdapterError, ChatMessage, DetectedModel, EmbeddingAdapter, EmbeddingResponse, EngineAdapter,
    HttpClient, InferenceRequest, ServeOutcome,
};
pub use adapters::embeddings::{OpenAiEmbeddingAdapter, DEFAULT_OPENAI_EMBEDDINGS_URL};
pub use aup::{AupDecision, AupPolicy};
pub use byok::{ByokConfig, ByokProvider, EmbeddingConfig};
pub use ratelimit::{RateLimitConfig, RateLimiter};
pub use adapters::anthropic::{AnthropicAdapter, DEFAULT_ANTHROPIC_URL};
pub use adapters::comfyui::{ComfyUiAdapter, DEFAULT_COMFYUI_URL};
pub use adapters::exo::{ExoAdapter, DEFAULT_EXO_URL};
pub use adapters::gemini::{GeminiAdapter, DEFAULT_GEMINI_URL};
pub use adapters::llama_cpp::{LlamaCppAdapter, DEFAULT_LLAMACPP_URL};
pub use adapters::ollama::{OllamaAdapter, DEFAULT_OLLAMA_URL};
pub use adapters::openai::{OpenAiAdapter, DEFAULT_LM_STUDIO_URL, DEFAULT_SGLANG_URL, DEFAULT_VLLM_URL};
pub use consumer::{
    rank_providers, rank_providers_with_assurance,
    rank_providers_with_reputation, request_completion, select_provider, ConsumerNode,
    SelectedProvider,
};
pub use gateway::serve_http;
pub use hardening::harden_process;
pub use http::ReqwestClient;
pub use provider::{build_peer_record, handle_serve_inbound, Provider, SERVE_REQUEST};
pub use cards::{build_card, CardExport};
// M2: the signed `.openhydra` card type + crypto live in the network crate; re-export so the desktop
// (which path-depends only on this crate) and the binary can use them without a direct network dep.
/// Validate a bootstrap multiaddr exactly as the node parses it at startup.
pub use openhydra_network::node::{check_bootstrap_addr, check_listen_addr, is_openhydra_bootstrap};
// Settings › Network in the desktop app checks what it will pass as `--network-id`,
// `--private-network-key-file` and `--allow-peers-file` with the agent's own rules.
pub use openhydra_network::relay::valid_network_name;
pub use openhydra_network::fence::parse_allowlist;
pub use openhydra_network::transport::{new_private_network_key_file, parse_private_network_key, private_network_fingerprint};
pub use openhydra_network::card::{
    card_is_privacy_safe, sign_card, verify_card, AupFlags, Capability, Card, CardError, PricingMode,
    RateCard, VerifiedCard, CARD_SCHEMA_VERSION,
    CardLink, HolderKeyState,
};
/// The source-link grammar, for the desktop (network-crate-free).
pub use openhydra_network::source_link;
/// The log filter that keeps warnings and the hole-punch outcome lines (the desktop app's quiet helpers).
pub use openhydra_network::punch::QUIET_FILTER as PUNCH_QUIET_LOG_FILTER;
/// A card's signed preview summary (the website's link previews), for the desktop.
pub use openhydra_network::card_summary;
/// A node identity (the desktop's tests sign holder cards with one).
pub use openhydra_network::identity::Identity;
// M3: swarm membership credential types — re-exported so the desktop (network-crate-free) can hold
// the view/export shapes the swarm Tauri commands return.
pub use openhydra_network::membership::{
    key_fingerprint, EnrollmentRequest, MembershipCredential, MembershipError, CAP_CONTROL, CAP_PROVIDE, CAP_SERVE,
};
pub use swarms::{
    ApprovedCredential, AuthorizedServe, AuthzError, CredentialStore, EnrollmentRequestExport,
    MemberView, SwarmAuthorizer, SwarmRecord, SwarmRole, SwarmView,
};
pub use share_policy::{SharePolicy, ShareMode, ShareStatusView};
pub use status::{CreditEntry, EconomyStats, EconomyView, LedgerRow, RepEntry, StatusServer, TransferStats};
pub use serve::{handle_serve_request, ServeChunk, ServeRequest, ServeSummary};

/// An Ollama adapter backed by the live reqwest transport, pointed at `base_url`
/// (e.g. [`DEFAULT_OLLAMA_URL`]). The convenience entry point for an Ollama provider.
pub fn live_ollama(base_url: &str) -> Result<OllamaAdapter<ReqwestClient>, AdapterError> {
    Ok(OllamaAdapter::new(base_url, ReqwestClient::new()?))
}

/// An OpenAI-compatible adapter backed by the live reqwest transport, labelled `name`
/// (e.g. `"vllm"`, `"lm-studio"`). Covers vLLM, LM Studio, Exo, llama.cpp `--api`, and
/// any OpenAI-shaped server at `base_url`.
pub fn live_openai(
    base_url: &str,
    name: &'static str,
) -> Result<OpenAiAdapter<ReqwestClient>, AdapterError> {
    Ok(OpenAiAdapter::new(base_url, name, ReqwestClient::new()?))
}

/// A llama.cpp (`llama-server`) adapter backed by the live reqwest transport, pointed at
/// `base_url` (e.g. [`DEFAULT_LLAMACPP_URL`]).
pub fn live_llamacpp(base_url: &str) -> Result<LlamaCppAdapter<ReqwestClient>, AdapterError> {
    Ok(LlamaCppAdapter::new(base_url, ReqwestClient::new()?))
}

/// A ComfyUI adapter backed by the live reqwest transport, pointed at `base_url`
/// (e.g. [`DEFAULT_COMFYUI_URL`]). Announces Stable-Diffusion checkpoints as models.
pub fn live_comfyui(base_url: &str) -> Result<ComfyUiAdapter<ReqwestClient>, AdapterError> {
    Ok(ComfyUiAdapter::new(base_url, ReqwestClient::new()?))
}

/// A ComfyUI adapter in **BYO-workflow** mode: load the provider's API-format workflow
/// templates from `dir` (each `*.json` with a `%prompt%` marker becomes a model) and inject
/// the prompt at serve time. Makes the adapter model-agnostic (Flux, SDXL, video, …).
pub fn live_comfyui_with_workflows(
    base_url: &str,
    dir: &std::path::Path,
) -> Result<ComfyUiAdapter<ReqwestClient>, AdapterError> {
    let templates = crate::adapters::comfyui::load_workflow_templates(dir)?;
    Ok(ComfyUiAdapter::with_templates(base_url, ReqwestClient::new()?, templates))
}

/// An Exo cluster adapter backed by the live reqwest transport, pointed at the head node's
/// `base_url` (e.g. [`DEFAULT_EXO_URL`]). Detects only placed-and-ready models via `/state`.
pub fn live_exo(base_url: &str) -> Result<ExoAdapter<ReqwestClient>, AdapterError> {
    Ok(ExoAdapter::new(base_url, ReqwestClient::new()?))
}

/// An Anthropic (Claude) BYOK adapter backed by the live reqwest transport — a hosted
/// passthrough backend with the operator's `api_key`. `base_url` is usually
/// [`DEFAULT_ANTHROPIC_URL`].
pub fn live_anthropic(
    base_url: &str,
    api_key: &str,
) -> Result<AnthropicAdapter<ReqwestClient>, AdapterError> {
    Ok(AnthropicAdapter::new(base_url, api_key, ReqwestClient::new()?))
}

/// A Google Gemini BYOK adapter backed by the live reqwest transport, with the operator's
/// `api_key`. `base_url` is usually [`DEFAULT_GEMINI_URL`].
pub fn live_gemini(
    base_url: &str,
    api_key: &str,
) -> Result<GeminiAdapter<ReqwestClient>, AdapterError> {
    Ok(GeminiAdapter::new(base_url, api_key, ReqwestClient::new()?))
}

/// An OpenAI-compatible embeddings BYOK adapter backed by the live reqwest transport, with the
/// operator's `api_key`. `base_url` is usually [`DEFAULT_OPENAI_EMBEDDINGS_URL`] (or a
/// Gemini-OAI-compat / Voyage / local endpoint).
pub fn live_openai_embeddings(
    base_url: &str,
    api_key: &str,
) -> Result<OpenAiEmbeddingAdapter<ReqwestClient>, AdapterError> {
    Ok(OpenAiEmbeddingAdapter::new(base_url, api_key, ReqwestClient::new()?))
}
