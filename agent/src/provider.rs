// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Provider-side swarm wiring: advertise an engine's models to the DHT and serve inbound
//! requests by proxying to the engine.
//!
//! [`Provider`] joins an [`EngineAdapter`] to a [`NetworkHandle`]:
//! * [`announce_models`](Provider::announce_models) — detect the engine's models and
//!   publish a [`PeerRecord`] (canonical id + this node's libp2p id + ed25519 key) for
//!   each, so consumers/routers can discover them.
//! * [`run_inbound`](Provider::run_inbound) — the blocking serve loop: poll inbound proxy
//!   requests, dispatch the serve method byte to [`handle_serve_inbound`], and reply with
//!   the (buffered) completion.
//!
//! The pure pieces — record construction and the method-byte dispatch — are unit-tested;
//! the loop itself is thin glue over the live swarm.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::share_policy::{PolicyWatcher, SharePolicy};

use openhydra_network::handle::NetworkHandle;
use openhydra_network::types::PeerRecord;
use openhydra_protocol::credit::{throttle_multiplier, CreditAccount};
use openhydra_protocol::model_id::{assign_public_ids, is_valid_canonical_field};
use openhydra_protocol::payout::SettlementAsset;
use openhydra_protocol::receipts::CoSignedReceipt;
use openhydra_protocol::store::Store;

use crate::adapter::{AdapterError, DetectedModel, EngineAdapter};
use crate::attest::{attest_refusal, Attestor, ATTEST_CHALLENGE};
use crate::prompt_score::{
    handle_model_info_inbound, handle_prompt_score_inbound, quant_hint_from_name, score_refusal, InflightGate,
    ModelInfo, MODEL_INFO_REQUEST, PROMPT_SCORE_CHALLENGE,
};
use crate::aup::{AupDecision, AupPolicy};
use crate::ratelimit::{RateLimitConfig, RateLimiter};
use crate::receipt::{handle_receipt_inbound, BindRejection, RECEIPT_BATCH, RECEIPT_REQUEST};
use crate::serve::{
    failed_serve_billable, frame_response, handle_serve_request, FetchChunksResponse,
    FetchResponse, ServeChunk, ServeRequest, ServeSummary,
};
use crate::status::TransferStats;
use crate::workpool::WorkerPool;

/// Base serve delay scaled by [`throttle_multiplier`] for a throttled (leecher) consumer
/// (M2.3 enforcement). Modest — even the deepest leecher's wait is `BASE_THROTTLE *
/// MAX_THROTTLE_MULT` (≈1.8s at the defaults), a slowdown, never a block. Tunable.
const BASE_THROTTLE: Duration = Duration::from_millis(200);

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// libp2p proxy method byte for an inference serve request (consumer → provider). Sits
/// alongside the existing peer method bytes (0x01 Forward … 0x07 Receipt).
pub const SERVE_REQUEST: u8 = 0x10;

/// libp2p proxy method byte for a **reconnect-and-fetch** request (consumer → provider):
/// `0x11 ‖ nonce(16)`. A consumer whose serve connection dropped during a long generation
/// re-requests the buffered result by the same nonce it committed for settlement, on a fresh
/// circuit, instead of losing the completed work. See `RECONNECT_AND_FETCH_PLAN.md`.
pub const FETCH_RESULT: u8 = 0x11;

/// libp2p proxy method byte for a streaming **chunk poll** (consumer → provider):
/// `0x14 ‖ nonce(16) ‖ offset(4, big-endian)`. The consumer polls for the serve frames at or
/// after `offset`; the provider replies with a [`FetchChunksResponse`] carrying the incremental
/// slice, prunes the acknowledged prefix, and reports `done` when the terminal frame is included.
/// (`0x12` is [`RECEIPT_REQUEST`](crate::receipt::RECEIPT_REQUEST); `0x13` is [`SERVE_STREAM`].)
/// See `STREAMING_SERVE_P1_PLAN.md`.
pub const FETCH_CHUNKS: u8 = 0x14;

/// libp2p proxy method byte to **open a stream** (consumer → provider): `0x13 ‖ ServeRequest`.
/// Same request body as [`SERVE_REQUEST`], but instead of buffering the whole completion and
/// returning it in one blob, the provider submits the generation to the worker pool, replies
/// with an immediate [`FetchChunksResponse`] ack, and streams the frames incrementally to
/// [`FETCH_CHUNKS`] polls. A legacy provider that doesn't know this byte answers with a framed
/// `Error` blob, which the consumer detects (it fails to decode as a `FetchChunksResponse`) and
/// falls back to [`SERVE_REQUEST`].
pub const SERVE_STREAM: u8 = 0x13;

/// libp2p proxy method byte for an M5 **remote scope-set** control command (a control-capable swarm
/// member → an owner's rig): `0x15 ‖ json(RemoteScopeSet)`. The provider authenticates it
/// owner-authoritatively (credential [`CAP_CONTROL`] bound to the connecting peer + a member
/// signature + a replay window) and applies the scope to its share policy. Replies with a
/// `json(RemoteScopeAck)`. (0x14 is [`FETCH_CHUNKS`].)
pub const REMOTE_SCOPE_SET: u8 = 0x15;

/// libp2p proxy method byte to **close a stream** (consumer → provider): `0x19 ‖ nonce(16) ‖
/// offset(4, big-endian)`. The consumer is done with it (it broke, or its client left): the provider
/// replies with the frames from `offset` up to what its polls already returned, and nothing newer
/// (so the consumer holds exactly what it owes for), stops generating, and keeps the stream until
/// it is settled or its commitment expires (review S8). An older provider answers with an error
/// blob that doesn't decode as a [`FetchChunksResponse`].
pub const STREAM_CLOSE: u8 = 0x19;

/// Own-models request (phase 0.3), from this machine's own gateway: `0x1A`, no body. Replied with
/// json [`OwnModels`]: every model this provider shares, whatever its reach, so the gateway it runs
/// beside can use its Device and Private models, which are never announced and (Device) never
/// carded. Anyone else gets an empty list, so it can't be used to look for private models.
pub const OWN_MODELS_REQUEST: u8 = 0x1A;

/// libp2p proxy method byte a consumer acknowledges what a push stream (#4) brought it with:
/// `0x1C ‖ nonce(16) ‖ offset(4, big-endian)`, written on the push stream itself. The frames before
/// `offset` arrived, so the provider may drop them (a pushed frame is otherwise kept, in case the
/// stream breaks and the consumer polls for it), and the consumer is still reading. Never answered.
pub const STREAM_ACK: u8 = 0x1C;

/// The hold a push stream's provider uses when its open asked for none: how long it waits with
/// nothing new before it pushes an empty reply, which tells the consumer the stream is alive.
const PUSH_KEEPALIVE_MS: u32 = 10_000;

/// A push stream (#4) the provider is serving: each reply to its open, and to each poll it then
/// holds for itself at the next offset, goes to the consumer on the stream.
#[derive(Debug, Clone)]
struct PushedStream {
    nonce: [u8; 16],
    peer: String,
    /// How long each of its polls is held with nothing new (the consumer's hold).
    hold_ms: u32,
}

/// The reply to [`OWN_MODELS_REQUEST`]: this provider's ids and the names its shared models are
/// served under (empty for anyone but this machine).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OwnModels {
    /// This provider's OpenHydra peer id.
    pub peer_id: String,
    /// This provider's public key (hex).
    pub public_key: String,
    /// The models it shares, by the name it serves them under.
    pub models: Vec<String>,
    /// Those of [`Self::models`] it also announces to the public network (reach Global): others may
    /// serve them too, so the gateway beside it can fall back to them. An older provider sends none,
    /// which reads as "this machine only" (the private side).
    #[serde(default)]
    pub global: Vec<String>,
}

/// How long a completed (or in-flight) serve result stays fetchable. Must comfortably exceed
/// the NAT/relay re-establishment window (~10–70s) so a reconnecting consumer still finds it.
const RESULT_TTL_MS: u64 = 120_000;
/// Hard cap on buffered results (count) — evict oldest-first past this.
const MAX_RESULT_ENTRIES: usize = 256;
/// Hard cap on total buffered result bytes (a single 4K video base64 is MBs) — evict
/// oldest-first past this so the buffer can't become a memory DoS.
const MAX_RESULT_BYTES: usize = 64 * 1024 * 1024;
/// E-S8-style per-peer rate cap on fetch requests (cheap map lookups, but still bounded).
const FETCH_RATE_RPS: f64 = 50.0;
const FETCH_RATE_BURST: f64 = 100.0;
const FETCH_RATE_MAX_TRACKED: usize = 4096;
/// Per-peer cap on attestation challenges: one a minute. Each answer is a Secure Enclave signature
/// (slower than Ed25519), and a consumer re-attests only every 5 minutes.
const ATTEST_RATE_RPS: f64 = 1.0 / 60.0;
const ATTEST_RATE_BURST: f64 = 2.0;
/// How long after a serve its consumer's challenges skip the provider-wide attestation cap: a flood
/// from peers we never served (free identities) can't crowd out the consumers we serve.
const SERVED_ATTEST_PRIORITY_MS: u64 = 60 * 60 * 1000;
/// Peers remembered for that (the oldest are forgotten first).
const MAX_RECENTLY_SERVED: usize = 4096;
/// How long after we answered a verifier's challenge it counts as mid-round (see
/// `Provider::scored_recently`): a round sends its next text within seconds.
const IN_ROUND_MS: u64 = 2 * 60 * 1000;
/// A peer may move its challenges to another model at most once within this long: each switch can
/// need a side-scorer (re)load, which a peer must not be able to force back to back (review round 4
/// L4-7; round 8 L8-4 counts switches, not models, so alternating two models doesn't get round it),
/// while a gateway checking two models of one provider in turn isn't held up (R5L-3). At most two an
/// hour per peer, within the side-scorer's six starts an hour (R6-6).
const SCORE_SWITCH_MIN_MS: u64 = 30 * 60 * 1000;
const ATTEST_RATE_MAX_TRACKED: usize = 4096;
/// Cap on attestation challenges across all peers: the per-peer cap alone lets many peers (or one
/// with many identities) keep the Secure Enclave signing nonstop.
const ATTEST_GLOBAL_RPS: f64 = 20.0;
const ATTEST_GLOBAL_BURST: f64 = 40.0;
/// The single key the global attestation bucket is kept under.
const ATTEST_GLOBAL_KEY: &str = "*";
/// A second provider-wide bucket, for consumers we served recently once the main one is spent: they
/// still get attested under a flood, but a flood of identities that each took a tiny serve can't use
/// it to sign without bound (review round 4 X4-12).
const ATTEST_SERVED_RPS: f64 = 5.0;
const ATTEST_SERVED_BURST: f64 = 20.0;
/// How long a peer that passed a private model's swarm gate may attest that model (see
/// `Provider::private_attestable`).
const PRIVATE_ATTEST_WINDOW_MS: u64 = 24 * 60 * 60 * 1000;
/// `(peer, model)` pairs remembered for that (the oldest are forgotten first).
const MAX_PRIVATE_ATTEST_PAIRS: usize = 4096;
/// Per-peer cap on prompt-scoring challenges. A verifier round is 24 challenges sent one at a time
/// (~1 s each on an L4), so this admits a round without queueing but stops one peer hogging the
/// engine; the provider-wide `InflightGate` is the hard bound.
const SCORE_RATE_RPS: f64 = 2.0;
const SCORE_RATE_BURST: f64 = 4.0;

/// A buffered serve result, keyed by the consumer's committed nonce, so a reconnecting
/// consumer can fetch it after the serve connection drops (reconnect-and-fetch).
struct BufferedResult {
    /// The consumer libp2p peer id allowed to fetch — the `reply_to` from the serve request.
    /// A fetch from any other authenticated peer is `Forbidden`.
    reply_to: String,
    state: ResultState,
    /// Encoded-frame byte size, for the total-bytes cap.
    bytes: usize,
    recorded_ms: u64,
}

/// Lifecycle of a buffered result: generating (in-flight; a fetch says "retry") → ready
/// (the encoded [`ServeChunk`] frames, byte-identical to a fresh serve response).
enum ResultState {
    Generating,
    Ready(Vec<Vec<u8>>),
}

/// Build the DHT record advertising one detected model.
///
/// `model_id` (the DHT key consumers look up) is the **engine handle** (e.g. Ollama's
/// `"qwen2.5:7b"`) — the familiar name a consumer requests; it's also what the provider's
/// adapter serves (`ServeRequest.model_ref`). `canonical_model_id` carries the precise
/// `family/params/quant/template_hash` for the router's `is_compatible` filter.
/// `host`/`port` are advisory — routing is by `libp2p_peer_id`.
///
/// `public_id` is the name the model is announced under: its engine id when that is a name the
/// network accepts, else the cleaned-up name from [`PublicNames`] (never a raw path).
///
/// MVP-limitation: keying on the engine handle means the same model served via two
/// different engines (Ollama vs vLLM) advertises under different ids; a normalized
/// cross-engine discovery key is the model-id-governance refinement (deferred).
pub fn build_peer_record(
    model: &DetectedModel,
    public_id: &str,
    openhydra_peer_id: &str,
    libp2p_peer_id: &str,
    public_key_hex: &str,
    host: &str,
    port: u16,
) -> PeerRecord {
    PeerRecord {
        peer_id: openhydra_peer_id.to_string(),
        model_id: public_id.to_string(),
        host: host.to_string(),
        port,
        // The canonical id is optional; one the network would refuse (a GGUF family name with
        // spaces or brackets) is left out rather than costing the model its announcement.
        canonical_model_id: if is_valid_canonical_field(&model.canonical_id) {
            model.canonical_id.clone()
        } else {
            String::new()
        },
        libp2p_peer_id: libp2p_peer_id.to_string(),
        public_key: public_key_hex.to_string(),
        ..Default::default()
    }
}

/// How many models [`Provider::warm_up_engine`] warms: each one loads into the engine's memory, and
/// more than fit would only push each other out.
const MAX_WARM_UP_MODELS: usize = 2;

/// Whether `model` on engine `engine` is worth a warm-up request before announcing. Local engines
/// that load a model on first use (Ollama, llama.cpp's router, and whatever `auto` found running):
/// on a fresh GPU machine Ollama's first requests took 1m40s (2026-10-29: the model loaded in a
/// second, the first generation didn't come for 100 s; later ones in 36 ms), past a consumer's
/// 90 s timeout. Never a hosted API (it would bill the operator), and never an image or video
/// workflow (one "request" there is a whole generation).
/// Whether the serve loop re-announces now, and whether that is the regular announcement (which
/// alone sets the time of the next one). A re-announce because the policy or the network changed
/// goes out at once but leaves the regular schedule where it was: the network layer re-announces
/// at a provider's first relay reservation and its first gossip peer, a few seconds after start,
/// and when that also restarted the 2-minute wait, a gateway that joined after them heard of the
/// provider ~30-40 s later than it had in 0.3.24 (live, 11 Nov: 65 s → 95 s after the gateway
/// started).
fn reannounce_due(
    policy_changed: bool,
    network_changed: bool,
    since_regular: std::time::Duration,
    every: std::time::Duration,
) -> (bool, bool) {
    let regular = since_regular >= every;
    (regular || policy_changed || network_changed, regular)
}

/// What the serve loop compares against to know whether a re-announce is owed: the network
/// generation and the count of "Announce now" requests, as of just before an announce read them.
/// Taken before the provider's first announce (`Provider::announce_mark`) and handed to
/// [`Provider::run_inbound_since`]: taken after it, as before, a bump or a request that arrived
/// while the first announce ran (the status server is already up; the event loop bumps at the first
/// relay reservation and the first gossip peer) was taken as already announced, and lost
/// (adversarial review 29 Nov).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnnounceMark {
    pub generation: u64,
    pub requests: u64,
}

/// The first wait before retrying an owed re-announce that failed, doubled per failure up to
/// [`ANNOUNCE_RETRY_MAX`].
const ANNOUNCE_RETRY_FIRST: std::time::Duration = std::time::Duration::from_secs(5);
const ANNOUNCE_RETRY_MAX: std::time::Duration = std::time::Duration::from_secs(60);

/// Whether the network generation (#42) or an "Announce now" request (`/control/announce`) still
/// owes a re-announce. A debt is paid only by an announce this loop actually ran and that
/// succeeded: when the loop's announce yields to one already in flight (the policy watcher's), that
/// one may have read the network before the bump, so the debt stays and the next poll tick tries
/// again (adversarial review 29 Nov: "Announce now" answered "queued" for an announce that never
/// came). A failed announce (the engine restarting) sent nothing, so the debt stays too, retried
/// after a back-off rather than on every sub-second tick.
#[derive(Debug)]
struct NetworkAnnounce {
    /// The generation last seen.
    seen: u64,
    /// The request count last seen.
    seen_requests: u64,
    /// A re-announce is due and hasn't succeeded yet.
    owed: bool,
    /// Failed announces in a row while owed, and when the next may be tried.
    failures: u32,
    retry_at: Option<std::time::Instant>,
}

/// What [`NetworkAnnounce::observe`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AnnounceDue {
    /// A re-announce is owed and may run now (not waiting out a failure's back-off).
    due: bool,
    /// The network generation moved just now.
    moved: bool,
    /// An "Announce now" request arrived just now.
    requested: bool,
}

impl NetworkAnnounce {
    fn new(mark: AnnounceMark) -> Self {
        Self { seen: mark.generation, seen_requests: mark.requests, owed: false, failures: 0, retry_at: None }
    }

    /// Note the current `generation` and request count at `now`.
    fn observe(&mut self, generation: u64, requests: u64, now: std::time::Instant) -> AnnounceDue {
        let moved = generation != self.seen;
        let requested = requests != self.seen_requests;
        if moved || requested {
            self.seen = generation;
            self.seen_requests = requests;
            self.owed = true;
        }
        let due = self.owed && self.retry_at.is_none_or(|t| now >= t);
        AnnounceDue { due, moved, requested }
    }

    /// An announce succeeded after the last `observe`: it read the network as of that generation
    /// and answered every request seen. A bump while it ran shows up at the next `observe`.
    fn ran(&mut self) {
        self.owed = false;
        self.failures = 0;
        self.retry_at = None;
    }

    /// An announce failed at `now`. If one is owed it stays owed, tried again after a back-off;
    /// returns that wait (None when nothing is owed).
    fn failed(&mut self, now: std::time::Instant) -> Option<std::time::Duration> {
        if !self.owed {
            return None;
        }
        let wait = ANNOUNCE_RETRY_FIRST.saturating_mul(1u32 << self.failures.min(5)).min(ANNOUNCE_RETRY_MAX);
        self.failures = self.failures.saturating_add(1);
        self.retry_at = Some(now + wait);
        Some(wait)
    }
}

fn warm_up_worthwhile(engine: &str, model: &DetectedModel) -> bool {
    let name = model.engine_ref.to_ascii_lowercase();
    matches!(engine, "ollama" | "llama.cpp" | "auto")
        && !model.family.starts_with("comfyui")
        && model.family != "stable-diffusion"
        // Embedding models don't chat; Ollama's cloud models run on ollama.com, on the operator's quota.
        && !model.family.contains("bert")
        && !name.contains("embed")
        && !name.ends_with("-cloud")
        && !name.ends_with(":cloud")
}

/// The names this provider's models go by on the network. Other nodes refuse a record whose model
/// name is outside `openhydra_protocol::model_id::is_valid_model_id` (a leading `/`, backslashes,
/// brackets, quotes…), so a model whose engine id is one of those — a vLLM model served from a
/// directory, a ComfyUI checkpoint named `Flux (dev).safetensors` — is announced under a cleaned-up
/// name instead ([`assign_public_ids`]), and requests for that name are served by the engine id.
/// Rebuilt from detection on every announce pass.
#[derive(Debug, Default, Clone)]
pub struct PublicNames {
    /// Public name → engine id, for every detected model whose two names differ.
    engine_of: HashMap<String, String>,
    /// Engine id → public name, for the same models.
    public_of: BTreeMap<String, String>,
}

impl PublicNames {
    pub fn from_engine_refs<'a, I: IntoIterator<Item = &'a str>>(engine_refs: I) -> Self {
        let mut names = Self::default();
        for (engine, public) in assign_public_ids(engine_refs) {
            if engine != public {
                tracing::debug!(engine = %engine.escape_debug(), public = %public, "model announced under a cleaned-up name");
                names.engine_of.insert(public.clone(), engine.clone());
                names.public_of.insert(engine, public);
            }
        }
        names
    }

    /// The engine id a request names. A public name maps to its engine id; any other name is taken
    /// as the engine id itself (a model whose names agree, or a raw engine id from a local tool).
    /// Unambiguous: a public name is always a valid name, and a valid engine id is its own public
    /// name, so no engine id is ever another model's public name.
    pub fn engine_ref<'a>(&'a self, name: &'a str) -> &'a str {
        self.engine_of.get(name).map(String::as_str).unwrap_or(name)
    }

    /// The name `engine_ref` is announced under.
    pub fn public<'a>(&'a self, engine_ref: &'a str) -> &'a str {
        self.public_of.get(engine_ref).map(String::as_str).unwrap_or(engine_ref)
    }

    /// Engine id → public name for the models whose names differ (the Share view's mapping).
    pub fn renamed(&self) -> &BTreeMap<String, String> {
        &self.public_of
    }
}

/// M6/F2: decide which models' `MODEL_WITHDRAWN` tombstones to (re)publish this announce pass, and
/// advance the re-publish countdown in `pending`. Pure so the bookkeeping is unit-testable without a
/// swarm. Ordering matters:
///   1. every model dropped since last pass (`last \ desired`) (re)starts a fresh countdown;
///   2. every model intended again (`desired`) is cancelled — a re-shared model must never be
///      withdrawn, even if a countdown was still running;
///   3. every still-pending model is published this pass and its counter decremented, expiring at
///      zero (so a tombstone is issued exactly `republish_passes` times).
/// Returns the models to publish now (a fresh, freshness-check-passing message each time).
fn plan_withdrawals(
    last: &BTreeSet<String>,
    desired: &BTreeSet<String>,
    pending: &mut BTreeMap<String, u8>,
    republish_passes: u8,
) -> Vec<String> {
    for gone in last.difference(desired) {
        pending.insert(gone.clone(), republish_passes);
    }
    for intended in desired {
        pending.remove(intended);
    }
    let to_publish: Vec<String> = pending.keys().cloned().collect();
    pending.retain(|_, remaining| {
        *remaining = remaining.saturating_sub(1);
        *remaining > 0
    });
    to_publish
}

/// Withdrawal hysteresis (Finding 2) — compute the **effective** announce set that feeds
/// [`plan_withdrawals`], damping a transient detection blip so it can't publish a spurious
/// `MODEL_WITHDRAWN`. A model drops out of the announceable set (`desired`) for one of two reasons,
/// which this distinguishes:
///   * it is **still detected** but no longer announceable (the operator un-shared it, or flipped it
///     to Private) — an intentional withdrawal → evicted **now** (not added back to `effective`), and
///     its absence streak cleared;
///   * it **vanished from detection** — possibly a transient (`auto`/[`MultiAdapter`] mode folds one
///     engine's failed probe into a partial `Ok` list) → kept in `effective` (so no tombstone) until
///     it has been undetected for `grace` consecutive passes, then released to be withdrawn.
/// A model announceable again clears its streak. Pure + unit-testable; `absence` carries the streak
/// across passes. `grace <= 1` disables the hysteresis (immediate withdrawal, the pre-hysteresis
/// behaviour). The ~300s advert TTL backstops the (bounded) delay for a genuine engine-vanish.
fn apply_absence_grace(
    last: &BTreeSet<String>,
    desired: &BTreeSet<String>,
    detected: &BTreeSet<String>,
    absence: &mut BTreeMap<String, u8>,
    grace: u8,
) -> BTreeSet<String> {
    let mut effective = desired.clone();
    for gone in last.difference(desired) {
        if detected.contains(gone) {
            absence.remove(gone); // still present → intentional policy withdrawal, no grace
            continue;
        }
        let streak = absence.entry(gone.clone()).or_insert(0);
        *streak = streak.saturating_add(1);
        if *streak < grace {
            effective.insert(gone.clone()); // within grace → treat as still announced (no tombstone)
        } else {
            absence.remove(gone); // grace exhausted → release for withdrawal, stop tracking
        }
    }
    for present in desired {
        absence.remove(present); // announceable again → reset any streak
    }
    effective
}

/// Provider-side dispatch for one inbound proxy request → the buffered serve response.
///
/// On the [`SERVE_REQUEST`] method byte, run the request through `adapter` and return the
/// length-framed [`ServeChunk`](crate::serve::ServeChunk) sequence. Any other method byte
/// yields a single framed `Error` chunk (this loop only speaks the serve protocol).
pub fn handle_serve_inbound(data: &[u8], adapter: &dyn EngineAdapter) -> Vec<u8> {
    if data.first() != Some(&SERVE_REQUEST) {
        return frame_response(&[
            crate::serve::ServeChunk::Error("unsupported method".into()).encode(),
        ]);
    }
    let mut chunks: Vec<Vec<u8>> = Vec::new();
    handle_serve_request(&data[1..], adapter, &mut |c| chunks.push(c.to_vec()));
    frame_response(&chunks)
}

/// Persist an accepted co-signed receipt to the ledger, if a store is configured.
///
/// Best-effort and side-effecting only: a missing store or a ledger error never fails the
/// request (the consumer already holds the same co-signed receipt as its own proof). Pure
/// enough to unit-test without a live node — the signing/co-signing happens upstream in
/// [`handle_receipt_inbound`]; this is just the persistence decision.
fn ledger_receipt(store: Option<&Store>, accepted: Option<&CoSignedReceipt>) {
    if let (Some(store), Some(receipt)) = (store, accepted) {
        match store.record_receipt(receipt) {
            Ok(true) => {
                eprintln!("openhydra-agent: ledgered receipt ({} tokens)", receipt.payload.tokens)
            }
            Ok(false) => eprintln!("openhydra-agent: receipt replay ignored (nonce already spent)"),
            Err(e) => eprintln!("openhydra-agent: ledger error (receipt not persisted): {e}"),
        }
    }
}

/// What the provider recorded about a serve, keyed by the consumer-committed receipt nonce,
/// so a settlement receipt can be validated against real work done (B-S1): same model,
/// `tokens <= served`, single-use, and fresh. Bounded + TTL-pruned (B-S7).
struct ServeCommitment {
    model_id: String,
    tokens: u64,
    recorded_ms: u64,
    /// The libp2p-authenticated peer the serve came from: only it may settle the receipt.
    served_peer: String,
    /// Whether the consumer got the whole completion (a buffered reply, or its stream polled to the
    /// end): only then is an unsettled serve its fault, and counts against it (credit window).
    delivered: bool,
    /// On Base, the wallet the serve request said its claims would come from: the receipt's claim
    /// must be signed by it.
    wallet: Option<[u8; 20]>,
}

/// How long a serve commitment stays settleable, and the receipt-freshness window (B-S1/S7).
const COMMITMENT_TTL_MS: u64 = 5 * 60 * 1000;
/// Allowance for consumer/provider clock skew on the receipt timestamp.
const CLOCK_SKEW_MS: u64 = 60 * 1000;
/// Hard cap on outstanding (un-settled) commitments — a backstop so a flood of serves whose
/// receipts never arrive can't grow the map without bound.
const MAX_COMMITMENTS: usize = 10_000;
/// Outstanding commitments one peer may hold; past it its oldest goes, so one peer can't crowd
/// everyone else's out of the map.
const MAX_COMMITMENTS_PER_PEER: usize = 256;

/// Credit window (a provider that charges, see [`payment_window`]): how long after a serve its
/// receipt may stay unsettled before the consumer gets no more serves. A consumer settles right
/// after the completion; a few queued settlements to one provider take well under this.
const SETTLE_GRACE_MS: u64 = 2 * 60 * 1000;
/// …and how many served tokens it may have unsettled at once (a burst of parallel serves).
const MAX_UNSETTLED_TOKENS: u64 = 65_536;
/// Serves whose receipt never came, within [`DEFAULT_WINDOW_MS`], after which a consumer is refused.
const MAX_DEFAULTS: usize = 3;
const DEFAULT_WINDOW_MS: u64 = 24 * 60 * 60 * 1000;
/// Consumers whose defaults a provider remembers (the oldest are forgotten first).
const MAX_DEFAULT_PEERS: usize = 4096;
/// Paid serves one consumer may have generating at once (each reserves its `max_tokens` against the
/// unpaid-token cap while it runs).
const MAX_UNPAID_CONCURRENT: usize = 8;
/// What a paid serve without `max_tokens` reserves while it runs.
const DEFAULT_RESERVE_TOKENS: u64 = 8_192;
/// Unsettled serves one consumer may have at once.
const MAX_UNSETTLED_SERVES: usize = 64;
/// How much a paid serve's reservation grows at a time once it has generated what it reserved.
const RESERVE_STEP_TOKENS: u64 = 1_024;

/// What a paid serve reserves against the unpaid-token cap when it starts: its `max_tokens`, at most
/// [`DEFAULT_RESERVE_TOKENS`]. It grows as the serve generates past it, while the credit window
/// has room ([`Provider::grow_reservation`]); a serve that can't grow stops there. So no serve can
/// leave more unpaid than the window, and the engine is never sent a cap the client didn't ask for.
fn paid_reservation(requested: Option<u32>) -> u64 {
    requested.map_or(DEFAULT_RESERVE_TOKENS, |t| u64::from(t).min(DEFAULT_RESERVE_TOKENS))
}

/// A consumer's serve not yet paid for, as the credit window sees it.
#[derive(Debug, Clone, Copy)]
struct Unsettled {
    at: u64,
    tokens: u64,
    /// Whether the consumer got all of it; a serve it didn't still counts toward its caps (it had the
    /// output it read), but isn't held against it once the grace period runs out.
    delivered: bool,
}

/// The credit window: whether a consumer may be served now, given its unsettled serves
/// (`(served at, tokens)`) and how many of its serves went unpaid within [`DEFAULT_WINDOW_MS`].
/// Payment is otherwise voluntary (a consumer has its tokens before it signs anything), so this
/// bounds what a consumer can take without paying: about one serve, or what fits in the grace
/// period.
///
/// `unsettled` are its serves not yet paid for, delivered or not (a stream abandoned just short of
/// its end was still read), `generating` the reservations of its paid serves still running, and
/// `reserving` what this request would reserve.
fn payment_window(unsettled: &[Unsettled], generating: &[u64], reserving: u64, defaults: usize, now: u64) -> Result<(), String> {
    if defaults >= MAX_DEFAULTS {
        return Err(format!("{defaults} recent serves were never paid for; this provider won't serve you for now"));
    }
    if unsettled.iter().any(|u| u.delivered && now.saturating_sub(u.at) > SETTLE_GRACE_MS) {
        return Err("a serve from this provider is still unpaid; settle it before asking for more".into());
    }
    if unsettled.len() >= MAX_UNSETTLED_SERVES || generating.len() >= MAX_UNPAID_CONCURRENT {
        return Err("too many serves are still unpaid or running; settle them before asking for more".into());
    }
    let owed = unsettled.iter().map(|u| u.tokens).sum::<u64>() + generating.iter().sum::<u64>();
    if owed.saturating_add(reserving) > MAX_UNSETTLED_TOKENS {
        return Err(if owed == 0 {
            format!("max_tokens {reserving} is more than this provider serves on credit ({MAX_UNSETTLED_TOKENS})")
        } else {
            format!(
                "{owed} served tokens are still unpaid or running, and this request's max_tokens ({reserving}) \
                 doesn't fit beside them ({MAX_UNSETTLED_TOKENS} on credit); lower max_tokens, or retry once they settle"
            )
        });
    }
    Ok(())
}

/// Record that `peer` passed private `model`'s swarm gate at `now` (with what it passed with, `v`),
/// keeping at most [`MAX_PRIVATE_ATTEST_PAIRS`] pairs: a pair already there is refreshed in place;
/// otherwise, when full, expired ones go first, then the oldest.
fn note_private_member_in<V>(m: &mut HashMap<(String, String), (u64, V)>, peer: &str, model: &str, now: u64, v: V) {
    let key = (peer.to_string(), model.to_string());
    if !m.contains_key(&key) && m.len() >= MAX_PRIVATE_ATTEST_PAIRS {
        m.retain(|_, (at, _)| now.saturating_sub(*at) <= PRIVATE_ATTEST_WINDOW_MS);
        if m.len() >= MAX_PRIVATE_ATTEST_PAIRS {
            if let Some(oldest) = m.iter().min_by_key(|(_, (at, _))| *at).map(|(k, _)| k.clone()) {
                m.remove(&oldest);
            }
        }
    }
    m.insert(key, (now, v));
}

/// What `peer` passed private `model`'s swarm gate with, if it did within
/// [`PRIVATE_ATTEST_WINDOW_MS`]. Anyone else gets the same refusal as for an unshared model, so a
/// challenge still can't probe for private models.
fn private_member_in<'a, V>(m: &'a HashMap<(String, String), (u64, V)>, peer: &str, model: &str, now: u64) -> Option<&'a V> {
    m.get(&(peer.to_string(), model.to_string()))
        .filter(|(at, _)| now.saturating_sub(*at) <= PRIVATE_ATTEST_WINDOW_MS)
        .map(|(_, v)| v)
}

/// A paid serve's reservation against its consumer's unpaid-token cap while it generates; released
/// when dropped (the serve recorded, or failed).
struct PaymentReservation {
    generating: Arc<Mutex<HashMap<String, Vec<Running>>>>,
    peer: String,
    /// Tells this reservation apart from the consumer's others in `generating`.
    id: u64,
    /// What it reserved at the start ([`paid_reservation`]).
    initial: u64,
}

/// A paid serve running now, as its consumer's credit window counts it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Running {
    id: u64,
    /// What it holds against the window: its reservation (grown as it generates).
    tokens: u64,
    /// Its receipt nonce: a stream's commitment grows under it while it runs, and is already
    /// counted by `tokens` (never less than what was sent).
    nonce: [u8; 16],
}

/// What `peer`'s unsettled commitments owe, leaving out those of serves still running (`running`),
/// which their reservations count. A finished stream is counted for all it generated (`generated`,
/// [`generated_of`]), fetched yet or not: its reservation ended with its generation, and its consumer
/// can still fetch the rest (review round 4 M4).
fn unsettled_of(
    map: &HashMap<[u8; 16], ServeCommitment>,
    peer: &str,
    running: &[Running],
    generated: &HashMap<[u8; 16], u64>,
) -> Vec<Unsettled> {
    let is_running = |n: &[u8; 16]| running.iter().any(|r| r.nonce == *n);
    let committed = map.iter().filter(|(n, c)| c.served_peer == peer && !is_running(n)).map(|(n, c)| Unsettled {
        at: c.recorded_ms,
        tokens: c.tokens.max(generated.get(n).copied().unwrap_or(0)),
        delivered: c.delivered,
    });
    let unread = generated
        .iter()
        .filter(|(n, _)| !map.contains_key(*n) && !is_running(n))
        .map(|(_, t)| Unsettled { at: 0, tokens: *t, delivered: false });
    committed.chain(unread).collect()
}

/// What each of `peer`'s finished, still-open streams generated, by nonce: the billable count of all
/// its frames ([`StreamBuffer::tally`]).
fn generated_of(streams: &HashMap<[u8; 16], StreamBuffer>, peer: &str) -> HashMap<[u8; 16], u64> {
    streams
        .iter()
        .filter(|(_, b)| b.reply_to == peer && b.done && !b.closed)
        .map(|(n, b)| (*n, b.tally.billable(b.billing.max_tokens)))
        .filter(|(_, t)| *t > 0)
        .collect()
}

impl Drop for PaymentReservation {
    fn drop(&mut self) {
        let mut map = self.generating.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = map.get_mut(&self.peer) {
            if let Some(i) = v.iter().position(|r| r.id == self.id) {
                v.swap_remove(i);
            }
            if v.is_empty() {
                map.remove(&self.peer);
            }
        }
    }
}

/// A verified on-chain claim a provider keeps per `(consumer, model)` to settle: the claim is the
/// pair's (consumer from the key's receipt, this provider, the model) at `cumulative`, until
/// `expires_at`; `signer` is the Base wallet that signed it (pinned per pair).
#[derive(Debug, Clone, PartialEq, Eq)]
struct KeptClaim {
    cumulative: u64,
    expires_at: u64,
    signer: Option<[u8; 20]>,
    sig: Vec<u8>,
}

/// The first byte of a [`KeptClaim`]'s encoding: rows kept before it (an expiry and a signature) don't
/// decode as one.
const KEPT_CLAIM_TAG: u8 = 0xC6;

impl KeptClaim {
    fn to_bytes(&self) -> Vec<u8> {
        let mut b = vec![KEPT_CLAIM_TAG];
        b.extend_from_slice(&self.cumulative.to_le_bytes());
        b.extend_from_slice(&self.expires_at.to_le_bytes());
        match self.signer {
            Some(s) => {
                b.push(1);
                b.extend_from_slice(&s);
            }
            None => b.push(0),
        }
        b.extend_from_slice(&self.sig);
        b
    }

    fn from_bytes(b: &[u8]) -> Option<Self> {
        let b = b.strip_prefix(&[KEPT_CLAIM_TAG])?;
        let cumulative = u64::from_le_bytes(b.get(..8)?.try_into().ok()?);
        let expires_at = u64::from_le_bytes(b.get(8..16)?.try_into().ok()?);
        let (signer, rest) = match b.get(16)? {
            0 => (None, b.get(17..)?),
            1 => (Some(b.get(17..37)?.try_into().ok()?), b.get(37..)?),
            _ => return None,
        };
        Some(KeptClaim { cumulative, expires_at, signer, sig: rest.to_vec() })
    }
}

/// What a receipt request is remembered by for an identical resend: its sender and its bytes.
fn recent_cosign_key(source_peer: &str, request: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update((source_peer.len() as u64).to_le_bytes());
    h.update(source_peer.as_bytes());
    h.update(request);
    h.finalize().into()
}

/// A `0x`-prefixed (or bare) hex EVM address.
fn parse_evm_address(s: &str) -> Option<[u8; 20]> {
    hex::decode(s.strip_prefix("0x").unwrap_or(s)).ok()?.try_into().ok()
}

/// Add a commitment to `map`, within [`MAX_COMMITMENTS`] and [`MAX_COMMITMENTS_PER_PEER`] (past it,
/// the peer's oldest goes). At [`MAX_COMMITMENTS`] the oldest undelivered commitment makes room
/// (a reply that never reached its consumer can't be held against it, so it costs only a payment
/// that wasn't coming); with none, nothing is added.
fn insert_commitment(map: &mut HashMap<[u8; 16], ServeCommitment>, nonce: [u8; 16], c: ServeCommitment) {
    // Never over an existing one: a commitment is replaced only by the serve that made it, in place
    // (review round 5, R5S-1).
    if map.contains_key(&nonce) {
        return;
    }
    let peers: Vec<([u8; 16], u64)> =
        map.iter().filter(|(_, o)| o.served_peer == c.served_peer).map(|(n, o)| (*n, o.recorded_ms)).collect();
    if peers.len() >= MAX_COMMITMENTS_PER_PEER {
        if let Some((oldest, _)) = peers.iter().min_by_key(|(_, at)| *at) {
            map.remove(oldest);
        }
    }
    if map.len() >= MAX_COMMITMENTS {
        match oldest_undelivered(map) {
            Some(n) => {
                map.remove(&n);
            }
            None => return, // backstop — refuse to grow past the cap (stale entries already pruned)
        }
    }
    map.insert(nonce, c);
}

/// The oldest commitment whose serve hasn't reached its consumer, if any.
fn oldest_undelivered(map: &HashMap<[u8; 16], ServeCommitment>) -> Option<[u8; 16]> {
    map.iter().filter(|(_, c)| !c.delivered).min_by_key(|(_, c)| c.recorded_ms).map(|(n, _)| *n)
}

/// Drop expired commitments from `map`, returning the peers whose serves they were: receipts that
/// never came.
fn prune_expired_commitments(map: &mut HashMap<[u8; 16], ServeCommitment>, now: u64) -> Vec<String> {
    let mut unpaid = Vec::new();
    map.retain(|_, c| {
        let live = now.saturating_sub(c.recorded_ms) <= COMMITMENT_TTL_MS;
        // Only a serve its consumer received is its default; one it never got isn't its fault.
        if !live && c.delivered {
            unpaid.push(c.served_peer.clone());
        }
        live
    });
    unpaid
}

/// E-S8: sustained ceiling on inbound *receipt* settlements processed per second, **per
/// sending peer**. Each receipt costs an Ed25519 verify + co-sign; unbounded, a peer can flood
/// them to burn CPU and monopolize the worker pool, starving real serve requests. Honest
/// volume is ~1 per completed serve, so this ceiling is far above legitimate need and only
/// bites a flood — and because it is keyed on the libp2p-authenticated sender (threaded in via
/// `InboundProxyItem.source_peer`), one abusive peer can't shed another peer's settlements.
const RECEIPT_RATE_RPS: f64 = 50.0;
/// E-S8: token-bucket burst above the sustained receipt rate (per peer).
const RECEIPT_RATE_BURST: f64 = 100.0;
/// E-S8: cap on distinct sender identities the receipt limiter tracks. The limiter reclaims
/// idle (full-bucket) entries first, so a peer churning identities can't turn it into a memory
/// DoS; memory is O(currently-throttled peers), bounded by this.
const RECEIPT_RATE_MAX_TRACKED: usize = 4096;

/// The weighted units a crypto-rail receipt must pay at least (the F2 floor): what we served by our
/// own count (`committed`, the serve commitment under the receipt's nonce), at the blended rate
/// the consumer's own step uses. Never the receipt's `tokens` or `completion_tokens`, which the
/// consumer fills in. Without an open commitment, the receipt's count (the commitment check
/// rejects that receipt anyway).
fn settlement_floor_units(committed: Option<u64>, receipt_tokens: u64) -> u64 {
    openhydra_protocol::weight::receipt_weighted_units(committed.unwrap_or(receipt_tokens), None)
}

/// Pure B-S1/B-S7 validation, extracted so it is unit-testable without a live `Provider`.
/// Prunes expired commitments, checks the receipt fields against the serve recorded under
/// `nonce`, and consumes the commitment (single-use) on success. `Err(reason)` rejects the
/// receipt before it is co-signed.
///
/// `consumer_peer` is the libp2p id the receipt's consumer key derives, `source_peer` the
/// authenticated sender of the receipt: both must be the peer that was served. Otherwise another
/// key (a throwaway one, whose per-pair high-water starts at zero) could settle someone else's serve.
#[allow(clippy::too_many_arguments)]
fn validate_and_consume_commitment(
    map: &mut HashMap<[u8; 16], ServeCommitment>,
    nonce: &[u8; 16],
    model_id: &str,
    tokens: u64,
    ts_unix_ms: u64,
    now: u64,
    consumer_peer: &str,
    source_peer: &str,
) -> Result<(), String> {
    // Receipt-timestamp freshness (B-S7): reject stale or far-future receipts.
    if ts_unix_ms + COMMITMENT_TTL_MS < now || ts_unix_ms > now + CLOCK_SKEW_MS {
        return Err("receipt timestamp outside freshness window".into());
    }
    map.retain(|_, c| now.saturating_sub(c.recorded_ms) <= COMMITMENT_TTL_MS);
    let c = map.get(nonce).ok_or("no serve commitment for this receipt nonce")?;
    if consumer_peer != c.served_peer || source_peer != c.served_peer {
        return Err("receipt is not from the consumer that was served".into());
    }
    if model_id != c.model_id {
        return Err("receipt model does not match the served model".into());
    }
    if tokens > c.tokens {
        return Err("receipt tokens exceed tokens actually served".into());
    }
    map.remove(nonce); // single-use
    Ok(())
}

/// One entry per key in a shared set while held (see `Provider::scoring_now`).
struct OneAtATime<'a> {
    set: &'a Mutex<std::collections::HashSet<String>>,
    key: String,
}

impl<'a> OneAtATime<'a> {
    /// Enter for `key`, or `None` while another holder for it is in.
    fn enter(set: &'a Mutex<std::collections::HashSet<String>>, key: &str) -> Option<Self> {
        set.lock().unwrap_or_else(|e| e.into_inner()).insert(key.to_string()).then(|| Self { set, key: key.to_string() })
    }
}

impl Drop for OneAtATime<'_> {
    fn drop(&mut self) {
        self.set.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.key);
    }
}

/// Pure reconnect-and-fetch lookup, extracted so it is unit-testable without a live
/// `Provider`. `source_peer` is the libp2p-authenticated fetcher; only the consumer that
/// committed the nonce (`reply_to`) may retrieve the buffered result.
fn fetch_from_buffer(
    map: &HashMap<[u8; 16], BufferedResult>,
    nonce: &[u8; 16],
    source_peer: &str,
) -> FetchResponse {
    match map.get(nonce) {
        None => FetchResponse::NotFound,
        // Ownership binding: a fetch from anyone but the committing consumer is refused, so a
        // peer that learns/guesses a nonce can't steal another consumer's result.
        Some(r) if r.reply_to != source_peer => FetchResponse::Forbidden,
        Some(r) => match &r.state {
            ResultState::Generating => FetchResponse::Generating,
            ResultState::Ready(frames) => FetchResponse::Ready(frame_response(frames)),
        },
    }
}

/// Evict oldest-first until the result buffer is within both the count and byte caps, so a
/// flood of buffered results (or a few huge ones) can't grow provider memory without bound.
/// O(n·evictions) but n ≤ [`MAX_RESULT_ENTRIES`], so trivial. Free fn (no `Self`) to keep it
/// unit-testable without a live `Provider`.
fn enforce_result_caps(map: &mut HashMap<[u8; 16], BufferedResult>) {
    loop {
        let total: usize = map.values().map(|r| r.bytes).sum();
        if map.len() <= MAX_RESULT_ENTRIES && total <= MAX_RESULT_BYTES {
            break;
        }
        match map.iter().min_by_key(|(_, r)| r.recorded_ms).map(|(k, _)| *k) {
            Some(oldest) => {
                map.remove(&oldest);
            }
            None => break,
        }
    }
}

// ── P1 streaming: trimmable-log stream buffer ──────────────────────────────────────────
//
// The reconnect-fetch buffer above ([`BufferedResult`], whole-result-until-TTL) does not
// survive thousands of concurrent streams: it holds every completed result whole until the
// TTL and evicts oldest-first, so active streams evict each other under load. The streaming
// path instead keys each nonce to a [`StreamBuffer`] — an append-only log with a *trimmable
// prefix*. A poll for absolute chunk `offset` proves the consumer holds `[0..offset)`, so the
// provider drops that prefix; per-stream memory is the un-fetched tail only (a few KB),
// independent of total generation size. See `STREAMING_SERVE_P1_PLAN.md`.
//
// This is a **separate map** from `results` (0x10/0x11 stays byte-for-byte unchanged); a given
// nonce is created by *either* a buffered serve *or* a streaming serve, never both, so the two
// buffers never alias.

/// How long a stream buffer stays fetchable after its last activity (append or poll). Matches
/// [`RESULT_TTL_MS`] so a consumer whose relay dropped mid-stream has the same reconnect window.
const STREAM_TTL_MS: u64 = RESULT_TTL_MS;
/// Global cap on live stream buffers. Streams are tiny (prune-on-ack keeps only the un-fetched
/// tail), so this is generous; the real bound on *generating* streams is the worker pool.
const MAX_STREAM_ENTRIES: usize = 512;
/// Per-peer fairness cap: one consumer can hold at most this many live streams, so one peer
/// opening many streams can never crowd out another's. Past it, admission makes room only from
/// **that peer's own** streams nobody is reading any more ([`STREAM_IDLE_EVICT_MS`]); with none,
/// the new stream is refused as overloaded and its consumer backs off and tries again (#32: it
/// used to evict the peer's oldest stream even mid-generation, ending replies being read).
const MAX_STREAMS_PER_PEER: usize = 128;
/// A stream its consumer hasn't polled for this long is no longer being read (a reading consumer
/// polls at least every hold, at most 15 s, or every 750 ms on a timer): the first room made for a
/// consumer's new stream past [`MAX_STREAMS_PER_PEER`].
const STREAM_IDLE_EVICT_MS: u64 = 30_000;
/// Global byte backstop across all live stream tails — a last-resort guard (deltas are small and
/// pruned, so this rarely bites), evicting the globally-oldest stream if somehow exceeded.
const MAX_STREAM_BYTES: usize = 64 * 1024 * 1024;
/// How long an admitted serve nonce is remembered once its serve ended: well past the commitment it
/// backs ([`COMMITMENT_TTL_MS`]), allowing for the consumer's clock. While its serve's commitment,
/// stream or result is still held, it is refused regardless.
const NONCE_MEMORY_MS: u64 = 2 * COMMITMENT_TTL_MS;
/// The most serve nonces remembered; past it the oldest is forgotten. Only admitted serves are
/// remembered (a refused one isn't), so reusing one that old needs this many paid-for serves between.
const MAX_SEEN_NONCES: usize = 65_536;

/// Note that `peer` challenges `model` at `now`, if it may (see [`SCORE_SWITCH_MIN_MS`]): the same
/// model as its last, or a switch at least that long after its previous one. Bounded by
/// [`MAX_RECENTLY_SERVED`] peers (past it, peers whose last switch is that old go first).
fn note_score_model(map: &mut HashMap<String, (String, u64)>, peer: &str, model: String, now: u64) -> bool {
    match map.get(peer) {
        Some((m, _)) if *m == model => return true,
        Some((_, since)) if now.saturating_sub(*since) < SCORE_SWITCH_MIN_MS => return false,
        _ => {}
    }
    if !map.contains_key(peer) && map.len() >= MAX_RECENTLY_SERVED {
        map.retain(|_, (_, since)| now.saturating_sub(*since) < SCORE_SWITCH_MIN_MS);
    }
    if map.contains_key(peer) || map.len() < MAX_RECENTLY_SERVED {
        map.insert(peer.to_string(), (model, now));
    }
    true
}

/// Workers answering stream polls, closes, result fetches and receipts, apart from the serve workers
/// (round 8 G8-1).
const CONTROL_WORKERS: usize = 2;
/// Whether an inbound message (by its first byte) is answered apart from generations (receipts on
/// a pool of their own, the rest on the control pool): quick work that must not wait behind them.
fn is_control_message(method: Option<u8>) -> bool {
    matches!(
        method,
        Some(FETCH_CHUNKS) | Some(STREAM_CLOSE) | Some(FETCH_RESULT) | Some(RECEIPT_REQUEST) | Some(RECEIPT_BATCH) | Some(OWN_MODELS_REQUEST)
    )
}

/// Ready fetches of one buffered result answered (round 9 B9-8): a consumer that lost a reply
/// fetches it once or twice; more is copying a large result over and over.
const MAX_RESULT_FETCHES: u8 = 8;

/// Whose turn it is on the prompt scorer (round 9 P9-2): the peer scoring now, the model, and its
/// texts in a row; and a peer turned away "busy" meanwhile for the same model (and when). Only the
/// same model: one model waiting on another is the side-scorer's turn-taking (round 10 X10-1).
#[derive(Default)]
struct ScoreTurn {
    holder: Option<(String, String, u32)>,
    waiting: Option<(String, String, u64)>,
}

/// Texts in a row one verifier scores while another waits, before it yields its turn.
const SCORE_TURN_TEXTS: u32 = 4;
/// How long a verifier turned away keeps its claim on the next turn (it retries every few seconds).
const SCORE_TURN_WAIT_MS: u64 = 60_000;

impl ScoreTurn {
    /// Whether `peer` must yield on `model`: another verifier has been waiting for the same model,
    /// and `peer` has had its texts on it.
    fn must_yield(&self, peer: &str, model: &str, now: u64) -> bool {
        matches!(&self.waiting, Some((w, m, at)) if w != peer && m == model && now.saturating_sub(*at) <= SCORE_TURN_WAIT_MS)
            && matches!(&self.holder, Some((h, m, n)) if h == peer && m == model && *n >= SCORE_TURN_TEXTS)
    }

    /// Note how `peer`'s challenge on `model` went: `scored`, or turned away `busy` while another
    /// verifier holds the same model (a yield included, so the yielding one gets its turn back).
    fn note(&mut self, peer: &str, model: &str, scored: bool, busy: bool, now: u64) {
        if scored {
            match &mut self.holder {
                Some((h, m, n)) if h == peer && m == model => *n += 1,
                _ => self.holder = Some((peer.to_string(), model.to_string(), 1)),
            }
            if matches!(&self.waiting, Some((w, _, _)) if w == peer) {
                self.waiting = None;
            }
        } else if busy
            && matches!(&self.holder, Some((h, m, _)) if h != peer && m == model)
            && self.waiting.as_ref().is_none_or(|(w, _, at)| w == peer || now.saturating_sub(*at) > SCORE_TURN_WAIT_MS)
        {
            self.waiting = Some((peer.to_string(), model.to_string(), now));
        }
    }
}

/// A queued stream open older than this is dropped: its consumer stopped waiting for the open ack
/// (its call timeout, 30 s).
const STREAM_OPEN_STALE: Duration = Duration::from_secs(30);

/// Longest a stream's open or poll is held waiting for something new (long-poll), whatever its
/// consumer asks: well inside the consumer's call timeout (30 s) and the network's (120 s).
const MAX_STREAM_HOLD_MS: u32 = 15_000;
/// Polls held at once, provider-wide. Past it a poll is answered at once, as an older provider
/// answers, and its consumer paces itself.
const MAX_HELD_POLLS: usize = 4096;
/// Polls held at once for one consumer. Each held poll keeps one of the connection's request
/// substreams open (the network allows [`openhydra_network::proxy::MAX_CONCURRENT_STREAMS`] per
/// connection, both directions), so a consumer with many streams open keeps most of them free for
/// opens, closes and receipts; past it a poll is answered at once and paced by its consumer.
const MAX_HELD_POLLS_PER_PEER: usize = 64;
/// How often held polls whose stream is gone are looked for (one due sooner wakes the sweep then).
const HELD_SWEEP_EVERY: Duration = Duration::from_millis(100);
/// How long a held poll woken by a frame waits for more before it is answered (#3): a reply that
/// ends at once (a 1-token answer, a stream's last token) then goes back with its `Done` in the
/// same answer instead of costing another poll. Far below a network round trip.
const HOLD_COALESCE: Duration = Duration::from_millis(10);
/// An open waits for its first frames no later than this after it arrived, counting its time in
/// the serve queue: so its reply reaches the consumer inside its call timeout (30 s), with room
/// for the network trip back.
const OPEN_ANSWER_BY: Duration = Duration::from_secs(25);

/// How long a stream's open may be held, given how long it waited in the serve queue: what it
/// asked for, cut so the reply leaves by [`OPEN_ANSWER_BY`] (0: answered at once).
fn open_hold_ms(asked_ms: u32, queued_for: Duration) -> u32 {
    let left = OPEN_ANSWER_BY.saturating_sub(queued_for).as_millis();
    asked_ms.min(u32::try_from(left).unwrap_or(u32::MAX))
}

/// A stream's open or poll the provider is holding until the stream has something new (long-poll),
/// answered through the network by its request id. Holding costs no worker: the frame that wakes it
/// answers it from the generating thread, and a sweep answers it when its hold runs out.
/// Timed on the monotonic clock, so a change of the system clock can't stretch or cut a hold.
#[derive(Debug)]
struct HeldPoll {
    request_id: String,
    /// Its authenticated sender (the stream's consumer: only its polls are held).
    peer: String,
    offset: u32,
    since: std::time::Instant,
    until: std::time::Instant,
    /// A frame has arrived for it: it is answered at `until`, cut to [`HOLD_COALESCE`] after that
    /// frame, or at once by the stream's last frame.
    woken: bool,
    /// The provider holds it for a push stream (#4), not for a poll: it is answered at once by a
    /// frame, isn't limited by the held-poll caps (its stream is, by the push stream caps), and
    /// prunes nothing (what it returns may not arrive).
    push: bool,
}

impl HeldPoll {
    /// How long it has been held by `now`, in ms (what the held reply tells the consumer).
    fn held_ms(&self, now: std::time::Instant) -> u32 {
        u32::try_from(now.saturating_duration_since(self.since).as_millis()).unwrap_or(u32::MAX)
    }
}

/// What holding a poll came to.
#[derive(Debug)]
enum Park {
    Parked,
    /// Held; it replaced this older poll of the same stream, which is to be answered now.
    Replaced(HeldPoll),
    /// Not held: the provider, or this consumer, has as many polls held as it may. Answer it now.
    Full(HeldPoll),
}

/// Held polls by stream nonce: one per stream (a newer poll replaces an older one, which its
/// consumer has given up on), at most [`MAX_HELD_POLLS`] in all and [`MAX_HELD_POLLS_PER_PEER`]
/// per consumer.
#[derive(Debug, Default)]
struct HeldPolls {
    by_nonce: HashMap<[u8; 16], HeldPoll>,
    per_peer: HashMap<String, usize>,
}

impl HeldPolls {
    fn park(&mut self, nonce: [u8; 16], poll: HeldPoll) -> Park {
        let replacing = self.by_nonce.get(&nonce).is_some_and(|old| old.peer == poll.peer);
        if !replacing && !poll.push {
            let full = self.by_nonce.len() >= MAX_HELD_POLLS
                || self.per_peer.get(&poll.peer).copied().unwrap_or(0) >= MAX_HELD_POLLS_PER_PEER;
            if full {
                return Park::Full(poll);
            }
        }
        *self.per_peer.entry(poll.peer.clone()).or_default() += 1;
        match self.by_nonce.insert(nonce, poll) {
            Some(old) => {
                self.forget_peer(&old.peer);
                Park::Replaced(old)
            }
            None => Park::Parked,
        }
    }

    fn forget_peer(&mut self, peer: &str) {
        if let Some(n) = self.per_peer.get_mut(peer) {
            *n -= 1;
            if *n == 0 {
                self.per_peer.remove(peer);
            }
        }
    }

    fn take(&mut self, nonce: &[u8; 16]) -> Option<HeldPoll> {
        let poll = self.by_nonce.remove(nonce)?;
        self.forget_peer(&poll.peer);
        Some(poll)
    }

    /// The polls whose hold has run out by `now`, or whose stream `exists` no longer, taken out.
    fn take_due(&mut self, now: std::time::Instant, exists: impl Fn(&[u8; 16]) -> bool) -> Vec<([u8; 16], HeldPoll)> {
        let due: Vec<[u8; 16]> =
            self.by_nonce.iter().filter(|(n, p)| p.until <= now || !exists(n)).map(|(n, _)| *n).collect();
        due.into_iter().filter_map(|n| self.take(&n).map(|p| (n, p))).collect()
    }

    fn is_empty(&self) -> bool {
        self.by_nonce.is_empty()
    }

    /// When the soonest held poll is due.
    fn next_due(&self) -> Option<std::time::Instant> {
        self.by_nonce.values().map(|p| p.until).min()
    }

    /// Whether `nonce`'s held poll is held for a push stream.
    fn is_push(&self, nonce: &[u8; 16]) -> bool {
        self.by_nonce.get(nonce).is_some_and(|p| p.push)
    }

    /// A frame arrived for `nonce`'s held poll: answer it [`HOLD_COALESCE`] from `now` at the latest,
    /// so frames that follow at once (its `Done`) go in the same answer. `true` only the first time,
    /// when its due time moved (the sweep is then told; later frames change nothing it waits for).
    fn wake(&mut self, nonce: &[u8; 16], now: std::time::Instant) -> bool {
        match self.by_nonce.get_mut(nonce) {
            Some(p) if !p.woken => {
                p.woken = true;
                p.until = p.until.min(now + HOLD_COALESCE);
                true
            }
            _ => false,
        }
    }
}

/// Serve nonces admitted recently, oldest first (see `Provider::seen_nonces`).
#[derive(Default)]
struct SeenNonces {
    at: HashMap<[u8; 16], u64>,
    order: std::collections::VecDeque<([u8; 16], u64)>,
}

impl SeenNonces {
    /// Whether `nonce` was admitted within [`NONCE_MEMORY_MS`] of `now`.
    fn seen(&self, nonce: &[u8; 16], now: u64) -> bool {
        self.at.get(nonce).is_some_and(|at| now.saturating_sub(*at) <= NONCE_MEMORY_MS)
    }

    /// Remember `nonce` as admitted at `now`, within [`MAX_SEEN_NONCES`] (expired ones go first,
    /// then the oldest).
    fn remember(&mut self, nonce: [u8; 16], now: u64) {
        while let Some(&(n, at)) = self.order.front() {
            let stale = self.at.get(&n) != Some(&at);
            let room = self.at.len() < MAX_SEEN_NONCES && self.order.len() < 2 * MAX_SEEN_NONCES;
            if !stale && now.saturating_sub(at) <= NONCE_MEMORY_MS && room {
                break;
            }
            self.order.pop_front();
            if !stale {
                self.at.remove(&n);
            }
        }
        self.at.insert(nonce, now);
        self.order.push_back((nonce, now));
    }
}

/// M6/F2 (delivery hardening): how many announce passes a per-model `MODEL_WITHDRAWN` tombstone is
/// re-published for. A single gossip publish is best-effort — a consumer that was momentarily
/// un-meshed (or hadn't joined yet) when a model was un-shared would otherwise keep the stale entry
/// until the ~300s TTL. Re-issuing on the next few passes (each a fresh, freshness-check-passing
/// message) covers a consumer that (re)connects within that window, while a re-share cancels the
/// countdown so a model that comes back is never spuriously withdrawn.
const WITHDRAW_REPUBLISH_PASSES: u8 = 3;

/// Withdrawal hysteresis (Finding 2): how many *consecutive* announce passes a previously-announced
/// model must be **absent from detection** before it is tombstoned. In `auto`/[`MultiAdapter`] mode a
/// transient engine failure is folded into a partial `Ok` list ([`crate::detect::detect_engines`]
/// drops a failed probe silently), so a model can vanish for a single pass and reappear the next —
/// without this grace that blip would publish a spurious `MODEL_WITHDRAWN` and flap consumers. `2`
/// tolerates a single missing pass (the common transient) while still evicting a genuinely-gone model
/// promptly (well inside the ~300s advert TTL). A *policy* withdrawal (model still detected, just no
/// longer announceable) bypasses this entirely and evicts at once — see [`apply_absence_grace`].
///
/// The grace window is `this × reannounce_secs`. At the default (120s → 240s) a single-pass blip is
/// fully absorbed: the advert is refreshed on recovery before its ~300s TTL lapses, so consumers see
/// no eviction at all. If an operator raises `reannounce_secs` past ~150s the grace still suppresses
/// the *spurious tombstone*, but the advert may TTL-lapse passively before the release decision — a
/// safe degradation (eviction via TTL instead of an explicit, faster tombstone), not a correctness
/// issue. Keep the two invariants in mind: `effective ⊇ desired` (a detected+shared model is never
/// tombstoned) and, in production, `desired ⊆ detected` (both derive from the one detected `models`).
const WITHDRAW_ABSENCE_GRACE_PASSES: u8 = 2;

/// A per-nonce append-only log of encoded [`ServeChunk`] frames with a trimmable prefix (P1
/// streaming). See the module note above.
struct StreamBuffer {
    /// Peer-bound: only the consumer that committed the nonce (its `reply_to`) may poll.
    reply_to: String,
    /// Absolute chunk index of `chunks[0]`; advances as the acknowledged prefix is pruned.
    base_offset: u32,
    /// Encoded [`ServeChunk`] frames covering absolute indices `[base_offset, base_offset+len)`.
    chunks: Vec<Vec<u8>>,
    /// A terminal `Done`/`Error` frame has been appended (end of stream). Set atomically with
    /// the terminal append so a poll never sees `done` without the terminal chunk in the log.
    done: bool,
    /// Live (un-pruned) byte size, for the byte backstop.
    bytes: usize,
    /// TTL + last-activity stamp (append or poll refreshes it).
    recorded_ms: u64,
    /// When the consumer last polled (or opened the stream): generation stops once it stops reading
    /// for [`STREAM_ABANDON_MS`].
    last_poll_ms: u64,
    /// The billable count of every frame appended so far ([`crate::serve::StreamTally`]).
    tally: crate::serve::StreamTally,
    /// The absolute chunk index a poll has returned frames up to: what the consumer is owed for.
    fetched_hi: u32,
    /// What the stream's serve commitment is recorded under.
    billing: StreamBilling,
    /// The consumer closed it ([`STREAM_CLOSE`]): generation stops, and no poll returns anything new.
    closed: bool,
    /// Its consumer has polled it at least once.
    polled: bool,
    /// Its consumer takes the reply whole, not streamed (#3): a held poll waits for the last frame
    /// (or its hold's end) instead of answering each frame.
    whole: bool,
}

/// Whether a stream buffer has outlived its use: [`STREAM_TTL_MS`] after its last activity, or,
/// once a poll returned frames (the consumer owes for them), [`COMMITMENT_TTL_MS`] so a consumer
/// can still close it and settle while its commitment is open.
/// A stream still generating, unread, is kept past [`STREAM_ABANDON_MS`], so a consumer that comes
/// back within it (a long prefill, a dropped connection) finds it rather than `NotFound` (review
/// round 5, R5S-6).
fn stream_expired(b: &StreamBuffer, now: u64) -> bool {
    let ttl = if b.fetched_hi > 0 {
        COMMITMENT_TTL_MS.max(STREAM_TTL_MS)
    } else if !b.done {
        STREAM_TTL_MS.max(STREAM_ABANDON_MS + 30_000)
    } else {
        STREAM_TTL_MS
    };
    now.saturating_sub(b.recorded_ms) > ttl
}

/// How long a stream nobody has polled at all keeps generating: an honest consumer polls the moment
/// its open is acknowledged, so this only ends a stream opened and walked away from (R5S-6). Still
/// past the consumer's whole poll-retry window (6 polls of up to 30 s and their backoffs, ~190 s), so
/// lost first polls don't cut an honest stream short (R6-6, R7-7).
const NEVER_POLLED_ABANDON_MS: u64 = 200_000;

/// What a stream's serve commitment is recorded under, taken from its request.
#[derive(Debug, Clone, Default)]
struct StreamBilling {
    model_id: String,
    max_tokens: Option<u32>,
    wallet: Option<[u8; 20]>,
}

/// What a poll returned beyond earlier ones: the stream is now owed `tokens`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Fetched {
    tokens: u64,
    model_id: String,
    wallet: Option<[u8; 20]>,
}

/// How long a stream keeps generating with no poll from its consumer. An honest consumer polls
/// every poll interval while it reads, but rides out a dropped connection for up to about 160 s
/// (its call timeout, retries and stall clock) before giving up, so this stays above that: it only
/// ends a stream its consumer stopped reading (gone, or settled for what it had). A serve stopped
/// this way says so in its `Done` (`stopped`), so a consumer that comes back late isn't shown a
/// cut-off answer as complete (review round 4 H8).
const STREAM_ABANDON_MS: u64 = 180_000;

/// F1: whether a serve request's `reply_to` is allowed, i.e. equals the libp2p-authenticated
/// sender. A legitimate consumer always sets `reply_to = its own peer id`, which is the
/// authenticated `source_peer` on every path; a mismatch means a peer is trying to attribute a
/// stream to someone else (spoofing the fairness-cap bucket / delivery target). The env
/// kill-switch `OPENHYDRA_DISABLE_REPLYTO_BIND=1` reverts to accept-all at runtime (no rebuild)
/// as an ops escape hatch if enforcement ever misfires on a legitimate path.
fn reply_to_authorized(reply_to: &str, source_peer: &str) -> bool {
    if std::env::var("OPENHYDRA_DISABLE_REPLYTO_BIND").as_deref() == Ok("1") {
        return true;
    }
    reply_to_matches(reply_to, source_peer)
}

/// The pure binding rule (no env): a `reply_to` is authentic iff it is the authenticated sender.
/// Split out so the core rule is unit-tested without touching the process-global kill-switch env
/// var (which would race the parallel test runner).
fn reply_to_matches(reply_to: &str, source_peer: &str) -> bool {
    reply_to == source_peer
}

/// M4-base reach-gate decision as pure logic (no `self`, unit-testable). Decides *who* may reach an
/// already-shared model, from its `scope`:
/// - `Global`  → anyone (public marketplace).
/// - `Device`  → this machine only: the request must come from one of `own_peers` (this node, or the
///   co-located consumer that the desktop's gateway dials with) — a self-serve.
/// - `Private` / `Unknown` → self-serve is allowed; otherwise a valid swarm `credential` (for a swarm
///   the `authorizer` owns, bound to `source_peer`) is required, and when the model is bound to some
///   swarms (`allowed_swarms`), the credential's swarm must be one of them. `Unknown` (a newer
///   policy's scope this build can't read) is treated as `Private` so an unrecognised reach never
///   serves the public.
///
/// `Ok(())` ⇒ proceed. `Err((reason, is_swarm_refusal))` ⇒ refuse; `is_swarm_refusal` is true only for
/// a credential-gate failure (so the caller bumps the swarm counter, not for a device-only refusal).
#[allow(clippy::too_many_arguments)]
fn scope_gate(
    scope: crate::share_policy::Scope,
    model_ref: &str,
    source_peer: &str,
    own_peers: &[&str],
    allowed_swarms: Option<&std::collections::BTreeSet<String>>,
    credential: Option<&openhydra_network::membership::MembershipCredential>,
    authorizer: Option<&crate::swarms::SwarmAuthorizer>,
    now_ms: u64,
) -> Result<(), (String, bool)> {
    scope_gate_named(scope, model_ref, source_peer, own_peers, allowed_swarms, credential, authorizer, now_ms, false)
}

/// [`scope_gate`], for a name that isn't one of this provider's detected models (`alias`): it could
/// be another name for any of them, unbound Private ones included, so it reaches only through a swarm
/// this node owns (review 2 Dec: through a swarm served by a Provide credential, an alias reached an
/// unbound Private model).
#[allow(clippy::too_many_arguments)]
fn scope_gate_named(
    scope: crate::share_policy::Scope,
    model_ref: &str,
    source_peer: &str,
    own_peers: &[&str],
    allowed_swarms: Option<&std::collections::BTreeSet<String>>,
    credential: Option<&openhydra_network::membership::MembershipCredential>,
    authorizer: Option<&crate::swarms::SwarmAuthorizer>,
    now_ms: u64,
    alias: bool,
) -> Result<(), (String, bool)> {
    use crate::share_policy::Scope;
    let own = own_peers.contains(&source_peer);
    match scope {
        Scope::Global => Ok(()),
        Scope::Device => {
            if own {
                Ok(())
            } else {
                Err((
                    format!("model '{model_ref}' is device-only (not shared beyond this machine)"),
                    false,
                ))
            }
        }
        Scope::Private | Scope::Unknown => {
            if own {
                return Ok(()); // self-serve of one's own private model needs no credential
            }
            let Some(auth) = authorizer else {
                return Err((
                    format!("model '{model_ref}' is private and this provider has no swarm configured"),
                    false,
                ));
            };
            let served = auth.authorize(credential, source_peer, now_ms).map_err(|e| (e.to_string(), true))?;
            match allowed_swarms {
                Some(allowed) if !allowed.contains(&served.swarm_public_key.to_ascii_lowercase()) => Err((
                    format!("model '{model_ref}' is not shared with your swarm"),
                    true,
                )),
                // Unbound: open to the swarms this node owns, as before; a swarm it serves only
                // through a Provide credential reaches only what is bound to it (2 Dec 2026).
                None if !served.owned => Err((format!("model '{model_ref}' is not shared with your swarm"), true)),
                _ if alias && !served.owned => Err((format!("model '{model_ref}' is not shared with your swarm"), true)),
                _ => Ok(()),
            }
        }
    }
}

/// Credentials v2 (task 1.4): a schema-3 credential's claims, after the swarm gate let it in.
/// - `models`: the model asked for must be one it names (by any of `names`); an item
///   `id@sha256:<hex>` also needs the weights digest to match. A name the gate doesn't recognise
///   (`known` false: could be an alias for anything) passes only a credential without the claim.
/// - `teams`: a model limited to teams needs a credential naming one of them; an unrecognised name
///   is refused when any model is limited (`any_teams`).
/// Refusal reasons name the rule, never the claims' values.
fn claims_gate(
    credential: Option<&openhydra_network::membership::MembershipCredential>,
    known: bool,
    names: &[String],
    digest: &str,
    teams: Option<&std::collections::BTreeSet<String>>,
    any_teams: bool,
) -> Result<(), &'static str> {
    let Some(cred) = credential else { return Ok(()) };
    if !cred.models.is_empty() {
        if !known {
            return Err("is not covered by your credential's models");
        }
        let covered = cred.models.iter().any(|item| {
            let (id, want) = match item.split_once("@sha256:") {
                Some((id, d)) => (id, Some(d)),
                None => (item.as_str(), None),
            };
            names.iter().any(|n| n == id) && want.is_none_or(|d| !digest.is_empty() && d.eq_ignore_ascii_case(digest.trim_start_matches("sha256:")))
        });
        if !covered {
            return Err("is not covered by your credential's models");
        }
    }
    match teams {
        Some(t) if !cred.teams.iter().any(|c| t.contains(c)) => return Err("is shared with other teams"),
        None if !known && any_teams => return Err("is shared with other teams"),
        _ => {}
    }
    Ok(())
}

/// A serve's engine speed (decode tokens a second) for the per-model average, or 0 (not averaged)
/// when the sample is too small to mean anything: under 2 tokens or 1 ms reads as millions of tokens
/// a second, as the gateway's telemetry already treats it.
fn sample_tps(e: &crate::adapter::EngineMetrics) -> f64 {
    if e.eval_count >= 2 && e.eval_duration_ns >= 1_000_000 {
        e.eval_count as f64 / (e.eval_duration_ns as f64 / 1e9)
    } else {
        0.0
    }
}

/// [`Provider::stream_wanted`] over the stream table alone, so a watcher thread can ask it without
/// sharing the whole provider: its consumer still polls (within [`STREAM_ABANDON_MS`]) and it is open.
fn stream_wanted_in(streams: &Mutex<HashMap<[u8; 16], StreamBuffer>>, nonce: &[u8; 16]) -> bool {
    let now = now_unix_ms();
    streams.lock().unwrap_or_else(|e| e.into_inner()).get(nonce).is_some_and(|b| {
        let limit = if b.polled { STREAM_ABANDON_MS } else { NEVER_POLLED_ABANDON_MS };
        !b.closed && now.saturating_sub(b.last_poll_ms) <= limit
    })
}

/// F5: run a generation, catching a panic in the adapter/engine and turning it into a terminal
/// `Error` chunk so a bug can't strand the consumer. Used by **both** serve transports:
/// - streaming (`SERVE_STREAM`) — the appended terminal flips the stream buffer's `done`, so it
///   never lingers `done=false` (which would stall the consumer for the full ~120s stall deadline);
/// - buffered (`SERVE_REQUEST`) — the terminal is pushed into the response frames and stored under
///   the nonce, so a panic yields an immediate framed error instead of an unsent reply that leaves
///   the nonce stuck `Generating` until the consumer's serve timeout + reconnect-fetch deadline.
///
/// On a normal `Ok`/`Err` outcome the underlying [`handle_serve_request_parsed`] already emits the
/// terminal `Done`/`Error`, so those paths are byte-for-byte unchanged; only the panic branch is
/// new. Free fn (no `Self`) so it is unit-testable with a panicking stub adapter. `AssertUnwindSafe`
/// is sound here — the injected `on_chunk` sink (a `Mutex`-guarded append for the stream path, a
/// local `Vec::push` for the buffered path) holds nothing locked across calls, so a panic between
/// chunks leaves no poisoned state the terminal append can't recover.
fn generate_guarded(
    req: ServeRequest,
    adapter: &dyn EngineAdapter,
    on_chunk: &mut dyn FnMut(&[u8]),
    keep_going: &mut dyn FnMut(u64) -> bool,
    still_wanted: Option<&(dyn Fn() -> bool + Sync)>,
    load_now: Option<&dyn Fn() -> crate::serve::ProviderLoad>,
) -> ServeSummary {
    // The terminal `Done` carries this provider's load, read as the serve ends. Other frames pass
    // through untouched (and undecoded).
    let mut stamped = |chunk: &[u8]| match load_now {
        Some(load_now) if crate::serve::is_done_frame(chunk) => on_chunk(&stamp_load(chunk, load_now())),
        _ => on_chunk(chunk),
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::serve::handle_serve_request_watched(req, adapter, &mut stamped, keep_going, still_wanted)
    })) {
        Ok(summary) => summary,
        Err(_) => {
            on_chunk(&ServeChunk::Error("provider generation failed".into()).encode());
            ServeSummary { ok: false, ..Default::default() } // tokens 0 → no commitment recorded
        }
    }
}

/// `chunk` with `load` written into it when it is the terminal `Done` frame; any other frame unchanged.
fn stamp_load(chunk: &[u8], load: crate::serve::ProviderLoad) -> Vec<u8> {
    match ServeChunk::decode(chunk) {
        Ok(ServeChunk::Done { tokens, mut metrics }) => {
            metrics.load = Some(load);
            ServeChunk::Done { tokens, metrics }.encode()
        }
        _ => chunk.to_vec(),
    }
}

/// A provider's load as its advert carries it ([`Provider::advert_load`]).
#[derive(Debug, Clone, Copy, PartialEq)]
struct AdvertLoad {
    /// Serves running and queued, as a share of its serve slots (0–100).
    load_pct: f64,
    /// Serves waiting for a worker.
    queue_depth: u32,
    /// Recent decode speed, tokens a second (0 until one is measured).
    throughput_tok_s: f64,
}

impl AdvertLoad {
    fn apply(self, record: &mut PeerRecord) {
        record.load_pct = self.load_pct;
        record.queue_depth = self.queue_depth;
        record.throughput_tok_s = self.throughput_tok_s;
    }
}

/// Counts a serve request as waiting for a serve worker for as long as it lives: made when the
/// request is queued, moved into its job, and dropped when the job starts (or with the job, when
/// the queue is full and it is shed).
struct QueuedServe(Arc<std::sync::atomic::AtomicU32>);

impl QueuedServe {
    fn start(count: &Arc<std::sync::atomic::AtomicU32>) -> Self {
        count.fetch_add(1, Ordering::SeqCst);
        QueuedServe(Arc::clone(count))
    }
}

impl Drop for QueuedServe {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Counts a serve as running on this provider for as long as it lives.
struct ServeSlot<'a>(&'a std::sync::atomic::AtomicU32);

impl<'a> ServeSlot<'a> {
    fn start(count: &'a std::sync::atomic::AtomicU32) -> Self {
        count.fetch_add(1, Ordering::SeqCst);
        ServeSlot(count)
    }
}

impl Drop for ServeSlot<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Admit a new stream under `nonce`: prune expired buffers, enforce the per-peer fairness cap
/// (evicting only *this* peer's oldest — and since `reply_to` is bound to the authenticated
/// sender at `SERVE_STREAM` time (F1), that "peer" is the real sender, so one peer genuinely
/// cannot evict another's active stream), enforce the global byte/count backstops, then insert
/// an empty `done=false` buffer. Free fn (no `Self`) so the buffer mechanics are unit-testable
/// without a live `Provider`.
#[cfg(test)]
fn stream_begin_in(
    map: &mut HashMap<[u8; 16], StreamBuffer>,
    nonce: [u8; 16],
    reply_to: &str,
    now: u64,
) -> bool {
    stream_begin_billed_in(map, nonce, reply_to, now, StreamBilling::default())
}

/// [`stream_begin_in`] for a serve whose commitment is recorded under `billing`.
/// A stream (of `peer`'s, or anyone's) that may make room for a new one, the best first: one that is
/// over (closed, or done and read to its end: its frames have all been fetched, and what they owe
/// is in its commitment, not its buffer), longest unpolled first; then one nobody has polled for
/// [`STREAM_IDLE_EVICT_MS`]. `None`: every stream is still being read.
fn evictable_stream(map: &HashMap<[u8; 16], StreamBuffer>, now: u64, peer: Option<&str>) -> Option<[u8; 16]> {
    let theirs = |b: &&StreamBuffer| peer.map_or(true, |p| b.reply_to == p);
    let over = |b: &StreamBuffer| b.closed || (b.done && b.fetched_hi as usize >= b.base_offset as usize + b.chunks.len());
    map.iter()
        .filter(|(_, b)| theirs(b) && over(b))
        .min_by_key(|(_, b)| b.last_poll_ms)
        .or_else(|| {
            map.iter()
                .filter(|(_, b)| theirs(b) && now.saturating_sub(b.last_poll_ms) >= STREAM_IDLE_EVICT_MS)
                .min_by_key(|(_, b)| b.last_poll_ms)
        })
        .map(|(k, _)| *k)
}

/// `false`: not admitted, the peer already holds [`MAX_STREAMS_PER_PEER`] streams (or the provider
/// [`MAX_STREAM_ENTRIES`]) that are all still being read.
fn stream_begin_billed_in(
    map: &mut HashMap<[u8; 16], StreamBuffer>,
    nonce: [u8; 16],
    reply_to: &str,
    now: u64,
    billing: StreamBilling,
) -> bool {
    map.retain(|_, b| !stream_expired(b, now));
    // Per-peer fairness: while this peer already holds the cap, make room from its own streams that
    // are over (read to the end, or closed: #32 review, a finished stream held its place for 30 s),
    // else ones nobody is reading any more; else refuse this one (#32). Only ever touches
    // `reply_to`'s streams, so it cannot evict another peer's.
    loop {
        let mine = map.values().filter(|b| b.reply_to == reply_to).count();
        if mine < MAX_STREAMS_PER_PEER {
            break;
        }
        match evictable_stream(map, now, Some(reply_to)) {
            Some(k) => {
                map.remove(&k);
            }
            None => return false,
        }
    }
    // Global backstops, the same way across every peer: within the count + byte caps by evicting
    // streams that are over, then ones nobody reads any more; never one still being read (it was
    // the oldest unread one before, which included streams in their prefill).
    loop {
        let total: usize = map.values().map(|b| b.bytes).sum();
        if map.len() < MAX_STREAM_ENTRIES && total <= MAX_STREAM_BYTES {
            break;
        }
        match evictable_stream(map, now, None) {
            Some(k) => {
                map.remove(&k);
            }
            None => return false,
        }
    }
    map.insert(
        nonce,
        StreamBuffer {
            reply_to: reply_to.to_string(),
            base_offset: 0,
            chunks: Vec::new(),
            done: false,
            bytes: 0,
            recorded_ms: now,
            last_poll_ms: now,
            tally: Default::default(),
            fetched_hi: 0,
            billing,
            closed: false,
            polled: false,
            whole: false,
        },
    );
    true
}

/// Append one encoded frame to the stream under `nonce` (no-op if the buffer was already reaped).
/// A terminal (`Done`/`Error`) frame sets `done` **in the same lock op** as the append, so a
/// concurrent poll can never observe `done=true` without the terminal chunk being fetchable.
fn stream_append_in(
    map: &mut HashMap<[u8; 16], StreamBuffer>,
    nonce: &[u8; 16],
    encoded: &[u8],
    now: u64,
) {
    if let Some(buf) = map.get_mut(nonce) {
        buf.bytes += encoded.len();
        buf.tally.push_encoded(encoded);
        buf.chunks.push(encoded.to_vec());
        buf.recorded_ms = now;
        if ServeChunk::frame_is_terminal(encoded) {
            buf.done = true;
        }
    }
}

/// A [`FETCH_CHUNKS`] payload: `nonce(16) ‖ offset(4 BE)`, and from a consumer that asks for the
/// poll to be held, `‖ hold_ms(4 BE)`. `None` for any other length.
fn parse_fetch_chunks(payload: &[u8]) -> Option<([u8; 16], u32, Option<u32>)> {
    if !matches!(payload.len(), 20 | 24) {
        return None;
    }
    let nonce: [u8; 16] = payload[0..16].try_into().ok()?;
    let offset = u32::from_be_bytes(payload[16..20].try_into().ok()?);
    let hold = payload.get(20..24).and_then(|b| b.try_into().ok()).map(u32::from_be_bytes);
    Some((nonce, offset, hold))
}

/// Serve a `FETCH_CHUNKS` poll from the buffer: peer-bind, return the incremental slice
/// `[offset..]`, prune the acknowledged prefix `[base_offset..offset)`, and report `done`. Pure
/// (operates on `&mut map`) so it is unit-testable without a live `Provider`; TTL pruning + the
/// per-peer rate-limit stay in the [`Provider::handle_fetch_chunks`] wrapper.
#[cfg(test)]
fn fetch_chunks_from(
    map: &mut HashMap<[u8; 16], StreamBuffer>,
    nonce: &[u8; 16],
    source_peer: &str,
    offset: u32,
    now: u64,
) -> FetchChunksResponse {
    fetch_chunks_billed(map, nonce, source_peer, offset, now).0
}

/// [`fetch_chunks_from`], also saying what the stream is owed when this poll returned frames no
/// earlier one did: every frame up to the end of the log, which the consumer now has (the
/// commitment is recorded from it, see [`crate::serve::StreamTally`]).
fn fetch_chunks_billed(
    map: &mut HashMap<[u8; 16], StreamBuffer>,
    nonce: &[u8; 16],
    source_peer: &str,
    offset: u32,
    now: u64,
) -> (FetchChunksResponse, Option<Fetched>) {
    fetch_chunks_at(map, nonce, source_peer, offset, now, true)
}

/// [`fetch_chunks_billed`], pruning what comes before `offset` only when `prune`: a push stream's
/// reads (#4) don't, since the consumer may not get what they return (it acknowledges what it got
/// with [`STREAM_ACK`]).
fn fetch_chunks_at(
    map: &mut HashMap<[u8; 16], StreamBuffer>,
    nonce: &[u8; 16],
    source_peer: &str,
    offset: u32,
    now: u64,
    prune: bool,
) -> (FetchChunksResponse, Option<Fetched>) {
    let buf = match map.get_mut(nonce) {
        None => return (FetchChunksResponse::NotFound, None),
        // Ownership binding: a poll from anyone but the committing consumer is refused.
        Some(b) if b.reply_to != source_peer => return (FetchChunksResponse::Forbidden, None),
        Some(b) => b,
    };
    // A closed stream returns nothing past what polls already returned (review S8).
    let have_hi = if buf.closed { buf.fetched_hi.max(buf.base_offset) } else { buf.base_offset + buf.chunks.len() as u32 };
    // Clamp the request into the live window: a stale/duplicate poll below base (already pruned)
    // resumes at base; a poll past the end yields an empty slice.
    let start_abs = offset.clamp(buf.base_offset, have_hi);
    let li = (start_abs - buf.base_offset) as usize;
    let hi = (have_hi - buf.base_offset) as usize;
    // Copy the slice to return BEFORE pruning (frame_response copies, so the drain below is safe).
    let framed = frame_response(&buf.chunks[li..hi]);
    let done = buf.done || buf.closed;
    // Prune-on-ack: the poll for `offset` proves `[0..offset)` was received, so drop
    // `[base_offset..start_abs)`. We keep `[start_abs..]` (the data just returned) so a transport
    // drop before the consumer processes it re-polls the same offset and gets it again.
    if li > 0 && prune {
        buf.chunks.drain(0..li);
        buf.base_offset = start_abs;
        buf.bytes = buf.chunks.iter().map(|c| c.len()).sum();
    }
    buf.recorded_ms = now;
    buf.last_poll_ms = now;
    buf.polled = true;
    let fetched = (have_hi > buf.fetched_hi).then(|| {
        buf.fetched_hi = have_hi;
        Fetched {
            tokens: buf.tally.billable(buf.billing.max_tokens),
            model_id: buf.billing.model_id.clone(),
            wallet: buf.billing.wallet,
        }
    });
    (FetchChunksResponse::Chunks { framed, next_offset: have_hi, done }, fetched)
}

/// A push stream's consumer acknowledged the frames before `offset` of the stream under `nonce`
/// ([`STREAM_ACK`]): they are dropped (at most up to what was returned to it). Nothing is returned
/// or counted. Only one that drops something counts as reading: what it drops was returned, and
/// so is owed (review 18 Nov: an empty acknowledgement kept an unread stream generating, unbilled).
/// `false`: nothing dropped.
fn ack_stream_in(map: &mut HashMap<[u8; 16], StreamBuffer>, nonce: &[u8; 16], source_peer: &str, offset: u32, now: u64) -> bool {
    let Some(buf) = map.get_mut(nonce).filter(|b| b.reply_to == source_peer) else {
        return false;
    };
    let upto = offset.min(buf.fetched_hi).clamp(buf.base_offset, buf.base_offset + buf.chunks.len() as u32);
    let li = (upto - buf.base_offset) as usize;
    if li == 0 {
        return false;
    }
    buf.chunks.drain(0..li);
    buf.base_offset = upto;
    buf.bytes = buf.chunks.iter().map(|c| c.len()).sum();
    buf.recorded_ms = now;
    buf.last_poll_ms = now;
    buf.polled = true;
    true
}

/// Close the stream under `nonce` for its consumer `source_peer` ([`STREAM_CLOSE`]): the frames
/// from `offset` up to what polls already returned, nothing newer, and the stream marked closed
/// (generation stops). Pure, like [`fetch_chunks_billed`]. What it returns was already counted, so
/// the commitment doesn't change.
fn close_stream_in(
    map: &mut HashMap<[u8; 16], StreamBuffer>,
    nonce: &[u8; 16],
    source_peer: &str,
    offset: u32,
    now: u64,
) -> FetchChunksResponse {
    match map.get_mut(nonce) {
        None => return FetchChunksResponse::NotFound,
        Some(b) if b.reply_to != source_peer => return FetchChunksResponse::Forbidden,
        Some(b) => {
            b.closed = true;
            b.recorded_ms = now;
        }
    }
    fetch_chunks_billed(map, nonce, source_peer, offset, now).0
}

/// An engine joined to the swarm: advertises its models and serves inbound requests.
pub struct Provider<A: EngineAdapter> {
    adapter: A,
    net: NetworkHandle,
    host: String,
    port: u16,
    /// Ledger for accepted co-signed receipts. `None` → receipts are co-signed and returned
    /// but not persisted (the swarm still works; this node just keeps no local record).
    store: Option<Store>,
    /// M2.3 give/take credit, keyed by **consumer libp2p PeerId** — the same id a consumer
    /// announces as its `reply_to`, derived at receipt time from the consumer's ed25519
    /// pubkey. Rehydrated from `store` when one is attached, flushed on each accrual.
    credit: Mutex<HashMap<String, CreditAccount>>,
    /// Count of worker threads currently sleeping in an M2.3 throttle delay. Read to reserve
    /// at least one non-throttling worker (see [`maybe_throttle`](Self::maybe_throttle)), so a
    /// flood of leechers can never put every worker to sleep at once.
    throttling: AtomicUsize,
    /// Acceptable-use policy floor: an inbound serve request the operator's policy refuses is
    /// answered with an `Error` frame instead of being run through the engine. Default
    /// permissive (allow everything) until limits are configured.
    aup: AupPolicy,
    /// P0 introspection: shared transfer counters read by the `--status-bind` server.
    /// `None` → no counting (status endpoint not enabled).
    stats: Option<Arc<TransferStats>>,
    /// B-S1/B-S7: receipt-nonce → what we served under it, so a settlement receipt is checked
    /// against real work (tokens ≤ served, model match, single-use, fresh). Bounded + pruned.
    serve_commitments: Mutex<HashMap<[u8; 16], ServeCommitment>>,
    /// Review F2 — provider-side crypto-rail voucher validation: the last co-signed
    /// `cumulative_amount` per `(consumer, model)`, so a new receipt's cumulative is checked
    /// monotonic (and, when a peg is configured, above the token floor) BEFORE we counter-sign it.
    /// Keyed by `reputation_key(hex(consumer_pubkey), model_id)`; persisted like the credit map.
    settled_cumulative: Mutex<HashMap<String, u64>>,
    /// The co-signed receipt that set each `settled_cumulative` entry (same key): sent back to a
    /// consumer whose cumulative is behind it ([`BindRejection::Behind`]). Persisted with it.
    settled_receipts: Mutex<HashMap<String, openhydra_protocol::receipts::CoSignedReceipt>>,
    /// Per consumer (libp2p id): when its serves went unpaid (commitments that expired unsettled),
    /// for the credit window. Only kept by a provider that charges.
    payment_defaults: Mutex<HashMap<String, Vec<u64>>>,
    /// Held across a receipt's validate → co-sign → record, so two receipts for one pair can't both
    /// validate against the same high-water and both be co-signed (each is cheap: a verify + a sign).
    receipt_lock: Mutex<()>,
    /// Replies to receipts co-signed within [`COMMITMENT_TTL_MS`], by sender and request: a consumer
    /// whose reply was lost sends the identical receipt again, and gets the same co-signature back
    /// (its serve commitment is spent by then; refusing would leave a paid serve looking unpaid).
    recent_cosigns: Mutex<HashMap<[u8; 32], (Vec<u8>, u64)>>,
    /// `(peer, model)` → when that peer last passed the swarm gate for a private model, and the
    /// credential it passed with: it may attest the model while still entitled to it (an attestation
    /// challenge carries no credential).
    private_members: Mutex<HashMap<(String, String), (u64, Option<openhydra_network::membership::MembershipCredential>)>>,
    /// Paid serves generating now, per consumer: each one's token reservation (credit window).
    paid_generating: Arc<Mutex<HashMap<String, Vec<Running>>>>,
    /// The next [`PaymentReservation::id`].
    next_reservation: std::sync::atomic::AtomicU64,
    /// This machine's own gateway, when it runs under another identity (the desktop's): exempt from
    /// the payment gate, like our own peer id (it never settles with us).
    self_consumer: Option<String>,
    /// Serves running right now, and how many run at once, for the load each serve reports.
    running: std::sync::atomic::AtomicU32,
    serve_slots: std::sync::atomic::AtomicU32,
    /// Serve requests waiting for a serve worker (queued behind the running ones).
    queued_serves: Arc<std::sync::atomic::AtomicU32>,
    /// Recent decode speed across serves, tokens a second (a moving average; 0 until one is seen).
    recent_tok_s: std::sync::atomic::AtomicU32,
    /// The on-chain claim kept with each `settled_receipts` entry (same key), on a settlement chain.
    settled_claims: Mutex<HashMap<String, KeptClaim>>,
    /// The on-chain deployment paying receipts settle on: a paying receipt is co-signed only with a
    /// valid claim for it (see `with_settlement_chain`).
    settlement_chain: Option<openhydra_protocol::settlement::ChainDomain>,
    /// The provider's configured settlement peg (USDC micro-units per credit unit), for the F2 floor
    /// check. `None` = not opted into the crypto rail → monotonic-only validation.
    settlement_peg: Option<u64>,
    /// E-S8: global token-bucket cap on inbound receipt settlements — sheds a receipt flood
    /// *before* the Ed25519 verify+sign, so receipt crypto can't monopolize the worker pool.
    receipt_rl: Arc<RateLimiter>,
    /// Reconnect-and-fetch: nonce → buffered serve result, so a consumer whose connection
    /// dropped during a long generation can fetch the completed work on a fresh circuit
    /// instead of losing it. Bound to the serve's `reply_to`, TTL-pruned + byte/count-capped.
    results: Mutex<HashMap<[u8; 16], BufferedResult>>,
    /// E-S8: per-peer rate cap on fetch requests (mirrors `receipt_rl`; a separate bucket so a
    /// fetch flood can't shed receipts and vice-versa). Shared by `FETCH_RESULT` + `FETCH_CHUNKS`.
    fetch_rl: Arc<RateLimiter>,
    /// Device attestation (ATTESTED_ENGINE_TIER_PLAN_v1 Phase 0): answers `ATTEST_CHALLENGE` when the
    /// operator opted in (`provide --attest`). `None` → every challenge is refused.
    attestor: Option<Arc<Attestor>>,
    /// Per-peer rate cap on attestation challenges (a separate bucket from receipts/fetches).
    attest_rl: Arc<RateLimiter>,
    /// The cap on attestation challenges across all peers (one bucket).
    attest_global_rl: Arc<RateLimiter>,
    /// The bucket consumers we served draw on once `attest_global_rl` is spent.
    attest_served_rl: Arc<RateLimiter>,
    /// Peers we served recently, and when (see [`SERVED_ATTEST_PRIORITY_MS`]).
    recently_served: Mutex<HashMap<String, u64>>,
    /// Prompt-scoring challenges (Track A2-Logprob): answered only when the operator declared the
    /// engine's scoring API (`provide --prompt-scoring`).
    prompt_scoring: bool,
    /// Caps challenges scored at once, provider-wide (engines OOM on concurrent prompt log-probs).
    score_gate: InflightGate,
    /// Verifiers whose challenge we answered, and when: one answered in the last
    /// [`IN_ROUND_MS`] is mid-round and gets a spare scoring slot.
    scored_recently: Mutex<HashMap<String, u64>>,
    /// Peers with a prompt-scoring challenge being answered now (one at a time each), and per peer
    /// the model it last challenged and when (see [`SCORE_SWITCH_MIN_MS`]).
    scoring_now: Mutex<std::collections::HashSet<String>>,
    score_models: Mutex<HashMap<String, (String, u64)>>,
    /// Whose turn it is on the prompt scorer (round 9 P9-2).
    score_turn: Mutex<ScoreTurn>,
    /// Streams whose commitment a close already refreshed (once each, round 9 B9-5).
    close_refreshed: Mutex<std::collections::HashSet<[u8; 16]>>,
    /// Ready fetches answered per buffered result (round 9 B9-8).
    result_fetches: Mutex<HashMap<[u8; 16], u8>>,
    /// Per-peer rate cap on prompt-scoring challenges (and model-info requests).
    score_rl: Arc<RateLimiter>,
    /// What the engine last reported for each model, keyed by handle — the source of the identity
    /// declared in a model-info reply. Refreshed on every announce pass.
    detected: Mutex<HashMap<String, DetectedModel>>,
    /// Quantisation to declare for models whose engine doesn't report one (`provide --declare-quant`).
    declared_quant: Option<String>,
    /// P1 streaming: nonce → trimmable-log [`StreamBuffer`], populated by `SERVE_STREAM` and
    /// polled/pruned by `FETCH_CHUNKS`. Separate from `results` (0x10/0x11 buffered path) so the
    /// proven reconnect-fetch path is untouched; prune-on-ack keeps per-stream memory bounded to
    /// the un-fetched tail so thousands of concurrent streams don't evict one another.
    streams: Mutex<HashMap<[u8; 16], StreamBuffer>>,
    /// Stream opens and polls held until their stream has something new (long-poll). Locked only
    /// inside `streams` (or alone), never the other way round.
    held_polls: Mutex<HeldPolls>,
    /// Wakes the held-poll sweep when a poll falls due sooner than its next look (#3).
    held_wake: std::sync::Condvar,
    /// The push streams being served (#4), by the request id of their open.
    pushed: Mutex<HashMap<String, PushedStream>>,
    /// Serve nonces admitted recently (nonce → when), so none is served twice: a reused nonce would
    /// rewrite the commitment of the serve that first used it, erasing what that one owes (review
    /// round 4 C2). Kept for [`NONCE_MEMORY_MS`], at most [`MAX_SEEN_NONCES`].
    seen_nonces: Mutex<SeenNonces>,
    /// Nonces of buffered serves still generating: held for the whole serve, however long it runs
    /// (a serve can outlast [`NONCE_MEMORY_MS`]), then remembered from its end (round 8 S8-2).
    serving_nonces: Mutex<std::collections::HashSet<[u8; 16]>>,
    /// Which models this provider shares (announces + serves), keyed on the engine handle
    /// (`DetectedModel::engine_ref`; a consumer's `ServeRequest.model_ref` is resolved to it through
    /// [`Self::public_names`] first).
    /// A [`PolicyWatcher`] so the policy can be **hot-reloaded at runtime** — the user can toggle
    /// sharing in the desktop without restarting the node. Both the announce filter and the serve
    /// gate consult it, so a de-selected model is genuinely off (not merely hidden).
    policy: PolicyWatcher,
    /// Serializes `announce_models` so the poll thread and the filesystem-watcher thread never
    /// interleave two announce passes (which could publish a stale status view or refresh a
    /// just-removed model's DHT record). The poll loop yields via `try_lock` so it never blocks the
    /// serve loop; the watcher/startup path takes it blocking.
    announce_lock: Mutex<()>,
    /// M6: the set of models (public names) we advertised on the *previous* announce pass, so the
    /// next pass can diff it against the current intent and publish a `MODEL_WITHDRAWN` tombstone
    /// for each model that dropped out (un-shared, or gone from the engine). Tracks *intent*
    /// (policy ∩ detected), not network-announce success, so a still-shared-but-momentarily-
    /// unannounceable model is never spuriously withdrawn. Guarded by `announce_lock` in practice
    /// (only touched inside `announce_models_inner`), but a `Mutex` keeps it `Sync` on its own.
    last_announced: Mutex<BTreeSet<String>>,
    /// M6/F2: models with an in-flight `MODEL_WITHDRAWN` re-publish countdown (public name → passes
    /// remaining). A model un-shared this pass is inserted at [`WITHDRAW_REPUBLISH_PASSES`] and its
    /// tombstone is re-issued (with a fresh timestamp) on each subsequent announce pass until the
    /// count hits zero — covering a consumer that missed the first gossip. Re-sharing the model
    /// removes it here so it is never withdrawn while intended. Bounded (drains to empty), guarded
    /// by `announce_lock` in practice like [`last_announced`].
    pending_withdrawals: Mutex<BTreeMap<String, u8>>,
    /// Withdrawal hysteresis (Finding 2): per-model count of consecutive announce passes a
    /// previously-announced model has been **absent from detection**. `auto`/[`MultiAdapter`] mode
    /// swallows one engine's transient failure into a partial `Ok` list (a dead engine's models just
    /// vanish), so a single missing pass must not tombstone. A vanished model is only withdrawn once
    /// this reaches [`WITHDRAW_ABSENCE_GRACE_PASSES`]; a reappearance (or a policy-driven drop, which
    /// is still *detected*) resets/skips it. Bounded, guarded by `announce_lock` in practice.
    absence_streak: Mutex<BTreeMap<String, u8>>,
    /// M4-base: owner-side swarm authorizer, consulted for a `Private`-scope model's serve gate.
    /// `None` → no swarms configured, so a private model is refused for everyone (fail-closed). A
    /// global model never touches it.
    swarm_auth: Option<Arc<crate::swarms::SwarmAuthorizer>>,
    /// M5: highest `issued_at_ms` of a remote-control command already applied, per control member
    /// (keyed by `member_public_key`). A new command must be strictly newer, so the same signed
    /// command can't be re-applied within the replay window (defence-in-depth on top of the Noise
    /// channel + the ±skew bound). Bounded by the number of distinct control members (small).
    remote_cmd_last_applied: Mutex<HashMap<String, u64>>,
    /// The network name of each detected model ([`PublicNames`]), rebuilt on every announce pass.
    /// Requests, challenges and remote commands name models by these; the share policy, the engine
    /// and the Share view's counters use the engine id.
    public_names: Mutex<PublicNames>,
}

/// v5 denomination gate (pure): a crypto-rail receipt's declared settlement asset + reference-price
/// peg must match the provider's own before it co-signs. A non-crypto receipt (`cumulative_amount ==
/// None`) always passes. This is the payoff of binding the asset + peg into the signed receipt
/// (`RECEIPT_FORMAT_V5`): a consumer using a different peg or a different asset is caught before the
/// provider co-signs a claim it can't honour.
///
/// **Fail-CLOSED on `our_peg == None` (review A):** a receipt that carries a `cumulative_amount` is a
/// crypto-rail voucher; only a consumer whose own peg is set stamps one. If THIS provider has no peg
/// configured, it cannot validate the denomination, so it MUST refuse rather than co-sign an
/// unvalidated claim — otherwise a provider that intends to run the crypto rail but boots with the peg
/// env unset/zero (`with_settlement_peg(0)` → `None`) would silently co-sign vouchers at
/// consumer-dictated pegs (and `check_cumulative` skips the floor too). Refusing surfaces the
/// misconfiguration instead of producing a signed artifact the provider can't disclaim.
fn check_settlement_denomination(
    cumulative_amount: Option<u64>,
    settlement_asset: Option<SettlementAsset>,
    peg_micros_per_credit: Option<u64>,
    our_peg: Option<u64>,
) -> Result<(), String> {
    if cumulative_amount.is_none() {
        // A provider that charges co-signs only a receipt that pays.
        return match our_peg {
            Some(_) => Err("this provider charges: the receipt carries no payment (cumulative amount)".to_string()),
            None => Ok(()),
        };
    }
    let Some(our_peg) = our_peg else {
        return Err(
            "crypto-rail receipt (carries a cumulative voucher) but this provider has no settlement \
             peg configured — refusing to co-sign an unvalidated denomination (v5)"
                .to_string(),
        );
    };
    if settlement_asset != Some(SettlementAsset::Usdc) {
        return Err("crypto-rail receipt settlement asset is missing or unsupported (v5)".to_string());
    }
    if peg_micros_per_credit != Some(our_peg) {
        return Err("crypto-rail receipt peg is missing or does not match the provider's configured peg (v5)".to_string());
    }
    Ok(())
}

impl<A: EngineAdapter> Provider<A> {
    pub fn new(adapter: A, net: NetworkHandle) -> Self {
        Self {
            adapter,
            net,
            host: String::new(),
            port: 0,
            store: None,
            credit: Mutex::new(HashMap::new()),
            throttling: AtomicUsize::new(0),
            aup: AupPolicy::permissive(),
            stats: None,
            serve_commitments: Mutex::new(HashMap::new()),
            settled_cumulative: Mutex::new(HashMap::new()),
            settled_receipts: Mutex::new(HashMap::new()),
            receipt_lock: Mutex::new(()),
            recent_cosigns: Mutex::new(HashMap::new()),
            settled_claims: Mutex::new(HashMap::new()),
            settlement_chain: None,
            self_consumer: None,
            running: std::sync::atomic::AtomicU32::new(0),
            serve_slots: std::sync::atomic::AtomicU32::new(1),
            queued_serves: Arc::new(std::sync::atomic::AtomicU32::new(0)),
            recent_tok_s: std::sync::atomic::AtomicU32::new(0),
            paid_generating: Arc::new(Mutex::new(HashMap::new())),
            next_reservation: std::sync::atomic::AtomicU64::new(0),
            private_members: Mutex::new(HashMap::new()),
            payment_defaults: Mutex::new(HashMap::new()),
            settlement_peg: None,
            receipt_rl: Arc::new(RateLimiter::new(RateLimitConfig {
                rps: RECEIPT_RATE_RPS,
                burst: RECEIPT_RATE_BURST,
                max_inflight: 0, // rate-only; concurrency is already bounded by the worker pool
                max_tracked: RECEIPT_RATE_MAX_TRACKED, // per-peer buckets, bounded + idle-evicted
            })),
            results: Mutex::new(HashMap::new()),
            fetch_rl: Arc::new(RateLimiter::new(RateLimitConfig {
                rps: FETCH_RATE_RPS,
                burst: FETCH_RATE_BURST,
                max_inflight: 0,
                max_tracked: FETCH_RATE_MAX_TRACKED,
            })),
            attestor: None,
            attest_rl: Arc::new(RateLimiter::new(RateLimitConfig {
                rps: ATTEST_RATE_RPS,
                burst: ATTEST_RATE_BURST,
                max_inflight: 0,
                max_tracked: ATTEST_RATE_MAX_TRACKED,
            })),
            recently_served: Mutex::new(HashMap::new()),
            attest_global_rl: Arc::new(RateLimiter::new(RateLimitConfig {
                rps: ATTEST_GLOBAL_RPS,
                burst: ATTEST_GLOBAL_BURST,
                max_inflight: 0,
                max_tracked: 1,
            })),
            attest_served_rl: Arc::new(RateLimiter::new(RateLimitConfig {
                rps: ATTEST_SERVED_RPS,
                burst: ATTEST_SERVED_BURST,
                max_inflight: 0,
                max_tracked: 1,
            })),
            prompt_scoring: false,
            score_gate: InflightGate::new(),
            scored_recently: Mutex::new(HashMap::new()),
            scoring_now: Mutex::new(std::collections::HashSet::new()),
            score_models: Mutex::new(HashMap::new()),
            score_turn: Mutex::new(ScoreTurn::default()),
            close_refreshed: Mutex::new(std::collections::HashSet::new()),
            result_fetches: Mutex::new(HashMap::new()),
            score_rl: Arc::new(RateLimiter::new(RateLimitConfig {
                rps: SCORE_RATE_RPS,
                burst: SCORE_RATE_BURST,
                max_inflight: 0,
                max_tracked: ATTEST_RATE_MAX_TRACKED,
            })),
            detected: Mutex::new(HashMap::new()),
            declared_quant: None,
            streams: Mutex::new(HashMap::new()),
            held_polls: Mutex::new(HeldPolls::default()),
            held_wake: std::sync::Condvar::new(),
            pushed: Mutex::new(HashMap::new()),
            seen_nonces: Mutex::new(SeenNonces::default()),
            serving_nonces: Mutex::new(std::collections::HashSet::new()),
            policy: PolicyWatcher::r#static(SharePolicy::share_all()),
            announce_lock: Mutex::new(()),
            last_announced: Mutex::new(BTreeSet::new()),
            pending_withdrawals: Mutex::new(BTreeMap::new()),
            absence_streak: Mutex::new(BTreeMap::new()),
            swarm_auth: None,
            remote_cmd_last_applied: Mutex::new(HashMap::new()),
            public_names: Mutex::new(PublicNames::default()),
        }
    }

    /// M4-base: attach the owner-side swarm authorizer (reads `~/.openhydra/swarms/`). Required for a
    /// `Private`-scope model to be servable — without it every private serve is refused (fail-closed).
    pub fn with_swarm_authorizer(mut self, auth: Arc<crate::swarms::SwarmAuthorizer>) -> Self {
        self.swarm_auth = Some(auth);
        self
    }

    /// Opt in to device attestation: answer `ATTEST_CHALLENGE` with claims signed by `attestor`
    /// (builder form). Only models this node announces publicly are attestable.
    pub fn with_attestor(mut self, attestor: Attestor) -> Self {
        // Its claims name this provider, so a consumer can tell them from a relayed attestation.
        let peer = self.net.libp2p_peer_id().to_string();
        self.attestor = Some(Arc::new(attestor.with_provider_peer(peer)));
        self
    }

    /// Opt in to answering `PROMPT_SCORE_CHALLENGE` (builder form). The adapter must be able to
    /// score (`OpenAiAdapter::with_prompt_scoring`); only publicly-announced models are scorable.
    pub fn with_prompt_scoring(mut self) -> Self {
        self.prompt_scoring = true;
        self
    }

    /// Declare the quantisation of models whose engine doesn't report one (builder form) — e.g. the
    /// checkpoint a vLLM / SGLang server loaded (`bf16`, `fp8`). Engines that report a quant (Ollama,
    /// llama.cpp from the GGUF header) keep their own.
    pub fn with_declared_quant(mut self, quant: Option<String>) -> Self {
        self.declared_quant = quant.filter(|q| !q.trim().is_empty());
        self
    }

    /// The identity this provider declares for `model_ref` in a model-info reply: the engine's own
    /// family / params / quant where it reports them, else parsed from the name, with the quant from
    /// `--declare-quant` or a tag in the name. `None` for a model the engine didn't report.
    fn model_info(&self, model_ref: &str) -> Option<ModelInfo> {
        let m = self.detected.lock().unwrap_or_else(|e| e.into_inner()).get(model_ref).cloned()?;
        let (name_family, name_params, _) = openhydra_protocol::model_id::parse_hf_model_name(&m.engine_ref);
        let or = |a: &str, b: String| if a.trim().is_empty() { b } else { a.to_string() };
        let quant = if m.quant.trim().is_empty() {
            self.declared_quant.clone().or_else(|| quant_hint_from_name(&m.engine_ref)).unwrap_or_default()
        } else {
            m.quant.clone()
        };
        Some(ModelInfo {
            family: or(&m.family, name_family),
            params: or(&m.params, name_params),
            quant,
            weight_digest: m.weight_digest.clone(),
        })
    }

    /// Set the provider's settlement peg (USDC micro-units per credit unit) for the F2 floor check
    /// (builder form). `0`/unset leaves it `None` → monotonic-only cumulative validation.
    /// Settle paying receipts on `chain` (builder form): co-sign one only with the consumer's valid
    /// on-chain claim for that deployment, and serve only consumers settling there.
    pub fn with_settlement_chain(mut self, chain: Option<openhydra_protocol::settlement::ChainDomain>) -> Self {
        self.settlement_chain = chain;
        self
    }

    /// Name this machine's own gateway (builder form), exempt from the payment gate.
    pub fn with_self_consumer(mut self, peer: Option<String>) -> Self {
        self.self_consumer = peer.filter(|p| !p.trim().is_empty());
        self
    }

    pub fn with_settlement_peg(mut self, micros_per_credit: u64) -> Self {
        self.settlement_peg = (micros_per_credit > 0).then_some(micros_per_credit);
        self
    }

    /// M4-base reach gate: enforce the model's `scope` for an inbound serve from `source_peer` (the
    /// libp2p-authenticated sender). Returns `None` to proceed, or `Some(framed error)` to refuse.
    /// Delegates the decision to the pure [`scope_gate`]; here we just supply this node's identity +
    /// live authorizer, frame the refusal, and bump the swarm-refusal counter.
    /// Remember serves that went unpaid (a provider that charges only), for the credit window.
    fn note_defaults(&self, peers: Vec<String>, now: u64) {
        if self.settlement_peg.is_none() || peers.is_empty() {
            return;
        }
        let mut defaults = self.payment_defaults.lock().unwrap_or_else(|e| e.into_inner());
        for peer in peers {
            if defaults.len() >= MAX_DEFAULT_PEERS && !defaults.contains_key(&peer) {
                defaults.retain(|_, at| at.iter().any(|t| now.saturating_sub(*t) <= DEFAULT_WINDOW_MS));
                if defaults.len() >= MAX_DEFAULT_PEERS {
                    let oldest = defaults
                        .iter()
                        .min_by_key(|(_, at)| at.iter().max().copied().unwrap_or(0))
                        .map(|(k, _)| k.clone());
                    if let Some(k) = oldest {
                        defaults.remove(&k);
                    }
                }
            }
            let at = defaults.entry(peer).or_default();
            at.retain(|t| now.saturating_sub(*t) <= DEFAULT_WINDOW_MS);
            at.push(now);
        }
    }

    /// Refuse a serve whose nonce was used before: admitted recently (see `seen_nonces`), or still
    /// backing a commitment, a stream or a buffered result (review round 5, R5S-1). Our own consumer
    /// is exempt (it never settles with us). An admitted serve's nonce is remembered once the payment
    /// gate lets it through ([`Self::remember_nonce`]).
    ///
    /// The check and the reservation are one step under the `seen_nonces` lock (review round 6,
    /// R6-1): two concurrent serves with one nonce can't both pass. A serve the payment gate then
    /// refuses gives its nonce back ([`Self::release_nonce`]), so refused requests can't push real
    /// nonces out of the memory.
    fn nonce_refusal(&self, req: &ServeRequest, source_peer: &str) -> Option<Vec<u8>> {
        if self.is_own_consumer(source_peer) {
            return None;
        }
        let n = &req.nonce;
        let mut seen = self.seen_nonces.lock().unwrap_or_else(|e| e.into_inner());
        let now = now_unix_ms();
        let used = seen.seen(n, now)
            || self.serving_nonces.lock().unwrap_or_else(|e| e.into_inner()).contains(n)
            || self.serve_commitments.lock().unwrap_or_else(|e| e.into_inner()).contains_key(n)
            || self.streams.lock().unwrap_or_else(|e| e.into_inner()).contains_key(n)
            || self.results.lock().unwrap_or_else(|e| e.into_inner()).contains_key(n);
        if !used {
            seen.remember(*n, now);
        }
        used.then(|| {
            frame_response(&[ServeChunk::Error("this request's nonce was already used; send each request with a new one".into()).encode()])
        })
    }

    /// Hold `nonce` while its buffered serve generates (see `serving_nonces`).
    fn hold_nonce(&self, nonce: [u8; 16], source_peer: &str) {
        if !self.is_own_consumer(source_peer) {
            self.serving_nonces.lock().unwrap_or_else(|e| e.into_inner()).insert(nonce);
        }
    }

    /// The buffered serve under `nonce` ended: its nonce is remembered from now (its commitment, if
    /// any, holds it meanwhile too).
    fn end_hold(&self, nonce: [u8; 16], source_peer: &str) {
        if !self.is_own_consumer(source_peer) {
            let mut seen = self.seen_nonces.lock().unwrap_or_else(|e| e.into_inner());
            self.serving_nonces.lock().unwrap_or_else(|e| e.into_inner()).remove(&nonce);
            seen.remember(nonce, now_unix_ms());
        }
    }

    /// Give back the nonce of a serve the payment gate refused (see [`Self::nonce_refusal`]).
    fn release_nonce(&self, nonce: [u8; 16], source_peer: &str) {
        if !self.is_own_consumer(source_peer) {
            let mut seen = self.seen_nonces.lock().unwrap_or_else(|e| e.into_inner());
            seen.at.remove(&nonce);
            // Its place in the order goes too (it is the newest, unless another came meanwhile): refused
            // requests mustn't pile up there (R7-5).
            if seen.order.back().is_some_and(|(n, _)| *n == nonce) {
                seen.order.pop_back();
            }
        }
    }

    /// The payment gate of a provider that charges (a settlement peg is configured): the request
    /// must offer to pay at our peg (on our deployment), and its consumer must be within the credit
    /// window ([`payment_window`]). An admitted paid serve holds a [`PaymentReservation`] while it
    /// runs, grown as it generates ([`Self::grow_reservation`]). Our own (co-located) consumer never settles
    /// with us and is exempt. `Err` is the refusal.
    fn payment_gate(&self, req: &ServeRequest, source_peer: &str) -> Result<Option<PaymentReservation>, Vec<u8>> {
        let Some(peg) = self.settlement_peg else {
            return Ok(None);
        };
        if self.is_own_consumer(source_peer) {
            return Ok(None);
        }
        let refuse = |reason: String| {
            frame_response(&[ServeChunk::Error(format!("{}{reason}", crate::serve::PAYMENT_REFUSAL)).encode()])
        };
        if req.settlement_peg != Some(peg) {
            return Err(refuse(format!(
                "this provider charges (settlement peg {peg} micro-USDC per credit); the request doesn't offer to pay it"
            )));
        }
        if let Some(chain) = &self.settlement_chain {
            if req.settlement_domain.as_deref() != Some(chain.fingerprint().as_str()) {
                return Err(refuse(format!(
                    "this provider settles on {} deployment {}; the request doesn't settle there",
                    chain.chain().label(),
                    chain.fingerprint()
                )));
            }
        }
        if let Some(reason) = self.wallet_refusal(req) {
            return Err(refuse(reason));
        }
        let on_solana = matches!(self.settlement_chain, Some(openhydra_protocol::settlement::ChainDomain::Solana(_)));
        if on_solana && req.model_ref.len() > openhydra_protocol::settlement::MAX_CLAIM_MODEL_ID_LEN {
            return Err(refuse(format!(
                "this provider can't take payment for a model name longer than {} bytes",
                openhydra_protocol::settlement::MAX_CLAIM_MODEL_ID_LEN
            )));
        }
        let now = now_unix_ms();
        // The running serves are held for the whole decision (lock order: reservations, streams,
        // commitments), so one ending meanwhile is counted once, not missed (round 8 S8-4).
        let mut generating = self.paid_generating.lock().unwrap_or_else(|e| e.into_inner());
        let running: Vec<Running> = generating.get(source_peer).cloned().unwrap_or_default();
        let generated = generated_of(&self.streams.lock().unwrap_or_else(|e| e.into_inner()), source_peer);
        let (unsettled, full): (Vec<Unsettled>, bool) = {
            let mut map = self.serve_commitments.lock().unwrap_or_else(|e| e.into_inner());
            self.note_defaults(prune_expired_commitments(&mut map, now), now);
            let full = map.len() >= MAX_COMMITMENTS && oldest_undelivered(&map).is_none();
            (unsettled_of(&map, source_peer, &running, &generated), full)
        };
        // A full commitment map can't record the serve, so it couldn't be paid for or seen.
        if full {
            return Err(refuse("this provider has too many unpaid serves outstanding; retry later".into()));
        }
        let defaults = self
            .payment_defaults
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(source_peer)
            .map_or(0, |at| at.iter().filter(|t| now.saturating_sub(**t) <= DEFAULT_WINDOW_MS).count());
        let tokens = paid_reservation(req.max_tokens);
        let running: Vec<u64> = running.iter().map(|r| r.tokens).collect();
        payment_window(&unsettled, &running, tokens, defaults, now).map_err(refuse)?;
        let id = self.next_reservation.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        generating.entry(source_peer.to_string()).or_default().push(Running { id, tokens, nonce: req.nonce });
        Ok(Some(PaymentReservation {
            generating: Arc::clone(&self.paid_generating),
            peer: source_peer.to_string(),
            id,
            initial: tokens,
        }))
    }

    /// Grow `r` to `to` tokens if its consumer's credit window has room: what it owes on its
    /// unsettled serves and its other running reservations, plus `to`, within
    /// [`MAX_UNSETTLED_TOKENS`]. A paid serve calls this as it generates past its reservation, and
    /// stops when it can't (review round 3, S2).
    fn grow_reservation(&self, r: &PaymentReservation, to: u64) -> bool {
        // Held throughout, as in `payment_gate` (round 8 S8-4).
        let mut generating = self.paid_generating.lock().unwrap_or_else(|e| e.into_inner());
        let running: Vec<Running> = generating.get(&r.peer).cloned().unwrap_or_default();
        let generated = generated_of(&self.streams.lock().unwrap_or_else(|e| e.into_inner()), &r.peer);
        let unsettled: u64 = unsettled_of(&self.serve_commitments.lock().unwrap_or_else(|e| e.into_inner()), &r.peer, &running, &generated)
            .iter()
            .map(|u| u.tokens)
            .sum();
        let Some(mine) = generating.get_mut(&r.peer) else {
            return false;
        };
        let others: u64 = mine.iter().filter(|o| o.id != r.id).map(|o| o.tokens).sum();
        if unsettled.saturating_add(others).saturating_add(to) > MAX_UNSETTLED_TOKENS {
            return false;
        }
        if let Some(e) = mine.iter_mut().find(|o| o.id == r.id) {
            e.tokens = to;
        }
        true
    }

    /// The budget a serve runs under ([`crate::serve::handle_serve_request_within`]): unlimited for a
    /// free serve; for a paid one, its reservation, grown a step at a time while the window allows.
    fn serve_budget<'a>(&'a self, reservation: Option<&'a PaymentReservation>) -> impl FnMut(u64) -> bool + 'a {
        let mut reserved = reservation.map_or(0, |r| r.initial);
        move |sent| match reservation {
            None => true,
            Some(_) if sent < reserved => true,
            Some(r) => {
                let want = reserved + RESERVE_STEP_TOKENS;
                let ok = self.grow_reservation(r, want);
                if ok {
                    reserved = want;
                }
                ok
            }
        }
    }

    /// On Base, the request must name the wallet its claims will be signed with: the receipt's claim
    /// must come from it, and each wallet has its own running total (as on-chain).
    fn wallet_refusal(&self, req: &ServeRequest) -> Option<String> {
        if !matches!(self.settlement_chain, Some(openhydra_protocol::settlement::ChainDomain::Base(_))) {
            return None;
        }
        match req.settlement_wallet.as_deref().and_then(parse_evm_address) {
            Some(_) => None,
            None => Some("this provider settles on Base; the request names no wallet to pay from".into()),
        }
    }

    /// The reply to an identical receipt co-signed recently (see `recent_cosigns`).
    fn recent_cosign(&self, key: &[u8; 32]) -> Option<Vec<u8>> {
        let now = now_unix_ms();
        let m = self.recent_cosigns.lock().unwrap_or_else(|e| e.into_inner());
        m.get(key).filter(|(_, at)| now.saturating_sub(*at) <= COMMITMENT_TTL_MS).map(|(r, _)| r.clone())
    }

    /// Remember the reply to a receipt just co-signed, keeping at most [`MAX_COMMITMENTS`].
    fn note_cosign(&self, key: [u8; 32], reply: &[u8]) {
        let now = now_unix_ms();
        let mut m = self.recent_cosigns.lock().unwrap_or_else(|e| e.into_inner());
        m.retain(|_, (_, at)| now.saturating_sub(*at) <= COMMITMENT_TTL_MS);
        if m.len() < MAX_COMMITMENTS {
            m.insert(key, (reply.to_vec(), now));
        }
    }

    /// Remember that we served `peer` now (see [`SERVED_ATTEST_PRIORITY_MS`]).
    fn note_served(&self, peer: &str) {
        let now = now_unix_ms();
        let mut m = self.recently_served.lock().unwrap_or_else(|e| e.into_inner());
        if !m.contains_key(peer) && m.len() >= MAX_RECENTLY_SERVED {
            m.retain(|_, at| now.saturating_sub(*at) <= SERVED_ATTEST_PRIORITY_MS);
            if m.len() >= MAX_RECENTLY_SERVED {
                if let Some(oldest) = m.iter().min_by_key(|(_, at)| **at).map(|(k, _)| k.clone()) {
                    m.remove(&oldest);
                }
            }
        }
        m.insert(peer.to_string(), now);
    }

    /// Whether we served `peer` within [`SERVED_ATTEST_PRIORITY_MS`].
    fn served_recently(&self, peer: &str) -> bool {
        let now = now_unix_ms();
        self.recently_served
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(peer)
            .is_some_and(|at| now.saturating_sub(*at) <= SERVED_ATTEST_PRIORITY_MS)
    }

    /// Whether `peer` is this node, or our own co-located consumer (the desktop's gateway): it never
    /// settles with us.
    /// The peers that count as this machine for the reach gate: this node, and the co-located
    /// consumer (the desktop's gateway dials with its own key, so without it the app couldn't use
    /// its own Device or Private models).
    /// The answer to an [`OWN_MODELS_REQUEST`] from `source_peer`: every model this provider shares,
    /// by public name, when `source_peer` is this machine (this node or its `--self-consumer`
    /// gateway); nothing otherwise.
    fn own_models_for(&self, source_peer: &str) -> OwnModels {
        let mut reply = OwnModels {
            peer_id: self.net.openhydra_peer_id().to_string(),
            public_key: self.net.public_key_hex().to_string(),
            models: Vec::new(),
            global: Vec::new(),
        };
        if !self.own_peers().contains(&source_peer) {
            return reply;
        }
        let names = self.public_names.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let detected: Vec<String> = self.detected.lock().unwrap_or_else(|e| e.into_inner()).keys().cloned().collect();
        let mut models: Vec<String> =
            detected.iter().filter(|e| self.policy.is_shared(e)).map(|e| names.public(e).to_string()).collect();
        models.sort();
        models.dedup();
        let mut global: Vec<String> =
            detected.iter().filter(|e| self.policy.announce_globally(e)).map(|e| names.public(e).to_string()).collect();
        global.sort();
        global.dedup();
        reply.models = models;
        reply.global = global;
        reply
    }

    fn own_peers(&self) -> Vec<&str> {
        let mut own = vec![self.net.libp2p_peer_id()];
        own.extend(self.self_consumer.as_deref());
        own
    }

    /// This provider's load for its advert, as it is now: serves running and queued against its
    /// slots, the queue, and its recent decode speed.
    fn advert_load(&self) -> AdvertLoad {
        let running = self.running.load(Ordering::SeqCst);
        let queued = self.queued_serves.load(Ordering::SeqCst);
        let slots = self.serve_slots.load(Ordering::SeqCst).max(1);
        AdvertLoad {
            load_pct: (f64::from(running.saturating_add(queued)) / f64::from(slots) * 100.0).min(100.0),
            queue_depth: queued,
            throughput_tok_s: f64::from(self.recent_tok_s.load(Ordering::Relaxed)),
        }
    }

    /// This provider's load as a serve ends: the serves still running besides it and those queued
    /// for a worker (so a full provider reports a load of 1 or more, and a long queue shows), its
    /// slots, and its recent speed.
    fn load_now(&self) -> crate::serve::ProviderLoad {
        let running = self.running.load(Ordering::SeqCst).saturating_sub(1);
        crate::serve::ProviderLoad {
            in_flight: running.saturating_add(self.queued_serves.load(Ordering::SeqCst)),
            capacity: self.serve_slots.load(Ordering::SeqCst).max(1),
            decode_tok_s: self.recent_tok_s.load(Ordering::Relaxed),
        }
    }

    /// Fold one serve's decode speed into the recent average (one part in four).
    fn note_speed(&self, tok_s: f64) {
        if tok_s > 0.0 && tok_s.is_finite() {
            let prev = f64::from(self.recent_tok_s.load(Ordering::Relaxed));
            let next = if prev == 0.0 { tok_s } else { prev * 0.75 + tok_s * 0.25 };
            self.recent_tok_s.store(next.round().min(f64::from(u32::MAX)) as u32, Ordering::Relaxed);
        }
    }

    fn is_own_consumer(&self, peer: &str) -> bool {
        peer == self.net.libp2p_peer_id() || self.self_consumer.as_deref() == Some(peer)
    }

    /// `peer` got this buffered serve's completion (the reply reached it, or its fetch by nonce
    /// did): mark the commitment delivered. A buffered serve's commitment is recorded before its
    /// reply goes out, so there is always one to mark; a nonce without one (a refusal, a failed
    /// serve) is left alone.
    fn mark_delivered(&self, nonce: [u8; 16], peer: &str) {
        let mut map = self.serve_commitments.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = map.get_mut(&nonce).filter(|c| c.served_peer == peer) {
            c.delivered = true;
            drop(map);
            self.note_served(peer);
        }
    }

    /// A poll returned stream frames no earlier one did: the consumer now has them, and owes for
    /// them ([`crate::serve::StreamTally`]). Records the stream's commitment, or raises it, as
    /// delivered (whatever it read, it had). Called with the streams lock held (see
    /// [`Self::handle_fetch_chunks`]), so a receipt settling the stream meanwhile can't leave a
    /// commitment behind it.
    fn commit_fetched(&self, nonce: [u8; 16], peer: &str, fetched: Fetched) {
        if fetched.tokens == 0 || self.is_own_consumer(peer) {
            return;
        }
        // It read output from us: served, for attestation priority (output it never read isn't).
        self.note_served(peer);
        let now = now_unix_ms();
        let mut map = self.serve_commitments.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = map.get_mut(&nonce).filter(|c| c.served_peer == peer) {
            c.tokens = fetched.tokens;
            c.recorded_ms = now;
            return;
        }
        self.note_defaults(prune_expired_commitments(&mut map, now), now);
        insert_commitment(
            &mut map,
            nonce,
            ServeCommitment {
                model_id: fetched.model_id,
                tokens: fetched.tokens,
                recorded_ms: now,
                served_peer: peer.to_string(),
                delivered: true,
                wallet: fetched.wallet,
            },
        );
    }

    /// Whether the stream under `nonce` should keep generating: its consumer still polls it (within
    /// [`STREAM_ABANDON_MS`]), and it is still open (not settled, evicted, or expired).
    fn stream_wanted(&self, nonce: &[u8; 16]) -> bool {
        stream_wanted_in(&self.streams, nonce)
    }

    /// Handle a [`STREAM_CLOSE`]: `payload` = `nonce(16) ‖ offset(4, big-endian)`.
    fn handle_stream_close(&self, source_peer: &str, payload: &[u8]) -> Vec<u8> {
        if payload.len() != 20 {
            return FetchChunksResponse::NotFound.encode();
        }
        let nonce: [u8; 16] = payload[0..16].try_into().unwrap();
        let offset = u32::from_be_bytes(payload[16..20].try_into().unwrap());
        if self.fetch_rl.try_acquire(source_peer, now_unix_ms()).is_err() {
            return FetchChunksResponse::Overloaded.encode(); // the consumer retries its close
        }
        let now = now_unix_ms();
        let mut map = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, b| !stream_expired(b, now));
        let reply = close_stream_in(&mut map, &nonce, source_peer, offset, now);
        // A poll still held for the stream is answered now (the stream is over).
        let woken = if matches!(reply, FetchChunksResponse::Chunks { .. }) {
            let poll = self.held_polls.lock().unwrap_or_else(|e| e.into_inner()).take(&nonce);
            poll.map(|p| self.answer_held(&mut map, nonce, p, now, std::time::Instant::now()))
        } else {
            None
        };
        // Its consumer is here to settle it: the commitment is kept as long as from a poll, so
        // closes retried through an outage still find it (round 8 S8-3).
        // Once per stream (round 9 B9-5): closes sent again can't keep it from ever expiring.
        if matches!(reply, FetchChunksResponse::Chunks { .. }) {
            let first = {
                let mut done = self.close_refreshed.lock().unwrap_or_else(|e| e.into_inner());
                if done.len() >= 2 * MAX_COMMITMENTS {
                    done.clear();
                }
                done.insert(nonce)
            };
            if let Some(c) = self.serve_commitments.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&nonce) {
                if c.served_peer == source_peer && first {
                    c.recorded_ms = now;
                }
            }
        }
        drop(map);
        // (Through `reply`: a push stream's own poll ends its push, review 18 Nov.)
        if let Some((request_id, bytes)) = woken {
            self.reply(request_id, bytes);
        }
        reply.encode()
    }

    /// `engine_ref` is the engine id `req.model_ref` resolves to ([`Self::engine_ref_of`]).
    /// The scope `engine_ref` is gated at, and whether our engine serves it under that name (see
    /// [`Self::scope_refusal`]).
    fn gated_scope(&self, engine_ref: &str) -> (crate::share_policy::Scope, bool) {
        let known = self.detected.lock().map(|d| d.contains_key(engine_ref)).unwrap_or(false);
        let scope = match known.then(|| self.policy.scope_of(engine_ref)) {
            // Global without the operator's consent to publish isn't public yet: gated as an unknown
            // name would be (round 9 C9-6).
            Some(crate::share_policy::Scope::Global) if !self.policy.announce_globally(engine_ref) => self.policy.strictest_scope(),
            Some(scope) => scope,
            None => self.policy.strictest_scope(),
        };
        (scope, known)
    }

    /// Fix plan J (J6): meter a finished serve to a private swarm's member under its credential's
    /// quota class: only a model gated as private, a credential the gate checked (its swarm, its
    /// class), and a peer not our own. Metering only; the receipt is unchanged.
    /// Taken when the gates pass (the request moves into the engine after); `None` when the serve
    /// isn't metered.
    fn swarm_use_of(&self, req: &ServeRequest, engine_ref: &str, source_peer: &str) -> Option<(String, String)> {
        let cred = req.credential.as_ref()?;
        self.stats.as_ref()?;
        let (scope, _) = self.gated_scope(engine_ref);
        if !matches!(scope, crate::share_policy::Scope::Private | crate::share_policy::Scope::Unknown) || self.own_peers().contains(&source_peer) {
            return None;
        }
        Some((cred.swarm_public_key.clone(), cred.quota_class.clone()))
    }

    fn meter_swarm_use(&self, swarm_use: Option<(String, String)>, tokens: u64) {
        if let (Some(stats), Some((swarm, class))) = (&self.stats, swarm_use) {
            stats.record_swarm_usage(&swarm, &class, tokens);
        }
    }

    fn scope_refusal(&self, req: &ServeRequest, engine_ref: &str, source_peer: &str) -> Option<Vec<u8>> {
        // Resolve the effective scope. A `model_ref` that names a model our engine serves (detected)
        // uses that model's own scope: a private model is never announced globally, so the
        // announced set alone would gate it at the strictest scope (round 8 N8-1).
        // A ref that does NOT — yet `is_shared` let it through (e.g. `All`
        // mode says yes to anything, or a single-model engine serves its one model for any name) —
        // could be an alias the engine resolves to any shared model, so it is gated at the STRICTEST
        // scope this node shares (M4 review HIGH: closes an is_shared/scope_of divergence that would
        // otherwise serve a private model under an unrecognised alias with no credential). An
        // all-Global node's strictest is Global, so a purely-public node sees no change.
        // Only the current detection counts: a model that vanished from the engine (still in the
        // withdrawal grace) has no public-name mapping any more, so its name is gated as unknown.
        let (scope, known) = self.gated_scope(engine_ref);
        // The swarms that may reach it: the model's own binding, or, for a name the gate doesn't
        // recognise, only what every binding allows (it could be an alias for any of them).
        let allowed_swarms = if known { self.policy.swarms_of(engine_ref) } else { self.policy.strictest_swarms() };
        match scope_gate_named(
            scope,
            &req.model_ref,
            source_peer,
            &self.own_peers(),
            allowed_swarms.as_ref(),
            req.credential.as_ref(),
            self.swarm_auth.as_deref(),
            now_unix_ms(),
            !known,
        ) {
            Ok(()) => {
                // Credentials v2: what the credential's claims allow (its models, its teams).
                if matches!(scope, crate::share_policy::Scope::Private | crate::share_policy::Scope::Unknown)
                    && !self.own_peers().contains(&source_peer)
                {
                    let (names, digest) = self.model_names(engine_ref, &req.model_ref);
                    let teams = if known { self.policy.teams_of(engine_ref) } else { None };
                    if let Err(reason) = claims_gate(req.credential.as_ref(), known, &names, &digest, teams.as_ref(), self.policy.any_teams()) {
                        if let Some(stats) = &self.stats {
                            stats.swarm_refusals.fetch_add(1, Ordering::Relaxed);
                        }
                        tracing::debug!(model = %req.model_ref, peer = %source_peer, reason, "refused by the credential's claims");
                        return Some(frame_response(&[ServeChunk::Error(format!("model '{}' {reason}", req.model_ref)).encode()]));
                    }
                }
                // Only a model our engine serves, under its own name: an alias let through at the
                // strictest scope could be any string, and isn't a model a challenge names.
                if known
                    && matches!(scope, crate::share_policy::Scope::Private | crate::share_policy::Scope::Unknown)
                    && engine_ref.len() <= crate::attest::MAX_MODEL_ID_LEN
                {
                    self.note_private_member(source_peer, engine_ref, req.credential.clone());
                }
                None
            }
            Err((reason, is_swarm_refusal)) => {
                if is_swarm_refusal {
                    if let Some(stats) = &self.stats {
                        stats.swarm_refusals.fetch_add(1, Ordering::Relaxed);
                    }
                }
                Some(frame_response(&[ServeChunk::Error(reason).encode()]))
            }
        }
    }

    /// The names a request for `engine_ref` may be matched by (as asked, the engine's, its public
    /// name, its canonical id) and its weights digest, for a credential's `models` claim.
    fn model_names(&self, engine_ref: &str, asked: &str) -> (Vec<String>, String) {
        let mut names = vec![asked.to_string(), engine_ref.to_string()];
        let detected = self.detected.lock().unwrap_or_else(|e| e.into_inner());
        let mut digest = String::new();
        if let Some(m) = detected.get(engine_ref) {
            names.push(m.canonical_id.clone());
            digest = m.weight_digest.clone();
        }
        drop(detected);
        names.push(self.public_names.lock().unwrap_or_else(|e| e.into_inner()).public(engine_ref).to_string());
        names.retain(|n| !n.is_empty());
        (names, digest)
    }

    /// Remember that `peer` passed the swarm gate for private `model` with `credential`, for
    /// attestation.
    fn note_private_member(
        &self,
        peer: &str,
        model: &str,
        credential: Option<openhydra_network::membership::MembershipCredential>,
    ) {
        let mut m = self.private_members.lock().unwrap_or_else(|e| e.into_inner());
        note_private_member_in(&mut m, peer, model, now_unix_ms(), credential);
    }

    /// Whether `peer` may attest private `model`: it passed the model's swarm gate recently
    /// ([`private_member_in`]) and would still pass it now — the model still shared and private, and
    /// its credential not revoked or expired since.
    fn private_attestable(&self, peer: &str, model: &str) -> bool {
        use crate::share_policy::Scope;
        let now = now_unix_ms();
        let credential = {
            let m = self.private_members.lock().unwrap_or_else(|e| e.into_inner());
            match private_member_in(&m, peer, model, now) {
                Some(c) => c.clone(),
                None => return false,
            }
        };
        let scope = self.policy.scope_of(model);
        self.model_shared(model)
            && matches!(scope, Scope::Private | Scope::Unknown)
            && scope_gate(
                scope,
                model,
                peer,
                &self.own_peers(),
                self.policy.swarms_of(model).as_ref(),
                credential.as_ref(),
                self.swarm_auth.as_deref(),
                now,
            )
            .is_ok()
    }

    /// Restrict which models this provider shares (announces + serves) via a **static** legacy
    /// list (the CLI `--share-models` path). An empty list means "share everything"; a non-empty
    /// list shares only those models. This path does not hot-reload — use
    /// [`with_share_policy_file`](Self::with_share_policy_file) for the runtime-toggleable policy.
    pub fn with_shared_models<I, S>(mut self, models: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.policy = PolicyWatcher::from_legacy_list(models);
        self
    }

    /// Back this provider's share policy with a JSON file at `path`, hot-reloaded whenever the file
    /// changes (the desktop rewrites it when the user toggles a model). Loads the current contents
    /// now; a missing or malformed file shares nothing (fail-closed) until a valid one is written —
    /// the desktop writes a valid file before launch in the normal flow.
    pub fn with_share_policy_file(mut self, path: PathBuf) -> Self {
        self.policy = PolicyWatcher::from_file(path);
        self
    }

    /// Whether `model_ref` (an engine handle) is shared under the current (possibly hot-reloaded)
    /// policy. Fail-closed (share-nothing) on a poisoned lock — matters for the serve gate.
    fn model_shared(&self, model_ref: &str) -> bool {
        self.policy.is_shared(model_ref)
    }

    /// The engine id behind a model name from the network (see [`PublicNames::engine_ref`]).
    fn engine_ref_of(&self, name: &str) -> String {
        self.public_names.lock().unwrap_or_else(|e| e.into_inner()).engine_ref(name).to_string()
    }

    /// Attach shared transfer counters (P0 introspection — the `--status-bind` server
    /// reads them; the serve path updates them once per request).
    pub fn with_stats(mut self, stats: Arc<TransferStats>) -> Self {
        self.stats = Some(stats);
        self
    }

    /// Set the advisory host/port advertised in records (routing is via libp2p regardless).
    pub fn with_address(mut self, host: impl Into<String>, port: u16) -> Self {
        self.host = host.into();
        self.port = port;
        self
    }

    /// Attach an acceptable-use policy (AUP floor) applied to inbound serve requests. Default
    /// is permissive (allow everything).
    pub fn with_aup(mut self, aup: AupPolicy) -> Self {
        self.aup = aup;
        self
    }

    /// AUP floor: if `data` is a serve request the policy refuses, return the framed `Error`
    /// to send back **instead of** serving it; otherwise `None` (serve normally). Receipts and
    /// unparseable frames are not policy-checked here — they fall through to `dispatch`.
    fn aup_refusal(&self, req: Option<&ServeRequest>) -> Option<Vec<u8>> {
        if !self.aup.is_active() {
            return None;
        }
        let req = req?; // non-serve / unparseable → nothing to police (dispatch handles it)
        match self.aup.evaluate(&req.messages, req.max_tokens) {
            AupDecision::Deny(reason) => Some(frame_response(&[ServeChunk::Error(format!(
                "rejected by acceptable-use policy: {reason}"
            ))
            .encode()])),
            AupDecision::Allow => None,
        }
    }

    /// B-S1: record what we just served under the consumer's committed nonce, so the
    /// settlement receipt can be validated against it. Prunes expired commitments and
    /// enforces a hard cap so the map stays bounded (B-S7).
    fn record_commitment(
        &self,
        nonce: [u8; 16],
        model_id: String,
        tokens: u64,
        served_peer: &str,
        delivered: bool,
        wallet: Option<[u8; 20]>,
    ) {
        if delivered {
            self.note_served(served_peer);
        }
        // Our own consumer never settles with us: its serves would only fill the map.
        if self.is_own_consumer(served_peer) {
            return;
        }
        let now = now_unix_ms();
        let mut map = self.serve_commitments.lock().unwrap_or_else(|e| e.into_inner());
        self.note_defaults(prune_expired_commitments(&mut map, now), now);
        insert_commitment(
            &mut map,
            nonce,
            ServeCommitment { model_id, tokens, recorded_ms: now, served_peer: served_peer.to_string(), delivered, wallet },
        );
    }

    /// Reconnect-and-fetch: mark a serve in-flight under `nonce` so a fetch that arrives
    /// while it's still generating gets `Generating` (retry) rather than `NotFound`
    /// (re-serve) — which would double-run the same request.
    fn mark_generating(&self, nonce: [u8; 16], reply_to: &str) {
        let now = now_unix_ms();
        let mut map = self.results.lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, r| now.saturating_sub(r.recorded_ms) <= RESULT_TTL_MS);
        enforce_result_caps(&mut map);
        map.insert(
            nonce,
            BufferedResult {
                reply_to: reply_to.to_string(),
                state: ResultState::Generating,
                bytes: 0,
                recorded_ms: now,
            },
        );
    }

    /// Reconnect-and-fetch: buffer the completed serve frames under `nonce`, bound to the
    /// consumer's `reply_to`, so a reconnecting consumer can fetch them. Called right after
    /// the serve completes (ok or error — the consumer gets whatever was produced).
    fn store_result(&self, nonce: [u8; 16], reply_to: &str, frames: &[Vec<u8>]) {
        let now = now_unix_ms();
        let bytes: usize = frames.iter().map(|c| c.len()).sum();
        let mut map = self.results.lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, r| now.saturating_sub(r.recorded_ms) <= RESULT_TTL_MS);
        map.insert(
            nonce,
            BufferedResult {
                reply_to: reply_to.to_string(),
                state: ResultState::Ready(frames.to_vec()),
                bytes,
                recorded_ms: now,
            },
        );
        enforce_result_caps(&mut map);
    }

    /// Handle a [`FETCH_RESULT`] request: return the buffered result for the nonce in
    /// `payload` (`0x11 ‖ nonce(16)` → this is `payload` = the 16 nonce bytes). `source_peer`
    /// is the libp2p-authenticated sender; only the consumer that committed the nonce
    /// (`reply_to`) may fetch it.
    fn handle_fetch(&self, source_peer: &str, payload: &[u8]) -> Vec<u8> {
        // E-S8: shed a fetch flood, keyed on the authenticated sender. Throttled → "retry"
        // (Generating), so an honest reconnecting consumer just backs off.
        if self.fetch_rl.try_acquire(source_peer, now_unix_ms()).is_err() {
            return FetchResponse::Generating.encode();
        }
        let nonce: [u8; 16] = match payload.try_into() {
            Ok(n) => n,
            Err(_) => return FetchResponse::NotFound.encode(),
        };
        let now = now_unix_ms();
        let resp = {
            let mut map = self.results.lock().unwrap_or_else(|e| e.into_inner());
            map.retain(|_, r| now.saturating_sub(r.recorded_ms) <= RESULT_TTL_MS);
            fetch_from_buffer(&map, &nonce, source_peer)
        };
        let encoded = resp.encode();
        if FetchResponse::encoded_is_ready(&encoded) {
            let mut fetches = self.result_fetches.lock().unwrap_or_else(|e| e.into_inner());
            if fetches.len() >= 2 * MAX_RESULT_ENTRIES {
                fetches.clear();
            }
            let n = fetches.entry(nonce).or_insert(0);
            *n = n.saturating_add(1);
            if *n > MAX_RESULT_FETCHES {
                // "Not ready, retry", never "not found" (that would have the consumer serve it again,
                // round 10 X10-10): a flood just stops getting copies.
                return FetchResponse::Generating.encode();
            }
        }
        encoded
    }

    /// P1 streaming: admit a new stream under `nonce` (empty, `done=false`). Called at the start
    /// of an accepted `SERVE_STREAM` generation job, so the buffer exists before the ack is sent
    /// and never lingers without a producer (a shed submit never reaches this).
    /// `false`: refused, its consumer already holds as many streams as it may, all being read.
    fn stream_begin(&self, nonce: [u8; 16], reply_to: &str, billing: StreamBilling) -> bool {
        let now = now_unix_ms();
        let mut map = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        stream_begin_billed_in(&mut map, nonce, reply_to, now, billing)
    }

    /// P1 streaming: append one encoded frame to the stream (a delta, or the terminal frame which
    /// also flips `done`). No-op if the buffer was reaped meanwhile — the consumer re-serves on
    /// the resulting `NotFound`.
    fn stream_append(&self, nonce: [u8; 16], encoded: &[u8]) {
        if let Some((request_id, bytes)) = self.stream_append_waking(nonce, encoded) {
            self.reply(request_id, bytes);
        }
    }

    /// [`Self::stream_append`], handing back the answer to a poll held for the stream (to be sent),
    /// which the new frame wakes.
    ///
    /// The stream's last frame answers it now; any other marks it to be answered [`HOLD_COALESCE`]
    /// later by the sweep (#3), with whatever else has arrived by then, or, for a stream whose
    /// consumer takes the reply whole, leaves it held until the last frame or its hold's end.
    fn stream_append_waking(&self, nonce: [u8; 16], encoded: &[u8]) -> Option<(String, Vec<u8>)> {
        let now = now_unix_ms();
        let mut map = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        stream_append_in(&mut map, &nonce, encoded, now);
        let (done, whole) = map.get(&nonce).map_or((true, false), |b| (b.done, b.whole));
        let mut held = self.held_polls.lock().unwrap_or_else(|e| e.into_inner());
        // A push stream's frame goes at once (#4): nothing is saved by waiting for the next.
        if done || (held.is_push(&nonce) && !whole) {
            let woken = held.take(&nonce);
            drop(held);
            return woken.map(|poll| self.answer_held(&mut map, nonce, poll, now, std::time::Instant::now()));
        }
        if !whole && held.wake(&nonce, std::time::Instant::now()) {
            self.held_wake.notify_one();
        }
        None
    }

    /// Answer a held poll from its stream as it is now, in the held shape (called with the streams
    /// lock held, as `commit_fetched` needs): what it returns is owed, as for any poll.
    fn answer_held(
        &self,
        map: &mut HashMap<[u8; 16], StreamBuffer>,
        nonce: [u8; 16],
        poll: HeldPoll,
        now: u64,
        at: std::time::Instant,
    ) -> (String, Vec<u8>) {
        let (resp, fetched) = fetch_chunks_at(map, &nonce, &poll.peer, poll.offset, now, !poll.push);
        if let Some(fetched) = fetched {
            self.commit_fetched(nonce, &poll.peer, fetched);
        }
        let held = poll.held_ms(at);
        (poll.request_id, resp.encode_held(held))
    }

    /// Answer a stream's open or poll from `source_peer` for the frames from `offset`: at once when
    /// there are any (or the stream is over, gone, or not its), otherwise held for up to `hold_ms`
    /// ([`MAX_STREAM_HOLD_MS`] at most) until a frame arrives (long-poll). Never blocks the caller.
    fn hold_stream_poll(&self, request_id: String, source_peer: &str, nonce: [u8; 16], offset: u32, hold_ms: u32) {
        if let Some((request_id, reply)) = self.hold_or_answer(request_id, source_peer, nonce, offset, hold_ms) {
            self.reply(request_id, reply);
        }
    }

    /// Send `bytes`, the reply to a stream's open or poll, to `request_id`. For a push stream (#4)
    /// it is one message on the stream, and the provider then holds a poll of its own at the offset
    /// the reply reached, whose reply goes the same way: until the stream is over (or gone, or not
    /// the consumer's), or the push stream has ended, when it is ended here.
    fn reply(&self, request_id: String, bytes: Vec<u8>) {
        let mut next = Some((request_id, bytes));
        while let Some((id, bytes)) = next.take() {
            if !openhydra_network::push::is_push_id(&id) {
                let _ = self.net.respond(id, bytes);
                continue;
            }
            let pushed = self.pushed.lock().unwrap_or_else(|e| e.into_inner()).get(&id).cloned();
            let reply = FetchChunksResponse::decode(&bytes);
            let sent = self.net.respond(id.clone(), bytes).is_ok();
            match (pushed, sent, reply) {
                (Some(p), true, Ok(FetchChunksResponse::Chunks { next_offset, done: false, .. })) => {
                    next = self.hold_or_answer(id, &p.peer, p.nonce, next_offset, p.hold_ms);
                }
                // Over, refused, or no longer pushed: what was sent goes, then the stream ends.
                _ => self.end_push(&id),
            }
        }
    }

    /// Stop pushing on the push stream `request_id` (#4): it ends once what was sent on it is
    /// written, and its consumer polls for anything more.
    fn end_push(&self, request_id: &str) {
        self.pushed.lock().unwrap_or_else(|e| e.into_inner()).remove(request_id);
        self.net.end_push(request_id);
    }

    /// A push stream's consumer acknowledged its frames before an offset ([`STREAM_ACK`]), on the
    /// push stream `message_id` came on: they are dropped, and it counts as reading. Only for the
    /// stream that push stream carries (review 18 Nov: any stream of the consumer's could be kept
    /// alive). A flood of them is shed.
    fn handle_stream_ack(&self, message_id: &str, source_peer: &str, payload: &[u8]) {
        let Some((nonce, offset, None)) = parse_fetch_chunks(payload) else {
            return;
        };
        let pushes_it = openhydra_network::push::push_id_of_message(message_id)
            .and_then(|id| self.pushed.lock().unwrap_or_else(|e| e.into_inner()).get(&id).map(|p| p.nonce == nonce && p.peer == source_peer))
            .unwrap_or(false);
        if !pushes_it || self.fetch_rl.try_acquire(source_peer, now_unix_ms()).is_err() {
            return;
        }
        let now = now_unix_ms();
        let mut map = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        ack_stream_in(&mut map, &nonce, source_peer, offset, now);
    }

    /// [`Self::hold_stream_poll`], handing back the reply to send now (`None`: the poll is held).
    fn hold_or_answer(
        &self,
        request_id: String,
        source_peer: &str,
        nonce: [u8; 16],
        offset: u32,
        hold_ms: u32,
    ) -> Option<(String, Vec<u8>)> {
        let push = self.pushed.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&request_id);
        let now = now_unix_ms();
        let mut map = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, b| !stream_expired(b, now));
        let (resp, fetched) = fetch_chunks_at(&mut map, &nonce, source_peer, offset, now, !push);
        if let Some(fetched) = fetched {
            self.commit_fetched(nonce, source_peer, fetched);
        }
        // Held while there is nothing new; a stream taken whole is held until its end (or the hold's)
        // even with frames waiting, so its reply goes back in one answer rather than a poll a round
        // trip apart for each batch (review, 18 Nov: a 2 s hold then cost 245 ms on a 3 s reply).
        let whole = map.get(&nonce).is_some_and(|b| b.whole);
        let nothing_yet = matches!(&resp, FetchChunksResponse::Chunks { framed, done: false, .. } if framed.is_empty() || whole);
        let hold_ms = hold_ms.min(MAX_STREAM_HOLD_MS);
        if !(nothing_yet && hold_ms > 0) {
            return Some((request_id, resp.encode_held(0)));
        }
        let since = std::time::Instant::now();
        let poll = HeldPoll {
            request_id,
            peer: source_peer.to_string(),
            offset,
            since,
            until: since + Duration::from_millis(hold_ms.into()),
            woken: false,
            push,
        };
        let parked = self.held_polls.lock().unwrap_or_else(|e| e.into_inner()).park(nonce, poll);
        drop(map);
        match parked {
            Park::Parked => None,
            // The consumer polls a stream it was pushed (its push stream broke, as it sees it): it
            // reads by polls from now on.
            Park::Replaced(old) if old.push => {
                self.end_push(&old.request_id);
                None
            }
            // Its consumer stopped waiting for the older one: an ordinary empty reply.
            Park::Replaced(old) => {
                let empty = FetchChunksResponse::Chunks { framed: Vec::new(), next_offset: old.offset, done: false };
                Some((old.request_id, empty.encode()))
            }
            // Not held: the ordinary reply, so its consumer paces its next poll itself.
            Park::Full(poll) => Some((poll.request_id, resp.encode())),
        }
    }

    /// Answer the held polls whose hold has run out, or whose stream is gone (settled, evicted or
    /// expired), run every [`HELD_SWEEP_EVERY`].
    fn answer_due_held_polls(&self) {
        for (request_id, bytes) in self.due_held_replies(std::time::Instant::now()) {
            self.reply(request_id, bytes);
        }
    }

    /// The replies [`Self::answer_due_held_polls`] sends at `at`.
    fn due_held_replies(&self, at: std::time::Instant) -> Vec<(String, Vec<u8>)> {
        if self.held_polls.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
            return Vec::new();
        }
        let now = now_unix_ms();
        let mut map = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        let due = self.held_polls.lock().unwrap_or_else(|e| e.into_inner()).take_due(at, |n| map.contains_key(n));
        due.into_iter().map(|(nonce, poll)| self.answer_held(&mut map, nonce, poll, now, at)).collect()
    }

    /// A [`FETCH_CHUNKS`] poll that asks to be held: `nonce(16) ‖ offset(4 BE) ‖ hold_ms(4 BE)`.
    /// Answered (now or when held) through the network, so it takes a control worker only briefly.
    fn handle_held_fetch_chunks(&self, request_id: String, source_peer: &str, payload: &[u8]) {
        let Some((nonce, offset, hold_ms)) = parse_fetch_chunks(payload) else {
            let _ = self.net.respond(request_id, FetchChunksResponse::NotFound.encode());
            return;
        };
        // A shed poll: "nothing new at your offset", unheld, as for an unheld poll.
        if self.fetch_rl.try_acquire(source_peer, now_unix_ms()).is_err() {
            let empty = FetchChunksResponse::Chunks { framed: Vec::new(), next_offset: offset, done: false };
            let _ = self.net.respond(request_id, empty.encode());
            return;
        }
        self.hold_stream_poll(request_id, source_peer, nonce, offset, hold_ms.unwrap_or(0));
    }

    /// Handle a [`FETCH_CHUNKS`] poll: `payload` = `nonce(16) ‖ offset(4, big-endian)`. Returns
    /// the incremental slice from `offset`, pruning the acknowledged prefix. `source_peer` is the
    /// libp2p-authenticated sender; only the committing consumer (`reply_to`) may poll. Fast and
    /// **non-blocking**: a poll asking to be held goes to [`Self::handle_held_fetch_chunks`] instead.
    fn handle_fetch_chunks(&self, source_peer: &str, payload: &[u8]) -> Vec<u8> {
        // Parse `nonce ‖ offset` (a hold asked for is not honoured here: held polls are answered by
        // `handle_held_fetch_chunks`). A malformed poll → NotFound (the consumer re-serves).
        let Some((nonce, offset, _)) = parse_fetch_chunks(payload) else {
            return FetchChunksResponse::NotFound.encode();
        };
        // E-S8: shed a poll flood, keyed on the authenticated sender. A shed poll returns
        // "no progress at your offset" so an honest consumer simply backs off and re-polls the
        // same offset — it never re-serves or fails over on a transient rate-limit.
        // A shed poll doesn't count as reading (review round 4 M4): a consumer that floods polls so
        // its real ones are shed can't keep a stream generating while it fetches nothing.
        if self.fetch_rl.try_acquire(source_peer, now_unix_ms()).is_err() {
            return FetchChunksResponse::Chunks { framed: Vec::new(), next_offset: offset, done: false }
                .encode();
        }
        let now = now_unix_ms();
        let mut map = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, b| !stream_expired(b, now));
        let (resp, fetched) = fetch_chunks_billed(&mut map, &nonce, source_peer, offset, now);
        // What it was just sent is owed (streams lock still held: see `commit_fetched`).
        if let Some(fetched) = fetched {
            self.commit_fetched(nonce, source_peer, fetched);
        }
        drop(map);
        resp.encode()
    }

    /// P1 streaming: the single pool job for a `SERVE_STREAM`. It gates (throttle/AUP/share)
    /// exactly like the buffered path, then **responds with the immediate ack early** and keeps
    /// running to generate — so the one inbound request is answered at once while the tokens
    /// stream into the buffer for the consumer's `FETCH_CHUNKS` polls. Held on one pool worker for
    /// the generation's duration, so concurrent generations stay bounded by the pool (engine
    /// capacity), same as the buffered path.
    fn run_stream_job(
        self: Arc<Self>,
        request_id: String,
        source_peer: String,
        data: Vec<u8>,
        max_concurrency: usize,
        arrived: std::time::Instant,
    ) {
        // A stream reply is always a `FetchChunksResponse`. A refusal (bad request / AUP / not
        // shared) is delivered as a *complete* stream: an ack carrying the framed `Error` with
        // `done=true`, so the consumer's poll loop sees the error and stops without a second poll.
        let respond_done = |framed: Vec<u8>, next_offset: u32| {
            self.reply(request_id.clone(), FetchChunksResponse::Chunks { framed, next_offset, done: true }.encode());
        };
        let mut req = match ServeRequest::decode(&data[1..]) {
            Ok(r) => r,
            Err(e) => {
                let framed = frame_response(&[ServeChunk::Error(format!("bad serve request: {e}")).encode()]);
                respond_done(framed, 1);
                return;
            }
        };
        // F1: `reply_to` is where the result is delivered and the key the per-peer stream-fairness
        // cap is bucketed on. It MUST be the libp2p-authenticated sender — otherwise a peer could
        // open streams with `reply_to = <victim>`, filling the victim's fair-share and evicting the
        // victim's real streams (a targeted griefing DoS). A legitimate consumer always sets
        // `reply_to = its own peer id`, which equals `source_peer` on every path (direct, relayed,
        // reversal, local self-serve). Reject a mismatch as a done-error stream (no buffer created).
        if !reply_to_authorized(&req.reply_to, &source_peer) {
            tracing::warn!(
                reply_to = %req.reply_to, source = %source_peer,
                "serve_stream: reply_to does not match the authenticated sender — rejecting"
            );
            let framed = frame_response(&[
                ServeChunk::Error("reply_to must equal the authenticated sender".into()).encode(),
            ]);
            respond_done(framed, 1);
            return;
        }
        // M2.3: throttle a leecher first (off the poll thread, budget-capped). Contributors pass.
        self.maybe_throttle(Some(&req), max_concurrency);
        // AUP floor: a policy-violating request is refused without touching the engine.
        if let Some(refusal) = self.aup_refusal(Some(&req)) {
            if let Some(stats) = &self.stats {
                stats.aup_refusals.fetch_add(1, Ordering::Relaxed);
            }
            respond_done(refusal, 1);
            return;
        }
        // The request names the model as the network knows it; the policy and the engine go by the
        // engine id (they differ for a model announced under a cleaned-up name, see PublicNames).
        let engine_ref = self.engine_ref_of(&req.model_ref);
        // Per-model share gate: the real enforcement point (a consumer could learn the id via
        // cache/PEX/guess), refused before the engine.
        if !self.model_shared(&engine_ref) {
            let framed = frame_response(&[ServeChunk::Error(format!(
                "model '{}' is not shared by this provider",
                req.model_ref
            ))
            .encode()]);
            respond_done(framed, 1);
            return;
        }
        // M4-base reach gate: a `Private` model needs a valid swarm credential bound to this sender;
        // a `Device` model is loopback-only. Runs after `is_shared` (which-models) — orthogonal.
        let swarm_use = self.swarm_use_of(&req, &engine_ref, &source_peer);
        if let Some(refusal) = self.scope_refusal(&req, &engine_ref, &source_peer) {
            respond_done(refusal, 1);
            return;
        }
        if let Some(refusal) = self.nonce_refusal(&req, &source_peer) {
            respond_done(refusal, 1);
            return;
        }
        // A provider that charges: the consumer must offer to pay, and have paid for what it had.
        let reservation = match self.payment_gate(&req, &source_peer) {
            Ok(r) => r,
            Err(refusal) => {
                self.release_nonce(req.nonce, &source_peer);
                respond_done(refusal, 1);
                return;
            }
        };
        // Every gate passed: the network may dial this consumer's IPv6 back (A4).
        self.net.serve_accepted(&source_peer);
        // Capture the small fields needed after `req` is moved into the serve (which consumes
        // `messages`), for the ack, buffer, commitment, and stats.
        let nonce = req.nonce;
        let model_ref = req.model_ref.clone();
        let reply_to = req.reply_to.clone();
        let billing = StreamBilling {
            model_id: model_ref.clone(),
            max_tokens: req.max_tokens,
            wallet: req.settlement_wallet.as_deref().and_then(parse_evm_address),
        };
        // Create the buffer, then ack immediately (before generating), so the consumer starts
        // polling right away and never races an absent buffer (begin happens before the ack).
        // Its consumer already holding as many streams as it may, all being read: refused as
        // overloaded (nothing generated, nothing owed), and the consumer tries again shortly (#32).
        let whole = req.stream_whole;
        if !self.stream_begin(nonce, &reply_to, billing) {
            self.release_nonce(nonce, &source_peer);
            tracing::debug!(consumer = %source_peer, cap = MAX_STREAMS_PER_PEER, "stream refused: its consumer holds as many as it may");
            self.reply(request_id, FetchChunksResponse::Overloaded.encode());
            return;
        }
        if whole {
            if let Some(b) = self.streams.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&nonce) {
                b.whole = true;
            }
        }
        // A push stream's open (#4): each reply goes on the stream, and the provider holds a poll of
        // its own for what comes next.
        if openhydra_network::push::is_push_id(&request_id) {
            let hold_ms = req.stream_hold_ms.filter(|h| *h > 0).unwrap_or(PUSH_KEEPALIVE_MS).min(MAX_STREAM_HOLD_MS);
            let pushed = PushedStream { nonce, peer: source_peer.clone(), hold_ms };
            self.pushed.lock().unwrap_or_else(|e| e.into_inner()).insert(request_id.clone(), pushed);
            if let Some(stats) = &self.stats {
                stats.streams_pushed.fetch_add(1, Ordering::Relaxed);
            }
        }
        // A consumer that asked for holds gets its open answered with the first frames (or when
        // the hold runs out), saving the round trip of a separate first poll; any other gets the
        // empty ack at once.
        match req.stream_hold_ms {
            // Held no later than its consumer still waits for it, counting its time in the queue
            // (a hold cut to nothing answers at once, in the held shape).
            Some(hold_ms) if hold_ms > 0 => {
                self.hold_stream_poll(request_id, &source_peer, nonce, 0, open_hold_ms(hold_ms, arrived.elapsed()))
            }
            _ => {
                self.reply(request_id, FetchChunksResponse::Chunks { framed: Vec::new(), next_offset: 0, done: false }.encode());
            }
        }
        // Generate, appending each frame (deltas, then the terminal Done/Error which flips `done`).
        // F5: `generate_guarded` catches a panic in the adapter/engine and appends a synthetic
        // terminal Error, so a bug can't leave this buffer `done=false` forever (which would stall
        // the consumer ~120s before it re-serves).
        // It stops once the consumer stops reading, or settles for what it read (the stream is then
        // closed): nobody would read the rest.
        let mut budget = self.serve_budget(reservation.as_ref());
        // The engine is asked for its own id; the commitment and receipt keep the requested name.
        req.model_ref = engine_ref.clone();
        // Asked between deltas, and (for the consumer still polling) from a watcher while none flow.
        let streams = &self.streams;
        let still_wanted = move || stream_wanted_in(streams, &nonce);
        let running = ServeSlot::start(&self.running);
        let summary = generate_guarded(
            req,
            &self.adapter,
            &mut |c| self.stream_append(nonce, c),
            &mut |sent| self.stream_wanted(&nonce) && budget(sent),
            Some(&still_wanted),
            Some(&|| self.load_now()),
        );
        drop(running);
        // B-S1: the serve's commitment (what its settlement receipt is checked against) is what the
        // consumer's polls returned, recorded as they return it (`commit_fetched`): a stream it read
        // only part of is owed for that part, and one it read nothing of is owed nothing.
        if !self.stream_wanted(&nonce) {
            let owed = self.committed_tokens(&nonce);
            tracing::info!(peer = %source_peer, generated = summary.tokens, owed = ?owed,
                "stream stopped: its consumer stopped reading or settled; owed what it read");
        }
        if let Some(stats) = &self.stats {
            let e = &summary.metrics.engine;
            let native_tps = sample_tps(e);
            self.note_speed(native_tps);
            // A serve to our own gateway isn't a market transaction: counted apart from served.
            stats.record_serve_for(&engine_ref, summary.tokens, native_tps, summary.ok, self.is_own_consumer(&source_peer));
        }
        self.meter_swarm_use(swarm_use, summary.tokens);
    }

    /// B-S1/B-S7: validate a settlement receipt against the serve we recorded under its
    /// nonce, and consume the commitment (single-use). `Err(reason)` rejects the receipt
    /// *before* it is co-signed — closing the token-inflation hole.
    /// `floor_tokens` is the commitment the payment floor was checked against
    /// ([`Self::validate_settlement_cumulative`]): if a poll raised it since, the receipt is refused
    /// (retryable), so a consumer can't pay the lower count while it fetches more (review round 4
    /// S4-7).
    fn check_and_consume_commitment(
        &self,
        p: &openhydra_protocol::receipts::ReceiptPayload,
        source_peer: &str,
        floor_tokens: Option<u64>,
    ) -> Result<(), String> {
        let consumer_peer = self.net.peer_id_from_ed25519_pubkey(p.consumer.as_bytes())?;
        // The streams lock first, as a poll takes them (see `commit_fetched`): a stream settled here is
        // closed in the same step, so no later poll can open a new commitment for it, and it stops
        // generating (its consumer has what it is paying for).
        let mut streams = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        let mut map = self.serve_commitments.lock().unwrap_or_else(|e| e.into_inner());
        self.note_defaults(prune_expired_commitments(&mut map, now_unix_ms()), now_unix_ms());
        if map.get(&p.nonce).map(|c| c.tokens) != floor_tokens {
            return Err("the serve's count changed while this receipt was checked; retry".into());
        }
        validate_and_consume_commitment(
            &mut map,
            &p.nonce,
            &p.model_id,
            p.tokens,
            p.ts_unix_ms,
            now_unix_ms(),
            &consumer_peer,
            source_peer,
        )?;
        if streams.get(&p.nonce).is_some_and(|b| b.reply_to == source_peer) {
            streams.remove(&p.nonce);
        }
        Ok(())
    }

    /// The `(consumer, model)` key for the provider-side settled-cumulative map (review F2), scoped to
    /// the deployment paying receipts settle on: each deployment's escrow starts from nothing, so a
    /// running total built under one must not carry over to another (the first claim there would
    /// re-authorize the whole history).
    /// On Base, also by the wallet that signs the pair's claims (`wallet`): on-chain, what was paid
    /// so far is kept per wallet, so a new wallet's running total starts from nothing there, and must
    /// here too, or its first claim would pay the old wallet's history again.
    fn settled_key(&self, p: &openhydra_protocol::receipts::ReceiptPayload, wallet: Option<[u8; 20]>) -> String {
        let key = openhydra_protocol::verify::reputation_key(&hex::encode(p.consumer.as_bytes()), &p.model_id);
        match (&self.settlement_chain, wallet) {
            (Some(chain), Some(w)) => format!("{key}@{}@0x{}", chain.fingerprint(), hex::encode(w)),
            (Some(chain), None) => format!("{key}@{}", chain.fingerprint()),
            (None, _) => key,
        }
    }

    /// The wallet the serve under `nonce` was requested with, while its commitment is open.
    fn committed_wallet(&self, nonce: &[u8; 16]) -> Option<[u8; 20]> {
        self.serve_commitments.lock().unwrap_or_else(|e| e.into_inner()).get(nonce).and_then(|c| c.wallet)
    }

    /// The receipt must come from its consumer: the peer its key derives, authenticated as the sender.
    fn check_sender(&self, p: &openhydra_protocol::receipts::ReceiptPayload, source_peer: &str) -> Result<(), String> {
        let consumer_peer = self.net.peer_id_from_ed25519_pubkey(p.consumer.as_bytes())?;
        if consumer_peer != source_peer {
            return Err("receipt is not from the consumer that signed it".into());
        }
        Ok(())
    }

    /// Review F2: validate a receipt's `cumulative_amount` against the last one we co-signed for this
    /// `(consumer, model)` **before** counter-signing — monotonic, and (when a peg is configured)
    /// above the token floor, so a consumer can't under-sign or replay a lower amount and have us
    /// accept it. Read-only (the accepted value is recorded only after a successful co-sign). A
    /// `None` cumulative (legacy / crypto-rail-off receipt) always passes.
    /// The completion tokens we recorded serving under this receipt's nonce (our own count), if
    /// the commitment is still open. Read without consuming it.
    fn committed_tokens(&self, nonce: &[u8; 16]) -> Option<u64> {
        self.serve_commitments.lock().unwrap_or_else(|e| e.into_inner()).get(nonce).map(|c| c.tokens)
    }

    /// On success, the commitment the floor was taken from (`None`: there was none).
    fn validate_settlement_cumulative(
        &self,
        p: &openhydra_protocol::receipts::ReceiptPayload,
        wallet: Option<[u8; 20]>,
    ) -> Result<Option<u64>, BindRejection> {
        // v5 denomination binding: reject a crypto-rail receipt whose declared asset/peg we never
        // agreed to, before `check_cumulative` and before the serve-commitment nonce is consumed.
        check_settlement_denomination(
            p.cumulative_amount,
            p.settlement_asset,
            p.peg_micros_per_credit,
            self.settlement_peg,
        )?;
        let key = self.settled_key(p, wallet);
        let last = self
            .settled_cumulative
            .lock()
            .ok()
            .and_then(|m| m.get(&key).copied())
            .unwrap_or(0);
        // The floor is what we served, by our own count: the receipt's `tokens` and its
        // completion/prompt split are the consumer's to fill in, so a floor built from them could
        // be talked down to zero. Weighted like the consumer's own step (blended rate, no split).
        // No open commitment → no floor here; the commitment check then rejects the receipt.
        let committed = self.committed_tokens(&p.nonce);
        let units = settlement_floor_units(committed, p.tokens);
        openhydra_protocol::payout::check_cumulative(last, p.cumulative_amount, units, self.settlement_peg)
            .map_err(|e| {
                // A consumer behind our high-water (a co-sign reply it never got, a voucher it lost)
                // would be refused on every receipt from here on: send it the receipt that set the
                // high-water, which it signed, so it can sign on top of it.
                // On a settlement chain its claim goes with it: the claim is what shows the consumer
                // the receipt was signed for this deployment.
                let latest = self.settled_receipts.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned();
                match (e, latest) {
                    (_, Some(r)) if r.payload.cumulative_amount == Some(last) => {
                        let claim = self
                            .settled_claims
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .get(&key)
                            .filter(|k| k.cumulative == last)
                            .map(|k| crate::receipt::ClaimSig { expires_at: k.expires_at, sig: k.sig.clone() });
                        BindRejection::Behind(Box::new(crate::receipt::LatestReceipt { receipt: r, claim }))
                    }
                    (openhydra_protocol::payout::CumulativeError::NonMonotonic, _) => {
                        "cumulative amount is non-monotonic".into()
                    }
                    (openhydra_protocol::payout::CumulativeError::BelowFloor, _) => {
                        "cumulative amount below the floor for tokens served".into()
                    }
                }
            })
            .map(|()| committed)
    }

    /// Record the co-signed cumulative for this `(consumer, model)` after a successful co-sign
    /// (review F2). Monotonic `max`, so a concurrent or out-of-order co-sign can't lower it;
    /// best-effort persisted so a restart can't accept a lower/replayed cumulative.
    /// On a settlement chain, a paying receipt must carry the consumer's valid on-chain claim for it.
    /// Returns the claim to keep (`None` off-chain). On Base it must be signed by the wallet the serve
    /// was requested with, and its running total is that wallet's own ([`Self::settled_key`]).
    fn check_settlement_claim(
        &self,
        p: &openhydra_protocol::receipts::ReceiptPayload,
        claim: Option<&crate::receipt::ClaimSig>,
    ) -> Result<Option<KeptClaim>, String> {
        let (Some(chain), Some(cumulative)) = (&self.settlement_chain, p.cumulative_amount) else {
            return Ok(None);
        };
        let c = claim.ok_or("this provider settles on-chain: the receipt carries no claim")?;
        let settlement = crate::receipt::claim_for(p, c.expires_at).ok_or("no cumulative")?;
        let signer = openhydra_protocol::settlement::verify_claim(chain, &settlement, &c.sig, now_unix_ms() / 1000)
            .map_err(|e| format!("the receipt's on-chain claim is not valid here: {e:?}"))?;
        let signer = match signer {
            openhydra_protocol::settlement::ClaimSigner::Evm(addr) => Some(addr),
            openhydra_protocol::settlement::ClaimSigner::Solana => None,
        };
        if let Some(signer) = signer {
            match self.committed_wallet(&p.nonce) {
                Some(w) if w == signer => {}
                Some(w) => {
                    return Err(format!(
                        "the claim is signed by wallet 0x{}, not 0x{} the serve was requested with",
                        hex::encode(signer),
                        hex::encode(w)
                    ))
                }
                None => return Err("the serve named no wallet for this claim".into()),
            }
        }
        Ok(Some(KeptClaim { cumulative, expires_at: c.expires_at, signer, sig: c.sig.clone() }))
    }

    fn record_settlement_cumulative(
        &self,
        receipt: &openhydra_protocol::receipts::CoSignedReceipt,
        claim: Option<&KeptClaim>,
    ) {
        let p = &receipt.payload;
        let Some(cumulative) = p.cumulative_amount else {
            return;
        };
        let key = self.settled_key(p, claim.and_then(|c| c.signer));
        let raised = {
            let mut map = match self.settled_cumulative.lock() {
                Ok(m) => m,
                Err(_) => return,
            };
            let e = map.entry(key.clone()).or_insert(0);
            let raised = cumulative >= *e;
            *e = (*e).max(cumulative);
            raised
        };
        // Monotonic `max`: only a receipt at the new high-water replaces the kept one.
        if !raised {
            return;
        }
        self.settled_receipts.lock().unwrap_or_else(|e| e.into_inner()).insert(key.clone(), receipt.clone());
        // A verified claim replaces the kept one; a receipt without one leaves it (still settleable).
        if let Some(c) = claim {
            tracing::debug!(consumer = %hex::encode(p.consumer.as_bytes()), provider = %hex::encode(p.provider.as_bytes()),
                model = %p.model_id, cumulative, expires_at = c.expires_at, sig = %hex::encode(&c.sig),
                "kept the on-chain claim");
            self.settled_claims.lock().unwrap_or_else(|e| e.into_inner()).insert(key.clone(), c.clone());
        }
        if let Some(store) = &self.store {
            let blob = claim.map(KeptClaim::to_bytes);
            if let Err(e) = store.put_provider_settled_receipt(&key, cumulative, receipt, blob.as_deref()) {
                eprintln!("openhydra-agent: settled-cumulative persist failed: {e}");
            }
        }
    }

    /// Attach a ledger so accepted co-signed receipts are persisted (M2.3), and rehydrate
    /// the give/take credit map from it so throttling survives a restart.
    pub fn with_store(self, store: Store) -> Self {
        if let Ok(mut map) = self.credit.lock() {
            if let Err(e) = store.load_credit_into_memory(&mut map) {
                eprintln!("openhydra-agent: could not rehydrate credit from store: {e}");
            }
        }
        // Review F2: rehydrate the last co-signed cumulative per (consumer, model) so a restart can't
        // accept a lower/replayed cumulative than one already co-signed.
        if let Ok(mut map) = self.settled_cumulative.lock() {
            match store.load_provider_settled_into_memory(&mut map) {
                Ok(0) => {}
                Ok(quarantined) => eprintln!(
                    "openhydra-agent: quarantined {quarantined} corrupt settled-cumulative row(s) on rehydrate \
                     (fail-closed at max high-water until the row is fixed); kept the rest"
                ),
                Err(e) => eprintln!("openhydra-agent: could not rehydrate settled cumulatives from store: {e}"),
            }
        }
        if let Ok(mut map) = self.settled_receipts.lock() {
            match store.load_provider_settled_receipts_into_memory(&mut map) {
                Ok(0) => {}
                Ok(skipped) => eprintln!("openhydra-agent: skipped {skipped} undecodable settled receipt(s) on rehydrate"),
                Err(e) => eprintln!("openhydra-agent: could not rehydrate settled receipts from store: {e}"),
            }
        }
        if let Ok(mut map) = self.settled_claims.lock() {
            let mut raw = HashMap::new();
            match store.load_provider_settled_claims_into_memory(&mut raw) {
                Ok(()) => {
                    let total = raw.len();
                    map.extend(raw.into_iter().filter_map(|(k, b)| KeptClaim::from_bytes(&b).map(|c| (k, c))));
                    if map.len() < total {
                        eprintln!("openhydra-agent: skipped {} undecodable settled claim(s) on rehydrate", total - map.len());
                    }
                }
                Err(e) => eprintln!("openhydra-agent: could not rehydrate settled claims from store: {e}"),
            }
        }
        Self { store: Some(store), ..self }
    }

    /// Accrue a consumer's give/take after it co-signs a receipt: it **consumed**
    /// `tokens` from us (M2.3). Keyed by the consumer's libp2p id (derived from the
    /// receipt's ed25519 pubkey), so it matches the `reply_to` seen at serve time. The
    /// snapshot is flushed durably. Best-effort — never affects the reply.
    fn record_consumption(&self, accepted: &CoSignedReceipt) {
        let now = now_unix_ms();
        let consumer_id = match self
            .net
            .peer_id_from_ed25519_pubkey(accepted.payload.consumer.as_bytes())
        {
            Ok(id) => id,
            Err(_) => return,
        };
        // Credit-tiering: the cost-weighted "credits earned" is weighted by the model the provider
        // ACTUALLY served — its own validated engine **handle** (`payload.model_id`, bound to the
        // serve commitment) — NOT the consumer-supplied `canonical_model_id` (which no commitment
        // check validates: a malicious consumer could downgrade it to underpay us — review H1/H3).
        // The handle-implied tier is conservative (assumes cheapest quant) and is the honest ceiling
        // until model-authenticity fingerprinting lands. Uses the signed completion split if present.
        let earned = receipt_credits(accepted);
        if let Some(stats) = &self.stats {
            stats.add_credits_earned(earned);
        }
        // Give/take throttle = bandwidth priority in RAW tokens (review H2: the throttle constants
        // are token-scaled; cost-weighting them truncated earns and over-throttled consumers).
        let snapshot = {
            let mut map = match self.credit.lock() {
                Ok(m) => m,
                Err(_) => return,
            };
            let acct = map.entry(consumer_id.clone()).or_insert_with(|| CreditAccount::new(now));
            acct.record_consumed(accepted.payload.tokens, now);
            acct.to_bytes()
        };
        if let Some(store) = &self.store {
            if let Err(e) = store.put_credit(&consumer_id, &snapshot) {
                eprintln!("openhydra-agent: credit persist failed: {e}");
            }
        }
    }

    /// The current serve-rate cap in `[credit::RATE_FLOOR, 1.0]` for a consumer (by its
    /// libp2p id), from its give/take balance (M2.3). `1.0` when we hold no record (the
    /// starter grant). The throttle that *consults* this lands with the provider
    /// concurrency model (a per-request delay in today's serial loop would head-of-line
    /// block other consumers — see the M2.3 increment-2 note).
    pub fn consumer_rate_cap(&self, consumer_libp2p_id: &str) -> f64 {
        let now = now_unix_ms();
        self.credit
            .lock()
            .ok()
            .and_then(|m| m.get(consumer_libp2p_id).map(|a| a.rate_cap(now)))
            .unwrap_or(1.0)
    }

    /// Snapshot the provider's take-side economy for the status endpoint: per-consumer
    /// (libp2p-keyed) give/take balance and the serve-rate cap we currently apply to each.
    /// The provider holds no reputation of its own (that's the consumers' view of it), so the
    /// reputation list is always empty here. Pure read of the credit map.
    pub fn economy_snapshot(&self) -> (Vec<crate::status::RepEntry>, Vec<crate::status::CreditEntry>) {
        let now = now_unix_ms();
        let credit = self
            .credit
            .lock()
            .map(|m| {
                m.iter()
                    .map(|(id, a)| crate::status::CreditEntry {
                        libp2p_peer_id: id.clone(),
                        balance: (a.balance(now) * 10.0).round() / 10.0,
                        rate_cap: Some((a.rate_cap(now) * 100.0).round() / 100.0),
                    })
                    .collect()
            })
            .unwrap_or_default();
        (Vec::new(), credit)
    }

    /// M2.3 **enforcement**: before serving, slow a leecher proportionally to its give/take
    /// deficit — *priority, not access* (throttle, never block). Only `SERVE_REQUEST`s are
    /// throttled; a contributor (`rate_cap >= 1.0` → multiplier `0`) and every non-serve
    /// method pass straight through.
    ///
    /// Runs on a worker thread (post-pool, so the delay never blocks the poll loop), and is
    /// **budget-capped**: it only sleeps while fewer than `max_concurrency - 1` workers are
    /// already throttling, so at least one worker always stays free to serve immediately.
    /// A flood of leechers therefore can't put the whole pool to sleep and stall an arriving
    /// contributor — the soft throttle simply stops biting once the budget is spent.
    fn maybe_throttle(&self, req: Option<&ServeRequest>, max_concurrency: usize) {
        // Receipts, unknown methods, and unparseable serves are never throttled (the last
        // falls through to dispatch's error frame). F-C5: `req` is decoded once upstream.
        let Some(req) = req else { return };
        let mult = throttle_multiplier(self.consumer_rate_cap(&req.reply_to));
        if mult <= 0.0 {
            return; // contributor — full speed
        }
        // Reserve ≥1 non-throttling worker: only sleep if we are not the one that would
        // exhaust the pool's throttle budget.
        let already = self.throttling.fetch_add(1, Ordering::SeqCst);
        if already + 1 < max_concurrency {
            std::thread::sleep(BASE_THROTTLE.mul_f64(mult));
        }
        self.throttling.fetch_sub(1, Ordering::SeqCst);
    }

    /// Send each shared text model one 1-token request, so the engine is warm when the first
    /// request from the network comes (see [`warm_up_worthwhile`]). Returns how many answered.
    /// Blocks for as long as the engine takes (callers bound their wait), but starts no model
    /// after `deadline`: a load then could push out one the operator is using (review 2026-10-29).
    pub fn warm_up_engine(&self, deadline: std::time::Instant) -> usize {
        let engine = self.adapter.engine_name();
        let Ok(models) = self.adapter.detect_models() else { return 0 };
        let policy = self.policy.snapshot();
        let mut warmed = 0;
        for m in models
            .iter()
            .filter(|m| policy.is_shared(&m.engine_ref) && warm_up_worthwhile(engine, m))
            .take(MAX_WARM_UP_MODELS)
        {
            if std::time::Instant::now() >= deadline {
                break;
            }
            let request = crate::adapter::InferenceRequest {
                model_ref: m.engine_ref.clone(),
                messages: vec![crate::adapter::ChatMessage::new("user", "Hi")],
                max_tokens: Some(1),
                temperature: Some(0.0),
                tools: Vec::new(),
                think: None,
                seed: None,
                stop: Default::default(),
            };
            let started = std::time::Instant::now();
            match self.adapter.serve_stream(&request, &mut |_| {}) {
                Ok(_) => {
                    warmed += 1;
                    eprintln!("openhydra-agent: warmed up {} in {:.1}s", m.engine_ref, started.elapsed().as_secs_f64());
                }
                Err(e) => eprintln!("openhydra-agent: warm-up of {} failed ({e}); announcing anyway", m.engine_ref),
            }
        }
        warmed
    }

    /// Re-read the share-policy file if it changed (the watcher only starts with the serve loop).
    pub fn reload_share_policy(&self) -> bool {
        self.policy.reload_if_changed()
    }

    /// The models this provider serves to the private swarm `swarm_public_key` (private swarms v2):
    /// shared, Private, and bound to that swarm; an unbound Private model only when the swarm is this
    /// node's own (`owned`), as the serve gate allows. Their network names, for the swarm's adverts.
    pub fn swarm_models(&self, swarm_public_key: &str, owned: bool) -> Vec<String> {
        let swarm = swarm_public_key.to_ascii_lowercase();
        let detected = self.detected.lock().unwrap_or_else(|e| e.into_inner());
        let names = self.public_names.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut out: Vec<String> = detected
            .keys()
            .filter(|e| self.policy.is_shared(e) && self.policy.scope_of(e) == crate::share_policy::Scope::Private)
            .filter(|e| match self.policy.swarms_of(e) {
                Some(set) => set.contains(&swarm),
                None => owned,
            })
            .map(|e| names.public(e).to_string())
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// How many detected models this provider shares at any reach (Global, Private or Device): what
    /// it serves, announced or not.
    pub fn shared_model_count(&self) -> usize {
        let detected = self.detected.lock().unwrap_or_else(|e| e.into_inner());
        detected.keys().filter(|e| self.policy.is_shared(e)).count()
    }

    /// Detect the engine's models and announce a record for each. Returns how many were
    /// announced.
    ///
    /// Detect + announce the shared models and publish the status view. Serialized against a
    /// concurrent watcher/poll announce (blocking) — used by the startup announce and the
    /// filesystem-watcher thread (blocking on the poll thread's serve loop is fine).
    pub fn announce_models(&self) -> Result<usize, AdapterError> {
        let _serialize = self.announce_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.announce_models_inner()
    }

    /// The poll loop's announce: yields to an in-flight announce (the watcher's) via `try_lock`
    /// instead of blocking the serve loop. `None` = skipped because an announce is already running
    /// (it's publishing the fresh policy, so this tick has nothing to add).
    fn announce_models_polled(&self) -> Option<Result<usize, AdapterError>> {
        match self.announce_lock.try_lock() {
            Ok(_g) => Some(self.announce_models_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let _g = e.into_inner();
                Some(self.announce_models_inner())
            }
        }
    }

    fn announce_models_inner(&self) -> Result<usize, AdapterError> {
        let mut models = self.adapter.detect_models()?;
        // Snapshot the policy ONCE so the loop filter and the published view see one consistent
        // policy (also the source for `shared_models` below).
        let policy = self.policy.snapshot();
        // The weights digest log-prob references are matched to, for engines whose adapter reveals
        // where the weights are but not their digest (LM Studio): hashed in the background (cached)
        // and only for the models actually shared — never for everything an engine has on disk.
        if self.prompt_scoring {
            for m in models.iter_mut().filter(|m| m.weight_digest.is_empty() && policy.announce_globally(&m.engine_ref)) {
                if let Some(path) = self.adapter.weights_path(&m.engine_ref) {
                    m.weight_digest = crate::weights::weights_digest(&path);
                }
            }
        }
        *self.detected.lock().unwrap_or_else(|e| e.into_inner()) =
            models.iter().map(|m| (m.engine_ref.clone(), m.clone())).collect();
        // The network name of every detected model (shared or not: a private model is reached by its
        // public name too, from a card or a swarm member).
        let names = PublicNames::from_engine_refs(models.iter().map(|m| m.engine_ref.as_str()));
        *self.public_names.lock().unwrap_or_else(|e| e.into_inner()) = names.clone();
        // M6: the FULL intended global-announce set this pass (policy ∩ detected ∩ globally-shared),
        // computed up-front so it's independent of where the announce loop below might break on a
        // network error — a still-intended model we simply didn't *reach* must not look "withdrawn".
        // This is the diff basis for the tombstones published at the end. M1: this is the
        // *global-announce* set (`announce_globally`), not merely `is_shared` — a `private`/`device`
        // model is still served when reached (the serve gate stays `is_shared`) but is never
        // published to global discovery, so it must not appear here or get an advert/tombstone.
        // Kept in public names: the tombstones below withdraw what the network knows.
        let desired: BTreeSet<String> = models
            .iter()
            .filter(|m| policy.announce_globally(&m.engine_ref))
            .map(|m| names.public(&m.engine_ref).to_string())
            .collect();
        let mut announced: Vec<String> = Vec::new();
        let mut outcome: Result<(), AdapterError> = Ok(());
        for model in &models {
            // Global-announce gate (M1): publish an advert only for a model whose scope is `global`
            // and whose Global publish is consented. There is NO grandfather — a legacy file keeps
            // announcing only because `SharePolicy::load` materialises a consent record on migration.
            // `private`/`device` models are skipped here but still served if reached — the serve
            // path enforces `is_shared`, the security boundary; this is discovery hygiene.
            if !policy.announce_globally(&model.engine_ref) {
                continue;
            }
            // Load rides each serve's final frame (fresh, for the consumers it served) and the
            // advert (up to one re-announce old), for operators and the app to see. Gateways don't
            // rank on the advert's figures: they are the provider's own unchecked claims.
            let mut record = build_peer_record(
                model,
                names.public(&model.engine_ref),
                self.net.openhydra_peer_id(),
                self.net.libp2p_peer_id(),
                self.net.public_key_hex(),
                &self.host,
                self.port,
            );
            self.advert_load().apply(&mut record);
            if let Err(e) = self.net.announce(record) {
                outcome = Err(AdapterError::Http(format!("announce: {e}")));
                break;
            }
            announced.push(model.engine_ref.clone());
        }
        // Publish the status view for the UI (L6): the `shared_models` = the loaded policy's *intent*
        // (independent of whether the network announce succeeded), and `announced_models` = the subset
        // actually announced this pass — published even on a mid-loop announce error, so the UI can
        // reconcile the toggle and honestly show an un-announceable model as "pending" rather than
        // bouncing. Returns the announce error (if any) after publishing.
        let count = announced.len();
        if let Some(stats) = &self.stats {
            stats.publish_share(crate::share_policy::ShareStatusView {
                share_mode: policy.mode,
                shared_models: policy.models.iter().cloned().collect(),
                announced_models: announced,
                public_ids: names.renamed().clone(),
            });
        }
        // M6: publish a per-model tombstone for every model no longer intended (the operator
        // un-shared it, or it vanished from the engine for good), so consumers evict just that
        // `(peer, model)` entry immediately instead of on the ~300s TTL. F2: re-publish it over the
        // next few passes ([`plan_withdrawals`]) so a briefly-unmeshed consumer still gets it,
        // cancelling on re-share. Finding 2: the diff basis is the grace-adjusted `effective` set
        // ([`apply_absence_grace`]), so a transient detection blip is NOT tombstoned. Best-effort and
        // outcome-independent: a withdraw publish error is logged, never fatal, and the model would
        // still expire on the old TTL. `effective` is stored as the new baseline regardless of the
        // announce outcome so the next pass diffs against true intent.
        {
            let mut last = self.last_announced.lock().unwrap_or_else(|e| e.into_inner());
            let mut pending = self.pending_withdrawals.lock().unwrap_or_else(|e| e.into_inner());
            let mut absence = self.absence_streak.lock().unwrap_or_else(|e| e.into_inner());
            // Finding 2: damp a transient detection blip. A model dropped from `desired` because it
            // VANISHED from detection (a possible `auto`-mode partial-`Ok`) is held in `effective` for
            // a short grace so it isn't tombstoned; a model dropped because the POLICY changed (still
            // detected, no longer announceable) is withdrawn at once. Diff/baseline against `effective`.
            let detected: BTreeSet<String> = models.iter().map(|m| names.public(&m.engine_ref).to_string()).collect();
            let effective = apply_absence_grace(
                &last,
                &desired,
                &detected,
                &mut absence,
                WITHDRAW_ABSENCE_GRACE_PASSES,
            );
            for model in plan_withdrawals(&last, &effective, &mut pending, WITHDRAW_REPUBLISH_PASSES) {
                if let Err(e) = self.net.withdraw_model(model.clone()) {
                    eprintln!("openhydra-agent: MODEL_WITHDRAWN for {model} failed: {e}");
                }
            }
            *last = effective;
        }
        outcome.map(|()| count)
    }

    /// Blocking serve loop: poll inbound requests, serve them, reply, and **periodically
    /// re-announce** our models. Runs until the process exits (call on a dedicated thread).
    ///
    /// Polls in `poll_timeout` slices so it stays responsive; a failed reply is
    /// logged-by-return and the loop continues. Every `reannounce_every` it re-publishes
    /// the DHT records: the bootstrap relays expire provider records on a short TTL
    /// (300s today), and the very first announce at startup can race an empty routing
    /// table — so a one-shot announce silently vanishes. Re-announcing on an interval
    /// shorter than the TTL keeps the node discoverable.
    /// `max_concurrency` bounds in-flight serves: the poll loop hands each request to a
    /// [`WorkerPool`] of that many threads instead of serving inline, so a long generation
    /// (or an M2.3 throttle delay) on one request no longer blocks the others. Re-announce
    /// still runs on the poll thread between polls.
    /// R6/B2: block on a filesystem watcher and reload+re-announce the share policy the instant the
    /// file changes (a desktop toggle), rather than waiting out the poll tick. The poll loop's
    /// periodic `reload_if_changed` remains the portable fallback, so a watcher init/watch failure —
    /// or a missed event on a flaky filesystem — is non-fatal. No-op for a static policy.
    fn watch_policy_file(self: Arc<Self>)
    where
        A: Send + Sync + 'static,
    {
        use notify::{Config, RecommendedWatcher, RecursiveMode, Watcher};
        let Some(path) = self.policy.watched_path() else { return };
        let Some(dir) = path.parent().map(|p| p.to_path_buf()) else { return };
        let (tx, rx) = std::sync::mpsc::channel();
        let mut watcher = match RecommendedWatcher::new(tx, Config::default()) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("openhydra-agent: share-policy watcher init failed ({e}) — using the poll fallback");
                return;
            }
        };
        // Watch the PARENT dir (non-recursive): the desktop writes atomically (temp → rename), so the
        // file's inode changes and watching it directly would miss the rename — the dir sees it.
        if let Err(e) = watcher.watch(&dir, RecursiveMode::NonRecursive) {
            eprintln!("openhydra-agent: share-policy watch({}) failed ({e}) — using the poll fallback", dir.display());
            return;
        }
        eprintln!("openhydra-agent: watching {} for share-policy changes (event-driven reload)", path.display());
        for res in rx {
            match res {
                // React only to events touching OUR file (not siblings like the ledger). Match by
                // FILE NAME, not full path: we watch a single dir, and FSEvents (macOS) may report a
                // canonicalized/firmlinked path (/System/Volumes/Data/…, /private/var vs /var) that
                // wouldn't byte-equal the configured path — a file-name match is immune to that and
                // still excludes the `.json.tmp` write. `announce_models` is serialized (announce_lock)
                // and `reload_if_changed` is atomic (reload_lock) + mtime-deduped, so a coincident
                // poll-loop reload/announce can't double-announce.
                Ok(event) if event.paths.iter().any(|p| p.file_name() == path.file_name()) => {
                    if self.policy.reload_if_changed() {
                        eprintln!("openhydra-agent: share policy changed (watcher) — re-announcing");
                        if let Err(e) = self.announce_models() {
                            eprintln!("openhydra-agent: re-announce after policy change failed: {e}");
                        }
                    }
                }
                Ok(_) => {}
                Err(e) => eprintln!("openhydra-agent: share-policy watch error: {e}"),
            }
        }
    }

    /// The network generation and "Announce now" request count now: take it just before the first
    /// announce and hand it to [`Self::run_inbound_since`], so whatever arrives while that announce
    /// runs is still owed one (see [`AnnounceMark`]).
    pub fn announce_mark(&self) -> AnnounceMark {
        AnnounceMark {
            generation: self.net.network_generation(),
            requests: self.stats.as_ref().map_or(0, |s| s.announce_requests.requested()),
        }
    }

    /// [`Self::run_inbound_since`] from now, for a provider that hasn't announced yet.
    pub fn run_inbound(
        self: Arc<Self>,
        poll_timeout: std::time::Duration,
        reannounce_every: std::time::Duration,
        max_concurrency: usize,
    ) -> !
    where
        A: Send + Sync + 'static,
    {
        let mark = self.announce_mark();
        self.run_inbound_since(mark, poll_timeout, reannounce_every, max_concurrency)
    }

    /// Serve inbound requests forever, re-announcing on schedule, on a policy or network change,
    /// and on "Announce now". `since` is the [`AnnounceMark`] taken before the last announce made
    /// before this (the first one): a bump or request after it is re-announced at once.
    pub fn run_inbound_since(
        self: Arc<Self>,
        since: AnnounceMark,
        poll_timeout: std::time::Duration,
        reannounce_every: std::time::Duration,
        max_concurrency: usize,
    ) -> !
    where
        A: Send + Sync + 'static,
    {
        // An engine that runs one request at a time gets one serve worker and no queue: a serve
        // that arrives while it's busy is shed at once (its consumer fails over) rather than waiting
        // behind it until the consumer times out. Its challenges (log-prob scoring, model info,
        // attestation) get their own workers so they never wait behind a generation either.
        let exclusive = self.adapter.one_request_at_a_time();
        // The serve workers there really are. With one, the leecher throttle never sleeps (it would
        // hold the only worker while every other serve is shed): such an engine serves leechers at
        // full priority.
        let max_concurrency = if exclusive { 1 } else { max_concurrency };
        self.serve_slots.store(u32::try_from(max_concurrency.max(1)).unwrap_or(u32::MAX), Ordering::SeqCst);
        let pool = if exclusive { WorkerPool::with_queue(1, 0) } else { WorkerPool::new(max_concurrency) };
        let challenge_pool = exclusive.then(|| WorkerPool::new(CONTROL_WORKERS));
        let control_pool = WorkerPool::new(CONTROL_WORKERS);
        let receipt_pool = WorkerPool::new(CONTROL_WORKERS);
        // R6/B2: event-driven share-policy reload. Spawn a filesystem watcher so a desktop toggle
        // applies in ~ms; the poll loop below keeps its periodic `reload_if_changed` as the portable
        // fallback (missed events / flaky-FS platforms). No-op for a static `--share-models` policy.
        {
            let watcher = Arc::clone(&self);
            std::thread::spawn(move || watcher.watch_policy_file());
        }
        // Held stream polls whose hold ran out are answered from here (long-poll). Ends with the
        // provider.
        {
            let provider = Arc::downgrade(&self);
            std::thread::spawn(move || loop {
                let Some(p) = provider.upgrade() else { break };
                // Until the soonest held poll falls due (a frame can bring it forward, #3), at most
                // HELD_SWEEP_EVERY.
                {
                    let held = p.held_polls.lock().unwrap_or_else(|e| e.into_inner());
                    let wait = held
                        .next_due()
                        .map_or(HELD_SWEEP_EVERY, |t| t.saturating_duration_since(std::time::Instant::now()))
                        .min(HELD_SWEEP_EVERY);
                    if !wait.is_zero() {
                        drop(p.held_wake.wait_timeout(held, wait).unwrap_or_else(|e| e.into_inner()));
                    }
                }
                p.answer_due_held_polls();
            });
        }
        // When the last *regular* announcement went out (see `reannounce_due`).
        let mut last_announce = std::time::Instant::now();
        // #42: track the network generation. The event loop bumps it whenever it
        // rebuilds connectivity after a network change (roam / wake / interface
        // up-down); when it advances we re-announce immediately so the DHT record
        // carries the new relay addresses under the same pinned PeerId, instead
        // of waiting out the periodic `reannounce_every` interval.
        // From the mark taken before the first announce, not from now (adversarial review 29 Nov).
        let mut network_announce = NetworkAnnounce::new(since);
        // The first announce (made before this loop) counts for "Announce now"'s minimum interval.
        if let Some(stats) = &self.stats {
            stats.announce_requests.announced(std::time::Instant::now());
        }
        loop {
            if let Some((request_id, source_peer, data)) = self.net.poll_inbound(poll_timeout) {
                // What a consumer writes on its push stream after the open (#4): acknowledgements
                // only, never answered.
                if openhydra_network::push::is_push_message_id(&request_id) {
                    if data.first() == Some(&STREAM_ACK) {
                        let provider = Arc::clone(&self);
                        let _ = control_pool.submit(move || provider.handle_stream_ack(&request_id, &source_peer, &data[1..]));
                    }
                    continue;
                }
                // A push stream opens a stream, nothing else.
                if openhydra_network::push::is_push_id(&request_id) && data.first() != Some(&SERVE_STREAM) {
                    self.net.end_push(&request_id);
                    continue;
                }
                // P1 streaming: a SERVE_STREAM job acks early then keeps running to generate, so
                // it needs its own body (it responds itself, mid-job, rather than returning one
                // buffered blob). Everything else (SERVE_REQUEST / FETCH_RESULT / FETCH_CHUNKS /
                // receipts) takes the generic dispatch path below.
                if data.first() == Some(&SERVE_STREAM) {
                    let provider = Arc::clone(&self);
                    let shed_id = request_id.clone();
                    // F1: `source_peer` is the libp2p-authenticated sender — bound against the
                    // request's `reply_to` inside the job so a peer can't attribute streams to
                    // (and evict) a victim via a spoofed `reply_to`.
                    let src = source_peer.clone();
                    let queued = std::time::Instant::now();
                    let waiting = QueuedServe::start(&self.queued_serves);
                    let accepted = pool.submit(move || {
                        drop(waiting);
                        // Its consumer gave up waiting for the open while it queued: generating now
                        // would be for nobody.
                        if queued.elapsed() > STREAM_OPEN_STALE {
                            provider.reply(request_id, FetchChunksResponse::Overloaded.encode());
                            return;
                        }
                        provider.run_stream_job(request_id, src, data, max_concurrency, queued);
                    });
                    if !accepted {
                        // A3: pool full → shed at submit. No buffer was created (begin runs inside
                        // the job), so there's no orphan `Generating` stream. The consumer fails
                        // over to another provider on the explicit `Overloaded` ack.
                        self.reply(shed_id, FetchChunksResponse::Overloaded.encode());
                    }
                    continue;
                }
                // A poll that asks to be held (long-poll) answers itself, now or when its stream
                // has something new: on a control worker only for as long as it takes to look.
                if data.first() == Some(&FETCH_CHUNKS) && data.len() == 1 + 24 {
                    let provider = Arc::clone(&self);
                    let shed_id = request_id.clone();
                    let src = source_peer.clone();
                    let accepted = control_pool.submit(move || provider.handle_held_fetch_chunks(request_id, &src, &data[1..]));
                    if !accepted {
                        let _ = self.net.respond(shed_id, FetchChunksResponse::Overloaded.encode());
                    }
                    continue;
                }
                // Serve off the poll thread so the loop can keep accepting requests and a
                // slow one doesn't head-of-line-block the rest.
                let provider = Arc::clone(&self);
                let shed_id = request_id.clone();
                let is_attest = data.first() == Some(&ATTEST_CHALLENGE);
                let is_score = matches!(data.first(), Some(&PROMPT_SCORE_CHALLENGE) | Some(&MODEL_INFO_REQUEST));
                let is_stream_poll = matches!(data.first(), Some(&FETCH_CHUNKS) | Some(&STREAM_CLOSE));
                let is_fetch = data.first() == Some(&FETCH_RESULT);
                // Polls, closes, fetches and receipts are quick and must never wait behind
                // generations (each stream holds a serve worker while it generates): they have their
                // own small pool (round 8 G8-1).
                let target = if matches!(data.first(), Some(&RECEIPT_REQUEST) | Some(&RECEIPT_BATCH)) {
                    // Receipts sign and write the store: their own workers, so they never hold up
                    // polls (round 9 B9-2).
                    &receipt_pool
                } else if is_control_message(data.first().copied()) {
                    &control_pool
                } else if let (Some(challenges), true) = (challenge_pool.as_ref(), is_score || is_attest) {
                    challenges
                } else {
                    &pool
                };
                // A serve request waits for a serve worker; counted in the load serves report.
                let waiting = (std::ptr::eq(target, &pool) && data.first() == Some(&SERVE_REQUEST))
                    .then(|| QueuedServe::start(&self.queued_serves));
                let accepted = target.submit(move || {
                    drop(waiting);
                    // F-C5: decode the serve request ONCE here and thread it through
                    // throttle / AUP / dispatch, instead of each re-decoding the (possibly
                    // large) prompt. `None` for non-serve or unparseable frames.
                    let parsed: Option<ServeRequest> = if data.first() == Some(&SERVE_REQUEST) {
                        ServeRequest::decode(&data[1..]).ok()
                    } else {
                        None
                    };
                    let parsed_nonce = parsed.as_ref().map(|r| r.nonce);
                    // M2.3: throttle a leecher first (off the poll thread, budget-capped so
                    // it never stalls the pool); contributors pass straight through.
                    provider.maybe_throttle(parsed.as_ref(), max_concurrency);
                    // AUP floor: refuse a policy-violating serve request without running it.
                    let response = match provider.aup_refusal(parsed.as_ref()) {
                        Some(refusal) => {
                            if let Some(stats) = &provider.stats {
                                stats.aup_refusals.fetch_add(1, Ordering::Relaxed);
                            }
                            refusal
                        }
                        // E-S8: the libp2p-authenticated sender keys the per-peer receipt
                        // rate-limit, so one abusive peer can't shed everyone's settlements.
                        None => provider.dispatch(&source_peer, &data, parsed),
                    };
                    // A served completion (or its fetch by nonce) is delivered once its reply reaches
                    // the consumer: only then can an unpaid one be held against it.
                    let delivers = match data.first() {
                        Some(&SERVE_REQUEST) => parsed_nonce,
                        Some(&FETCH_RESULT) if FetchResponse::encoded_is_ready(&response) => {
                            data.get(1..17).and_then(|n| n.try_into().ok())
                        }
                        _ => None,
                    };
                    // Best-effort reply; if the swarm is gone the next poll will error too.
                    let _ = match delivers {
                        Some(nonce) => {
                            let (p, peer) = (Arc::clone(&provider), source_peer.clone());
                            provider.net.respond_then(
                                request_id,
                                response,
                                Box::new(move |sent| {
                                    if sent {
                                        p.mark_delivered(nonce, &peer);
                                    }
                                }),
                            )
                        }
                        None => provider.net.respond(request_id, response),
                    };
                });
                if !accepted {
                    // A3: the bounded serve queue is full — shed with a retryable error so
                    // the consumer fails fast instead of waiting out its request timeout,
                    // and provider memory stays bounded under a burst.
                    // See docs/CODEBASE_HARDENING_PLAN.md (A3).
                    // An attestation challenge gets an attestation-framed refusal, so the consumer
                    // retries later instead of mistaking the serve-error frame for a legacy provider.
                    let busy = if is_attest {
                        attest_refusal("provider overloaded, retry")
                    } else if is_score {
                        score_refusal("provider overloaded, retry")
                    } else if is_stream_poll {
                        // A poll or close shed in its own reply shape, so the consumer backs off and
                        // retries rather than taking it for an older provider (review round 4 M5).
                        FetchChunksResponse::Overloaded.encode()
                    } else if is_fetch {
                        // A fetch too: "not ready yet, retry", so a finished result isn't abandoned.
                        FetchResponse::Generating.encode()
                    } else {
                        frame_response(&[ServeChunk::Error("provider overloaded, retry".into()).encode()])
                    };
                    let _ = self.net.respond(shed_id, busy);
                }
            }
            // FALLBACK hot-reload (the `watch_policy_file` thread is the primary, event-driven path):
            // if the watcher missed an event or couldn't start, this catches a policy change within one
            // poll slice (<1s). Cheap — one `stat` per poll, parse+swap only on an actual change; the
            // reload_lock + mtime dedup prevent a double *reload*; announce_lock (via the polled
            // variant below) prevents the watcher's and this loop's announce passes from interleaving.
            let policy_changed = self.policy.reload_if_changed();
            if policy_changed {
                eprintln!("openhydra-agent: share policy changed — re-announcing");
            }
            // #42: a network change, or an "Announce now" request → re-announce now (not on the
            // slow interval).
            let generation = self.net.network_generation();
            let requests = self.stats.as_ref().map_or(0, |s| s.announce_requests.requested());
            let now = std::time::Instant::now();
            let owed = network_announce.observe(generation, requests, now);
            if owed.moved {
                eprintln!("openhydra-agent: network change (generation {generation}) — re-announcing");
            }
            if owed.requested {
                eprintln!("openhydra-agent: announce requested (Announce now) — re-announcing");
            }
            let (announce, regular) = reannounce_due(policy_changed, owed.due, last_announce.elapsed(), reannounce_every);
            if announce {
                // Non-blocking: if the watcher thread is mid-announce, skip this tick (it's already
                // publishing the fresh policy) rather than stall the serve loop on its blocking `detect`.
                match self.announce_models_polled() {
                    Some(Ok(n)) => {
                        network_announce.ran();
                        if let Some(stats) = &self.stats {
                            stats.announce_requests.announced(std::time::Instant::now());
                        }
                        eprintln!("openhydra-agent: re-announced {n} model(s)");
                    }
                    // Nothing was sent: an owed re-announce stays owed, after a back-off.
                    Some(Err(e)) => match network_announce.failed(std::time::Instant::now()) {
                        Some(wait) => eprintln!("openhydra-agent: re-announce failed: {e} (retrying in {}s)", wait.as_secs()),
                        None => eprintln!("openhydra-agent: re-announce failed: {e}"),
                    },
                    // An announce is already in flight (the watcher's). It publishes the fresh
                    // policy, but it may have read the network before a bump: a re-announce stays
                    // owed, and the next tick (under a second) tries again.
                    None => {}
                }
                if regular {
                    last_announce = std::time::Instant::now();
                }
            }
        }
    }

    /// M5: handle a `REMOTE_SCOPE_SET` command — a control-capable swarm member, from another
    /// device, flips one of this rig's models between Private/Global (etc.). `body` is the
    /// json-encoded [`RemoteScopeSet`] (the method byte already stripped); returns the json-encoded
    /// [`RemoteScopeAck`]. Every check is fail-closed and the reply never leaks internal state.
    ///
    /// Order matters: replay window → owner-authoritative credential authz ([`CAP_CONTROL`] + bound
    /// to `source_peer`) → the member's own signature over the exact command → scope parse → apply.
    /// The credential check is the real trust gate (it verifies against a swarm THIS node owns and
    /// its live revocation set); the command signature adds non-repudiation + integrity independent
    /// of the transport. Applying rides the normal share-policy hot-reload (a later re-announce
    /// publishes a newly-Global model — announced *by this rig*, per the M5 design).
    fn handle_remote_scope_set(&self, source_peer: &str, body: &[u8]) -> Vec<u8> {
        use crate::share_policy::Scope;
        use openhydra_network::remote_control::{RemoteScopeAck, RemoteScopeSet};
        let refuse = |msg: String| {
            tracing::warn!(peer = %source_peer, %msg, "remote-scope-set refused (M5)");
            RemoteScopeAck::Refused(msg).encode()
        };
        // Only an owner rig (one with a swarm authorizer) can be remote-controlled.
        let Some(auth) = self.swarm_auth.as_deref() else {
            return refuse("this provider is not a swarm owner (no rig control)".into());
        };
        let cmd = match RemoteScopeSet::decode(body) {
            Ok(c) => c,
            Err(e) => return refuse(format!("undecodable command: {e}")),
        };
        let now = now_unix_ms();
        // 1. Replay/skew window — a captured command can't be re-applied later.
        if !cmd.within_replay_window(now) {
            return refuse("command timestamp is outside the accepted window".into());
        }
        // 2. Owner-authoritative authz: the credential must be for a swarm we own, verify (sig +
        //    not-revoked + unexpired), grant CAP_CONTROL, and bind to the connecting peer.
        let member_key = match auth.authorize_control(Some(&cmd.credential), source_peer, now) {
            Ok(a) => a.member_public_key,
            Err(e) => return refuse(format!("{e}")),
        };
        // 3. The member signed THIS command (non-repudiation + integrity beyond the transport).
        if let Err(e) = cmd.verify_command_sig() {
            return refuse(format!("bad command signature: {e}"));
        }
        // 4. Parse the requested scope (fail-closed on an unknown string).
        let scope = match cmd.scope.as_str() {
            "global" => Scope::Global,
            "private" => Scope::Private,
            "device" => Scope::Device,
            other => return refuse(format!("unknown scope '{other}'")),
        };
        // Read the FRESHEST policy for the gates below — a control credential grants rig-wide
        // authority over the owner's shared models (not per-swarm/per-model), so both the
        // shared-model check and the publish gate must see any change the owner just made on disk,
        // not a stale hot-reload snapshot (review LOW: closes the ~poll-interval TOCTOU where a
        // Global command could slip through just after the owner set `allow_remote_publish=false`).
        self.policy.reload_if_changed();
        // The controller names the model as the network does; the policy is keyed by the engine id.
        let engine_ref = self.engine_ref_of(&cmd.model_id);
        // 5. Only re-scope a model this rig ALREADY shares — remote control adjusts the reach of a
        //    shared model, it never shares a new one (that would let a control device expose a model
        //    the owner never chose to share, and would leave a latent Global+consent record on it).
        if !self.model_shared(&engine_ref) {
            return refuse(format!("model '{}' is not shared by this rig", cmd.model_id));
        }
        // 5b. Public exposure gate (M5 review, HIGH/MED): making a model MORE private is always fine,
        //     but flipping it to Global (public/marketplace) via a remote command is allowed only
        //     when the rig owner has left `allow_remote_publish` on. The owner can switch it off to
        //     forbid any remote publish outright; the CAP_CONTROL grant itself is still the primary
        //     authorisation.
        if scope == Scope::Global && !self.policy.snapshot().allow_remote_publish {
            return refuse(
                "remote publish to Global is disabled on this rig (allow_remote_publish=false)".into(),
            );
        }
        // 5c. Monotonic replay guard: a command must be strictly newer than the last we applied for
        //     this member. Check-and-advance together so two concurrent commands can't both pass; a
        //     failed apply below still consumes the timestamp (the sender just re-issues a fresh one).
        {
            let mut last = self.remote_cmd_last_applied.lock().unwrap_or_else(|e| e.into_inner());
            if last.get(&member_key).is_some_and(|&prev| cmd.issued_at_ms <= prev) {
                return refuse("command is not newer than the last applied for this member".into());
            }
            last.insert(member_key.clone(), cmd.issued_at_ms);
        }
        // 6. Apply to the live, file-backed policy (a static policy can't be remote-set).
        let Some(path) = self.policy.watched_path() else {
            return refuse("provider share policy is not file-backed".into());
        };
        match SharePolicy::set_model_scope(&path, &engine_ref, scope, now) {
            Ok(_) => {
                tracing::info!(model = %cmd.model_id, scope = %cmd.scope, peer = %source_peer,
                    "remote-scope-set applied (M5)");
                RemoteScopeAck::Applied { model_id: cmd.model_id, scope: cmd.scope }.encode()
            }
            Err(e) => refuse(format!("could not apply scope: {e}")),
        }
    }

    /// Answer one [`RECEIPT_REQUEST`] message (on its own, or one of a [`RECEIPT_BATCH`]'s): check it
    /// settles a serve we recorded, co-sign it, and record it. The rate cap is the caller's.
    fn settle_receipt_message(&self, source_peer: &str, data: &[u8]) -> Vec<u8> {
        let sign = |msg: &[u8]| self.net.sign(msg).unwrap_or_default();
        let provider_pub = self.net.public_key_bytes().unwrap_or_default();
        // B-S1: only co-sign a receipt that settles a real serve we recorded. Review F2: also
        // reject a non-monotonic / under-signed crypto-rail cumulative BEFORE consuming the
        // commitment (so a bad cumulative doesn't burn the single-use nonce).
        // The claim that came with the receipt, kept once it is co-signed.
        let accepted_claim = std::cell::RefCell::new(None);
        let bind = |p: &openhydra_protocol::receipts::ReceiptPayload, claim: Option<&crate::receipt::ClaimSig>| {
            // From its own consumer first: nothing (not even a BEHIND reply) for a replay.
            self.check_sender(p, source_peer).map_err(BindRejection::from)?;
            // The claim first: on Base its signer picks the running total to check against.
            let kept = self.check_settlement_claim(p, claim).map_err(BindRejection::from)?;
            let floor = self.validate_settlement_cumulative(p, kept.as_ref().and_then(|k| k.signer))?;
            self.check_and_consume_commitment(p, source_peer, floor).map_err(BindRejection::from)?;
            *accepted_claim.borrow_mut() = kept;
            Ok(())
        };
        // Validate, co-sign and record as one step (see `receipt_lock`).
        let _receipt_guard = self.receipt_lock.lock().unwrap_or_else(|e| e.into_inner());
        let replay_key = recent_cosign_key(source_peer, data);
        if let Some(reply) = self.recent_cosign(&replay_key) {
            return reply;
        }
        let (response, accepted) =
            handle_receipt_inbound(data, &sign, &provider_pub, &bind);
        if accepted.is_some() {
            self.note_cosign(replay_key, &response);
        }
        // Persist the accepted co-signed receipt (best-effort; never fails the reply).
        ledger_receipt(self.store.as_ref(), accepted.as_ref());
        // M2.3: accrue the consumer's give/take (it consumed `tokens` from us).
        if let Some(receipt) = &accepted {
            self.record_consumption(receipt);
            // Review F2: advance our co-signed cumulative high-water mark for this pair.
            self.record_settlement_cumulative(receipt, accepted_claim.borrow().as_ref());
            if let Some(stats) = &self.stats {
                stats.receipts_ledgered.fetch_add(1, Ordering::Relaxed);
                // #5 Ledger: a co-signed receipt is an authoritative "served" transaction
                // (right model/tokens, counterparty = the consumer we served).
                stats.record_ledger(
                    now_unix_ms(),
                    "served",
                    &receipt.payload.model_id,
                    source_peer,
                    receipt.payload.tokens,
                    Some(receipt_credits(receipt)),
                );
            }
            // Durable Ledger row so the view + lifetime totals survive a restart
            // (rehydrated on boot). Best-effort — never fails the settlement reply.
            if let Some(store) = &self.store {
                let _ = store.append_ledger_row(&openhydra_protocol::store::LedgerEntry {
                    ts_ms: now_unix_ms(),
                    kind: "served".to_string(),
                    model: receipt.payload.model_id.clone(),
                    counterparty: source_peer.to_string(),
                    tokens: receipt.payload.tokens,
                    credits: Some(receipt_credits(receipt)),
                });
            }
        }
        response
    }

    /// Route one inbound request by its method byte: serve completions, settle receipts.
    /// `source_peer` is the libp2p-authenticated sender, used to rate-limit per peer.
    /// `parsed` is the already-decoded serve request (F-C5), `None` for non-serve frames.
    fn dispatch(&self, source_peer: &str, data: &[u8], parsed: Option<ServeRequest>) -> Vec<u8> {
        match data.first() {
            // M5: an owner-authorised remote-control device flips a model's share scope on this rig.
            Some(&REMOTE_SCOPE_SET) => self.handle_remote_scope_set(source_peer, &data[1..]),
            Some(&OWN_MODELS_REQUEST) => serde_json::to_vec(&self.own_models_for(source_peer)).unwrap_or_default(),
            // Device attestation challenge (Phase 0). Rate-limited per authenticated peer before any
            // signing; publicly-announced models are attestable, and a private one by a swarm member
            // that recently passed its gate. Anyone else gets the same refusal as for an unshared
            // model, so a challenge can't probe for private models.
            Some(&ATTEST_CHALLENGE) => {
                if self.attest_rl.try_acquire(source_peer, now_unix_ms()).is_err() {
                    return attest_refusal(crate::attest::ATTEST_RATE_LIMITED);
                }
                // The provider-wide cap is spent only on a challenge about to be signed, so ones
                // refused anyway (no attestor, a model not attestable, malformed) can't drain it.
                crate::attest::handle_attest_inbound_limited(
                    &data[1..],
                    self.attestor.as_deref(),
                    // The attestation names the model as challenged (its network name); the policy goes
                    // by the engine id behind it.
                    &|model| {
                        let engine_ref = self.engine_ref_of(model);
                        self.policy.announce_globally(&engine_ref) || self.private_attestable(source_peer, &engine_ref)
                    },
                    now_unix_ms(),
                    // A consumer we served recently has a bucket of its own once the provider-wide one
                    // is spent (review round 3, B2): free identities flooding challenges can't make us
                    // refuse the consumers we serve.
                    &|| {
                        self.attest_global_rl.try_acquire(ATTEST_GLOBAL_KEY, now_unix_ms()).is_ok()
                            || (self.served_recently(source_peer)
                                && self.attest_served_rl.try_acquire(ATTEST_GLOBAL_KEY, now_unix_ms()).is_ok())
                    },
                )
            }
            // Prompt-scoring challenge (Track A2-Logprob): opt-in, per-peer rate-limited, and capped
            // provider-wide; same public-models-only rule as attestation.
            Some(&PROMPT_SCORE_CHALLENGE) => {
                if self.score_rl.try_acquire(source_peer, now_unix_ms()).is_err() {
                    return score_refusal("prompt scoring rate limited, retry");
                }
                let now = now_unix_ms();
                let in_round = self
                    .scored_recently
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(source_peer)
                    .is_some_and(|at| now.saturating_sub(*at) <= IN_ROUND_MS);
                // Challenges come from consumers we served (a gateway checks a provider right after
                // it served it) or one mid-round, one at a time each (review round 4 H3): strangers
                // can't keep the scoring slots, or a side-scorer, busy to make real checks fail.
                if !in_round && !self.served_recently(source_peer) && !self.is_own_consumer(source_peer) {
                    return score_refusal("prompt scoring is for consumers this provider served; retry after a request");
                }
                let Some(_one) = OneAtATime::enter(&self.scoring_now, source_peer) else {
                    return score_refusal("a challenge from you is already being scored, retry");
                };
                // A model counts toward the peer's recent ones as soon as its challenge is let through
                // (one that starts a side-scorer counts though it is told to retry, R6-6).
                let challenged = crate::prompt_score::challenge_model(&data[1..]).unwrap_or_default();
                if !challenged.is_empty() {
                    let mut sm = self.score_models.lock().unwrap_or_else(|e| e.into_inner());
                    if !note_score_model(&mut sm, source_peer, challenged.clone(), now) {
                        return score_refusal("switched models too recently, retry");
                    }
                }
                // Verifiers of one model take turns: one that has had its texts yields to one waiting.
                {
                    let mut turn = self.score_turn.lock().unwrap_or_else(|e| e.into_inner());
                    if turn.must_yield(source_peer, &challenged, now) {
                        return score_refusal("another verifier's turn, retry");
                    }
                }
                let reply = handle_prompt_score_inbound(
                    &data[1..],
                    self.prompt_scoring.then_some(&self.adapter as &dyn EngineAdapter),
                    &self.score_gate,
                    &|model| Some(self.engine_ref_of(model)).filter(|e| self.policy.announce_globally(e)),
                    in_round,
                );
                {
                    let refused = crate::prompt_score::is_score_refusal(&reply);
                    let busy = refused && String::from_utf8_lossy(&reply).contains("retry");
                    self.score_turn.lock().unwrap_or_else(|e| e.into_inner()).note(source_peer, &challenged, !refused, busy, now);
                }
                if !crate::prompt_score::is_score_refusal(&reply) {
                    let mut m = self.scored_recently.lock().unwrap_or_else(|e| e.into_inner());
                    m.retain(|_, at| now.saturating_sub(*at) <= IN_ROUND_MS);
                    if m.len() < MAX_RECENTLY_SERVED {
                        m.insert(source_peer.to_string(), now);
                    }
                }
                reply
            }
            // Which exact model a handle is (so the verifier can pick the reference for its quant).
            Some(&MODEL_INFO_REQUEST) => {
                if self.score_rl.try_acquire(source_peer, now_unix_ms()).is_err() {
                    return score_refusal("prompt scoring rate limited, retry");
                }
                handle_model_info_inbound(
                    &data[1..],
                    self.prompt_scoring,
                    &|model| self.policy.announce_globally(&self.engine_ref_of(model)),
                    &|model| self.model_info(&self.engine_ref_of(model)),
                )
            }
            Some(&RECEIPT_REQUEST) => {
                // E-S8: shed a receipt flood before spending any crypto, keyed on the
                // authenticated sender so one abusive peer can't starve others' receipts.
                // The guard drops immediately — we use the bucket purely as a rate cap
                // (concurrency is already bounded by the worker pool).
                if self.receipt_rl.try_acquire(source_peer, now_unix_ms()).is_err() {
                    return frame_response(&[
                        ServeChunk::Error("receipt rate limited, retry".into()).encode(),
                    ]);
                }
                self.settle_receipt_message(source_peer, data)
            }
            // Several receipts in one message, settled in order; each counts against the same rate cap.
            Some(&RECEIPT_BATCH) => crate::receipt::handle_receipt_batch(data, &mut |request: &[u8]| {
                if self.receipt_rl.try_acquire(source_peer, now_unix_ms()).is_err() {
                    return crate::receipt::receipt_refusal("receipt rate limited, retry");
                }
                self.settle_receipt_message(source_peer, request)
            }),
            // A serve request: run it, and — when the status endpoint is on — fold the
            // outcome into the shared transfer counters (per-model tokens + native TPS).
            Some(&SERVE_REQUEST) => {
                let mut chunks: Vec<Vec<u8>> = Vec::new();
                let summary = match parsed {
                    Some(mut req) => {
                        // Gates and engine go by the engine id behind the requested name.
                        let engine_ref = self.engine_ref_of(&req.model_ref);
                        // Per-model share gate: refuse a request for a model the operator hasn't
                        // shared, before touching the engine. This is the real enforcement point —
                        // discovery filtering alone wouldn't stop a consumer that learned the id
                        // some other way (cache, PEX, a direct guess).
                        if !self.model_shared(&engine_ref) {
                            return frame_response(&[ServeChunk::Error(format!(
                                "model '{}' is not shared by this provider",
                                req.model_ref
                            ))
                            .encode()]);
                        }
                        // M4-base reach gate (buffered twin of the streaming path): a `Private` model
                        // needs a valid swarm credential bound to `source_peer`; `Device` is loopback-only.
                        if let Some(refusal) = self.scope_refusal(&req, &engine_ref, source_peer) {
                            return refusal;
                        }
                        let swarm_use = self.swarm_use_of(&req, &engine_ref, source_peer);
                        if let Some(refusal) = self.nonce_refusal(&req, source_peer) {
                            return refusal;
                        }
                        let reservation = match self.payment_gate(&req, source_peer) {
                            Ok(r) => r,
                            Err(refusal) => {
                                self.release_nonce(req.nonce, source_peer);
                                return refusal;
                            }
                        };
                        // Every gate passed: the network may dial this consumer's IPv6 back (A4).
                        self.net.serve_accepted(source_peer);
                        // Capture the small fields we still need after `req` is moved into
                        // the serve (which consumes `messages`), for commitment + stats +
                        // reconnect-and-fetch buffering.
                        let nonce = req.nonce;
                        let model_ref = req.model_ref.clone();
                        let reply_to = req.reply_to.clone();
                        let max_tokens = req.max_tokens;
                        let wallet = req.settlement_wallet.as_deref().and_then(parse_evm_address);
                        self.hold_nonce(nonce, &source_peer);
                        // Reconnect-and-fetch: mark in-flight so a fetch racing this serve gets
                        // Generating (retry), not NotFound (which would re-run the request).
                        self.mark_generating(nonce, &reply_to);
                        // F5 (buffered twin): guard the generation so a panic in the adapter/engine
                        // becomes a terminal Error frame instead of unwinding out of `dispatch`
                        // (which would skip `respond` + `store_result`, leaving no reply and the
                        // nonce stuck `Generating` until the consumer's serve timeout). The panic
                        // path pushes the terminal into `chunks`, which is stored + returned below.
                        req.model_ref = engine_ref.clone();
                        let running = ServeSlot::start(&self.running);
                        let summary = generate_guarded(
                            req,
                            &self.adapter,
                            &mut |c| chunks.push(c.to_vec()),
                            &mut self.serve_budget(reservation.as_ref()),
                            None,
                            Some(&|| self.load_now()),
                        );
                        drop(running);
                        // B-S1: record what we served under the consumer's committed nonce so
                        // its settlement receipt can be validated (right tokens/model, once). Not
                        // delivered yet: it is once the reply (or a fetch of it by nonce) is sent
                        // to the consumer (`Provider::mark_delivered`). Recorded before the result is
                        // fetchable, so a fetch always finds it.
                        // A serve that failed part-way (an engine error, its time limit) still
                        // delivers the text it produced: that is owed, counted as the consumer
                        // counts it (round 8 S8-2).
                        let owed = if summary.ok { summary.tokens } else { failed_serve_billable(&chunks, max_tokens) };
                        if owed > 0 {
                            self.record_commitment(nonce, model_ref.clone(), owed, &source_peer, false, wallet);
                        }
                        // Reconnect-and-fetch: buffer the produced frames under the nonce so a
                        // consumer whose connection dropped can fetch them on a fresh circuit.
                        self.store_result(nonce, &reply_to, &chunks);
                        self.end_hold(nonce, &source_peer);
                        if let Some(stats) = &self.stats {
                            let e = &summary.metrics.engine;
                            let native_tps = sample_tps(e);
                            self.note_speed(native_tps);
                            stats.record_serve_for(&engine_ref, summary.tokens, native_tps, summary.ok, self.is_own_consumer(&source_peer));
                        }
                        self.meter_swarm_use(swarm_use, summary.tokens);
                        summary
                    }
                    // Undecodable serve request → emit the framed "bad serve request" error.
                    None => handle_serve_request(&data[1..], &self.adapter, &mut |c| {
                        chunks.push(c.to_vec())
                    }),
                };
                let _ = summary;
                frame_response(&chunks)
            }
            // Reconnect-and-fetch: return the buffered result for a nonce (drop recovery).
            Some(&FETCH_RESULT) => self.handle_fetch(source_peer, &data[1..]),
            // P1 streaming: an incremental chunk poll (short, non-blocking). `SERVE_STREAM` is
            // handled earlier in `run_inbound` (it acks early then keeps generating); only the
            // poll reaches `dispatch`.
            Some(&FETCH_CHUNKS) => self.handle_fetch_chunks(source_peer, &data[1..]),
            Some(&STREAM_CLOSE) => self.handle_stream_close(source_peer, &data[1..]),
            // Unknown method byte → a framed Error from the serve handler.
            _ => handle_serve_inbound(data, &self.adapter),
        }
    }
}

/// Cost-weighted credits a co-signed receipt earns this provider: weighted by the model it actually
/// served (its own engine handle, bound to the serve commitment), not the consumer-supplied canonical
/// id (review H1/H3), using the signed completion split when present.
fn receipt_credits(r: &CoSignedReceipt) -> u64 {
    openhydra_protocol::weight::credits_for_receipt(
        openhydra_protocol::weight::cost_tier_for_handle(&r.payload.model_id).weight(),
        r.payload.tokens,
        r.payload.completion_tokens,
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_settlement_floor_is_what_we_served_not_what_the_consumer_declares() {
        use openhydra_protocol::weight::receipt_weighted_units;
        // A consumer declaring 0 tokens (or any split) still owes the floor for the 100 served.
        assert_eq!(settlement_floor_units(Some(100), 0), receipt_weighted_units(100, None));
        assert_eq!(settlement_floor_units(Some(100), 100), receipt_weighted_units(100, None));
        assert!(settlement_floor_units(Some(100), 0) > 0);
        let peg = 1_000;
        assert_eq!(
            openhydra_protocol::payout::check_cumulative(500, Some(500), settlement_floor_units(Some(100), 0), Some(peg)),
            Err(openhydra_protocol::payout::CumulativeError::BelowFloor),
            "a zero step for a real serve is refused"
        );
    }

    use super::*;

    /// Review 2026-10-14 M9 (test first): on the crypto rail, a consumer whose tokenizer recount pays
    /// less than this provider's own count of the serve builds a cumulative step below the floor the
    /// provider holds it to (its own count, at weight 1), so the receipt is refused and nothing is
    /// co-signed. Shown with the real functions both sides use.
    #[test]
    fn an_early_re_announce_leaves_the_regular_schedule_where_it_was() {
        let (s, every) = (std::time::Duration::from_secs, std::time::Duration::from_secs(120));
        // The network changed 20 s after the last regular announcement: announce now, but the next
        // regular one is still due 120 s after the last regular one, not after this one.
        assert_eq!(reannounce_due(false, true, s(20), every), (true, false));
        assert_eq!(reannounce_due(true, false, s(20), every), (true, false), "a policy change too");
        assert_eq!(reannounce_due(false, false, s(119), every), (false, false));
        assert_eq!(reannounce_due(false, false, s(120), every), (true, true));
        assert_eq!(reannounce_due(false, true, s(121), every), (true, true), "due anyway: one announcement, regular");
    }

    fn due(due: bool, moved: bool, requested: bool) -> AnnounceDue {
        AnnounceDue { due, moved, requested }
    }

    /// Adversarial review 29 Nov: a generation bump (a network change) that lands while another
    /// announce holds the lock must still get its own announce, not be consumed by the skipped tick.
    #[test]
    fn network_bump_survives_a_skipped_announce() {
        let now = std::time::Instant::now();
        let mut na = NetworkAnnounce::new(AnnounceMark { generation: 5, requests: 0 });
        assert_eq!(na.observe(5, 0, now), due(false, false, false), "nothing moved");
        // Bump; the loop's announce yields to the watcher's (no `ran`).
        assert_eq!(na.observe(6, 0, now), due(true, true, false));
        // Next tick: still owed, though the generation didn't move again.
        assert_eq!(na.observe(6, 0, now), due(true, false, false), "the skipped tick must not consume the bump");
        // This time the announce runs: paid.
        na.ran();
        assert_eq!(na.observe(6, 0, now), due(false, false, false));
        // A bump while that announce ran is seen at the next tick.
        assert_eq!(na.observe(7, 0, now), due(true, true, false));
        na.ran();
        assert_eq!(na.observe(7, 0, now), due(false, false, false));
    }

    /// Adversarial review 29 Nov: an "Announce now" request is told apart from a network change
    /// (it was logged as one), and is owed like one.
    #[test]
    fn a_request_is_owed_and_told_apart_from_a_network_change() {
        let now = std::time::Instant::now();
        let mut na = NetworkAnnounce::new(AnnounceMark { generation: 3, requests: 2 });
        assert_eq!(na.observe(3, 3, now), due(true, false, true));
        assert_eq!(na.observe(3, 3, now), due(true, false, false), "owed until an announce runs");
        na.ran();
        assert_eq!(na.observe(4, 4, now), due(true, true, true), "both at once");
    }

    /// Adversarial review 29 Nov: a failed announce sent nothing, so what it owed stays owed, but
    /// is retried after a growing back-off, not on every sub-second tick.
    #[test]
    fn a_failed_announce_stays_owed_and_backs_off() {
        let t0 = std::time::Instant::now();
        let s = std::time::Duration::from_secs;
        let mut na = NetworkAnnounce::new(AnnounceMark { generation: 1, requests: 0 });
        // Nothing owed: a failed regular announce sets no back-off for a later bump.
        assert_eq!(na.failed(t0), None);
        assert!(na.observe(2, 0, t0).due);
        assert_eq!(na.failed(t0), Some(s(5)));
        assert_eq!(na.observe(2, 0, t0 + s(1)), due(false, false, false), "owed, waiting out the back-off");
        assert!(na.observe(2, 0, t0 + s(5)).due, "owed still, tried again");
        assert_eq!(na.failed(t0 + s(5)), Some(s(10)));
        assert!(!na.observe(2, 0, t0 + s(14)).due);
        assert!(na.observe(2, 0, t0 + s(15)).due);
        let waits: Vec<_> = (0..5).map(|_| na.failed(t0).unwrap().as_secs()).collect();
        assert_eq!(waits, [20, 40, 60, 60, 60], "capped at a minute");
        // A success clears the debt and the back-off.
        na.ran();
        assert!(!na.observe(2, 0, t0).due);
        assert!(na.observe(2, 1, t0).due, "a new request runs at once after a success");
    }

    /// Counts `detect_models` calls (one per announce) and when they came; fails the calls whose
    /// numbers (from 1) are in `fail`.
    struct Detects {
        calls: Arc<Mutex<Vec<std::time::Instant>>>,
        fail: &'static [usize],
    }
    impl EngineAdapter for Detects {
        fn engine_name(&self) -> &'static str {
            "detects"
        }
        fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
            let mut calls = self.calls.lock().unwrap();
            calls.push(std::time::Instant::now());
            if self.fail.contains(&calls.len()) {
                return Err(AdapterError::Http("engine restarting".into()));
            }
            Ok(vec![])
        }
        fn serve_stream(&self, _req: &InferenceRequest, _on_delta: &mut dyn FnMut(&str)) -> Result<ServeOutcome, AdapterError> {
            Ok(ServeOutcome { tokens: 0, done: true, engine: Default::default(), tool_calls: Vec::new(), hit_token_limit: false })
        }
    }

    /// A provider with a `Detects` adapter and shared stats, its first announce made with an
    /// "Announce now" request taken while it ran, as `provide` does it: the mark before the
    /// announce. Its serve loop runs from that mark. Returns the node's directory and the calls.
    fn first_announce_with_a_request(fail: &'static [usize]) -> (tempfile::TempDir, Arc<Mutex<Vec<std::time::Instant>>>) {
        openhydra_network::node::disable_mdns();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let stats = Arc::new(TransferStats::default());
        let (dir, provider) = test_provider(Detects { calls: Arc::clone(&calls), fail });
        let provider = Arc::new(provider.with_stats(Arc::clone(&stats)));
        let mark = provider.announce_mark();
        // "Announce now" while the first announce runs: the status server is already up then.
        assert_eq!(stats.announce_requests.request(std::time::Instant::now()), crate::status::AnnounceAnswer::Queued);
        provider.announce_models().unwrap();
        assert_eq!(calls.lock().unwrap().len(), 1);
        let p = Arc::clone(&provider);
        std::thread::spawn(move || p.run_inbound_since(mark, Duration::from_millis(20), Duration::from_secs(3600), 1));
        (dir, calls)
    }

    fn wait_for_calls(calls: &Mutex<Vec<std::time::Instant>>, n: usize, within: Duration) -> Vec<std::time::Instant> {
        let deadline = std::time::Instant::now() + within;
        loop {
            let got = calls.lock().unwrap().clone();
            if got.len() >= n || std::time::Instant::now() >= deadline {
                return got;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Adversarial review 29 Nov: a request (or a network bump) that arrives during the provider's
    /// first announce is announced right after it. The serve loop's baseline used to be taken after
    /// the first announce, so it was taken as already announced, and lost.
    #[test]
    fn a_request_during_the_first_announce_is_announced_after_it() {
        let (_dir, calls) = first_announce_with_a_request(&[]);
        let got = wait_for_calls(&calls, 2, Duration::from_secs(10));
        assert_eq!(got.len(), 2, "the serve loop re-announces for the request made during the first announce");
        // Paid once: no further announce (the regular one is an hour away).
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(calls.lock().unwrap().len(), 2);
    }

    /// A provider with a `Detects` adapter and shared stats, its first announce made as `provide`
    /// makes it, then its serve loop started with `reannounce_every`. Returns the node's directory,
    /// the calls and the stats.
    fn serving_after_first_announce(reannounce_every: Duration) -> (tempfile::TempDir, Arc<Mutex<Vec<std::time::Instant>>>, Arc<TransferStats>) {
        openhydra_network::node::disable_mdns();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let stats = Arc::new(TransferStats::default());
        let (dir, provider) = test_provider(Detects { calls: Arc::clone(&calls), fail: &[] });
        let provider = Arc::new(provider.with_stats(Arc::clone(&stats)));
        let mark = provider.announce_mark();
        provider.announce_models().unwrap();
        let p = Arc::clone(&provider);
        std::thread::spawn(move || p.run_inbound_since(mark, Duration::from_millis(20), reannounce_every, 1));
        (dir, calls, stats)
    }

    fn wait_for_announced(stats: &TransferStats, after: Option<std::time::Instant>, within: Duration) -> Option<std::time::Instant> {
        let deadline = std::time::Instant::now() + within;
        loop {
            let at = stats.announce_requests.announced_at();
            if at.is_some_and(|t| after.is_none_or(|a| t > a)) || std::time::Instant::now() >= deadline {
                return at;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Mutation check 30 Nov: the first announce (made before the serve loop) counts for "Announce
    /// now"'s minimum interval, so a click right after start is answered "recent", not run again.
    #[test]
    fn the_first_announce_makes_announce_now_answer_recent() {
        let (_dir, calls, stats) = serving_after_first_announce(Duration::from_secs(3600));
        let at = wait_for_announced(&stats, None, Duration::from_secs(5));
        assert!(at.is_some(), "the serve loop never recorded the first announce");
        assert!(matches!(
            stats.announce_requests.request(std::time::Instant::now()),
            crate::status::AnnounceAnswer::Recent { .. }
        ));
        assert_eq!(stats.announce_requests.requested(), 0, "refused, not taken");
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(calls.lock().unwrap().len(), 1, "no announce beyond the first");
    }

    /// Mutation check 30 Nov: a successful re-announce in the serve loop is recorded too, so the
    /// 15 s minimum runs from it, not from the first announce.
    #[test]
    fn a_re_announce_in_the_serve_loop_is_recorded() {
        let (_dir, calls, stats) = serving_after_first_announce(Duration::from_millis(1500));
        let first = wait_for_announced(&stats, None, Duration::from_secs(5)).expect("the first announce recorded");
        let got = wait_for_calls(&calls, 2, Duration::from_secs(10));
        assert_eq!(got.len(), 2, "the regular re-announce ran");
        let again = wait_for_announced(&stats, Some(first), Duration::from_secs(5)).unwrap();
        assert!(again > first && again >= got[1], "the re-announce wasn't recorded: still the first announce's time");
        // 16 s after the first announce, but within 15 s of the re-announce: still recent.
        assert!(matches!(
            stats.announce_requests.request(first + Duration::from_secs(16)),
            crate::status::AnnounceAnswer::Recent { .. }
        ));
    }

    /// Adversarial review 29 Nov: a re-announce that fails (the engine restarting) stays owed and
    /// is retried after a back-off, not dropped, and not retried on every tick.
    #[test]
    fn a_failed_re_announce_is_retried_after_a_back_off() {
        // Call 1 is the first announce, call 2 the loop's (fails), call 3 the retry.
        let (_dir, calls) = first_announce_with_a_request(&[2]);
        let got = wait_for_calls(&calls, 3, ANNOUNCE_RETRY_FIRST + Duration::from_secs(10));
        assert_eq!(got.len(), 3, "the failed re-announce was retried");
        let gap = got[2] - got[1];
        assert!(gap >= ANNOUNCE_RETRY_FIRST - Duration::from_millis(100), "retried after the back-off, not at once: {gap:?}");
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(calls.lock().unwrap().len(), 3, "paid by the retry");
    }

    #[test]
    fn m9_a_recount_below_the_providers_own_count_falls_below_its_settlement_floor() {
        use openhydra_protocol::payout::{check_cumulative, gated_accrual_asset, CumulativeError};
        use openhydra_protocol::trust::AuthenticityTier;
        use openhydra_protocol::weight::{cost_tier_for_handle, receipt_weighted_units};
        let peg = 10;
        let step_for = |pay: u64, achieved: AuthenticityTier| {
            let s = gated_accrual_asset(cost_tier_for_handle("qwen3:8b"), achieved, receipt_weighted_units(pay, None), peg);
            s.net_to_provider + s.protocol_fee
        };
        // The provider counted 300; the consumer's recount pays 100 (a 3x over-bill, or an honest
        // provider the recount wrongly flags). An unverified provider is priced at the floor tier.
        let floor = settlement_floor_units(Some(300), 100);
        assert_eq!(
            check_cumulative(0, Some(step_for(100, AuthenticityTier::SelfReported)), floor, Some(peg)),
            Err(CumulativeError::BelowFloor)
        );
        // Paid what it counted: accepted.
        assert_eq!(check_cumulative(0, Some(step_for(300, AuthenticityTier::SelfReported)), floor, Some(peg)), Ok(()));
        // A verified provider (priced above the floor tier) still clears it at a third of its count.
        assert_eq!(check_cumulative(0, Some(step_for(100, AuthenticityTier::ReputationRedundant)), floor, Some(peg)), Ok(()));
    }
    use crate::adapter::{InferenceRequest, ServeOutcome};
    use crate::serve::{parse_response, ServeChunk, ServeRequest};

    // ── M6/F2: withdrawal re-publish planning ────────────────────────────
    fn set(items: &[&str]) -> BTreeSet<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn m6f2_new_withdrawal_publishes_and_starts_countdown() {
        // Last pass announced {a,b}; this pass only {a} is intended → b is withdrawn now and gets a
        // 3-pass countdown (2 remaining after this publish).
        let mut pending = BTreeMap::new();
        let pub1 = plan_withdrawals(&set(&["a", "b"]), &set(&["a"]), &mut pending, 3);
        assert_eq!(pub1, vec!["b".to_string()]);
        assert_eq!(pending.get("b"), Some(&2));
    }

    #[test]
    fn m6f2_republishes_exactly_n_passes_then_stops() {
        let mut pending = BTreeMap::new();
        let last = set(&["a", "b"]);
        let desired = set(&["a"]); // b stays un-shared every pass
        // Pass 1 (the drop) + 2 re-publishes = 3 total, then it stops.
        let p1 = plan_withdrawals(&last, &desired, &mut pending, 3);
        let p2 = plan_withdrawals(&desired, &desired, &mut pending, 3); // last==desired now (no new drop)
        let p3 = plan_withdrawals(&desired, &desired, &mut pending, 3);
        let p4 = plan_withdrawals(&desired, &desired, &mut pending, 3);
        assert_eq!(p1, vec!["b".to_string()]);
        assert_eq!(p2, vec!["b".to_string()]);
        assert_eq!(p3, vec!["b".to_string()]);
        assert!(p4.is_empty(), "must stop after {WITHDRAW_REPUBLISH_PASSES} passes");
        assert!(pending.is_empty());
    }

    #[test]
    fn m6f2_reshare_cancels_pending_withdrawal() {
        // b is un-shared (countdown running), then re-shared before it expires → it must NOT be
        // withdrawn again, and the countdown is cleared.
        let mut pending = BTreeMap::new();
        let p1 = plan_withdrawals(&set(&["a", "b"]), &set(&["a"]), &mut pending, 3);
        assert_eq!(p1, vec!["b".to_string()]);
        // Next pass b is intended again (desired contains b); last was {a} (b not announced last pass).
        let p2 = plan_withdrawals(&set(&["a"]), &set(&["a", "b"]), &mut pending, 3);
        assert!(p2.is_empty(), "a re-shared model is never withdrawn");
        assert!(pending.is_empty());
    }

    #[test]
    fn m6f2_no_withdrawal_when_nothing_dropped() {
        let mut pending = BTreeMap::new();
        // Steady state and a brand-new share both withdraw nothing.
        assert!(plan_withdrawals(&set(&["a"]), &set(&["a"]), &mut pending, 3).is_empty());
        assert!(plan_withdrawals(&set(&[]), &set(&["a", "b"]), &mut pending, 3).is_empty());
        assert!(pending.is_empty());
    }

    #[test]
    fn m6f2_republish_passes_1_publishes_once() {
        // Guard the saturating_sub edge: passes=1 → published exactly once, no underflow.
        let mut pending = BTreeMap::new();
        let p1 = plan_withdrawals(&set(&["a", "b"]), &set(&["a"]), &mut pending, 1);
        assert_eq!(p1, vec!["b".to_string()]);
        assert!(pending.is_empty());
        assert!(plan_withdrawals(&set(&["a"]), &set(&["a"]), &mut pending, 1).is_empty());
    }

    // ── Finding 2: withdrawal hysteresis (a transient detection blip must not tombstone) ──

    /// Run one announce pass's withdrawal pipeline exactly as `announce_models_inner`: grace-adjust
    /// `desired` (vs the raw `detected` set) into `effective`, run `plan_withdrawals`, advance the
    /// baseline. Returns the models tombstoned this pass.
    fn withdraw_pass(
        last: &mut BTreeSet<String>,
        absence: &mut BTreeMap<String, u8>,
        pending: &mut BTreeMap<String, u8>,
        desired: &[&str],
        detected: &[&str],
        grace: u8,
    ) -> Vec<String> {
        let effective = apply_absence_grace(last, &set(desired), &set(detected), absence, grace);
        let withdrawn = plan_withdrawals(last, &effective, pending, WITHDRAW_REPUBLISH_PASSES);
        *last = effective;
        withdrawn
    }

    #[test]
    fn f2_transient_single_pass_vanish_does_not_tombstone() {
        // Pass 1: {a,b} announced & detected. Pass 2: b's engine blips — b vanishes from detection
        // (auto-mode partial Ok) and is not re-detected. With grace=2 it must NOT be tombstoned.
        // Pass 3: b is back → still never withdrawn, and no lingering countdown/streak.
        let (mut last, mut abs, mut pend) = (BTreeSet::new(), BTreeMap::new(), BTreeMap::new());
        assert!(withdraw_pass(&mut last, &mut abs, &mut pend, &["a", "b"], &["a", "b"], 2).is_empty());
        let w2 = withdraw_pass(&mut last, &mut abs, &mut pend, &["a"], &["a"], 2); // b vanished (blip)
        assert!(w2.is_empty(), "a one-pass detection blip must not tombstone");
        assert!(last.contains("b"), "b held in the baseline through the grace window");
        let w3 = withdraw_pass(&mut last, &mut abs, &mut pend, &["a", "b"], &["a", "b"], 2); // b back
        assert!(w3.is_empty(), "b returned within grace → never withdrawn");
        assert!(pend.is_empty() && abs.is_empty(), "no lingering countdown/streak");
    }

    #[test]
    fn f2_policy_withdrawal_of_a_still_detected_model_evicts_immediately() {
        // b is still DETECTED but no longer `desired` (operator un-shared it / flipped to Private).
        // Intentional withdrawal → tombstoned at once, no grace, no streak tracked.
        let (mut last, mut abs, mut pend) = (set(&["a", "b"]), BTreeMap::new(), BTreeMap::new());
        let w = withdraw_pass(&mut last, &mut abs, &mut pend, &["a"], &["a", "b"], 2);
        assert_eq!(w, vec!["b".to_string()], "policy drop of a still-detected model evicts now");
        assert!(!last.contains("b"));
        assert!(abs.is_empty(), "no streak for an intentional withdrawal");
    }

    #[test]
    fn f2_genuine_vanish_tombstones_after_the_grace_window() {
        // b's engine goes away for good: not withdrawn on the first missing pass, withdrawn on the
        // second consecutive miss (grace=2).
        let (mut last, mut abs, mut pend) = (set(&["a", "b"]), BTreeMap::new(), BTreeMap::new());
        let w1 = withdraw_pass(&mut last, &mut abs, &mut pend, &["a"], &["a"], 2); // miss 1
        assert!(w1.is_empty(), "grace holds b on the first missing pass");
        let w2 = withdraw_pass(&mut last, &mut abs, &mut pend, &["a"], &["a"], 2); // miss 2 → withdraw
        assert_eq!(w2, vec!["b".to_string()], "withdrawn after the grace window");
        assert!(!last.contains("b"));
    }

    #[test]
    fn f2_grace_of_one_is_immediate_withdrawal_the_pre_hysteresis_behaviour() {
        // grace<=1 disables hysteresis: a vanished model is withdrawn on the first missing pass.
        let (mut last, mut abs, mut pend) = (set(&["a", "b"]), BTreeMap::new(), BTreeMap::new());
        let w = withdraw_pass(&mut last, &mut abs, &mut pend, &["a"], &["a"], 1);
        assert_eq!(w, vec!["b".to_string()]);
    }

    fn detected(canonical: &str) -> DetectedModel {
        DetectedModel {
            engine_ref: "qwen2.5:7b".into(),
            canonical_id: canonical.into(),
            family: "qwen2".into(),
            params: "7.6b".into(),
            quant: "q4_k_m".into(),
            size_bytes: 42,
            weight_digest: String::new(),
        }
    }

    #[test]
    fn peer_record_keys_on_engine_handle_and_carries_canonical_id() {
        let r = build_peer_record(
            &detected("qwen2/7.6b/q4_k_m/abcd0123abcd0123"),
            "qwen2.5:7b",
            "oh-peer",
            "12D3KooWlibp2p",
            "deadbeef",
            "10.0.0.5",
            4001,
        );
        assert_eq!(r.peer_id, "oh-peer");
        assert_eq!(r.model_id, "qwen2.5:7b"); // engine handle is the DHT key consumers request
        assert_eq!(r.canonical_model_id, "qwen2/7.6b/q4_k_m/abcd0123abcd0123"); // precise, for filtering
        assert_eq!(r.libp2p_peer_id, "12D3KooWlibp2p");
        assert_eq!(r.public_key, "deadbeef");
        assert_eq!(r.port, 4001);
    }

    #[test]
    fn peer_record_keys_on_engine_handle_even_without_canonical_id() {
        let r = build_peer_record(&detected(""), "qwen2.5:7b", "oh", "lib", "pk", "", 0);
        assert_eq!(r.model_id, "qwen2.5:7b"); // always the engine handle
        assert_eq!(r.canonical_model_id, "");
    }

    #[test]
    fn a_canonical_id_the_network_would_refuse_is_left_out_of_the_record() {
        let r = build_peer_record(&detected("my model (v2)/7b/int4/abcd0123abcd0123"), "qwen2.5:7b", "oh", "lib", "pk", "", 0);
        assert_eq!(r.model_id, "qwen2.5:7b");
        assert_eq!(r.canonical_model_id, "");
    }

    #[test]
    fn every_model_is_announced_under_a_name_the_network_accepts() {
        use openhydra_protocol::model_id::is_valid_model_id;
        let refs = [
            "qwen2.5:7b",
            "Qwen/Qwen2.5-7B-Instruct",
            "sd_xl_base_1.0.safetensors",
            "flux1-dev workflow",
            "/data/models/Qwen2.5-7B",
            "SDXL\\juggernaut.safetensors",
            "Flux (dev)",
            "x\" onclick=\"y",
        ];
        let names = PublicNames::from_engine_refs(refs);
        for r in refs {
            let public = names.public(r);
            assert!(is_valid_model_id(public), "{r:?} -> {public:?}");
            // A request for the announced name is served by the engine id, both ways round.
            assert_eq!(names.engine_ref(public), r);
            assert_eq!(names.engine_ref(r), r, "a raw engine id still names its own model");
            let rec = build_peer_record(&detected(""), public, "oh", "lib", "pk", "", 0);
            assert_eq!(rec.model_id, public);
        }
        // Names the network already accepts are announced unchanged; the others are cleaned up, and a
        // weight file (a ComfyUI checkpoint) is announced under its stem.
        assert_eq!(names.public("qwen2.5:7b"), "qwen2.5:7b");
        assert_eq!(names.public("/data/models/Qwen2.5-7B"), "Qwen2.5-7B");
        assert_eq!(names.public("SDXL\\juggernaut.safetensors"), "SDXL/juggernaut");
        assert_eq!(names.public("sd_xl_base_1.0.safetensors"), "sd_xl_base_1.0");
        assert_eq!(names.public("Flux (dev)"), "Flux-dev");
        assert_eq!(names.renamed().len(), 5);
        // An unknown name maps to itself (the engine refuses it, or the share gate does).
        assert_eq!(names.engine_ref("nope"), "nope");
    }

    // ── per-model share policy ──
    // The policy logic (modes, migration, load/save, hot-reload semantics) is covered in
    // `crate::share_policy`. This test pins the provider-specific invariant: the policy gates on the
    // engine id that the announced `model_id` resolves back to — so an allowlisted model is
    // announced+servable (under a path id too) and a de-selected sibling on the same node is not.

    #[test]
    fn share_gate_key_is_the_engine_id_the_announced_name_resolves_to() {
        let policy = SharePolicy::share_list(["qwen2.5:7b", "/data/models/Qwen2.5-7B"]);
        let names = PublicNames::from_engine_refs(["qwen2.5:7b", "qwen2.5:0.5b", "/data/models/Qwen2.5-7B"]);
        for engine in ["qwen2.5:7b", "/data/models/Qwen2.5-7B"] {
            let served = build_peer_record(&detected("q/7b/x/y"), names.public(engine), "oh", "lib", "pk", "", 0);
            assert!(policy.is_shared(names.engine_ref(&served.model_id)), "{engine}");
        }
        assert!(!policy.is_shared(names.engine_ref("qwen2.5:0.5b"))); // a different handle on the same node → refused
        // The policy, as the desktop writes it (engine ids), survives a load: a path id is not
        // rewritten to a name the gate never checks.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share.json");
        policy.write_atomic(&path).unwrap();
        let loaded = SharePolicy::load(&path).unwrap();
        assert!(loaded.is_shared("/data/models/Qwen2.5-7B"));
    }

    // ── M4-base: the pure reach-gate decision ──
    mod scope_gate_tests {
        use super::super::{claims_gate, scope_gate};
        use crate::share_policy::Scope;
        use crate::swarms::{approve_member, build_enrollment_request, create_swarm, SwarmAuthorizer};
        use openhydra_network::identity::Identity;
        use openhydra_network::membership::credential_member_peer_id;

        const OWN: &str = "12D3KooWOwnNode";
        const HOUR: u64 = 3600;

        #[test]
        fn global_is_open_to_anyone_no_credential_needed() {
            assert!(scope_gate(Scope::Global, "m", "12D3KooWStranger", &[OWN], None, None, None, 0).is_ok());
        }

        #[test]
        fn device_is_loopback_only() {
            // Our own node (self-serve) passes; any other peer is refused as device-only.
            assert!(scope_gate(Scope::Device, "m", OWN, &[OWN], None, None, None, 0).is_ok());
            let err = scope_gate(Scope::Device, "m", "12D3KooWOther", &[OWN], None, None, None, 0).unwrap_err();
            assert!(err.0.contains("device-only") && !err.1);
        }

        #[test]
        fn private_self_serve_needs_no_credential() {
            assert!(scope_gate(Scope::Private, "m", OWN, &[OWN], None, None, None, 0).is_ok());
        }

        #[test]
        fn private_without_an_authorizer_is_refused_fail_closed() {
            let err = scope_gate(Scope::Private, "m", "12D3KooWMember", &[OWN], None, None, None, 0).unwrap_err();
            assert!(err.0.contains("no swarm configured") && !err.1, "device-only-style, not a swarm-counter refusal");
        }

        #[test]
        fn private_admits_a_valid_member_and_refuses_a_stranger() {
            let owner_dir = tempfile::tempdir().unwrap();
            let member = Identity::load_or_create(&tempfile::tempdir().unwrap().path().join("id")).unwrap();
            let swarm = create_swarm(owner_dir.path(), "rig", 1_000).unwrap();
            let req = build_enrollment_request(&member, &swarm.swarm_public_key, "m", 2_000).unwrap();
            let approved = approve_member(owner_dir.path(), &swarm.swarm_public_key, &req.magnet, "m", 24 * HOUR, 3_000).unwrap();
            let member_peer = credential_member_peer_id(&approved.credential).unwrap().to_string();
            let auth = SwarmAuthorizer::new(owner_dir.path().to_path_buf());

            // Valid credential bound to the connecting member → proceed.
            assert!(scope_gate(Scope::Private, "m", &member_peer, &[OWN], None, Some(&approved.credential), Some(&auth), 4_000).is_ok());
            // A stranger with no credential → refused, and it counts as a swarm refusal.
            let err = scope_gate(Scope::Private, "m", "12D3KooWStranger", &[OWN], None, None, Some(&auth), 4_000).unwrap_err();
            assert!(err.1, "a credential-gate refusal bumps the swarm counter");
            // `Unknown` scope is gated exactly like `Private` (fail-closed): the same stranger is refused.
            assert!(scope_gate(Scope::Unknown, "m", "12D3KooWStranger", &[OWN], None, None, Some(&auth), 4_000).is_err());
        }

        #[test]
        fn a_model_bound_to_one_swarm_refuses_a_member_of_another() {
            let owner_dir = tempfile::tempdir().unwrap();
            let member = Identity::load_or_create(&tempfile::tempdir().unwrap().path().join("id")).unwrap();
            let team_a = create_swarm(owner_dir.path(), "team a", 1_000).unwrap();
            let team_b = create_swarm(owner_dir.path(), "team b", 1_000).unwrap();
            let req = build_enrollment_request(&member, &team_a.swarm_public_key, "m", 2_000).unwrap();
            let approved = approve_member(owner_dir.path(), &team_a.swarm_public_key, &req.magnet, "m", 24 * HOUR, 3_000).unwrap();
            let member_peer = credential_member_peer_id(&approved.credential).unwrap().to_string();
            let auth = SwarmAuthorizer::new(owner_dir.path().to_path_buf());
            let only = |pk: &str| std::collections::BTreeSet::from([pk.to_ascii_lowercase()]);
            let gate = |allowed: Option<&std::collections::BTreeSet<String>>| {
                scope_gate(Scope::Private, "m", &member_peer, &[OWN], allowed, Some(&approved.credential), Some(&auth), 4_000)
            };

            // Unbound: any swarm this rig owns, as before.
            assert!(gate(None).is_ok());
            // Bound to the member's own swarm: served.
            assert!(gate(Some(&only(&team_a.swarm_public_key))).is_ok());
            // Bound to the other swarm: refused, and counted as a swarm refusal.
            let err = gate(Some(&only(&team_b.swarm_public_key))).unwrap_err();
            assert!(err.0.contains("not shared with your swarm") && err.1, "{err:?}");
            // Bound to nothing anyone holds (an empty intersection): refused.
            assert!(gate(Some(&std::collections::BTreeSet::new())).is_err());
        }

        /// Private swarms v2 (2 Dec 2026): a member's provider serves the swarm (it holds Provide),
        /// but only the models its owner bound to that swarm; an unbound Private model stays as
        /// private as it was (open to swarms this node owns, and it owns none).
        #[test]
        fn a_members_provider_serves_the_swarm_only_what_is_bound_to_it() {
            let owner_dir = tempfile::tempdir().unwrap();
            let provider_dir = tempfile::tempdir().unwrap();
            let id = |n: &str| Identity::load_or_create(&tempfile::tempdir().unwrap().path().join(n)).unwrap();
            let (provider, consumer) = (id("p"), id("c"));
            let swarm = create_swarm(owner_dir.path(), "acme", 1_000).unwrap().swarm_public_key;
            let approve = |who: &Identity| {
                let req = build_enrollment_request(who, &swarm, "m", 2_000).unwrap();
                approve_member(owner_dir.path(), &swarm, &req.magnet, "m", 24 * HOUR, 3_000).unwrap()
            };
            crate::swarms::accept_credential(provider_dir.path(), &provider, &approve(&provider).magnet, "", 3_500).unwrap();
            let cred = approve(&consumer).credential;
            let peer = credential_member_peer_id(&cred).unwrap().to_string();
            let auth = SwarmAuthorizer::new(provider_dir.path().to_path_buf());
            let bound = std::collections::BTreeSet::from([swarm.clone()]);
            assert!(scope_gate(Scope::Private, "m", &peer, &[OWN], Some(&bound), Some(&cred), Some(&auth), 4_000).is_ok());
            // An alias (a name not detected here) with that same binding: refused through a swarm this
            // node only serves (review 2 Dec: it could name an unbound Private model).
            let err = super::super::scope_gate_named(Scope::Private, "secret", &peer, &[OWN], Some(&bound), Some(&cred), Some(&auth), 4_000, true).unwrap_err();
            assert!(err.0.contains("not shared with your swarm"), "{err:?}");
            let err = scope_gate(Scope::Private, "m", &peer, &[OWN], None, Some(&cred), Some(&auth), 4_000).unwrap_err();
            assert!(err.0.contains("not shared with your swarm"), "{err:?}");
        }

        /// Credentials v2 (task 1.4): the models and teams claims, and what passes without them.
        #[test]
        fn a_credentials_models_and_teams_claims_are_enforced() {
            let cred = |models: &[&str], teams: &[&str]| {
                let mut c = openhydra_network::membership::MembershipCredential::new_unsigned("ab".repeat(32), "", "x", 1, 2).schema3();
                c.models = models.iter().map(|s| s.to_string()).collect();
                c.teams = teams.iter().map(|s| s.to_string()).collect();
                c
            };
            let names = vec!["qwen3:8b".to_string(), "qwen3/8b/q4".to_string()];
            let digest = "deadbeef";
            let ok = |c: &openhydra_network::membership::MembershipCredential, known: bool, t: Option<&std::collections::BTreeSet<String>>, any: bool| {
                claims_gate(Some(c), known, &names, digest, t, any)
            };
            // No claims: as before.
            assert!(ok(&cred(&[], &[]), true, None, false).is_ok());
            // A model list: by any of its names, and the digest when given.
            assert!(ok(&cred(&["qwen3/8b/q4"], &[]), true, None, false).is_ok());
            assert!(ok(&cred(&["qwen3:8b@sha256:DEADBEEF"], &[]), true, None, false).is_ok());
            assert_eq!(ok(&cred(&["qwen3:8b@sha256:00"], &[]), true, None, false), Err("is not covered by your credential's models"));
            assert!(ok(&cred(&["llama3"], &[]), true, None, false).is_err());
            assert!(ok(&cred(&["qwen3:8b"], &[]), false, None, false).is_err(), "an unrecognised name could be anything");
            // Teams.
            let research = std::collections::BTreeSet::from(["research".to_string()]);
            assert!(ok(&cred(&[], &["research", "ops"]), true, Some(&research), true).is_ok());
            assert_eq!(ok(&cred(&[], &["ops"]), true, Some(&research), true), Err("is shared with other teams"));
            assert!(ok(&cred(&[], &[]), true, Some(&research), true).is_err(), "no team claim");
            assert!(ok(&cred(&[], &["research"]), false, None, true).is_err(), "unrecognised name, teams in use");
            // A reason never carries the claims.
            let e = ok(&cred(&["secret-model"], &["secret-team"]), true, Some(&research), true).unwrap_err();
            assert!(!e.contains("secret"));
        }

        #[test]
        fn the_co_located_consumer_counts_as_this_machine() {
            const CONSUMER: &str = "12D3KooWDesktopConsumer";
            for scope in [Scope::Device, Scope::Private, Scope::Unknown] {
                assert!(scope_gate(scope, "m", CONSUMER, &[OWN, CONSUMER], None, None, None, 0).is_ok(), "{scope:?}");
                assert!(scope_gate(scope, "m", "12D3KooWOther", &[OWN, CONSUMER], None, None, None, 0).is_err(), "{scope:?}");
            }
        }
    }

    #[test]
    fn a_paid_serve_grows_its_reservation_until_the_window_is_full() {
        let dir = tempfile::tempdir().unwrap();
        let net = openhydra_network::handle::NetworkHandle::start(openhydra_network::node::NodeConfig {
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
        let provider = Provider::new(StubAdapter, net);
        // The consumer owes 56,000 tokens on unsettled serves.
        provider.serve_commitments.lock().unwrap().insert([1; 16], ServeCommitment {
            model_id: "m".into(), tokens: 56_000, recorded_ms: now_unix_ms(), served_peer: "c".into(), delivered: true, wallet: None,
        });
        // The serve itself is a stream whose consumer has read 3,000 tokens of it so far: its
        // reservation already counts them, so its commitment isn't counted again.
        provider.serve_commitments.lock().unwrap().insert([9; 16], ServeCommitment {
            model_id: "m".into(), tokens: 3_000, recorded_ms: now_unix_ms(), served_peer: "c".into(), delivered: true, wallet: None,
        });
        let running = |tokens| Running { id: 7, tokens, nonce: [9; 16] };
        provider.paid_generating.lock().unwrap().insert("c".into(), vec![running(4_096)]);
        let r = PaymentReservation { generating: Arc::clone(&provider.paid_generating), peer: "c".into(), id: 7, initial: 4_096 };
        let mut budget = provider.serve_budget(Some(&r));
        // A stream asks after every token: it grows a step at a time while 56,000 + the
        // reservation fits in 65,536, so it runs to 9,216 and stops there.
        let stopped_at = (1..u64::MAX).find(|sent| !budget(*sent)).unwrap();
        assert_eq!(stopped_at, 9_216);
        assert_eq!(provider.paid_generating.lock().unwrap()["c"], vec![running(9_216)]);
        // A free serve has no budget to run out of.
        assert!(provider.serve_budget(None)(u64::MAX));
        drop(budget);
        drop(r);
        assert!(provider.paid_generating.lock().unwrap().get("c").is_none(), "released when the serve ends");
    }

    /// Review round 4 M4: a finished stream counts against the window for all it generated, read or
    /// not (its reservation ended with it); a running one only through its reservation.
    #[test]
    fn a_finished_streams_unread_output_counts_against_the_window() {
        let mut map = HashMap::new();
        map.insert([1; 16], ServeCommitment {
            model_id: "m".into(), tokens: 100, recorded_ms: 5, served_peer: "c".into(), delivered: true, wallet: None,
        });
        let generated: HashMap<[u8; 16], u64> = [([1; 16], 900), ([2; 16], 700), ([3; 16], 50)].into();
        let running = [Running { id: 1, tokens: 64, nonce: [3; 16] }];
        let mut owed: Vec<u64> = unsettled_of(&map, "c", &running, &generated).iter().map(|u| u.tokens).collect();
        owed.sort();
        assert_eq!(owed, vec![700, 900], "read 100 of 900: owes for 900; never read: 700; running: by its reservation");
        assert!(unsettled_of(&map, "other", &[], &HashMap::new()).is_empty());
    }

    #[test]
    fn each_base_wallet_has_its_own_running_total_and_signs_only_its_own_serves() {
        use openhydra_protocol::settlement::{evm_address, sign_evm_claim, ChainDomain, Eip712Domain};
        let dir = tempfile::tempdir().unwrap();
        let net = openhydra_network::handle::NetworkHandle::start(openhydra_network::node::NodeConfig {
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
        let domain = Eip712Domain { chain_id: 8453, verifying_contract: [7; 20] };
        let provider = Provider::new(StubAdapter, net).with_settlement_chain(Some(ChainDomain::Base(domain.clone())));
        let w1 = k256::ecdsa::SigningKey::from_slice(&[1; 32]).unwrap();
        let w2 = k256::ecdsa::SigningKey::from_slice(&[2; 32]).unwrap();
        let (a1, a2) = (evm_address(w1.verifying_key()), evm_address(w2.verifying_key()));
        let consumer = ed25519_dalek::SigningKey::from_bytes(&[5; 32]);
        let payload = openhydra_protocol::receipts::payload_from_bytes(
            &[9; 32], consumer.verifying_key().as_bytes(), "m", 10, &[3; 16], 1, None, "",
            Some(500), Some(openhydra_protocol::payout::SettlementAsset::Usdc), Some(1),
        )
        .unwrap();
        let claim_by = |w: &k256::ecdsa::SigningKey| {
            let expires_at = now_unix_ms() / 1000 + openhydra_protocol::settlement::CLAIM_LIFETIME_SECS;
            let c = crate::receipt::claim_for(&payload, expires_at).unwrap();
            crate::receipt::ClaimSig { expires_at, sig: sign_evm_claim(w, &domain, &c).to_vec() }
        };
        // The serve was requested with wallet 1.
        provider.serve_commitments.lock().unwrap().insert([3; 16], ServeCommitment {
            model_id: "m".into(), tokens: 10, recorded_ms: now_unix_ms(), served_peer: "c".into(), delivered: true, wallet: Some(a1),
        });
        let kept = provider.check_settlement_claim(&payload, Some(&claim_by(&w1))).unwrap().unwrap();
        assert_eq!(kept.signer, Some(a1));
        // A claim from another wallet is refused: it isn't the one the serve named.
        assert!(provider.check_settlement_claim(&payload, Some(&claim_by(&w2))).unwrap_err().contains("not 0x"));
        // Each wallet's running total is its own (review round 3, S1): as on-chain.
        assert_ne!(provider.settled_key(&payload, Some(a1)), provider.settled_key(&payload, Some(a2)));
        assert!(provider.settled_key(&payload, Some(a1)).ends_with(&format!("@0x{}", hex::encode(a1))));
    }

    struct StubAdapter;
    impl EngineAdapter for StubAdapter {
        fn engine_name(&self) -> &'static str {
            "stub"
        }
        fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
            Ok(vec![])
        }
        fn serve_stream(
            &self,
            _req: &InferenceRequest,
            on_delta: &mut dyn FnMut(&str),
        ) -> Result<ServeOutcome, AdapterError> {
            on_delta("Hello");
            on_delta(" world");
            Ok(ServeOutcome { tokens: 5, done: true, engine: Default::default(), tool_calls: Vec::new(), hit_token_limit: false })
        }
    }

    fn serve_request_bytes() -> Vec<u8> {
        let req = ServeRequest {
            reply_to: "12D3KooWConsumer".into(),
            model_ref: "qwen2.5:7b".into(),
            messages: vec![],
            max_tokens: None,
            temperature: None,
            tools: Vec::new(),
            think: None,
            nonce: [0u8; 16],
            credential: None, deterministic: None, settlement_peg: None, settlement_domain: None, settlement_wallet: None, stream_hold_ms: None, stream_whole: false,
        };
        let mut data = vec![SERVE_REQUEST];
        data.extend_from_slice(&req.encode());
        data
    }

    #[test]
    fn serves_an_inbound_request_into_a_framed_completion() {
        let response = handle_serve_inbound(&serve_request_bytes(), &StubAdapter);
        let chunks = parse_response(&response).unwrap();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0], ServeChunk::Delta("Hello".into()));
        assert_eq!(chunks[1], ServeChunk::Delta(" world".into()));
        assert!(matches!(chunks[2], ServeChunk::Done { tokens: 5, .. }));
    }

    #[test]
    fn rejects_unknown_method_byte() {
        let response = handle_serve_inbound(&[0xEE, 1, 2, 3], &StubAdapter);
        let chunks = parse_response(&response).unwrap();
        assert!(matches!(chunks.as_slice(), [ServeChunk::Error(_)]));
    }

    fn receipt_limiter() -> Arc<RateLimiter> {
        // The exact config wired onto Provider.receipt_rl, so a bad constant
        // (e.g. burst=0 → sheds every receipt) is caught here.
        Arc::new(RateLimiter::new(RateLimitConfig {
            rps: RECEIPT_RATE_RPS,
            burst: RECEIPT_RATE_BURST,
            max_inflight: 0,
            max_tracked: RECEIPT_RATE_MAX_TRACKED,
        }))
    }

    #[test]
    fn v5_denomination_gate_rejects_only_a_real_mismatch() {
        use openhydra_protocol::payout::SettlementAsset;
        let usdc = Some(SettlementAsset::Usdc);
        let our = Some(1_200u64);

        // Matching asset + peg → accepted.
        assert!(check_settlement_denomination(Some(9_600), usdc, Some(1_200), our).is_ok());
        // A provider that charges refuses a receipt that pays nothing.
        assert!(check_settlement_denomination(None, None, None, our).is_err());
        // A non-crypto receipt on a peg-less provider is fine (nothing to settle).
        assert!(check_settlement_denomination(None, None, None, None).is_ok());

        // Review A: a crypto voucher (cumulative present) on a provider with NO peg → fail-CLOSED,
        // rather than silently co-signing an unvalidated denomination on misconfiguration.
        assert!(check_settlement_denomination(Some(9_600), usdc, Some(9_999), None).is_err());

        // A peg the provider never agreed to → rejected (the core v5 payoff).
        assert!(check_settlement_denomination(Some(9_600), usdc, Some(2_400), our).is_err());
        // A crypto receipt missing the peg or asset entirely → rejected.
        assert!(check_settlement_denomination(Some(9_600), usdc, None, our).is_err());
        assert!(check_settlement_denomination(Some(9_600), None, Some(1_200), our).is_err());
    }

    #[test]
    fn es8_receipt_limiter_admits_burst_then_sheds_then_refills() {
        let rl = receipt_limiter();
        let t = 1_000_000u64;
        for _ in 0..(RECEIPT_RATE_BURST as usize) {
            assert!(rl.try_acquire("12D3KooWPeerA", t).is_ok());
        }
        assert!(
            rl.try_acquire("12D3KooWPeerA", t).is_err(),
            "burst exhausted at the same instant → shed before any crypto"
        );
        // ~1s later the sustained rate has refilled tokens → admits again.
        assert!(rl.try_acquire("12D3KooWPeerA", t + 1000).is_ok());
    }

    #[test]
    fn es8_receipt_limiter_is_per_peer_not_global() {
        // A flooding peer exhausting its own bucket must not shed a well-behaved
        // peer's settlement — the whole point of keying on the authenticated sender.
        let rl = receipt_limiter();
        let t = 2_000_000u64;
        for _ in 0..(RECEIPT_RATE_BURST as usize) {
            assert!(rl.try_acquire("12D3KooWFlooder", t).is_ok());
        }
        assert!(rl.try_acquire("12D3KooWFlooder", t).is_err(), "flooder exhausted its bucket");
        assert!(
            rl.try_acquire("12D3KooWHonest", t).is_ok(),
            "an unrelated peer has its own independent bucket"
        );
    }

    fn test_receipt(nonce: [u8; 16], tokens: u64) -> CoSignedReceipt {
        use openhydra_protocol::crypto_agility::SigAlg;
        use openhydra_protocol::receipts::{build_receipt, ReceiptPayload};
        use ed25519_dalek::SigningKey;
        let consumer = SigningKey::from_bytes(&[3u8; 32]);
        let provider = SigningKey::from_bytes(&[5u8; 32]);
        let payload = ReceiptPayload {
            sig_alg: SigAlg::Ed25519,
            provider: provider.verifying_key(),
            consumer: consumer.verifying_key(),
            model_id: "qwen2.5/7b/q4_k_m/abcd0123abcd0123".to_string(),
            tokens,
            nonce,
            ts_unix_ms: 1_700_000_000_000,
            completion_tokens: None,
            canonical_model_id: String::new(),
            cumulative_amount: None,
            settlement_asset: None,
            peg_micros_per_credit: None,
        };
        build_receipt(payload, &consumer, &provider)
    }

    #[test]
    fn ledger_receipt_persists_when_store_present_and_is_replay_safe() {
        let store = Store::open_in_memory().unwrap();
        let receipt = test_receipt([11u8; 16], 128);

        ledger_receipt(Some(&store), Some(&receipt));
        assert_eq!(store.receipt_count().unwrap(), 1);

        // Replaying the same receipt must not add a second row.
        ledger_receipt(Some(&store), Some(&receipt));
        assert_eq!(store.receipt_count().unwrap(), 1);
    }

    #[test]
    fn ledger_receipt_is_a_noop_without_a_store_or_receipt() {
        let store = Store::open_in_memory().unwrap();
        // No receipt to ledger.
        ledger_receipt(Some(&store), None);
        assert_eq!(store.receipt_count().unwrap(), 0);
        // No store configured → nothing persisted, no panic.
        let receipt = test_receipt([22u8; 16], 64);
        ledger_receipt(None, Some(&receipt));
    }

    // ---- B-S1 / B-S7: serve-commitment binding ---------------------------------------

    fn commit(map: &mut HashMap<[u8; 16], ServeCommitment>, n: [u8; 16], model: &str, tokens: u64, now: u64) {
        map.insert(n, ServeCommitment { model_id: model.into(), tokens, recorded_ms: now, served_peer: "c".into(), delivered: true, wallet: None });
    }

    #[test]
    fn commitment_accepts_match_once_then_rejects_replay() {
        let now = 1_000_000u64;
        let mut map = HashMap::new();
        commit(&mut map, [7u8; 16], "qwen2.5:7b", 100, now);
        assert!(validate_and_consume_commitment(&mut map, &[7u8; 16], "qwen2.5:7b", 100, now, now, "c", "c").is_ok());
        // Single-use: the commitment is consumed, so a replay of the same receipt is rejected.
        assert!(validate_and_consume_commitment(&mut map, &[7u8; 16], "qwen2.5:7b", 100, now, now, "c", "c")
            .unwrap_err()
            .contains("no serve commitment"));
    }

    #[test]
    fn commitment_allows_underclaim_rejects_overclaim() {
        let now = 1_000_000u64;
        let mut map = HashMap::new();
        commit(&mut map, [8u8; 16], "m", 100, now);
        // Claiming fewer tokens than served is harmless (only reduces the provider's credit).
        assert!(validate_and_consume_commitment(&mut map, &[8u8; 16], "m", 40, now, now, "c", "c").is_ok());
        // The B-S1 attack — claiming more than served — is rejected.
        commit(&mut map, [9u8; 16], "m", 100, now);
        assert!(validate_and_consume_commitment(&mut map, &[9u8; 16], "m", u64::MAX, now, now, "c", "c")
            .unwrap_err()
            .contains("exceed"));
    }

    #[test]
    fn commitment_rejects_unknown_nonce_and_model_mismatch() {
        let now = 1_000_000u64;
        let mut map = HashMap::new();
        assert!(validate_and_consume_commitment(&mut map, &[1u8; 16], "m", 1, now, now, "c", "c")
            .unwrap_err()
            .contains("no serve commitment"));
        // Right nonce, wrong model → reject (no cross-model misattribution).
        commit(&mut map, [2u8; 16], "cheap-model", 100, now);
        assert!(validate_and_consume_commitment(&mut map, &[2u8; 16], "expensive-model", 100, now, now, "c", "c")
            .unwrap_err()
            .contains("model"));
    }

    #[test]
    fn a_swarm_member_may_attest_the_private_model_it_was_served() {
        let now = 10 * PRIVATE_ATTEST_WINDOW_MS;
        let mut m = HashMap::new();
        assert!(private_member_in(&m, "member", "rig-model", now).is_none(), "not before passing the gate");
        note_private_member_in(&mut m, "member", "rig-model", now, 7u8);
        assert_eq!(private_member_in(&m, "member", "rig-model", now + PRIVATE_ATTEST_WINDOW_MS), Some(&7));
        assert!(private_member_in(&m, "member", "rig-model", now + PRIVATE_ATTEST_WINDOW_MS + 1).is_none(), "expires");
        assert!(private_member_in(&m, "member", "other-model", now).is_none(), "only the model it passed for");
        assert!(private_member_in(&m, "stranger", "rig-model", now).is_none(), "only that peer");
        // Bounded: a full map forgets expired pairs, then the oldest…
        for i in 0..MAX_PRIVATE_ATTEST_PAIRS as u64 {
            note_private_member_in(&mut m, &format!("p{i}"), "m", now + i, 0);
        }
        assert_eq!(m.len(), MAX_PRIVATE_ATTEST_PAIRS);
        // …but refreshing a pair already there evicts nobody (review A3).
        let before: std::collections::HashSet<_> = m.keys().cloned().collect();
        note_private_member_in(&mut m, "p5", "m", now + 10 * MAX_PRIVATE_ATTEST_PAIRS as u64, 0);
        assert_eq!(m.keys().cloned().collect::<std::collections::HashSet<_>>(), before);
    }

    /// Round 8 L8-4: a peer switches models at most once per window, however it alternates.
    #[test]
    fn a_peer_switches_models_at_most_once_a_window() {
        let mut m = HashMap::new();
        assert!(note_score_model(&mut m, "p", "x".into(), 0));
        assert!(note_score_model(&mut m, "p", "x".into(), 10), "the same model, again and again");
        assert!(!note_score_model(&mut m, "p", "y".into(), 20), "a switch too soon");
        assert!(note_score_model(&mut m, "p", "y".into(), SCORE_SWITCH_MIN_MS), "a switch after the window");
        assert!(!note_score_model(&mut m, "p", "x".into(), SCORE_SWITCH_MIN_MS + 1), "and back: too soon");
        assert!(note_score_model(&mut m, "q", "x".into(), 20), "per peer");
    }

    /// Round 8 O8-4 / round 9 B9-7: a provider charging on Solana won't take payment for a handle
    /// too long to settle there; off Solana the length doesn't matter.
    #[test]
    fn a_handle_too_long_to_settle_is_not_charged_for() {
        use openhydra_protocol::settlement::{ChainDomain, SolanaDomain};
        let long = "m".repeat(openhydra_protocol::settlement::MAX_CLAIM_MODEL_ID_LEN + 1);
        let req = |model: String, domain: Option<String>| ServeRequest {
            reply_to: "c".into(), model_ref: model, messages: vec![],
            max_tokens: Some(16), temperature: None, tools: Vec::new(), think: None, nonce: [5u8; 16],
            credential: None, deterministic: None, settlement_peg: Some(10), settlement_domain: domain, settlement_wallet: None, stream_hold_ms: None, stream_whole: false,
        };
        let (_dir, provider) = test_provider(StubAdapter);
        let chain = ChainDomain::Solana(SolanaDomain { program_id: [1; 32], cluster: [2; 32] });
        let fp = chain.fingerprint();
        let provider = provider.with_settlement_peg(10).with_settlement_chain(Some(chain));
        let refused = provider.payment_gate(&req(long.clone(), Some(fp.clone())), "c").err().expect("refused");
        assert!(matches!(&parse_response(&refused).unwrap()[0], ServeChunk::Error(e) if e.contains("longer than")));
        assert!(provider.payment_gate(&req("qwen2.5:7b".into(), Some(fp)), "c").is_ok());
        let (_dir2, off_chain) = test_provider(StubAdapter);
        assert!(off_chain.with_settlement_peg(10).payment_gate(&req(long, None), "c").is_ok(), "off Solana: any length");
    }

    /// Phase 0.3: this machine's own gateway learns every model its provider shares, whatever the
    /// reach (Device and Private are never announced), and anyone else learns nothing.
    #[test]
    fn only_this_machine_hears_which_models_are_shared() {
        use crate::share_policy::Scope;
        let (_dir, provider) = test_provider(StubAdapter);
        let mut provider = provider.with_self_consumer(Some("12D3KooWDesktopGateway".into()));
        let mut policy = SharePolicy::share_all();
        policy.mode = crate::share_policy::ShareMode::List;
        policy.models = ["dev", "priv", "pub", "/srv/models/Rig 2"].iter().map(|m| m.to_string()).collect();
        policy.scopes.insert("dev".into(), Scope::Device);
        policy.scopes.insert("priv".into(), Scope::Private);
        policy.scopes.insert("pub".into(), Scope::Global);
        policy.scopes.insert("/srv/models/Rig 2".into(), Scope::Private);
        provider.policy = PolicyWatcher::r#static(policy);
        let detected = |r: &str| DetectedModel {
            engine_ref: r.into(), canonical_id: String::new(), family: String::new(), params: String::new(),
            quant: String::new(), size_bytes: 0, weight_digest: String::new(),
        };
        let all = ["dev", "priv", "pub", "unshared", "/srv/models/Rig 2"];
        provider.detected.lock().unwrap().extend(all.iter().map(|m| (m.to_string(), detected(m))));
        *provider.public_names.lock().unwrap() = PublicNames::from_engine_refs(all);
        let rig2 = provider.public_names.lock().unwrap().public("/srv/models/Rig 2").to_string();
        assert_ne!(rig2, "/srv/models/Rig 2", "a path is served under a cleaned-up name");
        let mut expected = vec!["dev".to_string(), "priv".into(), "pub".into(), rig2];
        expected.sort();
        let own = provider.net.libp2p_peer_id().to_string();
        for asker in [own.as_str(), "12D3KooWDesktopGateway"] {
            let r = provider.own_models_for(asker);
            assert_eq!(r.models, expected, "{asker}: every shared model, by served name; not the unshared one");
            assert_eq!(r.peer_id, provider.net.openhydra_peer_id());
        }
        assert!(provider.own_models_for("12D3KooWSomeoneElse").models.is_empty(), "anyone else hears nothing");
        // Through the dispatcher, as the wire request.
        let wire: OwnModels = serde_json::from_slice(&provider.dispatch("12D3KooWDesktopGateway", &[OWN_MODELS_REQUEST], None)).unwrap();
        assert_eq!(wire.models, expected);
        let wire: OwnModels = serde_json::from_slice(&provider.dispatch("12D3KooWSomeoneElse", &[OWN_MODELS_REQUEST], None)).unwrap();
        assert!(wire.models.is_empty());
    }

    /// Round 9 P9-2 / round 10 X10-1: verifiers of one model take turns; another model's wait
    /// doesn't count.
    #[test]
    fn verifiers_take_turns_on_the_scorer() {
        let mut t = ScoreTurn::default();
        for i in 0..SCORE_TURN_TEXTS {
            assert!(!t.must_yield("q", "x", i as u64));
            t.note("q", "x", true, false, i as u64);
        }
        t.note("p", "y", false, true, 9);
        assert!(!t.must_yield("q", "x", 10), "a verifier of another model isn't a waiter here");
        t.note("p", "x", false, true, 10);
        assert!(t.must_yield("q", "x", 11), "p waits for x: q yields");
        assert!(!t.must_yield("p", "x", 11));
        t.note("p", "x", true, false, 12);
        assert!(!t.must_yield("q", "x", 13), "p got its turn; nobody waiting now");
        t.note("q", "x", false, true, 14);
        assert_eq!(t.waiting.as_ref().map(|(w, _, _)| w.as_str()), Some("q"), "the yielder waits for its turn back");
        assert!(!t.must_yield("p", "x", 15), "p hasn't had its texts yet");
    }

    /// Round 8 G8-1: polls, closes, fetches and receipts go to the control pool; serves don't.
    #[test]
    fn quick_messages_have_their_own_workers() {
        for m in [FETCH_CHUNKS, STREAM_CLOSE, FETCH_RESULT, RECEIPT_REQUEST, RECEIPT_BATCH, OWN_MODELS_REQUEST] {
            assert!(is_control_message(Some(m)));
        }
        for m in [SERVE_REQUEST, SERVE_STREAM, ATTEST_CHALLENGE, PROMPT_SCORE_CHALLENGE] {
            assert!(!is_control_message(Some(m)));
        }
        assert!(!is_control_message(None));
    }

    /// Round 8 N8-1: a private model is gated at its own scope (not the strictest one this node
    /// shares), and a request that passes its gate is remembered for attestation.
    #[test]
    fn a_private_model_is_gated_at_its_own_scope() {
        use crate::share_policy::Scope;
        let (_dir, mut provider) = test_provider(StubAdapter);
        let mut policy = SharePolicy::share_all();
        policy.scopes.insert("rig".into(), Scope::Private);
        policy.scopes.insert("dev".into(), Scope::Device);
        policy.scopes.insert("/srv/models/Rig 2".into(), Scope::Private);
        provider.policy = PolicyWatcher::r#static(policy);
        let detected = |r: &str| DetectedModel {
            engine_ref: r.into(), canonical_id: String::new(), family: String::new(), params: String::new(),
            quant: String::new(), size_bytes: 0, weight_digest: String::new(),
        };
        provider.detected.lock().unwrap().extend([
            ("rig".to_string(), detected("rig")),
            ("dev".to_string(), detected("dev")),
            ("/srv/models/Rig 2".to_string(), detected("/srv/models/Rig 2")),
        ]);
        *provider.public_names.lock().unwrap() = PublicNames::from_engine_refs(["rig", "dev", "/srv/models/Rig 2"]);
        let req = |model: &str| ServeRequest {
            reply_to: "c".into(), model_ref: model.into(), messages: vec![],
            max_tokens: None, temperature: None, tools: Vec::new(), think: None, nonce: [0u8; 16],
            credential: None, deterministic: None, settlement_peg: None, settlement_domain: None, settlement_wallet: None, stream_hold_ms: None, stream_whole: false,
        };
        let refusal = |model: &str, from: &str| {
            provider.scope_refusal(&req(model), &provider.engine_ref_of(model), from).map(|r| match &parse_response(&r).unwrap()[0] {
                ServeChunk::Error(e) => e.clone(),
                other => panic!("{other:?}"),
            })
        };
        // A stranger is refused "rig" as private (needs a credential), not as device-only.
        let why = refusal("rig", "stranger").expect("refused");
        assert!(why.contains("private") && !why.contains("device-only"), "{why}");
        // An unknown alias is still gated at the strictest scope.
        assert!(refusal("alias", "stranger").expect("refused").contains("device-only"));
        // Our own request passes, and is remembered as a member of the private model.
        let own = provider.net.libp2p_peer_id().to_string();
        assert!(refusal("rig", &own).is_none());
        assert!(provider.private_members.lock().unwrap().keys().any(|(p, m)| *p == own && m == "rig"));
        // A private model with a path id is gated at its own scope under its public name, and
        // remembered by its engine id (what an attestation check resolves to).
        let why = refusal("Rig 2", "stranger").expect("refused");
        assert!(why.contains("private") && !why.contains("device-only"), "{why}");
        assert!(refusal("Rig 2", &own).is_none());
        assert!(provider.private_members.lock().unwrap().keys().any(|(p, m)| *p == own && m == "/srv/models/Rig 2"));
    }

    /// Fix plan J (J6): a serve of a private model to a member is metered under the quota class its
    /// credential names; one to a stranger (refused), to a public model, or to our own peer isn't.
    /// The receipt is untouched (metering only).
    #[test]
    fn a_members_serve_is_metered_by_its_quota_class() {
        use crate::share_policy::Scope;
        use crate::swarms::{approve_member, build_enrollment_request, create_swarm, set_member_claims, MemberClaims, SwarmAuthorizer};
        use openhydra_network::identity::Identity;
        use openhydra_network::membership::credential_member_peer_id;
        let owner_dir = tempfile::tempdir().unwrap();
        let member = Identity::load_or_create(&tempfile::tempdir().unwrap().path().join("id")).unwrap();
        let now = now_unix_ms();
        let swarm = create_swarm(owner_dir.path(), "rig", now).unwrap().swarm_public_key;
        let enroll = |at: u64| build_enrollment_request(&member, &swarm, "m", at).unwrap().magnet;
        let first = approve_member(owner_dir.path(), &swarm, &enroll(now), "m", 86_400, now).unwrap();
        // The owner gives the member a quota class; approving again carries it.
        let pk = hex::encode(member.keypair.public().try_into_ed25519().unwrap().to_bytes());
        set_member_claims(owner_dir.path(), &swarm, &pk, MemberClaims { quota_class: "gold".into(), ..Default::default() }).unwrap();
        let cred = approve_member(owner_dir.path(), &swarm, &enroll(now + 1), "m", 86_400, now + 1).unwrap().credential;
        assert_eq!(cred.quota_class, "gold");
        assert!(first.credential.quota_class.is_empty());
        let peer = credential_member_peer_id(&cred).unwrap().to_string();

        let stats = Arc::new(TransferStats::default());
        let (_dir, provider) = test_provider(StubAdapter);
        let mut provider = provider.with_stats(stats.clone()).with_swarm_authorizer(SwarmAuthorizer::new(owner_dir.path().to_path_buf()));
        let mut policy = SharePolicy::share_all();
        policy.scopes.insert("rig".into(), Scope::Private);
        policy.default_global_consent = Some(1);
        provider.policy = PolicyWatcher::r#static(policy);
        let detected = |r: &str| DetectedModel {
            engine_ref: r.into(), canonical_id: String::new(), family: String::new(), params: String::new(),
            quant: String::new(), size_bytes: 0, weight_digest: String::new(),
        };
        provider.detected.lock().unwrap().extend([("rig".to_string(), detected("rig")), ("pub".to_string(), detected("pub"))]);
        *provider.public_names.lock().unwrap() = PublicNames::from_engine_refs(["rig", "pub"]);
        let serve = |model: &str, from: &str, credential: Option<openhydra_network::membership::MembershipCredential>, nonce: u8| {
            let req = ServeRequest {
                reply_to: from.into(), model_ref: model.into(), messages: vec![],
                max_tokens: None, temperature: None, tools: Vec::new(), think: None, nonce: [nonce; 16],
                credential, deterministic: None, settlement_peg: None, settlement_domain: None, settlement_wallet: None, stream_hold_ms: None, stream_whole: false,
            };
            let mut data = vec![SERVE_REQUEST];
            data.extend_from_slice(&req.encode());
            parse_response(&provider.dispatch(from, &data, Some(req))).unwrap()
        };
        let chunks = serve("rig", &peer, Some(cred.clone()), 1);
        assert!(matches!(chunks.last(), Some(ServeChunk::Done { .. })), "{chunks:?}");
        let rows = stats.swarm_usage_rows();
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!((rows[0].swarm.as_str(), rows[0].quota_class.as_str(), rows[0].requests), (swarm.as_str(), "gold", 1));
        // Not metered: a stranger (refused), a public model (credential or not), our own peer.
        assert!(matches!(serve("rig", "12D3KooWStranger", None, 2)[0], ServeChunk::Error(_)));
        let _ = serve("pub", &peer, Some(cred.clone()), 3);
        let own = provider.net.libp2p_peer_id().to_string();
        let _ = serve("rig", &own, Some(cred), 4);
        assert_eq!(stats.swarm_usage_rows(), rows, "nothing else metered");
    }

    #[test]
    fn the_credit_window_bounds_what_a_consumer_takes_unpaid() {
        let now = 10 * DEFAULT_WINDOW_MS;
        let got = |at: u64, tokens: u64| Unsettled { at, tokens, delivered: true };
        assert!(payment_window(&[], &[], 100, 0, now).is_ok());
        // A serve just finished, its receipt on the way: fine.
        assert!(payment_window(&[got(now - 5_000, 500)], &[], 100, 0, now).is_ok());
        // One unpaid past the grace period: no more serves.
        assert!(payment_window(&[got(now - SETTLE_GRACE_MS - 1, 500)], &[], 100, 0, now).is_err());
        // Many parallel serves, none paid yet: capped by tokens.
        let burst: Vec<Unsettled> = (0..40).map(|_| got(now - 1_000, 2_000)).collect();
        assert!(payment_window(&burst, &[], 100, 0, now).is_err());
        // Review S2: a stream read but abandoned before its end still counts toward the caps (only
        // not as unpaid past the grace period: the consumer may never have got it).
        let read: Vec<Unsettled> =
            (0..MAX_UNSETTLED_SERVES as u64).map(|_| Unsettled { at: now - 1_000, tokens: 10, delivered: false }).collect();
        assert!(payment_window(&read, &[], 100, 0, now).is_err());
        let late = Unsettled { at: now - SETTLE_GRACE_MS - 1, tokens: 500, delivered: false };
        assert!(payment_window(&[late], &[], 100, 0, now).is_ok());
        assert!(payment_window(&[Unsettled { tokens: 65_000, ..late }], &[], 1_000, 0, now).is_err());
        // Repeated defaults.
        assert!(payment_window(&[], &[], 100, MAX_DEFAULTS - 1, now).is_ok());
        assert!(payment_window(&[], &[], 100, MAX_DEFAULTS, now).is_err());
        // Paid serves still running count: too many at once, or reserving too many tokens.
        assert!(payment_window(&[], &[100; MAX_UNPAID_CONCURRENT - 1], 100, 0, now).is_ok());
        assert!(payment_window(&[], &[100; MAX_UNPAID_CONCURRENT], 100, 0, now).is_err());
        assert!(payment_window(&[got(now, 60_000)], &[8_000], 100, 0, now).is_err());
        // The request's own reservation counts too, so one huge request can't leave more unpaid than
        // the window, and a request that fits beside nothing is told so.
        assert!(payment_window(&[], &[], MAX_UNSETTLED_TOKENS, 0, now).is_ok());
        assert!(payment_window(&[], &[32_768], 32_768, 0, now).is_ok());
        let err = payment_window(&[], &[32_768, 32_768], 32_768, 0, now).unwrap_err();
        assert!(err.contains("lower max_tokens"), "{err}");
        // A paid serve starts with a modest reservation and grows it as it generates (see
        // `a_paid_serve_grows_its_reservation_until_the_window_is_full`).
        assert_eq!(paid_reservation(None), DEFAULT_RESERVE_TOKENS);
        assert_eq!(paid_reservation(Some(u32::MAX)), DEFAULT_RESERVE_TOKENS);
        assert_eq!(paid_reservation(Some(512)), 512);
        // Review S3: one peer can't crowd the commitment map; past its cap its oldest goes.
        let mut map = HashMap::new();
        let commit = |peer: &str, at: u64| ServeCommitment { model_id: "m".into(), tokens: 1, recorded_ms: at, served_peer: peer.into(), delivered: false, wallet: None };
        for i in 0..(MAX_COMMITMENTS_PER_PEER as u64 + 10) {
            let mut nonce = [0u8; 16];
            nonce[..8].copy_from_slice(&i.to_le_bytes());
            insert_commitment(&mut map, nonce, commit("greedy", i));
        }
        insert_commitment(&mut map, [0xff; 16], commit("other", 0));
        assert_eq!(map.values().filter(|c| c.served_peer == "greedy").count(), MAX_COMMITMENTS_PER_PEER);
        assert!(map.values().all(|c| c.served_peer != "greedy" || c.recorded_ms >= 10), "the oldest went");
        assert!(map.contains_key(&[0xff; 16]));
        assert_eq!(parse_evm_address(&format!("0x{}", "ab".repeat(20))), Some([0xab; 20]));
        assert_eq!(parse_evm_address(&"ab".repeat(20)), Some([0xab; 20]));
        assert_eq!(parse_evm_address("0xabcd"), None);
        // A kept claim survives its encoding.
        let kc = KeptClaim { cumulative: 9, expires_at: 10, signer: Some([3; 20]), sig: vec![1; 65] };
        assert_eq!(KeptClaim::from_bytes(&kc.to_bytes()), Some(kc));
        let ks = KeptClaim { cumulative: 9, expires_at: 10, signer: None, sig: vec![1; 64] };
        assert_eq!(KeptClaim::from_bytes(&ks.to_bytes()), Some(ks));
        // A row from before the tag (an expiry, then a signature) doesn't decode as a claim.
        let mut old = 10u64.to_le_bytes().to_vec();
        old.extend_from_slice(&[0; 64]);
        assert_eq!(KeptClaim::from_bytes(&old), None);
        // An expired commitment is a receipt that never came: pruned, and its peer reported.
        let mut map = HashMap::new();
        map.insert([1u8; 16], ServeCommitment { model_id: "m".into(), tokens: 9, recorded_ms: 0, served_peer: "c".into(), delivered: true, wallet: None });
        map.insert([2u8; 16], ServeCommitment { model_id: "m".into(), tokens: 9, recorded_ms: now, served_peer: "d".into(), delivered: true, wallet: None });
        // A serve its consumer never got (a stream it gave up on) expires without counting against it.
        map.insert([3u8; 16], ServeCommitment { model_id: "m".into(), tokens: 9, recorded_ms: 0, served_peer: "e".into(), delivered: false, wallet: None });
        assert_eq!(prune_expired_commitments(&mut map, now), vec!["c".to_string()]);
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn only_the_served_consumer_can_settle_its_serve() {
        let now = 1_000_000u64;
        let mut map = HashMap::new();
        commit(&mut map, [5u8; 16], "m", 100, now);
        // Another consumer key (say a throwaway one, with no history at this provider)…
        assert!(validate_and_consume_commitment(&mut map, &[5u8; 16], "m", 100, now, now, "other", "other")
            .unwrap_err()
            .contains("not from the consumer"));
        // …or the right key sent by another peer: refused, and the commitment is still there.
        assert!(validate_and_consume_commitment(&mut map, &[5u8; 16], "m", 100, now, now, "c", "relay")
            .unwrap_err()
            .contains("not from the consumer"));
        assert!(validate_and_consume_commitment(&mut map, &[5u8; 16], "m", 100, now, now, "c", "c").is_ok());
    }

    #[test]
    fn commitment_enforces_freshness_and_prunes_stale() {
        let now = 10 * COMMITMENT_TTL_MS;
        let mut map = HashMap::new();
        commit(&mut map, [3u8; 16], "m", 100, now);
        // Receipt timestamp older than the window, or far in the future → reject (B-S7).
        assert!(validate_and_consume_commitment(&mut map, &[3u8; 16], "m", 100, 0, now, "c", "c")
            .unwrap_err()
            .contains("freshness"));
        assert!(validate_and_consume_commitment(&mut map, &[3u8; 16], "m", 100, now + 10 * CLOCK_SKEW_MS, now, "c", "c")
            .unwrap_err()
            .contains("freshness"));
        // A commitment older than the TTL is pruned on the next validate, bounding the map.
        let mut map2 = HashMap::new();
        commit(&mut map2, [4u8; 16], "m", 100, 0); // recorded at ts 0, now is 10*TTL later
        assert!(validate_and_consume_commitment(&mut map2, &[4u8; 16], "m", 100, now, now, "c", "c")
            .unwrap_err()
            .contains("no serve commitment"));
        assert!(map2.is_empty(), "stale commitment should have been pruned");
    }

    // ── Reconnect-and-fetch ──────────────────────────────────────────────

    fn ready_entry(reply_to: &str, frames: Vec<Vec<u8>>) -> BufferedResult {
        let bytes = frames.iter().map(|c| c.len()).sum();
        BufferedResult { reply_to: reply_to.into(), state: ResultState::Ready(frames), bytes, recorded_ms: 0 }
    }

    #[test]
    fn fetch_returns_buffered_frames_to_the_owner_byte_identical() {
        let frames = vec![
            ServeChunk::Delta("![img](data:image/png;base64,AAAA)".into()).encode(),
            ServeChunk::Done { tokens: 20, metrics: Default::default() }.encode(),
        ];
        let mut map = HashMap::new();
        map.insert([7u8; 16], ready_entry("consumerA", frames.clone()));
        match fetch_from_buffer(&map, &[7u8; 16], "consumerA") {
            FetchResponse::Ready(framed) => {
                // Byte-identical to a fresh serve round-trip → parses to the same chunks.
                assert_eq!(framed, frame_response(&frames));
                let chunks = parse_response(&framed).unwrap();
                assert!(matches!(chunks[0], ServeChunk::Delta(_)));
                assert!(matches!(chunks[1], ServeChunk::Done { tokens: 20, .. }));
            }
            other => panic!("expected Ready, got {other:?}"),
        }
    }

    #[test]
    fn fetch_binds_to_reply_to_and_reports_unknown_nonce() {
        let mut map = HashMap::new();
        map.insert(
            [1u8; 16],
            ready_entry("consumerA", vec![ServeChunk::Done { tokens: 1, metrics: Default::default() }.encode()]),
        );
        // A different authenticated peer cannot fetch someone else's result (ownership binding).
        assert_eq!(fetch_from_buffer(&map, &[1u8; 16], "attackerB"), FetchResponse::Forbidden);
        // An unknown nonce → NotFound (the consumer re-serves).
        assert_eq!(fetch_from_buffer(&map, &[9u8; 16], "consumerA"), FetchResponse::NotFound);
    }

    #[test]
    fn fetch_reports_generating_while_in_flight() {
        let mut map = HashMap::new();
        map.insert(
            [2u8; 16],
            BufferedResult { reply_to: "c".into(), state: ResultState::Generating, bytes: 0, recorded_ms: 0 },
        );
        // A fetch racing an in-flight serve gets Generating (retry), never NotFound (re-run).
        assert_eq!(fetch_from_buffer(&map, &[2u8; 16], "c"), FetchResponse::Generating);
    }

    // ── P1 streaming: trimmable-log buffer ───────────────────────────────

    fn delta(s: &str) -> Vec<u8> {
        ServeChunk::Delta(s.into()).encode()
    }
    fn done(tokens: u64) -> Vec<u8> {
        ServeChunk::Done { tokens, metrics: Default::default() }.encode()
    }

    #[test]
    fn stream_poll_returns_incremental_slice_and_prunes_the_acked_prefix() {
        let mut map = HashMap::new();
        let n = [1u8; 16];
        stream_begin_in(&mut map, n, "consumerA", 0);
        for (i, s) in ["a", "b", "c"].iter().enumerate() {
            stream_append_in(&mut map, &n, &delta(s), 1 + i as u64);
        }
        // Poll from 0: gets all 3, next_offset=3, nothing pruned yet (offset 0 acks nothing).
        match fetch_chunks_from(&mut map, &n, "consumerA", 0, 10) {
            FetchChunksResponse::Chunks { framed, next_offset, done } => {
                assert_eq!((next_offset, done), (3, false));
                assert_eq!(parse_response(&framed).unwrap().len(), 3);
            }
            o => panic!("expected Chunks, got {o:?}"),
        }
        assert_eq!(map[&n].base_offset, 0);
        assert_eq!(map[&n].chunks.len(), 3);

        // Two more frames, then poll @3: gets only the new slice, prunes [0..3), base → 3.
        stream_append_in(&mut map, &n, &delta("d"), 11);
        stream_append_in(&mut map, &n, &delta("e"), 11);
        match fetch_chunks_from(&mut map, &n, "consumerA", 3, 12) {
            FetchChunksResponse::Chunks { framed, next_offset, done } => {
                assert_eq!((next_offset, done), (5, false));
                let chunks = parse_response(&framed).unwrap();
                assert_eq!(chunks, vec![ServeChunk::Delta("d".into()), ServeChunk::Delta("e".into())]);
            }
            o => panic!("expected Chunks, got {o:?}"),
        }
        // Prune-on-ack: absolute offsets survive — base advanced to 3, only the tail remains.
        assert_eq!(map[&n].base_offset, 3);
        assert_eq!(map[&n].chunks.len(), 2);

        // Drop-resume: re-poll the SAME offset returns the same tail; the just-returned data is
        // not pruned until acked by a higher poll, so a transport drop loses nothing.
        match fetch_chunks_from(&mut map, &n, "consumerA", 3, 13) {
            FetchChunksResponse::Chunks { framed, next_offset, .. } => {
                assert_eq!(next_offset, 5);
                assert_eq!(parse_response(&framed).unwrap().len(), 2);
            }
            o => panic!("expected Chunks, got {o:?}"),
        }
        assert_eq!(map[&n].base_offset, 3, "re-poll at the same offset must not advance base");
    }

    #[test]
    fn terminal_frame_flips_done_atomically_and_survives_until_acked() {
        let mut map = HashMap::new();
        let n = [2u8; 16];
        stream_begin_in(&mut map, n, "c", 0);
        stream_append_in(&mut map, &n, &delta("hi"), 1);
        assert!(!map[&n].done, "a delta does not end the stream");
        // The terminal append sets `done` in the same op — a poll never sees done without it.
        stream_append_in(&mut map, &n, &done(1), 1);
        assert!(map[&n].done);
        // Poll @0 delivers delta + Done together with done=true.
        match fetch_chunks_from(&mut map, &n, "c", 0, 2) {
            FetchChunksResponse::Chunks { framed, next_offset, done } => {
                assert_eq!((next_offset, done), (2, true));
                let chunks = parse_response(&framed).unwrap();
                assert!(matches!(chunks.last().unwrap(), ServeChunk::Done { .. }));
            }
            o => panic!("expected Chunks, got {o:?}"),
        }
        // A poll at offset 0 prunes nothing (li=0), so a drop-resume re-poll@0 re-delivers the
        // terminal — it is never dropped before the consumer acks past it.
        match fetch_chunks_from(&mut map, &n, "c", 0, 3) {
            FetchChunksResponse::Chunks { framed, done, .. } => {
                assert!(done);
                assert_eq!(parse_response(&framed).unwrap().len(), 2, "terminal re-delivered on resume");
            }
            o => panic!("expected Chunks, got {o:?}"),
        }
    }

    #[test]
    fn stream_fetch_binds_to_reply_to_and_reports_unknown_nonce() {
        let mut map = HashMap::new();
        let n = [3u8; 16];
        stream_begin_in(&mut map, n, "consumerA", 0);
        stream_append_in(&mut map, &n, &delta("x"), 1);
        // A different authenticated peer cannot poll someone else's stream.
        assert_eq!(fetch_chunks_from(&mut map, &n, "attackerB", 0, 2), FetchChunksResponse::Forbidden);
        // An unknown nonce → NotFound (the consumer re-serves).
        assert_eq!(fetch_chunks_from(&mut map, &[9u8; 16], "consumerA", 0, 2), FetchChunksResponse::NotFound);
    }

    #[test]
    fn stale_low_poll_resumes_at_base_without_re_pruning() {
        let mut map = HashMap::new();
        let n = [4u8; 16];
        stream_begin_in(&mut map, n, "c", 0);
        for s in ["a", "b", "c", "d"] {
            stream_append_in(&mut map, &n, &delta(s), 1);
        }
        // Advance: poll @2 prunes [0..2), base → 2.
        let _ = fetch_chunks_from(&mut map, &n, "c", 2, 2);
        assert_eq!(map[&n].base_offset, 2);
        // A stale/duplicate poll below base clamps to base and returns the live tail, no re-prune.
        match fetch_chunks_from(&mut map, &n, "c", 0, 3) {
            FetchChunksResponse::Chunks { next_offset, framed, .. } => {
                assert_eq!(next_offset, 4);
                assert_eq!(parse_response(&framed).unwrap().len(), 2); // [2..4)
            }
            o => panic!("expected Chunks, got {o:?}"),
        }
        assert_eq!(map[&n].base_offset, 2, "a below-base poll must not move base");
    }

    #[test]
    fn per_peer_cap_evicts_only_the_same_peers_streams() {
        let mut map = HashMap::new();
        // Peer B holds one active stream.
        let bkey = [200u8; 16];
        stream_begin_in(&mut map, bkey, "peerB", 0);
        // Peer A floods well past its per-peer cap.
        let akey = |i: usize| {
            let mut k = [0u8; 16];
            k[..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
            k
        };
        for i in 0..(MAX_STREAMS_PER_PEER + 20) {
            stream_begin_in(&mut map, akey(i), "peerA", i as u64);
        }
        // Peer A's admissions only ever evict peer A's own oldest — B's active stream survives.
        assert!(map.contains_key(&bkey), "peer A's flood must not evict peer B's active stream");
        let a_count = map.values().filter(|b| b.reply_to == "peerA").count();
        assert!(a_count <= MAX_STREAMS_PER_PEER, "peer A bounded to its fair share, got {a_count}");
    }

    /// #32 (18 Nov): past its cap a consumer's new stream evicted its oldest one even while that
    /// one was still generating and being read, ending replies mid-way. It is refused instead,
    /// unless one of the consumer's streams has gone unread.
    #[test]
    fn past_its_cap_a_consumers_stream_is_refused_unless_one_of_its_own_went_unread() {
        let mut map = HashMap::new();
        let key = |i: usize| {
            let mut k = [0u8; 16];
            k[..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
            k
        };
        for i in 0..MAX_STREAMS_PER_PEER {
            assert!(stream_begin_in(&mut map, key(i), "c", 1_000));
        }
        // All being read: the next is refused and none of the live ones goes.
        assert!(!stream_begin_in(&mut map, key(500), "c", 1_000 + STREAM_IDLE_EVICT_MS - 1));
        assert_eq!(map.len(), MAX_STREAMS_PER_PEER);
        assert!((0..MAX_STREAMS_PER_PEER).all(|i| map.contains_key(&key(i))));
        // Another consumer is unaffected.
        assert!(stream_begin_in(&mut map, key(600), "other", 1_000));
        // Its streams read since, but one not read for the idle time: that one makes room.
        let now = 1_000 + STREAM_IDLE_EVICT_MS + 5_000;
        for i in 1..MAX_STREAMS_PER_PEER {
            map.get_mut(&key(i)).unwrap().last_poll_ms = now - 1_000;
        }
        assert!(stream_begin_in(&mut map, key(501), "c", now));
        assert!(!map.contains_key(&key(0)), "the unread one went");
        assert!(map.contains_key(&key(501)) && map.contains_key(&key(1)));
        // Full again with every stream read recently: refused.
        assert!(!stream_begin_in(&mut map, key(502), "c", now));
    }

    /// #32 review (18 Nov): a finished stream held its consumer's place for 30 s, so a fast local
    /// agent (own gateway to own provider, never settled) was refused past 128 requests in 30 s.
    #[test]
    fn a_finished_stream_makes_room_at_once_and_a_live_one_never() {
        let mut map = HashMap::new();
        let key = |i: usize| {
            let mut k = [0u8; 16];
            k[..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
            k
        };
        for i in 0..MAX_STREAMS_PER_PEER {
            assert!(stream_begin_in(&mut map, key(i), "c", 1_000));
        }
        // One finished and read to its end, one closed, the rest still generating: the finished
        // and closed ones go first, at once (well inside the idle time).
        stream_append_in(&mut map, &key(5), &done(1), 1_000);
        let end = map[&key(5)].base_offset + map[&key(5)].chunks.len() as u32;
        map.get_mut(&key(5)).unwrap().fetched_hi = end;
        map.get_mut(&key(9)).unwrap().closed = true;
        assert!(stream_begin_in(&mut map, key(500), "c", 1_100));
        assert!(stream_begin_in(&mut map, key(501), "c", 1_100));
        assert!(!map.contains_key(&key(5)) && !map.contains_key(&key(9)));
        // Done but not yet read to its end: still being read, kept; so the next is refused.
        stream_append_in(&mut map, &key(7), &done(1), 1_100);
        assert!(!stream_begin_in(&mut map, key(502), "c", 1_200));
        assert!(map.contains_key(&key(7)));
    }

    /// Review (18 Nov): the provider-wide cap evicted the oldest unread stream, which included
    /// streams still in their prefill; now it refuses instead, unless a stream is over or idle.
    #[test]
    fn the_provider_wide_cap_refuses_rather_than_end_a_stream_being_read() {
        let mut map = HashMap::new();
        let key = |i: usize| {
            let mut k = [0u8; 16];
            k[..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
            k
        };
        // Fill to the global cap with many consumers, all live (never read from: in prefill).
        for i in 0..MAX_STREAM_ENTRIES {
            assert!(stream_begin_in(&mut map, key(i), &format!("c{}", i % 8), 1_000));
        }
        assert!(!stream_begin_in(&mut map, key(9_000), "new", 1_000), "refused, nothing ended");
        assert_eq!(map.len(), MAX_STREAM_ENTRIES);
        // One goes idle: it makes room.
        map.get_mut(&key(3)).unwrap().last_poll_ms = 0;
        assert!(stream_begin_in(&mut map, key(9_000), "new", STREAM_IDLE_EVICT_MS + 1));
        assert!(!map.contains_key(&key(3)));
    }

    /// #32: past the cap, the stream open itself is refused (Overloaded), its nonce released, and
    /// nothing is generated; under the cap the same request is served (the control).
    #[test]
    fn a_stream_open_past_the_cap_is_refused_and_its_nonce_released() {
        let (_dir, provider) = test_provider(StubAdapter);
        let provider = Arc::new(provider);
        let open = |nonce: [u8; 16]| {
            let req = ServeRequest {
                reply_to: "12D3KooWConsumer".into(), model_ref: "qwen2.5:7b".into(), messages: vec![],
                max_tokens: Some(8), temperature: None, tools: Vec::new(), think: None, nonce,
                credential: None, deterministic: None, settlement_peg: None, settlement_domain: None, settlement_wallet: None, stream_hold_ms: None, stream_whole: false,
            };
            let mut data = vec![SERVE_STREAM];
            data.extend_from_slice(&req.encode());
            data
        };
        // Control: under the cap, the open is served (its stream exists, generated to the end).
        provider.clone().run_stream_job("r0".into(), "12D3KooWConsumer".into(), open([200; 16]), 4, std::time::Instant::now());
        assert!(provider.streams.lock().unwrap().get(&[200; 16]).is_some_and(|b| b.done), "control served");
        // Fill the consumer's share with live streams, then open one more.
        for i in 0..MAX_STREAMS_PER_PEER as u8 {
            provider.stream_begin([i; 16], "12D3KooWConsumer", billing(None));
        }
        provider.clone().run_stream_job("r1".into(), "12D3KooWConsumer".into(), open([201; 16]), 4, std::time::Instant::now());
        assert!(provider.streams.lock().unwrap().get(&[201; 16]).is_none(), "refused: no stream, nothing generated");
        let again = ServeRequest::decode(&open([201; 16])[1..]).unwrap();
        assert!(provider.nonce_refusal(&again, "12D3KooWConsumer").is_none(), "its nonce was released");
    }

    /// #3 review: the whole-reply flag on the request reaches the stream.
    #[test]
    fn a_request_taken_whole_marks_its_stream_whole() {
        let (_dir, provider) = test_provider(StubAdapter);
        let provider = Arc::new(provider);
        let req = ServeRequest {
            reply_to: "12D3KooWConsumer".into(), model_ref: "qwen2.5:7b".into(), messages: vec![],
            max_tokens: Some(8), temperature: None, tools: Vec::new(), think: None, nonce: [202; 16],
            credential: None, deterministic: None, settlement_peg: None, settlement_domain: None, settlement_wallet: None, stream_hold_ms: Some(2_000), stream_whole: true,
        };
        let mut data = vec![SERVE_STREAM];
        data.extend_from_slice(&req.encode());
        provider.clone().run_stream_job("r".into(), "12D3KooWConsumer".into(), data, 4, std::time::Instant::now());
        assert!(provider.streams.lock().unwrap().get(&[202; 16]).is_some_and(|b| b.whole));
    }

    /// Review (18 Nov): a whole stream's poll is held to the stream's end even with frames waiting.
    #[test]
    fn a_whole_streams_poll_is_held_with_frames_waiting() {
        let (_dir, provider) = test_provider(StubAdapter);
        let n = [23u8; 16];
        provider.stream_begin(n, "c", billing(None));
        provider.streams.lock().unwrap().get_mut(&n).unwrap().whole = true;
        assert!(provider.stream_append_waking(n, &delta("a")).is_none());
        assert!(provider.stream_append_waking(n, &delta("b")).is_none());
        assert!(provider.hold_or_answer("p".into(), "c", n, 0, 2_000).is_none(), "held though frames wait");
        let (_, reply) = provider.stream_append_waking(n, &done(2)).expect("its end answers it");
        let (framed, next, over, _) = read_held(&reply);
        assert_eq!((next, over, parse_response(&framed).unwrap().len()), (3, true, 3));
        // A streamed (not whole) one is answered at once when frames wait.
        let m = [24u8; 16];
        provider.stream_begin(m, "c", billing(None));
        assert!(provider.stream_append_waking(m, &delta("a")).is_none());
        assert!(provider.hold_or_answer("q".into(), "c", m, 0, 2_000).is_some());
    }

    /// Review (18 Nov): every frame notified the sweep; only the first of a held poll moves it.
    #[test]
    fn a_held_poll_wakes_the_sweep_once() {
        let t = std::time::Instant::now();
        let mut h = HeldPolls::default();
        assert!(matches!(h.park([1; 16], held("a", 0, t + Duration::from_secs(10))), Park::Parked));
        assert!(h.wake(&[1; 16], t));
        assert!(!h.wake(&[1; 16], t + Duration::from_millis(1)));
        assert!(!h.wake(&[2; 16], t), "nothing held");
        assert_eq!(h.next_due(), Some(t + HOLD_COALESCE));
    }

    #[test]
    fn scale_sim_thousands_of_streams_no_active_eviction_under_fair_share() {
        // Many honest peers each holding one actively-polled stream, plus one greedy peer opening
        // far more than its share. Assert: (a) every honest stream survives and still returns its
        // data (prune + fairness hold — the greedy peer only evicts its own), (b) the greedy peer
        // is bounded to its per-peer cap, (c) the total stays within the global backstop.
        let mut map = HashMap::new();
        const HONEST: usize = 300; // < MAX_STREAM_ENTRIES so the global backstop never fires here
        let hkey = |i: usize| {
            let mut k = [0u8; 16];
            k[0] = 0xAA;
            k[8..].copy_from_slice(&(i as u64 + 1).to_le_bytes());
            k
        };
        for i in 0..HONEST {
            stream_begin_in(&mut map, hkey(i), &format!("honest-{i}"), i as u64);
            stream_append_in(&mut map, &hkey(i), &delta("tok"), i as u64);
        }
        // Greedy peer opens 1000 streams (all under one reply_to → its per-peer cap bites).
        let gkey = |i: usize| {
            let mut k = [0u8; 16];
            k[0] = 0xBB;
            k[8..].copy_from_slice(&(i as u64 + 1).to_le_bytes());
            k
        };
        for i in 0..1000 {
            stream_begin_in(&mut map, gkey(i), "greedy", 1000 + i as u64);
        }
        // (a) every honest stream survives with its data intact.
        for i in 0..HONEST {
            match fetch_chunks_from(&mut map, &hkey(i), &format!("honest-{i}"), 0, 5000) {
                FetchChunksResponse::Chunks { framed, next_offset, .. } => {
                    assert_eq!(next_offset, 1);
                    assert_eq!(parse_response(&framed).unwrap(), vec![ServeChunk::Delta("tok".into())]);
                }
                o => panic!("honest stream {i} evicted or corrupted: {o:?}"),
            }
        }
        // (b) the greedy peer is capped to its fair share.
        let greedy = map.values().filter(|b| b.reply_to == "greedy").count();
        assert!(greedy <= MAX_STREAMS_PER_PEER, "greedy peer bounded, got {greedy}");
        // (c) total within the global backstop.
        assert!(map.len() <= MAX_STREAM_ENTRIES, "global entry cap held, got {}", map.len());
    }

    #[test]
    fn stream_wire_loop_provider_buffer_to_consumer_decode_matches_buffered() {
        // End-to-end wire check WITHOUT libp2p: drive the real provider buffer (append via the
        // same free fns run_stream_job uses) → encode each poll reply on the wire → decode +
        // reassemble exactly as the consumer does. Proves the provider's bytes and the consumer's
        // decode agree, and that incremental prune-on-ack reassembles the buffered result.
        let adapter = StubAdapter; // emits "Hello" + " world", tokens 5
        let nonce = [42u8; 16];
        let req = ServeRequest {
            reply_to: "consumerZ".into(),
            model_ref: "qwen2.5:7b".into(),
            messages: vec![],
            max_tokens: None,
            temperature: None,
            tools: Vec::new(),
            think: None,
            nonce,
            credential: None, deterministic: None, settlement_peg: None, settlement_domain: None, settlement_wallet: None, stream_hold_ms: None, stream_whole: false,
        };

        // Collect the frames the engine produces (the buffered result), then reveal them into the
        // stream buffer one-per-poll to simulate tokens arriving between polls (the real case).
        let mut buffered_frames: Vec<Vec<u8>> = Vec::new();
        crate::serve::handle_serve_request_parsed(req, &adapter, &mut |c| buffered_frames.push(c.to_vec()));
        let mut pending: std::collections::VecDeque<Vec<u8>> = buffered_frames.iter().cloned().collect();

        let mut map = HashMap::new();
        stream_begin_in(&mut map, nonce, "consumerZ", 0);

        // Consumer: poll loop over the wire — encode the provider reply, decode as the consumer
        // would, parse_response the slice, accumulate, advance offset, prune-on-ack, until done.
        let mut text = String::new();
        let mut offset: u32 = 0;
        let mut tokens = 0u64;
        let mut guard = 0;
        loop {
            guard += 1;
            assert!(guard < 100, "poll loop should terminate");
            // A token "arrives" between polls: reveal one more frame into the provider buffer.
            if let Some(frame) = pending.pop_front() {
                stream_append_in(&mut map, &nonce, &frame, guard as u64);
            }
            let reply_bytes = fetch_chunks_from(&mut map, &nonce, "consumerZ", offset, 2 + guard as u64).encode();
            match crate::serve::FetchChunksResponse::decode(&reply_bytes).unwrap() {
                crate::serve::FetchChunksResponse::Chunks { framed, next_offset, done } => {
                    for chunk in parse_response(&framed).unwrap() {
                        match chunk {
                            ServeChunk::Delta(t) => text.push_str(&t),
                            ServeChunk::Done { tokens: n, .. } => tokens = n,
                            _ => {}
                        }
                    }
                    offset = next_offset;
                    if done {
                        break;
                    }
                }
                other => panic!("unexpected reply: {other:?}"),
            }
        }

        // Reassembled streamed output equals the buffered result, byte-for-byte.
        let buffered_text: String = parse_response(&frame_response(&buffered_frames))
            .unwrap()
            .into_iter()
            .filter_map(|c| if let ServeChunk::Delta(t) = c { Some(t) } else { None })
            .collect();
        assert_eq!(text, buffered_text);
        assert_eq!(text, "Hello world");
        assert_eq!(tokens, 5);
        // Prune-on-ack held: after fully draining, the live buffer keeps only the un-acked tail.
        assert!(map[&nonce].base_offset > 0, "prefix was pruned as the consumer acked it");
    }

    #[test]
    fn reply_to_bind_accepts_the_authenticated_sender_and_rejects_a_spoof() {
        // F1 core rule (env-free, so it never races the kill-switch test): a legitimate consumer
        // sets reply_to = its own peer id = the authenticated sender.
        assert!(reply_to_matches("12D3KooWConsumer", "12D3KooWConsumer"));
        // A peer attributing a stream to a *victim* (reply_to != sender) is rejected → run_stream_job
        // returns before stream_begin, so no buffer is created in the victim's fairness bucket.
        assert!(!reply_to_matches("12D3KooWVictim", "12D3KooWAttacker"));
        assert!(!reply_to_matches("", "12D3KooWAttacker"));
    }

    #[test]
    fn reply_to_bind_kill_switch_reverts_to_accept_all() {
        // The ONLY test that touches the process-global kill-switch env var; no other test reads
        // it (the core rule is tested via `reply_to_matches`), so there is no cross-test race.
        std::env::set_var("OPENHYDRA_DISABLE_REPLYTO_BIND", "1");
        assert!(reply_to_authorized("a", "b"), "kill-switch must accept a mismatch");
        std::env::remove_var("OPENHYDRA_DISABLE_REPLYTO_BIND");
        assert!(!reply_to_authorized("a", "b"), "enforcement restored once the var is cleared");
    }

    #[test]
    fn a_serve_through_the_guard_reports_its_load_in_done_only() {
        struct Two;
        impl EngineAdapter for Two {
            fn engine_name(&self) -> &'static str { "two" }
            fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> { Ok(vec![]) }
            fn serve_stream(&self, _req: &InferenceRequest, on_delta: &mut dyn FnMut(&str)) -> Result<ServeOutcome, AdapterError> {
                on_delta("a");
                on_delta("b");
                Ok(ServeOutcome { tokens: 2, done: true, ..Default::default() })
            }
        }
        let req = ServeRequest {
            reply_to: "c".into(), model_ref: "m".into(), messages: vec![],
            max_tokens: None, temperature: None, tools: Vec::new(), think: None, nonce: [0u8; 16],
            credential: None, deterministic: None, settlement_peg: None, settlement_domain: None, settlement_wallet: None, stream_hold_ms: None, stream_whole: false,
        };
        let load = crate::serve::ProviderLoad { in_flight: 1, capacity: 2, decode_tok_s: 40 };
        let calls = std::cell::Cell::new(0);
        let load_now = || { calls.set(calls.get() + 1); load };
        let mut frames = Vec::new();
        let summary = generate_guarded(req, &Two, &mut |c| frames.push(c.to_vec()), &mut |_| true, None, Some(&load_now));
        assert!(summary.ok);
        let decoded: Vec<ServeChunk> = frames.iter().map(|f| ServeChunk::decode(f).unwrap()).collect();
        assert!(matches!(&decoded[..], [ServeChunk::Delta(a), ServeChunk::Delta(b), ServeChunk::Done { tokens: 2, .. }] if a == "a" && b == "b"), "{decoded:?}");
        assert!(matches!(decoded.last(), Some(ServeChunk::Done { metrics, .. }) if metrics.load == Some(load)));
        assert_eq!(calls.get(), 1, "the load is read once, for the Done frame only");
    }

    #[test]
    fn the_terminal_done_frame_carries_the_providers_load() {
        let load = crate::serve::ProviderLoad { in_flight: 3, capacity: 4, decode_tok_s: 61 };
        let done = ServeChunk::Done { tokens: 9, metrics: Default::default() }.encode();
        match ServeChunk::decode(&stamp_load(&done, load)) {
            Ok(ServeChunk::Done { tokens: 9, metrics }) => assert_eq!(metrics.load, Some(load)),
            other => panic!("{other:?}"),
        }
        // Any other frame passes through untouched.
        let delta = ServeChunk::Delta("hi".into()).encode();
        assert_eq!(stamp_load(&delta, load), delta);
        // The serve count drops when its slot does.
        let running = std::sync::atomic::AtomicU32::new(0);
        {
            let _a = ServeSlot::start(&running);
            let _b = ServeSlot::start(&running);
            assert_eq!(running.load(Ordering::SeqCst), 2);
        }
        assert_eq!(running.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn the_advert_carries_the_providers_load() {
        let (_dir, provider) = test_provider(StubAdapter);
        provider.serve_slots.store(4, Ordering::SeqCst);
        assert_eq!(provider.advert_load(), AdvertLoad { load_pct: 0.0, queue_depth: 0, throughput_tok_s: 0.0 }, "idle");
        let _a = ServeSlot::start(&provider.running);
        let _b = ServeSlot::start(&provider.running);
        let _q = QueuedServe::start(&provider.queued_serves);
        provider.note_speed(42.0);
        let load = provider.advert_load();
        assert_eq!(load, AdvertLoad { load_pct: 75.0, queue_depth: 1, throughput_tok_s: 42.0 });
        let mut record = PeerRecord::default();
        load.apply(&mut record);
        assert_eq!((record.load_pct, record.queue_depth, record.throughput_tok_s), (75.0, 1, 42.0));
        // Over-full is full.
        let _more: Vec<QueuedServe> = (0..9).map(|_| QueuedServe::start(&provider.queued_serves)).collect();
        assert_eq!(provider.advert_load().load_pct, 100.0);
    }

    #[test]
    fn a_full_provider_says_so_and_its_queue_shows() {
        let (_dir, provider) = test_provider(StubAdapter);
        provider.serve_slots.store(2, Ordering::SeqCst);
        // The serve reporting (1) and another running fill both slots; three wait for a worker.
        let _a = ServeSlot::start(&provider.running);
        let _b = ServeSlot::start(&provider.running);
        let waiting: Vec<QueuedServe> = (0..3).map(|_| QueuedServe::start(&provider.queued_serves)).collect();
        let load = provider.load_now();
        assert_eq!((load.in_flight, load.capacity), (4, 2), "1 other running + 3 queued, of 2 slots");
        // A queued serve stops counting when its job starts, or when the job is shed with it.
        let pool = crate::workpool::WorkerPool::with_queue(1, 0);
        let (tx, rx) = std::sync::mpsc::channel();
        let mut waiting = waiting.into_iter();
        let started = waiting.next().unwrap();
        // Accepted (it runs and drops its count) or shed (dropped with it): either way it stops counting.
        let _accepted = pool.submit(move || {
            drop(started);
            tx.send(()).unwrap();
        });
        drop(waiting); // shed
        let _ = rx.recv_timeout(std::time::Duration::from_secs(5));
        assert_eq!(provider.queued_serves.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn generate_guarded_turns_a_panic_into_a_terminal_error() {
        // F5: a panicking engine must not propagate out of generation — for streaming it would
        // leave the buffer `done=false` (→ 120s consumer stall); for the buffered path it would
        // unwind out of `dispatch` and skip `respond`/`store_result` (→ no reply, nonce stuck
        // `Generating`). The guard catches it and emits a terminal Error via the sink so the
        // consumer ends fast on either transport. The `Vec` sink here is the buffered path's exact
        // usage (`chunks.push`); the stream path feeds the same guard a `stream_append` sink.
        struct PanicAdapter;
        impl EngineAdapter for PanicAdapter {
            fn engine_name(&self) -> &'static str { "panic" }
            fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> { Ok(vec![]) }
            fn serve_stream(
                &self,
                _req: &InferenceRequest,
                _on_delta: &mut dyn FnMut(&str),
            ) -> Result<ServeOutcome, AdapterError> {
                panic!("engine exploded");
            }
        }
        let req = ServeRequest {
            reply_to: "c".into(), model_ref: "m".into(), messages: vec![],
            max_tokens: None, temperature: None, tools: Vec::new(), think: None, nonce: [0u8; 16],
            credential: None, deterministic: None, settlement_peg: None, settlement_domain: None, settlement_wallet: None, stream_hold_ms: None, stream_whole: false,
        };
        let mut frames: Vec<Vec<u8>> = Vec::new();
        // Must NOT propagate the panic; returns a failed summary.
        let summary = generate_guarded(req, &PanicAdapter, &mut |c| frames.push(c.to_vec()), &mut |_| true, None, None);
        assert!(!summary.ok);
        assert_eq!(summary.tokens, 0, "no tokens → no commitment recorded");
        let last = frames.last().expect("a terminal frame was appended");
        assert!(matches!(ServeChunk::decode(last).unwrap(), ServeChunk::Error(_)));
        assert!(ServeChunk::frame_is_terminal(last), "the appended frame ends the stream");
    }

    /// Review round 4 H3: one challenge per peer at a time.
    #[test]
    fn a_peers_challenges_are_scored_one_at_a_time() {
        let set = Mutex::new(std::collections::HashSet::new());
        let a = OneAtATime::enter(&set, "a").unwrap();
        assert!(OneAtATime::enter(&set, "a").is_none());
        let _b = OneAtATime::enter(&set, "b").unwrap();
        drop(a);
        assert!(OneAtATime::enter(&set, "a").is_some());
    }

    /// Review round 4 C2 / round 5 R5S-1: a serve nonce is remembered once admitted, and forgotten
    /// past its memory or its oldest place.
    #[test]
    fn a_serve_nonce_is_remembered_once_admitted() {
        let mut seen = SeenNonces::default();
        assert!(!seen.seen(&[1; 16], 1_000));
        seen.remember([1; 16], 1_000);
        assert!(seen.seen(&[1; 16], 1_000 + NONCE_MEMORY_MS), "reuse refused");
        assert!(!seen.seen(&[1; 16], 1_001 + NONCE_MEMORY_MS), "forgotten after the memory");
        // Bounded: past the cap the oldest goes, in order.
        let mut full = SeenNonces::default();
        for i in 0..MAX_SEEN_NONCES as u32 {
            let mut n = [0u8; 16];
            n[..4].copy_from_slice(&i.to_be_bytes());
            full.remember(n, 5_000);
        }
        full.remember([9; 16], 5_001);
        assert_eq!(full.at.len(), MAX_SEEN_NONCES);
        assert!(!full.seen(&[0u8; 16], 5_001), "the oldest was forgotten");
        assert!(full.seen(&[9; 16], 5_001));
        // A commitment is never replaced by another serve's insert.
        let mut map = HashMap::new();
        let c = |tokens| ServeCommitment {
            model_id: "m".into(), tokens, recorded_ms: 1, served_peer: "c".into(), delivered: true, wallet: None,
        };
        insert_commitment(&mut map, [1; 16], c(8_000));
        insert_commitment(&mut map, [1; 16], c(1));
        assert_eq!(map[&[1; 16]].tokens, 8_000);
    }

    #[test]
    fn stream_begin_ttl_prunes_expired_buffers() {
        let mut map = HashMap::new();
        stream_begin_in(&mut map, [1u8; 16], "c", 0); // recorded at t=0, never finished
        // A begin past the TTL (an unfinished stream's: past the abandon window too) prunes the
        // stale buffer as a side effect.
        stream_begin_in(&mut map, [2u8; 16], "c", STREAM_TTL_MS.max(STREAM_ABANDON_MS + 30_000) + 1);
        assert!(!map.contains_key(&[1u8; 16]), "expired stream pruned on the next begin");
        assert!(map.contains_key(&[2u8; 16]));
    }

    #[test]
    fn result_caps_evict_oldest_first() {
        // Distinct 16-byte keys (a u8 key would wrap past 256 and collide).
        let key = |i: usize| {
            let mut k = [0u8; 16];
            k[..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
            k
        };
        let mut map = HashMap::new();
        for i in 0..(MAX_RESULT_ENTRIES + 5) {
            let mut e = ready_entry("c", vec![vec![0u8; 8]]);
            e.recorded_ms = i as u64; // ascending age: i=0 is the oldest
            map.insert(key(i), e);
        }
        enforce_result_caps(&mut map);
        assert_eq!(map.len(), MAX_RESULT_ENTRIES, "count cap enforced");
        // The 5 oldest (recorded_ms 0..4) were evicted; the newest survive.
        assert!(!map.contains_key(&key(0)));
        assert!(!map.contains_key(&key(4)));
        assert!(map.contains_key(&key(MAX_RESULT_ENTRIES + 4)));
    }

    // ── Review round 3, D4: pay for what was received ─────────────────────

    fn test_provider<A: EngineAdapter>(adapter: A) -> (tempfile::TempDir, Provider<A>) {
        let dir = tempfile::tempdir().unwrap();
        let net = openhydra_network::handle::NetworkHandle::start(openhydra_network::node::NodeConfig {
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
        (dir, Provider::new(adapter, net))
    }

    /// P4: a model whose engine id the network would refuse (a vLLM directory) is announced under a
    /// clean name, a request for that name is gated and served by the engine id, the commitment keeps
    /// the requested name, and un-sharing withdraws the name the network knows.
    #[test]
    fn tiny_serves_do_not_skew_the_speed_average() {
        let m = |count: u64, ns: u64| crate::adapter::EngineMetrics { eval_count: count, eval_duration_ns: ns, ..Default::default() };
        assert_eq!(sample_tps(&m(1, 10)), 0.0, "1 token");
        assert_eq!(sample_tps(&m(50, 500)), 0.0, "sub-millisecond");
        assert_eq!(sample_tps(&m(100, 2_000_000_000)), 50.0);
    }

    #[test]
    fn a_path_id_model_is_announced_clean_and_served_by_its_engine_id() {
        struct PathAdapter(Arc<Mutex<Vec<String>>>);
        impl EngineAdapter for PathAdapter {
            fn engine_name(&self) -> &'static str {
                "vllm"
            }
            fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
                let m = |r: &str| DetectedModel {
                    engine_ref: r.into(), canonical_id: String::new(), family: String::new(), params: String::new(),
                    quant: String::new(), size_bytes: 0, weight_digest: String::new(),
                };
                Ok(vec![m("/data/models/Qwen2.5-7B"), m("qwen2.5:0.5b")])
            }
            fn serve_stream(&self, req: &InferenceRequest, on_delta: &mut dyn FnMut(&str)) -> Result<ServeOutcome, AdapterError> {
                self.0.lock().unwrap().push(req.model_ref.clone());
                on_delta("hi");
                Ok(ServeOutcome { tokens: 1, done: true, engine: Default::default(), tool_calls: Vec::new(), hit_token_limit: false })
            }
        }
        const PATH: &str = "/data/models/Qwen2.5-7B";
        let seen = Arc::new(Mutex::new(Vec::new()));
        let stats = Arc::new(TransferStats::default());
        let (dir, provider) = test_provider(PathAdapter(seen.clone()));
        let policy_file = dir.path().join("share.json");
        let mut policy = SharePolicy::share_list([PATH]);
        policy.default_global_consent = Some(1);
        policy.write_atomic(&policy_file).unwrap();
        let provider = provider.with_stats(stats.clone()).with_share_policy_file(policy_file.clone());

        let _ = provider.announce_models_inner();
        let view = stats.share_snapshot();
        assert_eq!(view.announced_models, vec![PATH.to_string()], "the Share view lists engine ids");
        assert_eq!(view.public_ids.get(PATH).map(String::as_str), Some("Qwen2.5-7B"));
        assert!(provider.last_announced.lock().unwrap().contains("Qwen2.5-7B"), "announced under the clean name");

        let serve = |model: &str, nonce: u8| {
            let req = ServeRequest {
                reply_to: "12D3KooWConsumer".into(), model_ref: model.into(), messages: vec![],
                max_tokens: None, temperature: None, tools: Vec::new(), think: None, nonce: [nonce; 16],
                credential: None, deterministic: None, settlement_peg: None, settlement_domain: None, settlement_wallet: None, stream_hold_ms: None, stream_whole: false,
            };
            let mut data = vec![SERVE_REQUEST];
            data.extend_from_slice(&req.encode());
            parse_response(&provider.dispatch("12D3KooWConsumer", &data, Some(req))).unwrap()
        };
        let chunks = serve("Qwen2.5-7B", 1);
        assert!(matches!(chunks.last(), Some(ServeChunk::Done { .. })), "{chunks:?}");
        assert_eq!(*seen.lock().unwrap(), vec![PATH.to_string()], "the engine is asked for its own id");
        let committed = provider.serve_commitments.lock().unwrap().get(&[1u8; 16]).map(|c| c.model_id.clone());
        assert_eq!(committed.as_deref(), Some("Qwen2.5-7B"), "the receipt settles the name the consumer asked for");
        // An unshared sibling is refused, echoing the requested name.
        match &serve("qwen2.5:0.5b", 2)[0] {
            ServeChunk::Error(e) => assert!(e.contains("'qwen2.5:0.5b' is not shared"), "{e}"),
            other => panic!("{other:?}"),
        }

        // Un-sharing withdraws the public name (the network never knew the path).
        SharePolicy::share_nothing().write_atomic(&policy_file).unwrap();
        provider.policy.reload_if_changed();
        let _ = provider.announce_models_inner();
        assert!(stats.share_snapshot().announced_models.is_empty());
        assert!(provider.pending_withdrawals.lock().unwrap().contains_key("Qwen2.5-7B"));
        assert!(!provider.pending_withdrawals.lock().unwrap().contains_key(PATH));
    }

    /// Round 8 S8-2: a buffered serve's nonce is held while it generates, however long, then
    /// remembered from its end.
    #[test]
    fn a_buffered_serves_nonce_is_held_while_it_runs() {
        let (_dir, provider) = test_provider(StubAdapter);
        let req = ServeRequest {
            reply_to: "c".into(), model_ref: "m".into(), messages: vec![],
            max_tokens: None, temperature: None, tools: Vec::new(), think: None, nonce: [3u8; 16],
            credential: None, deterministic: None, settlement_peg: None, settlement_domain: None, settlement_wallet: None, stream_hold_ms: None, stream_whole: false,
        };
        assert!(provider.nonce_refusal(&req, "c").is_none(), "admitted");
        provider.hold_nonce(req.nonce, "c");
        // The serve outlasted the nonce memory.
        provider.seen_nonces.lock().unwrap().at.clear();
        assert!(provider.nonce_refusal(&req, "c").is_some(), "still held while generating");
        provider.end_hold(req.nonce, "c");
        assert!(provider.serving_nonces.lock().unwrap().is_empty());
        assert!(provider.nonce_refusal(&req, "c").is_some(), "remembered from the serve's end");
    }

    fn billing(max_tokens: Option<u32>) -> StreamBilling {
        StreamBilling { model_id: "m".into(), max_tokens, wallet: None }
    }

    /// The consumer's side of a poll: the billable count of the frames it got, as it counts them
    /// (each text fragment through `on_delta`, the `Done` count when it arrives).
    fn consumer_count(tally: &mut crate::serve::StreamTally, resp: &FetchChunksResponse) {
        if let FetchChunksResponse::Chunks { framed, .. } = resp {
            for chunk in parse_response(framed).unwrap() {
                match chunk {
                    ServeChunk::Delta(t) => tally.push_delta(&t),
                    other => tally.push_encoded(&other.encode()),
                }
            }
        }
    }

    #[test]
    fn a_stream_is_owed_what_its_polls_returned_and_both_sides_count_it_alike() {
        let n = [5u8; 16];
        let mut map = HashMap::new();
        stream_begin_billed_in(&mut map, n, "c", 0, billing(None));
        // Nothing generated yet: a poll returns nothing, and nothing is owed.
        assert_eq!(fetch_chunks_billed(&mut map, &n, "c", 0, 1).1, None);
        let words = ["Hello", " world", ",", " this", " is", " a", " long", " answer", " that", " stops"];
        for w in &words[..9] {
            stream_append_in(&mut map, &n, &delta(w), 2);
        }
        let mut consumer = crate::serve::StreamTally::default();
        let (resp, owed) = fetch_chunks_billed(&mut map, &n, "c", 0, 3);
        consumer_count(&mut consumer, &resp);
        let owed = owed.expect("frames returned → owed");
        // Nine fragments, nine tokens (under the text bound), and the consumer counts the same.
        assert_eq!(owed.tokens, 9);
        assert_eq!(consumer.billable(None), owed.tokens);
        // A re-poll of the same offset (its reply was lost) returns the same frames: nothing more owed.
        assert_eq!(fetch_chunks_billed(&mut map, &n, "c", 0, 4).1, None);
        // The consumer stops reading here: the 10th fragment and the Done are never polled, so a
        // stream read to 90% is owed 90%.
        stream_append_in(&mut map, &n, &delta(words[9]), 5);
        stream_append_in(&mut map, &n, &done(10), 5);
        assert_eq!(owed.model_id, "m");

        // A stream read to its end is owed the Done count, on both sides.
        let mut map = HashMap::new();
        stream_begin_billed_in(&mut map, n, "c", 0, billing(Some(8)));
        let mut consumer = crate::serve::StreamTally::default();
        let mut offset = 0;
        let mut last = None;
        for (i, w) in words.iter().enumerate() {
            stream_append_in(&mut map, &n, &delta(w), i as u64);
            if i % 3 == 2 {
                let (resp, owed) = fetch_chunks_billed(&mut map, &n, "c", offset, i as u64);
                consumer_count(&mut consumer, &resp);
                if let FetchChunksResponse::Chunks { next_offset, .. } = resp {
                    offset = next_offset;
                }
                let owed = owed.unwrap();
                // Mid-stream, capped by the request's max_tokens like any count.
                assert_eq!(owed.tokens, consumer.billable(Some(8)));
                assert!(owed.tokens <= 8);
                last = Some(owed.tokens);
            }
        }
        assert_eq!(last, Some(8));
        stream_append_in(&mut map, &n, &done(7), 20);
        let (resp, owed) = fetch_chunks_billed(&mut map, &n, "c", offset, 21);
        consumer_count(&mut consumer, &resp);
        assert_eq!(owed.unwrap().tokens, 7, "the Done frame carries the whole completion's count");
        assert_eq!(consumer.billable(Some(8)), 7);
        // Nobody else's poll is owed anything.
        assert_eq!(fetch_chunks_billed(&mut map, &n, "x", 0, 22).1, None);
    }

    #[test]
    fn a_partially_read_stream_is_committed_as_delivered_and_an_unread_one_never_is() {
        let (_dir, provider) = test_provider(StubAdapter);
        let n = [6u8; 16];
        provider.stream_begin(n, "c", billing(None));
        for w in ["a", "b", "c"] {
            provider.stream_append(n, &delta(w));
        }
        // An unread stream has no commitment: nothing to pay, nothing to default on.
        assert!(provider.serve_commitments.lock().unwrap().is_empty());
        let mut poll = n.to_vec();
        poll.extend_from_slice(&0u32.to_be_bytes());
        provider.handle_fetch_chunks("c", &poll);
        {
            let map = provider.serve_commitments.lock().unwrap();
            let c = &map[&n];
            assert_eq!((c.tokens, c.delivered, c.served_peer.as_str()), (3, true, "c"));
        }
        // More read later raises it.
        provider.stream_append(n, &delta("d"));
        let mut poll = n.to_vec();
        poll.extend_from_slice(&3u32.to_be_bytes());
        provider.handle_fetch_chunks("c", &poll);
        assert_eq!(provider.serve_commitments.lock().unwrap()[&n].tokens, 4);
        // Left unpaid, it is a default like an unpaid whole serve.
        let later = now_unix_ms() + COMMITMENT_TTL_MS + 1;
        assert_eq!(prune_expired_commitments(&mut provider.serve_commitments.lock().unwrap(), later), vec!["c".to_string()]);
        // A stream nobody polled leaves nothing behind.
        let m = [7u8; 16];
        provider.stream_begin(m, "c", billing(None));
        provider.stream_append(m, &delta("unread"));
        provider.stream_append(m, &done(1));
        assert!(provider.serve_commitments.lock().unwrap().get(&m).is_none());
    }

    fn held_by(peer: &str, id: &str, offset: u32, until: std::time::Instant) -> HeldPoll {
        HeldPoll { request_id: id.into(), peer: peer.into(), offset, since: until, until, woken: false, push: false }
    }

    fn held(id: &str, offset: u32, until: std::time::Instant) -> HeldPoll {
        held_by("c", id, offset, until)
    }

    fn nonce_of(i: usize) -> [u8; 16] {
        let mut n = [0u8; 16];
        n[..8].copy_from_slice(&(i as u64).to_be_bytes());
        n
    }

    /// A held-shape reply, decoded: (frames, next offset, done, held ms).
    fn read_held(bytes: &[u8]) -> (Vec<u8>, u32, bool, u32) {
        let held = FetchChunksResponse::held_ms(bytes).expect("held shape");
        match FetchChunksResponse::decode(bytes) {
            Ok(FetchChunksResponse::Chunks { framed, next_offset, done }) => (framed, next_offset, done, held),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn held_polls_keep_one_per_stream_and_a_bounded_total() {
        let t0 = std::time::Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let mut h = HeldPolls::default();
        assert!(matches!(h.park([1; 16], held("a", 0, at(10))), Park::Parked));
        // A newer poll of the same stream replaces the older, which is handed back to answer now.
        match h.park([1; 16], held("b", 2, at(20))) {
            Park::Replaced(old) => assert_eq!((old.request_id.as_str(), old.offset), ("a", 0)),
            other => panic!("{other:?}"),
        }
        assert!(matches!(h.park([2; 16], held("c", 0, at(30))), Park::Parked));
        // Only the ones whose hold ran out (or whose stream is gone) are taken.
        let due = h.take_due(at(20), |_| true);
        assert_eq!(due.len(), 1);
        assert_eq!((due[0].0, due[0].1.request_id.as_str()), ([1; 16], "b"));
        assert_eq!(h.take(&[2; 16]).map(|p| p.request_id), Some("c".into()));
        assert!(h.is_empty() && h.per_peer.is_empty());
        // Full: a poll of a new stream is handed back unheld; one already held is still replaced.
        for i in 0..MAX_HELD_POLLS {
            assert!(matches!(h.park(nonce_of(i), held_by(&format!("p{}", i % 100), "x", 0, at(1))), Park::Parked));
        }
        assert!(matches!(h.park([9; 16], held_by("new", "y", 0, at(1))), Park::Full(p) if p.request_id == "y"));
        assert!(matches!(h.park(nonce_of(0), held_by("p0", "z", 0, at(1))), Park::Replaced(_)));
    }

    #[test]
    fn one_consumer_holds_only_its_share_of_polls() {
        let t = std::time::Instant::now();
        let mut h = HeldPolls::default();
        for i in 0..MAX_HELD_POLLS_PER_PEER {
            assert!(matches!(h.park(nonce_of(i), held_by("busy", "p", 0, t)), Park::Parked));
        }
        // Its next stream's poll is answered at once; another consumer's is still held, and the busy
        // one can still replace a poll it holds.
        assert!(matches!(h.park(nonce_of(1000), held_by("busy", "q", 0, t)), Park::Full(_)));
        assert!(matches!(h.park(nonce_of(1001), held_by("other", "r", 0, t)), Park::Parked));
        assert!(matches!(h.park(nonce_of(0), held_by("busy", "s", 0, t)), Park::Replaced(_)));
        // A poll answered frees its place.
        assert!(h.take(&nonce_of(1)).is_some());
        assert!(matches!(h.park(nonce_of(1000), held_by("busy", "q", 0, t)), Park::Parked));
        assert_eq!((h.per_peer["busy"], h.per_peer["other"]), (MAX_HELD_POLLS_PER_PEER, 1));
    }

    #[test]
    fn an_open_is_held_no_later_than_its_consumer_still_waits() {
        assert_eq!(open_hold_ms(10_000, Duration::ZERO), 10_000);
        assert_eq!(open_hold_ms(10_000, Duration::from_secs(20)), 5_000);
        assert_eq!(open_hold_ms(10_000, Duration::from_secs(25)), 0);
        assert_eq!(open_hold_ms(10_000, Duration::from_secs(29)), 0);
    }

    #[test]
    fn a_poll_payload_may_carry_a_hold() {
        let mut p = [3u8; 16].to_vec();
        p.extend_from_slice(&7u32.to_be_bytes());
        assert_eq!(parse_fetch_chunks(&p), Some(([3; 16], 7, None)));
        p.extend_from_slice(&10_000u32.to_be_bytes());
        assert_eq!(parse_fetch_chunks(&p), Some(([3; 16], 7, Some(10_000))));
        assert_eq!(parse_fetch_chunks(&p[..23]), None);
        assert_eq!(parse_fetch_chunks(&[]), None);
    }

    #[test]
    fn a_held_poll_waits_for_the_next_frame_and_is_owed_what_it_returns() {
        let (_dir, provider) = test_provider(StubAdapter);
        let n = [11u8; 16];
        provider.stream_begin(n, "c", billing(None));
        let parked = |p: &Provider<StubAdapter>| p.held_polls.lock().unwrap().by_nonce.get(&n).map(|h| h.offset);
        // Nothing yet: the poll (or the open, at offset 0) is held, and nothing is owed.
        assert!(provider.hold_or_answer("open".into(), "c", n, 0, 10_000).is_none());
        assert_eq!(parked(&provider), Some(0));
        assert!(provider.serve_commitments.lock().unwrap().get(&n).is_none());
        // The first frame wakes it: answered HOLD_COALESCE later, with what came by then (#3).
        assert!(provider.stream_append_waking(n, &delta("a")).is_none());
        let due = provider.held_polls.lock().unwrap().by_nonce[&n].until;
        assert!(due <= std::time::Instant::now() + HOLD_COALESCE);
        let replies = provider.due_held_replies(due);
        assert_eq!(replies.len(), 1);
        let (framed, next, over, _) = read_held(&replies[0].1);
        assert_eq!((replies[0].0.as_str(), next, over), ("open", 1, false));
        assert_eq!(parse_response(&framed).unwrap().len(), 1);
        assert_eq!(parked(&provider), None);
        assert_eq!(provider.serve_commitments.lock().unwrap()[&n].tokens, 1);
        // A frame with nothing held wakes nothing.
        assert!(provider.stream_append_waking(n, &delta("b")).is_none());
        // With frames waiting, a poll is answered at once, never held.
        let (id, reply) = provider.hold_or_answer("p1".into(), "c", n, 1, 10_000).expect("answered");
        assert_eq!((id.as_str(), read_held(&reply).1, read_held(&reply).3), ("p1", 2, 0));
        assert_eq!(provider.serve_commitments.lock().unwrap()[&n].tokens, 2);
        // Someone else's poll of the stream is refused, never held.
        let (_, reply) = provider.hold_or_answer("p2".into(), "x", n, 2, 10_000).expect("answered");
        assert!(matches!(FetchChunksResponse::decode(&reply), Ok(FetchChunksResponse::Forbidden)));
        assert_eq!(parked(&provider), None);
        // An unknown stream: answered (not found), never held.
        let (_, reply) = provider.hold_or_answer("p3".into(), "c", [12; 16], 0, 10_000).expect("answered");
        assert!(matches!(FetchChunksResponse::decode(&reply), Ok(FetchChunksResponse::NotFound)));
        assert!(provider.held_polls.lock().unwrap().is_empty());
        // No hold asked: answered at once.
        assert!(provider.hold_or_answer("p4".into(), "c", n, 2, 0).is_some());
        // A newer poll replaces a held one, which is answered (plain, empty, at its offset).
        assert!(provider.hold_or_answer("p5".into(), "c", n, 2, 10_000).is_none());
        let (id, reply) = provider.hold_or_answer("p6".into(), "c", n, 2, 10_000).expect("the older one answered");
        assert_eq!(id, "p5");
        assert!(FetchChunksResponse::held_ms(&reply).is_none());
        assert!(matches!(FetchChunksResponse::decode(&reply), Ok(FetchChunksResponse::Chunks { next_offset: 2, done: false, ref framed }) if framed.is_empty()));
        // The terminal frame answers a held poll too, with `done`.
        let (id, reply) = provider.stream_append_waking(n, &done(3)).expect("woken");
        assert_eq!((id.as_str(), read_held(&reply).1, read_held(&reply).2), ("p6", 3, true));
        assert_eq!(provider.serve_commitments.lock().unwrap()[&n].tokens, 3);
    }

    /// #3: a 1-token reply went back as its token, then cost another poll for its `Done`.
    #[test]
    fn a_reply_that_ends_at_once_goes_back_with_its_done_in_one_answer() {
        let (_dir, provider) = test_provider(StubAdapter);
        let n = [21u8; 16];
        provider.stream_begin(n, "c", billing(None));
        assert!(provider.hold_or_answer("open".into(), "c", n, 0, 10_000).is_none());
        // The token wakes it but doesn't answer it; the Done that follows answers it with both.
        assert!(provider.stream_append_waking(n, &delta("OK")).is_none());
        let (id, reply) = provider.stream_append_waking(n, &done(1)).expect("answered by its last frame");
        let (framed, next, over, _) = read_held(&reply);
        assert_eq!((id.as_str(), next, over), ("open", 2, true));
        assert_eq!(parse_response(&framed).unwrap().len(), 2, "token and Done together");
        assert!(provider.held_polls.lock().unwrap().is_empty());
    }

    /// #3: a stream whose client takes the reply whole is held to its end, not answered per frame.
    #[test]
    fn a_whole_reply_is_held_until_its_last_frame() {
        let (_dir, provider) = test_provider(StubAdapter);
        let n = [22u8; 16];
        provider.stream_begin(n, "c", billing(None));
        provider.streams.lock().unwrap().get_mut(&n).unwrap().whole = true;
        assert!(provider.hold_or_answer("open".into(), "c", n, 0, 10_000).is_none());
        let until = provider.held_polls.lock().unwrap().by_nonce[&n].until;
        for t in ["a", "b", "c"] {
            assert!(provider.stream_append_waking(n, &delta(t)).is_none());
        }
        // Still due at its hold's end, not cut short by the frames.
        assert_eq!(provider.held_polls.lock().unwrap().by_nonce[&n].until, until);
        let (_, reply) = provider.stream_append_waking(n, &done(3)).expect("answered by its last frame");
        let (framed, next, over, _) = read_held(&reply);
        assert_eq!((next, over, parse_response(&framed).unwrap().len()), (4, true, 4));
    }

    #[test]
    fn a_held_poll_is_answered_when_its_hold_runs_out_its_stream_goes_or_is_closed() {
        let (_dir, provider) = test_provider(StubAdapter);
        let n = [13u8; 16];
        provider.stream_begin(n, "c", billing(None));
        // A hold above the provider's longest is cut to it.
        assert!(provider.hold_or_answer("p".into(), "c", n, 0, u32::MAX).is_none());
        let (since, until) = {
            let h = provider.held_polls.lock().unwrap();
            let p = &h.by_nonce[&n];
            (p.since, p.until)
        };
        assert_eq!(until - since, Duration::from_millis(MAX_STREAM_HOLD_MS.into()));
        // Not due yet: kept.
        assert!(provider.due_held_replies(since + Duration::from_secs(1)).is_empty());
        assert!(!provider.held_polls.lock().unwrap().is_empty());
        // Due: answered empty at its offset, saying how long it was held.
        let replies = provider.due_held_replies(until);
        assert_eq!(replies.len(), 1);
        let (framed, next, over, held) = read_held(&replies[0].1);
        assert_eq!((framed.is_empty(), next, over, held), (true, 0, false, MAX_STREAM_HOLD_MS));
        assert!(provider.held_polls.lock().unwrap().is_empty());
        // Its stream gone (settled, evicted, expired): answered at the next sweep, not after its hold.
        assert!(provider.hold_or_answer("g".into(), "c", n, 0, 10_000).is_none());
        let kept = provider.streams.lock().unwrap().remove(&n).unwrap();
        let replies = provider.due_held_replies(std::time::Instant::now());
        assert_eq!(replies.len(), 1);
        assert!(matches!(FetchChunksResponse::decode(&replies[0].1), Ok(FetchChunksResponse::NotFound)));
        provider.streams.lock().unwrap().insert(n, kept);
        // A close answers a poll still held for the stream.
        assert!(provider.hold_or_answer("q".into(), "c", n, 0, 10_000).is_none());
        let mut close = n.to_vec();
        close.extend_from_slice(&0u32.to_be_bytes());
        let reply = provider.handle_stream_close("c", &close);
        assert!(matches!(FetchChunksResponse::decode(&reply), Ok(FetchChunksResponse::Chunks { done: true, .. })));
        assert!(provider.held_polls.lock().unwrap().is_empty());
    }

    #[test]
    fn a_stream_stops_generating_once_its_consumer_stops_polling() {
        /// Streams up to 1,000 fragments, stopping when asked (as every adapter checks `stop`).
        struct Counting(std::sync::atomic::AtomicU64);
        impl EngineAdapter for Counting {
            fn engine_name(&self) -> &'static str {
                "counting"
            }
            fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
                Ok(vec![])
            }
            fn serve_stream(&self, req: &InferenceRequest, on_delta: &mut dyn FnMut(&str)) -> Result<ServeOutcome, AdapterError> {
                for _ in 0..1_000 {
                    if req.stop.is_set() {
                        break;
                    }
                    self.0.fetch_add(1, Ordering::Relaxed);
                    on_delta("x ");
                }
                Ok(ServeOutcome { tokens: 1_000, done: true, engine: Default::default(), tool_calls: Vec::new(), hit_token_limit: false })
            }
        }
        let (_dir, provider) = test_provider(Counting(Default::default()));
        let req = |nonce| ServeRequest {
            reply_to: "c".into(),
            model_ref: "m".into(),
            messages: vec![],
            max_tokens: None,
            temperature: None,
            tools: Vec::new(),
            think: None,
            nonce,
            credential: None, deterministic: None, settlement_peg: None, settlement_domain: None, settlement_wallet: None, stream_hold_ms: None, stream_whole: false,
        };
        let run = |nonce: [u8; 16]| {
            generate_guarded(req(nonce), &provider.adapter, &mut |c| provider.stream_append(nonce, c), &mut |_| {
                provider.stream_wanted(&nonce)
            }, None, None)
        };
        // Polled recently: it runs to the end.
        let live = [1u8; 16];
        provider.stream_begin(live, "c", billing(None));
        assert_eq!(run(live).tokens, 1_000);
        assert_eq!(provider.adapter.0.swap(0, Ordering::Relaxed), 1_000);
        // Last polled over STREAM_ABANDON_MS ago: it stops after the fragment that noticed.
        let gone = [2u8; 16];
        provider.stream_begin(gone, "c", billing(None));
        {
            let mut streams = provider.streams.lock().unwrap();
            let b = streams.get_mut(&gone).unwrap();
            b.polled = true;
            b.last_poll_ms = now_unix_ms() - STREAM_ABANDON_MS - 1;
        }
        assert_eq!(run(gone).tokens, 1);
        assert_eq!(provider.adapter.0.swap(0, Ordering::Relaxed), 1);
        // Never polled at all, past its own (longer) limit: it stops too.
        let never = [4u8; 16];
        provider.stream_begin(never, "c", billing(None));
        provider.streams.lock().unwrap().get_mut(&never).unwrap().last_poll_ms = now_unix_ms() - NEVER_POLLED_ABANDON_MS - 1;
        assert_eq!(run(never).tokens, 1);
        assert_eq!(provider.adapter.0.swap(0, Ordering::Relaxed), 1);
        // Closed (settled, or evicted): it stops too.
        let closed = [3u8; 16];
        assert_eq!(run(closed).tokens, 1);
    }

    fn warm_model(engine_ref: &str, family: &str) -> DetectedModel {
        DetectedModel {
            engine_ref: engine_ref.into(),
            canonical_id: String::new(),
            family: family.into(),
            params: String::new(),
            quant: String::new(),
            size_bytes: 0,
            weight_digest: String::new(),
        }
    }

    #[test]
    fn the_warm_up_asks_shared_text_models_for_one_token_and_nothing_else() {
        /// An Ollama-like engine with two text models, an unshared one and an image checkpoint.
        struct Recording(Mutex<Vec<(String, Option<u32>)>>);
        impl EngineAdapter for Recording {
            fn engine_name(&self) -> &'static str {
                "ollama"
            }
            fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
                let m = |r: &str, family: &str| warm_model(r, family);
                Ok(vec![m("a", "qwen2"), m("b", "llama"), m("private", "qwen2"), m("img", "stable-diffusion"), m("c", "qwen2")])
            }
            fn serve_stream(&self, req: &InferenceRequest, _: &mut dyn FnMut(&str)) -> Result<ServeOutcome, AdapterError> {
                self.0.lock().unwrap().push((req.model_ref.clone(), req.max_tokens));
                Ok(ServeOutcome { tokens: 1, done: true, engine: Default::default(), tool_calls: Vec::new(), hit_token_limit: false })
            }
        }
        let (_dir, provider) = test_provider(Recording(Default::default()));
        let provider = provider.with_shared_models(["img", "a", "b", "c"]);
        assert_eq!(provider.warm_up_engine(std::time::Instant::now() + Duration::from_secs(60)), 2);
        let asked = provider.adapter.0.lock().unwrap().clone();
        assert_eq!(asked, vec![("a".to_string(), Some(1)), ("b".to_string(), Some(1))], "shared text models, at most two, one token each");
        // A hosted API or an image workflow engine is never warmed.
        let model = |family: &str| warm_model("m", family);
        assert!(!warm_up_worthwhile("anthropic", &model("claude")));
        assert!(!warm_up_worthwhile("comfyui", &model("comfyui-workflow")));
        assert!(!warm_up_worthwhile("auto", &model("comfyui-workflow")));
        assert!(warm_up_worthwhile("auto", &model("qwen2")));
        assert!(warm_up_worthwhile("llama.cpp", &model("")));
        // Embedding and Ollama cloud models never.
        assert!(!warm_up_worthwhile("ollama", &model("nomic-bert")));
        assert!(!warm_up_worthwhile("ollama", &warm_model("mxbai-embed-large:latest", "")));
        assert!(!warm_up_worthwhile("ollama", &warm_model("gpt-oss:120b-cloud", "gptoss")));
        // Past the deadline it starts nothing.
        assert_eq!(provider.warm_up_engine(std::time::Instant::now()), 0);
    }

    #[test]
    fn a_buffered_reply_counts_as_delivered_only_once_it_reached_its_consumer() {
        let (_dir, provider) = test_provider(StubAdapter);
        let n = [8u8; 16];
        provider.record_commitment(n, "m".into(), 5, "c", false, None);
        // Its reply never went out (or failed): not delivered, so expiring unpaid isn't held against
        // the consumer (`prune_expired_commitments` counts only delivered ones).
        assert!(!provider.serve_commitments.lock().unwrap()[&n].delivered);
        // Another peer's fetch of it reaching that peer marks nothing.
        provider.mark_delivered(n, "x");
        assert!(!provider.serve_commitments.lock().unwrap()[&n].delivered);
        // Its consumer got it: now it is.
        provider.mark_delivered(n, "c");
        assert!(provider.serve_commitments.lock().unwrap()[&n].delivered);
        // A nonce with no commitment (a refusal) is left alone.
        provider.mark_delivered([9u8; 16], "c");
        assert_eq!(provider.serve_commitments.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_full_commitment_map_makes_room_from_replies_that_never_arrived() {
        let commit = |peer: &str, at: u64, delivered: bool| ServeCommitment {
            model_id: "m".into(), tokens: 1, recorded_ms: at, served_peer: peer.into(), delivered, wallet: None,
        };
        let mut map = HashMap::new();
        for i in 0..MAX_COMMITMENTS {
            let mut n = [0u8; 16];
            n[..8].copy_from_slice(&(i as u64).to_le_bytes());
            // Spread over peers so the per-peer cap doesn't bite; two undelivered, the rest delivered.
            insert_commitment(&mut map, n, commit(&format!("p{}", i % 100), 10 + i as u64, i != 50 && i != 70));
        }
        assert_eq!(map.len(), MAX_COMMITMENTS);
        insert_commitment(&mut map, [0xAA; 16], commit("new", 1_000_000, true));
        assert!(map.contains_key(&[0xAA; 16]), "room was made");
        let mut n50 = [0u8; 16];
        n50[..8].copy_from_slice(&50u64.to_le_bytes());
        assert!(!map.contains_key(&n50), "the oldest undelivered one went");
        insert_commitment(&mut map, [0xBB; 16], commit("new2", 1_000_001, true));
        insert_commitment(&mut map, [0xCC; 16], commit("new3", 1_000_002, true));
        assert!(map.contains_key(&[0xBB; 16]));
        assert!(!map.contains_key(&[0xCC; 16]), "with only delivered ones left, nothing more is added");
        assert_eq!(map.len(), MAX_COMMITMENTS);
    }

    // ── Review round 3, S8: close-and-fetch ──

    #[test]
    fn a_close_returns_what_was_counted_and_nothing_newer() {
        let n = [11u8; 16];
        let mut map = HashMap::new();
        stream_begin_billed_in(&mut map, n, "c", 0, billing(None));
        for w in ["a", "b", "c"] {
            stream_append_in(&mut map, &n, &delta(w), 1);
        }
        // The consumer polled from 0; the provider sent 3 frames (counted) but the reply was lost.
        let owed = fetch_chunks_billed(&mut map, &n, "c", 0, 2).1.unwrap().tokens;
        // More is generated meanwhile; nobody has polled for it.
        stream_append_in(&mut map, &n, &delta("d"), 3);
        // The consumer closes from where it had got to (0): it gets exactly the counted frames.
        let mut consumer = crate::serve::StreamTally::default();
        let resp = close_stream_in(&mut map, &n, "c", 0, 4);
        consumer_count(&mut consumer, &resp);
        assert!(matches!(resp, FetchChunksResponse::Chunks { next_offset: 3, done: true, .. }), "{resp:?}");
        assert_eq!(consumer.billable(None), owed, "both sides now count the same");
        // Closed: a later poll, or close, returns nothing new and owes nothing more.
        stream_append_in(&mut map, &n, &delta("e"), 5);
        assert_eq!(fetch_chunks_billed(&mut map, &n, "c", 3, 6).1, None);
        assert!(matches!(fetch_chunks_billed(&mut map, &n, "c", 3, 6).0, FetchChunksResponse::Chunks { ref framed, .. } if parse_response(framed).unwrap().is_empty()));
        // Someone else can't close it, and an unknown stream is NotFound.
        assert_eq!(close_stream_in(&mut map, &n, "x", 0, 7), FetchChunksResponse::Forbidden);
        assert_eq!(close_stream_in(&mut map, &[0u8; 16], "c", 0, 7), FetchChunksResponse::NotFound);
    }

    #[test]
    fn a_read_stream_is_kept_for_its_payment_window_and_closing_stops_generation() {
        let (_dir, provider) = test_provider(StubAdapter);
        let n = [12u8; 16];
        provider.stream_begin(n, "c", billing(None));
        provider.stream_append(n, &delta("a"));
        assert!(provider.stream_wanted(&n));
        let mut close = n.to_vec();
        close.extend_from_slice(&0u32.to_be_bytes());
        // Its commitment, last stamped long ago, is refreshed by its consumer's close (round 8 S8-3).
        provider.serve_commitments.lock().unwrap().insert(
            n,
            ServeCommitment { model_id: "m".into(), tokens: 1, recorded_ms: 1, served_peer: "c".into(), delivered: true, wallet: None },
        );
        let resp = FetchChunksResponse::decode(&provider.handle_stream_close("c", &close)).unwrap();
        assert!(matches!(resp, FetchChunksResponse::Chunks { done: true, .. }));
        assert!(!provider.stream_wanted(&n), "closing stops generation");
        assert!(provider.serve_commitments.lock().unwrap()[&n].recorded_ms > 1, "refreshed by the close");
        // Retention: an unread finished stream goes after the stream TTL, an unread one still
        // generating outlives the abandon window (R5S-6); a read one lasts the commitment's.
        let map = provider.streams.lock().unwrap();
        let mut b = StreamBuffer { recorded_ms: 0, fetched_hi: 0, done: true, ..clone_buffer(&map[&n]) };
        assert!(stream_expired(&b, STREAM_TTL_MS + 1));
        b.done = false;
        assert!(!stream_expired(&b, STREAM_ABANDON_MS));
        assert!(stream_expired(&b, STREAM_ABANDON_MS + 30_001));
        b.done = true;
        b.fetched_hi = 1;
        assert!(!stream_expired(&b, STREAM_TTL_MS + 1));
        assert!(stream_expired(&b, COMMITMENT_TTL_MS.max(STREAM_TTL_MS) + 1));
    }

    fn clone_buffer(b: &StreamBuffer) -> StreamBuffer {
        StreamBuffer {
            reply_to: b.reply_to.clone(),
            base_offset: b.base_offset,
            chunks: b.chunks.clone(),
            done: b.done,
            bytes: b.bytes,
            recorded_ms: b.recorded_ms,
            last_poll_ms: b.last_poll_ms,
            tally: b.tally,
            fetched_hi: b.fetched_hi,
            billing: b.billing.clone(),
            closed: b.closed,
            polled: b.polled,
            whole: b.whole,
        }
    }

    // ── #4: push streams ─────────────────────────────────────────────────

    #[test]
    fn a_push_read_keeps_what_it_returned_until_it_is_acknowledged() {
        let n = [21u8; 16];
        let mut map = HashMap::new();
        stream_begin_billed_in(&mut map, n, "c", 0, billing(None));
        for w in ["a", "b", "c"] {
            stream_append_in(&mut map, &n, &delta(w), 1);
        }
        let (resp, owed) = fetch_chunks_at(&mut map, &n, "c", 0, 2, false);
        assert!(matches!(resp, FetchChunksResponse::Chunks { next_offset: 3, done: false, .. }));
        assert_eq!(owed.expect("returned → owed").tokens, 3);
        // The next push read, at the offset the last one reached, drops nothing.
        let _ = fetch_chunks_at(&mut map, &n, "c", 3, 3, false);
        assert_eq!((map[&n].base_offset, map[&n].chunks.len()), (0, 3));
        // The push stream broke after the first frame arrived: a poll from there gets the rest.
        let (resp, owed) = fetch_chunks_billed(&mut map, &n, "c", 1, 4);
        let FetchChunksResponse::Chunks { framed, next_offset: 3, .. } = resp else { panic!("{resp:?}") };
        assert_eq!(parse_response(&framed).unwrap().len(), 2);
        assert_eq!(owed, None, "already counted when pushed");
    }

    #[test]
    fn an_acknowledgement_drops_only_what_was_returned_and_only_for_its_consumer() {
        let n = [22u8; 16];
        let mut map = HashMap::new();
        stream_begin_billed_in(&mut map, n, "c", 0, billing(None));
        for w in ["a", "b", "c", "d"] {
            stream_append_in(&mut map, &n, &delta(w), 1);
        }
        let _ = fetch_chunks_at(&mut map, &n, "c", 0, 2, false);
        // Two more, not yet pushed.
        stream_append_in(&mut map, &n, &delta("e"), 3);
        stream_append_in(&mut map, &n, &delta("f"), 3);
        assert!(!ack_stream_in(&mut map, &n, "x", 4, 5), "not its stream");
        // An acknowledgement past what was returned drops no more than that.
        assert!(ack_stream_in(&mut map, &n, "c", 6, 6));
        let b = &map[&n];
        assert_eq!((b.base_offset, b.chunks.len(), b.last_poll_ms), (4, 2, 6));
        // One that drops nothing doesn't count as reading.
        assert!(!ack_stream_in(&mut map, &n, "c", 6, 9));
        assert_eq!(map[&n].last_poll_ms, 6);
        assert!(!ack_stream_in(&mut map, &[0; 16], "c", 1, 7), "no such stream");
        // A stream nothing was returned from can't be kept alive by acknowledgements.
        let m = [23u8; 16];
        stream_begin_billed_in(&mut map, m, "c", 0, billing(None));
        stream_append_in(&mut map, &m, &delta("a"), 1);
        assert!(!ack_stream_in(&mut map, &m, "c", 1, 50));
        assert_eq!(map[&m].last_poll_ms, 0);
    }

    #[test]
    fn a_push_streams_own_poll_is_held_past_the_held_poll_caps() {
        let now = std::time::Instant::now() + Duration::from_secs(10);
        let mut held = HeldPolls::default();
        for i in 0..MAX_HELD_POLLS_PER_PEER {
            let mut n = [0u8; 16];
            n[..8].copy_from_slice(&(i as u64).to_be_bytes());
            assert!(matches!(held.park(n, held_by("c", "p", 0, now)), Park::Parked));
        }
        assert!(matches!(held.park([0xEE; 16], held_by("c", "q", 0, now)), Park::Full(_)));
        let mut push = held_by("c", "push:1", 0, now);
        push.push = true;
        assert!(matches!(held.park([0xEF; 16], push), Park::Parked));
        assert!(held.is_push(&[0xEF; 16]) && !held.is_push(&[0xEE; 16]));
    }

    /// End to end over two nodes on this machine: a stream is pushed, and one whose push stream
    /// breaks partway is finished by polls from where its consumer was, every token once and in order.
    #[test]
    fn a_stream_is_pushed_and_finished_by_polls_when_its_push_stream_breaks() {
        struct Slow(Arc<std::sync::atomic::AtomicUsize>);
        impl EngineAdapter for Slow {
            fn engine_name(&self) -> &'static str {
                "stub"
            }
            fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
                Ok(vec![])
            }
            fn serve_stream(&self, _req: &InferenceRequest, on_delta: &mut dyn FnMut(&str)) -> Result<ServeOutcome, AdapterError> {
                for i in 0..12 {
                    std::thread::sleep(Duration::from_millis(60));
                    on_delta(&format!("t{i} "));
                    self.0.fetch_add(1, Ordering::SeqCst);
                }
                Ok(ServeOutcome { tokens: 12, done: true, engine: Default::default(), tool_calls: Vec::new(), hit_token_limit: false })
            }
        }
        openhydra_network::node::disable_mdns();
        let made = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (_pdir, provider) = test_provider(Slow(Arc::clone(&made)));
        let provider = Arc::new(provider.with_shared_models(["m"]));
        let provider_id = provider.net.libp2p_peer_id().to_string();
        // The listener comes up just after the node starts: wait for it (under a busy full-suite run
        // the first status could come before it).
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let addr = loop {
            let found = provider
                .net
                .status()
                .unwrap()
                .listen_addrs
                .into_iter()
                .find(|a| a.starts_with("/ip4/127.0.0.1/tcp/"));
            match found {
                Some(a) => break a,
                None if std::time::Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
                None => panic!("no loopback listen address within 10 s"),
            }
        };
        {
            let p = Arc::clone(&provider);
            std::thread::spawn(move || p.run_inbound(Duration::from_millis(20), Duration::from_secs(3600), 4));
        }
        let cdir = tempfile::tempdir().unwrap();
        let cnet = openhydra_network::handle::NetworkHandle::start(openhydra_network::node::NodeConfig {
            identity_path: cdir.path().join("id.key"),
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
        cnet.pin_peer_addrs(&provider_id, &[addr]).unwrap();
        // A first request makes the connection a push stream rides.
        cnet.proxy_forward_timeout(provider_id.clone(), vec![OWN_MODELS_REQUEST], Duration::from_secs(10)).unwrap();
        let consumer_id = cnet.libp2p_peer_id().to_string();
        let consumer = crate::consumer::ConsumerNode::new(cnet);
        let request = |nonce: u8| ServeRequest {
            reply_to: consumer_id.clone(),
            model_ref: "m".into(),
            messages: vec![crate::adapter::ChatMessage { role: "user".into(), content: "hi".into(), ..Default::default() }],
            max_tokens: Some(64),
            temperature: None,
            tools: Vec::new(),
            think: None,
            nonce: [nonce; 16],
            credential: None,
            deterministic: None,
            settlement_peg: None,
            settlement_domain: None,
            settlement_wallet: None,
            stream_hold_ms: Some(10_000),
            stream_whole: false,
        };
        let expected: String = (0..12).map(|i| format!("t{i} ")).collect();

        // Pushed from start to end.
        let mut text = String::new();
        let out = consumer.exchange(&provider_id, &request(31), &|| false, &mut |d| text.push_str(d));
        assert!(out.result.is_ok(), "{:?}", out.result.err());
        assert_eq!(text, expected);
        assert_eq!(provider.net.push_streams_served(), 1, "the stream was pushed");

        // Its push stream ends after the fourth token: the rest comes by polls.
        made.store(0, Ordering::SeqCst);
        let breaker = {
            let (p, made) = (Arc::clone(&provider), Arc::clone(&made));
            std::thread::spawn(move || {
                while made.load(Ordering::SeqCst) < 4 {
                    std::thread::sleep(Duration::from_millis(5));
                }
                let id = p.pushed.lock().unwrap().keys().next().cloned().expect("pushed");
                p.net.end_push(&id);
            })
        };
        let mut text = String::new();
        let out = consumer.exchange(&provider_id, &request(32), &|| false, &mut |d| text.push_str(d));
        breaker.join().unwrap();
        assert!(out.result.is_ok(), "{:?}", out.result.err());
        assert_eq!(text, expected, "every token once, in order");
        assert_eq!(provider.net.push_streams_served(), 2);
        assert!(provider.pushed.lock().unwrap().is_empty(), "nothing left pushed");

        // Its client leaves after the third token and the stream is closed at once, while the
        // provider holds the push stream's own poll: nothing is left pushed (review 18 Nov).
        made.store(0, Ordering::SeqCst);
        let got = std::cell::Cell::new(0);
        let out = consumer.exchange(&provider_id, &request(33), &|| got.get() >= 3, &mut |_| got.set(got.get() + 1));
        assert!(matches!(out.result, Err(AdapterError::Cancelled(_))), "{:?}", out.result);
        assert_eq!(provider.net.push_streams_served(), 3);
        let mut close = [33u8; 16].to_vec();
        close.extend_from_slice(&out.stream_offset.to_be_bytes());
        let reply = provider.handle_stream_close(&consumer_id, &close);
        assert!(matches!(FetchChunksResponse::decode(&reply), Ok(FetchChunksResponse::Chunks { done: true, .. })));
        assert!(provider.pushed.lock().unwrap().is_empty(), "the closed stream's push ended");
    }
}
