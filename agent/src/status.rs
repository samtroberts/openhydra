// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The agent's introspection endpoint (`--status-bind`, P0 of the network-suite plan).
//!
//! A tiny, GET-only, loopback-oriented HTTP server exposing read-only JSON about the
//! running node: the network snapshot (peers / DHT / reservations / counters — assembled
//! by the event loop's `Status` command) plus agent-side transfer counters (requests,
//! tokens, per-model TPS aggregates). This is what the desktop app's Peers/DHT/Swarm
//! views read; it is also `curl`-able for debugging.
//!
//! Deliberately **not** axum: the provider role is tokio-free by design, responses are
//! tiny one-shot JSON documents, and a `std::net::TcpListener` + thread-per-connection
//! loop keeps the dependency surface at zero. HTTP/1.1, `Connection: close`, GET only.
//!
//! Security: bind loopback (the default; the flag accepts other binds but warns), plus
//! an optional bearer token — if `OPENHYDRA_STATUS_TOKEN` is set at launch, every
//! request must carry `Authorization: Bearer <token>` (the desktop app sets a random
//! one per launch so other local users/processes can't read peer data).

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::Serialize;

/// How many recent ledger rows each role keeps in memory for the desktop's Ledger view.
/// A small bounded ring: the view shows "recent" activity, not the durable receipt archive
/// (which the provider persists to redb only when launched with `--db`).
const LEDGER_RING_CAP: usize = 250;

use openhydra_network::handle::StatusClient;

/// Per-model rolling serve aggregates.
#[derive(Debug, Default, Clone, Serialize)]
pub struct ModelStats {
    pub requests: u64,
    pub tokens: u64,
    /// Sum of per-serve native TPS and how many serves it covers (local ones included: the speed
    /// is the engine's either way), for the mean.
    #[serde(skip)]
    tps_sum: f64,
    #[serde(skip)]
    tps_n: u64,
    /// Mean engine-native generation TPS across serves (0 when unknown).
    pub avg_native_tps: f64,
}

/// One recent transaction for the desktop's Ledger view (#5). A `served` row is minted
/// when the provider co-signs a settlement receipt; a `used` row when the consumer finishes
/// a completion. Bounded ring (newest-first) — not the durable archive.
#[derive(Debug, Clone, Serialize)]
pub struct LedgerRow {
    /// Unix ms when the row was recorded.
    pub ts_ms: u64,
    /// `"served"` (this node served a peer) or `"used"` (this node consumed from a peer).
    pub kind: &'static str,
    pub model: String,
    /// The counterparty's short peer id (the consumer we served / the provider we used).
    pub counterparty: String,
    pub tokens: u64,
    /// Cost-weighted credits earned (`served`) or spent (`used`) on this row, on the same scale as
    /// `credits_earned` / `credits_spent`. `None` when not known (rows from older builds).
    pub credits: Option<u64>,
}

/// Agent-side transfer counters, shared between the serving role (writer) and the
/// status server (reader). Cheap atomics for the totals; one small mutex for the
/// per-model map (touched once per request, never per token).
///
/// Both roles share one instance: the **provider** writes the served side
/// (`record_serve` + `served` ledger rows), the **consumer/gateway** the consumed side
/// (`record_consume` + `used` ledger rows). The desktop merges the two processes' views.
#[derive(Debug, Default)]
pub struct TransferStats {
    pub requests_served: AtomicU64,
    pub tokens_served: AtomicU64,
    pub serve_errors: AtomicU64,
    pub aup_refusals: AtomicU64,
    /// Provider-side: streams served on a push stream (#4), the rest of `requests_served` streamed
    /// by polls (or buffered). A visibility counter.
    pub streams_pushed: AtomicU64,
    /// M4-base: inbound serves refused at the swarm gate (private model, missing/invalid/wrong-peer
    /// credential). A visibility counter, like `aup_refusals`.
    pub swarm_refusals: AtomicU64,
    /// Consumer-side: serves whose provider said it bills by a rule newer than this build knows, so
    /// its count wasn't judged (review B6). Many of these from one provider are worth a look.
    pub unknown_billing_rules: AtomicU64,
    /// Consumer-side: bills settled unchecked because the token counters and their queue were full
    /// (review 2026-10-14, M7). Should stay 0.
    pub recounts_skipped: AtomicU64,
    pub receipts_ledgered: AtomicU64,
    /// Credit-tiering: **cost-weighted** credit earned on settled serves (`Σ cost_tier.weight ×
    /// weighted_tokens`), the honest replacement for the flat served-token count. Accrued at
    /// settlement (a co-signed receipt carries the canonical id → the real tier). Distinct from
    /// `tokens_served`: a 30B serve earns far more credit than a 1B one for the same tokens.
    pub credits_earned: AtomicU64,
    /// Consumer-side totals (mirror of the served ones), for the give-to-get "used" figures.
    pub requests_consumed: AtomicU64,
    pub tokens_consumed: AtomicU64,
    /// Credit-tiering: cost-weighted credit **spent** on consumptions (at the model's claimed tier —
    /// you pay full for what you use). The symmetric half of `credits_earned`.
    pub credits_spent: AtomicU64,
    /// Provider-side: tokens served to this machine's own gateway (`--self-consumer`). Not a market
    /// transaction, so kept out of `tokens_served` and the per-model served totals.
    pub tokens_local: AtomicU64,
    per_model: Mutex<HashMap<String, ModelStats>>,
    /// Fix plan J (J6), provider-side: what each private swarm's members used, by the quota class
    /// their credential names (`(swarm, class)`). Metering only: the receipt is unchanged.
    swarm_usage: Mutex<HashMap<(String, String), SwarmUsage>>,
    /// Per-model consumed aggregates (consumer/gateway side). TPS is not meaningful here.
    consumed_per_model: Mutex<HashMap<String, ModelStats>>,
    /// Newest-first ring of recent ledger rows (both `served` and `used`), for the Ledger view.
    recent: Mutex<VecDeque<LedgerRow>>,
    /// The provider's live share view (policy mode + intended list + last-announced set), written
    /// by the provider on each announce and read by the `/status/share` endpoint. Empty for the
    /// consumer/gateway role, which announces nothing.
    share: Mutex<crate::share_policy::ShareStatusView>,
    /// Provider-side: "Announce now" requests and when the provider last announced, shared by the
    /// status endpoint (which takes the requests) and the provider's serve loop (which runs them).
    pub announce_requests: AnnounceRequests,
}

/// The least time between an announce and one "Announce now" asks for. Each is a full announce of
/// every model, and a bootstrap takes 300 messages from one author at once and then 3 a second: a
/// 100-model provider clicking three or four times in a row had its announcements dropped
/// (adversarial review 29 Nov).
pub const MANUAL_ANNOUNCE_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_secs(15);

/// "Announce now" (`POST /control/announce`: the app's button, `openhydra-agent announce`). Kept
/// apart from the network generation, which it used to bump: the serve loop could not tell a
/// request from a network change (it logged one as the other), and nothing could rate-limit the
/// requests without also delaying a re-announce after a real network change.
#[derive(Debug, Default)]
pub struct AnnounceRequests {
    inner: Mutex<AnnounceRequestState>,
}

#[derive(Debug, Default)]
struct AnnounceRequestState {
    /// Requests taken so far; the serve loop owes an announce while this is past what it last saw.
    requested: u64,
    /// When the provider last announced successfully (any reason).
    announced_at: Option<std::time::Instant>,
}

/// The answer to an "Announce now" request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnnounceAnswer {
    /// The serve loop announces at its next tick.
    Queued,
    /// The provider announced `seconds_ago` seconds ago; another may be asked for in `retry_in`.
    Recent { seconds_ago: u64, retry_in: u64 },
}

impl AnnounceRequests {
    /// Take a request made at `now`, unless the provider announced less than
    /// [`MANUAL_ANNOUNCE_MIN_INTERVAL`] before it.
    pub fn request(&self, now: std::time::Instant) -> AnnounceAnswer {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = s.announced_at {
            let ago = now.saturating_duration_since(at);
            if ago < MANUAL_ANNOUNCE_MIN_INTERVAL {
                let retry_in = (MANUAL_ANNOUNCE_MIN_INTERVAL - ago).as_secs_f64().ceil() as u64;
                return AnnounceAnswer::Recent { seconds_ago: ago.as_secs(), retry_in };
            }
        }
        s.requested += 1;
        AnnounceAnswer::Queued
    }

    /// How many requests have been taken.
    pub fn requested(&self) -> u64 {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).requested
    }

    /// The provider announced successfully at `at`.
    pub fn announced(&self, at: std::time::Instant) {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).announced_at = Some(at);
    }

    /// When the provider last announced successfully, if it has. Read-only, so a test can watch the
    /// serve loop record its announces without taking a request (mutation check 30 Nov).
    pub fn announced_at(&self) -> Option<std::time::Instant> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).announced_at
    }
}

impl TransferStats {
    /// Record one completed serve (called by the provider after the engine stream ends).
    pub fn record_serve(&self, model: &str, tokens: u64, native_tps: f64, ok: bool) {
        self.record_serve_for(model, tokens, native_tps, ok, false);
    }

    /// [`record_serve`](Self::record_serve) for a serve to this machine's own gateway (`local`):
    /// its speed still counts towards the model's average, its tokens go to `tokens_local` only.
    pub fn record_serve_for(&self, model: &str, tokens: u64, native_tps: f64, ok: bool, local: bool) {
        if !local {
            self.requests_served.fetch_add(1, Ordering::Relaxed);
            if !ok {
                self.serve_errors.fetch_add(1, Ordering::Relaxed);
            }
        }
        if local {
            self.tokens_local.fetch_add(tokens, Ordering::Relaxed);
        } else {
            self.tokens_served.fetch_add(tokens, Ordering::Relaxed);
        }
        if let Ok(mut map) = self.per_model.lock() {
            let entry = map.entry(model.to_string()).or_default();
            if !local {
                entry.requests += 1;
                entry.tokens += tokens;
            }
            if native_tps > 0.0 {
                entry.tps_sum += native_tps;
            }
            entry.tps_n += 1;
            entry.avg_native_tps = (entry.tps_sum / entry.tps_n.max(1) as f64 * 10.0).round() / 10.0;
        }
    }

    /// Fix plan J (J6): meter one serve to a private swarm's member under its credential's quota
    /// class (empty: `default`). At most [`MAX_SWARM_USAGE_ROWS`] rows; past that, new ones fold
    /// into `(swarm, "other")`. Metering only: nothing is refused or billed by it.
    pub fn record_swarm_usage(&self, swarm: &str, quota_class: &str, tokens: u64) {
        let class: String = match quota_class.trim() {
            "" => "default".to_string(),
            c => c.chars().take(MAX_QUOTA_CLASS_CHARS).collect(),
        };
        let swarm: String = swarm.chars().take(128).collect();
        if let Ok(mut map) = self.swarm_usage.lock() {
            let key = if map.len() >= MAX_SWARM_USAGE_ROWS && !map.contains_key(&(swarm.clone(), class.clone())) {
                (swarm, "other".to_string())
            } else {
                (swarm, class)
            };
            let e = map.entry(key).or_default();
            e.requests += 1;
            e.tokens += tokens;
        }
    }

    /// Fix plan J (J6): the metered rows, by swarm then class.
    pub fn swarm_usage_rows(&self) -> Vec<SwarmUsageRow> {
        let mut rows: Vec<SwarmUsageRow> = self
            .swarm_usage
            .lock()
            .map(|m| m.iter().map(|((swarm, class), u)| SwarmUsageRow { swarm: swarm.clone(), quota_class: class.clone(), requests: u.requests, tokens: u.tokens }).collect())
            .unwrap_or_default();
        rows.sort_by(|a, b| (&a.swarm, &a.quota_class).cmp(&(&b.swarm, &b.quota_class)));
        rows
    }

    /// Record one completed **consumption** (called by the consumer after a completion). The
    /// symmetric half of `record_serve`: net-new per-model consumed tracking so the desktop's
    /// give-to-get "used" figures and the served-vs-used timeline are correct — including
    /// tokens consumed by external OpenAI clients (e.g. a coding agent) pointed at the gateway,
    /// which the desktop's own chat counter never sees.
    pub fn record_consume(&self, model: &str, tokens: u64) {
        self.requests_consumed.fetch_add(1, Ordering::Relaxed);
        self.tokens_consumed.fetch_add(tokens, Ordering::Relaxed);
        if let Ok(mut map) = self.consumed_per_model.lock() {
            let entry = map.entry(model.to_string()).or_default();
            entry.requests += 1;
            entry.tokens += tokens;
        }
    }

    /// Accrue cost-weighted credit **earned** on a settled serve (credit-tiering). Called by the
    /// provider from `record_consumption`, where the co-signed receipt supplies the canonical id.
    pub fn add_credits_earned(&self, credits: u64) {
        self.credits_earned.fetch_add(credits, Ordering::Relaxed);
    }

    /// Accrue cost-weighted credit **spent** on a consumption (credit-tiering). Called by the
    /// consumer at settlement, where it knows the provider's canonical id.
    pub fn add_credits_spent(&self, credits: u64) {
        self.credits_spent.fetch_add(credits, Ordering::Relaxed);
    }

    /// Push a recent ledger row (newest-first, bounded). `now_ms` is passed in so the caller
    /// owns the clock (keeps this pure/testable).
    pub fn record_ledger(&self, now_ms: u64, kind: &'static str, model: &str, counterparty: &str, tokens: u64, credits: Option<u64>) {
        if let Ok(mut ring) = self.recent.lock() {
            ring.push_front(LedgerRow {
                ts_ms: now_ms,
                kind,
                model: model.to_string(),
                counterparty: counterparty.to_string(),
                tokens,
                credits,
            });
            while ring.len() > LEDGER_RING_CAP {
                ring.pop_back();
            }
        }
    }

    /// Publish the provider's current share view (called by the provider after each announce). The
    /// status server's `/status/share` endpoint reads it so the desktop can render each model's
    /// real state (announced / pending / off) rather than guessing from detection + settings.
    pub fn publish_share(&self, view: crate::share_policy::ShareStatusView) {
        if let Ok(mut g) = self.share.lock() {
            *g = view;
        }
    }

    /// The most recently published share view (default/empty until the provider announces, and for
    /// the consumer/gateway role which never announces).
    pub fn share_snapshot(&self) -> crate::share_policy::ShareStatusView {
        self.share.lock().map(|g| g.clone()).unwrap_or_default()
    }

    /// Rehydrate the recent ring + lifetime totals from the durable ledger on boot, so the
    /// desktop Ledger view and its counters survive a restart (the in-memory ring is otherwise
    /// zeroed each launch). `rows` are newest-first (as [`Store::recent_ledger_rows`] returns);
    /// the totals are the all-time aggregates from [`Store::ledger_totals`]. Called once at
    /// startup, before serving begins.
    ///
    /// [`Store::recent_ledger_rows`]: openhydra_protocol::store::Store::recent_ledger_rows
    /// [`Store::ledger_totals`]: openhydra_protocol::store::Store::ledger_totals
    pub fn rehydrate_ledger(
        &self,
        rows: &[openhydra_protocol::store::LedgerEntry],
        served_tokens: u64,
        used_tokens: u64,
        served_count: u64,
    ) {
        if let Ok(mut ring) = self.recent.lock() {
            ring.clear();
            for e in rows.iter().take(LEDGER_RING_CAP) {
                ring.push_back(LedgerRow {
                    ts_ms: e.ts_ms,
                    kind: match e.kind.as_str() {
                        "served" => "served",
                        "check" => "check",
                        _ => "used",
                    },
                    model: e.model.clone(),
                    counterparty: e.counterparty.clone(),
                    tokens: e.tokens,
                    credits: e.credits,
                });
            }
        }
        self.tokens_served.store(served_tokens, Ordering::Relaxed);
        self.tokens_consumed.store(used_tokens, Ordering::Relaxed);
        self.receipts_ledgered.store(served_count, Ordering::Relaxed);
    }

    fn snapshot(&self) -> TransfersView {
        TransfersView {
            requests_served: self.requests_served.load(Ordering::Relaxed),
            tokens_served: self.tokens_served.load(Ordering::Relaxed),
            serve_errors: self.serve_errors.load(Ordering::Relaxed),
            aup_refusals: self.aup_refusals.load(Ordering::Relaxed),
            streams_pushed: self.streams_pushed.load(Ordering::Relaxed),
            swarm_refusals: self.swarm_refusals.load(Ordering::Relaxed),
            unknown_billing_rules: self.unknown_billing_rules.load(Ordering::Relaxed),
            recounts_skipped: self.recounts_skipped.load(Ordering::Relaxed),
            receipts_ledgered: self.receipts_ledgered.load(Ordering::Relaxed),
            credits_earned: self.credits_earned.load(Ordering::Relaxed),
            requests_consumed: self.requests_consumed.load(Ordering::Relaxed),
            tokens_consumed: self.tokens_consumed.load(Ordering::Relaxed),
            credits_spent: self.credits_spent.load(Ordering::Relaxed),
            tokens_local: self.tokens_local.load(Ordering::Relaxed),
            per_model: self.per_model.lock().map(|m| m.clone()).unwrap_or_default(),
            swarm_usage: self.swarm_usage_rows(),
            consumed_per_model: self.consumed_per_model.lock().map(|m| m.clone()).unwrap_or_default(),
            recent: self.recent.lock().map(|r| r.iter().cloned().collect()).unwrap_or_default(),
        }
    }
}

#[derive(Debug, Default, Serialize)]
struct TransfersView {
    requests_served: u64,
    tokens_served: u64,
    serve_errors: u64,
    aup_refusals: u64,
    streams_pushed: u64,
    swarm_refusals: u64,
    unknown_billing_rules: u64,
    recounts_skipped: u64,
    receipts_ledgered: u64,
    credits_earned: u64,
    requests_consumed: u64,
    tokens_consumed: u64,
    credits_spent: u64,
    tokens_local: u64,
    per_model: HashMap<String, ModelStats>,
    /// Fix plan J (J6): private swarms' use, by quota class.
    swarm_usage: Vec<SwarmUsageRow>,
    consumed_per_model: HashMap<String, ModelStats>,
    recent: Vec<LedgerRow>,
}

/// Fix plan J (J6): how many `(swarm, quota class)` rows the provider keeps.
pub const MAX_SWARM_USAGE_ROWS: usize = 256;
/// Fix plan J (J6): a quota class is cut to this many characters.
pub const MAX_QUOTA_CLASS_CHARS: usize = 64;

/// One private swarm's use under one quota class (provider-side, since this process started).
#[derive(Debug, Default, Clone, Copy)]
struct SwarmUsage {
    requests: u64,
    tokens: u64,
}

/// One `(swarm, quota class)` row of [`TransferStats::swarm_usage_rows`].
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct SwarmUsageRow {
    pub swarm: String,
    pub quota_class: String,
    pub requests: u64,
    pub tokens: u64,
}

/// One counterparty's earned reputation for one model (consumer-side). Reputation is per
/// `(peer, model)` since credit-tiering Phase 4a, so an entry is a `(openhydra_peer_id, model_id)`
/// pair; `model_id` is omitted only for a legacy pre-migration snapshot that carried no model.
#[derive(Debug, Clone, Serialize)]
pub struct RepEntry {
    pub openhydra_peer_id: String,
    /// The model this score is for (the model half of the reputation key). `None` only for a
    /// legacy bare-peer snapshot (should not occur after the Phase 4a boot migration).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Earned reputation in `[0, 100]`, decayed to now (50 = neutral): the score routing and
    /// pricing use. See `verify.rs`.
    pub score: f64,
    /// The score as of the last verification outcome, before decay. `None` from an older snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standing_score: Option<f64>,
    /// The achieved authenticity tier for this `(peer, model)` (`trust::AuthenticityTier` label,
    /// e.g. `"A1-reputation-redundant"`) — resolved from the redundant-exec audit history this
    /// consumer has for the pair (UNIFIED_TRUST_STACK), lifted to A2 by passing log-prob checks
    /// against this gateway's references. `None` for a legacy snapshot that carried no such resolution.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub authenticity: Option<String>,
    /// Cumulative **gated voucher** net owed to this provider for this model — the off-chain
    /// crypto-rail running total (`payout::GatedVoucher.cumulative_net`), metered at the achieved
    /// authenticity rate. `None`/omitted until any gated amount has accrued. No real value moves;
    /// this is the accrual the crypto rail would settle against.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gated_net: Option<u64>,
    /// Device attestation (ATTESTED_ENGINE_TIER_PLAN_v1 Phase 0) of this provider, per device (so the
    /// same on every model row for a peer): `"self_signed"` when its latest challenge verified. A
    /// device badge, **not** an authenticity tier — it proves a live key and a *claimed* device
    /// profile, not which model ran. `None` when attestation is off, never tried, or failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_trust: Option<String>,
    /// How many times this provider's verified attestation key has changed (a restart rotates the
    /// per-process key on unsigned builds). Omitted when zero.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_key_rotations: Option<u32>,
    /// Latest prompt-scoring (log-prob) verdict for this `(peer, model)` (Track A2-Logprob), e.g.
    /// `"pass 0.97x"` / `"fail 1.62x"` — the aggregate against the reference set's cut-off. `None`
    /// when checks are off or no round has completed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprob_check: Option<String>,
}

/// One counterparty's give/take credit standing (keyed by **libp2p** peer id — the dial
/// target). `rate_cap` is set only on the provider side (the serve-rate throttle we apply
/// to that consumer); on the consumer side it's `None`.
#[derive(Debug, Clone, Serialize)]
pub struct CreditEntry {
    pub libp2p_peer_id: String,
    /// Give/take balance decayed to now (`credit::STARTER_GRANT` baseline). See `credit.rs`.
    pub balance: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate_cap: Option<f64>,
}

/// The node's local view of the give-to-get economy (M2.2 reputation + M2.3 credit). This is
/// **relational, not a wallet**: reputation is what *this* node has earned-assigned to the
/// providers it used; credit is the pairwise give/take standing per counterparty. Published
/// by the running role into [`EconomyStats`] and read by the status server.
#[derive(Debug, Default, Clone, Serialize)]
pub struct EconomyView {
    /// "consumer" (gateway earned-rep + give-side credit) or "provider" (take-side credit).
    pub role: String,
    pub reputation: Vec<RepEntry>,
    pub credit: Vec<CreditEntry>,
    /// Mean earned reputation across known counterparties, or `None` if none yet.
    pub avg_reputation: Option<f64>,
    /// Sum of credit balances (a rough standing number; not money).
    pub total_credit: f64,
}

impl EconomyView {
    /// Assemble a view from the raw per-peer lists, computing the summary aggregates.
    pub fn new(role: &str, reputation: Vec<RepEntry>, credit: Vec<CreditEntry>) -> Self {
        let avg_reputation = if reputation.is_empty() {
            None
        } else {
            Some((reputation.iter().map(|r| r.score).sum::<f64>() / reputation.len() as f64 * 10.0).round() / 10.0)
        };
        let total_credit = (credit.iter().map(|c| c.balance).sum::<f64>() * 10.0).round() / 10.0;
        Self { role: role.to_string(), reputation, credit, avg_reputation, total_credit }
    }
}

/// Shared, publish-once-poll-many economy handle: the running role publishes a fresh
/// [`EconomyView`] on a short interval; the status server reads the latest under `/status`.
/// A small mutex around a cheap clone — touched a few times a second at most.
#[derive(Debug, Default)]
pub struct EconomyStats {
    inner: Mutex<EconomyView>,
}

impl EconomyStats {
    pub fn publish(&self, view: EconomyView) {
        if let Ok(mut g) = self.inner.lock() {
            *g = view;
        }
    }
    fn snapshot(&self) -> EconomyView {
        self.inner.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

/// Set to `1` to allow the control actions on a non-loopback `--status-bind`. Off by default: the
/// bearer token travels in clear over plain HTTP there, and the reads (which keep working, with a
/// warning, as before) are the least a remote dashboard needs (adversarial review 29 Nov).
pub const REMOTE_CONTROL_ENV: &str = "OPENHYDRA_STATUS_REMOTE_CONTROL";

/// Everything the status server needs, bundled for the serving thread.
pub struct StatusServer {
    pub role: &'static str,
    pub agent_version: &'static str,
    pub libp2p_peer_id: String,
    pub openhydra_peer_id: String,
    pub net: StatusClient,
    pub stats: Arc<TransferStats>,
    /// Live give-to-get economy view, published by the running role (empty until the role
    /// has interacted with a counterparty).
    pub economy: Arc<EconomyStats>,
    /// Process start (unix ms) — the status server derives `uptime_secs` from it.
    pub started_at_ms: u64,
    /// Required bearer token, if any (`OPENHYDRA_STATUS_TOKEN`).
    pub token: Option<String>,
    /// The two control actions (`POST /control/announce`, `POST /control/refresh`), if this role
    /// offers them. They need the bearer token, whatever `token` is for reads: a page in a browser
    /// can't send one, so it can't trigger them.
    pub control: Option<openhydra_network::handle::ControlClient>,
}

impl StatusServer {
    /// Bind `addr` and serve forever on a background thread. Returns the actual bound
    /// address (useful with port 0).
    pub fn spawn(self, addr: &str) -> Result<std::net::SocketAddr, String> {
        let listener = TcpListener::bind(addr).map_err(|e| format!("status bind {addr}: {e}"))?;
        let local = listener.local_addr().map_err(|e| e.to_string())?;
        let remote_control = std::env::var(REMOTE_CONTROL_ENV).is_ok_and(|v| v == "1");
        let control_refused = !local.ip().is_loopback() && !remote_control;
        if !local.ip().is_loopback() {
            // Say everything a non-loopback bind exposes, not just the reads (adversarial review
            // 29 Nov): the bearer token travels in clear over plain HTTP, so anyone on the path can
            // read it and then use whatever it unlocks.
            eprintln!(
                "openhydra-agent: WARNING — status endpoint bound to non-loopback {local}: anyone who \
                 can reach it can read peer/DHT/transfer state (unless OPENHYDRA_STATUS_TOKEN is set), \
                 and the token travels in clear over plain HTTP. {}",
                if control_refused {
                    format!("Its control actions (announce, refresh) are off on this bind; set {REMOTE_CONTROL_ENV}=1 to allow them.")
                } else {
                    format!("{REMOTE_CONTROL_ENV}=1: its control actions (announce, refresh) are on for anyone holding the token.")
                },
            );
        }
        self.serve(listener, control_refused);
        Ok(local)
    }

    /// Serve `listener` forever on a background thread; `control_refused` turns the control actions
    /// off (a non-loopback bind without the opt-in).
    fn serve(self, listener: TcpListener, control_refused: bool) {
        let server = Arc::new(self);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { continue };
                let server = Arc::clone(&server);
                // Tiny one-shot responses; a thread per connection is plenty here.
                std::thread::spawn(move || {
                    let _ = server.handle(stream, control_refused);
                });
            }
        });
    }

    fn handle(&self, mut stream: TcpStream, control_refused: bool) -> std::io::Result<()> {
        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut request_line = String::new();
        reader.read_line(&mut request_line)?;
        let mut parts = request_line.split_whitespace();
        let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or("/"));

        // Drain headers, capturing only Authorization and Host.
        let mut authorized = self.token.is_none();
        let mut host: Option<String> = None;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 || line.trim().is_empty() {
                break;
            }
            if let Some(h) = strip_ci_prefix(line.trim_end(), "host:") {
                host = Some(h.trim().to_string());
            }
            if let Some(expected) = &self.token {
                // The header name and the "Bearer" scheme are case-insensitive, but the token
                // value is NOT — downcasing it (as before) silently weakened mixed-case secrets.
                // Compare the raw token in constant time so a match can't be recovered by timing
                // the response prefix-by-prefix.
                let line_t = line.trim_end();
                if let Some(rest) = strip_ci_prefix(line_t, "authorization:") {
                    if let Some(tok) = strip_ci_prefix(rest.trim_start(), "bearer ") {
                        if constant_time_eq(tok.trim().as_bytes(), expected.as_bytes()) {
                            authorized = true;
                        }
                    }
                }
            }
        }

        let control_path = path.starts_with("/control/");
        if method != "GET" && !(method == "POST" && control_path) {
            return respond(&mut stream, 405, r#"{"error":"GET only"}"#);
        }
        // Bound to loopback: answer only requests addressed to loopback (DNS rebinding, as on the
        // gateway). A request with no Host (HTTP/1.0) can't come from a browser page.
        if let (Ok(local), Some(h)) = (stream.local_addr(), host.as_deref()) {
            if local.ip().is_loopback() && !crate::gateway::is_loopback_host(h, local.port()) {
                return respond(&mut stream, 403, r#"{"error":"loopback host names only"}"#);
            }
        }
        // An empty token counts as none: control must never be one empty bearer away. Checked before
        // the bearer, so an agent started with OPENHYDRA_STATUS_TOKEN empty says why control is
        // refused instead of a 401 no bearer could ever pass.
        if control_path && method == "POST" && self.token.as_deref().is_none_or(str::is_empty) {
            return respond(&mut stream, 403, r#"{"error":"control needs OPENHYDRA_STATUS_TOKEN set on the agent"}"#);
        }
        if !authorized {
            return respond(&mut stream, 401, r#"{"error":"missing/invalid bearer token"}"#);
        }

        // Phase 2b: the control actions, POST and bearer token only.
        if control_path {
            if method != "POST" {
                return respond(&mut stream, 405, r#"{"error":"POST only"}"#);
            }
            // On a non-loopback bind the token crosses the network in clear, so a control action
            // there needs the operator's explicit opt-in (adversarial review 29 Nov).
            if control_refused {
                return respond(
                    &mut stream,
                    403,
                    &json(&ErrBody {
                        error: format!("control actions are off on a non-loopback --status-bind; start the agent with {REMOTE_CONTROL_ENV}=1 to allow them"),
                    }),
                );
            }
            let Some(control) = &self.control else {
                return respond(&mut stream, 404, r#"{"error":"no control actions on this role"}"#);
            };
            return match path.split('?').next().unwrap_or(path) {
                // Announcing is the provider's job. On a gateway the generation bump this makes
                // only clears a discovery cache, so a 200 "queued" there would claim an announce
                // that never happens (adversarial review 29 Nov).
                "/control/announce" if self.role != "provider" => respond(
                    &mut stream,
                    404,
                    &json(&ErrBody { error: format!("announce is a provider action; this agent is a {}", self.role) }),
                ),
                // Taken by the provider's serve loop through the shared stats, not by bumping the
                // network generation (see `AnnounceRequests`); refused within
                // MANUAL_ANNOUNCE_MIN_INTERVAL of the last announce.
                "/control/announce" => match self.stats.announce_requests.request(std::time::Instant::now()) {
                    AnnounceAnswer::Queued => respond(&mut stream, 200, r#"{"ok":true,"announce":"queued"}"#),
                    AnnounceAnswer::Recent { seconds_ago, retry_in } => respond(
                        &mut stream,
                        200,
                        &format!(r#"{{"ok":true,"announce":"recent","seconds_ago":{seconds_ago},"retry_in":{retry_in}}}"#),
                    ),
                },
                "/control/refresh" => match control.refresh_models() {
                    Ok(n) => respond(&mut stream, 200, &format!(r#"{{"ok":true,"models":{n}}}"#)),
                    Err(e) => respond(&mut stream, 502, &json(&ErrBody { error: e })),
                },
                _ => respond(&mut stream, 404, r#"{"error":"unknown path"}"#),
            };
        }

        // Route: /healthz is tokenless-cheap; everything else serializes a view.
        let path = path.split('?').next().unwrap_or(path);
        let body = match path {
            "/healthz" => r#"{"ok":true}"#.to_string(),
            "/status" | "/status/" => match self.net.status() {
                Ok(net) => json(&FullStatus {
                    role: self.role,
                    agent_version: self.agent_version,
                    libp2p_peer_id: &self.libp2p_peer_id,
                    openhydra_peer_id: &self.openhydra_peer_id,
                    uptime_secs: uptime_secs(self.started_at_ms),
                    network: net,
                    transfers: self.stats.snapshot(),
                    economy: self.economy.snapshot(),
                    swarms: crate::swarm_sync::reconnect_state(),
                }),
                Err(e) => return respond(&mut stream, 500, &json(&ErrBody { error: e })),
            },
            "/status/economy" => json(&self.economy.snapshot()),
            "/status/peers" => match self.net.status() {
                Ok(net) => json(&net.peers),
                Err(e) => return respond(&mut stream, 500, &json(&ErrBody { error: e })),
            },
            "/status/dht" => match self.net.status() {
                Ok(mut net) => {
                    // The DHT view is the snapshot minus the (possibly large) peer/provider
                    // tables — trim so a dashboard polling /status/dht stays light.
                    net.peers.clear();
                    net.known_providers.clear();
                    json(&net)
                }
                Err(e) => return respond(&mut stream, 500, &json(&ErrBody { error: e })),
            },
            "/status/swarm" => match self.net.status() {
                Ok(net) => json(&SwarmView {
                    known_models: net.known_models,
                    known_providers: net.known_providers,
                }),
                Err(e) => return respond(&mut stream, 500, &json(&ErrBody { error: e })),
            },
            "/status/transfers" => json(&self.stats.snapshot()),
            // Provider share view: policy mode + intended list + the real last-announced set. Empty
            // for the gateway role. The desktop polls this to render each model's true state.
            "/status/share" => json(&self.stats.share_snapshot()),
            _ => return respond(&mut stream, 404, r#"{"error":"unknown path"}"#),
        };
        respond(&mut stream, 200, &body)
    }
}

#[derive(Serialize)]
struct FullStatus<'a> {
    role: &'a str,
    agent_version: &'a str,
    libp2p_peer_id: &'a str,
    openhydra_peer_id: &'a str,
    /// Seconds since this agent process started.
    uptime_secs: u64,
    network: openhydra_network::types::StatusSnapshot,
    transfers: TransfersView,
    economy: EconomyView,
    /// Fix plan G: the private swarms read on demand now ("Reconnecting to your swarm…") and the
    /// last such read, for the app (never in an API response).
    swarms: crate::swarm_sync::ReconnectState,
}

/// Wall-clock seconds since `started_at_ms` (saturating; 0 if the clock went backwards).
fn uptime_secs(started_at_ms: u64) -> u64 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(started_at_ms);
    now.saturating_sub(started_at_ms) / 1000
}

#[derive(Serialize)]
struct SwarmView {
    known_models: Vec<String>,
    known_providers: Vec<openhydra_network::types::KnownProvider>,
}

#[derive(Serialize)]
struct ErrBody {
    error: String,
}

fn json<T: Serialize>(v: &T) -> String {
    serde_json::to_string(v).unwrap_or_else(|e| format!(r#"{{"error":"serialize: {e}"}}"#))
}

/// Case-insensitively strip an ASCII `prefix` (an HTTP header name or auth scheme), returning
/// the remainder with its original case preserved. `None` if `s` doesn't start with `prefix`.
fn strip_ci_prefix<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let n = prefix.len();
    if s.len() >= n && s.as_bytes()[..n].eq_ignore_ascii_case(prefix.as_bytes()) {
        Some(&s[n..]) // `n` is a char boundary: the matched bytes are all ASCII
    } else {
        None
    }
}

/// Constant-time byte equality. Length is allowed to leak (it's not the secret); the token
/// value is compared without an early-exit so a match can't be timed out byte-by-byte.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[cfg(test)]
mod auth_tests {
    use super::{constant_time_eq, strip_ci_prefix};

    #[test]
    fn ci_prefix_preserves_token_case() {
        assert_eq!(strip_ci_prefix("Authorization: Bearer AbC123", "authorization:"), Some(" Bearer AbC123"));
        assert_eq!(strip_ci_prefix("AUTHORIZATION:x", "authorization:"), Some("x"));
        assert_eq!(strip_ci_prefix("x-other: y", "authorization:"), None);
    }

    #[test]
    fn token_compare_is_case_sensitive() {
        assert!(constant_time_eq(b"AbC123", b"AbC123"));
        assert!(!constant_time_eq(b"abc123", b"AbC123")); // case matters now
        assert!(!constant_time_eq(b"AbC12", b"AbC123")); // length differs
    }
}

/// The standard reason phrase for each status this server sends. Every code has its own: the
/// catch-all used to label a 403 or a 502 "Internal Server Error" (adversarial review 29 Nov).
fn reason_phrase(code: u16) -> &'static str {
    match code {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        // The reason phrase is advisory (RFC 9112 §4); an unlisted code gets a neutral one rather
        // than a wrong one.
        _ => "Unknown",
    }
}

fn respond(stream: &mut TcpStream, code: u16, body: &str) -> std::io::Result<()> {
    let reason = reason_phrase(code);
    write!(
        stream,
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len(),
    )?;
    stream.flush()
}

/// Read a full response from a status-server TCP stream (test helper shape, but usable
/// by any std-only caller).
#[cfg(test)]
fn read_response(stream: &mut TcpStream) -> String {
    use std::io::Read;
    let mut buf = String::new();
    let _ = stream.read_to_string(&mut buf);
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_stats_aggregate_per_model() {
        let stats = TransferStats::default();
        stats.record_serve("llama3.2:1b", 10, 90.0, true);
        stats.record_serve("llama3.2:1b", 20, 110.0, true);
        stats.record_serve("tinyllama", 5, 0.0, false); // engine reported no TPS + an error
        let view = stats.snapshot();
        assert_eq!(view.requests_served, 3);
        assert_eq!(view.tokens_served, 35);
        assert_eq!(view.serve_errors, 1);
        let llama = &view.per_model["llama3.2:1b"];
        assert_eq!(llama.requests, 2);
        assert_eq!(llama.tokens, 30);
        assert_eq!(llama.avg_native_tps, 100.0);
        assert_eq!(view.per_model["tinyllama"].avg_native_tps, 0.0);
    }

    /// Fix plan J (J6): private swarms' use is metered by quota class (empty: `default`), bounded,
    /// and shown in the transfers view.
    #[test]
    fn swarm_use_is_metered_by_quota_class_and_bounded() {
        let s = TransferStats::default();
        s.record_swarm_usage("swarmA", "gold", 10);
        s.record_swarm_usage("swarmA", "gold", 5);
        s.record_swarm_usage("swarmA", "", 7);
        s.record_swarm_usage("swarmB", &"x".repeat(500), 1);
        let rows = s.swarm_usage_rows();
        assert_eq!(rows.len(), 3);
        assert_eq!((rows[0].quota_class.as_str(), rows[0].requests, rows[0].tokens), ("default", 1, 7));
        assert_eq!((rows[1].quota_class.as_str(), rows[1].requests, rows[1].tokens), ("gold", 2, 15));
        assert_eq!(rows[2].quota_class.len(), MAX_QUOTA_CLASS_CHARS, "a long class is cut");
        assert_eq!(s.snapshot().swarm_usage, rows, "in the transfers view");
        // Bounded: past the cap, new classes fold into "other"; known rows still count.
        for i in 0..MAX_SWARM_USAGE_ROWS {
            s.record_swarm_usage("swarmC", &format!("c{i}"), 1);
        }
        assert!(s.swarm_usage_rows().len() <= MAX_SWARM_USAGE_ROWS + 1);
        assert!(s.swarm_usage_rows().iter().any(|r| r.swarm == "swarmC" && r.quota_class == "other"));
        s.record_swarm_usage("swarmA", "gold", 1);
        assert_eq!(s.swarm_usage_rows().iter().find(|r| r.swarm == "swarmA" && r.quota_class == "gold").unwrap().tokens, 16);
    }

    #[test]
    fn records_consumption_and_bounded_ledger_ring() {
        let s = TransferStats::default();
        s.record_consume("qwen2.5:7b", 100);
        s.record_consume("qwen2.5:7b", 50);
        s.record_ledger(1000, "used", "qwen2.5:7b", "12D3KooWpeer", 100, Some(7));
        s.record_ledger(2000, "served", "tinyllama", "12D3KooWother", 40, None);
        let v = s.snapshot();
        assert_eq!(v.tokens_consumed, 150);
        assert_eq!(v.requests_consumed, 2);
        assert_eq!(v.consumed_per_model["qwen2.5:7b"].tokens, 150);
        assert_eq!(v.consumed_per_model["qwen2.5:7b"].requests, 2);
        // Newest-first ordering.
        assert_eq!(v.recent.len(), 2);
        assert_eq!(v.recent[0].kind, "served");
        assert_eq!(v.recent[1].kind, "used");
        // The ring is bounded at LEDGER_RING_CAP.
        for i in 0..(LEDGER_RING_CAP + 25) {
            s.record_ledger(i as u64, "used", "m", "p", 1, None);
        }
        assert_eq!(s.snapshot().recent.len(), LEDGER_RING_CAP);
    }

    #[test]
    fn rehydrate_ledger_restores_ring_newest_first_and_totals() {
        use openhydra_protocol::store::LedgerEntry;
        let s = TransferStats::default();
        // Store returns rows NEWEST-FIRST; rehydrate must preserve that in the ring and set the
        // lifetime totals — the whole point of surviving a restart.
        let rows = vec![
            LedgerEntry { ts_ms: 30, kind: "served".into(), model: "m2".into(), counterparty: "peerC".into(), tokens: 7, credits: None },
            LedgerEntry { ts_ms: 20, kind: "served".into(), model: "m2".into(), counterparty: "peerB".into(), tokens: 30, credits: None },
            LedgerEntry { ts_ms: 10, kind: "used".into(), model: "m1".into(), counterparty: "peerA".into(), tokens: 5, credits: None },
        ];
        s.rehydrate_ledger(&rows, 37, 5, 2);
        let v = s.snapshot();
        assert_eq!(v.recent.len(), 3);
        assert_eq!(v.recent[0].counterparty, "peerC"); // newest first
        assert_eq!(v.recent[2].counterparty, "peerA"); // oldest last
        assert_eq!(v.tokens_served, 37);
        assert_eq!(v.tokens_consumed, 5);
        assert_eq!(v.receipts_ledgered, 2);
        // A subsequent live row still lands at the front (newest), atop the rehydrated history.
        s.record_ledger(40, "served", "m3", "peerD", 3, None);
        assert_eq!(s.snapshot().recent[0].counterparty, "peerD");
    }

    #[test]
    fn share_view_publishes_and_snapshots() {
        use crate::share_policy::{ShareMode, ShareStatusView};
        let s = TransferStats::default();
        // Default (never published) reads honestly as "nothing shared".
        let empty = s.share_snapshot();
        assert_eq!(empty.share_mode, ShareMode::List);
        assert!(empty.shared_models.is_empty() && empty.announced_models.is_empty());
        // After the provider announces, the real advertised set is visible.
        s.publish_share(ShareStatusView {
            share_mode: ShareMode::List,
            shared_models: vec!["qwen3-coder:30b-a3b-q8_0".into(), "qwen3.8:27b-q8_0".into()],
            announced_models: vec!["qwen3-coder:30b-a3b-q8_0".into()],
            ..Default::default()
        });
        let v = s.share_snapshot();
        assert_eq!(v.shared_models.len(), 2);
        assert_eq!(v.announced_models, vec!["qwen3-coder:30b-a3b-q8_0"]);
    }

    /// Full loop: live loopback swarm node → StatusClient → HTTP server → parsed JSON,
    /// including the bearer-token gate.
    #[test]
    fn serves_status_over_http_with_token_gate() {
        let dir = tempfile::tempdir().unwrap();
        // A test node stays off the developer's LAN (mDNS dials what it finds).
        openhydra_network::node::disable_mdns();
        let config = openhydra_network::node::NodeConfig {
            identity_path: dir.path().join("id.key"),
            listen_addrs: vec![
                "/ip4/127.0.0.1/tcp/0".into(),
                "/ip4/127.0.0.1/udp/0/quic-v1".into(),
            ],
            bootstrap_peers: vec![],
            enable_peer_relay: false,
            enable_connection_reversal: false,
            pcp_gateway: None,
            public_relays: openhydra_network::relay::PublicRelays::Off,
            reserve_relays: openhydra_network::relay::ReservePolicy::AllRelays,
            consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
            provides: false,
        };
        let net = openhydra_network::handle::NetworkHandle::start(config).unwrap();
        let stats = Arc::new(TransferStats::default());
        stats.record_serve("m1", 7, 50.0, true);
        stats.publish_share(crate::share_policy::ShareStatusView {
            share_mode: crate::share_policy::ShareMode::List,
            shared_models: vec!["m1".into(), "m2".into()],
            announced_models: vec!["m1".into()],
            ..Default::default()
        });
        let addr = StatusServer {
            role: "provider",
            agent_version: "test",
            libp2p_peer_id: net.libp2p_peer_id().to_string(),
            openhydra_peer_id: net.openhydra_peer_id().to_string(),
            net: net.status_client(),
            stats: Arc::clone(&stats),
            economy: Arc::new(EconomyStats::default()),
            started_at_ms: 0,
            token: Some("s3cret".into()),
            control: Some(net.control_client()),
        }
        .spawn("127.0.0.1:0")
        .unwrap();

        let get_from = |host: &str, path: &str, auth: Option<&str>| -> String {
            let mut s = TcpStream::connect(addr).unwrap();
            let auth_line = auth.map(|t| format!("Authorization: Bearer {t}\r\n")).unwrap_or_default();
            write!(s, "GET {path} HTTP/1.1\r\nHost: {host}\r\n{auth_line}\r\n").unwrap();
            read_response(&mut s)
        };
        let local_host = format!("127.0.0.1:{}", addr.port());
        let get = |path: &str, auth: Option<&str>| get_from(&local_host, path, auth);
        // A page that rebound its own host name to 127.0.0.1 is refused, even with the token.
        assert!(get_from(&format!("evil.example:{}", addr.port()), "/status", Some("s3cret")).starts_with("HTTP/1.1 403"));
        assert!(get_from(&format!("localhost:{}", addr.port()), "/healthz", Some("s3cret")).starts_with("HTTP/1.1 200"));

        // No token → 401; wrong path → 404; happy path → parsed JSON with our data.
        assert!(get("/status", None).starts_with("HTTP/1.1 401"));
        assert!(get("/nope", Some("s3cret")).starts_with("HTTP/1.1 404"));
        let ok = get("/status", Some("s3cret"));
        assert!(ok.starts_with("HTTP/1.1 200"), "got: {}", &ok[..40.min(ok.len())]);
        let body = ok.split("\r\n\r\n").nth(1).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(parsed["role"], "provider");
        assert_eq!(parsed["transfers"]["tokens_served"], 7);
        assert!(parsed["network"]["listen_addrs"].as_array().unwrap().len() > 0);
        // Sub-view: /status/transfers returns just the counters.
        let t = get("/status/transfers", Some("s3cret"));
        let tbody: serde_json::Value =
            serde_json::from_str(t.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(tbody["per_model"]["m1"]["tokens"], 7);
        // Sub-view: /status/share returns the provider's real share view (mode + intended list +
        // the actually-announced set) — the source of truth the desktop renders from.
        let sh = get("/status/share", Some("s3cret"));
        let sbody: serde_json::Value =
            serde_json::from_str(sh.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(sbody["share_mode"], "list");
        assert_eq!(sbody["shared_models"], serde_json::json!(["m1", "m2"]));
        assert_eq!(sbody["announced_models"], serde_json::json!(["m1"]));

        // Phase 2b controls: POST with the token only; reads stay GET only.
        let send = |method: &str, path: &str, auth: Option<&str>| -> String {
            let mut s = TcpStream::connect(addr).unwrap();
            let auth_line = auth.map(|t| format!("Authorization: Bearer {t}\r\n")).unwrap_or_default();
            write!(s, "{method} {path} HTTP/1.1\r\nHost: {local_host}\r\nContent-Length: 0\r\n{auth_line}\r\n").unwrap();
            read_response(&mut s)
        };
        let before = net.network_generation();
        assert!(send("POST", "/control/announce", None).starts_with("HTTP/1.1 401"), "no token");
        assert!(send("GET", "/control/announce", Some("s3cret")).starts_with("HTTP/1.1 405"), "GET doesn't act");
        assert!(send("POST", "/status", Some("s3cret")).starts_with("HTTP/1.1 405"), "reads stay GET");
        assert!(send("POST", "/control/nope", Some("s3cret")).starts_with("HTTP/1.1 404"));
        let r = send("POST", "/control/announce", Some("s3cret"));
        assert!(r.starts_with("HTTP/1.1 200") && r.contains(r#""announce":"queued""#), "got: {r}");
        assert_eq!(stats.announce_requests.requested(), 1, "the provider's serve loop takes this");
        // A request, not a network change: the network generation stays (adversarial review 29 Nov).
        assert_eq!(net.network_generation(), before, "no network bump for a request");
        // Within MANUAL_ANNOUNCE_MIN_INTERVAL of the provider's last announce: not taken.
        stats.announce_requests.announced(std::time::Instant::now() - std::time::Duration::from_secs(4));
        let r = send("POST", "/control/announce", Some("s3cret"));
        assert!(r.starts_with("HTTP/1.1 200"), "got: {r}");
        assert!(r.contains(r#""announce":"recent","seconds_ago":4,"retry_in":11"#), "got: {r}");
        assert_eq!(stats.announce_requests.requested(), 1, "a recent announce answers for this one");
        // No bootstrap in this test: the list can't be read, and says so.
        assert!(send("POST", "/control/refresh", Some("s3cret")).starts_with("HTTP/1.1 502 Bad Gateway\r\n"));
        // Each status carries its own reason phrase (a 403 was sent as "Internal Server Error").
        assert!(get_from(&format!("evil.example:{}", addr.port()), "/status", Some("s3cret")).starts_with("HTTP/1.1 403 Forbidden\r\n"));

        // Another server on the same node, built with the given role / token / control switch.
        let server = |role: &'static str, token: Option<&str>| StatusServer {
            role,
            agent_version: "test",
            libp2p_peer_id: net.libp2p_peer_id().to_string(),
            openhydra_peer_id: net.openhydra_peer_id().to_string(),
            net: net.status_client(),
            stats: Arc::clone(&stats),
            economy: Arc::new(EconomyStats::default()),
            started_at_ms: 0,
            token: token.map(str::to_string),
            control: Some(net.control_client()),
        };
        let post_to = |addr: std::net::SocketAddr, method: &str, path: &str, auth: Option<&str>| -> String {
            let mut s = TcpStream::connect(addr).unwrap();
            let auth_line = auth.map(|t| format!("Authorization: Bearer {t}\r\n")).unwrap_or_default();
            write!(s, "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Length: 0\r\n{auth_line}\r\n", addr.port()).unwrap();
            read_response(&mut s)
        };

        // A gateway doesn't announce: 404, and the generation (its discovery cache's clock) stays.
        let gw = server("gateway", Some("s3cret")).spawn("127.0.0.1:0").unwrap();
        let before = net.network_generation();
        let r = post_to(gw, "POST", "/control/announce", Some("s3cret"));
        assert!(r.starts_with("HTTP/1.1 404 Not Found\r\n"), "got: {r}");
        assert!(r.contains("provider action"), "got: {r}");
        assert_eq!(net.network_generation(), before, "no announce, no bump");
        // Its refresh is still its own action (502 here only for want of a bootstrap).
        assert!(post_to(gw, "POST", "/control/refresh", Some("s3cret")).starts_with("HTTP/1.1 502"));

        // No token on the agent (the main reason control answers 403): reads are open, control is
        // not, even with no bearer to check.
        let requested = stats.announce_requests.requested();
        let open = server("provider", None).spawn("127.0.0.1:0").unwrap();
        assert!(post_to(open, "GET", "/status/transfers", None).starts_with("HTTP/1.1 200"), "reads stay open");
        let r = post_to(open, "POST", "/control/announce", None);
        assert!(r.starts_with("HTTP/1.1 403 Forbidden\r\n"), "got: {r}");
        assert!(r.contains("control needs OPENHYDRA_STATUS_TOKEN"), "got: {r}");
        let r = post_to(open, "POST", "/control/announce", Some("anything"));
        assert!(r.starts_with("HTTP/1.1 403 Forbidden\r\n"), "got: {r}");
        assert_eq!(stats.announce_requests.requested(), requested, "no token on the agent, no announce");
        assert_eq!(net.network_generation(), before, "no token on the agent, no bump");

        // An empty token is no token for control: the same 403, not a 401 no bearer could pass.
        let empty = server("provider", Some("")).spawn("127.0.0.1:0").unwrap();
        for auth in [None, Some("")] {
            let r = post_to(empty, "POST", "/control/announce", auth);
            assert!(r.starts_with("HTTP/1.1 403 Forbidden\r\n"), "{auth:?}, got: {r}");
            assert!(r.contains("control needs OPENHYDRA_STATUS_TOKEN"), "got: {r}");
        }
        assert_eq!(stats.announce_requests.requested(), requested, "an empty token can't announce");
        assert_eq!(net.network_generation(), before, "an empty token can't announce");

        // Control refused (as on a non-loopback bind without the opt-in): reads still answer.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let refused = listener.local_addr().unwrap();
        server("provider", Some("s3cret")).serve(listener, true);
        let r = post_to(refused, "POST", "/control/announce", Some("s3cret"));
        assert!(r.starts_with("HTTP/1.1 403 Forbidden\r\n"), "got: {r}");
        assert!(r.contains(REMOTE_CONTROL_ENV), "names the opt-in: {r}");
        assert_eq!(net.network_generation(), before, "refused, no bump");
        assert!(post_to(refused, "GET", "/healthz", Some("s3cret")).starts_with("HTTP/1.1 200 OK\r\n"));
    }

    /// Adversarial review 29 Nov: "Announce now" is refused within MANUAL_ANNOUNCE_MIN_INTERVAL of
    /// the provider's last announce, and taken again after it.
    #[test]
    fn announce_requests_are_rate_limited_by_the_last_announce() {
        let r = AnnounceRequests::default();
        let t0 = std::time::Instant::now();
        let s = std::time::Duration::from_secs;
        // Never announced yet (the first announce is still running): taken.
        assert_eq!(r.request(t0), AnnounceAnswer::Queued);
        assert_eq!(r.requested(), 1);
        r.announced(t0);
        assert_eq!(r.request(t0), AnnounceAnswer::Recent { seconds_ago: 0, retry_in: 15 });
        assert_eq!(r.request(t0 + s(10)), AnnounceAnswer::Recent { seconds_ago: 10, retry_in: 5 });
        assert_eq!(r.request(t0 + std::time::Duration::from_millis(14_500)), AnnounceAnswer::Recent { seconds_ago: 14, retry_in: 1 });
        assert_eq!(r.requested(), 1, "refused requests are not owed");
        assert_eq!(r.request(t0 + MANUAL_ANNOUNCE_MIN_INTERVAL), AnnounceAnswer::Queued);
        assert_eq!(r.requested(), 2);
    }

    #[test]
    fn every_status_has_its_own_reason_phrase() {
        assert_eq!(reason_phrase(200), "OK");
        assert_eq!(reason_phrase(401), "Unauthorized");
        assert_eq!(reason_phrase(403), "Forbidden");
        assert_eq!(reason_phrase(404), "Not Found");
        assert_eq!(reason_phrase(405), "Method Not Allowed");
        assert_eq!(reason_phrase(500), "Internal Server Error");
        assert_eq!(reason_phrase(502), "Bad Gateway");
        assert_ne!(reason_phrase(418), "Internal Server Error", "no wrong catch-all");
    }
}
