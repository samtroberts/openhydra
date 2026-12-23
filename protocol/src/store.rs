// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Persistent ledger over `redb` (protocol.md §6) — M2.3 scaffold.
//!
//! A crash-safe, pure-Rust embedded database backing three tables:
//!
//! - **`RECEIPTS`** — co-signed receipts, keyed by their 16-byte nonce (unique per
//!   receipt). The value is an opaque serialized blob; the on-disk receipt encoding is
//!   defined by [`crate::receipts`] and folded in when the ledger goes live.
//! - **`PEER_REPUTATION`** — a durable snapshot of each peer's reputation, keyed by
//!   `peer_id`. The live in-memory [`crate::verify::ReputationTracker`] is rehydrated
//!   from / checkpointed to this table so a restart doesn't reset trust.
//! - **`NONCES`** — the replay-protection set: every spent receipt nonce, so a
//!   restarted node still rejects a re-submitted receipt.
//!
//! This is the *schema + persistence* scaffold only: it initializes the tables, does
//! typed put/get, and survives a reopen. It is **not** wired into the Python runtime or
//! the live node state yet — the value encodings, gossip replication, and the
//! materialized-view rebuild from signed receipts land on top in the rest of M2.3.

use std::collections::HashMap;
use std::path::Path;

use redb::{Database, ReadableTable, ReadableTableMetadata, TableDefinition};

use crate::credit::CreditAccount;
use crate::receipts::{CoSignedReceipt, NonceTracker};
use crate::verify::ReputationTracker;

/// Receipts, keyed by 16-byte nonce → opaque serialized receipt blob.
const RECEIPTS: TableDefinition<&[u8], &[u8]> = TableDefinition::new("receipts");
/// Durable per-peer reputation snapshot, keyed by `peer_id` → opaque blob.
const PEER_REPUTATION: TableDefinition<&str, &[u8]> = TableDefinition::new("peer_reputation");
/// Durable per-peer give/take credit snapshot (M2.3), keyed by `peer_id` → opaque blob.
const PEER_CREDIT: TableDefinition<&str, &[u8]> = TableDefinition::new("peer_credit");
/// Durable per-`(peer, model)` audit-history snapshot (credit-tiering Phase 4), keyed by the
/// composite `crate::verify::reputation_key(peer, model)` → an [`AuditStats`] blob. Drives the
/// `max_awardable_tier` gate; rehydrated so a restart resumes at the same awarded tier.
const PEER_AUDIT_STATS: TableDefinition<&str, &[u8]> = TableDefinition::new("peer_audit_stats");

/// Teacher-forced log-prob checks (Track A2-Logprob) per composite `(peer, model)` key → an opaque
/// agent blob (latest verdict + the texts already sent to that provider + the round in progress).
/// Persisted so a restart never re-sends a text the provider has seen.
const PEER_LOGPROB: TableDefinition<&str, &[u8]> = TableDefinition::new("peer_logprob");

/// Off-chain crypto-rail **gated voucher** (`crate::payout::GatedVoucher`) per composite
/// `(peer, model)` key — the monotonic cumulative authenticity-gated amount (net + fee) a provider
/// could later claim on-chain. No real value; the running accrual only.
const PEER_GATED_ACCRUAL: TableDefinition<&str, &[u8]> =
    TableDefinition::new("peer_gated_accrual");

/// Provider-side last co-signed cumulative amount per `(consumer, model)` (review F2) — the
/// monotonic high-water mark the provider validates a new receipt's `cumulative_amount` against
/// before counter-signing. Value = a `u64` (USDC micro-units) little-endian.
const PROVIDER_SETTLED: TableDefinition<&str, &[u8]> = TableDefinition::new("provider_settled");
/// Provider-side: the co-signed receipt that set each `(consumer, model)`'s high-water in
/// [`PROVIDER_SETTLED`] (same key) → its [`CoSignedReceipt::to_bytes`]. Sent back to a consumer
/// whose cumulative is behind it, so the pair can catch up after a lost reply or a lost voucher.
const PROVIDER_SETTLED_RECEIPT: TableDefinition<&str, &[u8]> =
    TableDefinition::new("provider_settled_receipt");
/// Provider-side: the latest verified on-chain claim per `(consumer, model)` (same key), when it
/// settles on a chain — an opaque blob the agent encodes (the claim's amount, expiry, signer and
/// signature). Kept independently of the latest receipt: a later receipt without a claim never
/// removes a claim that can still be settled.
const PROVIDER_SETTLED_CLAIM: TableDefinition<&str, &[u8]> = TableDefinition::new("provider_settled_claim");
/// Consumer-side: the highest cumulative it has **signed** per voucher key (`u64` LE), whether or not
/// the provider co-signed it. Anything signed can be claimed, so the next receipt builds on this: a
/// lost co-sign reply (or a refused receipt the provider kept) never leaves the provider short.
const CONSUMER_SIGNED: TableDefinition<&str, &[u8]> = TableDefinition::new("consumer_signed");
/// Spent receipt nonces (replay protection). Presence is the only signal → unit value.
const NONCES: TableDefinition<&[u8], ()> = TableDefinition::new("nonces");
/// Durable ledger rows for the desktop Ledger view, keyed by a monotonic sequence → a compact
/// [`LedgerEntry`] blob. Distinct from [`RECEIPTS`]: it records BOTH the provider's `served` side
/// and the consumer's `used` side (the latter are not receipts at all), so the view and its
/// lifetime totals survive a restart. Append-only + pruned to [`LEDGER_ROWS_CAP`].
const LEDGER_ROWS: TableDefinition<u64, &[u8]> = TableDefinition::new("ledger_rows");
/// Single-row counters for the ledger (next sequence). Keyed by a static tag.
const LEDGER_META: TableDefinition<&str, u64> = TableDefinition::new("ledger_meta");
/// Meta key holding the next `LEDGER_ROWS` sequence number.
const LEDGER_SEQ_KEY: &str = "seq";
/// Meta keys holding **monotonic lifetime aggregates** — incremented on every append and NEVER
/// pruned, so totals stay true even after old rows age out of `LEDGER_ROWS`. (Summing the rows
/// table would undercount once pruning kicks in, and since the counters are overwritten from these
/// on each restart, the displayed lifetime figures would shrink — so keep them here, not derived.)
const LEDGER_SERVED_TOKENS_KEY: &str = "served_tokens";
const LEDGER_USED_TOKENS_KEY: &str = "used_tokens";
const LEDGER_SERVED_COUNT_KEY: &str = "served_count";
/// Max durable ledger rows retained; the oldest are pruned past this. Bounds growth on a
/// long-lived node while comfortably covering the desktop's 250-row view + lifetime totals.
const LEDGER_ROWS_CAP: u64 = 5000;

/// One durable ledger transaction row for the desktop Ledger view. A compact, self-describing
/// blob — NOT a cryptographic receipt — capturing a `served` (provider) or `used` (consumer)
/// transfer so the Ledger view and lifetime token totals persist across restarts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerEntry {
    /// Unix-ms when recorded.
    pub ts_ms: u64,
    /// `"served"` (this node served a peer) or `"used"` (this node consumed from a peer).
    pub kind: String,
    /// Canonical model id transacted.
    pub model: String,
    /// Counterparty short peer id.
    pub counterparty: String,
    /// Tokens transferred.
    pub tokens: u64,
    /// Cost-weighted credits this row earned (`served`) or spent (`used`), as the status totals
    /// count them. `None` for rows written before it was recorded.
    pub credits: Option<u64>,
    /// A `paid` row's payment (an answer paid in USDC from a payment channel): its input tokens
    /// (`tokens` is the output, as on a `used` row) and the charge. `None` on every other row.
    pub paid: Option<LedgerPaid>,
}

/// What a `paid` ledger row records beyond a `used` one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerPaid {
    /// The input tokens charged for.
    pub input_tokens: u64,
    /// The charge, in micro-USDC.
    pub usdc_micros: u64,
    /// The chain the channel it was paid from is on (CAIP-2, e.g. Solana devnet's
    /// `solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1`). `None` on rows written before it was recorded.
    pub network: Option<String>,
}

impl LedgerEntry {
    /// Compact little-endian wire form: `ts_ms(8) ‖ tokens(8) ‖ kind_len(1) ‖ kind ‖
    /// model_len(2) ‖ model ‖ cp_len(2) ‖ counterparty [‖ credits(8) [‖ input_tokens(8) ‖
    /// usdc_micros(8) [‖ network_len(1) ‖ network]]]`. The trailing parts are optional: older rows
    /// lack them, and older builds stop reading before them (a row with a payment always carries its credits, 0, first). Strings
    /// are clamped to their length-prefix's max (a 255-byte kind / 64 KiB model or peer id is never
    /// reached in practice).
    pub fn to_bytes(&self) -> Vec<u8> {
        fn push_str(b: &mut Vec<u8>, s: &str, max: usize, len_bytes: usize) {
            let bytes = s.as_bytes();
            let n = bytes.len().min(max);
            match len_bytes {
                1 => b.push(n as u8),
                _ => b.extend_from_slice(&(n as u16).to_le_bytes()),
            }
            b.extend_from_slice(&bytes[..n]);
        }
        let mut b = Vec::with_capacity(24 + self.kind.len() + self.model.len() + self.counterparty.len());
        b.extend_from_slice(&self.ts_ms.to_le_bytes());
        b.extend_from_slice(&self.tokens.to_le_bytes());
        push_str(&mut b, &self.kind, u8::MAX as usize, 1);
        push_str(&mut b, &self.model, u16::MAX as usize, 2);
        push_str(&mut b, &self.counterparty, u16::MAX as usize, 2);
        if self.credits.is_some() || self.paid.is_some() {
            b.extend_from_slice(&self.credits.unwrap_or(0).to_le_bytes());
        }
        if let Some(p) = &self.paid {
            b.extend_from_slice(&p.input_tokens.to_le_bytes());
            b.extend_from_slice(&p.usdc_micros.to_le_bytes());
            if let Some(n) = &p.network {
                push_str(&mut b, n, u8::MAX as usize, 1);
            }
        }
        b
    }

    /// Parse [`to_bytes`]; `None` on any truncation/format error so one corrupt row is skipped
    /// rather than poisoning the whole view.
    pub fn from_bytes(data: &[u8]) -> Option<Self> {
        let mut p = 0usize;
        fn take<'a>(data: &'a [u8], p: &mut usize, n: usize) -> Option<&'a [u8]> {
            let s = data.get(*p..*p + n)?;
            *p += n;
            Some(s)
        }
        let ts_ms = u64::from_le_bytes(take(data, &mut p, 8)?.try_into().ok()?);
        let tokens = u64::from_le_bytes(take(data, &mut p, 8)?.try_into().ok()?);
        let kl = *take(data, &mut p, 1)?.first()? as usize;
        let kind = std::str::from_utf8(take(data, &mut p, kl)?).ok()?.to_string();
        let ml = u16::from_le_bytes(take(data, &mut p, 2)?.try_into().ok()?) as usize;
        let model = std::str::from_utf8(take(data, &mut p, ml)?).ok()?.to_string();
        let cl = u16::from_le_bytes(take(data, &mut p, 2)?.try_into().ok()?) as usize;
        let counterparty = std::str::from_utf8(take(data, &mut p, cl)?).ok()?.to_string();
        let credits = take(data, &mut p, 8).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes);
        let mut next = || take(data, &mut p, 8).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes);
        let paid = match (next(), next()) {
            (Some(input_tokens), Some(usdc_micros)) => {
                // The network, when the row has one (rows from before it was recorded end here).
                let network = take(data, &mut p, 1)
                    .and_then(|l| l.first().copied())
                    .and_then(|l| take(data, &mut p, l as usize))
                    .and_then(|n| std::str::from_utf8(n).ok())
                    .map(str::to_string);
                Some(LedgerPaid { input_tokens, usdc_micros, network })
            }
            _ => None,
        };
        Some(Self { ts_ms, kind, model, counterparty, tokens, credits, paid })
    }
}

/// An error from the persistent store. Wraps the underlying `redb` failure as a string
/// so callers (and the future FFI surface) get one error type without leaking redb's.
#[derive(Debug)]
pub struct StoreError(String);

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "store error: {}", self.0)
    }
}

impl std::error::Error for StoreError {}

impl StoreError {
    fn from<E: std::fmt::Display>(e: E) -> Self {
        StoreError(e.to_string())
    }
}

/// The persistent ledger handle. Cheap to clone-free share by reference; a single
/// `Store` owns one `redb::Database` (which internally permits concurrent read txns and
/// serializes write txns).
pub struct Store {
    db: Database,
}

impl Store {
    /// Open (or create) the ledger at `path`, ensuring all tables exist.
    ///
    /// `redb`'s `create` opens an existing file or creates a new one; we then open every
    /// table once inside a write transaction so the schema is materialized up front
    /// (idempotent — opening an existing table is a no-op) and a subsequent read
    /// transaction never trips over a missing table on a brand-new database.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, StoreError> {
        let db = Database::create(path).map_err(StoreError::from)?;
        let store = Self { db };
        store.init_tables()?;
        Ok(store)
    }

    /// Open an **ephemeral** in-memory ledger (no file). Used as the node's default when
    /// no `db_path` is configured: every API works identically, but nothing survives a
    /// restart. Handy for tests and stateless/throwaway nodes.
    pub fn open_in_memory() -> Result<Self, StoreError> {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .map_err(StoreError::from)?;
        let store = Self { db };
        store.init_tables()?;
        Ok(store)
    }

    /// Materialize all table definitions (idempotent).
    fn init_tables(&self) -> Result<(), StoreError> {
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            wtx.open_table(RECEIPTS).map_err(StoreError::from)?;
            wtx.open_table(PEER_REPUTATION).map_err(StoreError::from)?;
            wtx.open_table(PEER_CREDIT).map_err(StoreError::from)?;
            wtx.open_table(PEER_AUDIT_STATS).map_err(StoreError::from)?;
            wtx.open_table(PEER_LOGPROB).map_err(StoreError::from)?;
            wtx.open_table(PEER_GATED_ACCRUAL).map_err(StoreError::from)?;
            wtx.open_table(PROVIDER_SETTLED).map_err(StoreError::from)?;
            wtx.open_table(PROVIDER_SETTLED_RECEIPT).map_err(StoreError::from)?;
            wtx.open_table(PROVIDER_SETTLED_CLAIM).map_err(StoreError::from)?;
            wtx.open_table(CONSUMER_SIGNED).map_err(StoreError::from)?;
            wtx.open_table(NONCES).map_err(StoreError::from)?;
            wtx.open_table(LEDGER_ROWS).map_err(StoreError::from)?;
            wtx.open_table(LEDGER_META).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    // ── RECEIPTS ──

    /// Persist a co-signed receipt blob under its nonce. Overwrites an existing entry
    /// for the same nonce (callers gate replays via [`mark_nonce`](Self::mark_nonce)).
    pub fn put_receipt(&self, nonce: &[u8], blob: &[u8]) -> Result<(), StoreError> {
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(RECEIPTS).map_err(StoreError::from)?;
            t.insert(nonce, blob).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    /// Fetch a receipt blob by nonce, or `None` if absent.
    pub fn get_receipt(&self, nonce: &[u8]) -> Result<Option<Vec<u8>>, StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(RECEIPTS).map_err(StoreError::from)?;
        let got = t.get(nonce).map_err(StoreError::from)?;
        Ok(got.map(|g| g.value().to_vec()))
    }

    /// Total number of receipts held.
    pub fn receipt_count(&self) -> Result<u64, StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(RECEIPTS).map_err(StoreError::from)?;
        t.len().map_err(StoreError::from)
    }

    // ── LEDGER_ROWS (desktop Ledger view — durable transaction rows) ──

    /// Append one durable ledger row (a `served`/`used` transaction) and prune the oldest rows
    /// past [`LEDGER_ROWS_CAP`]. Best-effort ordering via a monotonic sequence; the caller
    /// treats a failure as non-fatal (the swarm keeps working, the node just keeps a thinner
    /// local history).
    pub fn append_ledger_row(&self, entry: &LedgerEntry) -> Result<(), StoreError> {
        let blob = entry.to_bytes();
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut meta = wtx.open_table(LEDGER_META).map_err(StoreError::from)?;
            let seq = meta
                .get(LEDGER_SEQ_KEY)
                .map_err(StoreError::from)?
                .map(|v| v.value())
                .unwrap_or(0);
            {
                let mut rows = wtx.open_table(LEDGER_ROWS).map_err(StoreError::from)?;
                rows.insert(seq, blob.as_slice()).map_err(StoreError::from)?;
                let len = rows.len().map_err(StoreError::from)?;
                if len > LEDGER_ROWS_CAP {
                    // Prune the oldest (smallest-key) rows back down to the cap.
                    let excess = (len - LEDGER_ROWS_CAP) as usize;
                    let mut oldest: Vec<u64> = Vec::with_capacity(excess);
                    for item in rows.iter().map_err(StoreError::from)?.take(excess) {
                        let (k, _) = item.map_err(StoreError::from)?;
                        oldest.push(k.value());
                    }
                    for k in oldest {
                        rows.remove(k).map_err(StoreError::from)?;
                    }
                }
            }
            meta.insert(LEDGER_SEQ_KEY, seq.wrapping_add(1)).map_err(StoreError::from)?;
            // Bump the monotonic lifetime aggregates (never pruned) so totals stay true even after
            // old rows age out of LEDGER_ROWS. The `.get(...).map(value)` guard drops before the
            // `.insert`, mirroring the seq read above.
            // A `check` row (a background verification serve) is paid for but isn't "used": only
            // `served` and `used` rows feed the lifetime totals.
            let (tok_key, count_key) = match entry.kind.as_str() {
                "served" => (Some(LEDGER_SERVED_TOKENS_KEY), Some(LEDGER_SERVED_COUNT_KEY)),
                "check" => (None, None),
                _ => (Some(LEDGER_USED_TOKENS_KEY), None),
            };
            if let Some(tok_key) = tok_key {
                let cur = meta.get(tok_key).map_err(StoreError::from)?.map(|v| v.value()).unwrap_or(0);
                meta.insert(tok_key, cur.saturating_add(entry.tokens)).map_err(StoreError::from)?;
            }
            if let Some(ck) = count_key {
                let c = meta.get(ck).map_err(StoreError::from)?.map(|v| v.value()).unwrap_or(0);
                meta.insert(ck, c.saturating_add(1)).map_err(StoreError::from)?;
            }
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    /// The most recent `limit` ledger rows, **newest-first** (matches the desktop's ring order).
    /// Corrupt rows are skipped, not fatal.
    pub fn recent_ledger_rows(&self, limit: usize) -> Result<Vec<LedgerEntry>, StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let rows = rtx.open_table(LEDGER_ROWS).map_err(StoreError::from)?;
        let mut out = Vec::new();
        for item in rows.iter().map_err(StoreError::from)?.rev() {
            if out.len() >= limit {
                break;
            }
            let (_, v) = item.map_err(StoreError::from)?;
            if let Some(e) = LedgerEntry::from_bytes(v.value()) {
                out.push(e);
            }
        }
        Ok(out)
    }

    /// Lifetime aggregates: `(served_tokens, used_tokens, served_count)`. Read from the monotonic
    /// `LEDGER_META` counters — NOT by summing `LEDGER_ROWS`, which is pruned to a rolling window —
    /// so these stay true lifetime figures across restarts and past the prune cap. The served
    /// count is the co-signed-receipt tally the Ledger view shows.
    pub fn ledger_totals(&self) -> Result<(u64, u64, u64), StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let meta = match rtx.open_table(LEDGER_META) {
            Ok(t) => t,
            Err(_) => return Ok((0, 0, 0)), // table absent on a brand-new/empty ledger
        };
        let get = |k: &str| -> Result<u64, StoreError> {
            Ok(meta.get(k).map_err(StoreError::from)?.map(|v| v.value()).unwrap_or(0))
        };
        Ok((
            get(LEDGER_SERVED_TOKENS_KEY)?,
            get(LEDGER_USED_TOKENS_KEY)?,
            get(LEDGER_SERVED_COUNT_KEY)?,
        ))
    }

    // ── PEER_REPUTATION ──
    //
    // Keyed by the composite `crate::verify::reputation_key(peer_id, model_id)` since credit-
    // tiering Phase 4a — reputation is per `(peer_id, model_id)`, not per provider (anti-Sybil).
    // The `key` args below are that composite string; legacy bare-`peer_id` rows are skipped on
    // boot (see [`load_state_into_memory`](Self::load_state_into_memory)).

    /// Checkpoint a reputation snapshot blob under its composite `(peer, model)` key.
    pub fn put_reputation(&self, key: &str, blob: &[u8]) -> Result<(), StoreError> {
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(PEER_REPUTATION).map_err(StoreError::from)?;
            t.insert(key, blob).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    /// Read a reputation snapshot blob by its composite `(peer, model)` key, or `None` if none.
    pub fn get_reputation(&self, peer_id: &str) -> Result<Option<Vec<u8>>, StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(PEER_REPUTATION).map_err(StoreError::from)?;
        let got = t.get(peer_id).map_err(StoreError::from)?;
        Ok(got.map(|g| g.value().to_vec()))
    }

    /// Forget the reputation snapshot under `key` (an evicted `(peer, model)`).
    pub fn remove_reputation(&self, key: &str) -> Result<(), StoreError> {
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(PEER_REPUTATION).map_err(StoreError::from)?;
            t.remove(key).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    // ── PEER_CREDIT (M2.3 give/take) ──

    /// Checkpoint a peer's give/take credit snapshot blob.
    pub fn put_credit(&self, peer_id: &str, blob: &[u8]) -> Result<(), StoreError> {
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(PEER_CREDIT).map_err(StoreError::from)?;
            t.insert(peer_id, blob).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    /// Read a peer's credit snapshot blob, or `None` if we hold none.
    pub fn get_credit(&self, peer_id: &str) -> Result<Option<Vec<u8>>, StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(PEER_CREDIT).map_err(StoreError::from)?;
        let got = t.get(peer_id).map_err(StoreError::from)?;
        Ok(got.map(|g| g.value().to_vec()))
    }

    /// Rehydrate the in-memory give/take credit map from the store on boot (M2.3),
    /// keyed by peer id. Mirrors the reputation rehydration in
    /// [`load_state_into_memory`](Self::load_state_into_memory); kept separate so callers
    /// that don't track credit aren't forced to thread an extra map.
    pub fn load_credit_into_memory(
        &self,
        credit: &mut HashMap<String, CreditAccount>,
    ) -> Result<(), StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(PEER_CREDIT).map_err(StoreError::from)?;
        for entry in t.iter().map_err(StoreError::from)? {
            let (key, val) = entry.map_err(StoreError::from)?;
            let account = CreditAccount::from_bytes(val.value()).map_err(StoreError)?;
            credit.insert(key.value().to_string(), account);
        }
        Ok(())
    }

    // ── PEER_AUDIT_STATS (credit-tiering Phase 4 award gate) ──

    /// Checkpoint an [`AuditStats`] snapshot under its composite `(peer, model)` key
    /// (`crate::verify::reputation_key`).
    pub fn put_audit_stats(&self, key: &str, blob: &[u8]) -> Result<(), StoreError> {
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(PEER_AUDIT_STATS).map_err(StoreError::from)?;
            t.insert(key, blob).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    /// Read an [`AuditStats`] snapshot blob by its composite key, or `None` if none.
    pub fn get_audit_stats(&self, key: &str) -> Result<Option<Vec<u8>>, StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(PEER_AUDIT_STATS).map_err(StoreError::from)?;
        let got = t.get(key).map_err(StoreError::from)?;
        Ok(got.map(|g| g.value().to_vec()))
    }

    /// Forget the [`AuditStats`] snapshot under `key` (an evicted `(peer, model)`).
    pub fn remove_audit_stats(&self, key: &str) -> Result<(), StoreError> {
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(PEER_AUDIT_STATS).map_err(StoreError::from)?;
            t.remove(key).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    /// Rehydrate the in-memory per-`(peer, model)` audit-history map on boot (Phase 4), keyed by
    /// the composite `(peer, model)` key. Mirrors [`load_credit_into_memory`](Self::load_credit_into_memory).
    pub fn load_audit_stats_into_memory(
        &self,
        audit_stats: &mut HashMap<String, crate::award::AuditStats>,
    ) -> Result<(), StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(PEER_AUDIT_STATS).map_err(StoreError::from)?;
        for entry in t.iter().map_err(StoreError::from)? {
            let (key, val) = entry.map_err(StoreError::from)?;
            let stats = crate::award::AuditStats::from_bytes(val.value()).map_err(StoreError)?;
            audit_stats.insert(key.value().to_string(), stats);
        }
        Ok(())
    }

    // ── PEER_LOGPROB (log-prob challenge state) ──

    /// Write the log-prob challenge state blob for a composite `(peer, model)` key.
    pub fn put_logprob_state(&self, key: &str, blob: &[u8]) -> Result<(), StoreError> {
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(PEER_LOGPROB).map_err(StoreError::from)?;
            t.insert(key, blob).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    /// Every persisted log-prob challenge state, `(composite key, blob)`, for rehydration on boot.
    pub fn load_logprob_states(&self) -> Result<Vec<(String, Vec<u8>)>, StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(PEER_LOGPROB).map_err(StoreError::from)?;
        let mut out = Vec::new();
        for entry in t.iter().map_err(StoreError::from)? {
            let (key, val) = entry.map_err(StoreError::from)?;
            out.push((key.value().to_string(), val.value().to_vec()));
        }
        Ok(out)
    }

    // ── PEER_GATED_ACCRUAL (crypto-rail gated voucher, off-chain) ──

    /// Checkpoint a [`crate::payout::GatedVoucher`] snapshot under its composite `(peer, model)` key
    /// (`crate::verify::reputation_key`). The voucher is monotonic, so a write only ever raises it.
    pub fn put_gated_voucher(&self, key: &str, blob: &[u8]) -> Result<(), StoreError> {
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(PEER_GATED_ACCRUAL).map_err(StoreError::from)?;
            t.insert(key, blob).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    /// Read a [`crate::payout::GatedVoucher`] snapshot blob by its composite key, or `None` if none.
    pub fn get_gated_voucher(&self, key: &str) -> Result<Option<Vec<u8>>, StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(PEER_GATED_ACCRUAL).map_err(StoreError::from)?;
        let got = t.get(key).map_err(StoreError::from)?;
        Ok(got.map(|g| g.value().to_vec()))
    }

    /// Rehydrate the in-memory per-`(peer, model)` gated-voucher map on boot, keyed by the composite
    /// `(peer, model)` key. Mirrors [`load_audit_stats_into_memory`](Self::load_audit_stats_into_memory).
    ///
    /// **Resilience (F9):** a single undecodable voucher row is **skipped**, not fatal — one corrupt
    /// row must not wipe every other pair's voucher (the pre-F9 `?` propagated to the caller, which
    /// discarded the whole map and "started fresh"). Skipping is fail-safe here: a consumer that loses
    /// a voucher would re-accrue from zero and sign a *lower* cumulative, which the provider's
    /// monotonic [`check_cumulative`](crate::payout::check_cumulative) guard rejects — no double-pay.
    /// Returns the number of rows skipped so the caller can log it; genuine storage-engine faults
    /// (open/iterate) still propagate as `Err`.
    pub fn load_gated_vouchers_into_memory(
        &self,
        vouchers: &mut HashMap<String, crate::payout::GatedVoucher>,
    ) -> Result<usize, StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(PEER_GATED_ACCRUAL).map_err(StoreError::from)?;
        let mut skipped = 0usize;
        for entry in t.iter().map_err(StoreError::from)? {
            let (key, val) = entry.map_err(StoreError::from)?;
            match crate::payout::GatedVoucher::from_bytes(val.value()) {
                Ok(voucher) => {
                    vouchers.insert(key.value().to_string(), voucher);
                }
                Err(_) => skipped += 1, // corrupt/legacy row → skip, keep the rest
            }
        }
        Ok(skipped)
    }

    // ── PROVIDER_SETTLED (provider-side co-signed cumulative high-water mark, review F2) ──

    /// Checkpoint the provider's last co-signed cumulative for a `(consumer, model)` key. Value is a
    /// `u64` (USDC micro-units) little-endian; monotonic, so a write only ever raises it.
    pub fn put_provider_settled(&self, key: &str, cumulative: u64) -> Result<(), StoreError> {
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(PROVIDER_SETTLED).map_err(StoreError::from)?;
            t.insert(key, &cumulative.to_le_bytes()[..]).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    /// Test-only: write a raw (possibly wrong-length) value into `PROVIDER_SETTLED`, to exercise the
    /// corrupt-row quarantine path of [`load_provider_settled_into_memory`](Self::load_provider_settled_into_memory).
    #[cfg(test)]
    pub(crate) fn put_provider_settled_raw(&self, key: &str, bytes: &[u8]) -> Result<(), StoreError> {
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(PROVIDER_SETTLED).map_err(StoreError::from)?;
            t.insert(key, bytes).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    /// Rehydrate the provider's per-`(consumer, model)` last-cumulative map on boot, keeping the whole
    /// load resilient to a single corrupt row (F9). Returns the number of rows quarantined so the
    /// caller can log it; storage-engine faults still propagate as `Err`.
    ///
    /// **Fail-CLOSED per pair (review B):** unlike the *consumer* voucher loader — where a lost voucher
    /// is fail-safe because this same provider high-water backstops it — this map **is** the monotonic
    /// replay backstop `validate_settlement_cumulative` reads. Silently dropping a corrupt row would
    /// reset that pair's high-water to `0` (fail-OPEN: a previously-superseded lower cumulative could be
    /// co-signed again). Instead a corrupt row is **quarantined** by seeding the pair's high-water to
    /// `u64::MAX`, so every cumulative for it is rejected as non-monotonic until an operator clears the
    /// row — the pair can't settle, but it can't regress either. The key is intact (only the value is
    /// malformed), so we know exactly which pair to quarantine.
    pub fn load_provider_settled_into_memory(
        &self,
        settled: &mut HashMap<String, u64>,
    ) -> Result<usize, StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(PROVIDER_SETTLED).map_err(StoreError::from)?;
        let mut quarantined = 0usize;
        for entry in t.iter().map_err(StoreError::from)? {
            let (key, val) = entry.map_err(StoreError::from)?;
            let bytes = val.value();
            if bytes.len() == 8 {
                settled.insert(key.value().to_string(), u64::from_le_bytes(bytes.try_into().unwrap()));
            } else {
                // Corrupt value → fail closed: quarantine this pair at the max high-water so no
                // cumulative can settle (or regress) against it until the row is fixed.
                settled.insert(key.value().to_string(), u64::MAX);
                quarantined += 1;
            }
        }
        Ok(quarantined)
    }

    /// Checkpoint a new high-water for a `(consumer, model)` key together with the co-signed receipt
    /// that set it, in one write transaction (see [`PROVIDER_SETTLED_RECEIPT`]).
    pub fn put_provider_settled_receipt(
        &self,
        key: &str,
        cumulative: u64,
        receipt: &CoSignedReceipt,
        claim: Option<&[u8]>,
    ) -> Result<(), StoreError> {
        let blob = receipt.to_bytes();
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(PROVIDER_SETTLED).map_err(StoreError::from)?;
            t.insert(key, &cumulative.to_le_bytes()[..]).map_err(StoreError::from)?;
            let mut r = wtx.open_table(PROVIDER_SETTLED_RECEIPT).map_err(StoreError::from)?;
            r.insert(key, blob.as_slice()).map_err(StoreError::from)?;
            if let Some(blob) = claim {
                let mut c = wtx.open_table(PROVIDER_SETTLED_CLAIM).map_err(StoreError::from)?;
                c.insert(key, blob).map_err(StoreError::from)?;
            }
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    /// Rehydrate the latest co-signed receipt per `(consumer, model)` on boot. A row that doesn't
    /// decode is skipped (that pair just can't be caught up from it); returns how many were skipped.
    pub fn load_provider_settled_receipts_into_memory(
        &self,
        receipts: &mut HashMap<String, CoSignedReceipt>,
    ) -> Result<usize, StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(PROVIDER_SETTLED_RECEIPT).map_err(StoreError::from)?;
        let mut skipped = 0usize;
        for entry in t.iter().map_err(StoreError::from)? {
            let (key, val) = entry.map_err(StoreError::from)?;
            match CoSignedReceipt::from_bytes(val.value()) {
                Ok(r) => {
                    receipts.insert(key.value().to_string(), r);
                }
                Err(_) => skipped += 1,
            }
        }
        Ok(skipped)
    }

    /// Rehydrate the kept on-chain claim blobs per `(consumer, model)` on boot.
    pub fn load_provider_settled_claims_into_memory(
        &self,
        claims: &mut HashMap<String, Vec<u8>>,
    ) -> Result<(), StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(PROVIDER_SETTLED_CLAIM).map_err(StoreError::from)?;
        for entry in t.iter().map_err(StoreError::from)? {
            let (key, val) = entry.map_err(StoreError::from)?;
            claims.insert(key.value().to_string(), val.value().to_vec());
        }
        Ok(())
    }

    /// Checkpoint the highest cumulative this consumer has signed for a voucher key (see
    /// [`CONSUMER_SIGNED`]). Callers only ever raise it.
    pub fn put_consumer_signed(&self, key: &str, cumulative: u64) -> Result<(), StoreError> {
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(CONSUMER_SIGNED).map_err(StoreError::from)?;
            t.insert(key, &cumulative.to_le_bytes()[..]).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    /// Rehydrate the per-key highest signed cumulative on boot (rows of the wrong length skipped).
    pub fn load_consumer_signed_into_memory(&self, signed: &mut HashMap<String, u64>) -> Result<(), StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(CONSUMER_SIGNED).map_err(StoreError::from)?;
        for entry in t.iter().map_err(StoreError::from)? {
            let (key, val) = entry.map_err(StoreError::from)?;
            if let Ok(b) = <[u8; 8]>::try_from(val.value()) {
                signed.insert(key.value().to_string(), u64::from_le_bytes(b));
            }
        }
        Ok(())
    }

    // ── NONCES (replay protection) ──

    /// Mark a receipt nonce as spent.
    pub fn mark_nonce(&self, nonce: &[u8]) -> Result<(), StoreError> {
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(NONCES).map_err(StoreError::from)?;
            t.insert(nonce, ()).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?;
        Ok(())
    }

    /// Whether a nonce has already been spent (a restart-durable replay check).
    pub fn has_nonce(&self, nonce: &[u8]) -> Result<bool, StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;
        let t = rtx.open_table(NONCES).map_err(StoreError::from)?;
        Ok(t.get(nonce).map_err(StoreError::from)?.is_some())
    }

    // ── Atomic transaction flush + boot rehydration ──

    /// Atomically persist one completed transaction: the co-signed `receipt`, its
    /// now-spent nonce, and `peer_id`'s updated `reputation` snapshot — **all in a single
    /// `redb` write transaction**. The all-or-nothing commit means a crash mid-flush can
    /// never leave a receipt without its replay-guard nonce (which would let it be
    /// double-counted), nor a reputation bump without the receipt that justified it.
    ///
    /// The nonce is taken from `receipt.payload.nonce`. `rep_key` is the composite
    /// `crate::verify::reputation_key(peer_id, model_id)` the reputation update is *about* (the
    /// serving provider **and** the served model, since Phase 4a) — the caller passes the
    /// post-update tracker.
    pub fn flush_receipt_and_reputation(
        &self,
        receipt: &CoSignedReceipt,
        rep_key: &str,
        reputation: &ReputationTracker,
    ) -> Result<(), StoreError> {
        let nonce = receipt.payload.nonce;
        let receipt_blob = receipt.to_bytes();
        let rep_blob = reputation.to_bytes();

        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        {
            let mut t = wtx.open_table(RECEIPTS).map_err(StoreError::from)?;
            t.insert(nonce.as_slice(), receipt_blob.as_slice()).map_err(StoreError::from)?;
        }
        {
            let mut t = wtx.open_table(NONCES).map_err(StoreError::from)?;
            t.insert(nonce.as_slice(), ()).map_err(StoreError::from)?;
        }
        {
            let mut t = wtx.open_table(PEER_REPUTATION).map_err(StoreError::from)?;
            t.insert(rep_key, rep_blob.as_slice()).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?; // one atomic commit for all three writes
        Ok(())
    }

    /// Atomically ledger one **accepted** co-signed receipt: persist the receipt blob under
    /// its nonce *and* burn that nonce in the replay guard, in a single write transaction.
    ///
    /// Returns `Ok(true)` if newly recorded, `Ok(false)` if the nonce was already spent (a
    /// replay — nothing is written or overwritten). Unlike
    /// [`flush_receipt_and_reputation`](Self::flush_receipt_and_reputation) this touches no
    /// reputation: it's the **provider-side** "I served this, here is the co-signed proof"
    /// entry, with no trust-score change implied. The all-or-nothing commit means a crash
    /// can never persist the receipt without burning its nonce (which would let the same
    /// receipt be re-ledgered).
    pub fn record_receipt(&self, receipt: &CoSignedReceipt) -> Result<bool, StoreError> {
        let nonce = receipt.payload.nonce;
        let wtx = self.db.begin_write().map_err(StoreError::from)?;
        let newly = {
            let mut nonces = wtx.open_table(NONCES).map_err(StoreError::from)?;
            if nonces.get(nonce.as_slice()).map_err(StoreError::from)?.is_some() {
                false // replay: nonce already spent
            } else {
                nonces.insert(nonce.as_slice(), ()).map_err(StoreError::from)?;
                true
            }
        };
        if newly {
            let blob = receipt.to_bytes();
            let mut receipts = wtx.open_table(RECEIPTS).map_err(StoreError::from)?;
            receipts.insert(nonce.as_slice(), blob.as_slice()).map_err(StoreError::from)?;
        }
        wtx.commit().map_err(StoreError::from)?; // atomic for both writes (or the no-op replay)
        Ok(newly)
    }

    /// Rehydrate in-memory state from the store on boot: repopulate the replay guard with
    /// every spent nonce, and the reputation map with every persisted peer snapshot — so a
    /// restart resumes with the same trust scores and replay protection it shut down with.
    ///
    /// Operates on the protocol crate's own pure types (`NonceTracker`, `HashMap<String,
    /// ReputationTracker>`); the live node wraps the map in its `Arc<RwLock<…>>` and calls
    /// this under the write lock at startup. Existing in-memory entries are preserved;
    /// persisted reputation snapshots overwrite same-peer entries (the store is the source
    /// of truth on boot).
    pub fn load_state_into_memory(
        &self,
        nonce_tracker: &mut NonceTracker,
        reputation: &mut HashMap<String, ReputationTracker>,
    ) -> Result<(), StoreError> {
        let rtx = self.db.begin_read().map_err(StoreError::from)?;

        let nonces = rtx.open_table(NONCES).map_err(StoreError::from)?;
        for entry in nonces.iter().map_err(StoreError::from)? {
            let (key, _) = entry.map_err(StoreError::from)?;
            let bytes = key.value();
            let nonce: [u8; 16] = bytes
                .try_into()
                .map_err(|_| StoreError(format!("corrupt nonce key: {} bytes", bytes.len())))?;
            nonce_tracker.mark_seen(nonce);
        }

        let reps = rtx.open_table(PEER_REPUTATION).map_err(StoreError::from)?;
        for entry in reps.iter().map_err(StoreError::from)? {
            let (key, val) = entry.map_err(StoreError::from)?;
            let key = key.value();
            // Phase 4a migration (Option A): reputation is now keyed per `(peer_id, model_id)`
            // (`crate::verify::reputation_key`). A key with no separator is a **legacy** bare-
            // `peer_id` snapshot — a cross-model aggregate that can't be attributed to any one
            // model — so we skip it: per-`(peer, model)` reputation starts fresh at neutral rather
            // than inheriting (and re-opening the Sybil hole the re-key closes). The orphaned rows
            // are harmless and a later GC can prune them.
            if crate::verify::split_reputation_key(key).is_none() {
                continue;
            }
            let tracker = ReputationTracker::from_bytes(val.value()).map_err(StoreError)?;
            reputation.insert(key.to_string(), tracker);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A temp DB path inside a fresh tempdir. The tempdir is returned so the caller
    /// keeps it alive (dropping it deletes the directory).
    fn temp_db() -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ledger.redb");
        (dir, path)
    }

    fn entry(ts: u64, kind: &str, model: &str, cp: &str, tokens: u64) -> LedgerEntry {
        LedgerEntry { ts_ms: ts, kind: kind.into(), model: model.into(), counterparty: cp.into(), tokens, credits: None, paid: None }
    }

    #[test]
    fn a_settled_receipt_is_kept_with_its_high_water() {
        use ed25519_dalek::{Signer, SigningKey};
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("s.redb")).unwrap();
        let consumer = SigningKey::from_bytes(&[7u8; 32]);
        let provider = SigningKey::from_bytes(&[9u8; 32]);
        let payload = crate::receipts::payload_from_bytes(
            provider.verifying_key().as_bytes(), consumer.verifying_key().as_bytes(), "m", 10, &[1u8; 16], 1,
            None, "", Some(500), None, None,
        )
        .unwrap();
        let consumer_sig = consumer.sign(&payload.canonical_bytes());
        let provider_sig = provider.sign(&crate::receipts::cosign_bytes(&payload, &consumer_sig));
        let receipt = CoSignedReceipt { payload, consumer_sig, provider_sig };
        store.put_provider_settled_receipt("k", 500, &receipt, Some(&[7u8; 40])).unwrap();
        let mut highs = HashMap::new();
        assert_eq!(store.load_provider_settled_into_memory(&mut highs).unwrap(), 0);
        assert_eq!(highs.get("k"), Some(&500));
        let mut receipts = HashMap::new();
        assert_eq!(store.load_provider_settled_receipts_into_memory(&mut receipts).unwrap(), 0);
        assert_eq!(receipts["k"].to_bytes(), receipt.to_bytes());
        let mut claims = HashMap::new();
        store.load_provider_settled_claims_into_memory(&mut claims).unwrap();
        assert_eq!(claims["k"], vec![7u8; 40]);
        // A later receipt without a claim leaves the kept claim alone (it can still be settled).
        store.put_provider_settled_receipt("k", 600, &receipt, None).unwrap();
        let mut claims = HashMap::new();
        store.load_provider_settled_claims_into_memory(&mut claims).unwrap();
        assert_eq!(claims["k"], vec![7u8; 40]);
    }

    #[test]
    fn ledger_entry_bytes_roundtrip() {
        let e = entry(1_700_000_000_123, "served", "qwen3-vl:30b", "12D3KooWabc", 256);
        assert_eq!(LedgerEntry::from_bytes(&e.to_bytes()), Some(e));
        // A truncated blob decodes to None instead of panicking.
        assert_eq!(LedgerEntry::from_bytes(&[0u8; 4]), None);
        // Unicode model id survives.
        let u = entry(1, "used", "modèle/7b", "peer", 1);
        assert_eq!(LedgerEntry::from_bytes(&u.to_bytes()), Some(u));
    }

    #[test]
    fn ledger_credits_round_trip_and_old_rows_still_parse() {
        let mut e = entry(5, "served", "m", "peer", 40);
        e.credits = Some(1234);
        assert_eq!(LedgerEntry::from_bytes(&e.to_bytes()), Some(e.clone()));
        // A row written before credits were recorded: no trailing bytes → None.
        let old = entry(6, "used", "m", "peer", 9);
        assert_eq!(LedgerEntry::from_bytes(&old.to_bytes()).unwrap().credits, None);
        // A row an older build wrote (no trailing credits) still parses here.
        let mut legacy = e.to_bytes();
        legacy.truncate(legacy.len() - 8);
        assert_eq!(LedgerEntry::from_bytes(&legacy).unwrap().tokens, 40);
        // And v0.3.20's own parser (copied verbatim below) reads a row this build writes, credits
        // and the newer "check" kind included: it stops before the trailing bytes.
        let mut newer = entry(7, "check", "m", "peer", 12);
        newer.credits = Some(99);
        assert_eq!(v0_3_20_from_bytes(&newer.to_bytes()), Some((7, "check".to_string(), "m".to_string(), "peer".to_string(), 12)));
        assert_eq!(v0_3_20_from_bytes(&e.to_bytes()).map(|r| r.4), Some(40));
    }

    #[test]
    fn a_paid_row_keeps_its_input_tokens_and_usdc_and_older_builds_still_read_it() {
        let mut e = entry(8, "paid", "qwen2.5:0.5b", "peer", 3);
        e.credits = Some(0);
        e.paid = Some(LedgerPaid { input_tokens: 39, usdc_micros: 840, network: None });
        assert_eq!(LedgerEntry::from_bytes(&e.to_bytes()), Some(e.clone()));
        // v0.4.0 reads it as a row with 0 credits; v0.3.20 as a plain row.
        let mut as_040 = e.to_bytes();
        as_040.truncate(as_040.len() - 16);
        assert_eq!(LedgerEntry::from_bytes(&as_040).map(|r| (r.credits, r.paid)), Some((Some(0), None)));
        assert_eq!(v0_3_20_from_bytes(&e.to_bytes()).map(|r| r.4), Some(3));
        // A payment without credits still writes the credits (0) first, so the payment is read back.
        let mut bare = entry(9, "paid", "m", "p", 1);
        bare.paid = Some(LedgerPaid { input_tokens: 2, usdc_micros: 60, network: None });
        assert_eq!(LedgerEntry::from_bytes(&bare.to_bytes()).map(|r| (r.credits, r.paid)), Some((Some(0), bare.paid.clone())));
        // Its output tokens count as used, as a `used` row's do.
        let store = Store::open_in_memory().unwrap();
        store.append_ledger_row(&e).unwrap();
        assert_eq!(store.ledger_totals().unwrap(), (0, 3, 0));
        assert_eq!(store.recent_ledger_rows(5).unwrap(), vec![e]);
    }

    /// D7: a paid row keeps the network it was paid on; a row written before the network was
    /// recorded reads as before (no network), and so does this build's row to the build before it.
    #[test]
    fn a_paid_row_keeps_its_network_and_a_row_without_one_reads_as_before() {
        let mut e = entry(10, "paid", "m", "peer", 3);
        e.credits = Some(0);
        e.paid = Some(LedgerPaid { input_tokens: 39, usdc_micros: 840, network: Some("solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1".into()) });
        let bytes = e.to_bytes();
        assert_eq!(LedgerEntry::from_bytes(&bytes), Some(e.clone()));
        // The same row without its network (as the build before wrote it): no network, the rest kept.
        let n = "solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1".len() + 1;
        let older = LedgerEntry::from_bytes(&bytes[..bytes.len() - n]).unwrap();
        assert_eq!(older.paid, Some(LedgerPaid { input_tokens: 39, usdc_micros: 840, network: None }));
        // A cut-off network is dropped, not misread.
        assert_eq!(LedgerEntry::from_bytes(&bytes[..bytes.len() - 3]).unwrap().paid.unwrap().network, None);
        // v0.3.20 still reads it as a plain row.
        assert_eq!(v0_3_20_from_bytes(&bytes).map(|r| r.4), Some(3));
        let store = Store::open_in_memory().unwrap();
        store.append_ledger_row(&e).unwrap();
        assert_eq!(store.recent_ledger_rows(5).unwrap(), vec![e]);
    }

    /// `LedgerEntry::from_bytes` as shipped in v0.3.20 (fields: ts, kind, model, counterparty, tokens).
    fn v0_3_20_from_bytes(data: &[u8]) -> Option<(u64, String, String, String, u64)> {
        let mut p = 0usize;
        fn take<'a>(data: &'a [u8], p: &mut usize, n: usize) -> Option<&'a [u8]> {
            let s = data.get(*p..*p + n)?;
            *p += n;
            Some(s)
        }
        let ts_ms = u64::from_le_bytes(take(data, &mut p, 8)?.try_into().ok()?);
        let tokens = u64::from_le_bytes(take(data, &mut p, 8)?.try_into().ok()?);
        let kl = *take(data, &mut p, 1)?.first()? as usize;
        let kind = std::str::from_utf8(take(data, &mut p, kl)?).ok()?.to_string();
        let ml = u16::from_le_bytes(take(data, &mut p, 2)?.try_into().ok()?) as usize;
        let model = std::str::from_utf8(take(data, &mut p, ml)?).ok()?.to_string();
        let cl = u16::from_le_bytes(take(data, &mut p, 2)?.try_into().ok()?) as usize;
        let counterparty = std::str::from_utf8(take(data, &mut p, cl)?).ok()?.to_string();
        Some((ts_ms, kind, model, counterparty, tokens))
    }

    #[test]
    fn ledger_rows_persist_across_reopen_newest_first() {
        let (_dir, path) = temp_db();
        {
            let store = Store::open(&path).unwrap();
            store.append_ledger_row(&entry(10, "used", "m1", "peerA", 5)).unwrap();
            store.append_ledger_row(&entry(20, "served", "m2", "peerB", 30)).unwrap();
            store.append_ledger_row(&entry(30, "served", "m2", "peerC", 7)).unwrap();
        }
        // Reopen the SAME file — the whole point: rows survive a restart.
        let store = Store::open(&path).unwrap();
        let recent = store.recent_ledger_rows(10).unwrap();
        assert_eq!(recent.len(), 3);
        assert_eq!(recent[0].counterparty, "peerC"); // newest first
        assert_eq!(recent[2].counterparty, "peerA"); // oldest last
        // Totals: served 30+7=37 over 2 rows; used 5.
        assert_eq!(store.ledger_totals().unwrap(), (37, 5, 2));
        // A background check is listed but isn't "used": the total the app shows after a restart
        // matches what it counted before it.
        store.append_ledger_row(&entry(40, "check", "m3", "peerD", 900)).unwrap();
        assert_eq!(store.ledger_totals().unwrap(), (37, 5, 2));
        assert_eq!(store.recent_ledger_rows(10).unwrap()[0].kind, "check");
    }

    #[test]
    fn logprob_state_persists_across_reopen() {
        let (_dir, path) = temp_db();
        {
            let store = Store::open(&path).unwrap();
            store.put_logprob_state("peerA\0m", &[1, 2, 3]).unwrap();
            store.put_logprob_state("peerA\0m", &[4, 5]).unwrap(); // overwrite
            store.put_logprob_state("peerB\0m", &[6]).unwrap();
        }
        let store = Store::open(&path).unwrap();
        let mut got = store.load_logprob_states().unwrap();
        got.sort();
        assert_eq!(got, vec![("peerA\0m".to_string(), vec![4, 5]), ("peerB\0m".to_string(), vec![6])]);
    }

    #[test]
    fn recent_ledger_rows_respects_limit() {
        let store = Store::open_in_memory().unwrap();
        for i in 0..10 {
            store.append_ledger_row(&entry(i, "served", "m", "p", 1)).unwrap();
        }
        assert_eq!(store.recent_ledger_rows(3).unwrap().len(), 3);
        assert_eq!(store.recent_ledger_rows(100).unwrap().len(), 10);
        // Totals count every row, not just the windowed view.
        assert_eq!(store.ledger_totals().unwrap(), (10, 0, 10));
    }

    #[test]
    fn empty_ledger_totals_are_zero() {
        let store = Store::open_in_memory().unwrap();
        assert_eq!(store.ledger_totals().unwrap(), (0, 0, 0));
        assert!(store.recent_ledger_rows(5).unwrap().is_empty());
    }

    #[test]
    fn lifetime_totals_survive_pruning() {
        // Regression guard: totals must NOT shrink when old rows are pruned past LEDGER_ROWS_CAP.
        // The rows table is a rolling window; the lifetime aggregates live in LEDGER_META and count
        // every append. (Earlier, ledger_totals summed the prunable rows and undercounted.)
        let store = Store::open_in_memory().unwrap();
        let n = LEDGER_ROWS_CAP + 5;
        for i in 0..n {
            store.append_ledger_row(&entry(i, "served", "m", "p", 2)).unwrap();
        }
        // Rows are a capped rolling window…
        assert_eq!(store.recent_ledger_rows(usize::MAX).unwrap().len() as u64, LEDGER_ROWS_CAP);
        // …but lifetime totals reflect ALL appends, not just the retained window.
        assert_eq!(store.ledger_totals().unwrap(), (n * 2, 0, n));
    }

    #[test]
    fn opens_clean_and_is_initially_empty() {
        let (_dir, path) = temp_db();
        let store = Store::open(&path).unwrap();
        assert_eq!(store.receipt_count().unwrap(), 0);
        assert_eq!(store.get_receipt(b"nope-nonce-16byt").unwrap(), None);
        assert_eq!(store.get_reputation("unknown").unwrap(), None);
        assert!(!store.has_nonce(b"unseen-nonce-16b").unwrap());
    }

    #[test]
    fn writes_and_reads_back_each_table() {
        let (_dir, path) = temp_db();
        let store = Store::open(&path).unwrap();

        let nonce = [7u8; 16];
        store.put_receipt(&nonce, b"receipt-blob").unwrap();
        store.put_reputation("peerA", b"rep-snapshot").unwrap();
        store.mark_nonce(&nonce).unwrap();

        assert_eq!(store.get_receipt(&nonce).unwrap().as_deref(), Some(&b"receipt-blob"[..]));
        assert_eq!(store.get_reputation("peerA").unwrap().as_deref(), Some(&b"rep-snapshot"[..]));
        assert!(store.has_nonce(&nonce).unwrap());
        assert_eq!(store.receipt_count().unwrap(), 1);
    }

    #[test]
    fn gated_voucher_roundtrips_and_rehydrates() {
        // Crypto-rail off-chain voucher: the monotonic cumulative gated amount persists + rehydrates.
        use crate::payout::GatedVoucher;
        use crate::verify::reputation_key;
        let (_dir, path) = temp_db();
        let store = Store::open(&path).unwrap();
        let key = reputation_key("peerV", "qwen2.5:7b");
        assert_eq!(store.get_gated_voucher(&key).unwrap(), None);

        let v = GatedVoucher { cumulative_net: 1_152, cumulative_fee: 48 };
        store.put_gated_voucher(&key, &v.to_bytes()).unwrap();

        let mut map = std::collections::HashMap::new();
        store.load_gated_vouchers_into_memory(&mut map).unwrap();
        assert_eq!(map.get(&key).copied(), Some(v), "voucher rehydrates with its cumulative totals");
    }

    #[test]
    fn provider_settled_cumulative_roundtrips_and_rehydrates() {
        // Review F2: the provider's last co-signed cumulative per (consumer, model) persists.
        use crate::verify::reputation_key;
        let (_dir, path) = temp_db();
        let store = Store::open(&path).unwrap();
        let key = reputation_key("consumerhex", "qwen2.5:7b");
        store.put_provider_settled(&key, 9_600).unwrap();
        // A monotonic raise overwrites.
        store.put_provider_settled(&key, 19_200).unwrap();
        let mut map = std::collections::HashMap::new();
        let skipped = store.load_provider_settled_into_memory(&mut map).unwrap();
        assert_eq!(map.get(&key).copied(), Some(19_200));
        assert_eq!(skipped, 0, "a clean table quarantines nothing");
    }

    #[test]
    fn provider_settled_load_quarantines_a_corrupt_row_fail_closed() {
        // Review B: the provider high-water is the monotonic replay backstop, so a corrupt row must NOT
        // silently reset the pair to 0 (fail-open). It is quarantined at u64::MAX so nothing can settle
        // (or regress) for that pair until an operator fixes it, while every good row still rehydrates.
        use crate::verify::reputation_key;
        let (_dir, path) = temp_db();
        let store = Store::open(&path).unwrap();
        let good = reputation_key("consumerGood", "qwen2.5:7b");
        let bad = reputation_key("consumerBad", "qwen2.5:7b");
        store.put_provider_settled(&good, 9_600).unwrap();
        store.put_provider_settled_raw(&bad, &[0xde, 0xad, 0xbe]).unwrap(); // wrong length

        let mut map = std::collections::HashMap::new();
        let quarantined = store.load_provider_settled_into_memory(&mut map).unwrap();
        assert_eq!(quarantined, 1, "the corrupt row is counted as quarantined");
        assert_eq!(map.get(&good).copied(), Some(9_600), "the good high-water survives");
        assert_eq!(map.get(&bad).copied(), Some(u64::MAX), "the corrupt pair is fail-closed at MAX");
    }

    #[test]
    fn gated_voucher_load_skips_a_corrupt_row_and_keeps_the_rest() {
        // F9: one undecodable voucher row must not wipe every other pair's voucher. The loader skips
        // it, keeps the good rows, and reports the skip count (the pre-F9 `?` aborted the whole load,
        // so the caller discarded the entire map and "started fresh").
        use crate::payout::GatedVoucher;
        use crate::verify::reputation_key;
        let (_dir, path) = temp_db();
        let store = Store::open(&path).unwrap();
        let good = reputation_key("peerGood", "qwen2.5:7b");
        let bad = reputation_key("peerBad", "qwen2.5:7b");
        store.put_gated_voucher(&good, &GatedVoucher { cumulative_net: 1_152, cumulative_fee: 48 }.to_bytes()).unwrap();
        store.put_gated_voucher(&bad, &[0xde, 0xad, 0xbe, 0xef]).unwrap(); // wrong length → undecodable

        let mut map = std::collections::HashMap::new();
        let skipped = store.load_gated_vouchers_into_memory(&mut map).unwrap();
        assert_eq!(skipped, 1, "the corrupt row is counted as skipped");
        assert_eq!(map.get(&good).copied(), Some(GatedVoucher { cumulative_net: 1_152, cumulative_fee: 48 }),
            "the good voucher survives a sibling corrupt row");
        assert!(!map.contains_key(&bad), "the corrupt row is absent, not fatal");
    }

    #[test]
    fn credit_snapshot_roundtrips_and_rehydrates() {
        // M2.3: a give/take credit account persists and rehydrates with its full state.
        use crate::credit::CreditAccount;
        let (_dir, path) = temp_db();
        let store = Store::open(&path).unwrap();
        assert_eq!(store.get_credit("unknown").unwrap(), None);

        let mut acct = CreditAccount::new(1_000);
        acct.record_consumed(60_000, 1_000); // a leecher
        store.put_credit("peerC", &acct.to_bytes()).unwrap();

        let mut credit = std::collections::HashMap::new();
        store.load_credit_into_memory(&mut credit).unwrap();
        let back = credit.get("peerC").expect("credit must rehydrate");
        // Same rate_cap as the original → the decay/give/take state round-tripped.
        assert_eq!(back.rate_cap(1_000).to_bits(), acct.rate_cap(1_000).to_bits());
    }

    #[test]
    fn persists_across_a_simulated_restart() {
        // Write, drop the Store (closing the DB file), then reopen the SAME path and
        // assert every table's data survived — proving on-disk durability, not just
        // in-memory state.
        let (_dir, path) = temp_db();
        let nonce = [42u8; 16];
        {
            let store = Store::open(&path).unwrap();
            store.put_receipt(&nonce, b"durable-receipt").unwrap();
            store.put_reputation("peerB", b"durable-rep").unwrap();
            store.mark_nonce(&nonce).unwrap();
            // `store` dropped here → database handle closed.
        }

        let reopened = Store::open(&path).unwrap();
        assert_eq!(
            reopened.get_receipt(&nonce).unwrap().as_deref(),
            Some(&b"durable-receipt"[..]),
            "receipt must survive a restart"
        );
        assert_eq!(
            reopened.get_reputation("peerB").unwrap().as_deref(),
            Some(&b"durable-rep"[..]),
            "reputation snapshot must survive a restart"
        );
        assert!(reopened.has_nonce(&nonce).unwrap(), "spent nonce must survive a restart");
        assert_eq!(reopened.receipt_count().unwrap(), 1);
    }

    #[test]
    fn overwrites_receipt_for_same_nonce() {
        let (_dir, path) = temp_db();
        let store = Store::open(&path).unwrap();
        let nonce = [1u8; 16];
        store.put_receipt(&nonce, b"first").unwrap();
        store.put_receipt(&nonce, b"second").unwrap();
        assert_eq!(store.get_receipt(&nonce).unwrap().as_deref(), Some(&b"second"[..]));
        assert_eq!(store.receipt_count().unwrap(), 1);
    }

    #[test]
    fn record_receipt_is_atomic_and_replay_safe() {
        // The provider-side ledger entry: an accepted co-signed receipt persists with its
        // nonce burnt in one shot; re-submitting the same receipt is a no-op replay.
        use crate::crypto_agility::SigAlg;
        use crate::receipts::{build_receipt, ReceiptPayload};
        use ed25519_dalek::SigningKey;

        let (_dir, path) = temp_db();
        let consumer = SigningKey::from_bytes(&[3u8; 32]);
        let provider = SigningKey::from_bytes(&[5u8; 32]);
        let nonce = [11u8; 16];
        let payload = ReceiptPayload {
            sig_alg: SigAlg::Ed25519,
            provider: provider.verifying_key(),
            consumer: consumer.verifying_key(),
            model_id: "qwen2.5/7b/q4_k_m/abcd0123abcd0123".to_string(),
            tokens: 128,
            nonce,
            ts_unix_ms: 1_700_000_000_000,
            completion_tokens: None,
            canonical_model_id: String::new(),
            cumulative_amount: None,
            settlement_asset: None,
            peg_micros_per_credit: None,
            priced: None,
            credit_tier: None,
        };
        let receipt = build_receipt(payload, &consumer, &provider);

        let store = Store::open(&path).unwrap();

        // First record: newly ledgered.
        assert!(store.record_receipt(&receipt).unwrap());
        assert_eq!(store.receipt_count().unwrap(), 1);
        assert!(store.has_nonce(&nonce).unwrap(), "nonce burnt in the same txn");

        // Second record of the same receipt: replay → false, nothing changes.
        assert!(!store.record_receipt(&receipt).unwrap());
        assert_eq!(store.receipt_count().unwrap(), 1, "replay must not add a row");

        // And the stored blob still decodes back to the same receipt.
        let blob = store.get_receipt(&nonce).unwrap().expect("receipt persisted");
        let decoded = CoSignedReceipt::from_bytes(&blob).unwrap();
        assert_eq!(decoded.payload.tokens, 128);
    }

    #[test]
    fn flush_then_reopen_rehydrates_reputation_and_nonce() {
        // The full M2.3 loop: a simulated Honored transaction is flushed atomically,
        // then a fresh Store against the same file rehydrates the burnt nonce + updated
        // reputation back into in-memory state — exactly what a node does on restart.
        use crate::receipts::{build_receipt, verify_receipt, ReceiptPayload};
        use crate::verify::{ReputationTracker, VerificationOutcome};
        use ed25519_dalek::SigningKey;

        let (_dir, path) = temp_db();
        let consumer = SigningKey::from_bytes(&[7u8; 32]);
        let provider = SigningKey::from_bytes(&[9u8; 32]);
        // Phase 4a: reputation is keyed per (peer, model) — the flush/rehydrate uses the composite.
        let peer_id = crate::verify::reputation_key("12D3KooWProvider", "qwen3.5/2b/fp16/5632a1b48425a5ae");
        let peer_id = peer_id.as_str();
        let nonce = [42u8; 16];

        let payload = ReceiptPayload {
            sig_alg: crate::crypto_agility::SigAlg::Ed25519,
            provider: provider.verifying_key(),
            consumer: consumer.verifying_key(),
            model_id: "qwen3.5/2b/fp16/5632a1b48425a5ae".to_string(),
            tokens: 512,
            nonce,
            ts_unix_ms: 1_700_000_000_000,
            completion_tokens: None,
            canonical_model_id: String::new(),
            cumulative_amount: None,
            settlement_asset: None,
            peg_micros_per_credit: None,
            priced: None,
            credit_tier: None,
        };
        let receipt = build_receipt(payload, &consumer, &provider);

        // Post-transaction reputation: an honored receipt lifts the provider above neutral.
        let now = 1_700_000_000_000u64;
        let mut tracker = ReputationTracker::new(now);
        let honored_score = tracker.record(VerificationOutcome::Honored, now);
        assert!(honored_score > 50.0);

        // Flush the whole transaction atomically, then close the DB.
        {
            let store = Store::open(&path).unwrap();
            store.flush_receipt_and_reputation(&receipt, peer_id, &tracker).unwrap();
            assert_eq!(store.receipt_count().unwrap(), 1);
        }

        // Reopen (simulated restart) and rehydrate into fresh in-memory state.
        let reopened = Store::open(&path).unwrap();
        let mut nonces = NonceTracker::new();
        let mut reputation: HashMap<String, ReputationTracker> = HashMap::new();
        reopened.load_state_into_memory(&mut nonces, &mut reputation).unwrap();

        // The spent nonce is back in the replay guard.
        assert!(nonces.contains(&nonce), "burnt nonce must rehydrate into the replay guard");
        assert_eq!(nonces.len(), 1);

        // The provider's updated reputation is back in the map, decaying identically.
        let rt = reputation.get(peer_id).expect("provider reputation must rehydrate");
        assert_eq!(rt.score_at(now), honored_score, "rehydrated score matches the flushed one");
        assert!(rt.score_at(now) > 50.0);

        // And the stored receipt blob still decodes and verifies.
        let blob = reopened.get_receipt(&nonce).unwrap().expect("receipt persisted");
        let decoded = CoSignedReceipt::from_bytes(&blob).unwrap();
        assert_eq!(decoded.payload.tokens, 512);
        assert_eq!(verify_receipt(&decoded), Ok(()), "signatures survived the flush");
    }

    #[test]
    fn legacy_bare_peer_reputation_is_dropped_on_boot() {
        // Phase 4a Option-A migration: a pre-re-key snapshot written under a bare peer_id (no
        // separator) is a cross-model aggregate and must NOT rehydrate — per-(peer,model)
        // reputation starts fresh. A composite-keyed snapshot in the same table still loads.
        use crate::verify::{reputation_key, ReputationTracker, VerificationOutcome};

        let (_dir, path) = temp_db();
        let now = 1_700_000_000_000u64;
        let mut tracker = ReputationTracker::new(now);
        tracker.record(VerificationOutcome::Honored, now);
        let blob = tracker.to_bytes();

        {
            let store = Store::open(&path).unwrap();
            store.put_reputation("12D3KooWLegacyBarePeer", &blob).unwrap(); // legacy (no separator)
            store.put_reputation(&reputation_key("12D3KooWPeer", "qwen3.5/2b/fp16/aa"), &blob).unwrap();
        }

        let reopened = Store::open(&path).unwrap();
        let mut nonces = NonceTracker::new();
        let mut reputation: HashMap<String, ReputationTracker> = HashMap::new();
        reopened.load_state_into_memory(&mut nonces, &mut reputation).unwrap();

        assert_eq!(reputation.len(), 1, "only the composite-keyed snapshot rehydrates");
        assert!(reputation.contains_key(&reputation_key("12D3KooWPeer", "qwen3.5/2b/fp16/aa")));
        assert!(!reputation.contains_key("12D3KooWLegacyBarePeer"), "legacy bare-peer key dropped");
    }
}
