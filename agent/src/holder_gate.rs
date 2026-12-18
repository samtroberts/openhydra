// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The provider's side of holder cards (cards-access design §2.5, §5; step L4).
//!
//! * [`HolderTable`]: the holder keys this provider accepts, read **read-only** from the made-cards
//!   list the desktop (or `card export --holder`) writes. Re-read when the file changes, and at
//!   least every second, so a cancel takes effect within one reload (D8). A file that can't be read
//!   gives no keys (fail closed); the provider never renames or rewrites it.
//! * [`HolderTable::admit`]: checks a request's [`CardProof`]. Exactly one signature check runs
//!   whether the key is known or not (an unknown key is checked against a fixed dummy key), so the
//!   time taken doesn't tell an unknown card from a cancelled one or a bad signature.
//! * [`CardUses`]: per-card use counts in `card-uses.json`, owned by the provider (D13): requests,
//!   the last 7 days, when last used, and how many distinct devices (salted hashes of their peer
//!   ids, at most [`MAX_DEVICES`]). Counted only when a request is admitted.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use openhydra_network::card::{holder_proof_message, verify_holder_proof, HolderSecret};

use crate::serve::CardProof;

/// Read the list again at least this often, even when its time and size look unchanged.
pub const RELOAD_EVERY: Duration = Duration::from_secs(1);
/// The most devices counted per card (shown as "1,000+").
pub const MAX_DEVICES: usize = 1000;
/// Use counts are written at most this often (and when the provider stops).
pub const USES_WRITE_EVERY_MS: u64 = 60_000;
/// A cancelled or expired card's counts are kept this long, then dropped.
pub const USES_KEEP_GONE_MS: u64 = 30 * 24 * 3600 * 1000;
const DAY_MS: u64 = 24 * 3600 * 1000;

/// The key an unknown card's proof is checked against, so a miss costs what a hit does.
fn dummy_key() -> &'static str {
    static K: OnceLock<String> = OnceLock::new();
    K.get_or_init(|| HolderSecret::from_seed([0x5a; 32]).public_key_hex())
}

#[cfg(test)]
thread_local! {
    /// Tests: signature checks made by [`HolderTable::admit`] on this thread.
    pub static VERIFIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One accepted holder card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HolderEntry {
    /// The model the card names (its public name).
    pub model: String,
    pub expires_at: u64,
    pub active: bool,
}

/// The made-cards list file's (modified time, length) when it was last read, and when that was.
type ListStamp = (Option<(SystemTime, u64)>, Option<Instant>);

/// The holder keys this provider accepts (see the module notes). Requests only read the table in
/// memory; the made-cards list is read by [`Self::refresh`], which a watcher thread
/// ([`Self::start_watcher`]) runs every [`WATCH_EVERY`], never on a request's path (review 1, M1).
pub struct HolderTable {
    path: Option<PathBuf>,
    own: String,
    keys: std::sync::RwLock<std::sync::Arc<HashMap<String, HolderEntry>>>,
    stamp: Mutex<ListStamp>,
}

/// How often the watcher looks at the list (a change is read at once; an unchanged one every
/// [`RELOAD_EVERY`] anyway).
pub const WATCH_EVERY: Duration = Duration::from_millis(250);

#[cfg(test)]
thread_local! {
    /// Tests: made-cards list reads made on this thread.
    pub static FILE_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl HolderTable {
    /// No list: no holder card is accepted.
    pub fn none() -> Self {
        HolderTable { path: None, own: String::new(), keys: Default::default(), stamp: Mutex::new((None, None)) }
    }

    /// The list at `path`, for cards signed by `own` (this provider's libp2p id), read once now.
    /// Call [`Self::start_watcher`] to keep it current.
    pub fn from_file(path: PathBuf, own: &str) -> Self {
        let t = HolderTable { path: Some(path), own: own.to_string(), keys: Default::default(), stamp: Mutex::new((None, None)) };
        t.refresh();
        t
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Read the list again when its time or size changed, or [`RELOAD_EVERY`] after the last read.
    /// Returns whether it was read. Never called on a request's path.
    pub fn refresh(&self) -> bool {
        let Some(path) = &self.path else { return false };
        let mut st = self.stamp.lock().unwrap_or_else(|e| e.into_inner());
        let stamp = std::fs::metadata(path).ok().and_then(|m| Some((m.modified().ok()?, m.len())));
        if stamp == st.0 && st.1.is_some_and(|t| t.elapsed() < RELOAD_EVERY) {
            return false;
        }
        #[cfg(test)]
        FILE_READS.with(|r| r.set(r.get() + 1));
        let fresh: HashMap<String, HolderEntry> = crate::made_cards::holder_access_table(path, &self.own)
            .into_iter()
            .map(|(k, model, expires_at, active)| (k, HolderEntry { model, expires_at, active }))
            .collect();
        *self.keys.write().unwrap_or_else(|e| e.into_inner()) = std::sync::Arc::new(fresh);
        *st = (stamp, Some(Instant::now()));
        true
    }

    /// Keep the table current on a thread of its own (stops when the table is dropped).
    pub fn start_watcher(self: &std::sync::Arc<Self>) {
        if self.path.is_none() {
            return;
        }
        let weak = std::sync::Arc::downgrade(self);
        let _ = std::thread::Builder::new().name("holder-cards".into()).spawn(move || loop {
            std::thread::sleep(WATCH_EVERY);
            match weak.upgrade() {
                Some(t) => {
                    t.refresh();
                }
                None => return,
            }
        });
    }

    fn with_keys<T>(&self, f: impl FnOnce(&HashMap<String, HolderEntry>) -> T) -> T {
        let keys = self.keys.read().unwrap_or_else(|e| e.into_inner()).clone();
        f(&keys)
    }

    /// The card `holder_key`'s entry, if this provider accepts it.
    pub fn entry(&self, holder_key: &str) -> Option<HolderEntry> {
        self.with_keys(|k| k.get(holder_key).cloned())
    }

    /// Whether any holder card is active and unexpired now (then the node wants a relay
    /// reservation even if it announces nothing, §2.5).
    pub fn any_active(&self, now_ms: u64) -> bool {
        self.with_keys(|k| k.values().any(|e| e.active && now_ms < e.expires_at))
    }

    /// Whether `holder_key` still opens `model` now (attestation, D12).
    pub fn opens(&self, holder_key: &str, model: &str, now_ms: u64) -> bool {
        self.entry(holder_key).is_some_and(|e| e.active && now_ms < e.expires_at && e.model == model)
    }

    /// The same work as a refused [`Self::admit`] (one table look-up, one signature check), for a
    /// request that carries a proof but is refused before the holder gate (a name not shared, or
    /// not a holder model): so the time taken doesn't tell those apart (review 1, M1).
    pub fn decoy(&self, proof: &CardProof, provider: &str, consumer: &str, model_ref: &str, nonce: &[u8; 16], now_ms: u64) {
        let _ = self.admit(Some(proof), provider, consumer, model_ref, "", nonce, now_ms);
    }

    /// Admit a request: `Some(holder_key)` when `proof` is a valid proof, by a card this provider
    /// accepts (active, unexpired, for `public_model`), signed for this request: `provider` (this
    /// node), `consumer` (the authenticated sender), `model_ref` (as sent) and `nonce`. Always
    /// exactly one signature check (an unknown key against a dummy key).
    #[allow(clippy::too_many_arguments)] // each is one part of the signed request; kept flat on purpose
    pub fn admit(&self, proof: Option<&CardProof>, provider: &str, consumer: &str, model_ref: &str, public_model: &str, nonce: &[u8; 16], now_ms: u64) -> Option<String> {
        let proof = proof?;
        let entry = self.entry(&proof.holder_key);
        let key = if entry.is_some() { proof.holder_key.as_str() } else { dummy_key() };
        let msg = holder_proof_message(provider, consumer, model_ref, &hex::encode(nonce), &proof.holder_key).unwrap_or_default();
        let sig = proof.sig_bytes().unwrap_or([0u8; 64]);
        let sig_ok = verify_holder_proof(key, &msg, &sig);
        #[cfg(test)]
        VERIFIES.with(|v| v.set(v.get() + 1));
        let why = match &entry {
            None => "unknown card",
            Some(e) if !e.active => "cancelled card",
            Some(e) if now_ms >= e.expires_at => "expired card",
            Some(e) if e.model != public_model => "card for another model",
            Some(_) if msg.is_empty() || !sig_ok => "proof doesn't check out",
            Some(_) => "",
        };
        if why.is_empty() {
            Some(proof.holder_key.clone())
        } else {
            tracing::debug!(card = %proof.holder_key.chars().take(8).collect::<String>(), consumer = %consumer, why, "holder card refused");
            None
        }
    }
}

// ── Use counts ──

/// One card's counts, as kept in `card-uses.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CardUse {
    /// Requests admitted, all time.
    pub total: u64,
    /// `(day, requests)` for the last 7 days (day = unix ms / one day), oldest first.
    #[serde(default)]
    pub days: Vec<(u64, u64)>,
    pub last_used_ms: u64,
    /// Distinct devices: salted 8-byte hashes (hex) of their peer ids, at most [`MAX_DEVICES`].
    #[serde(default)]
    pub devices: Vec<String>,
    /// More devices than [`MAX_DEVICES`] used it.
    #[serde(default)]
    pub devices_over: bool,
    /// When the card was first seen cancelled or expired (its counts go 30 days later).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gone_since_ms: Option<u64>,
}

impl CardUse {
    /// Requests in the last 7 days.
    pub fn week(&self, now_ms: u64) -> u64 {
        let today = now_ms / DAY_MS;
        self.days.iter().filter(|(d, _)| today.saturating_sub(*d) < 7).map(|(_, n)| n).sum()
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
struct UsesFile {
    version: u32,
    /// The salt device hashes are made with (random, kept so a device is counted once across
    /// restarts). Peer ids are public; the hash only keeps them out of the file in clear.
    #[serde(default)]
    device_salt: String,
    #[serde(default)]
    cards: BTreeMap<String, CardUse>,
}

/// The provider's use counts per holder card (`card-uses.json`, this provider its only writer).
pub struct CardUses {
    path: Option<PathBuf>,
    state: Mutex<UsesState>,
}

struct UsesState {
    file: UsesFile,
    written_at: Option<u64>,
    dirty: bool,
}

/// Read a uses file (the desktop reads it this way; L6 `card_uses`). Missing or damaged: none.
pub fn read_uses(path: &Path) -> BTreeMap<String, CardUse> {
    std::fs::read(path).ok().and_then(|r| serde_json::from_slice::<UsesFile>(crate::bom::strip_bytes(&r)).ok()).map(|f| f.cards).unwrap_or_default()
}

impl CardUses {
    pub fn none() -> Self {
        CardUses { path: None, state: Mutex::new(UsesState { file: UsesFile::default(), written_at: None, dirty: false }) }
    }

    /// The counts at `path` (kept from before when it reads).
    pub fn from_file(path: PathBuf) -> Self {
        let mut file = std::fs::read(&path).ok().and_then(|r| serde_json::from_slice::<UsesFile>(crate::bom::strip_bytes(&r)).ok()).unwrap_or_default();
        file.version = 1;
        if file.device_salt.len() != 32 {
            use rand::RngCore;
            let mut salt = [0u8; 16];
            rand::rngs::OsRng.fill_bytes(&mut salt);
            file.device_salt = hex::encode(salt);
        }
        CardUses { path: Some(path), state: Mutex::new(UsesState { file, written_at: None, dirty: false }) }
    }

    /// Count one admitted request for `holder_key` from `device` (its peer id); written to the file
    /// when the last write was [`USES_WRITE_EVERY_MS`] ago or more (the first at once).
    pub fn record(&self, holder_key: &str, device: &str, now_ms: u64) {
        use sha2::Digest;
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let salt = s.file.device_salt.clone();
        let u = s.file.cards.entry(holder_key.to_string()).or_default();
        u.total += 1;
        u.last_used_ms = now_ms;
        u.gone_since_ms = None;
        let today = now_ms / DAY_MS;
        match u.days.last_mut() {
            Some((d, n)) if *d == today => *n += 1,
            _ => u.days.push((today, 1)),
        }
        u.days.retain(|(d, _)| today.saturating_sub(*d) < 7);
        let h = hex::encode(&sha2::Sha256::digest(format!("{salt}\n{device}").as_bytes())[..8]);
        if !u.devices.contains(&h) {
            if u.devices.len() < MAX_DEVICES {
                u.devices.push(h);
            } else {
                u.devices_over = true;
            }
        }
        s.dirty = true;
        if s.written_at.is_none_or(|w| now_ms.saturating_sub(w) >= USES_WRITE_EVERY_MS) {
            self.write_locked(&mut s, now_ms);
        }
    }

    /// Keep only cards `table` lists; a cancelled or expired one's counts go 30 days after it was
    /// first seen so.
    pub fn prune(&self, table: &HolderTable, now_ms: u64) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let before = s.file.cards.clone();
        s.file.cards.retain(|k, u| match table.entry(k) {
            None => false,
            Some(e) if e.active && now_ms < e.expires_at => true,
            Some(_) => {
                let since = *u.gone_since_ms.get_or_insert(now_ms);
                now_ms.saturating_sub(since) < USES_KEEP_GONE_MS
            }
        });
        if s.file.cards != before {
            s.dirty = true;
        }
    }

    /// Write now if anything changed (at a stop).
    pub fn flush(&self, now_ms: u64) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.dirty {
            self.write_locked(&mut s, now_ms);
        }
    }

    /// The counts in memory.
    pub fn snapshot(&self) -> BTreeMap<String, CardUse> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).file.cards.clone()
    }

    fn write_locked(&self, s: &mut UsesState, now_ms: u64) {
        let Some(path) = &self.path else { return };
        let Ok(json) = serde_json::to_vec_pretty(&s.file) else { return };
        let tmp = path.with_extension("json.tmp");
        let written = (|| -> std::io::Result<()> {
            use std::io::Write;
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let _ = std::fs::remove_file(&tmp);
            let mut o = std::fs::OpenOptions::new();
            o.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                o.mode(0o600);
            }
            let mut f = o.open(&tmp)?;
            f.write_all(&json)?;
            f.sync_all()?;
            std::fs::rename(&tmp, path)
        })();
        match written {
            Ok(()) => {
                s.written_at = Some(now_ms);
                s.dirty = false;
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                tracing::warn!(error = %e, "card use counts not written");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uses_count_requests_days_and_devices_and_write_at_most_once_a_minute() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("card-uses.json");
        let u = CardUses::from_file(path.clone());
        let t = 1_800_000_000_000;
        u.record("k1", "12D3KooWa", t);
        assert!(path.exists(), "the first use is written at once");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        }
        u.record("k1", "12D3KooWa", t + 1);
        u.record("k1", "12D3KooWb", t + 2);
        assert_eq!(read_uses(&path)["k1"].total, 1, "not written again within the minute");
        u.flush(t + 3);
        let c = &read_uses(&path)["k1"];
        assert_eq!((c.total, c.devices.len(), c.week(t), c.last_used_ms), (3, 2, 3, t + 2));
        assert!(!std::fs::read_to_string(&path).unwrap().contains("12D3KooW"), "peer ids are not kept in clear");
        // Kept across a restart: the same device isn't counted twice.
        let again = CardUses::from_file(path.clone());
        again.record("k1", "12D3KooWa", t + DAY_MS);
        let c = &again.snapshot()["k1"];
        assert_eq!((c.total, c.devices.len(), c.days.len()), (4, 2, 2));
        assert_eq!(c.week(t + 8 * DAY_MS), 0, "older than a week");
    }
}
