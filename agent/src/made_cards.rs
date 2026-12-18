// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The cards this computer made, kept for the app's "My cards" list across restarts.
//!
//! A card is public and signed and holds no secret; what is kept is the card itself (needed to share
//! its link, file or QR code again) and when it was made. The file is the user's own (0600 on Unix),
//! and every entry is checked again when read: an entry whose signature doesn't check out, or that
//! another computer signed, is left out; a file that can't be read is set aside and the list starts
//! empty, saying so.
//!
//! **Version 2 (9 Dec 2026, holder cards).** A holder card's entry also keeps its `access`: the
//! card's public `holder_key`, its random `card_salt` (16 bytes, hex; not secret) and its status
//! (`active` or `cancelled`). The card's secret seed is **never** kept here: it is derived again
//! from this computer's `card-links.key` and the salt when its link is asked for (design D2). The
//! provider will read this file (read-only) to know which holder keys it accepts (step L4), so an
//! active holder card is never trimmed off the list: that would cancel it silently (D17). A
//! version-1 file reads as holding no holder cards and is written back as version 2.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use openhydra_network::card::{verify_card, Card, CardLink, HolderSecret, LinksKey, CARD_SALT_BYTES};

/// The most cards kept (the oldest public, group, cancelled or expired cards go first).
pub const MAX_MADE_CARDS: usize = 200;
/// The most holder cards that may be active (not cancelled, not expired) at once: making another
/// is refused, as trimming one would cancel it.
pub const MAX_ACTIVE_HOLDER_CARDS: usize = 200;
/// A card with less than this left is "expiring".
pub const EXPIRING_WITHIN_MS: u64 = 2 * 24 * 3600 * 1000;
/// The largest file read; anything bigger is treated as damaged.
pub const MAX_FILE_BYTES: u64 = 4 * 1024 * 1024;
/// The file's format version (2 since holder cards; 1 is still read).
const VERSION: u32 = 2;
/// The shortest card id accepted to name a holder card (its `holder_key`'s first characters).
pub const MIN_CARD_ID_CHARS: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Stored {
    version: u32,
    cards: Vec<StoredCard>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredCard {
    made_at_ms: u64,
    card: Card,
    /// A holder card's access entry; absent for public and group cards (and in version-1 files).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    access: Option<Access>,
}

/// Whether a holder card still opens its model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AccessStatus {
    Active,
    Cancelled,
    /// A status a newer build wrote: treated as cancelled (fail closed).
    #[serde(other)]
    Unknown,
}

/// A holder card's access entry, as kept in the file. Public values only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Access {
    /// The card's `holder_key` (64 lowercase hex): the public half of its key, and its id.
    pub holder_key: String,
    /// The card's salt (16 bytes as 32 lowercase hex), from which its seed is derived again.
    pub card_salt: String,
    pub status: AccessStatus,
    /// When it was cancelled (unix ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancelled_at_ms: Option<u64>,
}

impl Access {
    fn salt_bytes(&self) -> Option<[u8; CARD_SALT_BYTES]> {
        let mut out = [0u8; CARD_SALT_BYTES];
        (self.card_salt.len() == 2 * CARD_SALT_BYTES && self.card_salt.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
            .then(|| hex::decode_to_slice(&self.card_salt, &mut out).ok())
            .flatten()
            .map(|_| out)
    }

    fn is_active(&self) -> bool {
        self.status == AccessStatus::Active
    }
}

/// A holder card's access, as the app shows it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AccessView {
    /// The card's id as the app shows it: the first 8 characters of `holder_key`.
    pub card_id: String,
    pub holder_key: String,
    /// `active` or `cancelled`, as kept in the list.
    pub status: &'static str,
    pub cancelled_at_ms: Option<u64>,
    /// What My cards shows: `active`, `cancelled`, `expired` (not cancelled, past its expiry) or
    /// `paused` (active, but its model isn't shared with card holders now: D9; set by
    /// [`MadeCards::mark_paused`]).
    pub state: &'static str,
}

/// One card in the list.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MadeCard {
    pub model: String,
    /// `public`, `private` (a group card) or `holder`.
    pub kind: &'static str,
    /// The private group's public key (hex), for a private card.
    pub swarm: Option<String>,
    pub made_at_ms: u64,
    pub expires_at_ms: u64,
    /// `valid`, `expiring` (less than [`EXPIRING_WITHIN_MS`] left) or `expired`.
    pub status: &'static str,
    /// The card's link. **Empty for a holder card**: its link carries its key, which is never kept;
    /// it is made again on request ([`holder_link`]).
    pub magnet: String,
    /// A holder card's access.
    pub access: Option<AccessView>,
    pub card: Card,
    /// What the card states about its model that this computer no longer serves under that name
    /// (`description`, `fingerprint`, `source`, `tool_calling`: [`crate::card_drift::differences`]),
    /// set by [`MadeCards::mark_out_of_date`]. Left out when empty.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub out_of_date: Vec<&'static str>,
    /// What this computer serves now under the card's name, when the card is out of date (for the
    /// details: "the card says …; this computer now says …"). Left out otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub now: Option<crate::card_drift::ModelStatement>,
    /// This computer doesn't serve the card's model now: `engine_off` (no engine on this computer
    /// answered) or `model_missing` (engines answered, none has the model), once that has lasted
    /// ([`NotServingWatch`]). Set by [`MadeCards::mark_not_serving`]; left out otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub not_serving: Option<&'static str>,
}

/// The list as the app shows it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MadeCards {
    /// `ok`, or `damaged` (the file couldn't be read: set aside, the list starts empty).
    pub state: &'static str,
    pub note: Option<String>,
    /// Entries left out: a signature that doesn't check out, or another computer's card.
    pub skipped: usize,
    pub cards: Vec<MadeCard>,
}

impl MadeCards {
    /// Mark the active holder cards whose model `holder_scope(model)` says isn't shared with card
    /// holders now as `paused` (D9: they work again when it is).
    pub fn mark_paused(&mut self, holder_scope: impl Fn(&str) -> bool) {
        for c in &mut self.cards {
            if let Some(a) = c.access.as_mut().filter(|a| a.state == "active") {
                if !holder_scope(&c.model) {
                    a.state = "paused";
                }
            }
        }
    }
}

impl MadeCards {
    /// The model names of the cards that are still in use (not expired, not cancelled): the ones
    /// [`Self::mark_out_of_date`] looks at.
    pub fn live_models(&self) -> Vec<String> {
        let mut out: Vec<String> = self.cards.iter().filter(|c| live(c)).map(|c| c.model.clone()).collect();
        out.sort();
        out.dedup();
        out
    }

    /// Mark each card still in use whose statements about its model `now_of(model)` contradicts
    /// (cards contract, 11 Dec 2026 §4). `None` (the model isn't found now) marks nothing; an expired
    /// or cancelled card is never marked. Nothing is cancelled.
    pub fn mark_out_of_date(&mut self, now_of: impl Fn(&str) -> Option<crate::card_drift::ModelStatement>) {
        for c in &mut self.cards {
            let now = if live(c) { now_of(&c.model) } else { None };
            c.out_of_date = now.as_ref().map(|now| crate::card_drift::differences(&c.card, now)).unwrap_or_default();
            c.now = now.filter(|_| !c.out_of_date.is_empty());
        }
    }
}

impl MadeCards {
    /// Mark each card still in use whose model `not_serving(model)` says this computer doesn't serve
    /// now (run 3, 11 Dec: the tiles said "Active" with the engine stopped). An expired or cancelled
    /// card is never marked.
    pub fn mark_not_serving(&mut self, mut not_serving: impl FnMut(&str) -> Option<&'static str>) {
        for c in &mut self.cards {
            c.not_serving = if live(c) { not_serving(&c.model) } else { None };
        }
    }
}

/// Whether this computer serves a model now, from one look at its engines: `engines` that answered,
/// and whether one of them has the model (`found`). `None` = served.
pub fn serving_now(engines: usize, found: bool) -> Option<&'static str> {
    match (found, engines) {
        (true, _) => None,
        (false, 0) => Some("engine_off"),
        (false, _) => Some("model_missing"),
    }
}

/// How long a model must have been seen not served, over at least two looks, before its cards say
/// so. An engine the app has just started, or one too busy to answer one look, is a slow start, not a
/// card that doesn't work.
pub const NOT_SERVING_AFTER_MS: u64 = 30_000;

/// Since when each model has been seen not served, look after look (kept by the app for its run).
#[derive(Debug, Default)]
pub struct NotServingWatch {
    since: std::collections::HashMap<String, u64>,
}

impl NotServingWatch {
    /// One look at `model` at `now_ms` (`observed`: [`serving_now`]'s answer). Returns the reason to
    /// show, once the model has been seen not served for [`NOT_SERVING_AFTER_MS`] without a look in
    /// between that found it; a look that finds it starts the wait over.
    pub fn settle(&mut self, model: &str, observed: Option<&'static str>, now_ms: u64) -> Option<&'static str> {
        let Some(why) = observed else {
            self.since.remove(model);
            return None;
        };
        let first = *self.since.entry(model.to_string()).or_insert(now_ms);
        (now_ms.saturating_sub(first) >= NOT_SERVING_AFTER_MS).then_some(why)
    }
}

/// Not expired, and (a holder card) not cancelled.
fn live(c: &MadeCard) -> bool {
    c.status != "expired" && c.access.as_ref().is_none_or(|a| a.status == "active" && a.state != "expired")
}

/// The per-computer key holder links derive from: `card-links.key` beside the made-cards file
/// (`~/.openhydra/card-links.key`).
pub fn links_key_path(made_cards: &Path) -> PathBuf {
    made_cards.with_file_name("card-links.key")
}

/// Why the list can't be read (review 1, M2). Such a list is never set aside, replaced or written
/// over by a read or a write: only [`start_over`], on the user's word, moves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unreadable {
    /// It isn't a list this build can read (a hand edit, a half-written file).
    Damaged,
    /// A newer OpenHydra wrote it.
    Newer,
    /// It couldn't be opened or is too large.
    Io,
}

impl Unreadable {
    /// The state `read` reports: `damaged` or `newer`.
    pub fn state(self) -> &'static str {
        match self {
            Unreadable::Newer => "newer",
            _ => "damaged",
        }
    }

    /// What the app says.
    pub fn note(self) -> &'static str {
        match self {
            Unreadable::Newer => "Your list of cards was written by a newer version of OpenHydra. Update the app to see it. It was left as it is.",
            _ => "Your list of cards can't be read, so cards that work as a key made on this computer don't work until it is fixed. It was left as it is. Public and group cards still work.",
        }
    }

    /// What a change refused because of it says.
    pub fn refusal(self) -> String {
        match self {
            Unreadable::Newer => "Your list of cards was written by a newer version of OpenHydra, so this version can't change it. Update the app.".into(),
            _ => "Your list of cards can't be read, so it wasn't changed. Public and group cards you make still work, but aren't kept in My cards until the list is fixed or started over.".into(),
        }
    }
}

/// The entries in the file at `path` (none when there is no file). Never moves or changes the file.
fn load(path: &Path) -> Result<Vec<StoredCard>, Unreadable> {
    use std::io::Read;
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(_) => return Err(Unreadable::Io),
    };
    let mut raw = Vec::new();
    if file.take(MAX_FILE_BYTES + 1).read_to_end(&mut raw).is_err() || raw.len() as u64 > MAX_FILE_BYTES {
        return Err(Unreadable::Io);
    }
    let raw = crate::bom::strip_bytes(&raw);
    let version = serde_json::from_slice::<serde_json::Value>(raw).ok().and_then(|v| v.get("version")?.as_u64());
    if version.is_some_and(|v| v > u64::from(VERSION)) {
        return Err(Unreadable::Newer);
    }
    serde_json::from_slice::<Stored>(raw).ok().filter(|s| s.version == 1 || s.version == VERSION).map(|s| s.cards).ok_or(Unreadable::Damaged)
}

/// [`load`], its refusal as words.
fn load_strict(path: &Path) -> Result<Vec<StoredCard>, String> {
    load(path).map_err(Unreadable::refusal)
}

/// Start a new, empty list, on the user's word only (the app asks first, saying that cards that work
/// as a key made before stop working). The old file is kept beside it under a name no other start
/// over uses. Returns where it was kept, or `None` when there was no file.
pub fn start_over(path: &Path, now_ms: u64) -> Result<Option<PathBuf>, String> {
    let _lock = ListLock::acquire(path)?;
    if !path.exists() {
        return Ok(None);
    }
    let mut aside = path.as_os_str().to_owned();
    aside.push(format!(".unreadable-{now_ms}"));
    let aside = PathBuf::from(aside);
    std::fs::rename(path, &aside).map_err(|e| format!("Couldn't start a new list: {e}"))?;
    Ok(Some(aside))
}

/// Write `cards` to `path` (temp file, then rename), readable by this user only.
fn store(path: &Path, cards: &[StoredCard]) -> Result<(), String> {
    use std::io::Write;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("Couldn't keep the card in your list: {e}"))?;
    }
    let json = serde_json::to_vec_pretty(&Stored { version: VERSION, cards: cards.to_vec() }).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("tmp");
    let _ = std::fs::remove_file(&tmp);
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(&tmp).map_err(|e| format!("Couldn't keep the card in your list: {e}"))?;
    f.write_all(&json).and_then(|_| f.sync_all()).map_err(|e| format!("Couldn't keep the card in your list: {e}"))?;
    drop(f);
    std::fs::rename(&tmp, path).map_err(|e| format!("Couldn't keep the card in your list: {e}"))
}

/// A lock file beside the list, held while it is rewritten: the app and the command line
/// (`card export --holder`, `card cancel`) both write it.
struct ListLock(PathBuf);

impl ListLock {
    /// Wait (up to ~4 s) for the lock. One older than 30 s is a writer that died holding it: taken over.
    fn acquire(list: &Path) -> Result<Self, String> {
        let mut name = list.file_name().unwrap_or_default().to_owned();
        name.push(".lock");
        let lock = list.with_file_name(name);
        if let Some(dir) = lock.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        for _ in 0..200 {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&lock) {
                Ok(_) => return Ok(ListLock(lock)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let stale = std::fs::metadata(&lock)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| t.elapsed().ok())
                        .is_some_and(|age| age > std::time::Duration::from_secs(30));
                    if stale {
                        let _ = std::fs::remove_file(&lock);
                        continue;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => return Err(format!("Couldn't change your list of cards: {e}")),
            }
        }
        Err("Your list of cards is being changed by another window. Try again.".into())
    }
}

impl Drop for ListLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Whether `card`'s signature checks out (whatever its expiry), and, when `own` is given, it was
/// signed by that libp2p id.
fn genuine(card: &Card, own: Option<&str>) -> bool {
    verify_card(card, card.expires_at.saturating_sub(1)).is_ok() && own.is_none_or(|o| card.libp2p_peer_id == o)
}

/// A holder card's entry is whole: an access entry for its own key, with a good salt. A public or
/// group card has none.
fn consistent(e: &StoredCard) -> bool {
    match (&e.access, e.card.is_holder()) {
        (Some(a), true) => a.holder_key == e.card.holder_key && a.salt_bytes().is_some(),
        (None, false) => true,
        _ => false,
    }
}

/// An entry that must never be trimmed: a holder card that is active and not expired (trimming it
/// would cancel it). A paused one (its model isn't holder-only now) counts: it revives (D9).
fn protected(e: &StoredCard, now_ms: u64) -> bool {
    e.card.is_holder() && e.access.as_ref().is_some_and(Access::is_active) && now_ms < e.card.expires_at
}

/// Trim to [`MAX_MADE_CARDS`], oldest first, never a protected entry and never the newest (index 0).
fn trim(entries: &mut Vec<StoredCard>, now_ms: u64) {
    while entries.len() > MAX_MADE_CARDS {
        match (1..entries.len()).rev().find(|&i| !protected(&entries[i], now_ms)) {
            Some(i) => {
                entries.remove(i);
            }
            None => break,
        }
    }
}

fn status_at(expires_at: u64, now_ms: u64) -> &'static str {
    if now_ms >= expires_at {
        "expired"
    } else if expires_at - now_ms < EXPIRING_WITHIN_MS {
        "expiring"
    } else {
        "valid"
    }
}

fn card_id(holder_key: &str) -> String {
    holder_key.chars().take(MIN_CARD_ID_CHARS).collect()
}

fn view(entries: Vec<StoredCard>, own: Option<&str>, now_ms: u64) -> MadeCards {
    let total = entries.len();
    let cards: Vec<MadeCard> = entries
        .into_iter()
        .filter(|e| genuine(&e.card, own) && consistent(e))
        .filter_map(|e| {
            let holder = e.card.is_holder();
            let magnet = if holder { String::new() } else { e.card.to_magnet().ok()? };
            let private = !e.card.swarm_public_key.is_empty();
            let access = e.access.as_ref().map(|a| AccessView {
                card_id: card_id(&a.holder_key),
                holder_key: a.holder_key.clone(),
                status: if a.is_active() { "active" } else { "cancelled" },
                cancelled_at_ms: a.cancelled_at_ms,
                state: if !a.is_active() {
                    "cancelled"
                } else if now_ms >= e.card.expires_at {
                    "expired"
                } else {
                    "active"
                },
            });
            Some(MadeCard {
                model: e.card.model_id.clone(),
                kind: if holder { "holder" } else if private { "private" } else { "public" },
                swarm: private.then(|| e.card.swarm_public_key.clone()),
                made_at_ms: e.made_at_ms,
                expires_at_ms: e.card.expires_at,
                status: status_at(e.card.expires_at, now_ms),
                magnet,
                access,
                card: e.card,
                out_of_date: Vec::new(),
                now: None,
                not_serving: None,
            })
        })
        .collect();
    let skipped = total - cards.len();
    let note = (skipped > 0).then(|| {
        format!("{skipped} saved card{} left out: changed after it was made, or not made on this computer.", if skipped == 1 { " was" } else { "s were" })
    });
    MadeCards { state: "ok", note, skipped, cards }
}

/// The list at `path` (newest first), each entry checked; `own` is this computer's provider id
/// (libp2p) when known.
pub fn read(path: &Path, own: Option<&str>, now_ms: u64) -> MadeCards {
    match load(path) {
        Ok(entries) => view(entries, own, now_ms),
        Err(why) => MadeCards { state: why.state(), note: Some(why.note().to_string()), skipped: 0, cards: Vec::new() },
    }
}

/// Add a public or group card this computer just made (checked first). The same card again
/// replaces itself. A holder card is kept by [`record_holder`] only, when it is made; recording one
/// again here leaves its entry (and its access) as it is.
pub fn record(path: &Path, card: &Card, now_ms: u64) -> Result<(), String> {
    verify_card(card, now_ms).map_err(|e| format!("Not keeping a card that doesn't check out: {e}"))?;
    let _lock = ListLock::acquire(path)?;
    if card.is_holder() {
        let entries = load_strict(path)?;
        return if entries.iter().any(|e| e.card.signature == card.signature) {
            Ok(())
        } else {
            Err("A card that works as a key is kept when it is made, not afterwards.".into())
        };
    }
    // A list that can't be read is never replaced (review 1, M2).
    let mut entries = load_strict(path)?;
    entries.retain(|e| e.card.signature != card.signature);
    entries.insert(0, StoredCard { made_at_ms: now_ms, card: card.clone(), access: None });
    trim(&mut entries, now_ms);
    store(path, &entries)
}

/// A fresh random card salt.
pub fn new_card_salt() -> [u8; CARD_SALT_BYTES] {
    use rand::RngCore;
    let mut salt = [0u8; CARD_SALT_BYTES];
    rand::rngs::OsRng.fill_bytes(&mut salt);
    salt
}

/// The secret seed of the holder card made with `card_salt`, derived from this computer's
/// `card-links.key` (created on first use) — design D2. The file is this user's only, on Windows by
/// its access list too (Windows run 11 Dec, D5), made so before its first byte and when read.
pub fn derive_secret(links_key: &Path, card_salt: &[u8; CARD_SALT_BYTES]) -> Result<HolderSecret, String> {
    let key = LinksKey::load_or_create_with(links_key, &crate::file_access::restrict_to_user)?;
    Ok(HolderSecret::derive(key.as_bytes(), card_salt))
}

/// Keep a holder card this computer just made, with its salt, as `active`. Refused when
/// [`MAX_ACTIVE_HOLDER_CARDS`] are already active (the card must then not be handed out), or when
/// the list can't be read (starting it over would cancel the cards in it).
pub fn record_holder(path: &Path, card: &Card, card_salt: &[u8; CARD_SALT_BYTES], now_ms: u64) -> Result<(), String> {
    verify_card(card, now_ms).map_err(|e| format!("Not keeping a card that doesn't check out: {e}"))?;
    if !card.is_holder() {
        return Err("Not a card that works as a key.".into());
    }
    let _lock = ListLock::acquire(path)?;
    let mut entries = load_strict(path)?;
    if entries.iter().any(|e| e.card.holder_key == card.holder_key) {
        return Err("This card is already in your list.".into());
    }
    let active = entries.iter().filter(|e| protected(e, now_ms)).count();
    if active >= MAX_ACTIVE_HOLDER_CARDS {
        return Err(format!(
            "You have {active} cards that work as keys, the most there can be at once. Cancel one you no longer need, then make this card again."
        ));
    }
    let access = Access { holder_key: card.holder_key.clone(), card_salt: hex::encode(card_salt), status: AccessStatus::Active, cancelled_at_ms: None };
    entries.insert(0, StoredCard { made_at_ms: now_ms, card: card.clone(), access: Some(access) });
    trim(&mut entries, now_ms);
    store(path, &entries)
}

/// The index of the holder card named by `id` (its `holder_key`, or at least its first
/// [`MIN_CARD_ID_CHARS`] characters, naming one card only).
fn find_holder(entries: &[StoredCard], id: &str) -> Result<usize, String> {
    let id = id.trim().to_ascii_lowercase();
    if id.len() < MIN_CARD_ID_CHARS || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("A card id is at least {MIN_CARD_ID_CHARS} characters of 0-9 and a-f, as My cards shows it."));
    }
    let hits: Vec<usize> = entries.iter().enumerate().filter(|(_, e)| e.card.is_holder() && e.card.holder_key.starts_with(&id)).map(|(i, _)| i).collect();
    match hits.as_slice() {
        [i] => Ok(*i),
        [] => Err("No card that works as a key has that id in your list.".into()),
        _ => Err("More than one card starts with that id. Give more of it.".into()),
    }
}

/// Cancel the holder card `id` for good: from then on its link opens nothing (once the provider
/// reads the list, about a second). Cancelling one already cancelled changes nothing. Returns the
/// list after and the card's model.
pub fn cancel(path: &Path, id: &str, own: Option<&str>, now_ms: u64) -> Result<(MadeCards, String), String> {
    let _lock = ListLock::acquire(path)?;
    let mut entries = load_strict(path)?;
    let i = find_holder(&entries, id)?;
    if !consistent(&entries[i]) {
        return Err("That card's entry in your list is damaged.".into());
    }
    let model = entries[i].card.model_id.clone();
    let access = entries[i].access.as_mut().expect("consistent holder entry has access");
    if access.status != AccessStatus::Cancelled {
        access.status = AccessStatus::Cancelled;
        access.cancelled_at_ms = Some(now_ms);
        store(path, &entries)?;
    }
    Ok((view(entries, own, now_ms), model))
}

/// The link of the holder card `id`, with its key, made again from this computer's
/// `card-links.key` and the card's salt. Refused for a cancelled card, an expired one, or when the
/// key can't be made again (the card-links key changed): the card itself still works then.
pub fn holder_link(path: &Path, links_key: &Path, id: &str, own: Option<&str>, now_ms: u64) -> Result<CardLink, String> {
    let entries = load_strict(path)?;
    let e = &entries[find_holder(&entries, id)?];
    if !genuine(&e.card, own) || !consistent(e) {
        return Err("That card's entry in your list doesn't check out.".into());
    }
    let access = e.access.as_ref().expect("consistent holder entry has access");
    if !access.is_active() {
        return Err("This card was cancelled. Its link no longer works.".into());
    }
    if now_ms >= e.card.expires_at {
        return Err("This card has expired. Make a new one.".into());
    }
    let salt = access.salt_bytes().expect("consistent holder entry has a salt");
    let secret = derive_secret(links_key, &salt)?;
    if secret.public_key_hex() != e.card.holder_key {
        return Err("This card's link can't be shown again on this computer (its card-links key changed). The card still works; to send it again, make a new card and cancel this one.".into());
    }
    Ok(CardLink { card: e.card.clone(), holder_secret: Some(secret) })
}

/// Remove the card for `model` signed at `signed_at` from the list (the card itself still works
/// until it expires). A holder card that is still active is not removed: removing it would cancel
/// it, so it is cancelled first ([`cancel`]). Returns the list after.
pub fn forget(path: &Path, model: &str, signed_at: u64, own: Option<&str>, now_ms: u64) -> Result<MadeCards, String> {
    let _lock = ListLock::acquire(path)?;
    let entries = load_strict(path)?;
    let matches = |e: &StoredCard| e.card.model_id == model && e.card.signed_at == signed_at;
    if entries.iter().any(|e| matches(e) && protected(e, now_ms)) {
        return Err("This card works as a key and is still active. Cancel it first.".into());
    }
    let before = entries.len();
    let kept: Vec<StoredCard> = entries.into_iter().filter(|e| !matches(e)).collect();
    if kept.len() != before {
        store(path, &kept)?;
    }
    Ok(view(kept, own, now_ms))
}

/// The holder keys the provider will accept, from the list at `path` (step L4 reads it this way):
/// `(holder_key, model, expires_at_ms, active)` for each whole, genuine holder entry signed by
/// `own`. A list that can't be read gives none (fail closed). Not used by this build yet.
pub fn holder_access_table(path: &Path, own: &str) -> Vec<(String, String, u64, bool)> {
    load_strict(path)
        .unwrap_or_default()
        .into_iter()
        .filter(|e| e.card.is_holder() && consistent(e) && genuine(&e.card, Some(own)))
        .map(|e| {
            let active = e.access.as_ref().is_some_and(Access::is_active);
            (e.card.holder_key, e.card.model_id, e.card.expires_at, active)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use openhydra_network::card::sign_card;

    /// Windows run 11 Dec, D5: the card-links key is this user's only, made so by the same step as
    /// the identity keys and settings (`file_access::restrict_to_user`: on Windows the access list,
    /// on Unix 0600), on creation and on every read; under a permissive umask too.
    #[test]
    fn the_card_links_key_is_owner_only() {
        let src = include_str!("made_cards.rs");
        let body = &src[src.find("pub fn derive_secret(").unwrap()..];
        let body = &body[..body.find("\n}\n").unwrap()];
        assert!(body.contains("LinksKey::load_or_create_with(links_key, &crate::file_access::restrict_to_user)?"), "{body}");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir = tempfile::tempdir().unwrap();
            let key = links_key_path(&dir.path().join("made-cards.json"));
            // SAFETY: umask only changes this process's file-creation mask; restored below.
            let old = unsafe { libc::umask(0o002) };
            let a = derive_secret(&key, &[1u8; CARD_SALT_BYTES]).map(|s| s.public_key_hex());
            unsafe { libc::umask(old) };
            let a = a.unwrap();
            assert_eq!(std::fs::metadata(&key).unwrap().permissions().mode() & 0o777, 0o600);
            std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o640)).unwrap();
            assert_eq!(derive_secret(&key, &[1u8; CARD_SALT_BYTES]).unwrap().public_key_hex(), a, "the same key, read back");
            assert_eq!(std::fs::metadata(&key).unwrap().permissions().mode() & 0o777, 0o600, "tightened when read");
        }
    }

    fn card(id: &openhydra_network::identity::Identity, model: &str, now: u64, ttl_secs: u64, swarm: Option<String>) -> Card {
        let detected = crate::adapter::DetectedModel {
            engine_ref: model.into(), canonical_id: String::new(), family: String::new(), params: String::new(),
            quant: String::new(), size_bytes: 0, weight_digest: String::new(),
            tool_calling: Default::default(),
            decision: Default::default(),
        };
        sign_card(crate::cards::build_card(&detected, model, &id.openhydra_peer_id, now, ttl_secs, openhydra_network::card::PricingMode::Reciprocal, None, swarm), &id.keypair).unwrap()
    }

    fn me(dir: &Path, name: &str) -> openhydra_network::identity::Identity {
        openhydra_network::identity::Identity::load_or_create(&dir.join(name)).unwrap()
    }

    /// A card for `model` stating a digest, signed by `id`.
    fn card_with(id: &openhydra_network::identity::Identity, model: &str, now: u64, digest: &str, holder: Option<&HolderSecret>) -> Card {
        let detected = crate::adapter::DetectedModel {
            engine_ref: model.into(), canonical_id: "qwen2/0.5b/q4_k_m/abc".into(), family: String::new(), params: String::new(),
            quant: String::new(), size_bytes: 0, weight_digest: digest.into(), tool_calling: Default::default(),
            decision: Default::default(),
        };
        let mut c = crate::cards::build_card(&detected, model, &id.openhydra_peer_id, now, 30 * 24 * 3600, openhydra_network::card::PricingMode::Reciprocal, None, None);
        if let Some(h) = holder {
            c.holder_key = h.public_key_hex();
        }
        sign_card(c, &id.keypair).unwrap()
    }

    #[test]
    fn item7_cards_whose_model_changed_are_marked_out_of_date_only_while_in_use() {
        use crate::card_drift::ModelStatement;
        const H1: &str = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
        const H2: &str = "sha256:2222222222222222222222222222222222222222222222222222222222222222";
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("made-cards.json");
        let id = me(dir.path(), "p.key");
        let own = id.libp2p_peer_id.to_string();
        let now = 1_800_000_000_000;
        let public = card_with(&id, "a-model", now, H1, None);
        record(&path, &public, now).unwrap();
        let (salt, salt2) = (new_card_salt(), new_card_salt());
        let key = dir.path().join("card-links.key");
        let holder = card_with(&id, "b-model", now, H1, Some(&derive_secret(&key, &salt).unwrap()));
        record_holder(&path, &holder, &salt, now).unwrap();
        let cancelled = card_with(&id, "b-model", now + 5, H1, Some(&derive_secret(&key, &salt2).unwrap()));
        record_holder(&path, &cancelled, &salt2, now + 5).unwrap();
        cancel(&path, &cancelled.holder_key, Some(&own), now + 6).unwrap();
        let changed = |_: &str| Some(ModelStatement { weight_hash: H2.into(), ..Default::default() });
        let mut l = read(&path, Some(&own), now + 10);
        assert_eq!(l.live_models(), ["a-model", "b-model"]);
        l.mark_out_of_date(changed);
        let by = |l: &MadeCards, sig: &str| l.cards.iter().find(|c| c.card.signature == sig).unwrap().out_of_date.clone();
        assert_eq!(by(&l, &public.signature), vec!["fingerprint"], "a public card");
        assert_eq!(by(&l, &holder.signature), vec!["fingerprint"], "a key card");
        assert!(by(&l, &cancelled.signature).is_empty(), "a cancelled card is never marked");
        let json = serde_json::to_value(&l).unwrap();
        assert_eq!(json["cards"].as_array().unwrap().iter().filter(|c| c.get("out_of_date").is_some()).count(), 2, "left out when empty");
        assert_eq!(json["cards"].as_array().unwrap().iter().filter(|c| c.get("now").is_some()).count(), 2, "what it is now, only beside a mark");
        assert_eq!(l.cards.iter().find(|c| c.card.signature == public.signature).unwrap().now.as_ref().unwrap().weight_hash, H2);
        // Missing information: the model isn't found now, or nothing about it is known.
        let mut l = read(&path, Some(&own), now + 10);
        l.mark_out_of_date(|_| None);
        assert!(l.cards.iter().all(|c| c.out_of_date.is_empty()));
        l.mark_out_of_date(|_| Some(ModelStatement::default()));
        assert!(l.cards.iter().all(|c| c.out_of_date.is_empty()));
        // The same files: nothing marked.
        l.mark_out_of_date(|_| Some(ModelStatement { weight_hash: H1.into(), canonical_id: "qwen2/0.5b/q4_k_m/abc".into(), ..Default::default() }));
        assert!(l.cards.iter().all(|c| c.out_of_date.is_empty()));
        // Expired: never marked.
        let mut gone = read(&path, Some(&own), now + 31 * 24 * 3600 * 1000);
        assert!(gone.live_models().is_empty());
        gone.mark_out_of_date(changed);
        assert!(gone.cards.iter().all(|c| c.out_of_date.is_empty()));
    }

    /// Run 3 (11 Dec, defect 2): a card whose model this computer doesn't serve now (its engine is
    /// stopped, or no longer has the model) is marked, once that has lasted [`NOT_SERVING_AFTER_MS`]
    /// over two looks, so a slow start is never called "not working".
    #[test]
    fn run3_cards_whose_model_isnt_served_now_are_marked_after_it_lasts() {
        assert_eq!(serving_now(0, false), Some("engine_off"), "no engine answered");
        assert_eq!(serving_now(2, false), Some("model_missing"), "engines answered, none has it");
        assert_eq!(serving_now(1, true), None);
        assert_eq!(serving_now(0, true), None, "found is found");

        let mut w = NotServingWatch::default();
        let t = 1_800_000_000_000;
        assert_eq!(w.settle("m", Some("engine_off"), t), None, "seen once: could be a slow start");
        assert_eq!(w.settle("m", Some("engine_off"), t + NOT_SERVING_AFTER_MS - 1), None);
        assert_eq!(w.settle("m", Some("model_missing"), t + NOT_SERVING_AFTER_MS), Some("model_missing"), "lasted: the latest reason");
        assert_eq!(w.settle("other", Some("engine_off"), t + NOT_SERVING_AFTER_MS), None, "per model");
        assert_eq!(w.settle("m", None, t + NOT_SERVING_AFTER_MS + 1), None, "served again");
        assert_eq!(w.settle("m", Some("engine_off"), t + NOT_SERVING_AFTER_MS + 2), None, "and the wait starts over");

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("made-cards.json");
        let id = me(dir.path(), "p.key");
        let own = id.libp2p_peer_id.to_string();
        let now = 1_800_000_000_000;
        let public = card_with(&id, "a-model", now, "", None);
        record(&path, &public, now).unwrap();
        let salt = new_card_salt();
        let holder = card_with(&id, "b-model", now, "", Some(&derive_secret(&dir.path().join("card-links.key"), &salt).unwrap()));
        record_holder(&path, &holder, &salt, now).unwrap();
        let mut l = read(&path, Some(&own), now + 10);
        l.mark_not_serving(|m| (m == "b-model").then_some("engine_off"));
        let by = |l: &MadeCards, sig: &str| l.cards.iter().find(|c| c.card.signature == sig).unwrap().not_serving;
        assert_eq!(by(&l, &holder.signature), Some("engine_off"), "a key card");
        assert_eq!(by(&l, &public.signature), None);
        let json = serde_json::to_value(&l).unwrap();
        assert_eq!(json["cards"].as_array().unwrap().iter().filter(|c| c.get("not_serving").is_some()).count(), 1, "left out when served");
        // Expired: never marked.
        let mut gone = read(&path, Some(&own), now + 31 * 24 * 3600 * 1000);
        gone.mark_not_serving(|_| Some("engine_off"));
        assert!(gone.cards.iter().all(|c| c.not_serving.is_none()));
    }

    #[test]
    fn cards_are_kept_newest_first_with_their_status() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("made-cards.json");
        let id = me(dir.path(), "p.key");
        let own = id.libp2p_peer_id.to_string();
        let now = 1_800_000_000_000;
        assert_eq!(read(&path, Some(&own), now), MadeCards { state: "ok", note: None, skipped: 0, cards: vec![] }, "no file yet");
        let a = card(&id, "a-model", now, 30 * 24 * 3600, None);
        let b = card(&id, "b-model", now, 24 * 3600, Some("ab".repeat(32)));
        record(&path, &a, now).unwrap();
        record(&path, &b, now + 1).unwrap();
        record(&path, &b, now + 2).unwrap();
        let l = read(&path, Some(&own), now + 3);
        assert_eq!(l.cards.iter().map(|c| c.model.as_str()).collect::<Vec<_>>(), ["b-model", "a-model"], "the same card once");
        assert_eq!((l.cards[0].kind, l.cards[0].status, l.cards[0].swarm.as_deref()), ("private", "expiring", Some("ab".repeat(32).as_str())));
        assert_eq!((l.cards[1].kind, l.cards[1].status), ("public", "valid"));
        assert!(l.cards[1].magnet.starts_with("openhydra:"));
        let later = read(&path, Some(&own), now + 2 * 24 * 3600 * 1000);
        assert_eq!(later.cards[0].status, "expired", "an expired card is still listed");
        // Kept across a restart: a plain read of the file.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600, "this user's only");
        }
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(!raw.contains("PRIVATE") && !raw.contains("secret"), "holds the public card only");
        // Forget one.
        let after = forget(&path, "a-model", a.signed_at, Some(&own), now).unwrap();
        assert_eq!(after.cards.len(), 1);
        assert_eq!(read(&path, Some(&own), now).cards.len(), 1);
        assert_eq!(forget(&path, "nope", 1, Some(&own), now).unwrap().cards.len(), 1, "unknown: unchanged");
    }

    #[test]
    fn a_changed_or_foreign_card_is_left_out_and_a_damaged_file_set_aside() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("made-cards.json");
        let id = me(dir.path(), "p.key");
        let other = me(dir.path(), "o.key");
        let now = 1_800_000_000_000;
        record(&path, &card(&id, "mine", now, 3600, None), now).unwrap();
        record(&path, &card(&other, "theirs", now, 3600, None), now).unwrap();
        // Change a kept card by hand: its signature no longer checks out.
        let raw = std::fs::read_to_string(&path).unwrap().replace("\"mine\"", "\"m1ne\"");
        std::fs::write(&path, raw).unwrap();
        let l = read(&path, Some(&id.libp2p_peer_id.to_string()), now);
        assert!(l.cards.is_empty());
        assert_eq!(l.skipped, 2);
        assert!(l.note.unwrap().contains("2 saved cards were left out"));
        assert_eq!(read(&path, None, now).cards.len(), 1, "another computer's card checks out, only the own-id test drops it");
        // A file that isn't one: reported, never moved or replaced (review 1, M2).
        std::fs::write(&path, "{ not json").unwrap();
        let l = read(&path, None, now);
        assert_eq!(l.state, "damaged");
        assert!(path.exists(), "left where it is");
        assert!(record(&path, &card(&id, "fresh", now, 3600, None), now).is_err(), "not replaced by an export");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ not json");
        // Only starting over (the user's word) moves it.
        let kept = start_over(&path, now).unwrap().unwrap();
        assert!(kept.exists() && !path.exists());
        record(&path, &card(&id, "fresh", now, 3600, None), now).unwrap();
        assert_eq!(read(&path, None, now).cards.len(), 1);
        // A card that doesn't check out is never kept.
        let mut bad = card(&id, "bad", now, 3600, None);
        bad.model_id = "changed".into();
        assert!(record(&path, &bad, now).is_err());
    }

    // ── Version 2: holder cards (9 Dec 2026) ──

    fn holder(id: &openhydra_network::identity::Identity, model: &str, now: u64, ttl_secs: u64, links_key: &Path) -> (Card, [u8; 16]) {
        let salt = new_card_salt();
        let secret = derive_secret(links_key, &salt).unwrap();
        let detected = crate::adapter::DetectedModel {
            engine_ref: model.into(), canonical_id: String::new(), family: String::new(), params: String::new(),
            quant: String::new(), size_bytes: 0, weight_digest: String::new(),
            tool_calling: Default::default(),
            decision: Default::default(),
        };
        let mut c = crate::cards::build_card(&detected, model, &id.openhydra_peer_id, now, ttl_secs, openhydra_network::card::PricingMode::Reciprocal, None, None);
        c.holder_key = secret.public_key_hex();
        (sign_card(c, &id.keypair).unwrap(), salt)
    }

    #[test]
    fn a_version_1_file_still_reads_and_is_written_back_as_version_2() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("made-cards.json");
        let id = me(dir.path(), "p.key");
        let now = 1_800_000_000_000;
        let c = card(&id, "old-model", now, 3600, None);
        let v1 = serde_json::json!({ "version": 1, "cards": [{ "made_at_ms": now, "card": c }] });
        std::fs::write(&path, serde_json::to_vec_pretty(&v1).unwrap()).unwrap();
        let l = read(&path, Some(&id.libp2p_peer_id.to_string()), now);
        assert_eq!(l.state, "ok");
        assert_eq!((l.cards.len(), l.cards[0].kind, l.cards[0].access.is_none()), (1, "public", true));
        record(&path, &card(&id, "new-model", now, 3600, None), now).unwrap();
        let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(raw["version"], 2);
        assert_eq!(read(&path, None, now).cards.len(), 2, "the old entry is kept");
    }

    #[test]
    fn a_holder_card_is_kept_with_its_salt_never_its_seed_and_cancels_for_good() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("made-cards.json");
        let key = links_key_path(&path);
        let id = me(dir.path(), "p.key");
        let own = id.libp2p_peer_id.to_string();
        let now = 1_800_000_000_000;
        let (c, salt) = holder(&id, "qwen2.5:0.5b", now, 30 * 24 * 3600, &key);
        record_holder(&path, &c, &salt, now).unwrap();
        assert!(record_holder(&path, &c, &salt, now).is_err(), "kept once");
        // The app's own record call after an export leaves it as it is.
        record(&path, &c, now).unwrap();
        let l = read(&path, Some(&own), now);
        assert_eq!(l.cards.len(), 1);
        let m = &l.cards[0];
        assert_eq!((m.kind, m.magnet.as_str()), ("holder", ""), "no link is kept for a holder card");
        let a = m.access.as_ref().unwrap();
        assert_eq!((a.status, a.card_id.as_str(), a.holder_key.as_str()), ("active", &c.holder_key[..8], c.holder_key.as_str()));
        assert_eq!(a.state, "active");
        let mut paused = read(&path, Some(&own), now);
        paused.mark_paused(|_| false);
        assert_eq!(paused.cards[0].access.as_ref().unwrap().state, "paused", "its model isn't holder-only now");
        let mut kept = read(&path, Some(&own), now);
        kept.mark_paused(|_| true);
        assert_eq!(kept.cards[0].access.as_ref().unwrap().state, "active");
        assert_eq!(read(&path, Some(&own), c.expires_at).cards[0].access.as_ref().unwrap().state, "expired");
        // The link is made again, with the card's own key.
        let link = holder_link(&path, &key, &c.holder_key[..8], Some(&own), now).unwrap();
        assert_eq!(link.key_state(), openhydra_network::card::HolderKeyState::Present);
        let magnet = link.to_magnet().unwrap();
        let back = openhydra_network::card::CardLink::from_magnet(&magnet).unwrap();
        assert_eq!(back.card, c);
        // The seed is nowhere in the list file (nor its key file's bytes).
        let raw = std::fs::read_to_string(&path).unwrap();
        let secret = derive_secret(&key, &salt).unwrap();
        let seed_b64 = magnet_secret(&magnet);
        assert!(!raw.contains(&seed_b64) && !raw.contains("holder_secret"), "the seed must never be kept");
        assert!(!raw.contains(&hex::encode(std::fs::read(&key).unwrap())), "nor the card-links key");
        assert!(raw.contains(&hex::encode(salt)), "the salt is kept");
        assert_eq!(secret.public_key_hex(), c.holder_key);
        // A card that works as a key can't be taken off the list while active.
        assert!(forget(&path, "qwen2.5:0.5b", c.signed_at, Some(&own), now).is_err());
        // Cancel: for good, once; again changes nothing.
        let (after, model) = cancel(&path, &c.holder_key, Some(&own), now + 5).unwrap();
        assert_eq!(model, "qwen2.5:0.5b");
        assert_eq!(after.cards[0].access.as_ref().unwrap().status, "cancelled");
        let mut after_paused = after.clone();
        after_paused.mark_paused(|_| false);
        assert_eq!(after_paused.cards[0].access.as_ref().unwrap().state, "cancelled", "a cancelled card is never paused");
        let (again, _) = cancel(&path, &c.holder_key[..10], Some(&own), now + 99).unwrap();
        assert_eq!(again.cards[0].access.as_ref().unwrap().cancelled_at_ms, Some(now + 5), "cancel is idempotent");
        let err = holder_link(&path, &key, &c.holder_key, Some(&own), now).unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert_eq!(holder_access_table(&path, &own), vec![(c.holder_key.clone(), "qwen2.5:0.5b".to_string(), c.expires_at, false)]);
        // Once cancelled it may be removed.
        assert!(forget(&path, "qwen2.5:0.5b", c.signed_at, Some(&own), now).unwrap().cards.is_empty());
        // Bad ids.
        assert!(cancel(&path, "abc", Some(&own), now).is_err());
        assert!(cancel(&path, "ffffffffffff", Some(&own), now).is_err());
    }

    fn magnet_secret(magnet: &str) -> String {
        use base64::Engine;
        let buf = base64::engine::general_purpose::URL_SAFE.decode(magnet.strip_prefix("openhydra:card:").unwrap()).unwrap();
        let v: ciborium_like::Value = ciborium_like::from(&buf);
        v.0
    }

    /// The holder_secret text of a link, found without a CBOR crate in this one: it is the only
    /// 43-character base64url text after the field name.
    mod ciborium_like {
        pub struct Value(pub String);
        pub fn from(buf: &[u8]) -> Value {
            let name = b"holder_secret";
            let at = buf.windows(name.len()).position(|w| w == name).expect("the link carries holder_secret") + name.len();
            // CBOR text header for 43 bytes: 0x78 0x2b.
            assert_eq!(&buf[at..at + 2], &[0x78, 43]);
            Value(String::from_utf8(buf[at + 2..at + 2 + 43].to_vec()).unwrap())
        }
    }

    #[test]
    fn trimming_never_drops_an_active_holder_card() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("made-cards.json");
        let key = links_key_path(&path);
        let id = me(dir.path(), "p.key");
        let own = id.libp2p_peer_id.to_string();
        let now = 1_800_000_000_000;
        let (h, salt) = holder(&id, "kept", now, 30 * 24 * 3600, &key);
        record_holder(&path, &h, &salt, now).unwrap();
        // Fill the list past its size with public cards, written in one go, then one more by record.
        let mut entries = load(&path).unwrap();
        for i in 0..MAX_MADE_CARDS {
            entries.insert(0, StoredCard { made_at_ms: now + 1 + i as u64, card: card(&id, &format!("m{i}"), now, 3600, None), access: None });
        }
        store(&path, &entries).unwrap();
        record(&path, &card(&id, "last", now, 3600, None), now + 999).unwrap();
        let l = read(&path, Some(&own), now + 1000);
        assert_eq!(l.cards.len(), MAX_MADE_CARDS);
        assert!(l.cards.iter().any(|c| c.model == "kept" && c.kind == "holder"), "the oldest entry is an active holder card: never trimmed");
        assert_eq!(l.cards[0].model, "last");
        assert!(!l.cards.iter().any(|c| c.model == "m0"), "the oldest public card went instead");
    }

    #[test]
    fn the_201st_active_holder_card_is_refused_and_a_damaged_list_is_never_started_over() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("made-cards.json");
        let key = links_key_path(&path);
        let id = me(dir.path(), "p.key");
        let now = 1_800_000_000_000;
        let mut entries = Vec::new();
        for i in 0..MAX_ACTIVE_HOLDER_CARDS {
            let (c, salt) = holder(&id, &format!("h{i}"), now, 3600, &key);
            entries.push(StoredCard { made_at_ms: now, card: c.clone(), access: Some(Access { holder_key: c.holder_key.clone(), card_salt: hex::encode(salt), status: AccessStatus::Active, cancelled_at_ms: None }) });
        }
        store(&path, &entries).unwrap();
        let (extra, salt) = holder(&id, "one-more", now, 7200, &key);
        let err = record_holder(&path, &extra, &salt, now).unwrap_err();
        assert!(err.contains("Cancel one"), "{err}");
        // Once one has expired there is room.
        assert!(record_holder(&path, &extra, &salt, now + 3600 * 1000).is_ok());
        // A damaged list: refused, and left where it is.
        std::fs::write(&path, "{ damaged").unwrap();
        let (c, salt) = holder(&id, "x", now, 3600, &key);
        assert!(record_holder(&path, &c, &salt, now).is_err());
        assert!(cancel(&path, &c.holder_key, None, now).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ damaged", "never set aside or started over by a holder write");
        assert!(holder_access_table(&path, &id.libp2p_peer_id.to_string()).is_empty(), "fail closed");
    }

    #[test]
    fn a_changed_links_key_or_a_tampered_entry_never_yields_a_wrong_link() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("made-cards.json");
        let key = links_key_path(&path);
        let id = me(dir.path(), "p.key");
        let now = 1_800_000_000_000;
        let (c, salt) = holder(&id, "m", now, 3600, &key);
        record_holder(&path, &c, &salt, now).unwrap();
        // Another card-links key: the link can't be made again, and says why.
        std::fs::remove_file(&key).unwrap();
        let err = holder_link(&path, &key, &c.holder_key, None, now).unwrap_err();
        assert!(err.contains("can't be shown again"), "{err}");
        // An entry whose access names another key is left out of the list.
        let raw = std::fs::read_to_string(&path).unwrap();
        let other = "ab".repeat(32);
        let tampered = raw.replacen(&format!("\"holder_key\": \"{}\",\n        \"card_salt\"", c.holder_key), &format!("\"holder_key\": \"{other}\",\n        \"card_salt\""), 1);
        assert_ne!(raw, tampered, "the access entry was found");
        std::fs::write(&path, tampered).unwrap();
        assert_eq!(read(&path, None, now).skipped, 1);
    }

    /// Review 1, M2: a list that can't be read (damaged, half written, or a newer version) is never
    /// set aside or replaced by viewing it, an export, removing a card, or a holder change; the
    /// holder cards in it keep their entry, and the app says plainly what happened.
    #[test]
    fn an_unreadable_list_is_never_moved_or_replaced_except_by_starting_over() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("made-cards.json");
        let key = links_key_path(&path);
        let id = me(dir.path(), "p.key");
        let own = id.libp2p_peer_id.to_string();
        let now = 1_800_000_000_000;
        let (h, salt) = holder(&id, "kept", now, 3600, &key);
        record_holder(&path, &h, &salt, now).unwrap();
        let good = std::fs::read_to_string(&path).unwrap();
        let newer = good.replacen("\"version\": 2", "\"version\": 3", 1);
        assert_ne!(newer, good);
        let half = good[..good.len() / 2].to_string();
        for (what, body, state) in [("newer", newer.as_str(), "newer"), ("half written", half.as_str(), "damaged"), ("damaged", "{ not json", "damaged")] {
            std::fs::write(&path, body).unwrap();
            let l = read(&path, Some(&own), now);
            assert_eq!(l.state, state, "{what}");
            let note = l.note.unwrap();
            assert!(!note.contains("still work.") || note.contains("Public and group cards still work"), "{what}: never says holder cards still work: {note}");
            let (c, _) = holder(&id, "other", now, 3600, &key);
            assert!(record(&path, &card(&id, "pub", now, 3600, None), now).is_err(), "{what}: export");
            assert!(forget(&path, "kept", h.signed_at, Some(&own), now).is_err(), "{what}: forget");
            assert!(record_holder(&path, &c, &salt, now).is_err(), "{what}: holder export");
            assert!(cancel(&path, &h.holder_key, Some(&own), now).is_err(), "{what}: cancel");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), body, "{what}: left exactly as it was");
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().contains("made-cards.json.")).count(), 0, "{what}: nothing set aside");
        }
        // Back to the good file: the holder card is there and accepted again.
        std::fs::write(&path, &good).unwrap();
        assert_eq!(holder_access_table(&path, &own).len(), 1);
    }
}

