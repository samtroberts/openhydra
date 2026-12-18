// Copyright 2026 OpenHydra
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
//
//! Which models a provider shares (announces + serves), as an **explicit, durable policy** rather
//! than a launch-time allowlist.
//!
//! The old model was `Option<HashSet<String>>` where an *empty* set meant "share everything" — a
//! sentinel that made "share nothing" unrepresentable and conflated "the operator hasn't chosen"
//! with "share all". [`SharePolicy`] replaces it with explicit intent:
//!
//! * [`ShareMode::All`] — share every model the engine currently exposes, **including models that
//!   appear later** (the desktop's "Share everything" master switch).
//! * [`ShareMode::List`] — share **exactly** the engine-handles in `models`; a model not listed is
//!   neither announced nor served, and a newly-detected model stays off until explicitly added.
//!
//! The policy is serialized to `~/.openhydra/share-policy.json` (owned by the agent, written by the
//! desktop on toggle) and hot-reloaded by the running provider — so a user can change what they
//! share at any time without restarting the node. This module is the single definition shared by
//! the agent binary and the desktop (which path-depends on the agent crate as a library).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};
use std::time::SystemTime;

use crate::adapter::normalize_engine_ref;

/// The policy key for a model as an older build may have written it. Policies are keyed by the
/// engine's own id (the string the provider resolves a request to). The one exception is a legacy
/// llama.cpp entry: builds before F5 keyed it by its `-m` file (`/home/u/models/X.gguf`), which the
/// adapter now reports as `X`, so a `.gguf` key is folded to that handle. Nothing else is rewritten:
/// a vLLM model served from a directory (`/data/models/Qwen2.5-7B`) keeps that id, because that is
/// the id its engine reports and the provider checks.
fn migrate_key(key: &str) -> String {
    if key.len() >= 5 && key.as_bytes()[key.len() - 5..].eq_ignore_ascii_case(b".gguf") {
        normalize_engine_ref(key)
    } else {
        key.to_string()
    }
}

/// How a provider decides which detected models to share.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShareMode {
    /// Share every model the engine exposes now or in the future.
    All,
    /// Share only the explicitly-listed engine handles (see [`SharePolicy::models`]). The default
    /// for an unpopulated status view (a gateway, or a provider before its first announce) — it
    /// pairs with an empty list to read honestly as "nothing shared yet".
    #[default]
    List,
}

/// How **far** a shared model reaches (M1 — orthogonal to [`ShareMode`], which decides *which*
/// models are shared). Only [`Scope::Global`] reaches the public DHT / marketplace, and only with
/// recorded consent — see [`SharePolicy::announce_globally`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    /// Loopback only — this machine's gateway. Never announced globally. (Full loopback-serve
    /// enforcement is later; M1 gates the global announce.)
    Device,
    /// The operator's trust domain — LAN/mDNS today, cross-network in M4. **Not** on the global
    /// marketplace. The privacy-first default the desktop preselects for a newly-shared model.
    Private,
    /// Announced to the global DHT / marketplace. **Always requires a recorded consent** — a
    /// per-model [`SharePolicy::global_consent`] entry, or (for a default-Global model) the
    /// policy-level [`SharePolicy::default_global_consent`]. There is no un-consented global path.
    Global,
    /// "Only people who hold a card" (cards-access design §2.6, 9 Dec 2026): this machine, the groups
    /// the model is **explicitly** bound to in [`SharePolicy::swarms`] (an unbound holder model
    /// serves no group; see [`HOLDER_NO_GROUP`]), and whoever presents a valid holder card's proof
    /// (checked by the provider, step L4). Never announced anywhere. A model named as uncensored
    /// needs [`SharePolicy::uncensored_consent`] for it, as for Global (decision D10). Can't be set
    /// by remote control ([`Scope::from_remote`], decision D11). An older build reads `"holder"` as
    /// [`Scope::Unknown`] (so as Private); the sentinel binding then keeps it from every group.
    Holder,
    /// An unrecognised scope string from a forward/typo'd file. Deserialises here (via
    /// `#[serde(other)]`) instead of failing the *whole* policy closed, and is treated as **not
    /// globally announced** (safe) — so one stray character can't silently un-share everything.
    #[serde(other)]
    Unknown,
}

fn default_version() -> u32 {
    1
}

/// Rank a scope by how restrictive it is (higher = stricter): `Global` 0 < `Private`/`Unknown` 1 <
/// `Holder` 2 < `Device` 3. `Unknown` ranks with `Private` (fail-closed — an unrecognised scope is at
/// least swarm-gated). `Holder` is stricter than `Private`: an unrecognised name can never carry a
/// valid holder proof for itself, and it reaches only explicitly bound groups.
fn scope_rank(s: Scope) -> u8 {
    match s {
        Scope::Global => 0,
        Scope::Private | Scope::Unknown => 1,
        Scope::Holder => 2,
        Scope::Device => 3,
    }
}

impl Scope {
    /// The scope a remote-control command (`REMOTE_SCOPE_SET`) may set: `global`, `private` or
    /// `device`. Anything else, `holder` included (decision D11: holder cards are made on the rig
    /// itself), is `None` and refused.
    pub fn from_remote(s: &str) -> Option<Scope> {
        match s {
            "global" => Some(Scope::Global),
            "private" => Some(Scope::Private),
            "device" => Some(Scope::Device),
            _ => None,
        }
    }
}

/// The "no group" binding (64 zeros) written in [`SharePolicy::swarms`] for a holder model bound to
/// no group (decision D23). An older build reads `"holder"` as Private and would otherwise serve the
/// model to every group the rig owns; with this binding it serves nobody. This build never treats
/// it as a group, and no real group key can be all zeros (those bytes are a small-order point,
/// which no Ed25519 key pair's public half ever is).
pub const HOLDER_NO_GROUP: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// The stricter of two scopes (used to fold a policy down to its most-restrictive reach).
fn stricter(a: Scope, b: Scope) -> Scope {
    if scope_rank(b) > scope_rank(a) {
        b
    } else {
        a
    }
}

/// The reach of a shared model with no explicit [`SharePolicy::scopes`] entry. Serde-defaults to
/// `Global` **on purpose**: a pre-scope (v1) policy file had no scope concept and announced every
/// shared model globally, so reading one back must keep doing exactly that — upgrading the binary
/// must never silently un-share a user's models. The desktop writes `Private` here once it owns the
/// scope UI, which flips new/unset models to private-by-default from that point on.
fn default_scope() -> Scope {
    Scope::Global
}

/// The schema version new policies are written at. Bumped to 3 for consent-hardening: a pre-3
/// file is migrated on [`SharePolicy::load`] (its grandfathered-Global announce set is preserved
/// by materialising a consent record — never silently un-shared). The serde default for a
/// *missing* `version` field stays `1` ([`default_version`]) so an old/unversioned file is still
/// recognised as pre-3 and migrated.
const CURRENT_VERSION: u32 = 3;

/// A wall-clock consent timestamp (unix ms) for a config-derived global consent recorded **now** —
/// an explicit `--share-models` / `share_all()` opt-in this invocation. A real, orderable marker;
/// never `0`. (Migration-*inherited* consent uses [`MIGRATION_CONSENT_TS`] instead, so it doesn't
/// churn across restarts — see [`SharePolicy::migrate_consent`].)
fn consent_ts() -> u64 {
    SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(1)
}

/// Sentinel consent timestamp (unix ms) for a **migration-inherited** global consent. A legacy
/// pre-hardening file expressed the operator's opt-in without ever recording a time, so migration
/// stamps a stable, deterministic marker rather than `SystemTime::now()` — which would churn on
/// every restart of a file that's never persisted back (`load()` migrates in memory only; a headless
/// node re-migrates each start — Finding 3). `1` = "epoch+1ms": non-zero, orderable **before** any
/// real consent, so the audit trail reads it as "inherited, pre-v3" rather than a fabricated moment.
const MIGRATION_CONSENT_TS: u64 = 1;

/// A provider's model-sharing policy. Serializes to e.g.
/// `{"version":1,"mode":"list","models":["qwen3-coder:30b-a3b-q8_0"]}`.
///
/// `models` is meaningful only in [`ShareMode::List`]; it is ignored (and conventionally empty) in
/// [`ShareMode::All`]. A `BTreeSet` gives deterministic serialization (stable diffs + testable
/// output) and free de-duplication.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SharePolicy {
    /// Schema version, so the shape can evolve without silently misreading old files.
    #[serde(default = "default_version")]
    pub version: u32,
    pub mode: ShareMode,
    /// The explicit allowlist for [`ShareMode::List`]. Empty in [`ShareMode::All`].
    #[serde(default)]
    pub models: BTreeSet<String>,
    /// Per-model reach (M1). A shared model absent here uses [`Self::default_scope`]. Keyed by the
    /// clean engine handle (migrated like [`Self::models`]).
    #[serde(default)]
    pub scopes: BTreeMap<String, Scope>,
    /// Reach for a shared model with no explicit [`Self::scopes`] entry. Serde-defaults to `Global`
    /// so a pre-scope policy keeps announcing exactly what it did; the desktop writes `Private` here
    /// to make new/unset models private-by-default.
    #[serde(default = "default_scope")]
    pub default_scope: Scope,
    /// Per-model consent timestamps (unix ms) recorded when the operator confirms Global publish.
    /// An **explicit** [`Scope::Global`] announces globally only with a matching entry here
    /// (fail-closed). Keyed by clean handle.
    #[serde(default)]
    pub global_consent: BTreeMap<String, u64>,
    /// Policy-level consent (unix ms) to announce every **default-Global** model globally —
    /// including models added later. This is what a "share everything globally" choice (or the
    /// migration of a legacy default-Global policy) records, so a model reaching global discovery
    /// via [`Self::default_scope`] `== Global` still has a recorded consent. `None` ⇒ default-Global
    /// models are **not** announced (fail-closed). See [`Self::announce_globally`].
    #[serde(default)]
    pub default_global_consent: Option<u64>,
    /// M5: may an owner-authorised remote-control device (a `CAP_CONTROL` swarm member) flip one of
    /// this rig's shared models to **Global** (public/marketplace exposure) via `REMOTE_SCOPE_SET`?
    /// Remote control can always make a shared model *more* private regardless; this gates only the
    /// public-exposure direction. Defaults **on**: the real authorisation is the deliberate act of
    /// issuing a `CAP_CONTROL` credential (nobody can remote-control a rig until the owner does), and
    /// this is a secondary lock a cautious owner can switch **off** to forbid remote publishing
    /// entirely. A pre-M5 policy file (no field) reads as `true`.
    #[serde(default = "default_allow_remote_publish")]
    pub allow_remote_publish: bool,
    /// Which swarms may reach each Private model: model handle → the hex group public keys of the
    /// swarms it is shared with. A model with no entry (or an empty set) is open to a member of any
    /// swarm this rig owns, which is how every Private model behaved before this field existed, so
    /// an older file keeps its meaning. Keyed by clean handle, like [`Self::scopes`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub swarms: BTreeMap<String, BTreeSet<String>>,
    /// Credentials v2 (2 Dec 2026): the teams a Private model is shared with, model handle → team
    /// names. A model with an entry is served only to a credential naming one of them (the
    /// credential's signed `teams` claim); no entry, no team check.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub teams: BTreeMap<String, BTreeSet<String>>,
    /// The operator's agreement (unix ms) to share a model whose name says it is uncensored or
    /// abliterated ([`is_uncensored_name`]) with everyone. Without an entry such a model never
    /// reaches everyone: [`Self::scope_of`] reads its Global scope as Device (this machine only), so
    /// it is neither announced nor served to strangers, whatever the mode or the other consents
    /// say. Kept when the model is unshared or re-scoped, so it is asked once per model. The desktop
    /// records it only after its own native confirmation (`save_share_policy`). Keyed by handle.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub uncensored_consent: BTreeMap<String, u64>,
    /// Source links the sharer typed for a model (model-source-link design §3.3, S11): engine
    /// handle → link (`hf:org/repo@rev`, `ollama:ns/model@tag`, `hf-ollama:org/repo@tag`). Read
    /// through [`Self::source_of`], which ignores anything that isn't a link this build reads. An
    /// older app ignores the field (and drops it if it rewrites the file). Keyed by handle.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sources: BTreeMap<String, String>,
    /// While Discover adds a model to an engine that names it itself (LM Studio): the models this
    /// computer had before. Any other is shared with nobody, so the new one can't be announced, by
    /// "Share everything" or an old entry, before it is known and kept to this computer
    /// ([`Self::hold_new_models`], [`Self::release_new_models`]). `None`: nothing is being added.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hold_new: Option<BTreeSet<String>>,
    /// Shared models their engine has named otherwise since: the name they were shared under → the
    /// engine's name for them now. The network and cards go on using the first
    /// ([`crate::provider::PublicNames`]); LM Studio, asked for it, would answer with any version of
    /// the model (Windows run 17 Dec 2026). Written by [`Self::release_new_models`].
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub renamed: BTreeMap<String, String>,
    /// The detected models the engine reports as decision models only
    /// ([`crate::adapter::decision_only`], 18 Dec 2026): shared with nobody, whatever the mode or the
    /// entries above say, until OpenHydra can ask them their way. Set by the running provider from
    /// each detection ([`PolicyWatcher::set_decision_only`]); never read from or written to the
    /// file, so the sharing choices saved for these models stay exactly as they were.
    #[serde(skip)]
    pub decision_only: BTreeSet<String>,
}

/// Whether a model's name says it is uncensored: it contains "abliterat" (abliterated,
/// abliteration), "uncensor" or "decensor", in any case. Deliberately only what the name says: a
/// model with its refusals removed under a name that hides it is not caught (nothing on this
/// machine can tell), and a name that merely mentions the words is asked about too (the safe way to
/// be wrong).
pub fn is_uncensored_name(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    ["abliterat", "uncensor", "decensor"].iter().any(|w| l.contains(w))
}

/// Serde default for [`SharePolicy::allow_remote_publish`] — see that field.
fn default_allow_remote_publish() -> bool {
    true
}

impl Default for SharePolicy {
    /// The headless default when nothing is configured: share everything (preserves the historical
    /// `--share-models`-absent behavior).
    fn default() -> Self {
        Self::share_all()
    }
}

impl SharePolicy {
    /// Share every detected model (now and future). Headless "share everything" — the operator's
    /// explicit config IS their consent, so it carries a policy-level global consent (announces).
    pub fn share_all() -> Self {
        Self {
            version: CURRENT_VERSION,
            mode: ShareMode::All,
            models: BTreeSet::new(),
            scopes: BTreeMap::new(),
            default_scope: default_scope(),
            global_consent: BTreeMap::new(),
            default_global_consent: Some(consent_ts()),
            allow_remote_publish: default_allow_remote_publish(),
            swarms: BTreeMap::new(),
            teams: BTreeMap::new(),
            uncensored_consent: BTreeMap::new(),
            sources: BTreeMap::new(),
            hold_new: None,
            renamed: BTreeMap::new(),
            decision_only: BTreeSet::new(),
        }
    }

    /// Share **no** models (mode `list`, empty). The fail-closed state: what a corrupt policy or a
    /// poisoned lock resolves to, so a sharing control never silently *widens* to share-all.
    pub fn share_nothing() -> Self {
        Self {
            version: CURRENT_VERSION,
            mode: ShareMode::List,
            models: BTreeSet::new(),
            scopes: BTreeMap::new(),
            default_scope: default_scope(),
            global_consent: BTreeMap::new(),
            default_global_consent: None,
            allow_remote_publish: default_allow_remote_publish(),
            swarms: BTreeMap::new(),
            teams: BTreeMap::new(),
            uncensored_consent: BTreeMap::new(),
            sources: BTreeMap::new(),
            hold_new: None,
            renamed: BTreeMap::new(),
            decision_only: BTreeSet::new(),
        }
    }

    /// Share exactly the given engine handles. Duplicates collapse; order is irrelevant.
    pub fn share_list<I, S>(models: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            version: CURRENT_VERSION,
            mode: ShareMode::List,
            models: models.into_iter().map(Into::into).collect(),
            scopes: BTreeMap::new(),
            default_scope: default_scope(),
            global_consent: BTreeMap::new(),
            default_global_consent: None,
            allow_remote_publish: default_allow_remote_publish(),
            swarms: BTreeMap::new(),
            teams: BTreeMap::new(),
            uncensored_consent: BTreeMap::new(),
            sources: BTreeMap::new(),
            hold_new: None,
            renamed: BTreeMap::new(),
            decision_only: BTreeSet::new(),
        }
    }

    /// Migrate a legacy `--share-models` list into a policy: an **empty** list historically meant
    /// "share everything" ([`ShareMode::All`]); a non-empty list becomes an explicit
    /// [`ShareMode::List`]. Keeps existing CLI/settings behavior identical across the upgrade.
    pub fn from_legacy_list<I, S>(models: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        // Normalise here too: a legacy `settings.shared_models` may key a llama.cpp model by its
        // absolute `-m` path, which no longer matches the clean handle the adapter now advertises.
        let set: BTreeSet<String> =
            models.into_iter().map(|m| migrate_key(&m.into())).collect();
        if set.is_empty() {
            Self::share_all()
        } else {
            // An explicit `--share-models` list is the operator's opt-in → carries a policy-level
            // global consent so the listed models keep announcing (default-Global) under the
            // consent-required rule, same as before hardening.
            Self {
                version: CURRENT_VERSION,
                mode: ShareMode::List,
                models: set,
                scopes: BTreeMap::new(),
                default_scope: default_scope(),
                global_consent: BTreeMap::new(),
                default_global_consent: Some(consent_ts()),
            allow_remote_publish: default_allow_remote_publish(),
            swarms: BTreeMap::new(),
            teams: BTreeMap::new(),
            uncensored_consent: BTreeMap::new(),
            sources: BTreeMap::new(),
            hold_new: None,
            renamed: BTreeMap::new(),
            decision_only: BTreeSet::new(),
            }
        }
    }

    /// Migrate legacy llama.cpp keys (see [`migrate_key`]). Older policy files — and legacy
    /// `settings.shared_models` — may key a llama.cpp model by its `-m` file
    /// (`/home/user/models/X.gguf`); the adapter now reports the clean handle (`X`), so without this a
    /// previously-shared model would silently stop matching and un-share until the user re-toggled
    /// it. Idempotent; a no-op in `all` mode.
    fn normalize_models(&mut self) {
        if self.mode == ShareMode::List {
            self.models = self.models.iter().map(|m| migrate_key(m)).collect();
        }
        // The scope/consent maps are keyed by the same model handle, so migrate them too — a
        // future path-keyed entry would otherwise stop matching the clean advertised handle.
        if !self.scopes.is_empty() {
            self.scopes =
                self.scopes.iter().map(|(k, v)| (migrate_key(k), *v)).collect();
        }
        if !self.global_consent.is_empty() {
            self.global_consent =
                self.global_consent.iter().map(|(k, v)| (migrate_key(k), *v)).collect();
        }
        if !self.uncensored_consent.is_empty() {
            self.uncensored_consent =
                self.uncensored_consent.iter().map(|(k, v)| (migrate_key(k), *v)).collect();
        }
        if !self.sources.is_empty() {
            self.sources = self.sources.iter().map(|(k, v)| (migrate_key(k), v.clone())).collect();
        }
        if !self.swarms.is_empty() {
            self.swarms = self
                .swarms
                .iter()
                .map(|(k, v)| (migrate_key(k), v.iter().map(|pk| pk.to_ascii_lowercase()).collect()))
                .collect();
        }
    }

    /// The reach of `engine_ref`: its explicit [`Self::scopes`] entry, or [`Self::default_scope`].
    /// (Only meaningful for a shared model; the caller pairs this with [`Self::is_shared`].)
    /// An uncensored model ([`is_uncensored_name`]) whose reach is Global without the operator's
    /// [`Self::uncensored_consent`] reads as [`Scope::Device`]: not announced, not served to anyone
    /// but this machine, until the operator agrees.
    /// The same holds for [`Scope::Holder`] (decision D10: strangers holding a card can send it
    /// anything).
    pub fn scope_of(&self, engine_ref: &str) -> Scope {
        let s = self.written_scope(engine_ref);
        if matches!(s, Scope::Global | Scope::Holder) && self.needs_uncensored_consent(engine_ref) {
            Scope::Device
        } else {
            s
        }
    }

    /// Whether `engine_ref` is shared, named as uncensored, set to reach strangers (Global or
    /// Holder) and still lacks the operator's agreement: its scope reads Device until then, and a
    /// name the gate doesn't recognise could be an alias for it.
    pub fn unagreed_uncensored(&self, engine_ref: &str) -> bool {
        self.is_shared(engine_ref)
            && self.needs_uncensored_consent(engine_ref)
            && matches!(self.written_scope(engine_ref), Scope::Global | Scope::Holder)
    }

    /// Whether `engine_ref` is named as uncensored and the operator hasn't agreed to share it with
    /// everyone yet.
    pub fn needs_uncensored_consent(&self, engine_ref: &str) -> bool {
        self.named_uncensored(engine_ref) && !self.uncensored_consent.contains_key(engine_ref)
    }

    /// Whether `engine_ref` is named as uncensored ([`is_uncensored_name`]), by itself or by the
    /// source kept for it (17 Dec 2026): an engine may name a model after its file, while only its
    /// repository's name says it is uncensored.
    pub fn named_uncensored(&self, engine_ref: &str) -> bool {
        is_uncensored_name(engine_ref) || self.sources.get(engine_ref).is_some_and(|l| is_uncensored_name(l))
    }

    /// The STRICTEST reach across the whole policy — `default_scope` and every per-model entry.
    /// Used as the fail-closed scope for a serve whose `model_ref` is not a recognised announced
    /// handle (M4 review HIGH): in `All` mode `is_shared` says yes to any ref, but such a ref could
    /// be an alias the engine resolves to *any* shared model — including the strictest — so it must
    /// be gated at least as strictly as the strictest model this node shares. Strictness order:
    /// `Device` > `Private`/`Unknown` > `Global`. An all-`Global` policy stays `Global` (no
    /// regression for a purely-public node); one private model makes an unknown alias require a
    /// credential.
    pub fn strictest_scope(&self) -> Scope {
        let mut strictest = self.default_scope;
        for (m, s) in &self.scopes {
            let s = if matches!(s, Scope::Global | Scope::Holder) && self.needs_uncensored_consent(m) { Scope::Device } else { *s };
            strictest = stricter(strictest, s);
        }
        strictest
    }

    /// The swarms `engine_ref` is bound to, or `None` when it is open to every swarm this rig owns
    /// (no entry, or an empty set, for a Private model). The [`HOLDER_NO_GROUP`] binding is never a
    /// swarm: a set holding it yields its real swarms only (possibly none). A [`Scope::Holder`]
    /// model reaches only explicitly bound swarms, so it is never `None` (decision D6).
    pub fn swarms_of(&self, engine_ref: &str) -> Option<BTreeSet<String>> {
        let key = self.version_of(engine_ref).unwrap_or(engine_ref);
        let raw = self.swarms.get(key).filter(|s| !s.is_empty());
        let holder = self.written_scope(engine_ref) == Scope::Holder;
        match raw {
            Some(set) => Some(set.iter().filter(|k| k.as_str() != HOLDER_NO_GROUP).cloned().collect()),
            None if holder => Some(BTreeSet::new()),
            None => None,
        }
    }

    /// The real groups a model is bound to (the [`HOLDER_NO_GROUP`] binding left out), for display.
    pub fn bound_groups(&self, engine_ref: &str) -> BTreeSet<String> {
        let key = self.version_of(engine_ref).unwrap_or(engine_ref);
        self.swarms.get(key).map(|s| s.iter().filter(|k| k.as_str() != HOLDER_NO_GROUP).cloned().collect()).unwrap_or_default()
    }

    /// Keep the [`HOLDER_NO_GROUP`] binding where it belongs (decision D23): a holder model with no
    /// real group gets it; any other model loses it (its real bindings stay). Call before writing a
    /// policy whose scopes changed. Idempotent.
    pub fn normalize_holder_bindings(&mut self) {
        self.no_holder_default();
        let holders: BTreeSet<String> = self.scopes.iter().filter(|(_, s)| **s == Scope::Holder).map(|(m, _)| m.clone()).collect();
        for m in &holders {
            if self.bound_groups(m).is_empty() {
                self.swarms.insert(m.clone(), BTreeSet::from([HOLDER_NO_GROUP.to_string()]));
            }
        }
        for (m, set) in self.swarms.iter_mut() {
            if !holders.contains(m) || set.len() > 1 {
                set.remove(HOLDER_NO_GROUP);
            }
        }
        self.swarms.retain(|_, set| !set.is_empty());
    }

    /// Review 1 (L1): a `default_scope` of `holder` becomes `device` (fail closed): holder is chosen
    /// per model, with its question and its "no group" binding, never for every model at once.
    pub fn no_holder_default(&mut self) {
        if self.default_scope == Scope::Holder {
            self.default_scope = Scope::Device;
        }
    }

    /// Review 1 (L3): whether a remote-control command moving a model from `current` to `target`
    /// widens who may use it (then it needs the owner's `allow_remote_publish`): to Global, or to any
    /// scope less strict than the current one (holder → private opens it to every owned group).
    pub fn remote_change_widens(current: Scope, target: Scope) -> bool {
        target == Scope::Global || scope_rank(target) < scope_rank(current)
    }

    /// The model a name `<base>@<version>` is a version of, when nothing was chosen for the name itself
    /// and something was for `<base>` (its reach, groups or teams). LM Studio names a model's versions
    /// so, and renames a model by itself when a second version arrives (Windows run 17 Dec 2026): the
    /// versions then reach nobody beyond what was chosen for the base ([`Self::written_scope`],
    /// [`Self::swarms_of`], [`Self::teams_of`], [`Self::announce_globally`]), until something is
    /// chosen for them. Which of them holds the file the base was chosen for isn't known here.
    pub fn version_of<'a>(&self, engine_ref: &'a str) -> Option<&'a str> {
        let (base, version) = engine_ref.split_once('@')?;
        let chosen = |m: &str| self.scopes.contains_key(m) || self.swarms.contains_key(m) || self.teams.contains_key(m);
        let own = chosen(engine_ref) || self.models.contains(engine_ref) || self.global_consent.contains_key(engine_ref) || self.uncensored_consent.contains_key(engine_ref);
        // A model renamed through [`Self::release_new_models`] has its base's choices moved to it.
        let moved = self.renamed.values().any(|now| now == engine_ref);
        (!base.is_empty() && !version.is_empty() && !own && !moved && chosen(base)).then_some(base)
    }

    /// The policy as the app's pages read it: each of `names` that is a version of a model something
    /// was chosen for ([`Self::version_of`]) with what it has from that model written out as its own
    /// entries, since the pages read a model's reach from those. Not for writing: a page's save goes
    /// through [`Self::drop_shown_versions`].
    pub fn with_versions_shown<'a>(&self, names: impl IntoIterator<Item = &'a str>) -> SharePolicy {
        let mut out = self.clone();
        for n in names {
            let Some((scope, swarms, teams)) = self.shown_version(n) else { continue };
            if let Some(s) = scope {
                out.scopes.insert(n.to_string(), s);
            }
            if let Some(g) = swarms {
                out.swarms.insert(n.to_string(), g);
            }
            if let Some(t) = teams {
                out.teams.insert(n.to_string(), t);
            }
        }
        out
    }

    /// What [`Self::with_versions_shown`] writes out for `name`: its scope (when it isn't the
    /// default), groups and teams.
    #[allow(clippy::type_complexity)]
    fn shown_version(&self, name: &str) -> Option<(Option<Scope>, Option<BTreeSet<String>>, Option<BTreeSet<String>>)> {
        let base = self.version_of(name)?;
        let s = self.written_scope(name);
        let bound = matches!(s, Scope::Private | Scope::Holder);
        Some(((s != self.default_scope).then_some(s), self.swarms.get(base).filter(|_| bound).cloned(), self.teams.get(base).filter(|_| bound).cloned()))
    }

    /// A page sent back what [`Self::with_versions_shown`] wrote out, unchanged: those entries go
    /// again, so the versions go on following their base (`prev`, the file) until a choice is made for
    /// them. One the page changed, or a version it shares by name or agrees about, is a choice: kept.
    pub fn drop_shown_versions(&mut self, prev: &SharePolicy) {
        let named: BTreeSet<String> = self.scopes.keys().chain(self.swarms.keys()).chain(self.teams.keys()).cloned().collect();
        for n in named {
            let Some((scope, swarms, teams)) = prev.shown_version(&n) else { continue };
            let chosen = (self.mode == ShareMode::List && self.models.contains(&n)) || self.global_consent.contains_key(&n) || self.uncensored_consent.contains_key(&n);
            if !chosen && self.scopes.get(&n).copied() == scope && self.swarms.get(&n) == swarms.as_ref() && self.teams.get(&n) == teams.as_ref() {
                self.scopes.remove(&n);
                self.swarms.remove(&n);
                self.teams.remove(&n);
            }
        }
    }

    /// Of `names` (an engine's names now), those that are versions of a model something was chosen
    /// for, or that was shared in a list, with nothing chosen for themselves: version → that model.
    /// For the pages to say so: in a list such a version isn't shared.
    pub fn versions_among<'a>(&self, names: impl IntoIterator<Item = &'a str>) -> BTreeMap<String, String> {
        names
            .into_iter()
            .filter_map(|n| {
                let base = self.version_of(n).or_else(|| n.split_once('@').map(|(b, _)| b).filter(|b| self.mode == ShareMode::List && self.models.contains(*b) && !self.models.contains(n) && !self.scopes.contains_key(n)))?;
                Some((n.to_string(), base.to_string()))
            })
            .collect()
    }

    /// The scope `engine_ref` has as written (its entry or the default), before the uncensored rule.
    /// A version of a model something was chosen for ([`Self::version_of`]) has the stricter of the
    /// default and the base's.
    pub fn written_scope(&self, engine_ref: &str) -> Scope {
        if let Some(base) = self.version_of(engine_ref) {
            let default = if self.default_scope == Scope::Holder { Scope::Device } else { self.default_scope };
            return stricter(default, self.written_scope(base));
        }
        let s = self.scopes.get(engine_ref).copied().unwrap_or(self.default_scope);
        if s == Scope::Holder && !self.scopes.contains_key(engine_ref) {
            Scope::Device
        } else {
            s
        }
    }

    /// Read the policy at `path`, change it with `f`, and write it, holding the policy's lock file:
    /// every writer that reads first (the provider's remote control, the app's source and share
    /// saves) uses it, so none writes back a stale copy over another's change (review 1, M3).
    pub fn update(path: &Path, f: impl FnOnce(&mut SharePolicy)) -> std::io::Result<Self> {
        let _lock = PolicyLock::acquire(path)?;
        let mut policy = Self::load(path)?;
        f(&mut policy);
        policy.normalize_holder_bindings();
        policy.write_atomic(path)?;
        Ok(policy)
    }

    /// Write `self` to `path` holding the policy's lock file (see [`Self::update`]).
    pub fn write_locked(&self, path: &Path) -> std::io::Result<()> {
        let _lock = PolicyLock::acquire(path)?;
        self.write_atomic(path)
    }

    /// The source link the sharer typed for `engine_ref`, when it is one this build reads.
    pub fn source_of(&self, engine_ref: &str) -> Option<&str> {
        self.sources
            .get(engine_ref)
            .map(String::as_str)
            .filter(|l| openhydra_network::source_link::parse(l).is_some())
    }

    /// The teams `engine_ref` is limited to, or `None` (no team check).
    pub fn teams_of(&self, engine_ref: &str) -> Option<&BTreeSet<String>> {
        self.teams.get(self.version_of(engine_ref).unwrap_or(engine_ref)).filter(|t| !t.is_empty())
    }

    /// Whether any model is limited to teams (then a name the gate doesn't recognise is refused to a
    /// caller, as it could be an alias for one of them).
    pub fn any_teams(&self) -> bool {
        self.teams.values().any(|t| !t.is_empty())
    }

    /// The swarms that may reach a name the gate doesn't recognise (see [`Self::strictest_scope`]):
    /// such a name could be an alias for any bound model, so only a swarm every binding allows may
    /// pass. `None` when nothing is bound (any owned swarm, as before); `Some` of the intersection
    /// otherwise, which may be empty (then no member passes, only this machine).
    pub fn strictest_swarms(&self) -> Option<BTreeSet<String>> {
        let mut bound = self.swarms.values().filter(|s| !s.is_empty());
        let first = bound.next()?.clone();
        Some(bound.fold(first, |acc, s| acc.intersection(s).cloned().collect()))
    }

    /// Whether `engine_ref` should be announced to the **global** discovery (DHT / marketplace).
    /// True only when the model is shared, its scope resolves to [`Scope::Global`], and Global
    /// publish is consented. Consent rule (fail-closed):
    /// * an **explicit** `Global` (set via the desktop's scope control) needs a matching
    ///   [`Self::global_consent`] entry — a hand-edited `scope:"global"` with no consent is NOT
    ///   announced;
    /// * a model that is Global via [`Self::default_scope`] (no explicit entry) needs the
    ///   policy-level [`Self::default_global_consent`] — with no record it is NOT announced. There
    ///   is **no un-consented global path**; a pre-hardening file keeps its behaviour because
    ///   [`Self::load`] materialises the record on migration (never silently un-shares).
    pub fn announce_globally(&self, engine_ref: &str) -> bool {
        if !self.is_shared(engine_ref) || self.scope_of(engine_ref) != Scope::Global {
            return false;
        }
        if let Some(base) = self.version_of(engine_ref) {
            // A version reaches everyone only where its base would: the base's consent too.
            return self.default_global_consent.is_some() && (!self.scopes.contains_key(base) || self.global_consent.contains_key(base));
        }
        if self.scopes.contains_key(engine_ref) {
            // Explicit Global → needs a matching per-model consent.
            self.global_consent.contains_key(engine_ref)
        } else {
            // Global via `default_scope` → needs the policy-level consent. NO grandfather: a
            // default-Global model with no `default_global_consent` is NOT announced (fail-closed).
            // Legacy behaviour is preserved instead by [`Self::load`] materialising the record.
            self.default_global_consent.is_some()
        }
    }

    /// Whether `engine_ref` (a detected model's engine handle — the exact string a consumer sends
    /// as `ServeRequest.model_ref`) is shared under this policy. This is the single decision both
    /// the announce filter and the serve gate consult.
    pub fn is_shared(&self, engine_ref: &str) -> bool {
        // An empty `engine_ref` is never a real model handle → never shared, in either mode.
        if engine_ref.is_empty() || self.hold_new.as_ref().is_some_and(|known| !known.contains(engine_ref)) {
            return false;
        }
        // A decision model doesn't chat, and every way out of this computer is a chat: not shared.
        if self.decision_only.contains(engine_ref) {
            return false;
        }
        match self.mode {
            ShareMode::All => true,
            ShareMode::List => self.models.contains(engine_ref),
        }
    }

    /// Parse a policy from a JSON file. Errors on a missing file (`NotFound`) or malformed JSON
    /// (`InvalidData`) — the caller decides the fallback (the running provider keeps its previous
    /// in-memory policy, so a bad write never silently opens up or shuts down sharing).
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let mut policy: Self = serde_json::from_str(crate::bom::strip(&raw))
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        // F5 migration: fold legacy path-keyed entries to clean handles so a model shared under an
        // old build's absolute-path id stays shared against the now-clean advertised handle.
        policy.normalize_models();
        // Review 1 (L1): "holder" is never a default scope (it would skip the holder question and the
        // D23 binding); it reads as the next more private scope, this machine only.
        policy.no_holder_default();
        // Consent-hardening migration (v< CURRENT_VERSION): before hardening, a default-Global model
        // was announced globally with no consent record (the removed grandfather). announce_globally
        // now REQUIRES a record — so to preserve the exact announced set without silently
        // un-sharing, materialise the policy-level consent for a pre-3 policy that was actually
        // announcing default-Global models (mode All, or a non-empty list). A file that shared
        // nothing gets no consent (so a later share is a fresh, consent-gated decision). Idempotent.
        policy.migrate_consent();
        Ok(policy)
    }

    /// One-shot, idempotent migration of a pre-hardening policy so the airtight consent rule keeps
    /// the same models announced. Under the removed grandfather a model was announced iff
    /// `is_shared && scope_of == Global`, so migration materialises a consent record for **both**
    /// global paths that were announcing: the policy-level default, and every explicit
    /// `scopes:{m:"global"}` entry (whose per-model consent map didn't exist pre-hardening). Never
    /// pre-consents a model that wasn't shared, and leaves an already-hardened (`v>=CURRENT`)
    /// policy, a Private default, or a share-nothing policy untouched.
    ///
    /// **Deterministic** (Finding 3): the materialised records use the fixed [`MIGRATION_CONSENT_TS`]
    /// sentinel, not `SystemTime::now()`, so re-migrating the same on-disk file (a headless node that
    /// never persists back re-migrates on every `load()`/hot-reload) produces byte-identical output —
    /// the consent timestamp can't churn across restarts. See [`Self::load`].
    fn migrate_consent(&mut self) {
        if self.version >= CURRENT_VERSION {
            return;
        }
        let announced_something = self.mode == ShareMode::All || !self.models.is_empty();
        if self.default_scope == Scope::Global
            && self.default_global_consent.is_none()
            && announced_something
        {
            self.default_global_consent = Some(MIGRATION_CONSENT_TS);
        }
        // Explicit `scope:"global"` entries were announced under the old grandfather too, but
        // `announce_globally` routes them through the per-model consent branch (which ignores the
        // default consent above). Materialise a per-model record for each **shared** explicit-Global
        // model missing one — so migration preserves exactly the old announced set with no silent
        // un-share (adversarial review Finding 1). Guarded by `is_shared`: an explicit-Global model
        // that wasn't actually shared wasn't announced, so it must NOT be pre-consented.
        let needs_consent: Vec<String> = self
            .scopes
            .iter()
            .filter(|(m, s)| {
                **s == Scope::Global && self.is_shared(m) && !self.global_consent.contains_key(*m)
            })
            .map(|(m, _)| m.clone())
            .collect();
        for m in needs_consent {
            self.global_consent.insert(m, MIGRATION_CONSENT_TS);
        }
        self.version = CURRENT_VERSION;
    }

    /// Write the policy to `path` **atomically** (temp file + rename), so a crash or a concurrent
    /// reader can never observe a half-written file — the reader sees either the previous complete
    /// file or the new one. Rename is atomic on the same filesystem, so the temp sits beside `path`.
    pub fn write_atomic(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        // This user's only from the first byte (Linux confirm run 11 Dec).
        crate::file_access::write_private(path, json.as_bytes())
    }

    /// M5: apply a single model's `scope` to the policy file at `path` (load → mutate → atomic
    /// write), returning the new policy. The running provider's [`PolicyWatcher`] hot-reloads it on
    /// the next check. Flipping a model to [`Scope::Global`] records a per-model `global_consent`
    /// stamped `now_ms` — an owner-authorised remote-control command **is** the consent, so the
    /// consent-gated announce path (see [`Self::announce_globally`]) fires; flipping to any
    /// non-Global scope **clears** that model's consent (fail-closed). Keyed by the engine's own id
    /// (the caller resolves a public name to it first), like every other policy key. Does not add the model to the share list — it re-scopes
    /// an already-shared model; a scope on an unshared model stays inert behind the `is_shared` gate.
    pub fn set_model_scope(
        path: &Path,
        model_id: &str,
        scope: Scope,
        now_ms: u64,
    ) -> std::io::Result<Self> {
        let clean = migrate_key(model_id);
        // Under the lock: read, change one model, write (the "no group" binding follows the scope).
        Self::update(path, |policy| {
            policy.scopes.insert(clean.clone(), scope);
            match scope {
                Scope::Global => {
                    policy.global_consent.insert(clean, now_ms);
                }
                _ => {
                    policy.global_consent.remove(&clean);
                }
            }
        })
    }
}

impl SharePolicy {
    /// Before a model is added to an engine that names it itself: from now on any model that isn't in
    /// `known` is shared with nobody. Nothing to do without a policy file (nothing is shared then).
    pub fn hold_new_models(path: &Path, known: BTreeSet<String>) -> std::io::Result<()> {
        match Self::update(path, |p| p.hold_new = Some(known)) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            r => r.map(|_| ()),
        }
    }

    /// The end of [`Self::hold_new_models`], in one write: each of `new` is kept to this computer if
    /// it would be shared, each of `renamed` (the old name, the new one) goes on as it was shared
    /// before ([`Self::rename`]), then the hold goes. With a name the file would keep under another
    /// one, an error, and the hold stays (the caller takes the model away again).
    pub fn release_new_models(path: &Path, new: &[String], renamed: &[(String, String)]) -> std::io::Result<()> {
        if let Some(m) = new.iter().chain(renamed.iter().map(|(_, to)| to)).find(|m| migrate_key(m) != **m) {
            return Err(std::io::Error::other(format!("{m} can't be kept to this computer only")));
        }
        let r = Self::update(path, |p| {
            p.hold_new = None;
            for m in new.iter().filter(|m| !renamed.iter().any(|(_, to)| to == *m)) {
                if p.is_shared(m) && p.written_scope(m) != Scope::Device {
                    p.scopes.insert(m.clone(), Scope::Device);
                    p.global_consent.remove(m);
                }
            }
            for (from, to) in renamed {
                p.rename(from, to);
            }
        });
        match r {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            r => r.map(|_| ()),
        }
    }

    /// An engine calls the model `from` `to` now: everything chosen for it goes with it, and others
    /// go on finding it under the old name. Should the engine use the old name again, what it then
    /// means isn't known here: that is kept to this computer.
    fn rename(&mut self, from: &str, to: &str) {
        // Told again (a third version; one removed and added back): what was chosen is under `to`
        // already, and nothing has been chosen for `from` since but, at most, "only this computer",
        // which this app writes itself. Moving that over would erase every choice (17 Dec 2026).
        let has = |p: &Self, m: &str| {
            p.models.contains(m) || p.scopes.contains_key(m) || p.swarms.contains_key(m) || p.teams.contains_key(m) || p.global_consent.contains_key(m) || p.uncensored_consent.contains_key(m) || p.sources.contains_key(m)
        };
        let chosen_since = (self.mode == ShareMode::List && self.models.contains(from))
            || self.scopes.get(from).is_some_and(|s| *s != Scope::Device)
            || [&self.swarms, &self.teams].iter().any(|m| m.contains_key(from))
            || self.global_consent.contains_key(from)
            || self.uncensored_consent.contains_key(from);
        if !chosen_since && (self.renamed.get(from).is_some_and(|n| n == to) || has(self, to)) {
            if self.sources.get(to).is_none() {
                if let Some(l) = self.sources.remove(from) {
                    self.sources.insert(to.to_string(), l);
                }
            }
            return;
        }
        let others = self.is_shared(from) && self.written_scope(from) != Scope::Device;
        fn moved<V>(map: &mut BTreeMap<String, V>, from: &str, to: &str) {
            map.remove(to);
            if let Some(v) = map.remove(from) {
                map.insert(to.to_string(), v);
            }
        }
        moved(&mut self.scopes, from, to);
        moved(&mut self.global_consent, from, to);
        moved(&mut self.uncensored_consent, from, to);
        moved(&mut self.sources, from, to);
        moved(&mut self.swarms, from, to);
        moved(&mut self.teams, from, to);
        self.models.remove(to);
        if self.models.remove(from) {
            self.models.insert(to.to_string());
        }
        if self.mode == ShareMode::All {
            self.scopes.insert(from.to_string(), Scope::Device);
        }
        for now in self.renamed.values_mut().filter(|n| *n == from) {
            *now = to.to_string();
        }
        self.renamed.remove(to);
        if others {
            self.renamed.insert(from.to_string(), to.to_string());
        }
    }

    /// Each rename in [`Self::renamed`] applied to this policy again: what is chosen under an old name
    /// (a copy from before the rename) goes to the model's name now. A policy whose choices moved
    /// already is left as it is ([`Self::rename`]).
    pub fn follow_renames(&mut self) {
        let pairs: Vec<(String, String)> = self.renamed.iter().map(|(a, b)| (a.clone(), b.clone())).collect();
        for (from, to) in pairs {
            self.rename(&from, &to);
        }
    }

    /// The models of `detected` (an engine's names now) that are an old name of one that is also
    /// there under its new name: LM Studio may list both.
    pub fn old_names<'a>(&'a self, detected: &'a BTreeSet<String>) -> impl Iterator<Item = (&'a str, &'a str)> + 'a {
        self.renamed.iter().filter(|(_, now)| detected.contains(*now)).map(|(old, now)| (old.as_str(), now.as_str()))
    }
}

/// What the user chose in the one action that sends a whole share policy to be saved (12 Dec 2026:
/// a model's audience never widens silently). A save may make a model reach **more** people only
/// where this names that model with exactly the scope it gets (`models`), or, for "Share
/// everything" with everyone, `all`. Narrowing, and changes that leave every audience as it was,
/// need no choice. Absent (`None` / empty): the save may not widen anything.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ShareChoice {
    /// Model handle → the scope the user chose for it in this action.
    #[serde(default)]
    pub models: BTreeMap<String, Scope>,
    /// The user chose "Share everything" (every model, including later ones, at the default scope).
    #[serde(default)]
    pub all: bool,
}

/// How far a model reaches under `p`: `None` when it isn't shared, else the scope as written (its
/// entry or the default). The uncensored rule is left out: it only ever narrows.
fn audience(p: &SharePolicy, m: &str) -> Option<Scope> {
    p.is_shared(m).then(|| p.written_scope(m))
}

/// Whether going from `before` to `after` lets more people use a model: a model newly shared with
/// everyone, or a shared model moved to a less strict scope (holder → private, private → global …).
/// A model newly shared with a narrower scope is the user's own switch, and is asked about where it
/// must be (card holders: the holder question).
fn widens(before: Option<Scope>, after: Option<Scope>) -> bool {
    match (before, after) {
        (_, None) => false,
        (None, Some(s)) => s == Scope::Global,
        (Some(b), Some(a)) => a != b && (a == Scope::Global || scope_rank(a) < scope_rank(b)),
    }
}

impl SharePolicy {
    /// A page sends the whole policy; a model still shared whose explicit scope it left out keeps
    /// the scope the file (`prev`) has for it, with its consent record, instead of falling back to
    /// [`Self::default_scope`] (12 Dec 2026): leaving a field out is not choosing a wider audience.
    /// Returns the models carried over.
    pub fn carry_unchanged_scopes(&mut self, prev: &SharePolicy) -> Vec<String> {
        let mut carried = Vec::new();
        for (m, s) in &prev.scopes {
            if self.scopes.contains_key(m) || !prev.is_shared(m) || !self.is_shared(m) {
                continue;
            }
            self.scopes.insert(m.clone(), *s);
            if *s == Scope::Global {
                if let Some(t) = prev.global_consent.get(m) {
                    self.global_consent.entry(m.clone()).or_insert(*t);
                }
            }
            carried.push(m.clone());
        }
        carried
    }

    /// The models (and, for every model at once, `"*"`) that `self` lets more people use than
    /// `prev` does, without `choice` naming that model with that scope (or `all`): a save that has
    /// any is refused. See [`ShareChoice`].
    pub fn unchosen_widening(&self, prev: &SharePolicy, choice: &ShareChoice) -> Vec<String> {
        let mut out = Vec::new();
        // Every model named in either policy, by its own entry.
        let named: BTreeSet<&String> =
            prev.models.iter().chain(&self.models).chain(prev.scopes.keys()).chain(self.scopes.keys()).collect();
        for m in named {
            let after = audience(self, m);
            if widens(audience(prev, m), after) && choice.models.get(m.as_str()) != after.as_ref() {
                out.push(m.clone());
            }
        }
        // Every other model (one an engine reports later): shared only in "Share everything", at
        // the default scope.
        let rest = |p: &SharePolicy| (p.mode == ShareMode::All).then(|| p.default_scope);
        if widens(rest(prev), rest(self)) && !choice.all {
            out.push("*".into());
        }
        out
    }
}

/// A lock file beside the share policy (`share-policy.json.lock`), held while a writer reads,
/// changes and writes it. One older than 30 s is a writer that died holding it: taken over.
pub struct PolicyLock(PathBuf);

impl PolicyLock {
    /// Wait (up to ~4 s) for the lock.
    pub fn acquire(policy: &Path) -> std::io::Result<Self> {
        let mut name = policy.file_name().unwrap_or_default().to_owned();
        name.push(".lock");
        let lock = policy.with_file_name(name);
        if let Some(dir) = lock.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        for _ in 0..200 {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&lock) {
                Ok(_) => return Ok(PolicyLock(lock)),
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
                Err(e) => return Err(e),
            }
        }
        Err(std::io::Error::new(std::io::ErrorKind::WouldBlock, "the share policy is being changed by another window; try again"))
    }
}

impl Drop for PolicyLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The provider's live share state as the status API reports it: the current policy (mode + the
/// explicit list, empty in `all`) plus the engine handles actually published by the most recent
/// announce. The desktop reads this to render each model's real state (announced / pending / off)
/// instead of guessing from detection + optimistic settings.
#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ShareStatusView {
    pub share_mode: ShareMode,
    /// The explicit allowlist (meaningful in `list` mode; empty in `all`).
    pub shared_models: Vec<String>,
    /// What the most recent announce actually advertised — the provider's real broadcast set, as
    /// engine ids (the names the Share view lists).
    pub announced_models: Vec<String>,
    /// The name each detected model goes by on the network, for those whose engine id is not a
    /// name the network accepts (a vLLM directory path, a ComfyUI file with brackets): engine id →
    /// public name. A model missing here is announced under its own engine id.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub public_ids: BTreeMap<String, String>,
    /// The network name of every model the engine reports, shared or not, from the last pass that
    /// asked it (12 Dec 2026): what `card export --model-dir` checks a card's name against, since
    /// names come from the engine, never from the person. Always sent, so an older provider (no
    /// field) can be told apart from one serving nothing.
    pub served_models: Vec<String>,
}

/// The last-modified time of `path`, or `None` if it can't be stat'd (missing / permissions).
fn file_mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Holds a provider's live [`SharePolicy`] and, when file-backed, hot-reloads it when the file
/// changes on disk. Self-contained (no network / engine), so the reload state machine is unit
/// testable. All accessors are `&self` (interior mutability) so it can live behind an `Arc` inside
/// the provider and be read from many worker threads while the poll thread reloads it.
pub struct PolicyWatcher {
    policy: RwLock<SharePolicy>,
    /// `Some(path)` → file-backed + hot-reloaded; `None` → a static policy that never reloads.
    path: Option<PathBuf>,
    /// Last-seen mtime of `path`, for cheap change detection (one `stat` per [`Self::reload_if_changed`]).
    last_mtime: Mutex<Option<SystemTime>>,
    /// Serializes the whole check→load→swap→record of [`Self::reload_if_changed`] so the poll thread
    /// and the filesystem-watcher thread can't both observe one change and double-reload/announce.
    reload_lock: Mutex<()>,
}

impl PolicyWatcher {
    /// A static (non-reloading) watcher around a fixed policy — for tests and non-file callers.
    pub fn r#static(policy: SharePolicy) -> Self {
        Self { policy: RwLock::new(policy), path: None, last_mtime: Mutex::new(None), reload_lock: Mutex::new(()) }
    }


    /// A static watcher from a legacy `--share-models` list (empty ⇒ share-all).
    pub fn from_legacy_list<I, S>(models: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::r#static(SharePolicy::from_legacy_list(models))
    }

    /// A file-backed, hot-reloaded watcher. Loads `path` now; a missing or malformed file falls
    /// back to share-everything with a warning (so a first-run/parse hiccup never silently shares
    /// nothing — the desktop writes a valid file before launch in the normal flow).
    pub fn from_file(path: PathBuf) -> Self {
        // Stat BEFORE load (M2): the recorded mtime must never be *newer* than the content we read.
        // If a write lands between the stat and the load, we record the older mtime and `reload_if_
        // changed` catches the new content on the next poll — vs stat-after-load, which could record
        // the new mtime against old content and never reload it.
        let mtime = file_mtime(&path);
        let policy = match SharePolicy::load(&path) {
            Ok(p) => p,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Absent: fail CLOSED like a corrupt file (ADVERSARIAL item 12). Whoever pointed the
                // provider at a policy file decides what it shares by writing it; until then nothing
                // is shared. The watcher picks the file up as soon as it is written.
                eprintln!(
                    "openhydra-agent: share-policy file {} not found — sharing NOTHING until it is written",
                    path.display()
                );
                SharePolicy::share_nothing()
            }
            Err(e) => {
                // Corrupt (M1): fail CLOSED. A restrictive policy must never silently widen to
                // share-all on a bad read — share nothing until it's fixed. The desktop self-heals
                // the file + notifies; this is the agent-side floor for CLI / post-heal corruption.
                eprintln!(
                    "openhydra-agent: share-policy file {} unreadable ({e}) — sharing NOTHING until it is fixed (fail-closed)",
                    path.display()
                );
                SharePolicy::share_nothing()
            }
        };
        Self { policy: RwLock::new(policy), path: Some(path), last_mtime: Mutex::new(mtime), reload_lock: Mutex::new(()) }
    }

    /// Whether `engine_ref` is shared under the current (possibly hot-reloaded) policy. A poisoned
    /// lock falls back to share-nothing (fail-closed — matters for the serve gate).
    pub fn is_shared(&self, engine_ref: &str) -> bool {
        self.policy.read().map(|p| p.is_shared(engine_ref)).unwrap_or(false)
    }

    /// Whether `engine_ref` should be announced to the **global** discovery under the current
    /// (possibly hot-reloaded) policy — see [`SharePolicy::announce_globally`]. Fail-closed
    /// (do NOT announce) on a poisoned lock, consistent with [`Self::is_shared`].
    pub fn announce_globally(&self, engine_ref: &str) -> bool {
        self.policy.read().map(|p| p.announce_globally(engine_ref)).unwrap_or(false)
    }

    /// The reach of `engine_ref` under the current (possibly hot-reloaded) policy — the M4 serve gate
    /// consults this to decide whether a request needs a swarm credential. Fail-closed to
    /// [`Scope::Private`] on a poisoned lock: never report `Global` (which would drop the credential
    /// requirement) from a broken lock — the most a poison can do is force the auth gate, never open a
    /// private model. (`is_shared` runs first and already fails closed, so this is a defence-in-depth.)
    pub fn scope_of(&self, engine_ref: &str) -> Scope {
        self.policy.read().map(|p| p.scope_of(engine_ref)).unwrap_or(Scope::Private)
    }

    /// The strictest reach in the policy — see [`SharePolicy::strictest_scope`]. Fail-closed to
    /// [`Scope::Private`] on a poisoned lock (require a credential, never open).
    pub fn strictest_scope(&self) -> Scope {
        self.policy.read().map(|p| p.strictest_scope()).unwrap_or(Scope::Private)
    }

    /// The swarms `engine_ref` is bound to under the current policy ([`SharePolicy::swarms_of`]).
    /// Fail-closed on a poisoned lock: an empty set, which no member's credential satisfies.
    pub fn swarms_of(&self, engine_ref: &str) -> Option<BTreeSet<String>> {
        self.policy.read().map(|p| p.swarms_of(engine_ref)).unwrap_or_else(|_| Some(BTreeSet::new()))
    }

    /// The teams `engine_ref` is limited to ([`SharePolicy::teams_of`]); fail-closed (an empty set,
    /// which no credential satisfies) on a poisoned lock.
    pub fn teams_of(&self, engine_ref: &str) -> Option<BTreeSet<String>> {
        self.policy.read().map(|p| p.teams_of(engine_ref).cloned()).unwrap_or_else(|_| Some(BTreeSet::new()))
    }

    pub fn any_teams(&self) -> bool {
        self.policy.read().map(|p| p.any_teams()).unwrap_or(true)
    }

    /// The swarms that may reach an unrecognised name ([`SharePolicy::strictest_swarms`]).
    /// Fail-closed to an empty set on a poisoned lock.
    pub fn strictest_swarms(&self) -> Option<BTreeSet<String>> {
        self.policy.read().map(|p| p.strictest_swarms()).unwrap_or_else(|_| Some(BTreeSet::new()))
    }

    /// The detected models their engine reports as decision models only, by engine handle
    /// ([`SharePolicy::decision_only`]): from now on none of them is shared, by any way out. Kept
    /// across reloads of the file; the file itself is never touched. Returns whether it changed.
    pub fn set_decision_only(&self, models: BTreeSet<String>) -> bool {
        match self.policy.write() {
            Ok(mut p) if p.decision_only != models => {
                p.decision_only = models;
                true
            }
            _ => false,
        }
    }

    /// A clone of the current policy (for the status API).
    pub fn snapshot(&self) -> SharePolicy {
        // Fail CLOSED on a poisoned lock (share-nothing), consistent with `is_shared` — never report
        // share-all from a broken lock (which `unwrap_or_default()` would, since the default is All).
        self.policy.read().map(|p| p.clone()).unwrap_or_else(|_| SharePolicy::share_nothing())
    }

    /// The file this watcher hot-reloads, if it's file-backed — for a filesystem watcher to observe.
    /// `None` for a static (`--share-models`) policy that never reloads.
    pub fn watched_path(&self) -> Option<PathBuf> {
        self.path.clone()
    }

    /// Re-read the file if its mtime changed, swapping the in-memory policy. Returns `true` only
    /// when the policy was actually swapped (so the caller can trigger an immediate re-announce).
    ///
    /// Fail-safe semantics: a **malformed** file (e.g. a partial write) keeps the previous policy
    /// *and* leaves the recorded mtime unchanged, so the next call retries once the file settles. A
    /// **removed** file keeps the previous policy but records the new (absent) mtime, so we don't
    /// retry every poll. A static watcher (no path) always returns `false`.
    pub fn reload_if_changed(&self) -> bool {
        let Some(path) = self.path.as_ref() else { return false };
        // Hold the reload lock for the whole check→load→swap→record so a concurrent caller (the
        // poll thread vs the filesystem-watcher thread) can't both see one change: whichever gets
        // here first reloads and records the new mtime; the other then short-circuits below.
        let _guard = self.reload_lock.lock().unwrap_or_else(|e| e.into_inner());
        let current = file_mtime(path);
        // Recover a poisoned mtime lock rather than panic (it only ever guards a trivial value, so
        // poison is practically unreachable — but this keeps the poll thread alive if it ever isn't).
        if *self.last_mtime.lock().unwrap_or_else(|e| e.into_inner()) == current {
            return false;
        }
        match SharePolicy::load(path) {
            Ok(policy) => {
                if let Ok(mut guard) = self.policy.write() {
                    // What detection found isn't in the file: it carries over.
                    let decision_only = std::mem::take(&mut guard.decision_only);
                    *guard = SharePolicy { decision_only, ..policy };
                }
                *self.last_mtime.lock().unwrap_or_else(|e| e.into_inner()) = current;
                true
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                *self.last_mtime.lock().unwrap_or_else(|e| e.into_inner()) = current; // record absence; keep last good policy
                eprintln!(
                    "openhydra-agent: share-policy file {} removed — keeping the last policy",
                    path.display()
                );
                false
            }
            Err(e) => {
                // Record this mtime too (L1): a persistently-malformed file must not be re-read +
                // re-parsed + re-logged on every poll slice (500ms, and once per inbound request).
                // The previous policy is kept; a later *good* write bumps the mtime and is picked up
                // (safe because the desktop writes atomically — a reader never sees a partial file).
                *self.last_mtime.lock().unwrap_or_else(|e| e.into_inner()) = current;
                eprintln!(
                    "openhydra-agent: share-policy file {} unreadable ({e}) — keeping the last policy",
                    path.display()
                );
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 17 Dec 2026: LM Studio names a model itself, so its name isn't known before it appears.
    #[test]
    fn a_model_being_added_is_shared_with_nobody_until_it_is_kept_here() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        let known = || BTreeSet::from(["old".to_string()]);
        // No policy: nothing is shared, nothing is written.
        SharePolicy::hold_new_models(&path, known()).unwrap();
        SharePolicy::release_new_models(&path, &["new".into()], &[]).unwrap();
        assert!(!path.exists());

        // "Share everything", and a list that still has the name from before it was deleted.
        let mut listed = SharePolicy::share_list(["old", "new"]);
        for m in ["old", "new"] {
            listed.scopes.insert(m.into(), Scope::Global);
            listed.global_consent.insert(m.into(), 5);
        }
        for before in [SharePolicy::share_all(), listed] {
            before.write_atomic(&path).unwrap();
            assert!(SharePolicy::load(&path).unwrap().announce_globally("new"), "what would happen without it");
            SharePolicy::hold_new_models(&path, known()).unwrap();
            let p = SharePolicy::load(&path).unwrap();
            assert!(!p.is_shared("new") && !p.announce_globally("new"));
            assert!(p.announce_globally("old"), "what was shared stays shared");
            SharePolicy::release_new_models(&path, &["new".into()], &[]).unwrap();
            let p = SharePolicy::load(&path).unwrap();
            assert!(p.hold_new.is_none() && p.scope_of("new") == Scope::Device && !p.global_consent.contains_key("new"));
            assert!(p.announce_globally("old"));
            assert!(!std::fs::read_to_string(&path).unwrap().contains("hold_new"));
        }
        // A model nobody shares gets no entry.
        SharePolicy::share_nothing().write_atomic(&path).unwrap();
        SharePolicy::hold_new_models(&path, known()).unwrap();
        SharePolicy::release_new_models(&path, &["new".into()], &[]).unwrap();
        assert_eq!(SharePolicy::load(&path).unwrap(), SharePolicy::share_nothing());
        // A name the file keeps under another one: the hold stays.
        SharePolicy::share_all().write_atomic(&path).unwrap();
        SharePolicy::hold_new_models(&path, known()).unwrap();
        assert!(SharePolicy::release_new_models(&path, &["x/new.gguf".into()], &[]).is_err());
        assert!(!SharePolicy::load(&path).unwrap().is_shared("new"));
    }

    /// 17 Dec 2026: LM Studio renamed a shared model when a second version of it was added.
    #[test]
    fn a_renamed_model_keeps_its_choices_and_is_found_under_its_old_name() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        let names = || [("q".to_string(), "q@q4".to_string())];
        let new = || ["q@q4".to_string(), "q@q2".to_string()];
        let after = |before: SharePolicy| {
            before.write_atomic(&path).unwrap();
            SharePolicy::hold_new_models(&path, BTreeSet::from(["q".to_string()])).unwrap();
            SharePolicy::release_new_models(&path, &new(), &names()).unwrap();
            SharePolicy::load(&path).unwrap()
        };
        // To card holders, from a list.
        let mut p = SharePolicy::share_list(["q"]);
        p.scopes.insert("q".into(), Scope::Holder);
        p.sources.insert("q".into(), "hf:o/r@main".into());
        p.teams.insert("q".into(), BTreeSet::from(["t".to_string()]));
        let p = after(p);
        assert!(p.is_shared("q@q4") && p.scope_of("q@q4") == Scope::Holder && !p.is_shared("q") && !p.is_shared("q@q2"));
        assert_eq!((p.source_of("q@q4"), p.source_of("q"), p.teams_of("q@q4").map(BTreeSet::len)), (Some("hf:o/r@main"), None, Some(1)));
        assert_eq!(p.renamed, BTreeMap::from(names()));
        let seen = BTreeSet::from(["q".to_string(), "q@q4".to_string()]);
        assert_eq!(p.old_names(&seen).collect::<Vec<_>>(), [("q", "q@q4")]);
        assert_eq!(p.old_names(&BTreeSet::from(["q".to_string()])).count(), 0, "it has its old name again");
        // "Share everything": it stays shared with everyone, the other version and the old name don't.
        let p = after(SharePolicy::share_all());
        assert!(p.announce_globally("q@q4") && p.scope_of("q@q2") == Scope::Device && p.scope_of("q") == Scope::Device);
        // Only on this computer: nobody else has its old name.
        let mut p = SharePolicy::share_all();
        p.scopes.insert("q".into(), Scope::Device);
        let p = after(p);
        assert!(p.renamed.is_empty() && p.scope_of("q@q4") == Scope::Device);
        // Named otherwise once more.
        let mut p = after(SharePolicy::share_all());
        p.rename("q@q4", "o/q@q4");
        assert_eq!(p.renamed.get("q").map(String::as_str), Some("o/q@q4"));
        // A file without the field reads, and one without old names doesn't get it.
        assert!(!serde_json::to_string(&SharePolicy::share_all()).unwrap().contains("renamed"));
    }

    /// 17 Dec 2026: LM Studio renames a model by itself when a second version is downloaded in it.
    /// Under "Share everything" its versions reach nobody beyond what was chosen for it.
    #[test]
    fn a_version_of_a_model_kept_here_is_not_announced() {
        let g = |k: &str| BTreeSet::from([k.to_string()]);
        let mut p = SharePolicy::share_all();
        p.scopes.insert("q".into(), Scope::Device);
        for m in ["q@q4_k_m", "q@q8_0"] {
            assert!(!p.announce_globally(m) && p.scope_of(m) == Scope::Device, "{m}");
        }
        // Card holders, with a group and a team: no wider, and the same groups and teams.
        let mut p = SharePolicy::share_all();
        p.scopes.insert("q".into(), Scope::Holder);
        p.swarms.insert("q".into(), g("aa"));
        p.teams.insert("q".into(), g("t"));
        assert_eq!((p.scope_of("q@q4"), p.swarms_of("q@q4"), p.teams_of("q@q4").cloned()), (Scope::Holder, Some(g("aa")), Some(g("t"))));
        assert!(!p.announce_globally("q@q4"));
        // A group: its group only, never every group or everyone.
        let mut p = SharePolicy::share_all();
        p.scopes.insert("q".into(), Scope::Private);
        p.swarms.insert("q".into(), g("aa"));
        assert_eq!((p.scope_of("q@q4"), p.swarms_of("q@q4")), (Scope::Private, Some(g("aa"))));
        // Everyone, without its consent: not announced either; with it, as the base.
        let mut p = SharePolicy::share_all();
        p.scopes.insert("q".into(), Scope::Global);
        assert!(!p.announce_globally("q") && !p.announce_globally("q@q4"));
        p.global_consent.insert("q".into(), 1);
        assert!(p.announce_globally("q@q4"));
        // Never wider than the default either: new models private by default stay so.
        p.default_scope = Scope::Private;
        assert_eq!(p.scope_of("q@q4"), Scope::Private);
        // The person's own choice for the version wins once made.
        let mut p = SharePolicy::share_all();
        p.scopes.insert("q".into(), Scope::Device);
        p.scopes.insert("q@q4".into(), Scope::Global);
        p.global_consent.insert("q@q4".into(), 1);
        assert!(p.announce_globally("q@q4") && !p.announce_globally("q@q8"));
        // In a list a version isn't shared at all, and the pages are told what it is a version of.
        let p = SharePolicy::share_list(["q"]);
        assert!(!p.is_shared("q@q4"));
        assert_eq!(p.versions_among(["q@q4", "r@x", "q"]), BTreeMap::from([("q@q4".to_string(), "q".to_string())]));
        // Names without a version, or with nothing chosen for the base, are as before.
        let p = SharePolicy::share_all();
        assert!(p.announce_globally("q@q4") && p.version_of("q@q4").is_none());
        // An uncensored version needs its own agreement.
        let mut p = SharePolicy::share_all();
        p.scopes.insert("x-abliterated".into(), Scope::Global);
        p.global_consent.insert("x-abliterated".into(), 1);
        p.uncensored_consent.insert("x-abliterated".into(), 1);
        assert_eq!(p.scope_of("x-abliterated@q4"), Scope::Device);
    }

    /// The pages read a model's reach from its own entries: the versions' are written out for them,
    /// and taken out again when a page sends them back unchanged.
    #[test]
    fn the_pages_see_a_versions_reach_and_a_save_keeps_it_following_its_base() {
        let mut file = SharePolicy::share_all();
        file.scopes.insert("q".into(), Scope::Holder);
        file.swarms.insert("q".into(), BTreeSet::from(["aa".to_string()]));
        let shown = file.with_versions_shown(["q@q4", "other"]);
        assert_eq!((shown.scopes.get("q@q4"), shown.swarms.get("q@q4").map(BTreeSet::len)), (Some(&Scope::Holder), Some(1)));
        assert!(!shown.scopes.contains_key("other"));
        let mut back = shown.clone();
        back.drop_shown_versions(&file);
        assert_eq!(back, file);
        // A change the page made is a choice.
        let mut changed = shown;
        changed.scopes.insert("q@q4".into(), Scope::Device);
        changed.drop_shown_versions(&file);
        assert_eq!(changed.scopes.get("q@q4"), Some(&Scope::Device));
    }

    /// 17 Dec 2026: a third version, or one removed and added again, told the rename once more, and
    /// everything chosen for the first version was erased.
    #[test]
    fn a_third_version_leaves_the_first_ones_choices() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("p.json");
        for mut p in [SharePolicy::share_list(["q"]), SharePolicy::share_all()] {
            p.scopes.insert("q".into(), Scope::Holder);
            p.swarms.insert("q".into(), BTreeSet::from(["aa".to_string()]));
            p.sources.insert("q".into(), "hf:o/r@main".into());
            p.write_atomic(&path).unwrap();
            for new in ["q@q2", "q@q8"] {
                SharePolicy::release_new_models(&path, &[new.into()], &[("q".into(), "q@q4".into())]).unwrap();
                let p = SharePolicy::load(&path).unwrap();
                assert!(p.is_shared("q@q4") && p.scope_of("q@q4") == Scope::Holder, "after {new}");
                assert_eq!((p.source_of("q@q4"), p.bound_groups("q@q4").len()), (Some("hf:o/r@main"), 1), "after {new}");
            }
        }
        // Everyone by default: it stays with everyone.
        SharePolicy::share_all().write_atomic(&path).unwrap();
        for _ in 0..2 {
            SharePolicy::release_new_models(&path, &["q@q2".into()], &[("q".into(), "q@q4".into())]).unwrap();
            assert!(SharePolicy::load(&path).unwrap().announce_globally("q@q4"));
        }
        // Chosen for the old name since (it was the only version again): that choice moves.
        let mut p = SharePolicy::load(&path).unwrap();
        p.scopes.insert("q".into(), Scope::Private);
        p.write_atomic(&path).unwrap();
        SharePolicy::release_new_models(&path, &[], &[("q".into(), "q@q4".into())]).unwrap();
        assert_eq!(SharePolicy::load(&path).unwrap().scope_of("q@q4"), Scope::Private);
    }

    /// 17 Dec 2026: llama.cpp and LM Studio may name a model after its file, and only its repository
    /// says it is uncensored.
    #[test]
    fn a_source_named_as_uncensored_needs_the_agreement_too() {
        let mut p = SharePolicy::share_all();
        p.sources.insert("Qwen3.8-27B-Heretic-Q4_K_M".into(), "hf:o/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF@main".into());
        assert!(p.named_uncensored("Qwen3.8-27B-Heretic-Q4_K_M") && !p.announce_globally("Qwen3.8-27B-Heretic-Q4_K_M"));
        p.uncensored_consent.insert("Qwen3.8-27B-Heretic-Q4_K_M".into(), 1);
        assert!(p.announce_globally("Qwen3.8-27B-Heretic-Q4_K_M"));
    }

    #[test]
    fn allow_remote_publish_defaults_on_and_survives_a_pre_m5_file() {
        // A pre-M5 policy file (no `allow_remote_publish`) must read as `true` — remote publish is on
        // by default; the real gate is issuing a CAP_CONTROL credential.
        let p: SharePolicy =
            serde_json::from_str(r#"{"version":3,"mode":"all","models":[]}"#).unwrap();
        assert!(p.allow_remote_publish, "missing field defaults to on");
        assert!(SharePolicy::share_all().allow_remote_publish);
        assert!(SharePolicy::share_nothing().allow_remote_publish);
        // And an explicit off round-trips.
        let mut off = SharePolicy::share_all();
        off.allow_remote_publish = false;
        let back: SharePolicy = serde_json::from_str(&serde_json::to_string(&off).unwrap()).unwrap();
        assert!(!back.allow_remote_publish);
    }

    /// Share models › uncensored consent (8 Dec): the name rule, and that without the agreement such
    /// a model never reaches everyone (by its own Global scope, by "share everything", or as the
    /// policy's strictest reach), while the agreement survives a save and a reload.
    #[test]
    fn an_uncensored_model_reaches_everyone_only_with_the_agreement() {
        for yes in ["dolphin-mistral:7b-abliterated", "huihui_ai/Qwen3-ABLITERATED:8b", "llama3-uncensored", "x-Decensored-v2", "abliteration-test"] {
            assert!(is_uncensored_name(yes), "{yes}");
        }
        for no in ["qwen3:8b", "dolphin-mistral:7b", "llama3.2:3b", "censorship-explainer"] {
            assert!(!is_uncensored_name(no), "{no}");
        }
        let m = "dolphin-mistral:7b-abliterated";
        // Explicit Global with the public consent, no uncensored agreement: kept to this machine.
        let mut p = SharePolicy::share_list([m, "qwen3:8b"]);
        p.scopes.insert(m.into(), Scope::Global);
        p.global_consent.insert(m.into(), 1);
        p.scopes.insert("qwen3:8b".into(), Scope::Global);
        p.global_consent.insert("qwen3:8b".into(), 1);
        assert_eq!(p.scope_of(m), Scope::Device);
        assert!(!p.announce_globally(m));
        assert!(p.announce_globally("qwen3:8b"), "an ordinary model is untouched");
        assert_eq!(p.strictest_scope(), Scope::Device, "an alias could be it");
        // "Share everything" with its policy-level consent: still not announced.
        let mut all = SharePolicy::share_all();
        assert!(all.announce_globally("qwen3:8b"));
        assert!(!all.announce_globally(m));
        all.uncensored_consent.insert(m.into(), 7);
        assert!(all.announce_globally(m));
        // A private reach needs no agreement.
        let mut private = SharePolicy::share_list([m]);
        private.scopes.insert(m.into(), Scope::Private);
        assert_eq!(private.scope_of(m), Scope::Private);
        // Agreed: public, and the record round-trips through the file.
        p.uncensored_consent.insert(m.into(), 9);
        assert_eq!(p.scope_of(m), Scope::Global);
        assert!(p.announce_globally(m));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        p.write_atomic(&path).unwrap();
        assert_eq!(SharePolicy::load(&path).unwrap().uncensored_consent.get(m), Some(&9));
        // An older file (no field) reads as no agreement.
        let old: SharePolicy = serde_json::from_str(r#"{"version":3,"mode":"all","models":[],"default_global_consent":1}"#).unwrap();
        assert!(old.uncensored_consent.is_empty() && !old.announce_globally(m));
    }

    #[test]
    fn set_model_scope_flips_scope_and_manages_global_consent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        // A shared model, default-private with no consent.
        let mut base = SharePolicy::share_list(["llama3.1:8b"]);
        base.default_scope = Scope::Private;
        base.default_global_consent = None;
        base.write_atomic(&path).unwrap();

        // Flip to Global → scope Global AND a per-model consent is recorded → announces.
        let p = SharePolicy::set_model_scope(&path, "llama3.1:8b", Scope::Global, 12_345).unwrap();
        assert_eq!(p.scopes.get("llama3.1:8b"), Some(&Scope::Global));
        assert_eq!(p.global_consent.get("llama3.1:8b"), Some(&12_345));
        assert!(p.announce_globally("llama3.1:8b"), "global+consent must announce");
        // Persisted: a fresh load sees it.
        assert!(SharePolicy::load(&path).unwrap().announce_globally("llama3.1:8b"));

        // Flip back to Private → scope Private AND the consent is cleared (fail-closed).
        let p = SharePolicy::set_model_scope(&path, "llama3.1:8b", Scope::Private, 20_000).unwrap();
        assert_eq!(p.scopes.get("llama3.1:8b"), Some(&Scope::Private));
        assert_eq!(p.global_consent.get("llama3.1:8b"), None, "going private clears consent");
        assert!(!p.announce_globally("llama3.1:8b"));
    }

    #[test]
    fn all_shares_anything() {
        let p = SharePolicy::share_all();
        assert!(p.is_shared("tinyllama:latest"));
        assert!(p.is_shared("qwen3.8:27b-q8_0"));
        // An empty ref is never a real model handle → never shared, even under All.
        assert!(!p.is_shared(""));
    }

    #[test]
    fn strictest_scope_catches_what_scope_of_misses_on_an_alias() {
        // M4 review HIGH: All mode + default Global + one Private model. `scope_of` on a non-exact
        // alias falls through to default (Global) — the bypass. `strictest_scope` folds the whole
        // policy to Private, so the provider gates the alias correctly.
        let mut p = SharePolicy::share_all(); // mode = All, default_scope = Global
        p.scopes.insert("llama3.2:latest".into(), Scope::Private);
        // The bug scope_of would have used for an alias:
        assert_eq!(p.scope_of("llama3.2"), Scope::Global, "alias misses the exact key → default");
        // The fail-closed scope the fix uses instead:
        assert_eq!(p.strictest_scope(), Scope::Private, "one private model tightens the whole policy");
        // A purely-global policy is unaffected (no regression for a public node).
        assert_eq!(SharePolicy::share_all().strictest_scope(), Scope::Global);
        // A Device model is stricter still.
        let mut d = SharePolicy::share_all();
        d.scopes.insert("x".into(), Scope::Device);
        assert_eq!(d.strictest_scope(), Scope::Device);
    }

    #[test]
    fn share_nothing_shares_nothing() {
        let p = SharePolicy::share_nothing();
        assert_eq!(p.mode, ShareMode::List);
        assert!(p.models.is_empty());
        assert!(!p.is_shared("tinyllama:latest"));
        assert!(!p.is_shared(""));
    }

    #[test]
    fn list_restricts_to_members() {
        let p = SharePolicy::share_list(["tinyllama:latest", "qwen3.8:27b-q8_0"]);
        assert!(p.is_shared("tinyllama:latest")); // listed → shared
        assert!(p.is_shared("qwen3.8:27b-q8_0")); // listed → shared (dotted family is opaque)
        assert!(!p.is_shared("qwen3-vl:30b")); // not listed → refused (announce + serve)
        assert!(!p.is_shared("")); // empty ref never matches a list entry
    }

    #[test]
    fn f5_legacy_path_entry_migrates_to_clean_handle() {
        // A policy listing a llama.cpp model by its old absolute path must match the clean handle
        // the adapter now advertises — without a re-toggle — and must not keep the leaky path.
        let p = SharePolicy::from_legacy_list([
            "/home/user/models/Qwen3.5-9B-UD-Q4_K_XL.gguf".to_string(),
            "tinyllama:latest".to_string(),
        ]);
        assert_eq!(p.mode, ShareMode::List);
        assert!(p.is_shared("Qwen3.5-9B-UD-Q4_K_XL"));
        assert!(!p.models.iter().any(|m| m.contains("/home/user")));
        assert!(p.is_shared("tinyllama:latest")); // clean id untouched
    }

    #[test]
    fn f5_load_migrates_path_keyed_policy_file() {
        // A file written by an older build (path-keyed) loads as clean handles.
        let path = std::env::temp_dir().join("oh-f5-load-migrate-test.json");
        std::fs::write(
            &path,
            r#"{"version":1,"mode":"list","models":["/home/user/models/Qwen3.5-9B-UD-Q4_K_XL.gguf"]}"#,
        )
        .unwrap();
        let p = SharePolicy::load(&path).unwrap();
        assert!(p.is_shared("Qwen3.5-9B-UD-Q4_K_XL"));
        assert!(!p.is_shared("/home/user/models/Qwen3.5-9B-UD-Q4_K_XL.gguf"));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn empty_list_shares_nothing() {
        // The state the old sentinel could not express: sharing is "on" but nothing is selected.
        let p = SharePolicy::share_list(Vec::<String>::new());
        assert_eq!(p.mode, ShareMode::List);
        assert!(!p.is_shared("tinyllama:latest"));
    }

    #[test]
    fn list_deduplicates() {
        let p = SharePolicy::share_list(["a", "a", "b"]);
        assert_eq!(p.models.len(), 2);
    }

    #[test]
    fn legacy_empty_migrates_to_all_non_empty_to_list() {
        assert_eq!(SharePolicy::from_legacy_list(Vec::<String>::new()).mode, ShareMode::All);
        let p = SharePolicy::from_legacy_list(["qwen3-coder:30b-a3b-q8_0"]);
        assert_eq!(p.mode, ShareMode::List);
        assert!(p.is_shared("qwen3-coder:30b-a3b-q8_0"));
    }

    #[test]
    fn json_round_trips_both_modes() {
        for p in [SharePolicy::share_all(), SharePolicy::share_list(["m1", "m2"])] {
            let json = serde_json::to_string(&p).unwrap();
            let back: SharePolicy = serde_json::from_str(&json).unwrap();
            assert_eq!(p, back);
        }
    }

    #[test]
    fn json_shape_is_the_documented_contract() {
        let p = SharePolicy::share_list(["b", "a"]); // insertion order irrelevant
        let v: serde_json::Value = serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
        assert_eq!(v["version"], CURRENT_VERSION);
        assert_eq!(v["mode"], "list");
        // BTreeSet ⇒ sorted, deterministic array.
        assert_eq!(v["models"], serde_json::json!(["a", "b"]));
    }

    // ── scope + consent (M1) ──

    #[test]
    fn default_global_needs_the_policy_level_consent_no_grandfather() {
        // The core airtight assertion: a shared model that is Global via `default_scope` (no
        // explicit `scopes` entry) is announced ONLY with a policy-level `default_global_consent`.
        // Without it → withheld (the removed grandfather). `share_list` carries no consent.
        let mut p = SharePolicy::share_list(["a"]);
        assert_eq!(p.default_scope, Scope::Global);
        assert_eq!(p.scope_of("a"), Scope::Global, "default-Global (no explicit entry)");
        assert!(p.default_global_consent.is_none());
        assert!(!p.announce_globally("a"), "default-Global with NO policy consent → withheld");
        p.default_global_consent = Some(1);
        assert!(p.announce_globally("a"), "policy-level consent → announced");
    }

    #[test]
    fn no_grandfather_a_raw_v1_policy_does_not_announce_without_a_consent_record() {
        // Airtight rule: a pre-hardening (v1) policy deserialized WITHOUT migration has no consent
        // record → default-Global models are NOT announced. (Migration below is what preserves the
        // legacy set — this proves the grandfather is gone, not just relocated.)
        let p: SharePolicy =
            serde_json::from_str(r#"{"version":1,"mode":"list","models":["a","b"]}"#).unwrap();
        assert_eq!(p.default_scope, Scope::Global);
        assert!(p.default_global_consent.is_none());
        assert!(!p.announce_globally("a"), "no consent record → not announced");
    }

    #[test]
    fn migration_preserves_the_legacy_global_announce_set_with_a_consent_record() {
        // The no-silent-un-share guarantee: a pre-3 default-Global policy that WAS announcing keeps
        // announcing exactly the same models after load()-time migration, now with a record.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        std::fs::write(&path, r#"{"version":1,"mode":"list","models":["a","b"]}"#).unwrap();
        let p = SharePolicy::load(&path).unwrap();
        assert_eq!(p.version, CURRENT_VERSION, "migrated to current version");
        assert!(p.default_global_consent.is_some(), "consent record materialised");
        assert!(p.announce_globally("a") && p.announce_globally("b"), "same set still announced");
        assert!(!p.announce_globally("c"), "not shared → still not announced");
    }

    #[test]
    fn migration_of_share_nothing_does_not_pre_consent_a_future_share() {
        // A pre-3 policy that shared NOTHING must NOT get a consent record — otherwise a model the
        // user shares later would auto-announce globally without a consent moment.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        std::fs::write(&path, r#"{"version":1,"mode":"list","models":[]}"#).unwrap();
        let mut p = SharePolicy::load(&path).unwrap();
        assert!(p.default_global_consent.is_none(), "share-nothing → no materialised consent");
        // Sharing a model now (still default-Global) is NOT announced until consented.
        p.models.insert("a".into());
        assert!(!p.announce_globally("a"));
    }

    #[test]
    fn migration_preserves_an_explicit_global_scope_entry_from_a_pre3_file() {
        // Regression (adversarial review Finding 1): a pre-3 file that announced a model via an
        // EXPLICIT `scopes:{m:"global"}` entry (no consent map — that build predated it) was
        // announcing `m` under the old grandfather. `announce_globally` routes an explicit-scope
        // model through the per-model consent branch, which `migrate_consent` used to leave empty →
        // the model silently un-shared on upgrade. Migration must materialise the per-model consent.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");

        // (a) explicit Global under a Private default — only the per-model path can save it.
        std::fs::write(
            &path,
            r#"{"version":2,"mode":"list","models":["a","b"],"default_scope":"private","scopes":{"a":"global"}}"#,
        )
        .unwrap();
        let p = SharePolicy::load(&path).unwrap();
        assert_eq!(p.version, CURRENT_VERSION);
        assert!(p.announce_globally("a"), "explicit-Global model must stay announced after migration");
        assert!(p.global_consent.contains_key("a"), "per-model consent materialised for it");
        assert!(!p.announce_globally("b"), "a Private-default model stays off the global net");

        // (b) explicit Global with the default *also* Global (field absent → defaults Global): the
        // explicit entry must still get a per-model record, not rely on default_global_consent.
        std::fs::write(
            &path,
            r#"{"version":1,"mode":"list","models":["a"],"scopes":{"a":"global"}}"#,
        )
        .unwrap();
        let p = SharePolicy::load(&path).unwrap();
        assert!(p.announce_globally("a"), "explicit-Global model announced after migration");
        assert!(p.global_consent.contains_key("a"), "per-model consent materialised");

        // A model with an explicit Global scope but NOT shared (list mode, not in `models`) was not
        // announced before, so migration must NOT pre-consent it.
        std::fs::write(
            &path,
            r#"{"version":2,"mode":"list","models":[],"default_scope":"private","scopes":{"z":"global"}}"#,
        )
        .unwrap();
        let p = SharePolicy::load(&path).unwrap();
        assert!(!p.global_consent.contains_key("z"), "unshared explicit-Global not pre-consented");
        assert!(!p.announce_globally("z"));
    }

    #[test]
    fn migration_is_idempotent_and_leaves_a_hardened_policy_untouched() {
        // A v3 policy is not re-migrated (no spurious consent), and re-migrating is a no-op.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        std::fs::write(&path, r#"{"version":3,"mode":"list","models":["a"],"default_scope":"private"}"#).unwrap();
        let p = SharePolicy::load(&path).unwrap();
        assert_eq!(p.version, 3);
        assert!(p.default_global_consent.is_none(), "hardened policy not force-consented");
        assert!(!p.announce_globally("a"), "private default → not announced");
    }

    #[test]
    fn migration_consent_timestamps_are_deterministic_across_repeated_loads() {
        // Finding 3: `load()` migrates in memory but never persists, so a headless node re-migrates a
        // still-pre-3 file on every start/hot-reload. The materialised consent records must be
        // DETERMINISTIC (a fixed sentinel), not a fresh wall-clock each time, or the audit trail
        // churns on every restart. This file triggers BOTH paths: default-Global (mode All) and an
        // explicit `scopes` entry.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        std::fs::write(&path, r#"{"version":1,"mode":"all","models":[],"scopes":{"x":"global"}}"#).unwrap();
        let p1 = SharePolicy::load(&path).unwrap();
        let p2 = SharePolicy::load(&path).unwrap();
        assert_eq!(p1, p2, "re-migrating the same still-pre-3 file is byte-identical");
        // The sentinel, not a churning wall-clock — and it stayed announcing (Finding 1 preserved).
        assert_eq!(p1.default_global_consent, Some(MIGRATION_CONSENT_TS));
        assert_eq!(p1.global_consent.get("x"), Some(&MIGRATION_CONSENT_TS));
        assert!(p1.announce_globally("x"));
        // An explicit CLI/config opt-in still carries a real wall-clock (only migration is sentinelled).
        assert!(SharePolicy::share_all().default_global_consent.unwrap() > MIGRATION_CONSENT_TS);
    }

    #[test]
    fn unknown_scope_string_degrades_safely_instead_of_failing_the_whole_policy() {
        // A typo'd / future scope value must not fail the entire policy closed. It parses to
        // `Scope::Unknown` and is treated as not-globally-announced (safe).
        let p: SharePolicy = serde_json::from_str(
            r#"{"version":3,"mode":"list","models":["a","b"],"scopes":{"a":"lan","b":"global"},
                "global_consent":{"b":5}}"#,
        )
        .expect("one bad scope value must not fail the whole policy");
        assert_eq!(p.scope_of("a"), Scope::Unknown);
        assert!(!p.announce_globally("a"), "Unknown scope → never announced");
        assert!(p.is_shared("a"), "still shared (scope only affects reach)");
        assert!(p.announce_globally("b"), "the valid consented-global entry is unaffected");
    }

    #[test]
    fn private_default_keeps_unset_models_off_the_global_net() {
        // Once the desktop writes default_scope=private, a shared-but-unset model is Private → not
        // globally announced (privacy-first for new/unset models), but still shared (served).
        let mut p = SharePolicy::share_list(["a"]);
        p.default_scope = Scope::Private;
        assert!(p.is_shared("a"));
        assert_eq!(p.scope_of("a"), Scope::Private);
        assert!(!p.announce_globally("a"));
    }

    #[test]
    fn explicit_global_requires_consent_fail_closed() {
        let mut p = SharePolicy::share_list(["a"]);
        p.default_scope = Scope::Private;
        p.scopes.insert("a".into(), Scope::Global); // hand-set Global, no consent yet
        assert_eq!(p.scope_of("a"), Scope::Global);
        assert!(!p.announce_globally("a"), "explicit Global without consent must not announce");

        p.global_consent.insert("a".into(), 1_725_000_000_000);
        assert!(p.announce_globally("a"), "consent recorded → announces");
    }

    #[test]
    fn device_and_private_scopes_never_announce_globally() {
        let mut p = SharePolicy::share_list(["dev", "priv"]);
        p.default_scope = Scope::Private;
        p.scopes.insert("dev".into(), Scope::Device);
        p.scopes.insert("priv".into(), Scope::Private);
        // Even a stray consent entry can't promote a non-Global scope.
        p.global_consent.insert("dev".into(), 1);
        p.global_consent.insert("priv".into(), 1);
        assert!(!p.announce_globally("dev"));
        assert!(!p.announce_globally("priv"));
    }

    #[test]
    fn scope_and_consent_survive_json_round_trip() {
        let mut p = SharePolicy::share_list(["a", "b"]);
        p.default_scope = Scope::Private;
        p.scopes.insert("a".into(), Scope::Global);
        p.global_consent.insert("a".into(), 42);
        let back: SharePolicy = serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
        assert_eq!(p, back);
        assert!(back.announce_globally("a"));
        assert!(!back.announce_globally("b"));
    }

    #[test]
    fn load_migrates_path_keyed_scope_and_consent_entries() {
        // A hand-edited/older file could key scope/consent by a path; load() must fold them to the
        // clean handle so they keep matching the advertised model.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        std::fs::write(
            &path,
            r#"{"version":2,"mode":"list","models":["/home/u/models/Foo-7B-Q4_K_M.gguf"],
                "default_scope":"private",
                "scopes":{"/home/u/models/Foo-7B-Q4_K_M.gguf":"global"},
                "global_consent":{"/home/u/models/Foo-7B-Q4_K_M.gguf":7}}"#,
        )
        .unwrap();
        let p = SharePolicy::load(&path).unwrap();
        assert!(p.is_shared("Foo-7B-Q4_K_M"));
        assert_eq!(p.scope_of("Foo-7B-Q4_K_M"), Scope::Global);
        assert!(p.announce_globally("Foo-7B-Q4_K_M"), "consent migrated with the key");
        assert!(!p.scopes.keys().any(|k| k.contains("/home/u")));
    }

    #[test]
    fn version_defaults_when_absent() {
        // A file written before versioning (or hand-edited) still parses.
        let p: SharePolicy = serde_json::from_str(r#"{"mode":"all"}"#).unwrap();
        assert_eq!(p.version, 1);
        assert_eq!(p.mode, ShareMode::All);
        assert!(p.models.is_empty());
    }

    #[test]
    fn malformed_json_is_invalid_data() {
        // Not a NotFound — distinguishable so the caller can keep the previous policy on a bad edit.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        std::fs::write(&path, b"{ this is not json").unwrap();
        let err = SharePolicy::load(&path).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    #[test]
    fn write_atomic_round_trips_and_leaves_no_temp() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("share-policy.json"); // parent auto-created
        let p = SharePolicy::share_list(["qwen3.8:27b-q8_0"]);
        p.write_atomic(&path).unwrap();
        assert_eq!(SharePolicy::load(&path).unwrap(), p);
        assert!(!path.with_extension("json.tmp").exists(), "temp file should be renamed away");
    }

    // ── PolicyWatcher (hot-reload state machine) ──
    // A short sleep between writes guarantees a distinct mtime on the nanosecond-resolution
    // filesystems this ships on (APFS / ext4 / NTFS); the watcher keys change-detection on mtime.

    fn tick() {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    #[test]
    fn static_watcher_never_reloads() {
        let w = PolicyWatcher::from_legacy_list(["a"]);
        assert!(w.is_shared("a"));
        assert!(!w.is_shared("b"));
        assert!(!w.reload_if_changed()); // no path → never reloads
    }

    #[test]
    fn from_file_missing_shares_nothing_until_written() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("absent.json");
        let w = PolicyWatcher::from_file(path.clone());
        assert!(!w.is_shared("anything:at-all")); // absent → fail closed
        SharePolicy::share_list(["m"]).write_atomic(&path).unwrap();
        assert!(w.reload_if_changed(), "picked up once written");
        assert!(w.is_shared("m") && !w.is_shared("other"));
    }

    #[test]
    fn from_file_corrupt_fails_closed_to_share_nothing() {
        // M1: a *corrupt* (not merely missing) policy must NOT widen a restrictive config to
        // share-all. It fails closed to share-nothing until the file is fixed/healed.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        std::fs::write(&path, b"{ this is not valid json").unwrap();
        let w = PolicyWatcher::from_file(path);
        assert!(!w.is_shared("tinyllama:latest"));
        assert!(!w.is_shared("anything:at-all"));
    }

    #[test]
    fn reload_swaps_policy_when_the_file_changes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        SharePolicy::share_list(["a"]).write_atomic(&path).unwrap();
        let w = PolicyWatcher::from_file(path.clone());
        assert!(w.is_shared("a") && !w.is_shared("b"));

        tick();
        SharePolicy::share_list(["b"]).write_atomic(&path).unwrap();
        assert!(w.reload_if_changed(), "changed file should swap");
        assert!(!w.is_shared("a") && w.is_shared("b"), "policy applied");

        assert!(!w.reload_if_changed(), "no further change → no swap");
    }

    #[test]
    fn reload_keeps_previous_on_malformed_then_recovers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        SharePolicy::share_list(["a"]).write_atomic(&path).unwrap();
        let w = PolicyWatcher::from_file(path.clone());

        tick();
        std::fs::write(&path, b"{ half-written not json").unwrap(); // a partial/garbage write
        assert!(!w.reload_if_changed(), "malformed → no swap");
        assert!(w.is_shared("a"), "previous policy retained on a bad write");
        // L1: a second call on the SAME malformed file short-circuits (mtime recorded) → no retry.
        assert!(!w.reload_if_changed(), "unchanged malformed file → not re-processed");
        assert!(w.is_shared("a"));

        // A later *good* write bumps the mtime and IS picked up (recovery after the bad write).
        tick();
        SharePolicy::share_list(["b"]).write_atomic(&path).unwrap();
        assert!(w.reload_if_changed(), "recovers after the file settles");
        assert!(w.is_shared("b") && !w.is_shared("a"));
    }

    #[test]
    fn reload_keeps_previous_when_file_removed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        SharePolicy::share_list(["a"]).write_atomic(&path).unwrap();
        let w = PolicyWatcher::from_file(path.clone());

        tick();
        std::fs::remove_file(&path).unwrap();
        assert!(!w.reload_if_changed(), "removal → no swap");
        assert!(w.is_shared("a"), "previous policy retained when the file vanishes");
        // Absence recorded → we don't thrash re-reading a missing file every poll.
        assert!(!w.reload_if_changed());
    }

    #[test]
    fn concurrent_reload_only_one_observes_the_change() {
        // R6: the poll thread and the filesystem-watcher thread can both call reload_if_changed for
        // the same change; the reload_lock + mtime dedup must let EXACTLY ONE observe it (no
        // double-announce), and the policy still lands.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        SharePolicy::share_list(["a"]).write_atomic(&path).unwrap();
        let w = std::sync::Arc::new(PolicyWatcher::from_file(path.clone()));
        tick();
        SharePolicy::share_list(["b"]).write_atomic(&path).unwrap();
        let (w1, w2) = (w.clone(), w.clone());
        let h1 = std::thread::spawn(move || w1.reload_if_changed());
        let h2 = std::thread::spawn(move || w2.reload_if_changed());
        let (r1, r2) = (h1.join().unwrap(), h2.join().unwrap());
        assert!(r1 ^ r2, "exactly one racing reload should observe the change (got {r1}, {r2})");
        assert!(w.is_shared("b") && !w.is_shared("a"), "policy applied after the race");
    }
    #[test]
    fn swarm_bindings_read_back_and_unknown_names_get_the_intersection() {
        let a = "aa".repeat(32);
        let b = "bb".repeat(32);
        let mut p = SharePolicy::share_all();
        assert_eq!(p.strictest_swarms(), None, "nothing bound: any owned swarm");
        p.swarms.insert("coder".into(), BTreeSet::from([a.clone(), b.clone()]));
        p.swarms.insert("chat".into(), BTreeSet::from([a.clone()]));
        p.swarms.insert("open".into(), BTreeSet::new());
        assert_eq!(p.swarms_of("chat"), Some(BTreeSet::from([a.clone()])));
        assert_eq!(p.swarms_of("open"), None, "an empty set means unbound");
        assert_eq!(p.swarms_of("other"), None);
        assert_eq!(p.strictest_swarms(), Some(BTreeSet::from([a.clone()])));
        // An older file without the field reads as unbound, and the field round-trips.
        let old: SharePolicy = serde_json::from_str(r#"{"version":3,"mode":"all"}"#).unwrap();
        assert!(old.swarms.is_empty());
        let back: SharePolicy = serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
        assert_eq!(back.swarms, p.swarms);
        // Keys are normalised to lower case on load.
        let mut upper = SharePolicy::share_all();
        upper.swarms.insert("chat".into(), BTreeSet::from([a.to_ascii_uppercase()]));
        upper.normalize_models();
        assert_eq!(upper.swarms_of("chat"), Some(BTreeSet::from([a])));
    }

    // ── Holder-only scope and typed sources (cards-access L2, 9 Dec 2026) ──

    #[test]
    fn an_older_file_reads_the_same_and_holder_round_trips() {
        let old = r#"{"version":3,"mode":"list","models":["a","b"],"scopes":{"a":"private","b":"global"},"default_scope":"private","global_consent":{"b":1},"swarms":{"a":["ab"]}}"#;
        let p: SharePolicy = serde_json::from_str(old).unwrap();
        assert_eq!((p.scope_of("a"), p.scope_of("b")), (Scope::Private, Scope::Global));
        assert!(p.sources.is_empty());
        let back = serde_json::to_string(&p).unwrap();
        assert!(!back.contains("sources") && !back.contains("holder"), "nothing new is written for an old file: {back}");
        // "holder" now reads as Holder (an older build reads it as Unknown) and writes back as "holder".
        let h: SharePolicy = serde_json::from_str(r#"{"version":3,"mode":"list","models":["m"],"scopes":{"m":"holder"}}"#).unwrap();
        assert_eq!(h.scope_of("m"), Scope::Holder);
        assert!(serde_json::to_string(&h).unwrap().contains(r#""m":"holder""#));
        assert!(!h.announce_globally("m"), "a holder model is never announced");
        // An unknown future scope still fails closed.
        let u: SharePolicy = serde_json::from_str(r#"{"version":3,"mode":"list","models":["m"],"scopes":{"m":"someday"}}"#).unwrap();
        assert_eq!(u.scope_of("m"), Scope::Unknown);
    }

    #[test]
    fn holder_ranks_between_private_and_device() {
        let mut p = SharePolicy::share_list(["g", "p", "h", "d"]);
        p.scopes.insert("g".into(), Scope::Global);
        p.global_consent.insert("g".into(), 1);
        p.default_scope = Scope::Global;
        p.scopes.insert("p".into(), Scope::Private);
        assert_eq!(p.strictest_scope(), Scope::Private);
        p.scopes.insert("h".into(), Scope::Holder);
        assert_eq!(p.strictest_scope(), Scope::Holder, "holder is stricter than private");
        p.scopes.insert("d".into(), Scope::Device);
        assert_eq!(p.strictest_scope(), Scope::Device, "device is stricter than holder");
        assert_eq!(stricter(Scope::Unknown, Scope::Holder), Scope::Holder);
        assert_eq!(stricter(Scope::Holder, Scope::Private), Scope::Holder);
    }

    #[test]
    fn an_uncensored_holder_model_needs_the_agreement() {
        let m = "llama3-uncensored:8b";
        let mut p = SharePolicy::share_list([m]);
        p.scopes.insert(m.into(), Scope::Holder);
        assert_eq!(p.scope_of(m), Scope::Device, "without the agreement it stays on this computer");
        assert!(p.unagreed_uncensored(m));
        assert_eq!(p.strictest_scope(), Scope::Device);
        p.uncensored_consent.insert(m.into(), 5);
        assert_eq!(p.scope_of(m), Scope::Holder);
        assert!(!p.unagreed_uncensored(m));
        // An ordinary name needs nothing.
        let mut q = SharePolicy::share_list(["qwen3:8b"]);
        q.scopes.insert("qwen3:8b".into(), Scope::Holder);
        assert_eq!(q.scope_of("qwen3:8b"), Scope::Holder);
    }

    #[test]
    fn the_no_group_binding_never_matches_a_group_and_follows_the_scope() {
        let g = "ab".repeat(32);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        let mut p = SharePolicy::share_list(["m", "n"]);
        p.default_scope = Scope::Private;
        p.write_atomic(&path).unwrap();
        // Private, unbound: open to every owned group (None), as before.
        assert_eq!(SharePolicy::load(&path).unwrap().swarms_of("m"), None);
        // To holder with no group: the sentinel is written, and it is no group at all.
        let p = SharePolicy::set_model_scope(&path, "m", Scope::Holder, 1).unwrap();
        assert_eq!(p.swarms.get("m"), Some(&BTreeSet::from([HOLDER_NO_GROUP.to_string()])), "D23 sentinel");
        assert_eq!(p.swarms_of("m"), Some(BTreeSet::new()), "no group may reach it");
        assert!(p.bound_groups("m").is_empty());
        assert!(p.strictest_swarms().is_some_and(|s| !s.contains(&g)), "an unknown name reaches no real group");
        // The sentinel is a small-order point: no real key (a multiple of the base point) is one.
        let mut zeros = [0u8; 32];
        hex::decode_to_slice(HOLDER_NO_GROUP, &mut zeros).unwrap();
        assert!(ed25519_dalek::VerifyingKey::from_bytes(&zeros).is_ok_and(|k| k.is_weak()));
        // A holder model with a real group: that group only, the sentinel dropped.
        let mut q = SharePolicy::load(&path).unwrap();
        q.swarms.get_mut("m").unwrap().insert(g.clone());
        q.normalize_holder_bindings();
        assert_eq!(q.swarms.get("m"), Some(&BTreeSet::from([g.clone()])));
        assert_eq!(q.swarms_of("m"), Some(BTreeSet::from([g.clone()])));
        // A holder model with no entry at all (hand-edited) still reaches no group.
        let mut r = SharePolicy::share_list(["x"]);
        r.scopes.insert("x".into(), Scope::Holder);
        assert_eq!(r.swarms_of("x"), Some(BTreeSet::new()));
        // Leaving holder drops the sentinel: private again means every owned group.
        let p = SharePolicy::set_model_scope(&path, "m", Scope::Private, 2).unwrap();
        assert_eq!(p.swarms.get("m"), None);
        assert_eq!(p.swarms_of("m"), None);
        // A private model left with only the sentinel (a file from elsewhere) reaches no group: never all.
        let mut s = SharePolicy::share_list(["y"]);
        s.scopes.insert("y".into(), Scope::Private);
        s.swarms.insert("y".into(), BTreeSet::from([HOLDER_NO_GROUP.to_string()]));
        assert_eq!(s.swarms_of("y"), Some(BTreeSet::new()));
    }

    #[test]
    fn remote_control_cannot_set_holder() {
        assert_eq!(Scope::from_remote("global"), Some(Scope::Global));
        assert_eq!(Scope::from_remote("private"), Some(Scope::Private));
        assert_eq!(Scope::from_remote("device"), Some(Scope::Device));
        for no in ["holder", "Holder", "unknown", ""] {
            assert_eq!(Scope::from_remote(no), None, "{no:?}");
        }
    }

    #[test]
    fn typed_sources_round_trip_and_only_real_links_count() {
        let mut p = SharePolicy::share_list(["m", "n", "/models/x.gguf"]);
        p.sources.insert("m".into(), "hf:unsloth/gemma-3-4b-it-GGUF@main".into());
        p.sources.insert("n".into(), "https://evil.example/x".into());
        p.sources.insert("/models/x.gguf".into(), "ollama:library/qwen2.5@0.5b".into());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        p.write_atomic(&path).unwrap();
        let back = SharePolicy::load(&path).unwrap();
        assert_eq!(back.source_of("m"), Some("hf:unsloth/gemma-3-4b-it-GGUF@main"));
        assert_eq!(back.source_of("n"), None, "not a link this version reads");
        assert_eq!(back.source_of("x"), Some("ollama:library/qwen2.5@0.5b"), "keyed like the other maps (legacy .gguf key folded)");
        assert_eq!(back.source_of("none"), None);
    }

    // ── Review 1 (9 Dec 2026) ──

    /// L1: "holder" as the default scope would skip the holder question and the D23 binding (a
    /// downgraded build would then serve every model to every owned group). It reads as Device, on
    /// load and when a policy is normalised before it is saved.
    #[test]
    fn holder_is_never_a_default_scope() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        std::fs::write(&path, r#"{"version":3,"mode":"all","models":[],"default_scope":"holder"}"#).unwrap();
        let p = SharePolicy::load(&path).unwrap();
        assert_eq!(p.default_scope, Scope::Device);
        assert_eq!(p.scope_of("anything"), Scope::Device);
        let mut q: SharePolicy = serde_json::from_str(r#"{"version":3,"mode":"all","models":[],"default_scope":"holder"}"#).unwrap();
        assert_eq!(q.scope_of("anything"), Scope::Device, "even before it is normalised");
        assert_eq!(q.swarms_of("anything"), None.or(q.swarms_of("anything")));
        q.normalize_holder_bindings();
        assert_eq!(q.default_scope, Scope::Device);
        // A per-model holder scope is unchanged.
        let r: SharePolicy = serde_json::from_str(r#"{"version":3,"mode":"list","models":["m"],"scopes":{"m":"holder"}}"#).unwrap();
        assert_eq!(r.scope_of("m"), Scope::Holder);
    }

    /// L3: from holder, remote control may only go to this machine only; anything wider needs the
    /// owner's publish permission.
    #[test]
    fn remote_control_may_only_narrow_a_holder_model() {
        use Scope::*;
        assert!(!SharePolicy::remote_change_widens(Holder, Device));
        assert!(SharePolicy::remote_change_widens(Holder, Private), "holder → private opens it to every owned group");
        assert!(SharePolicy::remote_change_widens(Holder, Global));
        assert!(!SharePolicy::remote_change_widens(Private, Device));
        assert!(SharePolicy::remote_change_widens(Device, Private));
        assert!(SharePolicy::remote_change_widens(Private, Global));
        assert!(!SharePolicy::remote_change_widens(Global, Private));
    }

    /// M3: a read-change-write holds the lock file, so two writers don't lose each other's change.
    #[test]
    fn updates_hold_the_policy_lock() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        SharePolicy::share_list(["a", "b"]).write_atomic(&path).unwrap();
        let held = PolicyLock::acquire(&path).unwrap();
        let p2 = path.clone();
        let t = std::thread::spawn(move || SharePolicy::update(&p2, |p| { p.sources.insert("a".into(), "hf:x/y@main".into()); }).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(100));
        // Meanwhile (holding the lock) another writer changes something else.
        let mut q = SharePolicy::load(&path).unwrap();
        q.models.remove("b");
        q.write_atomic(&path).unwrap();
        drop(held);
        let after = t.join().unwrap();
        assert!(!after.models.contains("b"), "the waiting update read after the other write");
        assert_eq!(after.sources.get("a").map(String::as_str), Some("hf:x/y@main"));
        assert!(!dir.path().join("share-policy.json.lock").exists());
    }

    // ── 12 Dec 2026: a model's audience never widens silently ──
    fn pol(json: &str) -> SharePolicy {
        serde_json::from_str(json).unwrap()
    }
    fn chose(pairs: &[(&str, Scope)]) -> ShareChoice {
        ShareChoice { models: pairs.iter().map(|(m, s)| (m.to_string(), *s)).collect(), all: false }
    }

    /// The incident's shape: the file has a model for card holders; a save from a page copy that
    /// says "everyone" for it, with no choice of that, is refused.
    #[test]
    fn a_holder_model_made_global_without_a_choice_is_refused() {
        let prev = pol(r#"{"version":3,"mode":"list","models":["q"],"default_scope":"global","scopes":{"q":"holder"},"swarms":{"q":["0000000000000000000000000000000000000000000000000000000000000000"]}}"#);
        let next = pol(r#"{"version":3,"mode":"list","models":["q"],"default_scope":"global","scopes":{"q":"global"},"global_consent":{"q":5}}"#);
        assert_eq!(next.unchosen_widening(&prev, &ShareChoice::default()), ["q"]);
        assert_eq!(next.unchosen_widening(&prev, &chose(&[("q", Scope::Private)])), ["q"], "a choice of another scope isn't this one");
        assert_eq!(next.unchosen_widening(&prev, &chose(&[("other", Scope::Global)])), ["q"], "a choice for another model isn't this one");
        assert!(next.unchosen_widening(&prev, &chose(&[("q", Scope::Global)])).is_empty(), "chosen: allowed");
    }

    #[test]
    fn every_widening_step_needs_a_choice_and_narrowing_never_does() {
        let at = |s: &str| pol(&format!(r#"{{"version":3,"mode":"list","models":["q"],"default_scope":"private","scopes":{{"q":"{s}"}}}}"#));
        let order = ["device", "holder", "private", "global"];
        for (i, from) in order.iter().enumerate() {
            for (j, to) in order.iter().enumerate() {
                let w = at(to).unchosen_widening(&at(from), &ShareChoice::default());
                if j > i {
                    assert_eq!(w, ["q"], "{from} -> {to} widens");
                } else {
                    assert!(w.is_empty(), "{from} -> {to} doesn't widen: {w:?}");
                }
            }
        }
    }

    #[test]
    fn a_model_newly_shared_with_everyone_needs_a_choice_but_a_narrower_one_doesnt() {
        let none = pol(r#"{"version":3,"mode":"list","models":[],"default_scope":"global"}"#);
        // By default: no explicit scope, the default is global.
        let by_default = pol(r#"{"version":3,"mode":"list","models":["n"],"default_scope":"global","default_global_consent":1}"#);
        assert_eq!(by_default.unchosen_widening(&none, &ShareChoice::default()), ["n"]);
        assert!(by_default.unchosen_widening(&none, &chose(&[("n", Scope::Global)])).is_empty());
        let private = pol(r#"{"version":3,"mode":"list","models":["n"],"default_scope":"global","scopes":{"n":"private"}}"#);
        assert!(private.unchosen_widening(&none, &ShareChoice::default()).is_empty(), "the Shared switch: private first");
        // Unsharing is never refused.
        assert!(none.unchosen_widening(&by_default, &ShareChoice::default()).is_empty());
    }

    #[test]
    fn share_everything_with_everyone_needs_its_own_choice() {
        let list = pol(r#"{"version":3,"mode":"list","models":["q"],"default_scope":"private","scopes":{"q":"holder"}}"#);
        let all = pol(r#"{"version":3,"mode":"all","models":[],"default_scope":"global","default_global_consent":3,"scopes":{"q":"holder"}}"#);
        assert_eq!(all.unchosen_widening(&list, &ShareChoice::default()), ["*"]);
        assert!(all.unchosen_widening(&list, &ShareChoice { all: true, ..Default::default() }).is_empty(), "the holder model keeps its scope");
        // Everything at "private": new models reach the groups, not everyone: no choice needed.
        let all_private = pol(r#"{"version":3,"mode":"all","models":[],"default_scope":"private","scopes":{"q":"holder"}}"#);
        assert!(all_private.unchosen_widening(&list, &ShareChoice::default()).is_empty());
        // Already everything with everyone: a save that keeps it so needs nothing.
        assert!(all.unchosen_widening(&all, &ShareChoice::default()).is_empty());
        // Everything, then its default moved wider.
        assert_eq!(all.unchosen_widening(&all_private, &ShareChoice::default()), ["*"]);
    }

    /// (c): a page that leaves a still-shared model's scope out keeps the file's (narrower) scope;
    /// the default doesn't take over.
    #[test]
    fn a_scope_left_out_keeps_the_files_scope() {
        let prev = pol(r#"{"version":3,"mode":"list","models":["q","g"],"default_scope":"global","scopes":{"q":"holder","g":"global"},"global_consent":{"g":7},"default_global_consent":1}"#);
        let mut next = pol(r#"{"version":3,"mode":"list","models":["q","g"],"default_scope":"global","default_global_consent":1}"#);
        let carried = next.carry_unchanged_scopes(&prev);
        assert_eq!(carried, ["g", "q"]);
        assert_eq!(next.scopes.get("q"), Some(&Scope::Holder));
        assert_eq!(next.scopes.get("g"), Some(&Scope::Global));
        assert_eq!(next.global_consent.get("g"), Some(&7), "its consent comes with it");
        assert!(next.unchosen_widening(&prev, &ShareChoice::default()).is_empty());
        // A model switched off isn't carried.
        let mut off = pol(r#"{"version":3,"mode":"list","models":["g"],"default_scope":"global","scopes":{"g":"global"},"global_consent":{"g":7}}"#);
        assert!(off.carry_unchanged_scopes(&prev).is_empty());
        assert!(!off.scopes.contains_key("q"));
        // An explicit entry the page sends wins.
        let mut set = pol(r#"{"version":3,"mode":"list","models":["q"],"default_scope":"global","scopes":{"q":"device"}}"#);
        assert!(set.carry_unchanged_scopes(&prev).is_empty());
        assert_eq!(set.scopes.get("q"), Some(&Scope::Device));
    }

    #[test]
    fn a_choice_reads_from_the_pages_json() {
        let c: ShareChoice = serde_json::from_str(r#"{"models":{"q":"holder"}}"#).unwrap();
        assert_eq!(c, chose(&[("q", Scope::Holder)]));
        let a: ShareChoice = serde_json::from_str(r#"{"all":true}"#).unwrap();
        assert!(a.all && a.models.is_empty());
    }

    /// Decision models (18 Dec 2026): one the engine reports as decision only is shared with
    /// nobody, by "Share everything" (models that appear later too) or by its own entry, at every
    /// reach; the file, and so the choice saved for it, is never changed, and a reload keeps what
    /// detection found.
    #[test]
    fn a_decision_model_is_shared_with_nobody_and_its_saved_choice_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        let mut listed = SharePolicy::share_list(["d3:2b", "qwen3:4b"]);
        listed.scopes.insert("d3:2b".into(), Scope::Global);
        listed.global_consent.insert("d3:2b".into(), 1);
        listed.default_global_consent = Some(1);
        listed.write_atomic(&path).unwrap();
        let saved = std::fs::read_to_string(&path).unwrap();
        let w = PolicyWatcher::from_file(path.clone());
        assert!(w.is_shared("d3:2b") && w.announce_globally("d3:2b"), "before it is known as one");
        assert!(w.set_decision_only(BTreeSet::from(["d3:2b".to_string()])));
        assert!(!w.set_decision_only(BTreeSet::from(["d3:2b".to_string()])), "no change, nothing to do");
        assert!(!w.is_shared("d3:2b") && !w.announce_globally("d3:2b"));
        assert!(!w.snapshot().is_shared("d3:2b"), "every snapshot says the same");
        assert!(w.is_shared("qwen3:4b") && w.announce_globally("qwen3:4b"), "other models as before");
        // The saved choice: the file isn't touched, and a policy written from a snapshot doesn't carry it.
        assert_eq!(std::fs::read_to_string(&path).unwrap(), saved);
        let other = dir.path().join("copy.json");
        w.snapshot().write_atomic(&other).unwrap();
        assert!(!std::fs::read_to_string(&other).unwrap().contains("decision"));
        let back = SharePolicy::load(&other).unwrap();
        assert!(back.models.contains("d3:2b") && back.scopes.get("d3:2b") == Some(&Scope::Global) && back.is_shared("d3:2b"));
        // A reload of the file (the app changed something else) keeps what detection found.
        tick();
        let mut all = SharePolicy::share_all();
        all.default_global_consent = Some(1);
        all.write_atomic(&path).unwrap();
        assert!(w.reload_if_changed());
        assert!(!w.is_shared("d3:2b"), "Share everything doesn't reach it");
        assert!(w.is_shared("kev:4b-new"), "a model that appears later is shared as before…");
        assert!(w.set_decision_only(BTreeSet::from(["d3:2b".to_string(), "kev:4b-new".to_string()])));
        assert!(!w.is_shared("kev:4b-new") && !w.announce_globally("kev:4b-new"), "…unless it is a decision model");
        // No longer one (the engine says it chats now): shared as the file says, at once.
        assert!(w.set_decision_only(BTreeSet::new()));
        assert!(w.is_shared("d3:2b") && w.is_shared("kev:4b-new"));
    }
}
