//! Agent-side `.openhydra` card glue (M2): assemble a [`Card`] from a locally-detected model + this
//! node's identity, gate it on the share policy, and sign it. The signed [`Card`] type + crypto live
//! in [`openhydra_network::card`]; this module is the thin bridge to the agent's detection, identity,
//! and share-policy so the desktop (which shells out to `openhydra-agent card export`) gets a ready
//! artifact. Import (verify + registry injection) is separate — verify is pure in the network crate.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use openhydra_network::card::{sign_card, verify_card, Capability, Card, CardLink, HolderKeyState, PricingMode};
use openhydra_network::types::DiscoveredPeer;

use crate::adapter::DetectedModel;

/// The export envelope printed by `openhydra-agent card export`: the signed card plus its compact
/// copy-paste magnet string. JSON on stdout; the desktop parses it back into this.
///
/// For a **holder** card, `magnet` is the card's link *with its key* (the only place the key is
/// printed): `Debug` hides it, so the envelope can be logged without handing the model out.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct CardExport {
    pub card: Card,
    pub magnet: String,
    /// The card's signed preview summary (design card-preview §1, contract 3.1): the part of its
    /// web link before the `#`, `https://openhydra.co/c/<summary>#<magnet>`. No secret is ever in
    /// it. `None` when one couldn't be made (then the plain `/card#…` link is used).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

/// The maker a card's summary names (contract 3.1): the organisation of the card's source link
/// when it names one, else the family table's organisation for the model's name, else none. Only a
/// name the summary can carry.
pub fn summary_maker(card: &Card) -> String {
    use openhydra_network::card_summary::maker_ok;
    let from_source = card.source_link().and_then(|l| l.org().map(str::to_string)).filter(|o| maker_ok(o));
    from_source
        .or_else(|| crate::model_logos::company_of(&card.model_id).map(str::to_string).filter(|o| maker_ok(o)))
        .unwrap_or_default()
}

/// The summary of `card`, made with its own key `keypair` (refused for any other key).
pub fn make_summary(card: &Card, keypair: &openhydra_network::identity::Identity) -> Result<String, String> {
    if keypair.keypair.public().try_into_ed25519().map(|k| hex::encode(k.to_bytes())).ok().as_deref() != Some(card.public_key.as_str()) {
        return Err("This card wasn't made with this computer's key, so it can't have a preview.".into());
    }
    openhydra_network::card_summary::sign_summary(card, &summary_maker(card), &keypair.keypair).map_err(|e| e.to_string())
}

impl std::fmt::Debug for CardExport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let magnet: &str = if self.card.is_holder() { "<link with its key, redacted>" } else { &self.magnet };
        f.debug_struct("CardExport").field("card", &self.card).field("magnet", &magnet).field("summary", &self.summary).finish()
    }
}

/// Where a card's source link comes from at export (model-source-link design §3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceArg {
    /// The link the sharer typed for the model in the share policy (`sources`), if any.
    FromPolicy,
    /// The typed link if any, else this link found on this computer (the caller found it: this
    /// module never asks where a model's files came from).
    PolicyOrFound(Option<String>),
    /// This link (it must be one this version reads: `hf:`, `ollama:` or `hf-ollama:`).
    Given(String),
    /// No source on the card.
    Omit,
}

/// A holder card's export (`card export --holder`): where its entry is kept and the computer's
/// `card-links.key` its key is derived from.
#[derive(Debug, Clone)]
pub struct HolderExport {
    pub made_cards: PathBuf,
    pub links_key: PathBuf,
}

/// Build an UNSIGNED card from a detected model + this node's OpenHydra id. Pure + unit-testable.
/// `public_id` is the name the provider announces and serves the model under
/// ([`crate::provider::PublicNames`]), so a raw engine path never reaches `model_id`
/// (belt-and-suspenders with the privacy gate in `sign_card`). Capability context/output are left 0
/// (not known at detection — hint fields).
#[allow(clippy::too_many_arguments)]
pub fn build_card(
    model: &DetectedModel,
    public_id: &str,
    openhydra_peer_id: &str,
    signed_at_ms: u64,
    ttl_secs: u64,
    pricing: PricingMode,
    region: Option<String>,
    swarm_public_key: Option<String>,
) -> Card {
    let expires_at = signed_at_ms.saturating_add(ttl_secs.saturating_mul(1000));
    let mut card = Card::new_unsigned(
        openhydra_peer_id,
        public_id,
        signed_at_ms,
        expires_at,
    );
    card.canonical_id = model.canonical_id.clone();
    // Disclose the engine's possession digest on the card's (already signed) weight_hash, when the
    // engine reports one (UNIFIED_TRUST_STACK 2c). Empty for engines that expose no digest — the
    // field stays "" and the card is byte-identical to before. **Disclosed, not verified**: no
    // expected-digest registry exists to check it against yet, so a verifier must not treat a
    // present weight_hash as a possession proof (it never raises the authenticity tier on its own).
    card.weight_hash = model.weight_digest.clone();
    card.capability = Capability {
        params: model.params.clone(),
        context_length: 0,
        max_output_tokens: 0,
        modalities: vec!["text".to_string()],
        tool_calling: None,
    };
    card.pricing_mode = pricing;
    card.region = region;
    // M4: a swarm binding makes this a private card (the model is served only to a member of this
    // swarm). `sign_card` promotes it to schema 2.
    if let Some(pk) = swarm_public_key.filter(|s| !s.is_empty()) {
        card.swarm_public_key = pk;
    }
    card
}

/// The detected model a card for `model` (its engine name or the public name it is announced under)
/// describes: the first engine listing it. `card export` and the maker's "out of date" check
/// ([`crate::card_drift::statements_now`]) both find it this way.
pub fn detected_for<'a>(all: &[&'a DetectedModel], names: &crate::provider::PublicNames, model: &str) -> Option<&'a DetectedModel> {
    let engine_ref = names.engine_ref(model);
    all.iter().copied().find(|m| m.engine_ref == model || m.engine_ref == engine_ref)
}

/// A model bound to some swarms is served only to them, so a card for any other swarm would point
/// its members at a refusal.
fn card_swarm_allowed(
    policy: &crate::share_policy::SharePolicy,
    engine_ref: &str,
    model: &str,
    swarm_public_key: &str,
) -> Result<(), String> {
    match policy.swarms_of(engine_ref) {
        Some(bound) if !bound.contains(&swarm_public_key.to_ascii_lowercase()) => Err(format!(
            "model {model:?} is not shared with swarm {swarm_public_key} — add that swarm to the model's \
             sharing first, or export a card for one of the swarms it is shared with"
        )),
        _ => Ok(()),
    }
}

/// What a card says its provider asks, as words to end a line with: `; states a price of 0.10 USDC
/// per million input tokens and 0.30 per million output tokens (its own statement; nothing is
/// charged from a card)`, or nothing when it states none or uses a unit this version doesn't know.
pub fn stated_price_words(card: &Card) -> String {
    match &card.rate_card {
        Some(r) if r.unit == crate::prices::UNIT && (r.in_per_mtok > 0 || r.out_per_mtok > 0) => format!(
            "; states a price of {} USDC per million input tokens and {} per million output tokens (its own statement; nothing is charged from a card)",
            crate::prices::format_usdc(r.in_per_mtok),
            crate::prices::format_usdc(r.out_per_mtok)
        ),
        _ => String::new(),
    }
}

/// [`run_export_priced`] for a card with no stated price.
#[allow(clippy::too_many_arguments)]
pub fn run_export(
    model: &str,
    share_policy_file: Option<PathBuf>,
    ttl_secs: u64,
    pricing: PricingMode,
    region: Option<String>,
    identity_path: &Path,
    now_ms: u64,
    swarm_public_key: Option<String>,
    swarms_dir: Option<PathBuf>,
    built_in: Vec<DetectedModel>,
) -> Result<CardExport, String> {
    run_export_priced(model, share_policy_file, ttl_secs, pricing, region, identity_path, now_ms, swarm_public_key, swarms_dir, built_in, None)
}

/// [`run_export_card`] for a public or group card whose source comes from the share policy.
#[allow(clippy::too_many_arguments)]
pub fn run_export_priced(
    model: &str,
    share_policy_file: Option<PathBuf>,
    ttl_secs: u64,
    pricing: PricingMode,
    region: Option<String>,
    identity_path: &Path,
    now_ms: u64,
    swarm_public_key: Option<String>,
    swarms_dir: Option<PathBuf>,
    built_in: Vec<DetectedModel>,
    rate: Option<crate::prices::Price>,
) -> Result<CardExport, String> {
    run_export_card(model, share_policy_file, ttl_secs, pricing, region, identity_path, now_ms, swarm_public_key, swarms_dir, built_in, rate, None, SourceArg::FromPolicy)
}

/// Run the `card export` subcommand: load the identity, detect `model` locally, run the reach gate,
/// then build + sign the card. Three modes: a PUBLIC card (no `--swarm`) requires the model to be
/// Global + consented; a PRIVATE card (`--swarm <pk>`, M4) requires the model to be shared with reach
/// Private and the node to OWN that swarm (`--swarms-dir`), so the card names the swarm its provider
/// gates on; a HOLDER card (`holder`, cards-access §4.2) requires the model to be shared with reach
/// Holder, gets a fresh salt, derives its key from `card-links.key`, is kept in the made-cards list
/// as active (refused if it can't be), and its link with the key is returned as `magnet`.
/// `now_ms` is injected (no hidden clock).
#[allow(clippy::too_many_arguments)]
pub fn run_export_card(
    model: &str,
    share_policy_file: Option<PathBuf>,
    ttl_secs: u64,
    pricing: PricingMode,
    region: Option<String>,
    identity_path: &Path,
    now_ms: u64,
    swarm_public_key: Option<String>,
    swarms_dir: Option<PathBuf>,
    // Models of an engine detection can't see (the built-in engine runs inside the provider's own
    // process), described by the caller; detected as if an engine had reported them.
    built_in: Vec<DetectedModel>,
    // The seller's price for the model, when it states one: the card then says "paid" and carries it.
    rate: Option<crate::prices::Price>,
    holder: Option<HolderExport>,
    source: SourceArg,
) -> Result<CardExport, String> {
    if holder.is_some() && swarm_public_key.as_deref().is_some_and(|s| !s.is_empty()) {
        return Err("A card is for a group or for the people who hold it, not both.".into());
    }
    if let SourceArg::Given(l) = &source {
        if openhydra_network::source_link::parse(l).is_none() {
            return Err(format!(
                "{l:?} is not a source link. Use hf:<org>/<repo>@<revision>, ollama:<namespace>/<model>@<tag> or hf-ollama:<org>/<repo>@<tag>."
            ));
        }
    }
    // Export gate, part 1 — fail-closed without a policy file (checked FIRST so it fails fast and is
    // testable without a live engine). Review fix (MODERATE): previously `None` fell back to
    // `share_all()`, so `card export --model X` with the flag omitted would export a model the user
    // had marked private. A card carries reach, so refuse unless the policy confirms the model's reach.
    // Name the model as detection and the share policy do: a llama.cpp `.gguf` path becomes its file
    // stem, so `--model /models/x.gguf` (the engine's own id) finds the detected `x`.
    let model = crate::adapter::normalize_engine_ref(model);
    let model = model.as_str();
    let policy_file = share_policy_file.ok_or_else(|| {
        format!(
            "refusing to export {model:?} without --share-policy-file — pass the share-policy file to \
             run the reach/consent gate"
        )
    })?;
    let policy = crate::share_policy::SharePolicy::load(&policy_file)
        .map_err(|e| format!("read share policy {}: {e}", policy_file.display()))?;

    let id = openhydra_network::identity::Identity::load_or_create(identity_path)
        .map_err(|e| format!("load identity: {e}"))?;

    // Detect the model on a local engine (fast localhost probes; no swarm). Models of the built-in
    // engine, when the caller describes some, are the only ones: the provider running that engine
    // serves only them (and names them among themselves), and a same-named model on another engine
    // running here must not lend the card its weights.
    let engines = if built_in.is_empty() { crate::detect::detect_engines() } else { Vec::new() };
    let all: Vec<&DetectedModel> = engines.iter().flat_map(|e| &e.models).chain(built_in.iter()).collect();
    // The name the provider announces each model under: assigned over every detected model, as its
    // announce pass does. `--model` may be either name (a ComfyUI checkpoint's file name, or the stem
    // it is announced and carded under).
    // A model LM Studio renamed keeps its name on the network, as the provider's announce pass keeps
    // it: a card made after the rename names what the holder gate compares (17 Dec 2026).
    let mut names = crate::provider::PublicNames::from_engine_refs(all.iter().map(|m| m.engine_ref.as_str()));
    let found: std::collections::BTreeSet<String> = all.iter().map(|m| m.engine_ref.clone()).collect();
    names.keep_old(policy.old_names(&found));
    let detected = detected_for(&all, &names, model).ok_or_else(|| {
        format!("model {model:?} is not detected on any local engine — start the engine that serves it, then retry")
    })?;
    // A decision model doesn't chat, so nobody could use a card for it (18 Dec 2026).
    if detected.decision_only() {
        return Err(format!("model {model:?} is a decision model: it answers yes or no, picks a label or gives a score, and doesn't chat. OpenHydra can't share it yet, so it can't have a card"));
    }

    // Export gate, part 2 — reach-dependent:
    if holder.is_some() {
        // HOLDER card: the model must be shared with "only people who hold a card". An uncensored
        // name without the operator's agreement reads as Device here (decision D10).
        if !policy.is_shared(&detected.engine_ref) {
            return Err(format!("model {model:?} is not shared, so it can't have a card"));
        }
        if policy.scope_of(&detected.engine_ref) != crate::share_policy::Scope::Holder {
            return Err(format!(
                "model {model:?} isn't shared with \"only people who hold a card\": set who can use it to that first"
            ));
        }
    }
    let swarm_binding = match swarm_public_key.filter(|s| !s.is_empty()) {
        // M4 PRIVATE card: bind to a swarm. The model must be shared + Private (not a public model),
        // and we must OWN that swarm — the provider's serve gate only authorizes credentials for
        // swarms it owns, so a card naming a swarm we don't own would be unusable. Verified against
        // the swarms dir.
        Some(pk) => {
            if !policy.is_shared(&detected.engine_ref) {
                return Err(format!("model {model:?} is not shared, so it can't be exported"));
            }
            if policy.scope_of(&detected.engine_ref) != crate::share_policy::Scope::Private {
                return Err(format!(
                    "model {model:?} is not Private — a swarm-bound card is for a private model; set \
                     its reach to Private first (or export a public card without --swarm)"
                ));
            }
            let dir = swarms_dir.ok_or_else(|| {
                "a swarm-bound card needs --swarms-dir to confirm you own the swarm".to_string()
            })?;
            match crate::swarms::read_swarm(&dir, &pk)? {
                Some(rec) if rec.role == crate::swarms::SwarmRole::Owner => {}
                _ => {
                    return Err(format!(
                        "you don't own swarm {pk} — only a swarm's owner can issue a card for it"
                    ))
                }
            }
            card_swarm_allowed(&policy, &detected.engine_ref, model, &pk)?;
            Some(pk)
        }
        None if holder.is_some() => None,
        // PUBLIC card: only a globally-shared, consented model may become one.
        None => {
            if !policy.announce_globally(&detected.engine_ref) {
                return Err(format!(
                    "model {model:?} is not shared to the global network (or its global-publish consent \
                     is missing) — set the model's reach to Global, or pass --swarm to export a private card"
                ));
            }
            None
        }
    };

    let public_id = names.public(&detected.engine_ref).to_string();
    let mut card = build_card(detected, &public_id, &id.openhydra_peer_id, now_ms, ttl_secs, pricing, region, swarm_binding);
    // A stated price rides the card's own (signed) rate fields, in micro-USDC for a million tokens.
    // It is the seller's statement: nothing charges from a card.
    if let Some(price) = rate.filter(|p| !p.is_zero()) {
        card.pricing_mode = PricingMode::Paid;
        card.rate_card = Some(openhydra_network::card::RateCard { in_per_mtok: price.in_micros, out_per_mtok: price.out_micros, unit: crate::prices::UNIT.to_string() });
    }
    card.source = match source {
        SourceArg::FromPolicy => policy.source_of(&detected.engine_ref).unwrap_or_default().to_string(),
        SourceArg::PolicyOrFound(found) => crate::source_links::pick(policy.source_of(&detected.engine_ref), found.as_deref()).unwrap_or_default(),
        SourceArg::Given(l) => l,
        SourceArg::Omit => String::new(),
    };
    // The engine's own tool-calling report goes only on a card that is schema 3 anyway (it works as a
    // key, or it states a source): a plain public or group card stays readable by v0.3.25.
    if holder.is_some() || !card.source.is_empty() {
        card.capability.tool_calling = detected.tool_calling.card_statement();
    }
    let Some(h) = holder else {
        let signed = sign_card(card, &id.keypair).map_err(|e| e.to_string())?;
        let magnet = signed.to_magnet().map_err(|e| e.to_string())?;
        let summary = make_summary(&signed, &id).ok();
        return Ok(CardExport { card: signed, magnet, summary });
    };
    // A holder card: a fresh salt, its key derived from this computer's card-links key (design D2),
    // the public half signed into the card. Kept as active BEFORE the link is handed out: a card
    // the list can't keep is never given out (it couldn't be served or cancelled).
    let salt = crate::made_cards::new_card_salt();
    let secret = crate::made_cards::derive_secret(&h.links_key, &salt)?;
    card.holder_key = secret.public_key_hex();
    // Strangers holding the card can send it anything: say so when the name says it is uncensored.
    if policy.named_uncensored(&detected.engine_ref) || crate::share_policy::is_uncensored_name(&public_id) {
        card.aup_flags.uncensored = true;
    }
    let signed = sign_card(card, &id.keypair).map_err(|e| e.to_string())?;
    crate::made_cards::record_holder(&h.made_cards, &signed, &salt, now_ms)?;
    let magnet = CardLink { card: signed.clone(), holder_secret: Some(secret) }.to_magnet().map_err(|e| e.to_string())?;
    // The summary carries no secret: the key stays in the magnet, after the link's `#`.
    let summary = make_summary(&signed, &id).ok();
    Ok(CardExport { card: signed, magnet, summary })
}

/// The file extension the desktop app opens cards from (a double-click on one imports it).
pub const CARD_FILE_EXTENSION: &str = "openhydra";

/// `path` ending in `.openhydra`: as given when it already does, otherwise with the extension added
/// after the whole name (`Qwen2.5-7B` → `Qwen2.5-7B.openhydra`, not `Qwen2.openhydra`).
pub fn card_file_path(path: &Path) -> PathBuf {
    let has_ext = path.extension().is_some_and(|e| e.eq_ignore_ascii_case(CARD_FILE_EXTENSION));
    if has_ext {
        path.to_path_buf()
    } else {
        let mut p = path.as_os_str().to_owned();
        p.push(".");
        p.push(CARD_FILE_EXTENSION);
        PathBuf::from(p)
    }
}

/// Save `card` as a `.openhydra` file at `path` (the extension added when it isn't there, see
/// [`card_file_path`]), and return where it was written. The file holds the card's JSON, which is
/// what the app opens and `card import --file` reads. The card is verified first (signature, expiry,
/// privacy, schema), so a file is never written for a card nobody could import.
///
/// An existing file is replaced only with `overwrite` (a save dialog asks first; the command line
/// asks for `--force`), and only when it is itself a card: `--force` with a mistyped path must not
/// destroy a key or a document. A link is never followed. The new file is written beside the old one
/// and renamed over it, so a failed write leaves the old card whole.
pub fn write_card_file(path: &Path, card: &Card, overwrite: bool, now_ms: u64) -> Result<PathBuf, String> {
    write_card_link_file(path, &CardLink::public(card.clone()), overwrite, now_ms)
}

/// [`write_card_file`] for a card as it travels: a holder card's file carries its key beside it
/// (`holder_secret`), and is then written readable by this user only (0600 on Unix).
pub fn write_card_link_file(path: &Path, link: &CardLink, overwrite: bool, now_ms: u64) -> Result<PathBuf, String> {
    let card = &link.card;
    verify_card(card, now_ms).map_err(|e| format!("not saving an invalid card: {e}"))?;
    let keyed = link.usable_secret().is_some();
    let path = card_file_path(path);
    let shown = path.display();
    let json = link.to_file_json().map_err(|e| e.to_string())?;
    let mut body = json.into_bytes();
    body.push(b'\n');
    let open_new = |p: &Path| {
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        if keyed {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        #[cfg(not(unix))]
        let _ = keyed;
        o.open(p)
    };
    match std::fs::symlink_metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // A new file: never replaces anything that appears meanwhile.
            let mut file = open_new(&path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    format!("{shown} already exists (pass --force to replace it)")
                } else {
                    format!("{shown}: {e}")
                }
            })?;
            use std::io::Write;
            if let Err(e) = file.write_all(&body) {
                drop(file);
                let _ = std::fs::remove_file(&path);
                return Err(format!("{shown}: {e}"));
            }
            Ok(path)
        }
        Err(e) => Err(format!("{shown}: {e}")),
        Ok(_) if !overwrite => Err(format!("{shown} already exists (pass --force to replace it)")),
        Ok(meta) if !meta.file_type().is_file() => {
            Err(format!("{shown} is not a regular file (a link or a folder); not replacing it"))
        }
        Ok(_) => {
            let old = std::fs::read(&path).map_err(|e| format!("{shown}: {e}"))?;
            let is_card = std::str::from_utf8(&old).ok().is_some_and(|t| Card::from_json(t.trim()).is_ok());
            if !is_card {
                return Err(format!("{shown} exists and is not a card; not replacing it"));
            }
            // Beside it (so the rename stays on one file system), under a name nothing else uses.
            let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
            let mut tmp_name = path.file_name().unwrap_or_default().to_owned();
            tmp_name.push(format!(".{}-{nanos}.tmp", std::process::id()));
            let tmp = path.with_file_name(tmp_name);
            let written = open_new(&tmp).and_then(|mut f| {
                use std::io::Write;
                f.write_all(&body)?;
                f.sync_all()
            });
            if let Err(e) = written.and_then(|_| std::fs::rename(&tmp, &path)) {
                let _ = std::fs::remove_file(&tmp);
                return Err(format!("{shown}: {e}"));
            }
            Ok(path)
        }
    }
}

/// A file name for `model`'s card: the name the model is announced under (so an engine's path, e.g.
/// llama.cpp's `/Users/alice/models/x.gguf`, leaves only `x`: no folder or user name travels with
/// the file) with anything a file system dislikes replaced, and the `.openhydra` extension (e.g.
/// `Qwen/Qwen2.5-7B-Instruct` → `Qwen-Qwen2.5-7B-Instruct.openhydra`).
pub fn card_file_name(model: &str) -> String {
    let public = openhydra_protocol::model_id::public_model_id(model);
    let stem: String = public
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '-' })
        .collect();
    let stem = stem.trim_matches(|c| c == '-' || c == '.');
    format!("{}.{CARD_FILE_EXTENSION}", if stem.is_empty() { "model" } else { stem })
}

/// Parse a card from either a magnet string (`openhydra:card:...`) or JSON, then fully verify it
/// (signature, key↔peer-id binding, privacy, schema, expiry). The shared parse+verify entry point for
/// `card verify` and, later, import. `now_ms` is injected.
pub fn parse_and_verify(
    input: &str,
    now_ms: u64,
) -> Result<openhydra_network::card::VerifiedCard, String> {
    parse_link_and_verify(input, now_ms).map(|(v, _)| v)
}

/// [`parse_and_verify`], also saying what the link holds of a holder card's key
/// ([`HolderKeyState`]: `Missing` and `Mismatch` are both "this card is missing its key"). The key
/// itself is not returned.
pub fn parse_link_and_verify(
    input: &str,
    now_ms: u64,
) -> Result<(openhydra_network::card::VerifiedCard, HolderKeyState), String> {
    let link = CardLink::parse(input).map_err(|e| e.to_string())?;
    let v = verify_card(&link.card, now_ms).map_err(|e| e.to_string())?;
    Ok((v, link.key_state()))
}

/// What a verified card says about who may use it and where its model came from, as words to end
/// `card verify`'s line with.
pub fn card_reach_words(card: &Card, key: HolderKeyState) -> String {
    let mut out = String::new();
    match key {
        HolderKeyState::Present => out.push_str("; works as a key: anyone who has this link can use the model (the key is in the link)"),
        HolderKeyState::Missing | HolderKeyState::Mismatch => out.push_str("; works as a key, but this card is missing its key: ask the person who sent it for the full link"),
        HolderKeyState::NotHolder if card.is_private() => out.push_str("; for members of one private group"),
        HolderKeyState::NotHolder => {}
    }
    match card.source_link() {
        Some(l) => out.push_str(&format!("; source {} (stated by whoever signed the card)", l.to_link())),
        None if !card.source.is_empty() => out.push_str("; names a source this version doesn't read"),
        None => {}
    }
    out
}

// ── import store: verified cards routed by peer id without live discovery ──

/// Map a verified card to the consumer's discovery record. Host/port are left empty on purpose — the
/// dial resolves the current address by `libp2p_peer_id` (the card's whole reason to exist), so the
/// only fields that matter are the ids, the model, and the capability hints used for ranking.
pub fn card_to_discovered(card: &Card) -> DiscoveredPeer {
    DiscoveredPeer {
        peer_id: card.openhydra_peer_id.clone(),
        libp2p_peer_id: card.libp2p_peer_id.clone(),
        // The provider's key, for the answer's co-signed receipt (item 1, 11 Dec 2026): without it
        // the gateway had no key to address a receipt to, so a card-only route (a key card's
        // always) left no receipt on either side and booked no credit. It proves what a network
        // record's key proves, no more: `verify_card` binds it to the dialled `libp2p_peer_id` and
        // to `openhydra_peer_id` (every card read is verified), and the receipt is co-signed over
        // the connection to that peer, for a serve it recorded. Credit stays trust-capped as for
        // any provider (a computer new to the gateway counts ×1).
        public_key: card.public_key.clone(),
        model_id: card.model_id.clone(),
        canonical_model_id: card.canonical_id.clone(),
        context_length: card.capability.context_length,
        max_output_tokens: card.capability.max_output_tokens,
        // M4: a private card carries its swarm binding through to routing, so the consumer presents
        // the matching credential (and only on this private route).
        swarm_public_key: card.swarm_public_key.clone(),
        // A holder card's key: the consumer proves the card to this provider, and only to it.
        holder_key: card.holder_key.clone(),
        // The source the card states, when this build reads it.
        source: card.source_link().map(|l| l.to_link()).unwrap_or_default(),
        ..Default::default()
    }
}

/// How imported cards pin a requested model. A request names a model, never a card; when an
/// imported card names that model, the card's providers serve it rather than anyone announcing the
/// same name.
#[derive(Debug, Clone)]
pub enum CardPin {
    /// No imported card names it: routed as any model is.
    None,
    /// A private card names it: only these providers (and this machine's own), never anyone found
    /// on the network, and the network isn't asked about it. Not on a keyed private network, where
    /// every node is the organisation's: there its providers are pooled with the others of the name.
    Private {
        /// Its unexpired private cards' providers (none once every such card has expired).
        peers: Vec<DiscoveredPeer>,
        /// The swarms its private cards (expired ones too) name.
        swarms: Vec<String>,
    },
    /// Public cards name it: these providers first; another provider only as a fallback, and only
    /// one announcing one of these exact versions (canonical ids; empty when the cards state none).
    Public { peers: Vec<DiscoveredPeer>, canonicals: Vec<String> },
    /// A holder card names it (cards-access §2.9, D7): only its provider, with the card's proof;
    /// never anyone else, and still pinned once every such card has expired (then `peers` is empty
    /// and the model fails clearly). A private card for the same name wins.
    Holder {
        /// Its unexpired holder cards' providers whose key this computer holds.
        peers: Vec<DiscoveredPeer>,
        /// Whether this computer holds the key of any holder card for the name (expired ones too).
        holds_key: bool,
    },
}

/// What a gateway does when a public card's providers can't serve (offline, overloaded, refused).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CardFallback {
    /// Fail with the reason and how many others could serve, so a person can choose.
    Ask,
    /// Use another provider announcing the same exact version, and say so in the reply.
    SameVersion,
    /// Fail; never use another provider.
    Never,
}

impl CardFallback {
    /// From `ask` / `same-version` / `never` (case and surrounding space ignored).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ask" => Some(Self::Ask),
            "same-version" | "same_version" => Some(Self::SameVersion),
            "never" => Some(Self::Never),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::SameVersion => "same-version",
            Self::Never => "never",
        }
    }
}

/// The saved fallback choices, by model (`<cards file stem>.prefs.json` beside the cards file).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CardPrefs {
    #[serde(default)]
    pub fallback: std::collections::BTreeMap<String, CardFallback>,
}

/// Where the saved choices for the cards file `cards` live: `cards.json` → `cards.prefs.json`.
pub fn prefs_path(cards: &Path) -> PathBuf {
    let stem = cards.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "cards".into());
    cards.with_file_name(format!("{stem}.prefs.json"))
}

/// Read the saved choices; missing or unreadable → none saved.
pub fn read_card_prefs(path: &Path) -> CardPrefs {
    std::fs::read_to_string(path).ok().and_then(|s| serde_json::from_str(crate::bom::strip(&s)).ok()).unwrap_or_default()
}

/// Save (or, with `None`, clear) the fallback choice for `model` beside the cards file `cards`.
///
/// The CLI and the app can both write it, so a write holds a lock file beside it (two at once would
/// otherwise lose one's choice), and a file that doesn't parse is refused rather than replaced
/// (that would wipe the other models' choices). The new file is written under a fresh name, never
/// through a link, then renamed into place.
pub fn set_card_fallback(cards: &Path, model: &str, choice: Option<CardFallback>) -> Result<CardPrefs, String> {
    let path = prefs_path(cards);
    let _lock = PrefsLock::acquire(&path)?;
    let mut prefs = match std::fs::read_to_string(&path) {
        Ok(text) if text.trim().is_empty() => CardPrefs::default(),
        Ok(text) => serde_json::from_str(crate::bom::strip(&text))
            .map_err(|e| format!("{} doesn't parse ({e}); fix or remove it first", path.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => CardPrefs::default(),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    match choice {
        Some(c) => {
            prefs.fallback.insert(model.to_string(), c);
        }
        None => {
            prefs.fallback.remove(model);
        }
    }
    let json = serde_json::to_string_pretty(&prefs).map_err(|e| e.to_string())?;
    // This user's only from the first byte (Linux confirm run 11 Dec).
    crate::file_access::write_private(&path, json.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(prefs)
}

/// A lock file beside the saved choices, held while they are rewritten ([`set_card_fallback`]).
struct PrefsLock(PathBuf);

impl PrefsLock {
    /// Wait (up to ~2 s) for the lock. One older than 30 s is a writer that died holding it: taken over.
    fn acquire(prefs: &Path) -> Result<Self, String> {
        let mut name = prefs.file_name().unwrap_or_default().to_owned();
        name.push(".lock");
        let lock = prefs.with_file_name(name);
        for _ in 0..100 {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&lock) {
                Ok(_) => return Ok(PrefsLock(lock)),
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
                Err(e) => return Err(format!("{}: {e}", lock.display())),
            }
        }
        Err(format!("{} is held by another writer; try again", lock.display()))
    }
}

impl Drop for PrefsLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Read a cards file (a JSON array of [`Card`]). Missing/empty → `[]`; a parse error is surfaced.
pub fn read_cards_file(path: &Path) -> Result<Vec<Card>, String> {
    match std::fs::read_to_string(path) {
        Ok(s) if s.trim().is_empty() => Ok(Vec::new()),
        Ok(s) => serde_json::from_str(crate::bom::strip(&s)).map_err(|e| format!("parse cards file: {e}")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("read cards file: {e}")),
    }
}

/// Atomically write the cards array (temp + rename, same dir).
fn write_cards_file(path: &Path, cards: &[Card]) -> Result<(), String> {
    let json = serde_json::to_string_pretty(cards).map_err(|e| format!("encode cards: {e}"))?;
    // This user's only from the first byte (Linux confirm run 11 Dec).
    crate::file_access::write_private(path, json.as_bytes()).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Add a verified card to the file, replacing any existing entry for the same `(libp2p_peer_id,
/// model_id)` (a re-import refreshes rather than duplicates). Atomic.
pub fn add_card(path: &Path, card: &Card) -> Result<(), String> {
    // A holder card is added only with its key ([`add_card_link`]).
    if card.is_holder() {
        return Err("This card is missing its key. Ask the person who sent it for the full link.".into());
    }
    let mut cards = read_cards_file(path)?;
    cards.retain(|c| !(c.libp2p_peer_id == card.libp2p_peer_id && c.model_id == card.model_id));
    cards.push(card.clone());
    write_cards_file(path, &cards)?;
    // A holder card it replaced leaves no key behind (review 1, L2).
    sweep_secrets(path)
}

/// Remove every kept key whose holder card isn't in the cards file `path` any more (a card replaced
/// or removed, also by an older app that rewrote the file). Nothing to do: nothing written.
pub fn sweep_secrets(path: &Path) -> Result<(), String> {
    let secrets = secrets_path(path);
    if !secrets.exists() {
        return Ok(());
    }
    let Ok(cards) = read_cards_file(path) else { return Ok(()) };
    let held: std::collections::BTreeSet<String> = cards.iter().filter(|c| c.is_holder()).map(|c| c.holder_key.clone()).collect();
    let stale = read_secrets(&secrets).keys().any(|k| !held.contains(k));
    let raw_stale = std::fs::read(&secrets)
        .ok()
        .and_then(|r| serde_json::from_slice::<SecretsFile>(crate::bom::strip_bytes(&r)).ok())
        .is_some_and(|f| f.links.keys().any(|k| !held.contains(k)));
    if stale || raw_stale {
        change_secrets(&secrets, |m| m.retain(|k, _| held.contains(k)))?;
    }
    Ok(())
}

/// Remove every card matching `(libp2p_peer_id, model_id)`, and the key of each holder card removed.
/// Returns how many were removed.
pub fn remove_card(path: &Path, libp2p_peer_id: &str, model_id: &str) -> Result<usize, String> {
    let mut cards = read_cards_file(path)?;
    let before = cards.len();
    let gone: Vec<String> = cards.iter().filter(|c| c.libp2p_peer_id == libp2p_peer_id && c.model_id == model_id && c.is_holder()).map(|c| c.holder_key.clone()).collect();
    cards.retain(|c| !(c.libp2p_peer_id == libp2p_peer_id && c.model_id == model_id));
    let removed = before - cards.len();
    if removed > 0 {
        write_cards_file(path, &cards)?;
    }
    // A removed card's key goes too (also when an earlier removal left it behind).
    let secrets = secrets_path(path);
    if !gone.is_empty() || read_secrets(&secrets).values().any(|l| l.card.libp2p_peer_id == libp2p_peer_id && l.card.model_id == model_id) {
        change_secrets(&secrets, |m| m.retain(|k, l| !(gone.contains(k) || (l.card.libp2p_peer_id == libp2p_peer_id && l.card.model_id == model_id))))?;
    }
    Ok(removed)
}

// ── holder cards' keys on the holder's computer (D16) ──

/// Where the keys of the holder cards in the cards file `cards` are kept: `card-secrets.json` beside
/// `cards.json` (`<stem>.secrets.json` beside any other name). Readable by this user only, written
/// whole under a fresh name and renamed into place. Each entry is the card's whole link (card and
/// key), by its `holder_key`.
pub fn secrets_path(cards: &Path) -> PathBuf {
    let stem = cards.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "cards".into());
    if stem == "cards" {
        cards.with_file_name("card-secrets.json")
    } else {
        cards.with_file_name(format!("{stem}.secrets.json"))
    }
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
struct SecretsFile {
    version: u32,
    #[serde(default)]
    links: std::collections::BTreeMap<String, String>,
}

/// The holder links kept at `path` whose key is their own card's. Missing or damaged: none.
fn read_secrets(path: &Path) -> std::collections::BTreeMap<String, CardLink> {
    std::fs::read(path)
        .ok()
        .and_then(|r| serde_json::from_slice::<SecretsFile>(crate::bom::strip_bytes(&r)).ok())
        .map(|f| {
            f.links
                .into_iter()
                .filter_map(|(k, l)| CardLink::from_magnet(&l).ok().filter(|l| l.key_state() == HolderKeyState::Present && l.card.holder_key == k).map(|l| (k, l)))
                .collect()
        })
        .unwrap_or_default()
}

/// Rewrite the kept keys under the lock, 0600.
fn change_secrets(path: &Path, f: impl FnOnce(&mut std::collections::BTreeMap<String, CardLink>)) -> Result<(), String> {
    let _lock = PrefsLock::acquire(path)?;
    let mut m = read_secrets(path);
    f(&mut m);
    let mut links = std::collections::BTreeMap::new();
    for (k, l) in &m {
        links.insert(k.clone(), l.to_magnet().map_err(|e| e.to_string())?);
    }
    let json = serde_json::to_vec_pretty(&SecretsFile { version: 1, links }).map_err(|e| e.to_string())?;
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let mut tmp_name = path.file_name().unwrap_or_default().to_owned();
    tmp_name.push(format!(".{}-{nanos}.tmp", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    let written = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        let mut file = o.open(&tmp)?;
        file.write_all(&json)?;
        file.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    written.map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("Couldn't keep the card's key: {e}")
    })
}

/// Add a card as it travels (a link or a file, see [`CardLink`]): a public or group card as
/// [`add_card`] does; a holder card only with its own key, which is kept in [`secrets_path`] (never
/// in the cards file), before the card is added.
pub fn add_card_link(path: &Path, link: &CardLink, now_ms: u64) -> Result<(), String> {
    verify_card(&link.card, now_ms).map_err(|e| e.to_string())?;
    if !link.card.is_holder() {
        return add_card(path, &link.card);
    }
    if link.key_state() != HolderKeyState::Present {
        return Err("This card is missing its key. Ask the person who sent it for the full link.".into());
    }
    let secrets = secrets_path(path);
    let mut cards = read_cards_file(path)?;
    // A card for the same provider and model is replaced, and its key goes with it.
    let replaced: Vec<String> = cards
        .iter()
        .filter(|c| c.libp2p_peer_id == link.card.libp2p_peer_id && c.model_id == link.card.model_id && c.holder_key != link.card.holder_key)
        .map(|c| c.holder_key.clone())
        .filter(|k| !k.is_empty())
        .collect();
    change_secrets(&secrets, |m| {
        m.retain(|k, _| !replaced.contains(k));
        m.insert(link.card.holder_key.clone(), link.clone());
    })?;
    cards.retain(|c| !(c.libp2p_peer_id == link.card.libp2p_peer_id && c.model_id == link.card.model_id));
    cards.push(link.card.clone());
    write_cards_file(path, &cards).inspect_err(|_| {
        let _ = change_secrets(&secrets, |m| {
            m.remove(&link.card.holder_key);
        });
    })
}

/// A hot-reloaded set of imported cards the consumer merges into discovery. Re-reads + re-verifies
/// the file only when its (mtime, size) changes, so a `providers_for` call on the serve path is a
/// cheap `stat` in steady state. Verification happens on load (signature/privacy/schema; a bad or
/// already-expired card is dropped); expiry is re-checked per query so a card that lapses while
/// cached stops being offered.
pub struct CardStore {
    path: PathBuf,
    cache: Mutex<CardCache>,
    /// Private swarms v2 (2 Dec 2026): the models the gateway's swarms advertise, routed as private
    /// cards are (pinned to the swarm's providers, never the public network).
    swarms: Mutex<Option<Arc<crate::swarm_sync::SwarmDirectory>>>,
}

#[derive(Default)]
struct CardCache {
    /// The raw file content last parsed (`Some("")` for absent/empty; `None` until first load).
    /// Content-based (not `(mtime,size)`), so an equal-size content swap or a metadata() error can't
    /// leave stale cards — a small local file re-read per query is cheap; the expensive per-card
    /// verify still runs only when the content actually changed.
    raw: Option<String>,
    /// Cards that verified at load time (expiry re-checked per query).
    cards: Vec<Card>,
}

impl CardStore {
    pub fn new(path: PathBuf) -> Arc<Self> {
        Arc::new(Self { path, cache: Mutex::new(CardCache::default()), swarms: Mutex::new(None) })
    }

    /// Route the models of this directory's swarms as private cards.
    pub fn attach_swarm_directory(&self, directory: Arc<crate::swarm_sync::SwarmDirectory>) {
        *self.swarms.lock().unwrap_or_else(|e| e.into_inner()) = Some(directory);
    }

    fn swarm_directory(&self) -> Option<Arc<crate::swarm_sync::SwarmDirectory>> {
        self.swarms.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The models of this gateway's swarms now: (model, swarm, provider peer id) for each provider.
    pub fn swarm_models(&self, now_ms: u64) -> Vec<(String, String, String)> {
        self.swarm_directory()
            .map(|d| d.models(now_ms).into_iter().map(|m| (m.model_id, m.swarm_public_key, m.provider_peer_id)).collect())
            .unwrap_or_default()
    }

    /// Re-read + re-verify iff the file's CONTENT changed. A missing file means no cards. A file
    /// that can't be read or parsed keeps the cards last read (and says so): an empty list would
    /// drop every private card's pin at once, and its model would then be routed to anyone
    /// announcing the name. Cards are kept when their signature is good even once expired: queries
    /// leave them out, but a private one still pins its model ([`pin_for`](Self::pin_for)).
    /// Poison-tolerant lock.
    fn refresh(&self, _now_ms: u64) {
        let raw = match std::fs::read_to_string(&self.path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => {
                tracing::warn!(path = %self.path.display(), error = %e, "can't read the imported cards; keeping the ones last read");
                return;
            }
        };
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if c.raw.as_deref() == Some(raw.as_str()) {
            return;
        }
        let parsed: Vec<Card> = if raw.trim().is_empty() {
            Vec::new()
        } else {
            match serde_json::from_str(crate::bom::strip(&raw)) {
                Ok(cards) => cards,
                Err(e) => {
                    tracing::warn!(path = %self.path.display(), error = %e, "the imported cards file doesn't parse; keeping the cards last read");
                    return;
                }
            }
        };
        // Signature checked as of a moment the card was valid, so an expired card is kept.
        c.cards = parsed.into_iter().filter(|card| verify_card(card, card.expires_at.saturating_sub(1)).is_ok()).collect();
        // A key whose card is gone (replaced, removed, or dropped by an older app) goes too.
        if let Err(e) = sweep_secrets(&self.path) {
            tracing::warn!(error = %e, "couldn't drop the key of a card that is gone");
        }
        c.raw = Some(raw);
    }

    /// Verified, unexpired card providers for `model_id`, as discovery records to dial by peer id.
    pub fn providers_for(&self, model_id: &str, now_ms: u64) -> Vec<DiscoveredPeer> {
        self.refresh(now_ms);
        let mut out: Vec<DiscoveredPeer> = {
            let c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            c.cards
                .iter()
                .filter(|card| card.model_id == model_id && now_ms < card.expires_at)
                .map(card_to_discovered)
                .collect()
        };
        if let Some(d) = self.swarm_directory() {
            for p in d.providers_for(model_id, now_ms) {
                if !out.iter().any(|o| o.libp2p_peer_id == p.libp2p_peer_id && o.swarm_public_key == p.swarm_public_key) {
                    out.push(p);
                }
            }
        }
        out
    }

    /// The key of the holder card `holder_key` for its provider `libp2p_peer_id`, when this computer
    /// holds it (the card's own key, for that provider only).
    pub fn holder_secret_for(&self, holder_key: &str, libp2p_peer_id: &str) -> Option<openhydra_network::card::HolderSecret> {
        if holder_key.is_empty() {
            return None;
        }
        read_secrets(&secrets_path(&self.path))
            .remove(holder_key)
            .filter(|l| l.card.libp2p_peer_id == libp2p_peer_id)
            .and_then(|l| l.holder_secret)
    }

    /// `(provider, model, link)` the adverts of this gateway's swarms state now (S13).
    pub fn swarm_sources(&self, now_ms: u64) -> Vec<(String, String, String)> {
        self.swarm_directory()
            .map(|d| d.models(now_ms).into_iter().map(|m| (m.provider_peer_id, m.model_id, m.source)).collect())
            .unwrap_or_default()
    }

    /// All currently-valid (verified, unexpired) cards — for the desktop "imported" list.
    pub fn valid_cards(&self, now_ms: u64) -> Vec<Card> {
        self.refresh(now_ms);
        let c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        c.cards.iter().filter(|card| now_ms < card.expires_at).cloned().collect()
    }

    /// How the imported cards pin `model_id` (see [`CardPin`]). A private card wins over a public one
    /// for the same name: once a private card names a model, the request never leaves its swarm.
    pub fn pin_for(&self, model_id: &str, now_ms: u64) -> CardPin {
        // A swarm listing the model pins it as a private card does (with the swarm's live providers).
        if let Some(d) = self.swarm_directory() {
            let swarms = d.pinned_swarms(model_id);
            if !swarms.is_empty() {
                // Fix plan G: an idle gateway's list may be minutes old: read it now (2 s at most).
                d.refresh_if_stale(&swarms);
                let pin = self.card_pin(model_id, now_ms);
                return pin_with_groups(pin, swarms, d.providers_for(model_id, now_ms));
            }
        }
        self.card_pin(model_id, now_ms)
    }

    /// The models the gateway's groups list (each with the groups listing it): those are pinned to
    /// the groups as a group card pins its model ([`Self::pin_for`]). Empty without groups.
    pub fn group_listed_models(&self) -> std::collections::BTreeMap<String, Vec<String>> {
        self.swarm_directory().map(|d| d.pinned_models()).unwrap_or_default()
    }

    fn card_pin(&self, model_id: &str, now_ms: u64) -> CardPin {
        self.refresh(now_ms);
        let c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let secrets = std::cell::OnceCell::new();
        let holds = |card: &Card| {
            secrets.get_or_init(|| read_secrets(&secrets_path(&self.path))).get(&card.holder_key).is_some_and(|l| l.card.libp2p_peer_id == card.libp2p_peer_id)
        };
        pin_of(&c.cards, &holds, model_id, now_ms)
    }
}

/// A group listing `model_id` (`swarms`, with its live providers `swarm_peers`) pins it as a group
/// card does, over any other card for the name ([`CardStore::pin_for`]).
pub fn pin_with_groups(mut pin: CardPin, swarms: Vec<String>, swarm_peers: Vec<DiscoveredPeer>) -> CardPin {
    if swarms.is_empty() {
        return pin;
    }
    match &mut pin {
        CardPin::Private { peers, swarms: s } => {
            peers.extend(swarm_peers);
            s.extend(swarms);
            s.sort();
            s.dedup();
            pin
        }
        _ => CardPin::Private { peers: swarm_peers, swarms },
    }
}

/// How the cards `all` pin `model_id` (see [`CardPin`]); `holds(card)`: whether this computer
/// holds that holder card's own key. The rule the gateway routes by (no group listings: see
/// [`pin_with_groups`]), callable on a list that isn't stored (what adding a card would make).
pub fn pin_of(all: &[Card], holds: &dyn Fn(&Card) -> bool, model_id: &str, now_ms: u64) -> CardPin {
    {
        // A private card pins its model even once it has expired: the model then fails (no
        // provider) until the card is renewed or removed, rather than going to anyone announcing
        // the name. Its expired providers aren't used.
        let private_named = all.iter().any(|card| card.model_id == model_id && !card.swarm_public_key.is_empty());
        let cards: Vec<&Card> = all.iter().filter(|card| card.model_id == model_id && now_ms < card.expires_at).collect();
        if private_named {
            let peers = cards.iter().filter(|c| !c.swarm_public_key.is_empty()).map(|c| card_to_discovered(c)).collect();
            let mut swarms: Vec<String> = all
                .iter()
                .filter(|card| card.model_id == model_id && !card.swarm_public_key.is_empty())
                .map(|card| card.swarm_public_key.to_ascii_lowercase())
                .collect();
            swarms.sort();
            swarms.dedup();
            return CardPin::Private { peers, swarms };
        }
        // A holder card pins its model like a private card (D7), even once expired.
        let holder: Vec<&Card> = all.iter().filter(|card| card.model_id == model_id && card.is_holder()).collect();
        if !holder.is_empty() {
            let peers = holder.iter().filter(|card| now_ms < card.expires_at && holds(card)).map(|card| card_to_discovered(card)).collect();
            return CardPin::Holder { peers, holds_key: holder.iter().any(|card| holds(card)) };
        }
        if cards.is_empty() {
            return CardPin::None;
        }
        let mut canonicals: Vec<String> = cards.iter().map(|c| c.canonical_id.clone()).filter(|c| !c.is_empty()).collect();
        canonicals.sort();
        canonicals.dedup();
        CardPin::Public { peers: cards.iter().map(|c| card_to_discovered(c)).collect(), canonicals }
    }
}

impl CardStore {
    /// The fallback choice saved for `model_id` (`card fallback`, the app's selector), if any.
    pub fn fallback_pref(&self, model_id: &str) -> Option<CardFallback> {
        read_card_prefs(&prefs_path(&self.path)).fallback.get(model_id).copied()
    }

    /// The peer ids of the providers of every unexpired imported card: the peers a gateway's cards
    /// let in (`--allow-swarm-peers`). Importing a card is a deliberate choice of that provider.
    pub fn provider_peer_ids(&self, now_ms: u64) -> std::collections::HashSet<String> {
        let mut peers: std::collections::HashSet<String> =
            self.valid_cards(now_ms).into_iter().map(|c| c.libp2p_peer_id).filter(|p| !p.is_empty()).collect();
        if let Some(d) = self.swarm_directory() {
            peers.extend(d.provider_peer_ids(None, now_ms));
        }
        peers
    }
}

/// `card export --model-dir` (the built-in Mac engine, 12 Dec 2026): the card's model name must be
/// one the running engine serves (`served`: the provider's `served_models`, or why it couldn't be
/// read). Names come from the engine, never from the person, and `--model-name` is typed: a card
/// naming a model the provider doesn't serve would be refused by it, or name another model.
pub fn check_built_in_served(model: &DetectedModel, served: &Result<Vec<String>, String>) -> Result<(), String> {
    let names = crate::provider::PublicNames::from_engine_refs([model.engine_ref.as_str()]);
    let name = names.public(&model.engine_ref);
    let served = served.as_ref().map_err(|why| {
        format!(
            "can't check the model's name against the engine: {why}. Start the provider that serves this folder \
             (`openhydra-agent provide --engine-kind mlx-swift --model-dir <folder> --status-bind 127.0.0.1:9464`, \
             or give its address with --status-url), then make the card again"
        )
    })?;
    if served.iter().any(|s| s == name) {
        return Ok(());
    }
    let what = if served.is_empty() {
        "it serves no model yet".to_string()
    } else {
        format!("it serves {}", served.iter().map(|s| format!("{s:?}")).collect::<Vec<_>>().join(", "))
    };
    Err(format!(
        "the running engine doesn't serve a model named {name:?}: {what}. A card takes its name from the engine: \
         give --model and --model-name the name it serves (the one its provider was started with), or leave \
         --model-name out when the provider was started without one"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn built_in(engine_ref: &str) -> DetectedModel {
        DetectedModel { engine_ref: engine_ref.into(), canonical_id: String::new(), family: String::new(), params: String::new(), quant: String::new(), size_bytes: 0, weight_digest: String::new(), tool_calling: Default::default(), decision: Default::default() }
    }

    /// 12 Dec 2026: the built-in engine's card takes the name the running engine serves, never a
    /// typed one that differs; the refusal says which names it serves.
    #[test]
    fn a_built_in_card_name_must_be_one_the_engine_serves() {
        let served = Ok(vec!["mlx-community/Qwen3-0.6B-8bit".to_string(), "other".to_string()]);
        assert_eq!(check_built_in_served(&built_in("mlx-community/Qwen3-0.6B-8bit"), &served), Ok(()));
        let err = check_built_in_served(&built_in("llama3:70b"), &served).unwrap_err();
        assert!(err.contains("doesn't serve a model named \"llama3:70b\""), "{err}");
        assert!(err.contains("\"mlx-community/Qwen3-0.6B-8bit\", \"other\""), "names what it serves: {err}");
        // Nothing served yet, and no provider to ask: refused, saying what to do.
        let none = check_built_in_served(&built_in("x"), &Ok(Vec::new())).unwrap_err();
        assert!(none.contains("it serves no model yet"), "{none}");
        let down = check_built_in_served(&built_in("x"), &Err("no provider answers at 127.0.0.1:9464".into())).unwrap_err();
        assert!(down.contains("no provider answers") && down.contains("Start the provider"), "{down}");
    }

    /// A folder-path name is compared under its network name, as the card carries it.
    #[test]
    fn a_built_in_card_name_is_compared_as_the_network_name() {
        let served = Ok(vec!["Qwen3-8B-4bit".to_string()]);
        assert_eq!(check_built_in_served(&built_in("/data/Qwen3-8B-4bit"), &served), Ok(()));
        assert!(check_built_in_served(&built_in("/data/Qwen3-8B-5bit"), &served).is_err());
    }

    fn detected(engine_ref: &str, canonical: &str, params: &str) -> DetectedModel {
        DetectedModel {
            engine_ref: engine_ref.to_string(),
            canonical_id: canonical.to_string(),
            family: "qwen3".to_string(),
            params: params.to_string(),
            quant: "int4".to_string(),
            size_bytes: 0,
            weight_digest: String::new(),
            tool_calling: Default::default(),
            decision: Default::default(),
        }
    }

    #[test]
    fn build_card_maps_fields_and_computes_expiry() {
        let m = detected("qwen3:1.7b", "qwen3/1.7b/int4/deadbeef", "1.7b");
        let c = build_card(&m, &m.engine_ref, "oh_abc", 1_000, 3600, PricingMode::Reciprocal, Some("in".into()), None);
        assert_eq!(c.openhydra_peer_id, "oh_abc");
        assert_eq!(c.model_id, "qwen3:1.7b");
        assert_eq!(c.canonical_id, "qwen3/1.7b/int4/deadbeef");
        assert_eq!(c.capability.params, "1.7b");
        assert_eq!(c.region.as_deref(), Some("in"));
        assert_eq!(c.expires_at, 1_000 + 3600 * 1000);
    }

    #[test]
    fn build_card_discloses_the_possession_digest_on_weight_hash() {
        // 2c: an engine that reports a possession digest has it carried onto the (signed)
        // weight_hash…
        let mut m = detected("qwen3:1.7b", "qwen3/1.7b/int4/deadbeef", "1.7b");
        m.weight_digest = "sha256:abc123".into();
        let c = build_card(&m, &m.engine_ref, "oh_abc", 0, 60, PricingMode::Reciprocal, None, None);
        assert_eq!(c.weight_hash, "sha256:abc123", "digest disclosed on the card");
        // …and an engine that reports none leaves weight_hash empty (byte-identical to before).
        let plain = detected("qwen3:1.7b", "qwen3/1.7b/int4/deadbeef", "1.7b"); // weight_digest = ""
        let pc = build_card(&plain, &plain.engine_ref, "oh_abc", 0, 60, PricingMode::Reciprocal, None, None);
        assert!(pc.weight_hash.is_empty(), "no digest → empty weight_hash");
    }

    #[test]
    fn build_card_with_a_swarm_binding_is_private() {
        let m = detected("qwen3:1.7b", "qwen3/1.7b/int4/deadbeef", "1.7b");
        let pk = "a".repeat(64);
        let c = build_card(&m, &m.engine_ref, "oh_abc", 0, 60, PricingMode::Reciprocal, None, Some(pk.clone()));
        assert_eq!(c.swarm_public_key, pk);
        assert!(c.is_private());
        // No binding → public.
        let pubc = build_card(&m, &m.engine_ref, "oh_abc", 0, 60, PricingMode::Reciprocal, None, None);
        assert!(!pubc.is_private());
    }

    #[test]
    fn build_card_uses_the_public_name_never_an_engine_path() {
        // An engine id that is a path (`-m /home/alice/...gguf`, a vLLM directory) is carded under the
        // name the provider announces, which is path-free.
        let m = detected(
            "/home/alice/models/Qwen3-1.7B-Q4_K_M.gguf",
            "qwen3/1.7b/int4/deadbeef",
            "1.7b",
        );
        let names = crate::provider::PublicNames::from_engine_refs([m.engine_ref.as_str()]);
        let c = build_card(&m, names.public(&m.engine_ref), "oh_abc", 0, 60, PricingMode::Reciprocal, None, None);
        assert_eq!(c.model_id, "Qwen3-1.7B-Q4_K_M");
        assert!(!c.model_id.contains('/') && !c.model_id.to_ascii_lowercase().contains(".gguf"));
        // The card would pass the sign-side privacy gate.
        assert!(openhydra_network::card::card_is_privacy_safe(&c).is_ok());
    }

    // ── import store ──

    fn an_identity() -> openhydra_network::identity::Identity {
        // A throwaway ed25519 identity (the temp key file is gone after this call; the keypair lives
        // in the returned value).
        let dir = tempfile::tempdir().unwrap();
        openhydra_network::identity::Identity::load_or_create(&dir.path().join("id.key")).unwrap()
    }

    fn signed_card(id: &openhydra_network::identity::Identity, model_id: &str, expires_at: u64) -> Card {
        let c = Card::new_unsigned(id.openhydra_peer_id.clone(), model_id, 1_000, expires_at);
        sign_card(c, &id.keypair).unwrap()
    }

    fn card_with(id: &openhydra_network::identity::Identity, model_id: &str, canonical: &str, swarm: &str, expires_at: u64) -> Card {
        let mut c = Card::new_unsigned(id.openhydra_peer_id.clone(), model_id, 1_000, expires_at);
        c.canonical_id = canonical.into();
        c.swarm_public_key = swarm.into();
        sign_card(c, &id.keypair).unwrap()
    }

    /// The router's rule as a function (the app's card check calls it on the list adding a card
    /// would make) gives what the store routes by, and a group listing a model pins it over cards.
    #[test]
    fn the_pin_rule_is_callable_and_group_listings_win() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cards.json");
        let (a, b) = (an_identity(), an_identity());
        add_card(&path, &signed_card(&a, "m", u64::MAX)).unwrap();
        add_card(&path, &signed_card(&b, "m", u64::MAX)).unwrap();
        let store = CardStore::new(path.clone());
        let cards = read_cards_file(&path).unwrap();
        let ids = |p: &CardPin| match p {
            CardPin::Public { peers, .. } | CardPin::Private { peers, .. } | CardPin::Holder { peers, .. } => {
                let mut v: Vec<String> = peers.iter().map(|p| p.libp2p_peer_id.clone()).collect();
                v.sort();
                v
            }
            CardPin::None => vec![],
        };
        let pure = pin_of(&cards, &|_| false, "m", 5);
        assert!(matches!(pure, CardPin::Public { .. }));
        assert_eq!(ids(&pure), ids(&store.pin_for("m", 5)));
        assert!(matches!(pin_of(&cards, &|_| false, "other", 5), CardPin::None));
        // A group listing the model: pinned to the group, the public cards unused.
        let d = crate::swarm_sync::SwarmDirectory::new();
        d.set_pins("ab", [&"m".to_string()]);
        store.attach_swarm_directory(d);
        assert_eq!(store.group_listed_models(), std::collections::BTreeMap::from([("m".to_string(), vec!["ab".to_string()])]));
        assert!(matches!(store.pin_for("m", 5), CardPin::Private { ref swarms, .. } if swarms == &vec!["ab".to_string()]));
        assert!(matches!(pin_with_groups(pure, vec!["ab".into()], vec![]), CardPin::Private { ref peers, .. } if peers.is_empty()));
        assert!(matches!(pin_with_groups(pin_of(&cards, &|_| false, "m", 5), vec![], vec![]), CardPin::Public { .. }));
    }

    #[test]
    fn cards_pin_their_model_and_a_private_card_wins() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cards.json");
        let (a, b, p) = (an_identity(), an_identity(), an_identity());
        let v = "qwen2.5/7b/q4_k_m/abcd0123abcd0123";
        add_card(&path, &card_with(&a, "qwen", v, "", 9_999_999_999_999)).unwrap();
        add_card(&path, &card_with(&b, "qwen", "", "", 9_999_999_999_999)).unwrap();
        add_card(&path, &card_with(&a, "old", v, "", 5_000)).unwrap();
        let store = CardStore::new(path.clone());
        match store.pin_for("qwen", 2_000) {
            CardPin::Public { peers, canonicals } => {
                assert_eq!(peers.len(), 2, "both cards' providers");
                assert_eq!(canonicals, vec![v.to_string()], "only stated versions");
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(store.pin_for("unknown", 2_000), CardPin::None));
        assert!(matches!(store.pin_for("old", 6_000), CardPin::None), "an expired card pins nothing");
        // A private card for the same name: only its provider, never the public cards' too.
        add_card(&path, &card_with(&p, "qwen", v, &"ab".repeat(32), 9_999_999_999_999)).unwrap();
        match store.pin_for("qwen", 2_000) {
            CardPin::Private { peers, .. } => {
                assert_eq!(peers.len(), 1);
                assert_eq!(peers[0].libp2p_peer_id, p.libp2p_peer_id.to_string());
            }
            other => panic!("a private card must win: {other:?}"),
        }
    }

    #[test]
    fn a_private_card_fails_closed_when_it_expires_or_the_file_breaks() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cards.json");
        let (p, q) = (an_identity(), an_identity());
        let swarm = "ab".repeat(32);
        add_card(&path, &card_with(&p, "secret", "", &swarm, 5_000)).unwrap();
        add_card(&path, &card_with(&q, "open", "", "", 9_999_999_999_999)).unwrap();
        let store = CardStore::new(path.clone());
        // Expired: still pinned (no providers left), never `None` (which would route it publicly).
        match store.pin_for("secret", 6_000) {
            CardPin::Private { peers, swarms } => {
                assert!(peers.is_empty());
                assert_eq!(swarms, vec![swarm.clone()]);
            }
            other => panic!("an expired private card must still pin: {other:?}"),
        }
        // A file that stops parsing (a bad hand edit) keeps the cards last read.
        std::fs::write(&path, "[{ broken").unwrap();
        assert!(matches!(store.pin_for("secret", 6_000), CardPin::Private { .. }), "still pinned");
        assert!(matches!(store.pin_for("open", 6_000), CardPin::Public { .. }));
        // Removing the file is removing the cards.
        std::fs::remove_file(&path).unwrap();
        assert!(matches!(store.pin_for("secret", 6_000), CardPin::None));
    }

    #[test]
    fn a_gateways_cards_name_the_providers_it_may_reach() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cards.json");
        let (a, b) = (an_identity(), an_identity());
        add_card(&path, &card_with(&a, "m1", "", "", 9_999_999_999_999)).unwrap();
        add_card(&path, &card_with(&b, "m2", "", &"cd".repeat(32), 5_000)).unwrap();
        let store = CardStore::new(path);
        let peers = store.provider_peer_ids(1_000);
        assert_eq!(peers.len(), 2);
        assert!(peers.contains(&a.libp2p_peer_id.to_string()));
        assert_eq!(store.provider_peer_ids(6_000), [a.libp2p_peer_id.to_string()].into(), "an expired card's provider no longer");
    }

    #[test]
    fn fallback_choices_are_saved_beside_the_cards_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cards-gw.json");
        assert_eq!(prefs_path(&path), dir.path().join("cards-gw.prefs.json"));
        let store = CardStore::new(path.clone());
        assert_eq!(store.fallback_pref("qwen"), None);
        set_card_fallback(&path, "qwen", Some(CardFallback::Never)).unwrap();
        set_card_fallback(&path, "other", Some(CardFallback::Ask)).unwrap();
        assert_eq!(store.fallback_pref("qwen"), Some(CardFallback::Never));
        set_card_fallback(&path, "qwen", None).unwrap();
        assert_eq!(store.fallback_pref("qwen"), None);
        assert_eq!(store.fallback_pref("other"), Some(CardFallback::Ask));
        for (s, c) in [("ask", CardFallback::Ask), (" Same-Version ", CardFallback::SameVersion), ("never", CardFallback::Never)] {
            assert_eq!(CardFallback::parse(s), Some(c));
            assert_eq!(CardFallback::parse(c.as_str()), Some(c));
        }
        assert_eq!(CardFallback::parse("always"), None);
        // Two writers at once: neither loses the other's choice.
        let handles: Vec<_> = (0..8)
            .map(|i| {
                let path = path.clone();
                std::thread::spawn(move || set_card_fallback(&path, &format!("m{i}"), Some(CardFallback::Never)).unwrap())
            })
            .collect();
        handles.into_iter().for_each(|h| { h.join().unwrap(); });
        assert_eq!(read_card_prefs(&prefs_path(&path)).fallback.len(), 9, "8 new + `other`");
        // A file that doesn't parse is refused, not replaced (the other choices would be lost).
        std::fs::write(prefs_path(&path), "{ not json").unwrap();
        assert!(set_card_fallback(&path, "qwen", Some(CardFallback::Ask)).unwrap_err().contains("doesn't parse"));
        assert_eq!(std::fs::read_to_string(prefs_path(&path)).unwrap(), "{ not json");
    }

    #[test]
    fn card_to_discovered_maps_ids_and_model() {
        let id = an_identity();
        let c = signed_card(&id, "qwen3:1.7b", 9_999_999_999_999);
        let d = card_to_discovered(&c);
        assert_eq!(d.libp2p_peer_id, c.libp2p_peer_id, "the dial target");
        assert_eq!(d.peer_id, c.openhydra_peer_id, "the reputation/receipt key");
        assert_eq!(d.model_id, "qwen3:1.7b");
    }

    /// Item 1 (11 Dec 2026): a route that exists only because of a card (a key card above all)
    /// carries the provider's key, which the card's signature binds to the dialled peer id and to
    /// its OpenHydra id. Without it the gateway had no key to address the receipt to: the answer
    /// came back, but no receipt was signed on either side and no credit was booked.
    #[test]
    fn item1_a_card_route_carries_the_providers_key_for_the_receipt() {
        let id = an_identity();
        let public = signed_card(&id, "qwen3:1.7b", 9_999_999_999_999);
        // What `verify_card` bound to `libp2p_peer_id` and `openhydra_peer_id`.
        let key = public.public_key.clone();
        assert_eq!(key.len(), 64);
        let group = card_with(&id, "qwen3:8b", "", &"ab".repeat(32), 9_999_999_999_999);
        let mut held = Card::new_unsigned(id.openhydra_peer_id.clone(), "held", 1_000, 9_999_999_999_999);
        held.holder_key = openhydra_network::card::HolderSecret::generate().public_key_hex();
        let held = sign_card(held, &id.keypair).unwrap();
        for c in [&public, &group, &held] {
            let d = card_to_discovered(c);
            assert_eq!(d.public_key, key, "{}: the key its receipt is signed against", c.model_id);
            // The same standing as the provider found on the network (128-bit state id), not a
            // second one under its 64-bit id.
            assert_eq!(
                crate::consumer::provider_state_id(&d.peer_id, &d.public_key),
                openhydra_network::identity::openhydra_state_id(&hex::decode(&key).unwrap()),
            );
        }
        // Through the pin the gateway routes by, too.
        let holds = |_: &Card| true;
        match pin_of(std::slice::from_ref(&held), &holds, "held", 2_000) {
            CardPin::Holder { peers, .. } => assert_eq!(peers[0].public_key, key),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn add_card_dedups_by_peer_and_model_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cards.json");
        let id = an_identity();
        let c1 = signed_card(&id, "qwen3:1.7b", 9_999_999_999_999);
        add_card(&path, &c1).unwrap();
        add_card(&path, &c1).unwrap(); // same (peer, model) → replace, not duplicate
        let back = read_cards_file(&path).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(back[0], c1);
        // a different model from the same provider is a distinct entry
        add_card(&path, &signed_card(&id, "qwen2.5:0.5b", 9_999_999_999_999)).unwrap();
        assert_eq!(read_cards_file(&path).unwrap().len(), 2);
    }

    #[test]
    fn store_providers_for_filters_by_model_and_expiry() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cards.json");
        let id = an_identity();
        add_card(&path, &signed_card(&id, "qwen3:1.7b", 5_000)).unwrap();
        let store = CardStore::new(path);
        let p = store.providers_for("qwen3:1.7b", 4_000);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].libp2p_peer_id, id.libp2p_peer_id.to_string());
        assert!(store.providers_for("other:model", 4_000).is_empty(), "wrong model → none");
        assert!(store.providers_for("qwen3:1.7b", 5_000).is_empty(), "at expiry → none");
    }

    #[test]
    fn store_hot_reloads_on_add_and_remove() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cards.json");
        let id = an_identity();
        let store = CardStore::new(path.clone());
        assert!(store.providers_for("qwen3:1.7b", 1_500).is_empty(), "empty at first");
        add_card(&path, &signed_card(&id, "qwen3:1.7b", 9_999_999_999_999)).unwrap();
        assert_eq!(store.providers_for("qwen3:1.7b", 1_500).len(), 1, "picks up the import");
        assert_eq!(remove_card(&path, &id.libp2p_peer_id.to_string(), "qwen3:1.7b").unwrap(), 1);
        assert!(store.providers_for("qwen3:1.7b", 1_500).is_empty(), "picks up the removal");
    }

    #[test]
    fn store_drops_an_unverifiable_card_on_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cards.json");
        let id = an_identity();
        let mut tampered = signed_card(&id, "qwen3:1.7b", 9_999_999_999_999);
        tampered.model_id = "qwen3:8b".into(); // breaks the signature
        std::fs::write(&path, serde_json::to_string(&vec![tampered]).unwrap()).unwrap();
        let store = CardStore::new(path);
        assert!(
            store.providers_for("qwen3:8b", 1_500).is_empty(),
            "a card whose signature doesn't verify must never be served"
        );
    }

    #[test]
    fn export_refuses_without_a_share_policy_file() {
        // Review fix (MODERATE): fail-closed — no --share-policy-file must NOT fall back to share-all
        // (which would export a private model). Checked before detection, so no live engine needed.
        let dir = tempfile::tempdir().unwrap();
        let err = run_export("qwen3:1.7b", None, 60, PricingMode::Reciprocal, None, &dir.path().join("id.key"), 1_000, None, None, Vec::new())
            .unwrap_err();
        assert!(err.contains("--share-policy-file"), "got: {err}");
    }

    fn holder_setup(scope: crate::share_policy::Scope, model: &str) -> (tempfile::TempDir, PathBuf, HolderExport) {
        let dir = tempfile::tempdir().unwrap();
        let policy = dir.path().join("share.json");
        let mut p = crate::share_policy::SharePolicy::share_list([model]);
        p.scopes.insert(model.into(), scope);
        if scope == crate::share_policy::Scope::Global {
            p.global_consent.insert(model.into(), 1);
        }
        p.normalize_holder_bindings();
        p.write_atomic(&policy).unwrap();
        let h = HolderExport { made_cards: dir.path().join("made-cards.json"), links_key: dir.path().join("card-links.key") };
        (dir, policy, h)
    }

    fn holder_model(model: &str) -> DetectedModel {
        DetectedModel { engine_ref: model.into(), canonical_id: String::new(), family: "qwen2".into(), params: "0.5b".into(), quant: String::new(), size_bytes: 0, weight_digest: String::new(), tool_calling: Default::default(), decision: Default::default() }
    }

    /// LM Studio renamed the model when a second version was added (17 Dec 2026): the card names it
    /// as the provider serves it, the old name, which is what the holder gate compares.
    #[test]
    fn a_card_for_a_renamed_model_carries_the_name_the_gate_compares() {
        use crate::share_policy::{Scope, SharePolicy};
        let (dir, policy, h) = holder_setup(Scope::Holder, "q");
        SharePolicy::release_new_models(&policy, &["q@q2".into()], &[("q".into(), "q@q4".into())]).unwrap();
        let all = vec![holder_model("q@q2"), holder_model("q@q4")];
        let out = run_export_card("q@q4", Some(policy.clone()), 3600, PricingMode::Reciprocal, None, &dir.path().join("id.key"), 1_000, None, None, all.clone(), None, Some(h), SourceArg::Omit).unwrap();
        assert_eq!(out.card.model_id, "q", "the provider serves q@q4 as q");
        // The other version is no card's: kept to this computer.
        let h = HolderExport { made_cards: dir.path().join("made-cards.json"), links_key: dir.path().join("card-links.key") };
        assert!(run_export_card("q@q2", Some(policy), 3600, PricingMode::Reciprocal, None, &dir.path().join("id.key"), 1_000, None, None, all, None, Some(h), SourceArg::Omit).is_err());
    }

    #[test]
    fn a_holder_export_needs_the_holder_scope_and_keeps_the_card_before_handing_out_its_key() {
        use crate::share_policy::Scope;
        let m = "qwen2.5:0.5b";
        // Refused unless the model is shared with "only people who hold a card".
        for scope in [Scope::Global, Scope::Private, Scope::Device] {
            let (dir, policy, h) = holder_setup(scope, m);
            let err = run_export_card(m, Some(policy), 3600, PricingMode::Reciprocal, None, &dir.path().join("id.key"), 1_000, None, None, vec![holder_model(m)], None, Some(h.clone()), SourceArg::FromPolicy).unwrap_err();
            assert!(err.contains("only people who hold a card"), "{scope:?}: {err}");
            assert!(!h.made_cards.exists() && !h.links_key.exists(), "{scope:?}: nothing kept or created");
        }
        // Never together with a group.
        let (dir, policy, h) = holder_setup(Scope::Holder, m);
        assert!(run_export_card(m, Some(policy.clone()), 3600, PricingMode::Reciprocal, None, &dir.path().join("id.key"), 1_000, Some("ab".repeat(32)), None, vec![holder_model(m)], None, Some(h.clone()), SourceArg::FromPolicy).is_err());
        // Holder: the card carries the key's public half, the link its secret, the list the salt.
        let id_path = dir.path().join("id.key");
        let out = run_export_card(m, Some(policy.clone()), 3600, PricingMode::Reciprocal, None, &id_path, 1_000, None, None, vec![holder_model(m)], None, Some(h.clone()), SourceArg::Given("ollama:library/qwen2.5@0.5b".into())).unwrap();
        assert!(out.card.is_holder() && out.card.schema_version == 3);
        assert_eq!(out.card.source, "ollama:library/qwen2.5@0.5b");
        let (v, key) = parse_link_and_verify(&out.magnet, 2_000).unwrap();
        assert_eq!((v.card.clone(), key), (out.card.clone(), HolderKeyState::Present));
        assert!(card_reach_words(&v.card, key).contains("works as a key"));
        assert_eq!(parse_link_and_verify(&out.card.to_magnet().unwrap(), 2_000).unwrap().1, HolderKeyState::Missing);
        // Kept as active; the link made again later is the same key.
        let own = openhydra_network::identity::Identity::load_or_create(&id_path).unwrap().libp2p_peer_id.to_string();
        let list = crate::made_cards::read(&h.made_cards, Some(&own), 2_000);
        assert_eq!(list.cards[0].access.as_ref().unwrap().status, "active");
        let again = crate::made_cards::holder_link(&h.made_cards, &h.links_key, &out.card.holder_key, Some(&own), 2_000).unwrap();
        assert_eq!(again.to_magnet().unwrap(), out.magnet);
        // Debug never shows the link with its key.
        let shown = format!("{out:?}");
        assert!(!shown.contains(&out.magnet[20..]) && shown.contains("redacted"), "{shown}");
        // A file with the key is this user's only.
        let file = write_card_link_file(&dir.path().join("k"), &CardLink::parse(&out.magnet).unwrap(), false, 2_000).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert_eq!(parse_link_and_verify(&std::fs::read_to_string(&file).unwrap(), 2_000).unwrap().1, HolderKeyState::Present);
        // Not added to the cards file as if it were public (step L5 adds it with its key).
        assert!(add_card(&dir.path().join("cards.json"), &out.card).is_err());
        // An uncensored model needs the agreement for holder too.
        let u = "llama3-uncensored:8b";
        let (dir, policy, h) = holder_setup(Scope::Holder, u);
        assert!(run_export_card(u, Some(policy), 3600, PricingMode::Reciprocal, None, &dir.path().join("id.key"), 1_000, None, None, vec![holder_model(u)], None, Some(h), SourceArg::Omit).is_err());
    }

    /// Item 8 (11 Dec 2026): the engine's tool-calling report goes on a card only when the card is
    /// schema 3 anyway (a key card, or one stating a source); a plain public card stays schema 1.
    #[test]
    fn item8_the_tool_calling_report_goes_only_on_a_card_that_is_schema_3_anyway() {
        use crate::adapter::ToolEvidence;
        use crate::share_policy::Scope;
        use openhydra_network::card::ToolCalling;
        let m = "qwen2.5:0.5b";
        let with = |tc| DetectedModel { tool_calling: tc, ..holder_model(m) };
        let (dir, policy, _) = holder_setup(Scope::Global, m);
        let ex = |tc, src| run_export_card(m, Some(policy.clone()), 3600, PricingMode::Reciprocal, None, &dir.path().join("id.key"), 1_000, None, None, vec![with(tc)], None, None, src).unwrap().card;
        let plain = ex(ToolEvidence::Supported, SourceArg::Omit);
        assert_eq!((plain.schema_version, plain.capability.tool_calling), (1, None), "older apps can still open it");
        let src = || SourceArg::Given("ollama:library/qwen2.5@0.5b".into());
        assert_eq!(ex(ToolEvidence::Supported, src()).capability.tool_calling, Some(ToolCalling::Supported));
        // "Not supported" names the engine: never on a card (review finding 2).
        assert_eq!(ex(ToolEvidence::NotSupported, src()).capability.tool_calling, None, "never stated as not supported");
        assert_eq!(ex(ToolEvidence::NotReported, src()).capability.tool_calling, None, "nothing reliable: not stated");
        assert_eq!(ex(ToolEvidence::Unknown, src()).capability.tool_calling, None);
        // A key card states it with or without a source.
        let (dir2, policy2, h2) = holder_setup(Scope::Holder, m);
        let out = run_export_card(m, Some(policy2.clone()), 3600, PricingMode::Reciprocal, None, &dir2.path().join("id.key"), 1_000, None, None, vec![with(ToolEvidence::Supported)], None, Some(h2.clone()), SourceArg::Omit).unwrap();
        assert_eq!(out.card.capability.tool_calling, Some(ToolCalling::Supported));
        assert_eq!(parse_link_and_verify(&out.magnet, 2_000).unwrap().0.card.capability.tool_calling, Some(ToolCalling::Supported));
        let out = run_export_card(m, Some(policy2), 3600, PricingMode::Reciprocal, None, &dir2.path().join("id.key"), 1_000, None, None, vec![with(ToolEvidence::NotSupported)], None, Some(h2), SourceArg::Omit).unwrap();
        assert_eq!(out.card.capability.tool_calling, None, "a key card never says not supported either");
    }

    #[test]
    fn a_public_card_takes_the_typed_source_or_the_one_given() {
        use crate::share_policy::Scope;
        let m = "qwen2.5:0.5b";
        let (dir, policy, _) = holder_setup(Scope::Global, m);
        let ex = |src| run_export_card(m, Some(policy.clone()), 3600, PricingMode::Reciprocal, None, &dir.path().join("id.key"), 1_000, None, None, vec![holder_model(m)], None, None, src);
        assert_eq!(ex(SourceArg::FromPolicy).unwrap().card.schema_version, 1, "no source typed: the card stays schema 1");
        let mut p = crate::share_policy::SharePolicy::load(&policy).unwrap();
        p.sources.insert(m.into(), "ollama:library/qwen2.5@0.5b".into());
        p.write_atomic(&policy).unwrap();
        let typed = ex(SourceArg::FromPolicy).unwrap();
        assert_eq!((typed.card.schema_version, typed.card.source.as_str()), (3, "ollama:library/qwen2.5@0.5b"));
        assert!(card_reach_words(&typed.card, HolderKeyState::NotHolder).contains("source ollama:library/qwen2.5@0.5b"));
        assert_eq!(ex(SourceArg::Omit).unwrap().card.schema_version, 1);
        assert_eq!(ex(SourceArg::Given("hf:unsloth/gemma-3-4b-it-GGUF@main".into())).unwrap().card.source, "hf:unsloth/gemma-3-4b-it-GGUF@main");
        assert!(ex(SourceArg::Given("https://example.com/x".into())).unwrap_err().contains("not a source link"));
    }

    /// Item 10 (Sam, 11 Dec 2026): the model name on a card is the one an engine on this computer
    /// reports (or the clean public name the program derives from it), never a name the card maker
    /// chooses. A name no engine reports is refused for every kind of card, even when the share
    /// policy lists it; the card's own name always comes from detection, whichever name was asked.
    #[test]
    fn item10_a_card_names_only_a_model_an_engine_reports() {
        use crate::share_policy::Scope;
        let reported = "qwen2.5:0.5b";
        for (scope, holder) in [(Scope::Global, false), (Scope::Holder, true)] {
            // The policy shares the made-up name; no engine reports it.
            let (dir, policy, h) = holder_setup(scope, "my-own-name:70b");
            let err = run_export_card(
                "my-own-name:70b", Some(policy), 3600, PricingMode::Reciprocal, None, &dir.path().join("id.key"), 1_000, None, None,
                vec![holder_model(reported)], None, holder.then_some(h.clone()), SourceArg::Omit,
            )
            .unwrap_err();
            assert!(err.contains("is not detected on any local engine"), "{scope:?}: {err}");
            assert!(!h.made_cards.exists(), "{scope:?}: nothing kept");
        }
        // A private (group) card too: the gate refuses before the swarm is even looked at.
        let (dir, policy, _) = holder_setup(Scope::Private, "my-own-name:70b");
        let err = run_export_card(
            "my-own-name:70b", Some(policy), 3600, PricingMode::Reciprocal, None, &dir.path().join("id.key"), 1_000, Some("ab".repeat(32)),
            Some(dir.path().join("swarms")), vec![holder_model(reported)], None, None, SourceArg::Omit,
        )
        .unwrap_err();
        assert!(err.contains("is not detected on any local engine"), "{err}");
        // A ComfyUI checkpoint asked for by its file name is carded under the stem the program
        // derives (the name it is announced under), not under the name given.
        let file = "v1-5-pruned-emaonly-fp16.safetensors";
        let (dir, policy, _) = holder_setup(Scope::Global, file);
        let mut m = holder_model(file);
        m.family = "stable-diffusion".into();
        for asked in [file, "v1-5-pruned-emaonly-fp16"] {
            let out = run_export_card(asked, Some(policy.clone()), 3600, PricingMode::Reciprocal, None, &dir.path().join("id.key"), 1_000, None, None, vec![m.clone()], None, None, SourceArg::Omit)
                .unwrap();
            assert_eq!(out.card.model_id, "v1-5-pruned-emaonly-fp16", "asked as {asked}");
        }
    }

    /// D16: a holder card's key is kept apart from the cards file, 0600; a card without its key, or
    /// with another card's, is never added; an older app rewriting `cards.json` can't spread it.
    #[test]
    fn a_holder_cards_key_is_kept_apart_and_only_its_own() {
        use openhydra_network::card::HolderSecret;
        let dir = tempfile::tempdir().unwrap();
        let id = openhydra_network::identity::Identity::load_or_create(&dir.path().join("p.key")).unwrap();
        let secret = HolderSecret::generate();
        let mut c = build_card(&holder_model("m"), "m", &id.openhydra_peer_id, 1_000, 3_600, PricingMode::Reciprocal, None, None);
        c.holder_key = secret.public_key_hex();
        let c = sign_card(c, &id.keypair).unwrap();
        let cards = dir.path().join("cards.json");
        let bare = CardLink::public(c.clone());
        assert!(add_card_link(&cards, &bare, 2_000).unwrap_err().contains("missing its key"));
        let wrong = CardLink { card: c.clone(), holder_secret: Some(HolderSecret::generate()) };
        assert!(add_card_link(&cards, &wrong, 2_000).is_err());
        assert!(!cards.exists(), "nothing added");
        add_card_link(&cards, &CardLink { card: c.clone(), holder_secret: Some(secret.clone()) }, 2_000).unwrap();
        let secrets = secrets_path(&cards);
        assert_eq!(secrets, dir.path().join("card-secrets.json"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&secrets).unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert!(!std::fs::read_to_string(&cards).unwrap().contains("holder_secret"), "the cards file holds the public card only");
        assert_eq!(read_cards_file(&cards).unwrap(), vec![c.clone()]);
        // An older app rewriting the cards file (round-trip through Card) leaves the key where it is.
        write_cards_file(&cards, &read_cards_file(&cards).unwrap()).unwrap();
        let store = CardStore::new(cards.clone());
        assert_eq!(store.holder_secret_for(&c.holder_key, &c.libp2p_peer_id).unwrap().public_key_hex(), c.holder_key);
        // A new card for the same provider and model replaces it, key and all.
        let secret2 = HolderSecret::generate();
        let mut c2 = build_card(&holder_model("m"), "m", &id.openhydra_peer_id, 1_500, 3_600, PricingMode::Reciprocal, None, None);
        c2.holder_key = secret2.public_key_hex();
        let c2 = sign_card(c2, &id.keypair).unwrap();
        add_card_link(&cards, &CardLink { card: c2.clone(), holder_secret: Some(secret2) }, 2_000).unwrap();
        assert!(store.holder_secret_for(&c.holder_key, &c.libp2p_peer_id).is_none(), "the replaced card's key went with it");
        assert!(store.holder_secret_for(&c2.holder_key, &c2.libp2p_peer_id).is_some());
        let c = c2;
        assert_eq!(remove_card(&cards, &c.libp2p_peer_id, "m").unwrap(), 1);
        assert!(!std::fs::read_to_string(&secrets).unwrap().contains(&c.holder_key), "removing the card removed its key");
    }

    /// Review 1, L2: a public or group card replacing a holder card for the same provider and model
    /// drops its key; a key whose card is gone is swept when the cards are read.
    #[test]
    fn a_replaced_or_vanished_holder_card_leaves_no_key() {
        use openhydra_network::card::HolderSecret;
        let dir = tempfile::tempdir().unwrap();
        let id = openhydra_network::identity::Identity::load_or_create(&dir.path().join("p.key")).unwrap();
        let cards = dir.path().join("cards.json");
        let secret = HolderSecret::generate();
        let mut c = build_card(&holder_model("m"), "m", &id.openhydra_peer_id, 1_000, 3_600, PricingMode::Reciprocal, None, None);
        c.holder_key = secret.public_key_hex();
        let c = sign_card(c, &id.keypair).unwrap();
        add_card_link(&cards, &CardLink { card: c.clone(), holder_secret: Some(secret.clone()) }, 2_000).unwrap();
        let secrets = secrets_path(&cards);
        let public = sign_card(build_card(&holder_model("m"), "m", &id.openhydra_peer_id, 1_000, 3_600, PricingMode::Reciprocal, None, None), &id.keypair).unwrap();
        add_card(&cards, &public).unwrap();
        assert!(!std::fs::read_to_string(&secrets).unwrap().contains(&c.holder_key), "replaced by a public card: its key is gone");
        // An older app rewrites cards.json without the holder card: the next read sweeps the key.
        add_card_link(&cards, &CardLink { card: c.clone(), holder_secret: Some(secret) }, 2_000).unwrap();
        assert!(std::fs::read_to_string(&secrets).unwrap().contains(&c.holder_key));
        std::fs::write(&cards, serde_json::to_string(&vec![public]).unwrap()).unwrap();
        let store = CardStore::new(cards.clone());
        let _ = store.valid_cards(2_000);
        assert!(!std::fs::read_to_string(&secrets).unwrap().contains(&c.holder_key), "swept at load");
    }

    /// Card preview contract 3.1: every export carries a summary made with the card's own key,
    /// naming the maker by the rule (source organisation, else the family table, else none); a holder
    /// card's summary carries no secret; another key can't make one.
    #[test]
    fn an_export_carries_its_preview_summary() {
        use crate::share_policy::Scope;
        use openhydra_network::card_summary::{verify_summary, PriceKind, Reach};
        let m = "qwen2.5:0.5b";
        let (dir, policy, h) = holder_setup(Scope::Global, m);
        let id_path = dir.path().join("id.key");
        let ex = |src| run_export_card(m, Some(policy.clone()), 3600, PricingMode::Reciprocal, None, &id_path, 1_000, None, None, vec![holder_model(m)], None, None, src).unwrap();
        // No source: the family table names Qwen.
        let plain = ex(SourceArg::Omit);
        let f = verify_summary(plain.summary.as_deref().unwrap()).unwrap();
        assert_eq!((f.reach, f.price, f.maker.as_str(), f.name.as_str()), (Reach::Public, PriceKind::Free, "Qwen", m));
        assert!(openhydra_network::card_summary::mismatches(&f, &plain.card).is_empty());
        // A source naming an organisation wins.
        let sourced = ex(SourceArg::Given("hf:unsloth/Qwen2.5-0.5B-Instruct-GGUF@main".into()));
        assert_eq!(verify_summary(sourced.summary.as_deref().unwrap()).unwrap().maker, "unsloth");
        // An Ollama library source names no organisation: the family table again.
        let lib = ex(SourceArg::Given("ollama:library/qwen2.5@0.5b".into()));
        assert_eq!(verify_summary(lib.summary.as_deref().unwrap()).unwrap().maker, "Qwen");
        // A name the table doesn't know: no maker.
        let mut other = plain.card.clone();
        other.model_id = "mystery-model:1b".into();
        assert_eq!(summary_maker(&other), "");
        // A holder card: the summary has no secret (the key is in the magnet only).
        let (dir2, policy2, h2) = holder_setup(Scope::Holder, m);
        let out = run_export_card(m, Some(policy2), 3600, PricingMode::Reciprocal, None, &dir2.path().join("id.key"), 1_000, None, None, vec![holder_model(m)], None, Some(h2), SourceArg::Omit).unwrap();
        let s = out.summary.clone().unwrap();
        let link = CardLink::parse(&out.magnet).unwrap();
        let file: serde_json::Value = serde_json::from_str(&link.to_file_json().unwrap()).unwrap();
        assert!(!s.contains(file["holder_secret"].as_str().unwrap()));
        assert_eq!(verify_summary(&s).unwrap().reach, Reach::Holder);
        let _ = (h, dir);
        // Another computer's key can't make a summary for it.
        let other_id = openhydra_network::identity::Identity::load_or_create(&dir2.path().join("other.key")).unwrap();
        assert!(make_summary(&out.card, &other_id).unwrap_err().contains("wasn't made with this computer's key"));
    }

    /// Decision models (18 Dec 2026): no card is made for one the engine reports as decision only,
    /// though "Share everything" is on; the same model reported as a chat model gets one.
    #[test]
    fn a_decision_model_gets_no_card() {
        let dir = tempfile::tempdir().unwrap();
        let policy = dir.path().join("share.json");
        std::fs::write(&policy, serde_json::to_string(&crate::share_policy::SharePolicy::share_all()).unwrap()).unwrap();
        let model = |decision_only| DetectedModel { engine_ref: "d3:2b".into(), canonical_id: String::new(), family: "d3".into(), params: "2b".into(), quant: String::new(), size_bytes: 0, weight_digest: String::new(), tool_calling: Default::default(), decision: crate::adapter::DecisionReport::read(decision_only) };
        let export = |m| run_export_priced("d3:2b", Some(policy.clone()), 3600, PricingMode::Reciprocal, None, &dir.path().join("id.key"), 1_000, None, None, vec![m], None);
        let err = export(model(true)).unwrap_err();
        assert!(err.contains("is a decision model") && err.contains("can't have a card"), "{err}");
        assert!(!err.to_ascii_lowercase().contains("ollama"), "names no engine: {err}");
        assert!(export(model(false)).is_ok());
    }

    #[test]
    fn a_stated_price_rides_the_signed_card_and_its_link() {
        let dir = tempfile::tempdir().unwrap();
        let policy = dir.path().join("share.json");
        std::fs::write(&policy, serde_json::to_string(&crate::share_policy::SharePolicy::share_all()).unwrap()).unwrap();
        let model = || DetectedModel { engine_ref: "qwen3:4b".into(), canonical_id: String::new(), family: "qwen3".into(), params: "4b".into(), quant: String::new(), size_bytes: 0, weight_digest: String::new(), tool_calling: Default::default(), decision: Default::default() };
        let export = |rate| {
            run_export_priced("qwen3:4b", Some(policy.clone()), 3600, PricingMode::Reciprocal, None, &dir.path().join("id.key"), 1_000, None, None, vec![model()], rate)
                .unwrap()
        };
        // No price, or a free one: the card says what it was asked to and carries no rate.
        for free in [None, Some(crate::prices::Price::default())] {
            let out = export(free);
            assert_eq!(out.card.pricing_mode, PricingMode::Reciprocal);
            assert!(out.card.rate_card.is_none());
        }
        // A price: the card says "paid" and carries it, in micro-USDC for a million tokens.
        let out = export(Some(crate::prices::Price { in_micros: 100_000, out_micros: 300_000 }));
        assert_eq!(out.card.pricing_mode, PricingMode::Paid);
        let rate = out.card.rate_card.clone().expect("the rate is on the card");
        assert_eq!((rate.in_per_mtok, rate.out_per_mtok, rate.unit.as_str()), (100_000, 300_000, crate::prices::UNIT));
        // It is under the signature: the card verifies, and a changed price doesn't.
        openhydra_network::card::verify_card(&out.card, 2_000).expect("the priced card verifies");
        let mut cheaper = out.card.clone();
        cheaper.rate_card.as_mut().unwrap().out_per_mtok = 1;
        assert!(openhydra_network::card::verify_card(&cheaper, 2_000).is_err(), "a price changed after signing must not verify");
        assert!(stated_price_words(&out.card).contains("0.10 USDC per million input tokens and 0.30 per million output"), "{}", stated_price_words(&out.card));
        assert_eq!(stated_price_words(&export(None).card), "", "nothing said of a card with no price");
        // The link carries it too.
        let from_link = Card::from_magnet(&out.magnet).unwrap();
        assert_eq!(from_link.rate_card, out.card.rate_card);
        openhydra_network::card::verify_card(&from_link, 2_000).expect("the card from the link verifies");
    }

    #[test]
    fn store_reloads_on_an_equal_size_content_swap() {
        // Review fix (LOW): content-based invalidation must catch a change that keeps the file's
        // (mtime, size) identical — e.g. swapping one card for another of the same byte length.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cards.json");
        let id = an_identity();
        // Two models with the SAME-length engine handle → same-length serialized files.
        let a = signed_card(&id, "modelaaaa", 9_999_999_999_999);
        let b = signed_card(&id, "modelbbbb", 9_999_999_999_999);
        std::fs::write(&path, serde_json::to_string(&vec![a]).unwrap()).unwrap();
        let store = CardStore::new(path.clone());
        assert_eq!(store.providers_for("modelaaaa", 1_500).len(), 1);
        // Overwrite with the equal-length b (same file size); content-based refresh must notice.
        std::fs::write(&path, serde_json::to_string(&vec![b]).unwrap()).unwrap();
        assert!(store.providers_for("modelaaaa", 1_500).is_empty(), "old card must be gone");
        assert_eq!(store.providers_for("modelbbbb", 1_500).len(), 1, "new card must be served");
    }

    #[test]
    fn a_private_card_must_name_a_swarm_the_model_is_shared_with() {
        let (a, b) = ("aa".repeat(32), "bb".repeat(32));
        let mut policy = crate::share_policy::SharePolicy::share_all();
        assert!(card_swarm_allowed(&policy, "m", "m", &b).is_ok(), "unbound: any owned swarm");
        policy.swarms.insert("m".into(), std::collections::BTreeSet::from([a.clone()]));
        assert!(card_swarm_allowed(&policy, "m", "m", &a.to_ascii_uppercase()).is_ok());
        let err = card_swarm_allowed(&policy, "m", "m", &b).unwrap_err();
        assert!(err.contains("not shared with swarm"), "{err}");
    }

    #[test]
    fn a_saved_card_file_opens_as_the_same_card_and_is_never_clobbered() {
        let dir = tempfile::tempdir().unwrap();
        let id = an_identity();
        let card = signed_card(&id, "qwen3:1.7b", 9_999_999_999_999);
        // No extension: `.openhydra` is added.
        let written = write_card_file(&dir.path().join("mine"), &card, false, 1_000).unwrap();
        assert_eq!(written, dir.path().join("mine.openhydra"));
        // It imports as the same card, through the same entry point the app and `card import` use.
        let text = std::fs::read_to_string(&written).unwrap();
        let back = parse_and_verify(&text, 1_000).unwrap();
        assert_eq!(back.card, card);
        // An existing file is kept unless asked.
        let err = write_card_file(&written, &card, false, 1_000).unwrap_err();
        assert!(err.contains("already exists"), "{err}");
        assert!(write_card_file(&written, &card, true, 1_000).is_ok(), "replaced when asked");
        assert_eq!(parse_and_verify(&std::fs::read_to_string(&written).unwrap(), 1_000).unwrap().card, card);
        // A dotted name keeps its whole name and still gets the extension.
        let dotted = write_card_file(&dir.path().join("Qwen2.5-7B"), &card, false, 1_000).unwrap();
        assert_eq!(dotted, dir.path().join("Qwen2.5-7B.openhydra"));
        assert_eq!(write_card_file(&dir.path().join("x.OPENHYDRA"), &card, false, 1_000).unwrap(), dir.path().join("x.OPENHYDRA"));
        // `--force` never replaces a file that isn't a card (a mistyped path to a key), nor a link.
        let key = dir.path().join("id.key.openhydra");
        std::fs::write(&key, b"not a card").unwrap();
        let err = write_card_file(&key, &card, true, 1_000).unwrap_err();
        assert!(err.contains("not a card"), "{err}");
        assert_eq!(std::fs::read(&key).unwrap(), b"not a card");
        #[cfg(unix)]
        {
            let target = dir.path().join("elsewhere");
            std::fs::write(&target, b"keep").unwrap();
            let link = dir.path().join("link.openhydra");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            assert!(write_card_file(&link, &card, true, 1_000).is_err(), "a link is not followed");
            assert!(write_card_file(&link, &card, false, 1_000).is_err());
            assert_eq!(std::fs::read(&target).unwrap(), b"keep");
        }
        // No temporary file is left behind.
        assert!(std::fs::read_dir(dir.path()).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().ends_with(".tmp")));
        // A tampered or expired card is not saved.
        let mut tampered = card.clone();
        tampered.model_id = "qwen3:8b".into();
        assert!(write_card_file(&dir.path().join("bad.openhydra"), &tampered, false, 1_000).is_err());
        assert!(!dir.path().join("bad.openhydra").exists());
        let old = signed_card(&id, "qwen3:1.7b", 2_000);
        assert!(write_card_file(&dir.path().join("old.openhydra"), &old, false, 3_000).is_err());
    }

    #[test]
    fn a_card_file_name_comes_from_the_model_name() {
        assert_eq!(card_file_name("Qwen/Qwen2.5-7B-Instruct"), "Qwen-Qwen2.5-7B-Instruct.openhydra");
        assert_eq!(card_file_name("qwen3:1.7b"), "qwen3-1.7b.openhydra");
        assert_eq!(card_file_name("///"), "model.openhydra");
        // An engine's path leaves only the model's own name: no folder or user name in the file name.
        assert_eq!(card_file_name("/Users/alice/models/Qwen3.5-9B-Q4_K_M.gguf"), "Qwen3.5-9B-Q4_K_M.openhydra");
        assert_eq!(card_file_name("v1-5-pruned-emaonly-fp16.safetensors"), "v1-5-pruned-emaonly-fp16.openhydra");
    }

    /// A ComfyUI checkpoint is carded under its stem; the verifier stays as strict as ever (a card
    /// naming the file is still refused), and the stem maps back to the file for serving.
    #[test]
    fn a_checkpoint_is_carded_under_its_stem_without_relaxing_the_verifier() {
        let id = an_identity();
        let file = "v1-5-pruned-emaonly-fp16.safetensors";
        let names = crate::provider::PublicNames::from_engine_refs([file]);
        let public = names.public(file).to_string();
        assert_eq!(public, "v1-5-pruned-emaonly-fp16");
        assert_eq!(names.engine_ref(&public), file, "requests for the stem are served by the file");
        let mut m = detected(file, "", "");
        m.family = "stable-diffusion".into();
        let card = build_card(&m, &public, &id.openhydra_peer_id, 1_000, 3_600, PricingMode::Reciprocal, None, None);
        let signed = sign_card(card, &id.keypair).expect("a stem-named card signs");
        assert!(verify_card(&signed, 2_000).is_ok());
        let by_file = build_card(&m, file, &id.openhydra_peer_id, 1_000, 3_600, PricingMode::Reciprocal, None, None);
        assert!(sign_card(by_file, &id.keypair).is_err(), "a card naming the weight file is still refused");
    }
}
