// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! `registry` — run a reference registry for the log-prob identity check.
//!
//! The registry holds batches of reference texts (from `refbuild assemble`) and hands verifying
//! gateways signed round packs, issuing every text once network-wide (see
//! [`openhydra_protocol::refpool`]). State lives in one directory: `pool.redb` (the texts — secret
//! until issued) and `registry.key` (the Ed25519 signing key), both created owner-only.
//!
//! `registry serve` speaks plain HTTP; put it behind a TLS terminator for anything but localhost —
//! gateways refuse a non-HTTPS registry that isn't on loopback.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::{Args, Subcommand};
use ed25519_dalek::SigningKey;
use openhydra_agent::prompt_score::load_reference;
use openhydra_agent::registry_client::pack_reply;
use openhydra_agent::seed_list;
use openhydra_network::bootstrap_list::{Bootstrap, BootstrapList, DepositControls};
use openhydra_agent::tokenizer_index::{self, TokenizerIndex};
use openhydra_protocol::logprob::{normalize_weights_digest, ModelIdentity};
use openhydra_protocol::refpool::{sign_pack, BatchStatus, PoolError, RefPool};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// Extra texts per pack beyond one round (the `serve --spare` default).
const DEFAULT_SPARE: u32 = 4;

#[derive(Args)]
pub struct RegistryArgs {
    #[command(subcommand)]
    action: RegistryAction,
}

#[derive(Args)]
struct DirArg {
    /// Registry state directory (pool.redb + registry.key).
    #[arg(long)]
    dir: PathBuf,
}

#[derive(Subcommand)]
enum RegistryAction {
    /// Create the state directory: an empty pool and a new signing key. Prints the public key.
    Init(DirArg),
    /// Print the registry's public key (gateways pin it with `--logprob-registry-pubkey`).
    Pubkey(DirArg),
    /// Add a reference file from `refbuild assemble` to the pool as a new batch.
    Import(ImportArgs),
    /// Show every batch and how many texts are left.
    Status(DirArg),
    /// Manage gateway API keys.
    Keys(KeysArgs),
    /// Serve round packs over HTTP.
    Serve(ServeArgs),
    /// Build, sign and check the tokenizer index (which Hugging Face tokenizer counts each model's
    /// tokens; gateways fetch it from the CDN).
    Index(IndexArgs),
    /// Build and sign the seed list: the providers OpenHydra runs, whose models `openhydra/auto`
    /// may pick for a user with no history yet (gateways fetch it from the CDN).
    Seeds(SeedsArgs),
    /// Build and sign the bootstrap list: OpenHydra's own bootstraps, with each one's region (nodes
    /// fetch it from the CDN and start from it; a region's nodes spread over its bootstraps).
    Bootstraps(BootstrapsArgs),
}

#[derive(Args)]
struct BootstrapsArgs {
    #[command(subcommand)]
    action: BootstrapsAction,
}

#[derive(Subcommand)]
enum BootstrapsAction {
    /// Add a bootstrap (or change one's addresses, region or label) in the working file (created if
    /// missing).
    Add(BootstrapsAddArgs),
    /// Remove a bootstrap from the working file.
    Remove(BootstrapsRemoveArgs),
    /// Sign the working file with the registry key (raising its sequence) into the file to publish,
    /// with the payment-channel deposit switch and an expiry (30 days unless told otherwise).
    Sign(BootstrapsSignArgs),
}

#[derive(Args)]
struct BootstrapsFileArg {
    /// The working (unsigned) bootstrap list.
    #[arg(long)]
    file: PathBuf,
}

#[derive(Args)]
struct BootstrapsAddArgs {
    #[command(flatten)]
    file: BootstrapsFileArg,
    /// An address it listens on, ending in /p2p/<its peer id> (repeatable; at least one).
    #[arg(long = "addr", required = true)]
    addrs: Vec<String>,
    /// The region it serves (`us`, `eu`, `ap`): lower-case letters, digits and `-`.
    #[arg(long)]
    region: String,
    /// What it is ("bootstrap-eu, London").
    #[arg(long, default_value = "")]
    label: String,
}

#[derive(Args)]
struct BootstrapsRemoveArgs {
    #[command(flatten)]
    file: BootstrapsFileArg,
    /// Its peer id.
    #[arg(long)]
    peer_id: String,
}

#[derive(Args)]
struct BootstrapsSignArgs {
    #[command(flatten)]
    dir: DirArg,
    #[command(flatten)]
    file: BootstrapsFileArg,
    /// The signed list to write (publish this file).
    #[arg(long)]
    out: PathBuf,
    /// New payment-channel deposits on Solana mainnet: `stop` (the stop switch: every node refuses
    /// new opens and top-ups; claims, closes and leaving keep working) or `allow`. Left out: as the
    /// list already at --out says (allow when there is none), so a monthly re-sign changes nothing.
    #[arg(long, value_enum)]
    mainnet_deposits: Option<DepositSwitch>,
    /// The same for devnet (to try the switch on devnet first).
    #[arg(long, value_enum)]
    devnet_deposits: Option<DepositSwitch>,
    /// For how many days the signature counts for deposits (1 to 30). Once it lapses, nodes refuse
    /// new mainnet deposits until a newer list is published: re-sign and publish before then.
    /// During the payment-channels Mainnet Beta, sign with `--valid-days 7`: a stop then reaches
    /// every node within a week even if the stop list itself is withheld (review L4); the watcher
    /// (`ops/paychan-watch`) reminds 2 days before the list expires.
    #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u64).range(1..=30))]
    valid_days: u64,
}

/// The deposit switch, as `registry bootstraps sign` takes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum DepositSwitch {
    Allow,
    Stop,
}

/// The deposit controls for the list being signed at `issued_ms`: each switch as given, else as in
/// `previous` (the list at --out); an expiry `valid_days` after `issued_ms`.
fn deposit_controls(previous: Option<DepositControls>, mainnet: Option<DepositSwitch>, devnet: Option<DepositSwitch>, valid_days: u64, issued_ms: u64) -> Result<DepositControls, String> {
    if !(1..=30).contains(&valid_days) {
        return Err(format!("--valid-days {valid_days}: use 1 to 30 (nodes count a signature for 30 days at most)"));
    }
    let prev = previous.unwrap_or_default();
    let pick = |s: Option<DepositSwitch>, was: bool| s.map_or(was, |s| s == DepositSwitch::Stop);
    Ok(DepositControls {
        stop_mainnet_deposits: pick(mainnet, prev.stop_mainnet_deposits),
        stop_devnet_deposits: pick(devnet, prev.stop_devnet_deposits),
        expires_ms: Some(issued_ms + valid_days * 24 * 60 * 60 * 1000),
    })
}

#[derive(Args)]
struct SeedsArgs {
    #[command(subcommand)]
    action: SeedsAction,
}

#[derive(Subcommand)]
enum SeedsAction {
    /// Add a provider (or relabel one) in the working file (created if missing).
    Add(SeedsAddArgs),
    /// Remove a provider from the working file.
    Remove(SeedsRemoveArgs),
    /// Sign the working file with the registry key (raising its sequence) into the file to publish.
    Sign(SeedsSignArgs),
}

#[derive(Args)]
struct SeedsFileArg {
    /// The working (unsigned) seed list.
    #[arg(long)]
    file: PathBuf,
}

#[derive(Args)]
struct SeedsAddArgs {
    #[command(flatten)]
    file: SeedsFileArg,
    /// The provider's identity file (the `--identity` it runs with); only its public key is read.
    #[arg(long, conflicts_with = "public_key", required_unless_present = "public_key")]
    identity: Option<PathBuf>,
    /// The provider's Ed25519 public key (64 hex digits), instead of --identity.
    #[arg(long)]
    public_key: Option<String>,
    /// What it is ("OpenHydra seed, us-east-1").
    #[arg(long)]
    label: String,
    /// A model it serves, as it announces it (repeatable): gateways ask for these first.
    #[arg(long = "model")]
    models: Vec<String>,
}

#[derive(Args)]
struct SeedsRemoveArgs {
    #[command(flatten)]
    file: SeedsFileArg,
    /// The provider's Ed25519 public key (64 hex digits).
    #[arg(long)]
    public_key: String,
}

#[derive(Args)]
struct SeedsSignArgs {
    #[command(flatten)]
    dir: DirArg,
    #[command(flatten)]
    file: SeedsFileArg,
    /// The signed list to write (publish this file).
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args)]
struct IndexArgs {
    #[command(subcommand)]
    action: IndexAction,
}

#[derive(Subcommand)]
enum IndexAction {
    /// Add (or update) a model: resolves the revision to a commit, downloads its tokenizer.json from
    /// Hugging Face, records its sha256 and size in the working file (created if missing).
    Add(IndexAddArgs),
    /// Sign the working file with the registry key (raising its sequence) into the file to publish.
    Sign(IndexSignArgs),
    /// List model names no entry covers: given with --model, or every model a gateway lists.
    Missing(IndexMissingArgs),
}

#[derive(Args)]
struct IndexFileArg {
    /// The working (unsigned) index file.
    #[arg(long)]
    file: PathBuf,
}

#[derive(Args)]
struct IndexAddArgs {
    #[command(flatten)]
    file: IndexFileArg,
    /// Hugging Face repo, org/name (an ungated one).
    #[arg(long)]
    repo: String,
    /// Branch, tag or commit to pin (resolved to its commit).
    #[arg(long, default_value = "main")]
    revision: String,
    /// A model name this tokenizer counts for (repeatable): engine ids as providers announce them
    /// (`qwen3:8b`, `qwen3-8b`); quantisation suffixes and an `org/` prefix are matched anyway.
    #[arg(long = "name", required = true)]
    names: Vec<String>,
    /// Template tokens one tool call adds beyond its name and arguments, if known for this model.
    #[arg(long)]
    tool_call_allowance: Option<u64>,
    /// Hugging Face base URL (a mirror).
    #[arg(long, default_value = openhydra_agent::hf_tokenizer::HF_BASE)]
    hf_base: String,
}

#[derive(Args)]
struct IndexSignArgs {
    #[command(flatten)]
    dir: DirArg,
    #[command(flatten)]
    file: IndexFileArg,
    /// The signed index to write (publish this file).
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args)]
struct IndexMissingArgs {
    #[command(flatten)]
    file: IndexFileArg,
    /// A model name to check (repeatable).
    #[arg(long = "model")]
    models: Vec<String>,
    /// A gateway whose `/v1/models` to check (its API key from OPENHYDRA_API_KEY, if it needs one).
    #[arg(long)]
    gateway: Option<String>,
}

#[derive(Args)]
struct ImportArgs {
    #[command(flatten)]
    dir: DirArg,
    /// Reference file from `refbuild assemble`.
    #[arg(long)]
    reference: PathBuf,
}

#[derive(Args)]
struct KeysArgs {
    #[command(subcommand)]
    action: KeysAction,
}

#[derive(Subcommand)]
enum KeysAction {
    /// Create a key for a gateway; prints it once (only its hash is stored).
    Add(KeyNameArgs),
    /// List keys (names and state, never the keys).
    List(DirArg),
    /// Revoke a gateway's key.
    Revoke(KeyNameArgs),
}

#[derive(Args)]
struct KeyNameArgs {
    #[command(flatten)]
    dir: DirArg,
    #[arg(long)]
    name: String,
}

#[derive(Args)]
struct ServeArgs {
    #[command(flatten)]
    dir: DirArg,
    /// Address to listen on.
    #[arg(long, default_value = "127.0.0.1:7870")]
    bind: String,
    /// Extra texts per pack beyond one round, so a refused challenge doesn't sink the round.
    #[arg(long, default_value_t = DEFAULT_SPARE)]
    spare: u32,
    /// Packs one gateway key may take per hour.
    #[arg(long, default_value_t = 60)]
    packs_per_hour: u32,
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

fn pool_path(dir: &Path) -> PathBuf {
    dir.join("pool.redb")
}

fn key_path(dir: &Path) -> PathBuf {
    dir.join("registry.key")
}

fn open_pool(dir: &Path) -> Result<RefPool, String> {
    let p = pool_path(dir);
    if !p.exists() {
        return Err(format!("{} not found — run `registry init --dir {}` first", p.display(), dir.display()));
    }
    RefPool::open(&p).map_err(|e| format!("{}: {e:?}", p.display()))
}

fn load_key(dir: &Path) -> Result<SigningKey, String> {
    let p = key_path(dir);
    let raw = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    let bytes: [u8; 32] = raw.as_slice().try_into().map_err(|_| format!("{}: expected 32 bytes", p.display()))?;
    Ok(SigningKey::from_bytes(&bytes))
}

/// Write `bytes` to a new file readable only by the owner.
fn write_private(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn sha256_hex(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

pub fn run(args: RegistryArgs) -> Result<(), String> {
    match args.action {
        RegistryAction::Init(d) => {
            std::fs::create_dir_all(&d.dir).map_err(|e| format!("{}: {e}", d.dir.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&d.dir, std::fs::Permissions::from_mode(0o700));
            }
            if key_path(&d.dir).exists() || pool_path(&d.dir).exists() {
                return Err(format!("{} already holds a registry", d.dir.display()));
            }
            let key = SigningKey::from_bytes(&rand::random::<[u8; 32]>());
            write_private(&key_path(&d.dir), &key.to_bytes())?;
            RefPool::open(pool_path(&d.dir)).map_err(|e| format!("{e:?}"))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(pool_path(&d.dir), std::fs::Permissions::from_mode(0o600));
            }
            println!("{}", hex::encode(key.verifying_key().to_bytes()));
            eprintln!("registry: initialised {} (public key above — gateways pin it)", d.dir.display());
            Ok(())
        }
        RegistryAction::Pubkey(d) => {
            println!("{}", hex::encode(load_key(&d.dir)?.verifying_key().to_bytes()));
            Ok(())
        }
        RegistryAction::Import(a) => {
            let pool = open_pool(&a.dir.dir)?;
            let r = load_reference(&a.reference)?;
            let info = pool
                .import(&r.set, &r.handles, rand::random::<[u8; 16]>(), now_ms())
                .map_err(|e| format!("import: {e:?}"))?;
            eprintln!(
                "registry: imported batch {} — {} texts of {} ({}), cut-off x{:.2}, {} per round",
                hex::encode(info.batch_id),
                info.total,
                info.label,
                info.identity.as_ref().map(|i| i.key()).unwrap_or_else(|| info.handles.join(", ")),
                info.cutoff,
                info.min_texts
            );
            Ok(())
        }
        RegistryAction::Status(d) => {
            let pool = open_pool(&d.dir)?;
            for b in pool.status().map_err(|e| format!("{e:?}"))? {
                let (all_full, all_early) = rounds_left(&b, DEFAULT_SPARE);
                println!(
                    "{}  {:24} {:22} cut-off x{:.2}  {}/{} texts left (≈{} rounds, ≈{} if decided early)",
                    hex::encode(b.info.batch_id),
                    b.info.label,
                    b.info.identity.as_ref().map(|i| i.key()).unwrap_or_else(|| b.info.handles.join(",")),
                    b.info.cutoff,
                    b.remaining,
                    b.info.total,
                    all_full,
                    all_early
                );
            }
            Ok(())
        }
        RegistryAction::Keys(k) => match k.action {
            KeysAction::Add(a) => {
                let pool = open_pool(&a.dir.dir)?;
                let key = format!("ohreg_{}", hex::encode(rand::random::<[u8; 32]>()));
                pool.add_key(&a.name, &sha256_hex(&key), now_ms()).map_err(|e| format!("{e:?}"))?;
                println!("{key}");
                eprintln!("registry: key for {} created — it is shown only once", a.name);
                Ok(())
            }
            KeysAction::List(d) => {
                for k in open_pool(&d.dir)?.keys().map_err(|e| format!("{e:?}"))? {
                    println!("{:24} {}", k.name, if k.revoked { "revoked" } else { "active" });
                }
                Ok(())
            }
            KeysAction::Revoke(a) => {
                open_pool(&a.dir.dir)?.revoke_key(&a.name).map_err(|e| format!("{e:?}"))?;
                eprintln!("registry: revoked {}", a.name);
                Ok(())
            }
        },
        RegistryAction::Serve(a) => serve(a),
        RegistryAction::Index(i) => index(i.action),
        RegistryAction::Seeds(a) => seeds(a.action),
        RegistryAction::Bootstraps(a) => bootstraps(a.action),
    }
}

// ── tokenizer index ──

fn read_working_index(path: &Path) -> Result<TokenizerIndex, String> {
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            Ok(TokenizerIndex { format: tokenizer_index::INDEX_FORMAT, sequence: 0, issued_ms: 0, models: Vec::new() })
        }
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn write_json(path: &Path, text: &str) -> Result<(), String> {
    tokenizer_index::write_atomic(path, format!("{text}\n").as_bytes()).map_err(|e| format!("{}: {e}", path.display()))
}

fn index(action: IndexAction) -> Result<(), String> {
    match action {
        IndexAction::Add(a) => {
            let mut idx = read_working_index(&a.file.file)?;
            let client = openhydra_agent::hf_tokenizer::download_client()?;
            let entry = openhydra_agent::hf_tokenizer::build_entry(&client, &a.hf_base, &a.repo, &a.revision, &a.names, a.tool_call_allowance)?;
            eprintln!(
                "registry: {}@{} tokenizer.json {} bytes sha256 {} — names {}",
                entry.repo,
                entry.revision,
                entry.tokenizer_size,
                entry.tokenizer_sha256,
                entry.names.join(", ")
            );
            idx.upsert(entry)?;
            write_json(&a.file.file, &serde_json::to_string_pretty(&idx).map_err(|e| e.to_string())?)
        }
        IndexAction::Sign(a) => {
            let key = load_key(&a.dir.dir)?;
            let mut idx = read_working_index(&a.file.file)?;
            // Always above what was published last: gateways never take a lower sequence.
            let published = std::fs::read_to_string(&a.out)
                .ok()
                .and_then(|t| tokenizer_index::verify(&t, &hex::encode(key.verifying_key().to_bytes())).ok())
                .map_or(0, |p| p.sequence);
            idx.sequence = idx.sequence.max(published) + 1;
            idx.issued_ms = now_ms();
            let signed = tokenizer_index::sign(&idx, &key)?;
            write_json(&a.file.file, &serde_json::to_string_pretty(&idx).map_err(|e| e.to_string())?)?;
            write_json(&a.out, &signed)?;
            let pinned = hex::encode(key.verifying_key().to_bytes());
            if pinned != tokenizer_index::PINNED_INDEX_KEY {
                eprintln!("registry: note — this key ({pinned}) isn't the one this build pins; gateways will refuse the index");
            }
            eprintln!("registry: signed index #{} ({} models) → {}", idx.sequence, idx.models.len(), a.out.display());
            Ok(())
        }
        IndexAction::Missing(a) => {
            let idx = read_working_index(&a.file.file)?;
            let mut models = a.models.clone();
            if let Some(gw) = &a.gateway {
                let url = format!("{}/v1/models", gw.trim_end_matches('/'));
                let client = openhydra_agent::http::builder_for(&url).build().map_err(|e| format!("{gw}: {e}"))?;
                let mut req = client.get(&url);
                if let Ok(k) = std::env::var("OPENHYDRA_API_KEY") {
                    req = req.bearer_auth(k.trim());
                }
                let body = req.send().and_then(|r| r.error_for_status()).and_then(|r| r.text()).map_err(|e| format!("{gw}: {e}"))?;
                let v: Value = serde_json::from_str(&body).map_err(|e| format!("{gw}: {e}"))?;
                models.extend(
                    v["data"].as_array().into_iter().flatten().filter_map(|m| m["id"].as_str()).filter(|id| !id.starts_with("openhydra/")).map(str::to_string),
                );
            }
            let missing = idx.missing(models.iter().map(String::as_str));
            for m in &missing {
                println!("{m}");
            }
            eprintln!("registry: {} of {} model names have no tokenizer entry", missing.len(), models.len());
            Ok(())
        }
    }
}

// ── seed list ──

fn read_working_seeds(path: &Path) -> Result<seed_list::SeedList, String> {
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(seed_list::SeedList::empty()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn seeds(action: SeedsAction) -> Result<(), String> {
    match action {
        SeedsAction::Add(a) => {
            let public_key = match (&a.identity, &a.public_key) {
                (Some(path), _) => {
                    // Read-only: a missing file is an error, never a new identity.
                    let id = openhydra_network::identity::Identity::load(path).map_err(|e| format!("{}: {e}", path.display()))?;
                    let ed = id.keypair.public().try_into_ed25519().map_err(|e| format!("{}: not an Ed25519 key ({e})", path.display()))?;
                    eprintln!("registry: {} is peer {}", path.display(), id.libp2p_peer_id);
                    hex::encode(ed.to_bytes())
                }
                (None, Some(k)) => k.clone(),
                (None, None) => unreachable!("clap requires one"),
            };
            let mut list = read_working_seeds(&a.file.file)?;
            list.upsert(seed_list::Seed { public_key, label: a.label, models: a.models })?;
            write_json(&a.file.file, &serde_json::to_string_pretty(&list).map_err(|e| e.to_string())?)?;
            eprintln!("registry: {} seed(s) in {}", list.seeds.len(), a.file.file.display());
            Ok(())
        }
        SeedsAction::Remove(a) => {
            let mut list = read_working_seeds(&a.file.file)?;
            if !list.remove(&a.public_key) {
                return Err(format!("{} lists no seed {}", a.file.file.display(), a.public_key));
            }
            write_json(&a.file.file, &serde_json::to_string_pretty(&list).map_err(|e| e.to_string())?)
        }
        SeedsAction::Sign(a) => {
            let key = load_key(&a.dir.dir)?;
            let mut list = read_working_seeds(&a.file.file)?;
            // Always above what was published last: gateways never take a lower sequence.
            let published = std::fs::read_to_string(&a.out)
                .ok()
                .and_then(|t| seed_list::verify(&t, &hex::encode(key.verifying_key().to_bytes())).ok())
                .map_or(0, |p| p.sequence);
            list.sequence = list.sequence.max(published) + 1;
            list.issued_ms = now_ms();
            let signed = seed_list::sign(&list, &key)?;
            write_json(&a.file.file, &serde_json::to_string_pretty(&list).map_err(|e| e.to_string())?)?;
            write_json(&a.out, &signed)?;
            let pinned = hex::encode(key.verifying_key().to_bytes());
            if pinned != tokenizer_index::PINNED_INDEX_KEY {
                eprintln!("registry: note — this key ({pinned}) isn't the one this build pins; gateways will refuse the list");
            }
            eprintln!("registry: signed seed list #{} ({} seeds) → {}", list.sequence, list.seeds.len(), a.out.display());
            Ok(())
        }
    }
}

// ── bootstrap list ──

fn read_working_bootstraps(path: &Path) -> Result<BootstrapList, String> {
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BootstrapList::empty()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn bootstraps(action: BootstrapsAction) -> Result<(), String> {
    match action {
        BootstrapsAction::Add(a) => {
            let peer_id = a
                .addrs
                .first()
                .and_then(|x| openhydra_network::fence::peer_id_in(x))
                .ok_or("the first --addr must end in /p2p/<peer id>")?
                .to_base58();
            let mut list = read_working_bootstraps(&a.file.file)?;
            list.upsert(Bootstrap { peer_id: peer_id.clone(), addrs: a.addrs, region: a.region, label: a.label })?;
            write_json(&a.file.file, &serde_json::to_string_pretty(&list).map_err(|e| e.to_string())?)?;
            eprintln!("registry: {peer_id} added; {} bootstrap(s) in {}", list.bootstraps.len(), a.file.file.display());
            Ok(())
        }
        BootstrapsAction::Remove(a) => {
            let mut list = read_working_bootstraps(&a.file.file)?;
            if !list.remove(&a.peer_id) {
                return Err(format!("{} lists no bootstrap {}", a.file.file.display(), a.peer_id));
            }
            write_json(&a.file.file, &serde_json::to_string_pretty(&list).map_err(|e| e.to_string())?)?;
            eprintln!(
                "registry: removed. If it was dropped for being unsafe, also raise MIN_SEQUENCE in agent/src/bootstrap_list.rs to the sequence you sign next"
            );
            Ok(())
        }
        BootstrapsAction::Sign(a) => {
            let key = load_key(&a.dir.dir)?;
            let mut list = read_working_bootstraps(&a.file.file)?;
            // Always above what was published last: nodes never take a lower sequence.
            let previous = std::fs::read_to_string(&a.out)
                .ok()
                .and_then(|t| openhydra_network::bootstrap_list::verify_with_controls(&t, &hex::encode(key.verifying_key().to_bytes())).ok());
            let published = previous.as_ref().map_or(0, |(p, _)| p.sequence);
            list.sequence = list.sequence.max(published) + 1;
            list.issued_ms = now_ms();
            let controls = deposit_controls(previous.map(|(_, c)| c), a.mainnet_deposits, a.devnet_deposits, a.valid_days, list.issued_ms)?;
            let signed = openhydra_network::bootstrap_list::sign_with_controls(&list, &controls, &key)?;
            write_json(&a.file.file, &serde_json::to_string_pretty(&list).map_err(|e| e.to_string())?)?;
            write_json(&a.out, &signed)?;
            let pinned = hex::encode(key.verifying_key().to_bytes());
            if pinned != tokenizer_index::PINNED_INDEX_KEY {
                eprintln!("registry: note — this key ({pinned}) isn't the one this build pins; nodes will refuse the list");
            }
            eprintln!("registry: signed bootstrap list #{} ({} bootstraps) → {}", list.sequence, list.bootstraps.len(), a.out.display());
            let word = |stop: bool| if stop { "STOPPED" } else { "allowed" };
            eprintln!(
                "registry: new mainnet deposits {}, new devnet deposits {}; the signature counts for deposits for {} day(s): re-sign and publish before then",
                word(controls.stop_mainnet_deposits),
                word(controls.stop_devnet_deposits),
                a.valid_days
            );
            Ok(())
        }
    }
}

// ── HTTP service ──

struct Registry {
    pool: RefPool,
    key: SigningKey,
    spare: u32,
    packs_per_hour: u32,
    /// Per-key token bucket: (tokens, last refill).
    buckets: Mutex<HashMap<String, (f64, Instant)>>,
}

impl Registry {
    /// The key's name if the bearer key is valid and not revoked.
    fn authorize(&self, headers: &HeaderMap) -> Result<String, StatusCode> {
        let bearer = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .ok_or(StatusCode::UNAUTHORIZED)?;
        match self.pool.key(&sha256_hex(bearer.trim())) {
            Ok(Some(rec)) => Ok(rec.name),
            Ok(None) => Err(StatusCode::UNAUTHORIZED),
            Err(_) => Err(StatusCode::INTERNAL_SERVER_ERROR),
        }
    }

    /// Take one pack token for `name`; false when over the hourly rate.
    fn take_token(&self, name: &str) -> bool {
        let cap = self.packs_per_hour.max(1) as f64;
        let mut b = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        let (tokens, last) = b.entry(name.to_string()).or_insert((cap, Instant::now()));
        *tokens = (*tokens + last.elapsed().as_secs_f64() * cap / 3600.0).min(cap);
        *last = Instant::now();
        if *tokens >= 1.0 {
            *tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

fn router(reg: Arc<Registry>) -> Router {
    Router::new()
        .route("/v1/health", get(health))
        .route("/v1/pool", get(pool_view))
        .route("/v1/packs", post(packs))
        .with_state(reg)
}

async fn health(State(reg): State<Arc<Registry>>) -> Json<Value> {
    Json(json!({"ok": true, "key": hex::encode(reg.key.verifying_key().to_bytes())}))
}

/// Rounds the batch's unissued texts still make: `(if every round runs to the end, if every round is
/// decided at the first early-stop checkpoint)`. Real rounds land in between.
fn rounds_left(b: &BatchStatus, spare: u32) -> (u32, u32) {
    let (first, full) = b.info.texts_per_round(spare);
    (b.remaining / full.max(1), b.remaining / first.max(1))
}

async fn pool_view(State(reg): State<Arc<Registry>>, headers: HeaderMap) -> Result<Json<Value>, StatusCode> {
    reg.authorize(&headers)?;
    let batches = reg.pool.status().map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    Ok(Json(json!(batches
        .iter()
        .map(|b| json!({
            "label": b.info.label,
            "identity": b.info.identity.as_ref().map(|i| i.key()),
            "weights": b.info.weights,
            "handles": b.info.handles,
            "min_texts": b.info.min_texts,
            "remaining": b.remaining,
            "rounds_left": rounds_left(b, reg.spare).0,
            "rounds_left_if_early": rounds_left(b, reg.spare).1,
        }))
        .collect::<Vec<_>>())))
}

async fn packs(
    State(reg): State<Arc<Registry>>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> Result<Json<Value>, StatusCode> {
    let name = reg.authorize(&headers)?;
    // The rest of an undecided round: `{"continue": "<first pack id hex>"}`.
    if let Some(first) = req.get("continue").and_then(Value::as_str) {
        let first: [u8; 16] = hex::decode(first).ok().and_then(|b| b.try_into().ok()).ok_or(StatusCode::BAD_REQUEST)?;
        return match reg.pool.continue_pack(first, reg.spare, &name, rand::random::<[u8; 16]>(), now_ms()) {
            Ok(pack) => {
                let (bytes, sig) = sign_pack(&pack, &reg.key);
                Ok(Json(pack_reply(&bytes, &sig, &reg.key.verifying_key().to_bytes())))
            }
            Err(PoolError::Exhausted) => Ok(Json(json!({"status": "exhausted"}))),
            Err(PoolError::Key(_)) => Err(StatusCode::FORBIDDEN),
            Err(e) => {
                tracing::error!(error = ?e, "continuing a pack failed");
                Err(StatusCode::INTERNAL_SERVER_ERROR)
            }
        };
    }
    let identity = req.get("identity").filter(|v| !v.is_null()).map(|v| {
        let s = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("");
        ModelIdentity::new(s("family"), s("params"), s("quant"))
    });
    let identity = match identity {
        Some(None) => return Err(StatusCode::BAD_REQUEST),
        Some(Some(id)) => Some(id),
        None => None,
    };
    let handle = req.get("handle").and_then(Value::as_str).filter(|h| !h.is_empty() && h.len() <= 256);
    let weights = match req.get("weights").filter(|v| !v.is_null()) {
        Some(v) => Some(v.as_str().and_then(normalize_weights_digest).ok_or(StatusCode::BAD_REQUEST)?),
        None => None,
    };
    if identity.is_none() && handle.is_none() && weights.is_none() {
        return Err(StatusCode::BAD_REQUEST);
    }
    if !reg.take_token(&name) {
        return Err(StatusCode::TOO_MANY_REQUESTS);
    }
    match reg.pool.issue_pack(identity.as_ref(), handle, weights.as_deref(), reg.spare, &name, rand::random::<[u8; 16]>(), now_ms()) {
        Ok(pack) => {
            let (bytes, sig) = sign_pack(&pack, &reg.key);
            tracing::info!(gateway = name, label = pack.label, texts = pack.texts.len(), "issued a round pack");
            Ok(Json(pack_reply(&bytes, &sig, &reg.key.verifying_key().to_bytes())))
        }
        Err(PoolError::NoReference) => Ok(Json(json!({"status": "no_reference"}))),
        Err(PoolError::Exhausted) => {
            tracing::warn!(gateway = name, identity = ?identity.map(|i| i.key()), handle, "pool exhausted for this model");
            Ok(Json(json!({"status": "exhausted"})))
        }
        Err(e) => {
            tracing::error!(error = ?e, "issuing a pack failed");
            Err(StatusCode::INTERNAL_SERVER_ERROR)
        }
    }
}

fn serve(a: ServeArgs) -> Result<(), String> {
    let reg = Arc::new(Registry {
        pool: open_pool(&a.dir.dir)?,
        key: load_key(&a.dir.dir)?,
        spare: a.spare,
        packs_per_hour: a.packs_per_hour,
        buckets: Mutex::new(HashMap::new()),
    });
    let rt = tokio::runtime::Runtime::new().map_err(|e| e.to_string())?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&a.bind).await.map_err(|e| format!("{}: {e}", a.bind))?;
        eprintln!(
            "registry: serving round packs on http://{} (key {})",
            a.bind,
            hex::encode(reg.key.verifying_key().to_bytes())
        );
        axum::serve(listener, router(reg)).await.map_err(|e| e.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use openhydra_agent::registry_client::RegistryClient;
    use openhydra_protocol::logprob::{ReferenceSet, ReferenceText};

    fn registry(texts: usize, packs_per_hour: u32) -> (Arc<Registry>, String) {
        let pool = RefPool::open_in_memory().unwrap();
        let set = ReferenceSet {
            model_key: "qwen3.5-9b@q4_k_m".into(),
            identity: ModelIdentity::new("qwen3.5", "9b", "q4_k_m"),
            weights: None,
            texts: (0..texts)
                .map(|i| {
                    let ids: Vec<u32> = (0..20).map(|k| (i * 50 + k) as u32).collect();
                    ReferenceText { id: format!("t{i}"), logprobs: vec![-0.5; 19], token_ids: ids, band: 0.02 }
                })
                .collect(),
            cutoff: 2.24,
            min_texts: 4,
            early_stop: vec![],
        };
        pool.import(&set, &["Qwen3.5-9B-Q4_K_M".into()], [1; 16], 0).unwrap();
        let key = "ohreg_test".to_string();
        pool.add_key("gw1", &sha256_hex(&key), 0).unwrap();
        let reg = Registry {
            pool,
            key: SigningKey::from_bytes(&[5; 32]),
            spare: 1,
            packs_per_hour,
            buckets: Mutex::new(HashMap::new()),
        };
        (Arc::new(reg), key)
    }

    /// Serve `reg` on an ephemeral loopback port for the duration of `f`.
    fn with_server<T>(reg: Arc<Registry>, f: impl FnOnce(String) -> T + Send + 'static) -> T
    where
        T: Send + 'static,
    {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        rt.spawn(async move { axum::serve(listener, router(reg)).await.unwrap() });
        let out = std::thread::spawn(move || f(url)).join().unwrap();
        rt.shutdown_background();
        out
    }

    #[test]
    fn a_gateway_gets_verified_packs_until_the_pool_runs_out() {
        let (reg, key) = registry(10, 60);
        let pubkey = hex::encode(reg.key.verifying_key().to_bytes());
        with_server(reg, move |url| {
            let client = RegistryClient::new(&url, &key, &pubkey).unwrap();
            let id = ModelIdentity::new("Qwen3.5", "9B", "Q4_K_M");
            let a = client.fetch_pack(id.as_ref(), None, "whatever").unwrap();
            let b = client.fetch_pack(None, None, "Qwen3.5-9B-Q4_K_M").unwrap();
            assert_eq!((a.texts.len(), b.texts.len()), (5, 5));
            assert_eq!(a.issued_to, "gw1");
            assert!(a.texts.iter().all(|t| b.texts.iter().all(|u| u.digest() != t.digest())));
            assert_eq!(client.fetch_pack(id.as_ref(), None, "x"), Err(openhydra_agent::registry_client::RegistryError::Exhausted));
            let other = ModelIdentity::new("qwen3.5", "9b", "q4_0");
            assert_eq!(client.fetch_pack(other.as_ref(), None, "y"), Err(openhydra_agent::registry_client::RegistryError::NoReference));
        });
    }

    #[test]
    fn rounds_left_counts_both_full_and_early_decided_rounds() {
        let (reg, _) = registry(30, 60);
        let b = &reg.pool.status().unwrap()[0];
        let (first, full) = b.info.texts_per_round(reg.spare);
        assert_eq!(rounds_left(b, reg.spare), (b.remaining / full, b.remaining / first));
        assert!(rounds_left(b, reg.spare).0 <= rounds_left(b, reg.spare).1);
    }

    #[test]
    fn an_undecided_first_stage_is_continued_once_over_http() {
        let (reg, key) = registry(4, 60);
        let mut set = ReferenceSet {
            model_key: "g".into(),
            identity: ModelIdentity::new("gemma4", "e4b", "q4_k_m"),
            weights: None,
            texts: (0..30)
                .map(|i| {
                    let ids: Vec<u32> = (0..20).map(|k| (10_000 + i * 50 + k) as u32).collect();
                    ReferenceText { id: format!("g{i}"), logprobs: vec![-0.5; 19], token_ids: ids, band: 0.02 }
                })
                .collect(),
            cutoff: 2.0,
            min_texts: 12,
            early_stop: vec![],
        };
        set.early_stop = vec![openhydra_protocol::logprob::Checkpoint { after: 4, pass_below: Some(1.5), fail_above: 2.5 }];
        reg.pool.import(&set, &[], [7; 16], 0).unwrap();
        let pubkey = hex::encode(reg.key.verifying_key().to_bytes());
        with_server(reg, move |url| {
            use openhydra_agent::registry_client::RegistryError;
            let client = RegistryClient::new(&url, &key, &pubkey).unwrap();
            let first = client.fetch_pack(set.identity.as_ref(), None, "x").unwrap();
            assert_eq!(first.texts.len(), 5, "checkpoint 4 + 1 spare");
            let rest = client.continue_pack(first.pack_id).unwrap();
            assert_eq!(rest.texts.len(), 8, "to min_texts 12 + 1 spare");
            assert!(matches!(client.continue_pack(first.pack_id), Err(RegistryError::Request(e)) if e.contains("403")));
        });
    }

    #[test]
    fn bad_keys_wrong_pins_and_rate_limits_are_refused() {
        let (reg, key) = registry(40, 2);
        let pubkey = hex::encode(reg.key.verifying_key().to_bytes());
        with_server(reg, move |url| {
            use openhydra_agent::registry_client::RegistryError;
            let id = ModelIdentity::new("qwen3.5", "9b", "q4_k_m");
            let bad = RegistryClient::new(&url, "ohreg_wrong", &pubkey).unwrap();
            assert!(matches!(bad.fetch_pack(id.as_ref(), None, "x"), Err(RegistryError::Request(e)) if e.contains("401")));
            let wrong_pin = RegistryClient::new(&url, &key, &"11".repeat(32)).unwrap();
            assert!(matches!(wrong_pin.fetch_pack(id.as_ref(), None, "x"), Err(RegistryError::Invalid(_))));
            // The wrong-pin fetch still consumed a pack token: one left, then 429.
            let good = RegistryClient::new(&url, &key, &pubkey).unwrap();
            assert!(good.fetch_pack(id.as_ref(), None, "x").is_ok());
            assert!(matches!(good.fetch_pack(id.as_ref(), None, "x"), Err(RegistryError::Request(e)) if e.contains("429")));
        });
    }

    /// Review 7 Dec (A5): `registry bootstraps`: an added bootstrap whose second address names
    /// another peer is refused (nothing written); signing always goes above the list already in the
    /// output file; removing the last bootstrap leaves a working list that can't be signed (an empty
    /// list would leave every node that took it nowhere to start), and the published file stays.
    #[test]
    fn bootstraps_add_sign_and_remove_keep_the_list_safe() {
        const US: &str = "12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb";
        const EU: &str = "12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT";
        let dir = tempfile::tempdir().unwrap();
        let key = SigningKey::from_bytes(&[13; 32]);
        std::fs::write(key_path(dir.path()), key.to_bytes()).unwrap();
        let pinned = hex::encode(key.verifying_key().to_bytes());
        let (file, out) = (dir.path().join("bootstraps.json"), dir.path().join("bootstrap-list.json"));
        let fa = || BootstrapsFileArg { file: file.clone() };
        let add = |addrs: Vec<String>| bootstraps(BootstrapsAction::Add(BootstrapsAddArgs { file: fa(), addrs, region: "us".into(), label: String::new() }));
        let sign = || bootstraps(BootstrapsAction::Sign(BootstrapsSignArgs { dir: DirArg { dir: dir.path().to_path_buf() }, file: fa(), out: out.clone(), mainnet_deposits: None, devnet_deposits: None, valid_days: 30 }));
        let published = || openhydra_network::bootstrap_list::verify(&std::fs::read_to_string(&out).unwrap(), &pinned).unwrap().sequence;

        let err = add(vec![format!("/ip4/45.79.190.172/tcp/4001/p2p/{US}"), format!("/ip4/45.79.190.173/tcp/4001/p2p/{EU}")]).unwrap_err();
        assert!(err.contains("must end in"), "{err}");
        assert!(!file.exists(), "nothing written");
        add(vec![format!("/ip4/45.79.190.172/tcp/4001/p2p/{US}")]).unwrap();

        // The output file already holds #41 (published from another checkout): the next is #42.
        let mut l41 = BootstrapList::empty();
        l41.sequence = 41;
        l41.upsert(Bootstrap { peer_id: US.into(), addrs: vec![format!("/ip4/45.79.190.172/tcp/4001/p2p/{US}")], region: "us".into(), label: String::new() }).unwrap();
        std::fs::write(&out, openhydra_network::bootstrap_list::sign(&l41, &key).unwrap()).unwrap();
        sign().unwrap();
        assert_eq!(published(), 42);
        sign().unwrap();
        assert_eq!(published(), 43);

        bootstraps(BootstrapsAction::Remove(BootstrapsRemoveArgs { file: fa(), peer_id: US.into() })).unwrap();
        let err = sign().unwrap_err();
        assert!(err.contains("no bootstrap"), "{err}");
        assert_eq!(published(), 43, "the published list stays");
        assert!(bootstraps(BootstrapsAction::Remove(BootstrapsRemoveArgs { file: fa(), peer_id: US.into() })).unwrap_err().contains("lists no bootstrap"));
    }

    /// Phase 3 (23 Dec): `registry bootstraps sign` signs the stop switch and an expiry (30 days by
    /// default, 1–30 allowed); a re-sign without a switch keeps what the published list said; the
    /// written file verifies with its controls (and under the v0.4.0 rules: `verify` unchanged).
    #[test]
    fn bootstraps_sign_carries_the_deposit_switch_and_an_expiry() {
        const US: &str = "12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb";
        let dir = tempfile::tempdir().unwrap();
        let key = SigningKey::from_bytes(&[14; 32]);
        std::fs::write(key_path(dir.path()), key.to_bytes()).unwrap();
        let pinned = hex::encode(key.verifying_key().to_bytes());
        let (file, out) = (dir.path().join("bootstraps.json"), dir.path().join("bootstrap-list.json"));
        bootstraps(BootstrapsAction::Add(BootstrapsAddArgs { file: BootstrapsFileArg { file: file.clone() }, addrs: vec![format!("/ip4/45.79.190.172/tcp/4001/p2p/{US}")], region: "us".into(), label: String::new() })).unwrap();
        let sign = |mainnet: Option<DepositSwitch>, devnet: Option<DepositSwitch>, valid_days: u64| {
            bootstraps(BootstrapsAction::Sign(BootstrapsSignArgs { dir: DirArg { dir: dir.path().to_path_buf() }, file: BootstrapsFileArg { file: file.clone() }, out: out.clone(), mainnet_deposits: mainnet, devnet_deposits: devnet, valid_days }))
        };
        let read = || openhydra_network::bootstrap_list::verify_with_controls(&std::fs::read_to_string(&out).unwrap(), &pinned).unwrap();
        let day = 24 * 60 * 60 * 1000;

        // First sign: nothing at --out, so deposits allowed; 30 days.
        sign(None, None, 30).unwrap();
        let (l, c) = read();
        assert_eq!((l.sequence, c.stop_mainnet_deposits, c.stop_devnet_deposits), (1, false, false));
        assert_eq!(c.expires_ms, Some(l.issued_ms + 30 * day));
        // The stop switch.
        sign(Some(DepositSwitch::Stop), None, 30).unwrap();
        let (l, c) = read();
        assert_eq!((l.sequence, c.stop_mainnet_deposits, c.stop_devnet_deposits), (2, true, false));
        // A monthly re-sign with no switch keeps the stop.
        sign(None, Some(DepositSwitch::Stop), 7).unwrap();
        let (l, c) = read();
        assert_eq!((l.sequence, c.stop_mainnet_deposits, c.stop_devnet_deposits), (3, true, true));
        assert_eq!(c.expires_ms, Some(l.issued_ms + 7 * day));
        // Allowed again, explicitly.
        sign(Some(DepositSwitch::Allow), Some(DepositSwitch::Allow), 30).unwrap();
        let (l, c) = read();
        assert_eq!((l.sequence, c.stop_mainnet_deposits, c.stop_devnet_deposits), (4, false, false));
        // More than 30 days (or 0) is refused, and the published file stays.
        assert!(sign(None, None, 31).unwrap_err().contains("1 to 30"));
        assert!(sign(None, None, 0).unwrap_err().contains("1 to 30"));
        assert_eq!(read().0.sequence, 4);
        // The old reader takes it.
        assert_eq!(openhydra_network::bootstrap_list::verify(&std::fs::read_to_string(&out).unwrap(), &pinned).unwrap(), l);
        // clap: the default is 30, the range 1–30, the switch words `stop` and `allow`.
        #[derive(clap::Parser)]
        struct Cli {
            #[command(subcommand)]
            action: BootstrapsAction,
        }
        let parse = |args: &[&str]| <Cli as clap::Parser>::try_parse_from([&["x", "sign", "--dir", "d", "--file", "f", "--out", "o"], args].concat());
        match parse(&[]).unwrap().action {
            BootstrapsAction::Sign(a) => assert_eq!((a.valid_days, a.mainnet_deposits, a.devnet_deposits), (30, None, None)),
            _ => panic!("not sign"),
        }
        match parse(&["--mainnet-deposits", "stop", "--valid-days", "14"]).unwrap().action {
            BootstrapsAction::Sign(a) => assert_eq!((a.valid_days, a.mainnet_deposits), (14, Some(DepositSwitch::Stop))),
            _ => panic!("not sign"),
        }
        assert!(parse(&["--valid-days", "31"]).is_err());
        assert!(parse(&["--mainnet-deposits", "pause"]).is_err());
    }
}
