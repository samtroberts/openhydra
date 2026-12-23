// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! OpenHydra Desktop — a Tauri v2 shell around `openhydra-agent`.
//!
//! Two roles, two supervised child processes of the CLI binary (the validated dual-role
//! pattern: separate identities + listen ports per role):
//! * **provider** — `provide --engine-kind auto`: share this machine's local engines.
//! * **gateway** — `serve`: a local OpenAI-compatible endpoint backed by the network.
//!
//! The GUI never runs the swarm in-process — the CLI stays the single source of truth,
//! a crash is isolated to the child, and stop is just a kill. Status comes from parsing
//! the agent's own log lines; the engines panel calls the agent crate's
//! [`detect_engines`](openhydra_agent::detect::detect_engines) directly (pure local HTTP
//! probes, no swarm needed).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::collections::{HashMap, VecDeque};
use std::io::BufRead;
use std::path::PathBuf;
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tauri::{Emitter, Manager};
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};

mod cli;
mod clock;
mod geo;
mod hostinfo;
mod connectors;
mod installer;
mod proc;
mod app_text;
mod card_arrivals;
use card_arrivals::PendingCards;
mod login_item;
mod torrent_app;
mod pf_tool;
mod engine_rows;
mod llama_run;
// Unix only: on Windows the app's job object ends its helpers with it (`winjob`), so there are no
// leftovers to find, and its tests (Unix paths and `ps` output) are Unix-only with it (confirmation
// run 11 Dec, Windows: two of them failed there and the module was unused code). In the agent's
// library since 11 Dec, so the end-to-end stop tests run the same sweep.
#[cfg(unix)]
use openhydra_agent::leftovers;
#[cfg(windows)]
mod winjob;

// ── Child-pid registry (crash/kill safety) ──
//
// `RunEvent::Exit` covers a normal quit, but NOT a SIGTERM/SIGINT to the app (observed
// live: killing the app orphaned both agents, which kept the ports and served
// invisibly). Two layers close that:
// * a **signal handler** kills the registered pids before the app dies — the registry is
//   plain atomics because only `kill(2)` is async-signal-safe, not mutexes;
// * a **sweep at next launch** stops agents that survived even SIGKILL (where no handler can run):
//   on Unix every helper of this profile whose app is gone ([`leftovers`]), not only the pids in the
//   pidfile, each asked over its status API with the previous run's token to leave now (it tells the
//   network), else signalled; on Windows the pidfile's, matched on this app's agent binary;
// * and each helper watches its app itself (`OPENHYDRA_EXIT_WITH_PARENT`): once the app is no
//   longer its parent it leaves the network and exits (live run 11 Dec, Linux: a gateway whose app
//   was killed lived on for 35 minutes and held the next app's ports).

static PROVIDER_PID: AtomicU32 = AtomicU32::new(0);
static GATEWAY_PID: AtomicU32 = AtomicU32::new(0);

/// Fix plan G: the gateway should be running (started, and not stopped by the user or the app
/// quitting): if it exits, [`gateway_watchdog`] starts it again.
static GATEWAY_WANTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Held while the gateway is started, stopped or restarted, and while the app quits: the watchdog
/// checks [`GATEWAY_WANTED`] and starts a gateway under it, so a quit can't fall between its check
/// and its start (an orphan gateway started during shutdown).
static GATEWAY_LIFECYCLE: Mutex<()> = Mutex::new(());

fn pidfile() -> PathBuf {
    // Tests start real stand-in children through the same path: they must never write the person's
    // own profile, where a running app keeps its helpers' pids (12 Dec 2026).
    #[cfg(test)]
    return std::env::temp_dir().join(format!("openhydra-test-desktop-agents-{}.pid", std::process::id()));
    #[cfg(not(test))]
    openhydra_dir().join("desktop-agents.pid")
}

/// Record a role's child pid (0 = none) in its atomic slot + the on-disk pidfile.
fn registry_set(slot: &AtomicU32, pid: u32) {
    slot.store(pid, Ordering::SeqCst);
    let (p, g) = (PROVIDER_PID.load(Ordering::SeqCst), GATEWAY_PID.load(Ordering::SeqCst));
    if p == 0 && g == 0 {
        let _ = std::fs::remove_file(pidfile());
    } else {
        let file = pidfile();
        if let Some(dir) = file.parent() { let _ = std::fs::create_dir_all(dir); }
        let _ = std::fs::write(file, format!("{p}\n{g}\n"));
    }
}

/// At launch, stop agents a previous app instance left behind. Unix: every helper of this profile
/// whose app is gone ([`stop_leftover_helpers`]): the pidfile alone missed them, since a stop clears
/// it before its helper is gone. Windows (11 Nov: an agent left by a crash or an update kept the
/// ports): the pidfile's pids that run this app's own agent binary, by full path.
fn sweep_stale_agents() {
    #[cfg(unix)]
    remember_status_token();
    #[cfg(unix)]
    stop_leftover_helpers();
    #[cfg(windows)]
    if let Ok(content) = std::fs::read_to_string(pidfile()) {
        for pid in content.lines().filter_map(|l| l.trim().parse::<u32>().ok()).filter(|p| *p != 0) {
            if agent_binary().is_some_and(|exe| crate::winjob::kill_if_running(pid, &exe)) {
                eprintln!("openhydra-desktop: reaped stale agent pid {pid} from a previous run");
            }
        }
    }
    let _ = std::fs::remove_file(pidfile());
    // A model download of an app that was killed.
    pf_tool::sweep(&pf_place());
}

/// Stop this profile's leftover helpers ([`leftovers::stop_leftovers`]: asked over their status API
/// with the previous run's token to leave now, else SIGTERM), bounded by [`STOP_GRACE`]. Returns how
/// many were found.
#[cfg(unix)]
fn stop_leftover_helpers() -> usize {
    let previous = PREVIOUS_STATUS_TOKEN.get().and_then(Option::as_deref);
    leftovers::stop_leftovers(&openhydra_dir(), std::process::id(), previous, STOP_GRACE).found.len()
}

/// The status token the previous run of this app gave its helpers (`status-token` in the profile,
/// this user's only), read at start before this run's replaces it: the start-up sweep asks that
/// run's leftovers with it to leave now (11 Dec 2026, second change). Each run has its own token;
/// the file only ever lets the next run reach the helpers of the one before.
#[cfg(unix)]
static PREVIOUS_STATUS_TOKEN: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();

#[cfg(unix)]
fn status_token_file() -> PathBuf {
    openhydra_dir().join("status-token")
}

/// Read the previous run's status token, then keep this run's in its place (written this user's
/// only from the first byte). A file that can't be read or written only means the next run's sweep
/// falls back to SIGTERM.
#[cfg(unix)]
fn remember_status_token() {
    let file = status_token_file();
    let previous = std::fs::read_to_string(&file)
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| t.len() == 32 && t.bytes().all(|b| b.is_ascii_hexdigit()) && t != status_token());
    let _ = PREVIOUS_STATUS_TOKEN.set(previous);
    let _ = std::fs::create_dir_all(openhydra_dir());
    if let Err(e) = openhydra_agent::file_access::write_private(&file, status_token().as_bytes()) {
        eprintln!("openhydra: couldn't keep the helpers' status token for the next start ({e})");
    }
}

/// Stop the registered children and re-raise. Only async-signal-safe calls in here. SIGTERM, not
/// SIGKILL (#19): each departs and exits by itself, an idle one within about a second, one giving an
/// answer once it is finished (at most 10 s after this app is gone: `OPENHYDRA_EXIT_WITH_PARENT`),
/// and one that somehow doesn't is reaped by the next launch's sweep.
#[cfg(unix)]
extern "C" fn on_signal(sig: libc::c_int) {
    // The watchdog starts no gateway from here on (an atomic store is async-signal-safe).
    GATEWAY_WANTED.store(false, Ordering::SeqCst);
    for slot in [&PROVIDER_PID, &GATEWAY_PID] {
        let pid = slot.load(Ordering::SeqCst);
        if pid != 0 {
            unsafe { libc::kill(pid as i32, libc::SIGTERM) };
        }
    }
    // A model download or its set-up, with everything it started. Not llama.cpp: its watcher ends it
    // once the sharing process has finished its answers (`llama_run::watch`).
    crate::proc::end_trees_from_signal();
    unsafe {
        libc::signal(sig, libc::SIG_DFL);
        libc::raise(sig);
    }
}

#[cfg(unix)]
fn install_signal_handlers() {
    unsafe {
        for sig in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
            libc::signal(sig, on_signal as libc::sighandler_t);
        }
    }
}

#[cfg(not(unix))]
fn install_signal_handlers() {}

/// Cap on retained log lines per role (ring buffer).
const LOG_CAP: usize = 500;
/// Listen ports for the two roles (distinct identities + ports, like the live tests).
const PROVIDER_PORT: u16 = 4111;
const GATEWAY_PORT: u16 = 4112;
/// Loopback ports for each role's `--status-bind` introspection endpoint (P0/P1).
const PROVIDER_STATUS_PORT: u16 = 9464;
const GATEWAY_STATUS_PORT: u16 = 9465;

/// A per-launch random bearer token for the status endpoints, so another local user or
/// process can't read this node's peer/DHT data. Derived once at process start from the
/// pid + a monotonic-ish counter (Math.random-free; the runtime forbids system-time RNG
/// helpers but std's `RandomState` gives us entropy for a hash seed).
fn status_token() -> &'static str {
    use std::sync::OnceLock;
    static TOKEN: OnceLock<String> = OnceLock::new();
    TOKEN.get_or_init(|| {
        use std::hash::{BuildHasher, Hasher};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u32(std::process::id());
        h.write_usize(&TOKEN as *const _ as usize);
        format!("{:016x}{:016x}", h.finish(), {
            let mut h2 = std::collections::hash_map::RandomState::new().build_hasher();
            h2.write_u64(h.finish());
            h2.finish()
        })
    })
}

/// The local gateway key (`~/.openhydra/gateway.key`, owner-only, created on first use): the
/// desktop's gateway requires it on `/v1/*`, the app's own calls present it, and Connect / `launch`
/// write it into the coding tools' configs. `None` only if the file can't be written; the gateway then
/// runs without one (open to local programs, refusing web pages) and says so.
fn gateway_api_key() -> Option<String> {
    gateway_key_cell().read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The key as this run holds it (replaced by [`gateway_key_replace`]).
fn gateway_key_cell() -> &'static std::sync::RwLock<Option<String>> {
    use std::sync::{OnceLock, RwLock};
    static KEY: OnceLock<RwLock<Option<String>>> = OnceLock::new();
    KEY.get_or_init(|| {
        RwLock::new(match openhydra_agent::gateway_key::load_or_create(&openhydra_dir().join("gateway.key")) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("openhydra: could not create the local gateway key ({e}); the gateway runs without one");
                None
            }
        })
    })
}

/// Show the local API key in the app. Asked in a native dialog each time, so script in the page
/// can't read it unseen: with the key, any program on this computer can use the local API.
#[tauri::command(async)]
fn gateway_key_show(app: tauri::AppHandle) -> Result<String, String> {
    let key = gateway_api_key().ok_or("there is no local API key (its file couldn't be written)")?;
    if !native_confirm(&app, "Show the local API key?", "Any program that has this key can use OpenHydra's local API on this device. Show it only when you need to paste it into a tool.", "Show the key") {
        return Err("Cancelled".into());
    }
    Ok(key)
}

/// Replace the local API key: the old one stops working at once. Tools connected from this app
/// get the new key written into their configs; anything else that held the old key (a script, a
/// tool set up by hand) must be given the new one. The local API restarts if it is running.
#[tauri::command(async)]
fn gateway_key_replace(app: tauri::AppHandle, state: tauri::State<'_, AppState>) -> Result<(), String> {
    if !native_confirm(&app, "Make a new local API key?", "The current key stops working now. Tools you connected from OpenHydra are updated; scripts and tools you set up by hand need the new key. The local API restarts, which cuts off requests in progress.", "Make a new key") {
        return Err("Cancelled".into());
    }
    let key = openhydra_agent::gateway_key::replace(&openhydra_dir().join("gateway.key")).map_err(|e| format!("write the new key: {e}"))?;
    *gateway_key_cell().write().unwrap_or_else(|e| e.into_inner()) = Some(key);
    let port = state.settings.lock().map(|s| s.gateway_port).unwrap_or(16527);
    for (tool, outcome) in openhydra_agent::connect::refresh_keys(&format!("http://127.0.0.1:{port}")) {
        if let Err(e) = outcome {
            eprintln!("openhydra: could not update {tool}'s config with the new key: {e}");
        }
    }
    // The running gateway still requires the old key: restart it with the new one.
    let _lifecycle = GATEWAY_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    if state.gateway.lock().map(|r| r.status.running).unwrap_or(false) {
        let child = state.gateway.lock().expect("role lock").take_child();
        stop_gateway_agent(child);
        spawn_gateway(&state)?;
    }
    Ok(())
}

/// An HTTP client for this app's own gateway (presents the gateway key). A streamed chat may run as
/// long as the gateway lets it (up to 6 h for a long `max_tokens`), not the client's 10-minute
/// default, which cut long replies off (ADVERSARIAL item 6).
fn gateway_client() -> Result<openhydra_agent::ReqwestClient, String> {
    match gateway_api_key() {
        Some(k) => openhydra_agent::ReqwestClient::with_bearer(&k),
        None => openhydra_agent::ReqwestClient::new(),
    }
    .map(|c| c.with_stream_timeout(std::time::Duration::from_secs(6 * 60 * 60 + 10 * 60)))
    .map_err(|e| e.to_string())
}

// ── Settings (persisted at ~/.openhydra/desktop.json) ──

/// Whether Settings shows the "Act as a relay for other peers" switch (SL14: not until community
/// relays ship, plan X14). While it's hidden the saved `peer_relay` is ignored.
const PEER_RELAY_SWITCH_SHOWN: bool = false;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    /// Extra bootstrap multiaddrs (`/ip4/…/tcp/4001/p2p/<peer-id>`), one per entry, used on top of
    /// the release build's built-in ones (see [`builtin_bootstraps`]). Empty is valid on a LAN
    /// (mDNS discovers peers); joining the public network needs at least one, built in or here.
    bootstraps: Vec<String>,
    /// Local port the OpenAI-compatible gateway binds on 127.0.0.1.
    gateway_port: u16,
    /// Pass `--engine-autostart` to the provider (start LM Studio / Ollama if down).
    engine_autostart: bool,
    /// Pass `--prompt-scoring auto`: let gateways run the teacher-forced log-prob identity check on
    /// this provider's engines (the route to the A2 authenticity tier): vLLM / SGLang, llama.cpp /
    /// mistral.rs builds with the OpenHydra scoring endpoint, and Ollama / LM Studio models through
    /// the bundled side-scorer. Opt-in — the checks spend engine time (at most 2 at once).
    authenticity_checks: bool,
    /// Let the gateway's audits replay a greedy request to a public model to a second provider
    /// (`--audit-replay on`): the strongest check, but the prompt reaches that provider too. Off by
    /// default: audits then send generated test prompts instead.
    audit_replay: bool,
    /// Let the gateway download a model's tokenizer from Hugging Face the first time it serves a model
    /// the signed tokenizer index lists, to check billed token counts (W4), on the public network. On
    /// by default; off passes `--no-tokenizer-downloads` (only tokenizers already downloaded are
    /// used). The download tells Hugging Face which models this gateway uses, never what it sends.
    tokenizer_downloads: bool,
    /// The same, in a private deployment (`public_network` off): off by default there, so a private
    /// deployment contacts no outside service unless the user turns this on (review 2026-10-14, D1).
    /// See [`tokenizer_downloads_on`].
    private_tokenizer_downloads: bool,
    /// Join through OpenHydra's public network: the built-in bootstraps and the production relays.
    /// Off = a private deployment: only the user's own bootstraps (and the LAN, never OpenHydra's
    /// own, even listed), with `--public-relays off` and `--tokenizer-index-url off`. Update checks
    /// still follow `auto_update_check` (owner, 11 Dec 2026). On by default.
    public_network: bool,
    /// Only use providers this gateway has verified at least to this tier: `"off"` (any provider,
    /// the default), `"A1"` or `"A2"` (`--min-authenticity <tier> --assurance gate`).
    min_authenticity: String,
    /// Retired (9 Dec): the search service the chat's web search switch used. Web search left the
    /// app; the field is kept so settings files that have it still load and keep it, but nothing
    /// reads it and `save_settings` keeps the saved value (the page can't set it).
    search_url: String,
    /// #4: verbose agent logging. Off by default (quiet `RUST_LOG=warn`) so the log ring stays
    /// light; on raises the agent to info/debug for troubleshooting. The essential status lines
    /// are `eprintln!` (not `RUST_LOG`-gated), so quiet mode never breaks the status views.
    verbose_logs: bool,
    /// #9: user-editable device name, shown in the app and offered as this device's label when it
    /// joins a swarm. Empty → derive from the OS.
    device_name: String,
    /// Act as a circuit relay for peers behind strict NATs (`--peer-relay`). Off by default, like
    /// the agent; it only takes effect when this node is publicly reachable.
    peer_relay: bool,
    /// LAN discovery (mDNS): peers on the same network find each other and connect directly. On by
    /// default; off passes `--no-mdns` to the agents. In Settings › Network since 9 Dec.
    lan_discovery: bool,
    /// Settings › Network › Private deployment (9 Dec): this private network's name
    /// (`--network-id`). Passed only while `public_network` is off. "" = none (the agent then tells
    /// private networks apart by their bootstraps).
    network_id: String,
    /// The private network key file (`--private-network-key-file`), private deployment only. Set by
    /// `network_key_make` / `network_key_load` (native dialogs), cleared by `network_file_clear`;
    /// `save_settings` keeps the saved value, so page script can't point the helpers at a file.
    network_key_file: String,
    /// Only the peers listed in this file may connect (`--allow-peers-file`), private deployment
    /// only. Set by `allow_peers_load`, cleared by `network_file_clear`; kept by `save_settings`.
    allow_peers_file: String,
    /// Allow only the peers this computer's groups and cards name (`--allow-swarm-peers`), private
    /// deployment only. Off by default.
    allow_swarm_peers: bool,
    /// Extra addresses sharing listens on (`--listen`), on top of 4111's TCP and QUIC ones.
    listen_extra: Vec<String>,
    /// The router to ask for an inbound IPv6 pinhole for sharing's ports (`--pcp-gateway`). "" = off.
    pcp_gateway: String,
    /// Experimental connection reversal (`--connection-reversal`), both helpers. Off by default.
    connection_reversal: bool,
    /// The hole-punch work items' switches (hole-punch plan, owner's decision 3, 20 Dec 2026): set in
    /// this file only, never on a Settings screen, and passed to both helpers as `--punch-…` flags
    /// when not the default. `save_settings` keeps the saved value (the page can't set it).
    punch: PunchSettings,
    /// Use OpenHydra's relay servers (on the public network). On by default (today's behaviour); off
    /// passes `--no-openhydra-relays` to both helpers and the rig one-shot: no reservation on them, no
    /// connection through them; the public network, its bootstraps and discovery stay.
    openhydra_relays: bool,
    /// Seconds between sharing's re-announcements (`provide --reannounce-secs`), 30–140; passed
    /// only when not the agent's default (120).
    reannounce_secs: u64,
    /// Which local engine the provider serves (`--engine-kind`): `auto` (detect every running
    /// engine) or one of [`ENGINE_KINDS`].
    engine_kind: String,
    /// The engine's base URL (`--engine`), for a specific `engine_kind`. Empty → that engine's
    /// standard port.
    engine_endpoint: String,
    /// Legacy per-model share allowlist. Superseded by `~/.openhydra/share-policy.json` (the
    /// hot-reloaded source of truth — see `save_share_policy`); kept as a one-release **mirror** so a
    /// downgrade still reads it. Migrated into the policy file on first run (empty → share-all,
    /// non-empty → that list). Not read by the running provider anymore.
    #[serde(default)]
    shared_models: Vec<String>,
    /// Persisted sharing INTENT — was the provider role running when we last toggled it? The provider
    /// is a child process killed on quit/update (`kill_all` on exit), so without this every restart
    /// silently stopped sharing. Set by start/stop_provider; read on launch to resume.
    sharing_enabled: bool,
    /// Resume sharing automatically on launch when `sharing_enabled` is set (informed opt-out — the UI
    /// can clear it). Default on.
    resume_on_launch: bool,
    /// Set once this install has written its own share-policy file. From then on a missing policy
    /// file means "share nothing" (fail closed), never a migration from the legacy list, which
    /// would share every model globally. Managed by the backend; `save_settings` preserves it.
    share_policy_initialized: bool,
    /// The user has confirmed what they share in the Share dialog (or was already sharing when they
    /// updated). Until then, starting to share opens the dialog, even if an older build left a
    /// "share everything" policy behind. Managed by `confirm_sharing`; `save_settings` preserves it.
    sharing_confirmed: bool,
    /// Sharing scheduler, stage 1: a pause the user made (`Some(0)` = until they resume, otherwise
    /// the unix ms it ends at), kept so restarting the app or sharing doesn't end it. Managed by
    /// the backend (pause / resume / stop); `save_settings` preserves it.
    share_paused_until_ms: Option<u64>,
    /// Keep this computer awake while it shares and is plugged in; never on battery. Default on.
    keep_awake: bool,
    /// Show each model's company logo, fetched once per company from Hugging Face (huggingface.co,
    /// and its avatar host cdn-avatars.huggingface.co) and kept on this computer. Default on; never
    /// fetched in a private deployment. The coding tools' logos ship with the app and don't depend
    /// on this setting.
    model_logos: bool,
    /// "Weights match the published file": look up, by itself, whether the file of each model this
    /// computer shares with everyone is the one its publisher put out (registry.ollama.ai or
    /// huggingface.co learn the model's public name), while sharing is on and on the public network
    /// only. Default on. "Check now" works for any model whatever this says; in a private deployment
    /// nothing is ever looked up. See `openhydra_agent::weights_check`.
    weights_lookup: bool,
    /// Place computers on the Network screen to the city: DB-IP's "IP to City Lite" list is fetched
    /// from db-ip.com after install and once a month (about 59 MB). Default on; never fetched in a
    /// private deployment. Off: regions stay at country level, from the small bundled table.
    city_locations: bool,
    /// Models › Discover: which sources a search asks (Hugging Face, Pirate Face), and whether a
    /// download there also sends pieces to others. All on by default; never in a private deployment.
    /// Nothing is asked until the person opens Discover: then Hugging Face only, for its most
    /// downloaded models (`discover_popular`, no words); a search asks when the person types.
    discover_hf: bool,
    discover_pf: bool,
    discover_share: bool,
    /// Create keeps what you make on this computer (`~/.openhydra/created`, `created_*`). Default on.
    /// Off: nothing new is kept; what is kept stays until the person deletes it. Nothing is sent.
    keep_created: bool,
    /// The most this user would pay for a million tokens, in USDC as decimal text ("" = no limit).
    /// Models whose providers ask more are marked in the app. Nothing is charged in this version;
    /// when paying arrives, a provider asking more than this is not used.
    max_price_per_mtok: String,
    /// Closing the window keeps the app running in the menu bar / tray (the default, and the only
    /// behaviour before this setting). Off: closing the window quits the app as Quit does.
    keep_running_on_close: bool,
    /// Look for a new version in the background (at start and hourly), on the public network only.
    /// Default on. "Check now" works either way, in a private deployment too (see [`update_checks`]).
    auto_update_check: bool,
    /// Payment channels (x402 batch-settlement on Solana): paying for priced answers, and being
    /// paid for this computer's. Off by default. Saved and checked by its own command
    /// (`save_channel_settings`), not by the settings form.
    #[serde(default)]
    channels: ChannelSettings,
    /// Persisted-settings schema version, for future migrations (see `load_settings`). Files written
    /// before versioning (field absent) parse as 1; fresh installs + re-saves write the current one.
    #[serde(default = "default_schema_version")]
    schema_version: u32,
}

/// Payment channels: the settings the app passes to its gateway (paying) and provider (being paid).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
struct ChannelSettings {
    enabled: bool,
    /// `devnet` (no real money) or `mainnet`.
    network: String,
    /// The Solana JSON-RPC endpoint.
    rpc: String,
    /// The Solana keypair file of the wallet (as `solana-keygen` writes it).
    wallet: String,
    /// Being paid: where payouts go ("" = the wallet), the smallest deposit a channel opens with,
    /// the amount owed that is claimed, and the grace period (seconds).
    pay_to: String,
    min_deposit: String,
    claim_at: String,
    grace_secs: u64,
}

impl Default for ChannelSettings {
    fn default() -> Self {
        ChannelSettings {
            enabled: false,
            network: "devnet".into(),
            rpc: "https://api.devnet.solana.com".into(),
            wallet: String::new(),
            pay_to: String::new(),
            min_deposit: "1.00".into(),
            claim_at: "0.10".into(),
            grace_secs: 86_400,
        }
    }
}

/// Where a role keeps what it has counted on its channels.
fn channel_state_path(provider: bool) -> PathBuf {
    openhydra_dir().join(if provider { "channels-provider.json" } else { "channels-gateway.json" })
}

/// The agent's flags for payment channels (none when they are off): the gateway pays from them, the
/// provider (`provider`) is paid through them.
fn channel_args(c: &ChannelSettings, provider: bool) -> Vec<String> {
    if !c.enabled || c.wallet.trim().is_empty() {
        return Vec::new();
    }
    let mut out: Vec<String> = vec![
        "--channel-rpc".into(),
        c.rpc.trim().into(),
        "--channel-wallet".into(),
        c.wallet.trim().into(),
        "--channel-state".into(),
        channel_state_path(provider).to_string_lossy().into_owned(),
        "--channel-network".into(),
        c.network.clone(),
    ];
    if provider {
        if !c.pay_to.trim().is_empty() {
            out.extend(["--channel-pay-to".into(), c.pay_to.trim().into()]);
        }
        out.extend([
            "--channel-min-deposit".into(),
            c.min_deposit.trim().into(),
            "--channel-claim-at".into(),
            c.claim_at.trim().into(),
            "--channel-grace-secs".into(),
            c.grace_secs.to_string(),
        ]);
    }
    out
}

/// Check channel settings before they are saved: everything the agent would refuse at start.
fn validate_channel_settings(c: &ChannelSettings) -> Result<(), String> {
    if !c.enabled {
        return Ok(());
    }
    if c.network != "devnet" && c.network != "mainnet" {
        return Err("the network is devnet or mainnet".into());
    }
    let rpc = c.rpc.trim();
    if !(rpc.starts_with("https://") || rpc.starts_with("http://127.0.0.1") || rpc.starts_with("http://localhost")) {
        return Err("the Solana endpoint must be an https:// address (or a local one)".into());
    }
    openhydra_agent::paychan::wallet::Wallet::load(std::path::Path::new(c.wallet.trim())).map_err(|e| format!("the wallet file: {e}"))?;
    if !c.pay_to.trim().is_empty() {
        openhydra_agent::paychan::svm::Address::parse(c.pay_to.trim()).map_err(|_| "where payouts go isn't a Solana address".to_string())?;
    }
    openhydra_agent::prices::parse_usdc(&c.min_deposit).map_err(|e| format!("the smallest deposit: {e}"))?;
    openhydra_agent::prices::parse_usdc(&c.claim_at).map_err(|e| format!("the amount claimed: {e}"))?;
    if !(900..=2_592_000).contains(&c.grace_secs) {
        return Err("the grace period is 900 seconds to 30 days".into());
    }
    Ok(())
}

/// The hole-punch switches in `desktop.json` (`"punch": {...}`): one per work item of the hole-punch
/// plan, on by default, and `legacy`, the kill switch that returns both helpers to 0.3.25's hole
/// punch. Not shown in Settings (owner's decision 3, 20 Dec 2026). A key left out keeps its default.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
struct PunchSettings {
    legacy: bool,
    address_book: bool,
    fresh_quic: bool,
    retry: bool,
    tcp_repair: bool,
    router_probe: bool,
    ipv6: bool,
}

impl Default for PunchSettings {
    fn default() -> Self {
        PunchSettings { legacy: false, address_book: true, fresh_quic: true, retry: true, tcp_repair: true, router_probe: true, ipv6: true }
    }
}

/// The helpers' `--punch-…` flags for `p`: only what differs from the agent's defaults, so a default
/// file adds nothing to their command lines.
fn punch_args(p: &PunchSettings) -> Vec<String> {
    let mut out = Vec::new();
    for (on, flag) in [
        (p.address_book, "--punch-address-book"),
        (p.fresh_quic, "--punch-fresh-quic"),
        (p.retry, "--punch-retry"),
        (p.tcp_repair, "--punch-tcp-repair"),
        (p.router_probe, "--punch-router-probe"),
        (p.ipv6, "--punch-ipv6"),
    ] {
        if !on {
            out.extend([flag.to_string(), "off".to_string()]);
        }
    }
    if p.legacy {
        out.push("--punch-legacy".into());
    }
    out
}

/// The helpers' log filter (`RUST_LOG`): quiet keeps warnings and the one INFO line per hole-punch
/// outcome (hole-punch plan, work item G, 20 Dec 2026), so it reaches the log ring and the export;
/// Detailed is unchanged.
fn helper_log_filter(verbose: bool) -> &'static str {
    if verbose {
        "openhydra_network=info,debug"
    } else {
        openhydra_agent::PUNCH_QUIET_LOG_FILTER
    }
}

/// Current settings schema version. Bump when a field's meaning/shape changes and add a migration arm.
const SCHEMA_VERSION: u32 = 2;
fn default_schema_version() -> u32 {
    1
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            bootstraps: Vec::new(),
            // #2: default off 8080 — that's llama.cpp's default, so a user running llama.cpp
            // locally would collide with the OpenHydra gateway. 16527 avoids the common engine
            // ports (llama.cpp 8080, vLLM/OpenAI 8000, LM Studio 1234, Ollama 11434, Exo 52415,
            // ComfyUI 8188). Still user-overridable in Settings.
            gateway_port: 16527,
            engine_autostart: true,
            authenticity_checks: false,
            audit_replay: false,
            tokenizer_downloads: true,
            private_tokenizer_downloads: false,
            public_network: true,
            min_authenticity: "off".into(),
            search_url: String::new(),
            verbose_logs: false,
            device_name: String::new(),
            peer_relay: false,
            lan_discovery: true,
            network_id: String::new(),
            network_key_file: String::new(),
            allow_peers_file: String::new(),
            allow_swarm_peers: false,
            listen_extra: Vec::new(),
            pcp_gateway: String::new(),
            connection_reversal: false,
            punch: PunchSettings::default(),
            openhydra_relays: true,
            reannounce_secs: DEFAULT_REANNOUNCE_SECS,
            engine_kind: "auto".into(),
            engine_endpoint: String::new(),
            shared_models: Vec::new(), // empty ⇒ share every detected model (the default)
            sharing_enabled: false,
            resume_on_launch: true,
            share_policy_initialized: false,
            sharing_confirmed: false,
            share_paused_until_ms: None,
            keep_awake: true,
            model_logos: true,
            weights_lookup: true,
            city_locations: true,
            discover_hf: true,
            discover_pf: true,
            discover_share: true,
            keep_created: true,
            max_price_per_mtok: String::new(),
            keep_running_on_close: true,
            auto_update_check: true,
            channels: ChannelSettings::default(),
            schema_version: SCHEMA_VERSION,
        }
    }
}

fn openhydra_dir() -> PathBuf {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".openhydra")
}

/// Keep the app's data folder private to this account: the folder 0700 and what's directly in it
/// without group/other bits (an executable stays executable for the owner). It holds chat history,
/// keys and ledgers, and was 0755 with `sessions.json` 0644, readable by every account on the
/// machine (audit 11 Nov, finding 8). The folder's own mode is what protects anything deeper;
/// deeper files (installed engines) aren't walked, to keep start-up cheap. Symlinks inside it are
/// skipped; the folder itself is followed if it is one.
#[cfg(unix)]
fn make_private(dir: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    fn tighten(p: &std::path::Path, follow: bool) {
        let meta = if follow { std::fs::metadata(p) } else { std::fs::symlink_metadata(p) };
        let Ok(meta) = meta else { return };
        if meta.file_type().is_symlink() {
            return;
        }
        let mode = meta.permissions().mode() & 0o7777;
        if mode & 0o077 != 0 {
            let _ = std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode & !0o077));
        }
    }
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    // The folder itself even when it's a symlink to the real one (a moved data folder): that folder
    // is what holds the files (review 11 Nov). Symlinks inside are left alone.
    tighten(dir, true);
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            tighten(&e.path(), false);
        }
    }
}

fn settings_path() -> PathBuf {
    openhydra_dir().join("desktop.json")
}

fn load_settings() -> Settings {
    load_settings_from(&settings_path()).0
}

/// The settings at `path`, and the sentence for the page when the file couldn't be read.
fn load_settings_from(path: &std::path::Path) -> (Settings, Option<String>) {
    let path = path.to_path_buf();
    let raw = match std::fs::read_to_string(&path) {
        Ok(r) => r,
        Err(_) => return (Settings::default(), None), // no file yet — fresh install
    };
    // Container `#[serde(default)]` fills any missing field, so adding fields across an update is
    // safe. A hard parse failure (e.g. a field's TYPE changed) must NOT silently wipe the user's
    // settings — preserve the original beside the file, then default, so nothing is lost.
    // A byte-order mark (an editor on Windows adds one) is not damage (Windows run 10 Dec, D6).
    let mut s: Settings = match serde_json::from_str(openhydra_agent::bom::strip(&raw)) {
        Ok(s) => s,
        Err(e) => {
            // Never the defaults, which reach out (public network, update checks): the most private
            // state, the file left as it is (and a copy beside it), and the page told.
            eprintln!("openhydra: {} failed to parse ({e}); kept as it is (and copied to .corrupt.bak); starting in the most private state", path.display());
            let _ = openhydra_agent::file_access::write_private(&path.with_extension("json.corrupt.bak"), raw.as_bytes());
            let why = format!(
                "Your settings file couldn't be read, so OpenHydra started in its most private state: no public network, no automatic update checks, nothing fetched. The file was left as it is (a copy is beside it as {}). Choose your settings again, or fix the file and restart OpenHydra.",
                path.with_extension("json.corrupt.bak").file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
            );
            return (settings_when_unreadable(), Some(why));
        }
    };
    let mut migrated = false;
    // C5 migration: the gateway port was never user-editable before v0.3.8, so a persisted 8080 (the
    // pre-16527 default that collided with llama.cpp) is stale — bump it. Fresh installs use 16527.
    if s.gateway_port == 8080 {
        s.gateway_port = 16527;
        migrated = true;
    }
    if s.schema_version < SCHEMA_VERSION {
        s.schema_version = SCHEMA_VERSION;
        migrated = true;
    }
    if migrated {
        let _ = store_settings_at(&path, &s);
    }
    (s, None)
}

/// The settings an unreadable settings file starts with: nothing that reaches out.
fn settings_when_unreadable() -> Settings {
    Settings {
        public_network: false,
        auto_update_check: false,
        tokenizer_downloads: false,
        private_tokenizer_downloads: false,
        model_logos: false,
        weights_lookup: false,
        city_locations: false,
        discover_hf: false,
        discover_pf: false,
        openhydra_relays: false,
        resume_on_launch: false,
        ..Settings::default()
    }
}

/// Why the settings file couldn't be read at start, for the page (`get_state.settings_unreadable`).
static SETTINGS_UNREADABLE: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

fn settings_unreadable() -> Option<String> {
    SETTINGS_UNREADABLE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn store_settings(s: &Settings) -> Result<(), String> {
    store_settings_at(&settings_path(), s)?;
    // Saved: the file reads again (only the person's own changes write it while it couldn't be read).
    *SETTINGS_UNREADABLE.lock().unwrap_or_else(|e| e.into_inner()) = None;
    Ok(())
}

fn store_settings_at(path: &std::path::Path, s: &Settings) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    // Atomic (temp + rename) like the sessions/policy files: a crash mid-write can never truncate
    // desktop.json — the reader always sees the previous or the new complete file, never a partial.
    let json = serde_json::to_string_pretty(s).map_err(|e| e.to_string())?;
    write_atomic(path, &json)
}

// ── #1: chat sessions persisted to disk (WebView localStorage isn't durable across restarts
// on any platform). The UI owns the JSON shape; we just read/write the blob to a file. ──
fn sessions_path() -> PathBuf {
    openhydra_dir().join("sessions.json")
}

/// Read the persisted sessions blob (raw JSON string the UI wrote), or "" if none yet.
#[tauri::command]
fn load_sessions() -> String {
    std::fs::read_to_string(sessions_path()).unwrap_or_default()
}

/// Persist the UI's sessions blob (verbatim JSON string). #1: written **atomically** (temp +
/// rename) so a crash mid-write can never truncate/corrupt the chat-history file — the reader
/// always sees either the previous complete file or the new complete one, never a partial write.
#[tauri::command]
fn save_sessions(data: String) -> Result<(), String> {
    let dir = openhydra_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    write_atomic(&sessions_path(), &data)
}

/// Write `data` to `path` atomically: to a sibling temp file, then rename over `path`. Rename is
/// atomic on the same filesystem, so `path` is never observed half-written.
fn write_atomic(path: &std::path::Path, data: &str) -> Result<(), String> {
    // This user's only from the first byte, whatever the umask (Linux confirm run 11 Dec: 0664 under
    // umask 002 until the next start tightened it): a temporary file made owner-only, then renamed.
    openhydra_agent::file_access::write_private(path, data.as_bytes()).map_err(|e| e.to_string())
}

// ── Share policy (~/.openhydra/share-policy.json) — the single source of truth for which models
// the provider shares. The agent hot-reloads this file (see `openhydra_agent::SharePolicy`); the
// desktop writes it on toggle so a change applies to the running provider with no restart. ──

fn share_policy_path() -> PathBuf {
    openhydra_dir().join("share-policy.json")
}

/// Ensure the share-policy file exists, migrating from the legacy `settings.shared_models` on first
/// run after upgrade: an empty list historically meant "share everything" (mode `all`); a non-empty
/// list becomes an explicit `list`. Existing behavior is preserved across the upgrade. Best-effort —
/// if the write fails, the agent falls back to share-all with a warning rather than sharing nothing.
/// Ensure a **valid** share-policy file exists before the provider reads it:
/// - absent on a **fresh install** (no `desktop.json` either) → share nothing: the user picks models
///   and gives consent in the Share dialog, so no model is announced without being asked;
/// - absent after an **upgrade** (`desktop.json` exists) → migrate from the legacy list;
/// - present-but-**corrupt** → self-heal: back the bad file up to `.corrupt.bak`, regenerate a safe
///   default (share-nothing — fail-closed, never over-shares), and raise `reset_flag` so the UI can
///   tell the user their selection was reset;
/// - present-and-valid → untouched.
///
/// Mirrors the corruption handling `load_settings` already does for `desktop.json`.
fn ensure_valid_share_policy(
    settings: &Settings,
    reset_flag: &std::sync::atomic::AtomicBool,
) -> PathBuf {
    let path = share_policy_path();
    // Start from "share nothing" on a fresh install (no desktop.json yet), whenever this install has
    // had its own policy before (a missing file then is a deletion, not an old-version upgrade), and
    // for an upgrade from a user who wasn't sharing: an empty legacy list meant "everything", which
    // they never chose (ADVERSARIAL item 3). A user who was sharing keeps what they shared.
    let start_empty = policy_starts_empty(settings_path().exists(), settings);
    let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
    ensure_valid_share_policy_at(&path, &settings.shared_models, start_empty, reset_flag);
    path
}

/// Whether a missing share-policy file starts as share-nothing (rather than migrating the legacy
/// list): a fresh install, an install that has had its own policy before, or an upgrade from a user
/// who wasn't sharing.
fn policy_starts_empty(settings_file_exists: bool, settings: &Settings) -> bool {
    !settings_file_exists
        || settings.share_policy_initialized
        || (!settings.sharing_enabled && !settings.sharing_confirmed)
}

/// Path-parametrized core of [`ensure_valid_share_policy`] (testable without `~/.openhydra`): sets
/// `reset_flag` true iff a corrupt file was healed.
fn ensure_valid_share_policy_at(
    path: &std::path::Path,
    legacy: &[String],
    fresh_install: bool,
    reset_flag: &std::sync::atomic::AtomicBool,
) {
    if !path.exists() {
        if fresh_install {
            if let Err(e) = openhydra_agent::SharePolicy::share_nothing().write_atomic(path) {
                eprintln!("openhydra: could not write initial share policy to {}: {e}", path.display());
            }
        } else {
            migrate_share_policy_if_absent(path, legacy);
        }
        return;
    }
    match openhydra_agent::SharePolicy::load(path) {
        Ok(_) => {} // valid → untouched
        // Genuinely CORRUPT (JSON parse error) → self-heal + notify, but only flag the reset if the
        // heal actually landed (a failed write must not toast-storm on every poll).
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            if heal_corrupt_share_policy(path).is_ok() {
                reset_flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        // A *transient* IO error (permissions, a file briefly locked by AV/backup/indexer, or a
        // just-deleted file racing `exists()`): the file may be a perfectly valid policy we simply
        // can't read this instant. Do NOT overwrite it or raise the reset flag — leave it, and let
        // the agent's `from_file` / `read_share_policy` fail closed in memory. (Closes review F1/F2/F4.)
        Err(e) => eprintln!(
            "openhydra: share-policy file {} temporarily unreadable ({e}) — leaving it untouched",
            path.display()
        ),
    }
}

/// Back a corrupt policy file up to `.corrupt.bak` (best-effort, for debugging) and overwrite it with
/// a safe **share-nothing** default. A sharing control never widens on corruption.
/// Back a **corrupt** policy file up to `.corrupt.bak` and overwrite it with a safe share-nothing
/// default. Returns `Err` if the safe write fails (so the caller can avoid falsely flagging a reset).
fn heal_corrupt_share_policy(path: &std::path::Path) -> Result<(), String> {
    if let Ok(raw) = std::fs::read_to_string(path) {
        let _ = openhydra_agent::file_access::write_private(&path.with_extension("json.corrupt.bak"), raw.as_bytes());
    }
    openhydra_agent::SharePolicy::share_nothing()
        .write_atomic(path)
        .map_err(|e| e.to_string())?;
    eprintln!(
        "openhydra: share-policy file {} was corrupt → backed up to .corrupt.bak and reset to share-nothing",
        path.display()
    );
    Ok(())
}

/// An inherited "share everything" from an older build, for a user who isn't sharing and never chose
/// it here: v0.3.20 wrote mode `all` (with consent) as soon as its Share view was opened, so starting
/// to share — or adding one model — would have published every model to everyone (ADVERSARIAL item
/// 3). Reset to share-nothing; the user then picks models and reach in the Share dialog. Returns
/// whether it reset. Run once at startup, before anything reads the policy.
fn drop_inherited_share_all(path: &std::path::Path) -> bool {
    match openhydra_agent::SharePolicy::load(path) {
        Ok(p) if p.mode == openhydra_agent::share_policy::ShareMode::All => {
            match reset_policy(&p).write_atomic(path) {
                Ok(()) => {
                    eprintln!("openhydra: reset an inherited share-everything policy (never chosen in this version, not sharing) to share-nothing");
                    true
                }
                Err(e) => {
                    eprintln!("openhydra: could not reset the inherited share policy at {}: {e}", path.display());
                    false
                }
            }
        }
        _ => false,
    }
}

/// Write a policy file at `path` migrated from a legacy `--share-models` list, but only if the file
/// doesn't already exist (so an existing policy — the source of truth — is never clobbered). Empty
/// list → `all`; non-empty → `list`. Best-effort: a write error logs and leaves the file absent,
/// which the agent handles by sharing-all with a warning.
fn migrate_share_policy_if_absent(path: &std::path::Path, legacy: &[String]) {
    if path.exists() {
        return;
    }
    let policy = openhydra_agent::SharePolicy::from_legacy_list(legacy.to_vec());
    if let Err(e) = policy.write_atomic(path) {
        eprintln!("openhydra: could not write initial share policy to {}: {e}", path.display());
    }
}

/// Keep the legacy `settings.shared_models` mirror in sync with the policy (one-release
/// belt-and-suspenders: if the user downgrades, the old desktop still reads this and passes
/// `--share-models`). `all` ⇒ empty list (legacy "share everything"); `list` ⇒ the explicit models.
///
/// KNOWN LIMITATION (M3): the legacy 2-state encoding cannot express "share nothing" — both `all`
/// and `list []` map to the empty list, which an old build reads as "share everything". In-version
/// this is harmless (the policy FILE is authoritative and self-heals); the only exposure is a
/// *downgrade* to a pre-share-policy build while in the share-nothing state, which is documented, not
/// engineered around (the old format simply can't represent it).
fn mirror_policy_into_settings(policy: &openhydra_agent::SharePolicy) -> Vec<String> {
    match policy.mode {
        openhydra_agent::ShareMode::All => Vec::new(),
        openhydra_agent::ShareMode::List => policy.models.iter().cloned().collect(),
    }
}

// ── #7/#10: lifetime served/consumed model stats + daily buckets, persisted to disk. The
// agent's per-model counters reset to zero on every process restart, so the durable
// lifetime totals + time-series live here (the desktop accumulates poll-to-poll deltas and
// owns the JSON shape); this file just reads/writes the blob. ──
fn stats_path() -> PathBuf {
    openhydra_dir().join("stats.json")
}

/// Read the persisted model-stats blob (raw JSON string the UI wrote), or "" if none yet.
#[tauri::command]
fn load_stats() -> String {
    std::fs::read_to_string(stats_path()).unwrap_or_default()
}

/// Persist the UI's model-stats blob (verbatim JSON string).
#[tauri::command]
fn save_stats(data: String) -> Result<(), String> {
    let dir = openhydra_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    write_atomic(&stats_path(), &data) // #1: atomic — never leave the durable stats file half-written
}

// ── #9: OS device name, used as the default until the user edits it. ──
fn hostname_cmd() -> Option<String> {
    crate::proc::command("hostname")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().trim_end_matches(".local").to_string())
        .filter(|s| !s.is_empty())
}

/// The system's device name (friendly name on macOS/Windows), for the Settings default.
// Off the main thread (live test 7 Dec, finding A): it can wait on files, a lock or a program.
#[tauri::command(async)]
fn device_hostname() -> String {
    #[cfg(windows)]
    let name = std::env::var("COMPUTERNAME").ok();
    #[cfg(target_os = "macos")]
    let name = crate::proc::command("scutil")
        .args(["--get", "ComputerName"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string());
    #[cfg(all(unix, not(target_os = "macos")))]
    let name = hostname_cmd();
    name.filter(|s: &String| !s.is_empty())
        .or_else(hostname_cmd)
        .unwrap_or_else(|| "This device".into())
}

/// The app's version: the one the bundle, the updater and the release use (`tauri.conf.json`'s, which
/// Tauri builds into the package info; the updater compares against exactly this). Every place the
/// app says or compares "which version am I" (the page's `boot.version`: Settings, the status bar,
/// the "update didn't install" check; the log export) reads it, never this crate's Cargo version,
/// which a release could leave behind (confirmation run 11 Dec, Windows: a successful update would
/// have been reported as not installed).
fn bundle_version(info: &tauri::PackageInfo) -> String {
    info.version.to_string()
}

#[tauri::command]
fn app_version(app: tauri::AppHandle) -> String {
    bundle_version(app.package_info())
}

// ── Open at sign-in (Settings › General) ──

/// This app's sign-in entry name and its display name.
fn login_entry(app: &tauri::AppHandle) -> (String, String) {
    let cfg = app.config();
    (login_item::entry_name(&cfg.identifier, cfg!(dev)), cfg.product_name.clone().unwrap_or_else(|| "OpenHydra".into()))
}

/// Whether this app opens at sign-in, read back from the system.
#[tauri::command]
async fn login_item_status(app: tauri::AppHandle) -> login_item::LoginItem {
    let (name, app_name) = login_entry(&app);
    tauri::async_runtime::spawn_blocking(move || login_item::status(&name, &app_name)).await.unwrap_or_else(|_| login_item::LoginItem {
        note: Some("This app couldn't read its sign-in setting.".into()),
        ..Default::default()
    })
}

/// Add this copy of the app to the things that open at sign-in (hidden), or take it off; then the
/// state read back from the system.
#[tauri::command]
async fn set_login_item(app: tauri::AppHandle, enabled: bool) -> Result<login_item::LoginItem, String> {
    let (name, app_name) = login_entry(&app);
    tauri::async_runtime::spawn_blocking(move || login_item::set(&name, &app_name, enabled))
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r)
        .map_err(|e| {
            if enabled {
                format!("Couldn't add OpenHydra to the apps that open when you sign in: {e}")
            } else {
                format!("Couldn't remove OpenHydra from the apps that open when you sign in: {e}")
            }
        })
}

// ── Model details: what this computer's engine says about a model ──

/// Answers kept per (engine, model): a read for 10 minutes, anything else for 20 seconds.
struct FactsCache(HashMap<(String, String), (std::time::Instant, openhydra_agent::model_facts::ModelFacts)>);

impl FactsCache {
    const MAX: usize = 256;
    fn ttl(f: &openhydra_agent::model_facts::ModelFacts) -> std::time::Duration {
        if f.state == openhydra_agent::model_facts::ReadState::Read {
            std::time::Duration::from_secs(600)
        } else {
            std::time::Duration::from_secs(20)
        }
    }
    fn get(&self, engine: &str, model: &str, now: std::time::Instant) -> Option<openhydra_agent::model_facts::ModelFacts> {
        let (at, f) = self.0.get(&(engine.to_string(), model.to_string()))?;
        (now.saturating_duration_since(*at) < Self::ttl(f)).then(|| openhydra_agent::model_facts::ModelFacts { cached: true, ..f.clone() })
    }
    fn put(&mut self, f: &openhydra_agent::model_facts::ModelFacts, now: std::time::Instant) {
        if self.0.len() >= Self::MAX {
            self.0.retain(|_, (at, old)| now.saturating_duration_since(*at) < Self::ttl(old));
            if self.0.len() >= Self::MAX {
                self.0.clear();
            }
        }
        self.0.insert((f.engine.clone(), f.model.clone()), (now, f.clone()));
    }
}

static MODEL_FACTS: std::sync::LazyLock<Mutex<FactsCache>> = std::sync::LazyLock::new(|| Mutex::new(FactsCache(HashMap::new())));

/// What the engine on this computer says about `model` (its own name for it), each fact with where
/// it came from. `engine` is a label from `detect_engines_now`, or "" for a model only other
/// computers run. Only the engine's standard local address is asked; nothing leaves this computer.
#[tauri::command]
async fn model_facts(engine: String, model: String) -> openhydra_agent::model_facts::ModelFacts {
    let clean = |s: &str, max: usize| s.chars().filter(|c| !c.is_control()).take(max).collect::<String>();
    let (engine, model) = (clean(engine.trim(), 32), clean(model.trim(), 512));
    let now = std::time::Instant::now();
    if let Some(f) = MODEL_FACTS.lock().ok().and_then(|c| c.get(&engine, &model, now)) {
        return f;
    }
    let (e, m) = (engine.clone(), model.clone());
    let f = tauri::async_runtime::spawn_blocking(move || openhydra_agent::model_facts::read_local(&e, &m))
        .await
        .unwrap_or_else(|_| openhydra_agent::model_facts::read(&NoEngine, &engine, "", &model));
    if let Ok(mut c) = MODEL_FACTS.lock() {
        c.put(&f, std::time::Instant::now());
    }
    f
}

/// Asked nothing: a read that couldn't run reports the name's facts only.
struct NoEngine;
impl openhydra_agent::HttpClient for NoEngine {
    fn get(&self, _: &str) -> Result<String, openhydra_agent::AdapterError> {
        Err(openhydra_agent::AdapterError::Http("not asked".into()))
    }
    fn post_json(&self, _: &str, _: &str) -> Result<String, openhydra_agent::AdapterError> {
        Err(openhydra_agent::AdapterError::Http("not asked".into()))
    }
    fn post_stream(&self, _: &str, _: &str) -> Result<Box<dyn Iterator<Item = Result<String, openhydra_agent::AdapterError>>>, openhydra_agent::AdapterError> {
        Err(openhydra_agent::AdapterError::Http("not asked".into()))
    }
}

// ── "Weights match the published file" (docs/plans-2026-12-09/weights-match-contract.md) ──
// Display only: nothing here feeds trust, routing, credits, cards or adverts.

/// The app, for the `weights-check-changed` event (set once at setup).
static WEIGHTS_APP: std::sync::OnceLock<tauri::AppHandle> = std::sync::OnceLock::new();

/// The app's checker: answers in `~/.openhydra/weights-published.json`, file reads shared with the
/// sharing process through `~/.openhydra/weights-hashes.json`, lookups over the agent's https
/// transport (its two hosts only), each on a thread of its own.
static WEIGHTS_CHECKER: std::sync::LazyLock<Arc<openhydra_agent::weights_check::Checker>> = std::sync::LazyLock::new(|| {
    use openhydra_agent::weights_check::{https_transport, Checker, PublishedCache};
    let dir = openhydra_dir();
    Checker::new(
        PublishedCache::new(dir.join("weights-published.json")),
        openhydra_agent::weights::Hasher::new(openhydra_agent::weights::HashCache::new(dir.join("weights-hashes.json"))),
        Arc::new(https_transport),
        Box::new(|job| {
            let _ = std::thread::Builder::new().name("weights-lookup".into()).spawn(job);
        }),
        Box::new(|engine, model| {
            if let Some(app) = WEIGHTS_APP.get() {
                let _ = app.emit("weights-check-changed", serde_json::json!({ "engine": engine, "model": model }));
            }
        }),
    )
});

/// Something found for each `(engine, model)`, with when it was found.
type FoundFor<T> = Mutex<HashMap<(String, String), (std::time::Instant, T)>>;

/// Where each model's files are, remembered for a few seconds (the page asks again about once a
/// second while a file is read).
static WEIGHTS_LOCATED: std::sync::LazyLock<FoundFor<openhydra_agent::weights_check::Located>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

fn weights_located(engine: &str, model: &str, fresh: bool) -> openhydra_agent::weights_check::Located {
    const KEEP: std::time::Duration = std::time::Duration::from_secs(10);
    let key = (engine.to_string(), model.to_string());
    if !fresh {
        if let Some((at, l)) = WEIGHTS_LOCATED.lock().ok().and_then(|m| m.get(&key).cloned()) {
            if at.elapsed() < KEEP {
                return l;
            }
        }
    }
    let l = openhydra_agent::weights_check::locate_local(engine, model);
    if let Ok(mut m) = WEIGHTS_LOCATED.lock() {
        if m.len() >= 512 {
            m.retain(|_, (at, _)| at.elapsed() < KEEP);
        }
        m.insert(key.clone(), (std::time::Instant::now(), l.clone()));
    }
    remember_link(&key.0, &key.1, &l);
    l
}

// ── Logos from a local model's own link (owner, 9 Dec) ──

/// When the engines were last asked, and what they had then: model name → engine label.
type LocalModels = Mutex<(Option<std::time::Instant>, HashMap<String, String>)>;

/// The models this computer's engines have: name → engine label, from the last detection.
static LOCAL_MODELS: std::sync::LazyLock<LocalModels> =
    std::sync::LazyLock::new(|| Mutex::new((None, HashMap::new())));

/// The Hugging Face organisation each local model was found to come from (`None`: no link, or an
/// Ollama library model), by `(engine, model)`, with when it was found.
static LOCAL_LINKS: std::sync::LazyLock<FoundFor<Option<String>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

/// How long a located link is used before it is looked for again.
const LINK_KEEP: std::time::Duration = std::time::Duration::from_secs(30 * 60);
/// How long a detection of this computer's models is used by the logos.
const LOCAL_MODELS_KEEP: std::time::Duration = std::time::Duration::from_secs(60);
/// The most models located for logos in one call (one local engine request each).
const LINKS_PER_CALL: usize = 32;

fn remember_link(engine: &str, model: &str, l: &openhydra_agent::weights_check::Located) {
    if let Ok(mut m) = LOCAL_LINKS.lock() {
        if m.len() >= 1024 {
            m.retain(|_, (at, _)| at.elapsed() < LINK_KEEP);
        }
        m.insert((engine.to_string(), model.to_string()), (std::time::Instant::now(), l.link_org()));
    }
}

/// The models this computer's engines report as decision models only (as the last detection read
/// them; one whose description wasn't read keeps what was known of it). Never named in a question
/// about sharing: they can't be shared (18 Dec 2026, L14 defect 3).
static DECISION_MODELS: Mutex<std::collections::BTreeSet<String>> = Mutex::new(std::collections::BTreeSet::new());

/// Note a detection's decision reports (`Some(true)`: decision only; `None`: not read).
fn remember_decision_models(models: &[(String, Option<bool>)]) {
    let mut d = DECISION_MODELS.lock().unwrap_or_else(|e| e.into_inner());
    let was = std::mem::take(&mut *d);
    *d = models.iter().filter(|(m, only)| *only == Some(true) || (only.is_none() && was.contains(m))).map(|(m, _)| m.clone()).collect();
}

/// `p` knowing which models the engines report as decision models: none of them is shared.
fn with_decision_models(mut p: openhydra_agent::SharePolicy) -> openhydra_agent::SharePolicy {
    p.decision_only.extend(DECISION_MODELS.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned());
    p
}

/// What `next` would announce to everyone that `before` (the file as it is, a hold included) doesn't,
/// model by model: each compared with its real reach under `before` (its mode, default reach and that
/// consent, held-back and renamed versions), not with the names `before` happens to list (18 Dec 2026,
/// L14 defect 3: switching one model off under "Share everything" asked about all the others). A
/// guard, so it errs on asking: a name nobody detected (`here`) that `before` doesn't name itself is
/// asked about; a file that couldn't be read reads as sharing nothing, so everything is asked about.
/// Decision models are never named.
fn widened_exposure(next: &openhydra_agent::SharePolicy, before: &openhydra_agent::SharePolicy, here: &std::collections::BTreeSet<String>) -> GlobalExposure {
    let (next, before) = (with_decision_models(next.clone()), with_decision_models(before.clone()));
    let (n, b) = (global_exposure(&next), global_exposure(&before));
    GlobalExposure {
        all: n.all && !b.all,
        models: n.models.into_iter().filter(|m| !(before.announce_globally(m) && (b.models.contains(m) || here.contains(m)))).collect(),
    }
}

fn remember_local_models(engines: &[(String, Vec<String>)]) {
    if let Ok(mut m) = LOCAL_MODELS.lock() {
        m.1 = engines.iter().flat_map(|(e, ms)| ms.iter().map(move |n| (n.clone(), e.clone()))).collect();
        m.0 = Some(std::time::Instant::now());
    }
}

/// The app's chat for a conversation the page keeps on this computer (18 Dec 2026: begun by
/// Discover's Chat, or its last answer came from here): only this computer may answer
/// (`openhydra.here`), and the model is asked for by the name the sharing process serves it under
/// (`public_ids` of its share view `view`: LM Studio's renamed models keep their old one). A name
/// this computer also has says nothing about where the person asks: only the page's mark counts.
fn hold_chat_here(body: &mut serde_json::Value, view: Option<&serde_json::Value>) {
    let asked = body["model"].as_str().unwrap_or_default().to_string();
    if let Some(name) = view.and_then(|v| v["public_ids"][asked.as_str()].as_str()) {
        body["model"] = serde_json::json!(name);
    }
    if !body["openhydra"].is_object() {
        body["openhydra"] = serde_json::json!({});
    }
    body["openhydra"]["here"] = serde_json::json!(true);
}

/// This computer's models (name → engine), detected again when the last detection is over a minute
/// old. Only the engines on this computer are asked.
fn local_models() -> HashMap<String, String> {
    note_slow_probe();
    let fresh = LOCAL_MODELS.lock().ok().and_then(|m| m.0.map(|at| at.elapsed() < LOCAL_MODELS_KEEP)).unwrap_or(false);
    if !fresh {
        let engines: Vec<(String, Vec<String>)> =
            openhydra_agent::detect::detect_engines().into_iter().map(|e| (e.label.to_string(), e.models.into_iter().map(|m| m.engine_ref).collect())).collect();
        remember_local_models(&engines);
    }
    LOCAL_MODELS.lock().map(|m| m.1.clone()).unwrap_or_default()
}

/// The link organisation of the local model `model` on `engine`: as already located, else located
/// now (asking that engine on this computer) while `budget` lasts. `None` when not known.
fn local_link(engine: &str, model: &str, budget: &mut usize) -> Option<String> {
    let key = (engine.to_string(), model.to_string());
    if let Some((at, org)) = LOCAL_LINKS.lock().ok().and_then(|m| m.get(&key).cloned()) {
        if at.elapsed() < LINK_KEEP {
            return org;
        }
    }
    if *budget == 0 {
        return None;
    }
    *budget -= 1;
    let l = openhydra_agent::weights_check::locate_local(engine, model);
    remember_link(engine, model, &l);
    l.link_org()
}

/// One model the page asks a logo for (`model_logos` v2, link design §9). A plain name (the first
/// version's ask) is `source: None, origin: None`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum LogoAskIn {
    Name(String),
    Ask {
        name: String,
        #[serde(default)]
        source: Option<String>,
        /// `here` (this computer's model), `card` or `network`.
        #[serde(default)]
        origin: Option<String>,
    },
}

impl LogoAskIn {
    /// The answer's key: the name for a plain ask, `name + "\u{0}" + source` for one with a source.
    fn key(&self) -> String {
        match self {
            LogoAskIn::Name(n) => n.clone(),
            LogoAskIn::Ask { name, source: Some(s), .. } => format!("{name}\u{0}{s}"),
            LogoAskIn::Ask { name, .. } => name.clone(),
        }
    }
    fn name(&self) -> &str {
        match self {
            LogoAskIn::Name(n) | LogoAskIn::Ask { name: n, .. } => n,
        }
    }
}

/// What this computer knows about its own models, for the logo choice.
struct OwnKnowledge<'a> {
    /// Name → engine, of the models this computer's engines have.
    local: &'a HashMap<String, String>,
    /// The organisation of a local model's own link (`(engine, model)`).
    link_org: &'a mut dyn FnMut(&str, &str) -> Option<String>,
    /// The link this computer itself states for a local model (typed by the sharer, or found, never a
    /// guess), to check a `source` an `origin: "here"` ask passes.
    own_link: &'a mut dyn FnMut(&str) -> Option<String>,
    /// What the gateway's pick says for a name (for `network`/`card` asks without a source).
    picked: &'a dyn Fn(&str) -> Option<openhydra_agent::model_logos::Stated>,
}

/// Which organisation's logo each ask shows: `(key, choice)`. A plain name behaves as the first
/// version: its own link when this computer has the model, else the family. A `source` passed with
/// `origin: "here"` counts as this computer's own only when it is the link this computer states for
/// the model; otherwise it is treated like a link from another computer (its rules apply).
fn logo_plan(asks: &[LogoAskIn], own: &mut OwnKnowledge<'_>) -> Vec<(String, openhydra_agent::model_logos::Choice)> {
    use openhydra_agent::model_logos::{choose, Stated};
    let mut out = Vec::new();
    for ask in asks {
        let name = ask.name();
        let own_org = |own: &mut OwnKnowledge<'_>| own.local.get(name).cloned().and_then(|engine| (own.link_org)(&engine, name));
        let choice = match ask {
            LogoAskIn::Name(_) => choose(name, own_org(own).as_deref(), None),
            LogoAskIn::Ask { source: None, origin, .. } => match origin.as_deref() {
                // Another computer's model: what the gateway picked for the name, under the rules.
                Some("card") | Some("network") => choose(name, None, (own.picked)(name).as_ref()),
                _ => choose(name, own_org(own).as_deref(), None),
            },
            LogoAskIn::Ask { source: Some(src), origin, .. } => {
                let stated = openhydra_agent::source_link::parse(src).map(Stated::Link);
                let ours = origin.as_deref() == Some("here") && own.local.contains_key(name) && (own.own_link)(name).as_deref() == Some(src.as_str());
                if ours {
                    // This computer's own link: its organisation (an Ollama library link has none:
                    // the family).
                    let org = match &stated {
                        Some(Stated::Link(l)) if l.kind != openhydra_agent::source_link::SourceKind::Ollama => l.org().map(str::to_string),
                        _ => None,
                    };
                    choose(name, org.as_deref(), None)
                } else {
                    choose(name, None, stated.as_ref())
                }
            }
        };
        if let Some(c) = choice {
            out.push((ask.key(), c));
        }
    }
    out
}

/// Whether `model` may be looked up by itself: the setting is on, the public network is on, sharing
/// runs (its name is broadcast), and it is shared with everyone.
fn weights_automatic(s: &Settings, sharing: bool, policy: Option<&openhydra_agent::SharePolicy>, model: &str) -> bool {
    s.weights_lookup && s.public_network && sharing && policy.is_some_and(|p| p.announce_globally(model))
}

fn weights_context(app: &tauri::AppHandle, model: &str) -> openhydra_agent::weights_check::Context {
    let state = app.state::<AppState>();
    let settings = state.settings.lock().map(|s| s.clone()).unwrap_or_default();
    let sharing = state.provider.lock().map(|r| r.status.running).unwrap_or(false);
    let policy = openhydra_agent::SharePolicy::load(&share_policy_path()).ok();
    openhydra_agent::weights_check::Context {
        public_network: settings.public_network,
        automatic: weights_automatic(&settings, sharing, policy.as_ref(), model),
        now_ms: now_unix_ms(),
    }
}

fn weights_args(engine: &str, model: &str) -> (String, String) {
    let clean = |s: &str, max: usize| s.chars().filter(|c| !c.is_control()).take(max).collect::<String>();
    (clean(engine.trim(), 32), clean(model.trim(), 512))
}

/// A view for when the work couldn't run at all.
fn weights_unreadable(engine: &str, model: &str, ctx: openhydra_agent::weights_check::Context) -> openhydra_agent::weights_check::View {
    use openhydra_agent::weights_check::{Located, Trigger, WhyNot};
    WEIGHTS_CHECKER.view(engine, model, &Located::why(WhyNot::Unreadable), ctx, Trigger::CacheOnly)
}

/// "Weights match the published file" for one model on this computer (`engine` as
/// `detect_engines_now` labels it). Never asks an outside service itself; may start a due automatic
/// lookup (a model shared with everyone, see [`weights_automatic`]) or a local read of the file.
#[tauri::command]
async fn weights_check(app: tauri::AppHandle, engine: String, model: String) -> openhydra_agent::weights_check::View {
    let (engine, model) = weights_args(&engine, &model);
    let ctx = weights_context(&app, &model);
    let (e, m) = (engine.clone(), model.clone());
    tauri::async_runtime::spawn_blocking(move || {
        let loc = if ctx.public_network { weights_located(&e, &m, false) } else { openhydra_agent::weights_check::Located::default() };
        WEIGHTS_CHECKER.view(&e, &m, &loc, ctx, openhydra_agent::weights_check::Trigger::Look)
    })
    .await
    .unwrap_or_else(|_| weights_unreadable(&engine, &model, ctx))
}

/// The "Check now" button: look the model up now and read its file if needed (any model on this
/// computer; the click is the consent). Nothing in a private deployment.
#[tauri::command]
async fn weights_check_now(app: tauri::AppHandle, engine: String, model: String) -> openhydra_agent::weights_check::View {
    let (engine, model) = weights_args(&engine, &model);
    let ctx = weights_context(&app, &model);
    let (e, m) = (engine.clone(), model.clone());
    tauri::async_runtime::spawn_blocking(move || {
        let loc = if ctx.public_network { weights_located(&e, &m, true) } else { openhydra_agent::weights_check::Located::default() };
        WEIGHTS_CHECKER.check_now(&e, &m, &loc, ctx)
    })
    .await
    .unwrap_or_else(|_| weights_unreadable(&engine, &model, ctx))
}

/// The label of each `[engine, model]` (at most 256), in order, from what is already known: nothing
/// is looked up or read.
#[tauri::command]
async fn weights_checks(app: tauri::AppHandle, models: Vec<(String, String)>) -> Vec<openhydra_agent::weights_check::View> {
    let models: Vec<(String, String)> = models.into_iter().take(256).map(|(e, m)| weights_args(&e, &m)).collect();
    let ctxs: Vec<_> = models.iter().map(|(_, m)| weights_context(&app, m)).collect();
    tauri::async_runtime::spawn_blocking(move || {
        models
            .iter()
            .zip(ctxs)
            .map(|((e, m), ctx)| {
                let loc = if ctx.public_network { weights_located(e, m, false) } else { openhydra_agent::weights_check::Located::default() };
                WEIGHTS_CHECKER.view(e, m, &loc, ctx, openhydra_agent::weights_check::Trigger::CacheOnly)
            })
            .collect()
    })
    .await
    .unwrap_or_default()
}

// ── Pirate Face (contract docs/plans-2026-12-11/pirateface-contract.md) ──
// Only on a click on a control that names Pirate Face; never in a private deployment; display only.

/// The app, for the `pirateface-changed` event (the weights check's handle, set once at setup).
static PIRATEFACE: std::sync::LazyLock<Arc<openhydra_agent::pirateface::PirateFace>> = std::sync::LazyLock::new(|| {
    openhydra_agent::pirateface::PirateFace::new(
        Arc::new(openhydra_agent::pirateface::https_transport),
        // The published-file check's reader: a file is read once for both.
        Arc::clone(WEIGHTS_CHECKER.hasher()),
        Box::new(|job| {
            let _ = std::thread::Builder::new().name("pirateface".into()).spawn(job);
        }),
        Box::new(|engine, model| {
            if let Some(app) = WEIGHTS_APP.get() {
                let _ = app.emit("pirateface-changed", serde_json::json!({ "engine": engine, "model": model }));
            }
        }),
    )
    // Read again immediately before every request to pirateface.co (review finding 3): switched to
    // a private deployment during a read or a lookup, nothing more is sent.
    .with_public_check(Box::new(pirateface_public_now))
});

/// Whether the public network is on, as the settings say now (no app yet: no).
fn pirateface_public_now() -> bool {
    WEIGHTS_APP.get().is_some_and(|app| app.state::<AppState>().settings.lock().map(|s| s.public_network).unwrap_or(false))
}

/// Where `model`'s files are (asking the engine on this computer only), the Hugging Face repository
/// its source names (the typed one first), and whether the public network is on.
fn pirateface_inputs(app: &tauri::AppHandle, engine: &str, model: &str, fresh: bool) -> (openhydra_agent::weights_check::Located, Option<openhydra_agent::pirateface::SourceRepo>, bool) {
    let public = app.state::<AppState>().settings.lock().map(|s| s.public_network).unwrap_or(false);
    if !public {
        return (openhydra_agent::weights_check::Located::default(), None, false);
    }
    let loc = weights_located(engine, model, fresh);
    let policy = current_policy();
    let source = openhydra_agent::pirateface::source_repo(policy.source_of(model), &loc);
    (loc, source, true)
}

/// What is known of Pirate Face for one model on this computer. Never asks Pirate Face.
#[tauri::command]
async fn pirateface_status(app: tauri::AppHandle, engine: String, model: String) -> openhydra_agent::pirateface::Status {
    let (engine, model) = weights_args(&engine, &model);
    let (e, m) = (engine.clone(), model.clone());
    tauri::async_runtime::spawn_blocking(move || {
        let (loc, source, public) = pirateface_inputs(&app, &e, &m, false);
        PIRATEFACE.status(&e, &m, &loc, source.as_ref(), public)
    })
    .await
    .unwrap_or_else(|_| PIRATEFACE.status(&engine, &model, &openhydra_agent::weights_check::Located::default(), None, true))
}

/// "Look it up on Pirate Face" (a click): the model's known file fingerprints to pirateface.co, then
/// the seeders of at most three of the repositories listed. Nothing in a private deployment.
#[tauri::command]
async fn pirateface_lookup(app: tauri::AppHandle, engine: String, model: String) -> openhydra_agent::pirateface::LookupView {
    let (engine, model) = weights_args(&engine, &model);
    let (e, m) = (engine.clone(), model.clone());
    tauri::async_runtime::spawn_blocking(move || {
        let (loc, source, public) = pirateface_inputs(&app, &e, &m, true);
        PIRATEFACE.lookup_now(&e, &m, &loc, source.as_ref(), public)
    })
    .await
    .unwrap_or_else(|_| PIRATEFACE.status(&engine, &model, &openhydra_agent::weights_check::Located::default(), None, true).lookup)
}

/// "Check with Pirate Face" (a click): read this computer's copy when not read yet, then ask
/// pirateface.co with those fingerprints only. Answers at once; `pirateface-changed` follows.
#[tauri::command]
async fn pirateface_check(app: tauri::AppHandle, engine: String, model: String) -> openhydra_agent::pirateface::CheckView {
    let (engine, model) = weights_args(&engine, &model);
    let (e, m) = (engine.clone(), model.clone());
    tauri::async_runtime::spawn_blocking(move || {
        let (loc, source, public) = pirateface_inputs(&app, &e, &m, true);
        PIRATEFACE.check_now(&e, &m, &loc, source.as_ref(), public)
    })
    .await
    .unwrap_or_else(|_| PIRATEFACE.status(&engine, &model, &openhydra_agent::weights_check::Located::default(), None, true).check)
}

// ── Create keeps what you make (docs/plans-2026-12-18/discover-create-settings-BRIEF.md, part 2) ──
// The pictures, sounds and clips made in Create, kept on this computer only, in the app's own data
// folder (`created/` beside `desktop.json`, so a test profile has its own). Nothing here is sent
// anywhere. The page names a result by the id the backend made, never by a path.

static CREATED: std::sync::LazyLock<openhydra_agent::created::Store> = std::sync::LazyLock::new(|| openhydra_agent::created::Store::new(created_dir()));

fn created_dir() -> PathBuf {
    openhydra_dir().join("created")
}

/// Keep a result just made in Create (`{ kind, dataUrl, prompt, model }`), when "Keep what I make in
/// Create" is on. The bytes must be of the type the URL says, of a kind Create shows.
#[tauri::command(async)]
fn created_save(app: tauri::AppHandle, kind: String, data_url: String, prompt: String, model: String) -> Result<openhydra_agent::created::Item, String> {
    if !app.state::<AppState>().settings.lock().map(|s| s.keep_created).unwrap_or(false) {
        return Err(CREATED_OFF.into());
    }
    CREATED.save(&kind, &data_url, &prompt, &model, unix_ms())
}

const CREATED_OFF: &str = "Keeping what you make is off in Settings › Privacy and data, so this one wasn't kept.";

/// What is kept, newest first, with the bytes they take and the folder they are in.
#[tauri::command(async)]
fn created_list() -> openhydra_agent::created::Listing {
    CREATED.list()
}

/// One kept result's bytes, as they are (an `ArrayBuffer` in the page, made into a `blob:` URL with
/// the item's `mime`): a large clip isn't made four thirds larger as text, nor parsed as JSON.
#[tauri::command(async)]
fn created_read(id: String) -> Result<tauri::ipc::Response, String> {
    CREATED.read(&id).map(|(bytes, _)| tauri::ipc::Response::new(bytes))
}

/// Delete one kept result. Whether it was kept.
#[tauri::command(async)]
fn created_delete(id: String) -> Result<bool, String> {
    CREATED.delete(&id)
}

/// Delete every kept result. How many there were.
#[tauri::command(async)]
fn created_clear() -> Result<usize, String> {
    CREATED.clear()
}

/// Open the folder of kept results in the file manager (made first when it isn't there yet). Only
/// this folder: the page names nothing.
// Off the main thread: an opener may wait for the program it starts.
#[tauri::command(async)]
fn created_open_folder() -> Result<(), String> {
    CREATED.make_folder().map_err(|e| format!("The folder couldn't be made: {e}."))?;
    let dir = CREATED.folder();
    #[cfg(target_os = "macos")]
    let r = crate::proc::command("open").arg(dir).status();
    #[cfg(target_os = "windows")]
    let r = crate::proc::command("explorer").arg(dir).status();
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let r = crate::proc::command("xdg-open").arg(dir).status();
    r.map(|_| ()).map_err(|e| format!("The folder couldn't be opened: {e}."))
}

// ── Models › Discover (contract docs/plans-2026-12-11/discover-contract.md, stage 1) ──
// Finding a model on Hugging Face and Pirate Face, opening a version's torrent in the person's own
// torrent app, checking the downloaded file, and adding it to Ollama. Only on what the person does;
// never in a private deployment; search words and addresses are never logged. The page names a
// repository and a version, never an address or a path. Downloading here (stage 2) runs Pirate Face's
// own tool (`pf_tool`), set up on a click; where it can't be, `discover_download_status` says
// "unavailable" and the page shows no Download button.

static DISCOVER: std::sync::LazyLock<openhydra_agent::discover::Discover> = std::sync::LazyLock::new(|| {
    openhydra_agent::discover::Discover::new(
        Arc::new(openhydra_agent::weights_check::https_transport),
        Arc::new(openhydra_agent::pirateface::https_transport),
        // The setting as it is now, read immediately before every request.
        Box::new(pirateface_public_now),
    )
    .with_cache(openhydra_agent::weights_check::hf_cache_root())
});

/// Which sources are on: `(Hugging Face, Pirate Face)`, as saved.
fn discover_sources(app: &tauri::AppHandle) -> (bool, bool) {
    app.state::<AppState>().settings.lock().map(|s| (s.discover_hf, s.discover_pf)).unwrap_or((false, false))
}

/// Search Hugging Face for models: one request, when its switch is on.
#[tauri::command]
async fn discover_search_hf(app: tauri::AppHandle, query: String) -> openhydra_agent::discover::HfFound {
    use openhydra_agent::discover::{Answer, HfFound};
    if !discover_sources(&app).0 {
        return HfFound { state: Answer::Off, rows: Vec::new() };
    }
    tauri::async_runtime::spawn_blocking(move || DISCOVER.search_hf(&query)).await.unwrap_or(HfFound { state: Answer::Unreachable, rows: Vec::new() })
}

/// Discover before anything is typed: Hugging Face's most downloaded GGUF models the app's engines
/// run. One request when the tab is opened, kept for an hour; when its switch is on. Never Pirate Face.
#[tauri::command]
async fn discover_popular(app: tauri::AppHandle) -> openhydra_agent::discover::HfFound {
    use openhydra_agent::discover::{Answer, HfFound};
    if !discover_sources(&app).0 {
        return HfFound { state: Answer::Off, rows: Vec::new() };
    }
    tauri::async_runtime::spawn_blocking(move || DISCOVER.popular()).await.unwrap_or(HfFound { state: Answer::Unreachable, rows: Vec::new() })
}

/// Search Pirate Face for models: one request, when its switch is on.
#[tauri::command]
async fn discover_search_pf(app: tauri::AppHandle, query: String) -> openhydra_agent::discover::PfFound {
    use openhydra_agent::discover::{Answer, PfFound};
    if !discover_sources(&app).1 {
        return PfFound { state: Answer::Off, rows: Vec::new() };
    }
    tauri::async_runtime::spawn_blocking(move || DISCOVER.search_pf(&query)).await.unwrap_or(PfFound { state: Answer::Unreachable, rows: Vec::new() })
}

/// One repository's versions and sizes, from Hugging Face's file list (kept; at most one request).
#[tauri::command]
async fn discover_files(app: tauri::AppHandle, repo: String) -> openhydra_agent::discover::Files {
    use openhydra_agent::discover::{Answer, Files};
    let none = |repo: String, state| Files { repo, state, format: None, versions: Vec::new() };
    if !discover_sources(&app).0 {
        return none(repo, Answer::Off);
    }
    let r = repo.clone();
    tauri::async_runtime::spawn_blocking(move || DISCOVER.files(&r)).await.unwrap_or_else(|_| none(repo, Answer::Unreachable))
}

/// "Check" on a row: is this one model on Pirate Face? One request.
#[tauri::command]
async fn discover_check(app: tauri::AppHandle, repo: String) -> openhydra_agent::discover::Listed {
    use openhydra_agent::discover::{Answer, Listed};
    if !discover_sources(&app).1 {
        return Listed { state: Answer::Off, seeders: None };
    }
    tauri::async_runtime::spawn_blocking(move || DISCOVER.check(&repo)).await.unwrap_or(Listed { state: Answer::Unreachable, seeders: None })
}

/// The dialog of one model: its versions, and which of them Pirate Face has.
#[tauri::command]
async fn discover_model(app: tauri::AppHandle, repo: String) -> openhydra_agent::discover::Model {
    use openhydra_agent::discover::{Answer, Model};
    let (hf, pf) = discover_sources(&app);
    let r = repo.clone();
    tauri::async_runtime::spawn_blocking(move || DISCOVER.model(&r, hf, pf))
        .await
        .unwrap_or(Model { repo, hf: Answer::Unreachable, pf: Answer::Unreachable, format: None, versions: Vec::new(), terms: None, gated: false, vision: false, pipeline: None, decision: false, kind_known: false })
}

/// What asking for a version's magnet link, or opening it, came to.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct MagnetReply {
    /// `ok` | `opened` | `no_app` | `not_listed` | `terms` | `private_deployment` | `failed`.
    state: &'static str,
    /// The link to copy (`discover_magnet` only), checked by the backend.
    magnet: Option<String>,
    /// What to tell the person; "" for `ok` and `opened`.
    why: String,
}

impl MagnetReply {
    fn new(state: &'static str, why: &str) -> Self {
        MagnetReply { state, magnet: None, why: why.into() }
    }
}

/// The checked link of a version, or why there is none.
fn discover_link(app: &tauri::AppHandle, repo: &str, version: &str) -> Result<openhydra_agent::discover::Magnet, MagnetReply> {
    use openhydra_agent::discover::{Answer, MagnetAnswer};
    if !discover_sources(app).1 {
        return Err(MagnetReply::new("failed", "Pirate Face is switched off in Discover."));
    }
    match DISCOVER.magnet(repo, version) {
        MagnetAnswer::Ok(m) => Ok(m),
        MagnetAnswer::NotListed => Err(MagnetReply::new("not_listed", "Pirate Face doesn't have this version.")),
        MagnetAnswer::Terms(t) => Err(MagnetReply::new("terms", &format!("Its licence, {t}, must be accepted on Pirate Face first."))),
        MagnetAnswer::Refused => Err(MagnetReply::new("failed", "Pirate Face sent a link that didn't pass OpenHydra's checks, so it wasn't used.")),
        MagnetAnswer::Failed(Answer::PrivateDeployment) => Err(MagnetReply::new("private_deployment", "Pirate Face is never contacted in a private deployment.")),
        MagnetAnswer::Failed(Answer::Busy) => Err(MagnetReply::new("failed", "Pirate Face asked this app to slow down. Try again in a few minutes.")),
        MagnetAnswer::Failed(Answer::BadAnswer) => Err(MagnetReply::new("failed", "Pirate Face sent an answer this app couldn't read.")),
        MagnetAnswer::Failed(_) => Err(MagnetReply::new("failed", "Couldn't reach Pirate Face. Try again later.")),
    }
}

/// "Copy magnet link": the link of a version, read from Pirate Face and checked.
#[tauri::command]
async fn discover_magnet(app: tauri::AppHandle, repo: String, version: String) -> MagnetReply {
    tauri::async_runtime::spawn_blocking(move || match discover_link(&app, &repo, &version) {
        Ok(m) => MagnetReply { state: "ok", magnet: Some(m.as_str().to_string()), why: String::new() },
        Err(r) => r,
    })
    .await
    .unwrap_or_else(|_| MagnetReply::new("failed", "Couldn't reach Pirate Face. Try again later."))
}

/// "Open in your torrent app": the same link, handed to the program the system opens such links with.
#[tauri::command]
async fn discover_open_magnet(app: tauri::AppHandle, repo: String, version: String) -> MagnetReply {
    tauri::async_runtime::spawn_blocking(move || match discover_link(&app, &repo, &version) {
        Ok(m) => match torrent_app::open(&m) {
            torrent_app::Opened::Opened => MagnetReply::new("opened", ""),
            torrent_app::Opened::NoApp => MagnetReply::new("no_app", "No app on this device opens torrent links."),
            torrent_app::Opened::Failed => MagnetReply::new("failed", "The torrent app couldn't be opened."),
        },
        Err(r) => r,
    })
    .await
    .unwrap_or_else(|_| MagnetReply::new("failed", "The torrent app couldn't be opened."))
}

/// Choose the downloaded file in the system's own dialog, then read it and compare it with the
/// fingerprint Hugging Face publishes. Answers when done; `discover-file-changed` carries the
/// progress. The page gets no path.
#[tauri::command]
async fn discover_choose_file(app: tauri::AppHandle, repo: String, version: String) -> openhydra_agent::discover::FileCheck {
    use openhydra_agent::discover::{FileCheck, FileState};
    tauri::async_runtime::spawn_blocking(move || {
        if !pirateface_public_now() {
            return FileCheck::new(FileState::PrivateDeployment, "Nothing is checked with Hugging Face in a private deployment.");
        }
        let Some(v) = DISCOVER.version(&repo, &version) else { return FileCheck::new(FileState::Failed, "Open this model again, then choose the file.") };
        let Some(run) = DISCOVER.begin(&repo, &version) else { return FileCheck::new(FileState::Failed, "This model is already being checked or added.") };
        let mut d = app.dialog().file().set_title(if v.parts > 1 { "Choose the downloaded files" } else { "Choose the downloaded file" });
        if let Ok(downloads) = app.path().download_dir() {
            d = d.set_directory(downloads);
        }
        if let Some(w) = app.get_webview_window("main") {
            d = d.set_parent(&w);
        }
        let picked = if v.parts > 1 { d.blocking_pick_files().unwrap_or_default() } else { d.blocking_pick_file().into_iter().collect() };
        let paths: Vec<PathBuf> = picked.into_iter().filter_map(|p| p.into_path().ok()).collect();
        if paths.is_empty() {
            return FileCheck::new(FileState::Cancelled, "");
        }
        let mut last: Option<std::time::Instant> = None;
        let mut progress = |done: u64, total: u64| {
            if done < total && last.is_some_and(|at| at.elapsed() < DISCOVER_TICK) {
                return;
            }
            last = Some(std::time::Instant::now());
            let _ = app.emit("discover-file-changed", serde_json::json!({ "repo": repo, "version": version, "state": "checking", "done": done, "total": total }));
        };
        let checked = DISCOVER.check_files(&repo, &version, &paths, &mut progress, &run.cancel);
        // Where an earlier download of this version came from isn't where this file did.
        PF_DOWNLOADS.forget_ended(&repo, &version);
        checked
    })
    .await
    .unwrap_or_else(|_| FileCheck::new(FileState::Failed, "That file couldn't be read."))
}

/// How often progress is told to the page.
const DISCOVER_TICK: std::time::Duration = std::time::Duration::from_millis(250);

/// What adding a checked file to Ollama came to.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct DiscoverAdded {
    /// `done` | `already` | `not_answering` | `name_taken` | `no_room` | `cancelled` | `failed`.
    state: &'static str,
    /// The model's name in Ollama (`done`, `already`).
    model: Option<String>,
    why: String,
}

impl DiscoverAdded {
    fn new(state: &'static str, why: &str) -> Self {
        DiscoverAdded { state, model: None, why: why.into() }
    }
}

/// The address of the Ollama to add to: the engine address in Settings when that engine is Ollama,
/// else Ollama's standard one.
fn discover_ollama_url(s: &Settings) -> String {
    let set = s.engine_endpoint.trim();
    if s.engine_kind.trim() == "ollama" && !set.is_empty() {
        set.to_string()
    } else {
        openhydra_agent::adapters::ollama::DEFAULT_OLLAMA_URL.to_string()
    }
}

/// Before a new model is made: when the share policy would share it by itself ("Share everything", or
/// the name is still on the list from before), keep it to this computer. The person shares it, if
/// they want, with the Share dialog (contract item 7: never shared automatically).
fn keep_new_model_here(path: &std::path::Path, model: &str) -> Result<(), String> {
    use openhydra_agent::share_policy::Scope;
    let policy = match openhydra_agent::SharePolicy::load(path) {
        // A hold on new models (LM Studio's, by another addition) ends: what counts is after it.
        Ok(p) => openhydra_agent::SharePolicy { hold_new: None, ..p },
        // No policy: nothing is shared.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("Your sharing choices couldn't be read: {e}")),
    };
    if !policy.is_shared(model) || policy.written_scope(model) == Scope::Device {
        return Ok(());
    }
    let saved = openhydra_agent::SharePolicy::set_model_scope(path, model, Scope::Device, now_unix_ms()).map_err(|e| format!("Your sharing choices couldn't be saved: {e}"))?;
    // Read back under the model's own name: a name the policy keys differently isn't kept here.
    if saved.written_scope(model) == Scope::Device {
        Ok(())
    } else {
        Err("It couldn't be kept on this device only.".into())
    }
}

/// "Add it to Ollama": copy the checked file into Ollama under the repository's and version's own
/// name, and keep where it came from. Answers when done; `discover-add-changed` carries the progress.
#[tauri::command]
async fn discover_add(app: tauri::AppHandle, repo: String, version: String) -> DiscoverAdded {
    tauri::async_runtime::spawn_blocking(move || discover_add_blocking(&app, &repo, &version)).await.unwrap_or_else(|_| DiscoverAdded::new("failed", "It couldn't be added."))
}

fn discover_add_blocking(app: &tauri::AppHandle, repo: &str, version: &str) -> DiscoverAdded {
    use openhydra_agent::discover::{ollama_name, source_link};
    use openhydra_agent::ollama_import::{calmed, free_bytes, import, Import, Imported, Step};
    let failed = |why: &str| DiscoverAdded::new("failed", why);
    if !DISCOVER.version(repo, version).is_some_and(|v| v.one_gguf()) {
        return failed("Only a version that is one GGUF file can be added to Ollama here.");
    }
    let Some(file) = DISCOVER.verified(repo, version) else { return failed("The file isn't checked, or it changed since. Choose it again.") };
    let (Some(name), Some(link)) = (ollama_name(repo, version), source_link(repo, version)) else { return failed("This model's name can't be used in Ollama.") };
    let Some(run) = DISCOVER.begin(repo, version) else { return failed("This model is already being checked or added.") };
    let (path, key) = &file.files[0];
    let settings = app.state::<AppState>().settings.lock().map(|s| s.clone()).unwrap_or_default();
    let base = discover_ollama_url(&settings);
    let emitter = app.clone();
    let (r, v) = (repo.to_string(), version.to_string());
    let progress = calmed(DISCOVER_TICK, move |s| {
        let (state, done, total) = match s {
            Step::Copying { done, total } => ("copying", done, total),
            Step::Creating => ("creating", 0, 0),
        };
        let _ = emitter.emit("discover-add-changed", serde_json::json!({ "repo": r, "version": v, "state": state, "done": done, "total": total }));
    });
    // Kept here under the name Ollama gives it (it may change the capitals: 17 Dec 2026).
    let keep_here = |as_named: &str| {
        let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
        keep_new_model_here(&share_policy_path(), as_named)
    };
    let job = Import { base: &base, name: &name, file: path, sha256: &file.sha256[0], size: key.size };
    let done = import(&job, &free_bytes, &keep_here, progress, Arc::clone(&run.cancel));
    if let Ok((_, named)) = &done {
        // Where it came from, as for a source typed for a model; one typed before is kept.
        let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
        if current_policy().source_of(named).is_none() {
            let _ = apply_source(&share_policy_path(), named, Some(link));
        }
    }
    match done {
        Ok((i, named)) => {
            let why = if named != name { format!("Ollama calls it {}, with the capitals of a model it has from the same place. It is kept on this device only.", dialog_text(&named, 120)) } else { String::new() };
            DiscoverAdded { state: if i == Imported::Created { "done" } else { "already" }, model: Some(named), why }
        }
        Err(e) => discover_add_failure(&e, &name),
    }
}

/// An import's failure in words.
fn discover_add_failure(e: &openhydra_agent::ollama_import::ImportError, name: &str) -> DiscoverAdded {
    use openhydra_agent::ollama_import::ImportError;
    let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
    match e {
        ImportError::NotAnswering => DiscoverAdded::new("not_answering", "Ollama isn't answering on this device. Start it, then try again."),
        ImportError::NameTaken => DiscoverAdded::new("name_taken", &format!("Ollama already has a model named {name} with a different file. Nothing was changed.")),
        ImportError::NoRoom { need, free } => DiscoverAdded::new("no_room", &format!("Ollama makes its own copy, which needs {} free. This disk has {}.", gb(*need), gb(*free))),
        ImportError::Cancelled => DiscoverAdded::new("cancelled", ""),
        ImportError::FileChanged => DiscoverAdded::new("failed", "The file changed since it was checked. Choose it again."),
        ImportError::NotKeptPrivate(why) => DiscoverAdded::new("failed", &format!("It wasn't added. {why}")),
        ImportError::Refused(why) => DiscoverAdded::new("failed", &format!("Ollama didn't add it: {}.", why.trim_end_matches('.'))),
    }
}

/// Where the download tool is set up, and what it keeps while it runs: a folder of the app's own.
fn pf_place() -> pf_tool::Place {
    pf_tool::Place::new(openhydra_dir().join("pirate-face"))
}

/// The downloads in the app (stage 2 of the contract).
static PF_DOWNLOADS: std::sync::LazyLock<Arc<pf_tool::Downloads>> = std::sync::LazyLock::new(|| {
    Arc::new(pf_tool::Downloads::new(pf_tool::Host {
        place: pf_place(),
        hub: openhydra_agent::weights_check::hf_cache_root(),
        tool: Box::new(|| pf_tool::tool_of(&pf_place())),
        // The setting as it is now: before a download starts and a few times a second while it runs.
        public_now: Box::new(pirateface_public_now),
        // "Share pieces" and Pirate Face, as saved now: whatever the page asked for (18 Dec 2026).
        share_now: Box::new(|| WEIGHTS_APP.get().is_some_and(|app| app.state::<AppState>().settings.lock().is_ok_and(|s| s.discover_share && s.discover_pf))),
        emit: Box::new(|e| {
            if let Some(app) = WEIGHTS_APP.get() {
                let _ = app.emit("discover-changed", e);
            }
        }),
        check: Box::new(|plan, version, snapshot, commit, progress, cancel| DISCOVER.check_download(plan, version, snapshot, commit, progress, cancel)),
        free: Box::new(openhydra_agent::ollama_import::free_bytes),
        grace: pf_tool::STOP_GRACE,
        hf_now: Box::new(|| WEIGHTS_APP.get().is_some_and(|app| app.state::<AppState>().settings.lock().is_ok_and(|s| s.discover_hf))),
        // Hugging Face couldn't be asked to check a download: tried again for about three minutes.
        check_pauses: [5, 10, 20, 40, 60, 60].map(std::time::Duration::from_secs).to_vec(),
    }))
});

/// The in-app download's tool, and the downloads of this run.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct DiscoverTool {
    /// `unavailable` (it can't be set up on this computer) | `needs_setup` | `ready`; a download:
    /// `queued` | `failed`.
    state: &'static str,
    /// What to tell the person when it didn't work.
    why: String,
    /// `discover_download_status`: where each download is, for a page drawn anew.
    downloads: Vec<pf_tool::Event>,
    /// `discover_download_status`: Windows may ask about Python during the next swarm download.
    asks_python: bool,
}

impl DiscoverTool {
    fn new(state: &'static str, why: &str) -> Self {
        DiscoverTool { state, why: why.into(), downloads: Vec::new(), asks_python: false }
    }
}

fn discover_tool_state() -> &'static str {
    if pf_tool::this_computer().is_none() {
        "unavailable"
    } else if pf_place().ready() {
        "ready"
    } else {
        "needs_setup"
    }
}

/// Whether the in-app download can be used here. Looks at this computer only.
#[tauri::command(async)]
fn discover_download_status() -> DiscoverTool {
    // A finished download whose files changed or went since isn't "downloaded and checked" any more.
    PF_DOWNLOADS.forget_done_unless(&|e| DISCOVER.verified(&e.repo, &e.version).is_some());
    DiscoverTool { downloads: PF_DOWNLOADS.now(), asks_python: pf_tool::windows_may_ask(cfg!(windows), &pf_place()), ..DiscoverTool::new(discover_tool_state(), "") }
}

/// Cancel on the set-up step (18 Dec 2026: a set-up couldn't be stopped).
static DISCOVER_SETUP_STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// "Set it up": fetch and install the download tool, once, in the app's own folder. Answers when it
/// is done; `discover-setup-changed` says which step is. Never in a private deployment.
#[tauri::command]
async fn discover_setup(app: tauri::AppHandle) -> DiscoverTool {
    static ONE: Mutex<()> = Mutex::new(());
    tauri::async_runtime::spawn_blocking(move || {
        let Ok(_one) = ONE.try_lock() else { return DiscoverTool::new("needs_setup", "It is being set up already. Try again in a minute.") };
        let Some(uv_file) = pf_tool::this_computer() else { return DiscoverTool::new("unavailable", "") };
        DISCOVER_SETUP_STOP.store(false, Ordering::SeqCst);
        let stop = || {
            if PF_DOWNLOADS.is_quitting() {
                Some(pf_tool::Stop::Quitting)
            } else if DISCOVER_SETUP_STOP.load(Ordering::SeqCst) {
                Some(pf_tool::Stop::Cancelled)
            } else {
                (!pirateface_public_now()).then_some(pf_tool::Stop::Private)
            }
        };
        if stop().is_some() {
            return DiscoverTool::new("needs_setup", "Nothing is downloaded in a private deployment.");
        }
        let set_up = pf_tool::SetUp {
            uv_file: Some(uv_file),
            own_uv: &|| installer::resolve_program("uv"),
            fetch: &pf_tool::https_fetch,
            step: &|n| {
                let _ = app.emit("discover-setup-changed", serde_json::json!({ "step": n }));
            },
            stop: &stop,
        };
        match pf_tool::set_up(&pf_place(), &set_up) {
            Ok(()) => DiscoverTool::new("ready", ""),
            Err(why) => DiscoverTool::new("needs_setup", &why),
        }
    })
    .await
    .unwrap_or_else(|_| DiscoverTool::new("needs_setup", "It couldn't be set up."))
}

/// "Download": one version's files into the Hugging Face cache, then the fingerprint check. Answers
/// at once; `discover-changed` says how it goes. `share`: "Share pieces while it downloads".
#[tauri::command(async)]
fn discover_download(repo: String, version: String, share: bool, check_only: Option<bool>) -> DiscoverTool {
    let failed = |why: &str| DiscoverTool::new("failed", why);
    if !pirateface_public_now() {
        return failed("Nothing is downloaded in a private deployment.");
    }
    let state = discover_tool_state();
    if state != "ready" {
        return DiscoverTool::new(state, "");
    }
    let Some(plan) = DISCOVER.plan(&repo, &version) else { return failed("Open this model again, then press Download.") };
    // Only what Hugging Face lists, with a fingerprint for every file: else what arrives can't be
    // checked (owner, 18 Dec 2026).
    if !plan.checkable {
        return failed("Hugging Face doesn't publish a fingerprint for every file of this version, so OpenHydra can't check a download of it.");
    }
    let Some(run) = DISCOVER.begin(&repo, &version) else { return failed("This model is already being downloaded, checked or added.") };
    PF_DOWNLOADS.add(pf_tool::Job { plan, version, share, check_only: check_only == Some(true), cancel: Arc::clone(&run.cancel), hold: Box::new(run) });
    DiscoverTool::new("queued", "")
}

/// "Remove what was downloaded": a download kept unchecked (Hugging Face couldn't be asked to check
/// it), by the record it made when it began, so nothing older in the cache is touched.
#[tauri::command(async)]
fn discover_remove_download(repo: String, version: String) -> DiscoverTool {
    let Some(_run) = DISCOVER.begin(&repo, &version) else { return DiscoverTool::new("failed", "This model is being downloaded, checked or added. Cancel that first.") };
    match PF_DOWNLOADS.remove_kept(&repo, &version) {
        Ok(()) => DiscoverTool::new("removed", ""),
        Err(why) => DiscoverTool::new("failed", &why),
    }
}

/// Stop the download, the file check or the copy into Ollama under way for a version, or take its
/// download off the waiting list; `setup`: the set-up of the download tool. Whether there was one.
#[tauri::command(async)]
fn discover_cancel(repo: String, version: String, setup: Option<bool>) -> bool {
    if setup == Some(true) {
        DISCOVER_SETUP_STOP.store(true, Ordering::SeqCst);
    }
    let any = DISCOVER.cancel(&repo, &version);
    PF_DOWNLOADS.forget_waiting(&repo, &version);
    PF_DOWNLOADS.forget_running(&repo, &version);
    any
}

// ── Discover: the engines besides Ollama (contract stage 3b) ──

/// The llama.cpp the app starts for the person ([`llama_run`]): one at a time, ended with the app.
static LLAMA: std::sync::LazyLock<Arc<llama_run::Keeper>> = std::sync::LazyLock::new(|| {
    Arc::new(llama_run::Keeper::new(Box::new(|v| {
        if let Some(app) = WEIGHTS_APP.get() {
            let _ = app.emit("engine-run-changed", v);
        }
    }), || PROVIDER_PID.load(Ordering::SeqCst)))
});

/// The port llama.cpp is looked for on: of the engine address in Settings when that engine is a
/// llama.cpp on this computer, else its standard one.
fn llama_port(s: &Settings) -> u16 {
    let set = s.engine_endpoint.trim();
    let own = (s.engine_kind.trim() == "llama-cpp").then(|| tauri::Url::parse(set).ok()).flatten();
    own.filter(|u| matches!(u.host_str(), Some("127.0.0.1" | "localhost"))).and_then(|u| u.port()).unwrap_or(8080)
}

/// The engines a checked version can go to here. Looks at this computer only; asks nobody.
#[tauri::command]
async fn discover_engines(repo: String, version: String) -> Vec<engine_rows::Row> {
    tauri::async_runtime::spawn_blocking(move || {
        let (Some(v), Some(file)) = (DISCOVER.version(&repo, &version), DISCOVER.verified(&repo, &version)) else { return Vec::new() };
        let first = &file.files[0].0;
        let format = v.format();
        let gguf = format == Some(openhydra_agent::discover::Format::Gguf);
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let cached = home.and_then(|h| engine_rows::cache_folder(&h, &repo, first));
        let root = openhydra_agent::lmstudio::models_root();
        let lm = gguf && installer::installed_on_disk("lm-studio") && openhydra_agent::lmstudio::lms_binary().is_some();
        let nvidia = || {
            let p = hostinfo::probe_prereqs();
            p.nvidia_driver.is_some() && p.docker
        };
        let exo = (cfg!(all(target_os = "macos", target_arch = "aarch64"))).then(installer::exo_program).flatten();
        // What an engine has already, as after the app's restart: told without asking LM Studio, which
        // would wake it.
        let in_lm = root.as_deref().filter(|_| lm).is_some_and(|r| openhydra_agent::lmstudio_import::has(first, r, &repo));
        let ollama = openhydra_agent::discover::ollama_name(&repo, &version).filter(|_| v.one_gguf());
        let in_ollama = ollama.is_some_and(|n| openhydra_agent::detect::detect_engines().iter().any(|e| e.label == "ollama" && e.models.iter().any(|m| m.engine_ref.eq_ignore_ascii_case(&n))));
        engine_rows::rows(&engine_rows::Facts {
            repo: &repo,
            in_lm_studio: in_lm,
            in_ollama,
            format,
            one_file: v.one_gguf(),
            lm_studio: root.filter(|_| lm).map(|r| openhydra_agent::lmstudio_import::how_for(first, &r)),
            llama_cpp: gguf && installer::installed_on_disk("llama.cpp"),
            nvidia_docker: cfg!(target_os = "linux") && format == Some(openhydra_agent::discover::Format::Safetensors) && nvidia(),
            in_cache: cached.as_deref(),
            exo: exo.as_deref(),
        })
    })
    .await
    .unwrap_or_default()
}

/// Keep where a model Discover gave an engine came from, unless this computer finds that by itself
/// (its file is in the Hugging Face cache) or one is kept already. One Discover kept itself for
/// another repository is replaced (17 Dec 2026): two publishers' files can have one name, and the
/// file served under it now is this one; one the person typed stays theirs. A repository named as
/// uncensored is kept all the same: the engine may name the model after its file, and the share
/// policy reads that from the source too.
fn keep_found_source(path: &std::path::Path, model: &str, file: &std::path::Path, repo: &str, lmstudio: Option<PathBuf>) {
    let located = openhydra_agent::weights_check::locate_path(file, lmstudio);
    let found_here = matches!(openhydra_agent::model_source::link_with_evidence(&located, &openhydra_agent::model_source::published_evidence), Some((_, false)));
    let keep = !found_here || openhydra_agent::share_policy::is_uncensored_name(repo);
    let Some(link) = openhydra_agent::source_link::parse(&format!("hf:{repo}@main")).map(|l| l.to_link()) else { return };
    let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(p) = openhydra_agent::SharePolicy::load(path) else { return };
    let this_repo = |l: &str| openhydra_agent::source_link::parse(l).is_some_and(|l| l.kind == openhydra_agent::source_link::SourceKind::Hf && l.name.eq_ignore_ascii_case(repo));
    match p.sources.get(model) {
        Some(l) if this_repo(l) || !kept_by_app(model, l) => {}
        Some(_) => {
            let _ = apply_source(path, model, keep.then_some(link));
        }
        None if keep => {
            let _ = apply_source(path, model, Some(link));
        }
        None => {}
    }
}

/// The models this computer has, by the names its engines give them: those its engines list now, and
/// those the sharing process offers (from its last look, which may be two minutes old, or older while
/// sharing is paused).
fn models_here() -> (std::collections::BTreeSet<String>, std::collections::BTreeSet<String>) {
    let offered = fetch_status(PROVIDER_STATUS_PORT, "/status/share");
    let names = |k: &str| offered.as_ref().and_then(|o| o[k].as_array().cloned()).unwrap_or_default().into_iter().filter_map(|m| m.as_str().map(str::to_string));
    let found = openhydra_agent::detect::detect_engines().into_iter().flat_map(|e| e.models).map(|m| m.engine_ref).collect();
    (found, names("announced_models").chain(names("served_models")).collect())
}

/// The models whose sharing goes on as it is while one is added to LM Studio: those an engine lists
/// now (`found`), those the sharing process offers (`offered`) that LM Studio still has
/// (`in_lm_studio`: one it offers and LM Studio doesn't list may have been deleted a moment ago, and
/// the new file may take its name), and of LM Studio's the ones something was chosen for. Any other is
/// held back with the new one: adding starts LM Studio's server, and "Share everything" would then
/// share what nobody was shown, such as the model LM Studio comes with (Linux run 17 Dec 2026). So are
/// `held_back`, the repository's other versions, while LM Studio renames them (17 Dec 2026).
fn known_models(
    found: std::collections::BTreeSet<String>,
    offered: &std::collections::BTreeSet<String>,
    in_lm_studio: &std::collections::BTreeSet<String>,
    held_back: &std::collections::BTreeSet<String>,
    policy: &openhydra_agent::SharePolicy,
) -> std::collections::BTreeSet<String> {
    let chosen = in_lm_studio.iter().filter(|m| policy.models.contains(*m) || policy.scopes.contains_key(*m));
    let mut known = found;
    known.extend(offered.intersection(in_lm_studio).cloned());
    known.extend(chosen.cloned());
    known.retain(|m| !held_back.contains(m));
    known
}

/// One addition to LM Studio at a time, and the end of an unfinished one at the start (17 Dec 2026):
/// there is one hold on new models, and the first to end it would share the other's model.
static LMSTUDIO_TURN: Mutex<()> = Mutex::new(());

/// [`LMSTUDIO_TURN`], waiting for it until `cancel`; `waiting` is told once when it has to wait.
fn lmstudio_turn(cancel: &std::sync::atomic::AtomicBool, waiting: &dyn Fn()) -> Option<std::sync::MutexGuard<'static, ()>> {
    let mut told = false;
    loop {
        match LMSTUDIO_TURN.try_lock() {
            Ok(g) => return Some(g),
            Err(std::sync::TryLockError::Poisoned(e)) => return Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
        if cancel.load(Ordering::SeqCst) {
            return None;
        }
        if !told {
            waiting();
            told = true;
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
}

/// A model LM Studio now calls `to` was `from`: what this computer asks for it, and "share it at
/// all hours", go with it (17 Dec 2026; they are kept by the engine's name too). Left as they are
/// where `to` has its own.
fn move_named_choices(prices: &std::path::Path, schedule: &std::path::Path, renamed: &[(String, String)]) {
    if renamed.is_empty() {
        return;
    }
    {
        let _one_at_a_time = PRICES_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if prices.exists() {
            let mut file = read_prices_at(prices);
            let mut changed = false;
            for (from, to) in renamed {
                if !file.models.contains_key(to) {
                    if let Some(p) = file.models.remove(from) {
                        file.models.insert(to.clone(), p);
                        changed = true;
                    }
                }
            }
            if changed {
                let _ = save_prices_at(prices, file);
            }
        }
    }
    let _one_at_a_time = SCHEDULE_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Ok(mut s) = openhydra_agent::schedule::Schedule::load(schedule).map(|s| s.file) {
        let before = s.always_share.clone();
        for (from, to) in renamed {
            if s.always_share.iter().any(|m| m == from) && !s.always_share.iter().any(|m| m == to) {
                s.always_share.retain(|m| m != from);
                s.always_share.push(to.clone());
            }
        }
        if s.always_share != before {
            if let Ok(json) = serde_json::to_string_pretty(&s) {
                let _ = write_atomic(schedule, &json);
            }
        }
    }
}

/// "Add to LM Studio": link the checked file into LM Studio (or copy it, where a link can't be made),
/// keep it to this computer, start LM Studio's server if it isn't running, and say whether the app
/// sees the model. `copy`: a copy although a link was tried first.
#[tauri::command]
async fn discover_add_lmstudio(app: tauri::AppHandle, repo: String, version: String, copy: bool) -> DiscoverAdded {
    tauri::async_runtime::spawn_blocking(move || discover_add_lmstudio_blocking(&app.state::<AppState>(), &repo, &version, copy)).await.unwrap_or_else(|_| DiscoverAdded::new("failed", "It couldn't be added."))
}

fn discover_add_lmstudio_blocking(state: &AppState, repo: &str, version: &str, copy: bool) -> DiscoverAdded {
    use openhydra_agent::lmstudio_import::{add, how_for, Added, How, Import, Keep};
    let failed = |why: &str| DiscoverAdded::new("failed", why);
    if !DISCOVER.version(repo, version).is_some_and(|v| v.one_gguf()) {
        return failed("Only a version that is one GGUF file can be added to LM Studio here.");
    }
    let Some(file) = DISCOVER.verified(repo, version) else { return failed("The file isn't checked, or it changed since. Choose it again.") };
    let (Some(lms), Some(root)) = (openhydra_agent::lmstudio::lms_binary(), openhydra_agent::lmstudio::models_root()) else {
        return failed("LM Studio's command-line tool (lms) wasn't found. Open LM Studio once, then try again.");
    };
    let Some(run) = DISCOVER.begin(repo, version) else { return failed("This model is already being checked or added.") };
    // Another model is being added to LM Studio (or the last run's addition is being finished): this
    // one waits for it, and says so; Cancel ends the wait.
    let waiting = || {
        if let Some(app) = WEIGHTS_APP.get() {
            let why = "Waiting for another model to be added to LM Studio first.";
            let _ = app.emit("discover-add-changed", serde_json::json!({ "repo": repo, "version": version, "state": "waiting", "why": why }));
        }
    };
    let Some(turn) = lmstudio_turn(&run.cancel, &waiting) else { return DiscoverAdded::new("cancelled", "") };
    let (path, key) = &file.files[0];
    let not_saved = |e: std::io::Error| format!("Your sharing choices couldn't be saved: {e}");
    let hold = |names: &std::collections::BTreeSet<String>, held_back: &std::collections::BTreeSet<String>| {
        let (found, offered) = models_here();
        let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
        let known = known_models(found, &offered, names, held_back, &current_policy());
        openhydra_agent::SharePolicy::hold_new_models(&share_policy_path(), known.clone()).map_err(not_saved)?;
        Ok(known)
    };
    let release = |new: &[String], renamed: &[(String, String)]| {
        {
            let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
            openhydra_agent::SharePolicy::release_new_models(&share_policy_path(), new, renamed).map_err(not_saved)?;
        }
        move_named_choices(&prices_path(), &schedule_path(), renamed);
        Ok(())
    };
    let how = if copy { How::Copy } else { how_for(path, &root) };
    let job = Import { lms: &lms, root: &root, repo, file: path, sha256: &file.sha256[0], size: key.size, how };
    let added = add(&job, &openhydra_agent::ollama_import::free_bytes, &Keep { hold: &hold, release: &release }, &run.cancel);
    drop(turn);
    let added = match added {
        Ok(a) => a,
        Err(e) => {
            // LM Studio didn't answer afterwards: the hold may still be on; it is finished when it does.
            finish_model_hold_later();
            return lmstudio_failure(&e);
        }
    };
    let (how_it_went, name) = match added {
        Added::Done(n) => ("done", n),
        Added::AlreadyThere(n) => ("already", n),
        Added::Held(n) => {
            finish_model_hold_later();
            return DiscoverAdded {
                state: "done",
                model: Some(n),
                why: "LM Studio has it, but didn't list its models afterwards. Until it does, no model new on this device is shared with anyone.".into(),
            };
        }
    };
    let in_lm_studio = path.file_name().zip(repo.split_once('/')).map(|(f, (org, r))| root.join(org).join(r).join(f));
    keep_found_source(&share_policy_path(), &name, in_lm_studio.as_deref().unwrap_or(path), repo, Some(root));
    let see = || lmstudio_lists(&name);
    let start = || installer::run_engine("lm-studio");
    let (now, why) = lmstudio_seen(how_it_went, &see, &start, std::time::Duration::from_millis(500));
    if now == how_it_went {
        sharing_learns(state, &name);
    }
    DiscoverAdded { state: now, model: Some(name), why }
}

/// Sharing runs: have it look at the engines now, and wait until it knows `model` (10 s at most), so
/// the app's own chat can use it at once (it goes through the sharing process, which looks by itself
/// every two minutes).
fn sharing_learns(state: &AppState, model: &str) {
    if !state.provider.lock().map(|r| r.status.running).unwrap_or(false) || post_control_within(PROVIDER_STATUS_PORT, "look", std::time::Duration::from_secs(3)).is_err() {
        return;
    }
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while std::time::Instant::now() < until {
        if fetch_status(PROVIDER_STATUS_PORT, "/status/share").is_none_or(|s| sharing_knows(&s, model)) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
}

/// Chat with a model an engine here has: the app's chat reaches this computer's models through the
/// sharing process, which must run and may use the model. One nobody may use yet is opened to this
/// computer only. `ready` | `off` (sharing isn't running) | `waiting` (paused, or not found yet) |
/// `failed`.
#[tauri::command]
async fn chat_here(app: tauri::AppHandle, model: String) -> DiscoverAdded {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<AppState>();
        if !state.provider.lock().map(|r| r.status.running).unwrap_or(false) {
            return DiscoverAdded::new("off", "");
        }
        {
            let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(why) = open_to_this_computer(&share_policy_path(), &model) {
                return DiscoverAdded::new("failed", &why);
            }
        }
        sharing_learns(&state, &model);
        let known = fetch_status(PROVIDER_STATUS_PORT, "/status/share").is_some_and(|s| sharing_knows(&s, &model));
        DiscoverAdded::new(if known { "ready" } else { "waiting" }, "")
    })
    .await
    .unwrap_or_else(|_| DiscoverAdded::new("failed", "It couldn't be opened."))
}

/// Let this computer, and nobody else, use `model`, if nobody may yet. A model that is shared, with
/// whoever it is, is left as it is.
fn open_to_this_computer(path: &std::path::Path, model: &str) -> Result<(), String> {
    use openhydra_agent::share_policy::Scope;
    let not_saved = |e: std::io::Error| format!("Your sharing choices couldn't be saved: {e}");
    if !path.exists() {
        openhydra_agent::SharePolicy::share_nothing().write_atomic(path).map_err(not_saved)?;
    }
    if openhydra_agent::SharePolicy::load(path).map_err(not_saved)?.is_shared(model) {
        return Ok(());
    }
    openhydra_agent::SharePolicy::update(path, |p| {
        if !p.is_shared(model) && p.hold_new.is_none() {
            p.scopes.insert(model.to_string(), Scope::Device);
            p.global_consent.remove(model);
            p.models.insert(model.to_string());
        }
    })
    .map(|_| ())
    .map_err(not_saved)
}

/// Whether the sharing process's share view lists `model` (an engine's name) among what it has.
fn sharing_knows(view: &serde_json::Value, model: &str) -> bool {
    let name = view["public_ids"][model].as_str().unwrap_or(model);
    view["served_models"].as_array().is_some_and(|a| a.iter().any(|m| m == name))
}

/// Whether LM Studio's server answers and lists `name`; `None` when it doesn't answer.
fn lmstudio_lists(name: &str) -> Option<bool> {
    let e = openhydra_agent::detect::detect_engines().into_iter().find(|e| e.label == "lm-studio")?;
    Some(e.models.iter().any(|m| m.engine_ref == name))
}

/// After a model is in LM Studio: `state` once the app sees it there, starting the server first if it
/// doesn't answer; else `no_server` or `not_seen`, and what to do.
fn lmstudio_seen(state: &'static str, see: &dyn Fn() -> Option<bool>, start: &dyn Fn() -> Result<(), String>, pause: std::time::Duration) -> (&'static str, String) {
    if see().is_none() && start().is_err() {
        return ("no_server", "LM Studio has it, but its server couldn't be started. Start it in LM Studio, under Developer, and the model appears here.".into());
    }
    for _ in 0..20 {
        if see() == Some(true) {
            return (state, String::new());
        }
        std::thread::sleep(pause);
    }
    ("not_seen", "LM Studio has it, but its server doesn't list it yet. Load the model in LM Studio, and it appears here.".into())
}

/// An LM Studio import's failure in words.
fn lmstudio_failure(e: &openhydra_agent::lmstudio_import::AddError) -> DiscoverAdded {
    use openhydra_agent::lmstudio_import::AddError;
    let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
    match e {
        AddError::NotAnswering => DiscoverAdded::new("failed", "LM Studio didn't answer. Open it, then try again."),
        AddError::Name => DiscoverAdded::new("failed", "LM Studio only takes files whose name ends in .gguf. Give the file that ending, then choose it again."),
        AddError::NameTaken => DiscoverAdded::new("name_taken", "LM Studio already has a different file under this name. Nothing was changed."),
        AddError::NoRoom { need, free } => DiscoverAdded::new("no_room", &format!("LM Studio needs its own copy here, which takes {} free. This disk has {}.", gb(*need), gb(*free))),
        AddError::OnlyCopy => DiscoverAdded::new("only_copy", "LM Studio can't use this file where it is. It needs its own copy."),
        AddError::NoLink => DiscoverAdded::new("failed", "LM Studio said it was added, but the link it made doesn't lead to the file. It was taken away again."),
        AddError::NotListed => DiscoverAdded::new("failed", "LM Studio got the file but doesn't list it as a model it can chat with, so it wasn't added."),
        AddError::Cancelled => DiscoverAdded::new("cancelled", ""),
        AddError::NotKeptPrivate(why) => DiscoverAdded::new("failed", &format!("It wasn't added. {why}")),
        AddError::Refused(why) => DiscoverAdded::new("failed", &format!("LM Studio didn't add it: {}.", why.trim_end_matches('.'))),
    }
}

/// At the app's start: an addition to LM Studio that the last run didn't finish left its hold on new
/// models (they are shared with nobody). Finish it: what is new in LM Studio is kept to this computer.
/// `true` when there is no hold any more. Waits for an addition under way, and holds off the next.
fn finish_model_hold() -> bool {
    let _turn = LMSTUDIO_TURN.lock().unwrap_or_else(|e| e.into_inner());
    let path = share_policy_path();
    let Some(policy) = openhydra_agent::SharePolicy::load(&path).ok().filter(|p| p.hold_new.is_some()) else { return true };
    let known = policy.hold_new.clone().unwrap_or_default();
    // LM Studio doesn't answer: the hold stays, and this is tried again.
    let names = match openhydra_agent::lmstudio_import::names_now() {
        Some(n) => n,
        None if openhydra_agent::lmstudio::lms_binary().is_none() => Default::default(),
        None => return false,
    };
    // Which of them holds the file a renamed model's choices were made for isn't known here: every
    // new name is kept to this computer, and the old one's choices stay where they were. A name
    // something was chosen for is no new one (the addition held back its repository's names).
    let new = new_after_hold(&names, &known, &policy);
    let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
    openhydra_agent::SharePolicy::release_new_models(&path, &new, &[]).is_ok()
}

/// The names LM Studio lists now (`names`) that are new since the hold (`known`) began.
fn new_after_hold(names: &std::collections::BTreeSet<String>, known: &std::collections::BTreeSet<String>, policy: &openhydra_agent::SharePolicy) -> Vec<String> {
    names.difference(known).filter(|m| !policy.models.contains(*m) && !policy.scopes.contains_key(*m)).cloned().collect()
}

/// [`finish_model_hold`] now and, while LM Studio doesn't answer, every 30 s for this run (17 Dec
/// 2026: a hold left on made every model shared meanwhile wait, for days, without a question).
fn finish_model_hold_later() {
    static ONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if ONE.swap(true, Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(|| {
        while !finish_model_hold() {
            std::thread::sleep(std::time::Duration::from_secs(30));
        }
        ONE.store(false, Ordering::SeqCst);
    });
}

/// What "Run in llama.cpp" came to.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct RunReply {
    /// `running` | `other` (the app runs `model` already: ask before replacing it) | `foreign` (a
    /// llama.cpp the app didn't start runs `model`) | `port_taken` | `stopped` | `failed`.
    state: &'static str,
    model: String,
    /// `other`: that model is offered to others now.
    shared: bool,
    why: String,
}

impl RunReply {
    fn new(state: &'static str, model: &str, why: &str) -> Self {
        RunReply { state, model: dialog_text(model, 120), shared: false, why: why.into() }
    }
}

/// Whether `model` is offered to others: sharing runs, and its scope goes beyond this computer.
fn offered_now(state: &AppState, model: &str) -> bool {
    use openhydra_agent::share_policy::Scope;
    let running = state.provider.lock().map(|r| r.status.running).unwrap_or(false);
    let p = current_policy();
    running && p.is_shared(model) && p.written_scope(model) != Scope::Device
}

/// Stop the llama.cpp the app started, its model's sharing first ([`llama_run::Keeper::stop`]).
fn stop_llama(state: &AppState, now: bool) {
    let end = |model: &str| {
        if !offered_now(state, model) {
            return false;
        }
        {
            let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
            // Can't be saved: the sharing process takes it off once its engine doesn't answer.
            let _ = openhydra_agent::SharePolicy::set_model_scope(&share_policy_path(), model, openhydra_agent::share_policy::Scope::Device, now_unix_ms());
        }
        // The sharing process reads the change within a second, then takes the model off the network.
        let began = std::time::Instant::now();
        let listed = || fetch_status(PROVIDER_STATUS_PORT, "/status/share").is_some_and(|s| s["announced_models"].as_array().is_some_and(|a| a.iter().any(|m| m == model)));
        while began.elapsed() < std::time::Duration::from_millis(1200) || (listed() && began.elapsed() < std::time::Duration::from_secs(6)) {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        true
    };
    let ran = LLAMA.job().is_some();
    LLAMA.stop(&llama_run::Sharing { end: &end, answers: &answers_in_flight }, now);
    // Sharing looks at the engines now, not at its next pass (up to two minutes away): until it does,
    // it still lists the model as this computer's (18 Dec 2026). A chat held here is told at once in
    // any case: the engine doesn't answer, which the gateway says as "not available on this computer".
    if ran && state.provider.lock().map(|r| r.status.running).unwrap_or(false) {
        let _ = post_control_within(PROVIDER_STATUS_PORT, "look", std::time::Duration::from_secs(3));
    }
}

/// "Run in llama.cpp": start `llama-server` with the checked file and wait until it answers.
/// `replace`: the person agreed to stop the one the app started before. Never one it didn't start.
#[tauri::command]
async fn discover_run(app: tauri::AppHandle, repo: String, version: String, replace: bool) -> RunReply {
    tauri::async_runtime::spawn_blocking(move || discover_run_blocking(&app.state::<AppState>(), &repo, &version, replace)).await.unwrap_or_else(|_| RunReply::new("failed", "", "It couldn't be started."))
}

fn discover_run_blocking(state: &AppState, repo: &str, version: &str, replace: bool) -> RunReply {
    let failed = |why: &str| RunReply::new("failed", "", why);
    let Some(v) = DISCOVER.version(repo, version) else { return failed("Open this model again, then try again.") };
    let Some(file) = DISCOVER.verified(repo, version) else { return failed("The file isn't checked, or it changed since. Choose it again.") };
    let Some(name) = v.llama_name(repo) else { return failed("llama.cpp can't run this version.") };
    let Some(path) = v.llama_file(&file) else { return failed("llama.cpp needs the parts of a split model in one folder, with the names Hugging Face gives them.") };
    let Some(program) = installer::resolve_program("llama-server") else { return failed("llama.cpp isn't installed on this device any more.") };
    let Some(_turn) = LLAMA.turn() else { return failed("llama.cpp is being started already. Try again in a moment.") };
    let port = state.settings.lock().map(|s| llama_port(&s)).unwrap_or(8080);
    if let Some(now) = LLAMA.job() {
        if now.file == path {
            return RunReply::new("running", &now.name, "");
        }
        if !replace {
            return RunReply { shared: offered_now(state, &now.name), ..RunReply::new("other", &now.name, "") };
        }
        stop_llama(state, false);
        if LLAMA.job().is_some() {
            return failed("The other model is still being stopped. Try again in a moment.");
        }
    }
    match llama_run::who(port) {
        llama_run::Who::Nobody => {}
        llama_run::Who::Llama(m) => return RunReply::new("foreign", &m, ""),
        llama_run::Who::Other => return RunReply::new("port_taken", "", &format!("Port {port}, where OpenHydra looks for llama.cpp, is taken by another program.")),
    }
    // Before it can be seen: "Share everything" doesn't share it by itself.
    let kept = {
        let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
        keep_new_model_here(&share_policy_path(), &name)
    };
    if let Err(why) = kept {
        return failed(&format!("It wasn't started. {why}"));
    }
    let job = llama_run::Job { program, file: path.clone(), name: name.clone(), port, repo: repo.into(), version: version.into() };
    match LLAMA.start(job) {
        Ok(()) => {
            keep_found_source(&share_policy_path(), &name, &path, repo, None);
            sharing_learns(state, &name);
            RunReply::new("running", &name, "")
        }
        Err(why) if why.is_empty() => RunReply::new("stopped", "", ""),
        Err(why) => failed(&why),
    }
}

/// The llama.cpp the app started, as it is now.
#[tauri::command(async)]
fn engine_run_status() -> llama_run::View {
    LLAMA.view()
}

/// Stop it: sharing its model ends first, and answers being given are finished unless `now`.
#[tauri::command]
async fn engine_run_stop(app: tauri::AppHandle, now: bool) -> llama_run::View {
    let _ = tauri::async_runtime::spawn_blocking(move || stop_llama(&app.state::<AppState>(), now)).await;
    LLAMA.view()
}

/// One pass of the automatic checks: each of `models` (`(engine, model)`) shared with everyone,
/// when [`weights_automatic`] allows it, is looked at (a due lookup starts, a due read is queued).
/// Returns how many were looked at.
fn weights_auto_pass(
    s: &Settings,
    sharing: bool,
    policy: &openhydra_agent::SharePolicy,
    models: &[(String, String)],
    checker: &Arc<openhydra_agent::weights_check::Checker>,
    locate: &dyn Fn(&str, &str) -> openhydra_agent::weights_check::Located,
) -> usize {
    let mut looked = 0;
    for (engine, model) in models {
        if !weights_automatic(s, sharing, Some(policy), model) {
            continue;
        }
        let ctx = openhydra_agent::weights_check::Context { public_network: true, automatic: true, now_ms: now_unix_ms() };
        checker.view(engine, model, &locate(engine, model), ctx, openhydra_agent::weights_check::Trigger::Look);
        looked += 1;
    }
    looked
}

/// The automatic checks, every half hour (the answers are kept for a week, failures retried after an
/// hour, so most passes ask nobody). Engines are only asked what they run when a check may happen.
fn weights_auto_loop(app: tauri::AppHandle) {
    std::thread::sleep(std::time::Duration::from_secs(90));
    loop {
        let state = app.state::<AppState>();
        let settings = state.settings.lock().map(|s| s.clone()).unwrap_or_default();
        let sharing = state.provider.lock().map(|r| r.status.running).unwrap_or(false);
        if settings.weights_lookup && settings.public_network && sharing {
            if let Ok(policy) = openhydra_agent::SharePolicy::load(&share_policy_path()) {
                let models: Vec<(String, String)> = openhydra_agent::detect::detect_engines()
                    .into_iter()
                    .flat_map(|e| e.models.into_iter().map(move |m| (e.label.to_string(), m.engine_ref)))
                    .filter(|(_, m)| policy.announce_globally(m))
                    .collect();
                weights_auto_pass(&settings, sharing, &policy, &models, &WEIGHTS_CHECKER, &|e, m| weights_located(e, m, false));
            }
        }
        std::thread::sleep(std::time::Duration::from_secs(30 * 60));
    }
}

// ── AppImage desktop integration ──
// An AppImage is a portable single file: double-clickable, but it does NOT add itself to the
// applications menu. When we detect we're running from one (the AppImage runtime exports the
// `APPIMAGE` env var → the .AppImage path, and `APPDIR` → its mount), we offer a first-run
// "Add to Applications" step that drops a `.desktop` launcher pointing back at the AppImage, so
// it appears in the menu like an installed app. No-op on macOS / Windows / a non-AppImage Linux
// build (where `APPIMAGE` is unset), so the UI prompt simply never shows.

/// The path to the running `.AppImage`, or `None` when not running as one.
fn appimage_path() -> Option<String> {
    std::env::var("APPIMAGE").ok().filter(|s| !s.is_empty())
}

/// `~/.local/share/applications/openhydra.desktop`.
fn desktop_entry_path() -> Option<PathBuf> {
    std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".local/share/applications/openhydra.desktop"))
}

/// The card file type and the `openhydra:` link scheme the launcher registers, so double-clicking a
/// `.openhydra` file or opening an `openhydra:card:` link starts (or reaches) the app, as the
/// .deb/.rpm and the macOS/Windows installers already do.
const CARD_MIME: &str = "application/x-openhydra+json";

/// One `Exec` argument, quoted per the Desktop Entry spec: inside double quotes, `"` `` ` `` `$` `\`
/// take a backslash, and since string values unescape `\\` first, each of those backslashes is
/// doubled again; `%` is a field code, so it's doubled. `None` for a path a launcher can't hold.
fn exec_arg(path: &str) -> Option<String> {
    if path.chars().any(|c| c.is_control()) {
        return None;
    }
    let mut out = String::from("\"");
    for c in path.chars() {
        match c {
            '"' | '`' | '$' => {
                out.push_str("\\\\");
                out.push(c);
            }
            '\\' => out.push_str("\\\\\\\\"),
            '%' => out.push_str("%%"),
            _ => out.push(c),
        }
    }
    out.push('"');
    Some(out)
}

/// Whether a path must be quoted in an Exec line (the Desktop Entry spec's reserved characters).
/// xdg-open's generic mode can't read a quoted program (it takes the first whitespace-separated
/// word, quotes and all: "Permission denied", Linux run 10 Dec, B5), so a path that needs none is
/// written bare.
fn exec_needs_quoting(path: &str) -> bool {
    path.is_empty() || path.chars().any(|c| c.is_control() || " \t\n\"'\\><~|&;$*?#()`%=".contains(c))
}

/// The `.desktop` launcher body pointing at `program` (this AppImage, or the launcher script
/// beside the entry). Pure (no I/O) so it's unit-testable.
fn desktop_entry(appimage: &str, icon: &str) -> Option<String> {
    let exec = if exec_needs_quoting(appimage) { exec_arg(appimage)? } else { appimage.to_string() };
    Some(format!(
        "[Desktop Entry]\n\
         Type=Application\n\
         Name=OpenHydra\n\
         Comment=Share your machine's inference engines and use the OpenHydra network.\n\
         Exec={exec} %U\n\
         Icon={icon}\n\
         Categories=Utility;Network;\n\
         MimeType={CARD_MIME};x-scheme-handler/openhydra;\n\
         Terminal=false\n\
         StartupWMClass=OpenHydra\n"
    ))
}

/// The launcher entry for the AppImage at `appimage`, and the launcher script to write at `wrapper`
/// when the AppImage's path would need quoting (spaces, quotes, …): the entry then runs the script,
/// whose own path needs none, and the script runs the AppImage with its arguments. When even the
/// script's path needs quoting, the spec's quoted form (gio reads it; xdg-open's generic mode can't).
fn launcher_files(appimage: &str, icon: &str, wrapper: &str) -> Option<(String, Option<String>)> {
    if !exec_needs_quoting(appimage) || exec_needs_quoting(wrapper) {
        return Some((desktop_entry(appimage, icon)?, None));
    }
    if appimage.chars().any(|c| c.is_control()) {
        return None;
    }
    let quoted = format!("'{}'", appimage.replace('\'', "'\\''"));
    let script = format!("#!/bin/sh\n# OpenHydra's launcher: starts the AppImage (its path can't go in a launcher line as it is).\nexec {quoted} \"$@\"\n");
    Some((desktop_entry(wrapper, icon)?, Some(script)))
}

/// Whether the launcher `current` is the one [`integrate_appimage`] writes now for `appimage` (an
/// older, quoted Exec line is rewritten: xdg-open couldn't read it, Linux run 10 Dec).
// Used at start on Linux only (and by tests).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn launcher_up_to_date(current: &str, appimage: &str, home: &str) -> bool {
    let wanted = launcher_files(appimage, "x", &launcher_script_path(home).to_string_lossy())
        .and_then(|(e, _)| e.lines().find(|l| l.starts_with("Exec=")).map(str::to_string));
    current.contains(CARD_MIME) && wanted.is_some_and(|exec| current.lines().any(|l| l == exec))
}

/// Where the launcher script goes when one is needed (see [`launcher_files`]).
fn launcher_script_path(home: &str) -> PathBuf {
    PathBuf::from(home).join(".local/share/openhydra/openhydra-appimage")
}

/// shared-mime-info definition: `*.openhydra` files are OpenHydra cards (JSON).
fn card_mime_xml() -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <mime-info xmlns=\"http://www.freedesktop.org/standards/shared-mime-info\">\n  \
         <mime-type type=\"{CARD_MIME}\">\n    \
         <comment>OpenHydra card</comment>\n    \
         <sub-class-of type=\"application/json\"/>\n    \
         <glob pattern=\"*.openhydra\"/>\n  \
         </mime-type>\n\
         </mime-info>\n"
    )
}

#[derive(Serialize)]
struct AppImageStatus {
    /// True when running from an AppImage (the "Add to Applications" prompt only applies then).
    is_appimage: bool,
    /// True once a launcher entry already exists (don't offer to add it again).
    integrated: bool,
}

/// Whether we're an AppImage and whether a launcher entry already exists — the UI uses this to
/// decide whether to show the first-run "Add to Applications" prompt.
#[tauri::command]
fn appimage_status() -> AppImageStatus {
    AppImageStatus {
        is_appimage: appimage_path().is_some(),
        integrated: desktop_entry_path().map(|p| p.exists()).unwrap_or(false),
    }
}

/// Write a `.desktop` launcher (and best-effort copy the AppImage's icon into the hicolor theme)
/// so OpenHydra shows up in the applications menu. Idempotent; errors are surfaced to the UI.
#[tauri::command]
fn integrate_appimage() -> Result<(), String> {
    let appimage = appimage_path().ok_or("not running as an AppImage")?;
    let home = std::env::var("HOME").map_err(|_| "no HOME set".to_string())?;
    let apps_dir = PathBuf::from(&home).join(".local/share/applications");
    std::fs::create_dir_all(&apps_dir).map_err(|e| e.to_string())?;

    // Prefer the AppImage's own icon (`$APPDIR/.DirIcon`, the standard AppImage icon) copied into
    // the user's icon theme so the launcher shows the real logo; fall back to the app id.
    let mut icon = "co.openhydra.desktop".to_string();
    if let Ok(appdir) = std::env::var("APPDIR") {
        let diricon = PathBuf::from(&appdir).join(".DirIcon");
        let icons_dir = PathBuf::from(&home).join(".local/share/icons/hicolor/256x256/apps");
        if diricon.exists()
            && std::fs::create_dir_all(&icons_dir).is_ok()
            && std::fs::copy(&diricon, icons_dir.join("openhydra.png")).is_ok()
        {
            icon = "openhydra".to_string();
        }
    }

    let wrapper = launcher_script_path(&home);
    let (entry, script) = launcher_files(&appimage, &icon, &wrapper.to_string_lossy()).ok_or("the AppImage's path can't go in a launcher")?;
    match script {
        Some(body) => {
            #[cfg(unix)]
            use std::os::unix::fs::PermissionsExt;
            if let Some(dir) = wrapper.parent() {
                std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            }
            std::fs::write(&wrapper, body).map_err(|e| e.to_string())?;
            #[cfg(unix)]
            std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
        }
        None => {
            let _ = std::fs::remove_file(&wrapper);
        }
    }
    let path = apps_dir.join("openhydra.desktop");
    std::fs::write(&path, entry).map_err(|e| e.to_string())?;
    // The `.openhydra` file type (best effort: without it the launcher still works, the file just
    // doesn't open on a double-click).
    let mime_dir = PathBuf::from(&home).join(".local/share/mime");
    if std::fs::create_dir_all(mime_dir.join("packages")).is_ok()
        && std::fs::write(mime_dir.join("packages/openhydra.xml"), card_mime_xml()).is_ok()
    {
        let _ = crate::proc::command("update-mime-database").arg(&mime_dir).status();
    }
    // Best-effort refresh of the menu database (harmless if the tool is absent), then make this
    // launcher the handler for cards and `openhydra:` links.
    let _ = crate::proc::command("update-desktop-database").arg(&apps_dir).status();
    let _ = crate::proc::command("xdg-mime")
        .args(["default", "openhydra.desktop", CARD_MIME, "x-scheme-handler/openhydra"])
        .status();
    Ok(())
}

/// An AppImage launcher an earlier version wrote (no `.openhydra` file type or `openhydra:` links),
/// or one pointing at the AppImage's old place: rewrite it, so double-clicking a card works for
/// users who added the app to their menu before (review 11 Nov). Only an existing launcher of ours.
#[cfg(target_os = "linux")]
fn refresh_appimage_launcher() {
    let (Some(appimage), Some(path)) = (appimage_path(), desktop_entry_path()) else { return };
    let Ok(current) = std::fs::read_to_string(&path) else { return };
    let up_to_date = launcher_up_to_date(&current, &appimage, &std::env::var("HOME").unwrap_or_default());
    if !up_to_date {
        if let Err(e) = integrate_appimage() {
            eprintln!("openhydra-desktop: couldn't update the AppImage launcher: {e}");
        }
    }
}

// ── #4: bundle the (bounded, in-memory) agent logs + environment into one file to send the
// developer. The agent logs network/status events only — never prompt/response content — so
// the bundle is prompt-free by construction. ──

/// The text of a log export: a header with the app's version ([`bundle_version`]), the system and a readable local date,
/// then each helper's state and kept lines.
fn log_export_text(state: &AppState, when: &clock::Local, version: &str) -> String {
    let mut buf = format!(
        "OpenHydra desktop {} · {} {} · exported {}\n(the latest lines from sharing and chat: peer ids, IP addresses and file paths, never keys or the text of chats)\n\n",
        version,
        std::env::consts::OS,
        std::env::consts::ARCH,
        when.readable(),
    );
    for (name, role) in [("provider", &state.provider), ("gateway", &state.gateway)] {
        buf.push_str(&format!("──── {name} ────\n"));
        if let Ok(r) = role.lock() {
            buf.push_str(&format!(
                "running={} pid={:?} peer_id={:?}\n",
                r.status.running, r.status.pid, r.status.peer_id
            ));
            for line in &r.logs {
                buf.push_str(line);
                buf.push('\n');
            }
        }
        buf.push('\n');
    }
    buf
}

/// Where a log export is written, from the path the Save dialog returned, and whether the dialog
/// asked about that very path (so a file there may be replaced). Some Linux dialogs return the name
/// as typed: a name without an extension gets `.txt`, a path the dialog never asked about.
fn log_file_target(picked: &std::path::Path) -> (PathBuf, bool) {
    if picked.extension().is_some() {
        (picked.to_path_buf(), true)
    } else {
        (picked.with_extension("txt"), false)
    }
}

/// Write a log export to `path`; a file already there is replaced only when the dialog asked
/// (`confirmed`).
fn write_log_file(path: &std::path::Path, text: &str, confirmed: bool) -> Result<(), String> {
    use std::io::Write;
    if confirmed {
        return std::fs::write(path, text).map_err(|e| format!("save logs: {e}"));
    }
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            format!("A file named {} is already there. Export again and choose another name.", path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())
        } else {
            format!("save logs: {e}")
        }
    })?;
    f.write_all(text.as_bytes()).map_err(|e| format!("save logs: {e}"))
}

/// Log files saved by [`export_logs`] in this run: [`reveal_path`] shows them wherever they are.
static EXPORTED_LOGS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// Contract 2 (live test 7 Dec, report D defect 7): save the helpers' logs where the user chooses, in
/// a native Save dialog (Downloads first, a name with the local date and time). The saved file's
/// path, or `None` when the user cancelled.
#[tauri::command(async)]
fn export_logs(app: tauri::AppHandle, state: tauri::State<'_, AppState>) -> Result<Option<String>, String> {
    let when = clock::local_now();
    let mut text = log_export_text(&state, &when, &bundle_version(app.package_info()));
    // Hole punches from each running helper's status: kept even when the log ring has rolled past.
    let running = |r: &Arc<Mutex<Role>>| r.lock().map(|r| r.status.running).unwrap_or(false);
    let sides = [
        ("provider", running(&state.provider).then(|| fetch_status(PROVIDER_STATUS_PORT, "/status")).flatten()),
        ("gateway", running(&state.gateway).then(|| fetch_status(GATEWAY_STATUS_PORT, "/status")).flatten()),
    ];
    text.push_str(&punch_section_text(&sides));
    let mut d = app
        .dialog()
        .file()
        .set_title("Save OpenHydra logs")
        .set_file_name(format!("OpenHydra logs {}.txt", when.file_part()))
        .add_filter("Text", &["txt"]);
    if let Ok(downloads) = app.path().download_dir() {
        d = d.set_directory(downloads);
    }
    if let Some(w) = app.get_webview_window("main") {
        d = d.set_parent(&w);
    }
    let Some(picked) = d.blocking_save_file() else { return Ok(None) };
    let picked = picked.into_path().map_err(|e| format!("save logs: {e}"))?;
    let (path, confirmed) = log_file_target(&picked);
    write_log_file(&path, &text, confirmed)?;
    if let Ok(mut kept) = EXPORTED_LOGS.lock() {
        kept.extend(path.canonicalize().ok());
    }
    Ok(Some(path.display().to_string()))
}

// ── Item 6 (8 Dec): export one chat to a file the user chooses ──

/// The most chat text one export writes.
const MAX_CHAT_EXPORT_BYTES: usize = 16 * 1024 * 1024;

/// A chat export's format: its file extension and the Save dialog's filter name.
fn chat_export_format(format: &str) -> Option<(&'static str, &'static str)> {
    match format {
        "md" => Some(("md", "Markdown")),
        "json" => Some(("json", "JSON")),
        _ => None,
    }
}

/// The file name suggested for a chat export: the page's suggestion without path separators,
/// control characters or leading dots, at most 120 characters, ending in `.<ext>`.
fn chat_export_file_name(suggested: &str, ext: &str) -> String {
    let cleaned: String = suggested
        .chars()
        .filter(|c| !c.is_control() && !matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|'))
        .collect();
    let mut name: String = cleaned.trim().trim_start_matches('.').trim().chars().take(120).collect();
    let dotted = format!(".{ext}");
    if name.to_ascii_lowercase().ends_with(&dotted) {
        name.truncate(name.len() - dotted.len());
    }
    let name = name.trim();
    format!("{}.{ext}", if name.is_empty() { "OpenHydra chat" } else { name })
}

/// Where a chat export is written, from the path the Save dialog returned, and whether the dialog
/// asked about that very path: a name the dialog returned without the format's extension gets it, a
/// path it never asked about.
fn chat_file_target(picked: &std::path::Path, ext: &str) -> (PathBuf, bool) {
    if picked.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext)) {
        (picked.to_path_buf(), true)
    } else {
        let mut p = picked.as_os_str().to_owned();
        p.push(format!(".{ext}"));
        (PathBuf::from(p), false)
    }
}

/// Write a chat export to `path`; a file already there is replaced only when the dialog asked
/// (`confirmed`).
fn write_chat_file(path: &std::path::Path, text: &str, confirmed: bool) -> Result<(), String> {
    use std::io::Write;
    if confirmed {
        return std::fs::write(path, text).map_err(|e| format!("Couldn't save the chat: {e}"));
    }
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            format!("A file named {} is already there. Export again and choose another name.", path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())
        } else {
            format!("Couldn't save the chat: {e}")
        }
    })?;
    f.write_all(text.as_bytes()).map_err(|e| format!("Couldn't save the chat: {e}"))
}

/// The checks on an export before the dialog opens: the format, and the size.
fn chat_export_checks(text: &str, format: &str) -> Result<(&'static str, &'static str), String> {
    let fmt = chat_export_format(format).ok_or_else(|| "Unknown export format.".to_string())?;
    if text.len() > MAX_CHAT_EXPORT_BYTES {
        return Err("The chat is too large to export (over 16 MB).".into());
    }
    Ok(fmt)
}

/// Save one chat (already rendered by the page, as Markdown or JSON) where the user chooses in the
/// system Save dialog (Downloads first). The page suggests a name only: it can't pass a folder or a
/// path. The saved file's path, or `None` when the user cancelled.
#[tauri::command(async)]
fn export_chat(app: tauri::AppHandle, text: String, file_name: String, format: String) -> Result<Option<String>, String> {
    let (ext, filter) = chat_export_checks(&text, &format)?;
    let mut d = app
        .dialog()
        .file()
        .set_title("Export chat")
        .set_file_name(chat_export_file_name(&file_name, ext))
        .add_filter(filter, &[ext]);
    if let Ok(downloads) = app.path().download_dir() {
        d = d.set_directory(downloads);
    }
    if let Some(w) = app.get_webview_window("main") {
        d = d.set_parent(&w);
    }
    let Some(picked) = d.blocking_save_file() else { return Ok(None) };
    let picked = picked.into_path().map_err(|e| format!("Couldn't save the chat: {e}"))?;
    let (path, confirmed) = chat_file_target(&picked, ext);
    write_chat_file(&path, &text, confirmed)?;
    // "Show" works for it, as for an exported log.
    if let Ok(mut kept) = EXPORTED_LOGS.lock() {
        kept.extend(path.canonicalize().ok());
    }
    Ok(Some(path.display().to_string()))
}

// ── The share sheet's "Save image…" (9 Dec): a card's picture, drawn by the page ──

/// The largest picture saved (decoded).
const MAX_CARD_IMAGE_BYTES: usize = 3 * 1024 * 1024;
/// A PNG file's first eight bytes.
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
/// A PNG file's last twelve bytes: an empty IEND chunk with its CRC.
const PNG_IEND: [u8; 12] = [0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82];

/// The picture's bytes from the page's base64 (standard or URL-safe alphabet, padding optional),
/// refused before decoding when it would decode to more than [`MAX_CARD_IMAGE_BYTES`], and refused
/// unless it starts as a PNG and ends with its IEND chunk. Nothing further is parsed.
fn card_image_bytes(b64: &str) -> Result<Vec<u8>, String> {
    let s = b64.trim().trim_end_matches('=');
    // The decoded length, known before decoding.
    if s.len().saturating_mul(3) / 4 > MAX_CARD_IMAGE_BYTES {
        return Err("The picture is too large to save (over 3 MB).".into());
    }
    let mut out = Vec::with_capacity(s.len() / 4 * 3 + 3);
    let (mut buf, mut bits) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err("The picture couldn't be read.".into()),
        };
        buf = (buf << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
    if s.len() % 4 == 1 || out.len() > MAX_CARD_IMAGE_BYTES {
        return Err("The picture couldn't be read.".into());
    }
    if out.len() < PNG_SIGNATURE.len() + PNG_IEND.len() || out[..8] != PNG_SIGNATURE || out[out.len() - 12..] != PNG_IEND {
        return Err("That isn't a PNG picture.".into());
    }
    Ok(out)
}

/// The suggested name for `model`'s picture: `<model> card.png`, the model's name made safe for a
/// file name (the card file's own rule: no separators, no leading dot), at most 80 characters.
fn card_image_file_name(model: &str) -> String {
    let stem = openhydra_agent::cards::card_file_name(model);
    let stem = stem.strip_suffix(&format!(".{}", openhydra_agent::cards::CARD_FILE_EXTENSION)).unwrap_or(&stem);
    let stem: String = stem.chars().take(80).collect();
    format!("{stem} card.png")
}

/// Write the picture to `path`, the path the Save dialog returned (nothing from the page). The dialog
/// asked before replacing a file there (`confirmed`); a path it didn't ask about (an extension it
/// added) never replaces one. Written beside it and renamed into place, with normal permissions.
fn write_card_image(path: &std::path::Path, png: &[u8], confirmed: bool) -> Result<(), String> {
    use std::io::Write;
    let fail = |e: std::io::Error| format!("Couldn't save the picture: {e}");
    if !confirmed && path.exists() {
        return Err(format!(
            "A file named {} is already there. Save again and choose another name.",
            path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
        ));
    }
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let mut tmp_name = path.file_name().unwrap_or_default().to_owned();
    tmp_name.push(format!(".{}-{nanos}.tmp", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    let written = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp).and_then(|mut f| {
        f.write_all(png)?;
        f.sync_all()
    });
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(fail(e));
    }
    if !confirmed {
        // Never replaces a file that appeared meanwhile.
        let linked = std::fs::hard_link(&tmp, path);
        let _ = std::fs::remove_file(&tmp);
        return linked.map_err(fail);
    }
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        fail(e)
    })
}

/// Save a card's picture (drawn by the page, as PNG in base64) where the person chooses in a native
/// Save dialog (Downloads first, `<model> card.png`). The saved path, or `None` when they cancel.
/// The picture is checked first and never logged.
#[tauri::command(async)]
fn save_card_image(app: tauri::AppHandle, model: String, png_base64: String) -> Result<Option<String>, String> {
    let png = card_image_bytes(&png_base64)?;
    let mut d = app
        .dialog()
        .file()
        .set_title("Save the card's picture")
        .set_file_name(card_image_file_name(&model))
        .add_filter("PNG picture", &["png"]);
    if let Ok(downloads) = app.path().download_dir() {
        d = d.set_directory(downloads);
    }
    if let Some(w) = app.get_webview_window("main") {
        d = d.set_parent(&w);
    }
    let Some(picked) = d.blocking_save_file() else { return Ok(None) };
    let picked = picked.into_path().map_err(|e| format!("Couldn't save the picture: {e}"))?;
    let (path, confirmed) = chat_file_target(&picked, "png");
    write_card_image(&path, &png, confirmed)?;
    Ok(Some(path.display().to_string()))
}

// ── Item 3 (8 Dec): what happened to one answer's receipt ──

/// The receipt of the answer numbered `nonce` (the `openhydra.receipt.nonce` of its reply), from the
/// chat helper; `None` when it doesn't know it (too old, restarted) or isn't running.
#[tauri::command(async)]
fn answer_receipt(state: tauri::State<'_, AppState>, nonce: String) -> Result<Option<serde_json::Value>, String> {
    let nonce = receipt_number(&nonce)?;
    if !state.gateway.lock().map(|r| r.status.running).unwrap_or(false) {
        return Ok(None);
    }
    Ok(fetch_status(GATEWAY_STATUS_PORT, "/status").and_then(|s| find_answer_receipt(&s, &nonce)))
}

/// A receipt number as the helper writes it (32 lower-case hex characters).
fn receipt_number(nonce: &str) -> Result<String, String> {
    let nonce = nonce.trim().to_ascii_lowercase();
    if nonce.len() != 32 || !nonce.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("That isn't a receipt number.".into());
    }
    Ok(nonce)
}

/// The `transfers.answers` row numbered `nonce` in a status snapshot.
fn find_answer_receipt(status: &serde_json::Value, nonce: &str) -> Option<serde_json::Value> {
    status["transfers"]["answers"].as_array()?.iter().find(|a| a["nonce"].as_str() == Some(nonce)).cloned()
}

// ── Item 8 (8 Dec): the cards this computer made, kept across restarts ──

/// The kept list of cards made here (`~/.openhydra/made-cards.json`, this user's only).
fn made_cards_path() -> PathBuf {
    openhydra_dir().join("made-cards.json")
}

/// The cards this computer made, newest first, each checked again (see
/// `openhydra_agent::made_cards`).
#[tauri::command(async)]
fn made_cards() -> openhydra_agent::made_cards::MadeCards {
    let own = provider_peer_id();
    let policy = current_policy();
    with_out_of_date(with_paused(openhydra_agent::made_cards::read(&made_cards_path(), own.as_deref(), now_unix_ms()), &policy), &policy)
}

/// The list with each card still in use marked out of date where this computer no longer serves what
/// the card says under its model name (cards contract, 11 Dec 2026 §4). Asks this computer's engines
/// only, as `card export` does (with the engine the sharing process uses for the found source).
fn with_out_of_date(mut list: openhydra_agent::made_cards::MadeCards, policy: &openhydra_agent::SharePolicy) -> openhydra_agent::made_cards::MadeCards {
    let models = list.live_models();
    if models.is_empty() {
        return list;
    }
    // The look makes (and drops) a blocking web client, and dropping one on an async runtime thread
    // panics ("Cannot drop a runtime in a context where blocking is not allowed"): the commands that
    // call this run on such threads, and opening My cards hit it in the real app (12 Dec). So the
    // look gets a thread of its own; if that thread fails, nothing is marked.
    let Some((engines, now)) = off_the_async_threads(|| openhydra_agent::card_drift::engines_and_statements_now(&models, policy, Some(&provider_engine_kind()))) else { return list };
    list.mark_out_of_date(|m| now.get(m).cloned());
    // Run 3 (11 Dec): "Not working now" when this computer doesn't serve the card's model (its engine
    // is stopped, or no longer has it), from the same look, once that has lasted (never a slow
    // start). Not said when sharing uses an engine address of its own: this look doesn't ask it.
    if own_engine_address().is_some_and(|a| a.is_empty()) {
        let at = now_unix_ms();
        let mut watch = NOT_SERVING.lock().unwrap_or_else(|e| e.into_inner());
        list.mark_not_serving(|m| watch.settle(m, openhydra_agent::made_cards::serving_now(engines, now.contains_key(m)), at));
    }
    list
}

/// Run `work` on a plain thread of its own and wait for it (`None` if it panicked). For work that
/// makes a blocking web client when the caller may be on an async runtime thread, where dropping
/// such a client panics.
fn off_the_async_threads<T: Send>(work: impl FnOnce() -> T + Send) -> Option<T> {
    std::thread::scope(|s| s.spawn(work).join().ok())
}

/// The engine address sharing uses, as saved (`""`: none, the standard ports are looked at), read
/// without the side effects of loading the settings; `None` when the file can't be read (then
/// nothing is said that depends on it). No file yet is no address.
fn own_engine_address() -> Option<String> {
    let raw = match std::fs::read_to_string(settings_path()) {
        Ok(r) => r,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some(String::new()),
        Err(_) => return None,
    };
    let v: serde_json::Value = serde_json::from_str(openhydra_agent::bom::strip(&raw)).ok()?;
    Some(v.get("engine_endpoint").and_then(|e| e.as_str()).unwrap_or("").trim().to_string())
}

/// Since when each card's model has been seen not served, for this run of the app.
static NOT_SERVING: std::sync::LazyLock<Mutex<openhydra_agent::made_cards::NotServingWatch>> = std::sync::LazyLock::new(Default::default);

/// Take a card off the list (it still works until it expires). Returns the list after. A card that
/// works as a key and is still active is refused: cancel it first ([`cancel_made_card`]).
#[tauri::command(async)]
fn forget_made_card(model: String, signed_at: u64) -> Result<openhydra_agent::made_cards::MadeCards, String> {
    let _w = CARDS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let own = provider_peer_id();
    let policy = current_policy();
    openhydra_agent::made_cards::forget(&made_cards_path(), &model, signed_at, own.as_deref(), now_unix_ms()).map(|l| with_out_of_date(with_paused(l, &policy), &policy))
}

/// Start a new list of cards made here when the old one can't be read (`made_cards` answered
/// `state: "damaged"` or `"newer"`), after a native question that says what it costs: cards that
/// work as a key made before stop working. The old file is kept beside it. Returns the new list.
#[tauri::command(async)]
fn start_new_made_cards(app: tauri::AppHandle) -> Result<openhydra_agent::made_cards::MadeCards, String> {
    if !native_choice(
        &app,
        "Start a new list of cards?",
        "Your list of cards made on this device can't be read. If you start a new one, cards that work as a key made before stop working, and you can't show or cancel them again. Public and group cards keep working. The old list is kept as a file beside the new one.",
        "Start a new list",
        "Cancel",
    ) {
        return Err(CANCELLED.into());
    }
    let _w = CARDS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    openhydra_agent::made_cards::start_over(&made_cards_path(), now_unix_ms())?;
    Ok(made_cards())
}

/// Whether the app hands out link-preview addresses (`https://openhydra.co/c/<summary>#<card>`) at
/// all. Off, every card is shared as the plain `https://openhydra.co/card#<card>` link. Off since 11
/// Dec 2026 (owner): the website's preview function is parked and won't be deployed. The summary code
/// stays (parked); links of the `/c/` form handed out before still open everywhere.
const CARD_PREVIEW_LINKS: bool = false;

/// What the share sheet needs to build a card's web link (card preview contract 3.2, 3.3).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
struct CardSummaryReply {
    /// The signed summary, the part before the `#`; `None` → use the plain `/card#…` link.
    summary: Option<String>,
    /// Why there is none: `off` (this build hands out plain links), `turned_off` (the person turned
    /// link previews off), `not_made_here` (a card this computer didn't make, or made with another
    /// key), `cant_make` (the summary couldn't be made: shouldn't happen).
    plain_because: Option<&'static str>,
}

fn card_summary_reply(card: Option<&openhydra_agent::Card>, preview: bool, enabled: bool, make: &dyn Fn(&openhydra_agent::Card) -> Result<String, String>) -> CardSummaryReply {
    let plain = |why| CardSummaryReply { summary: None, plain_because: Some(why) };
    if !enabled {
        return plain("off");
    }
    if !preview {
        return plain("turned_off");
    }
    let Some(card) = card else { return plain("not_made_here") };
    match make(card) {
        Ok(s) => CardSummaryReply { summary: Some(s), plain_because: None },
        Err(e) if e.contains("wasn't made with this computer's key") => plain("not_made_here"),
        Err(_) => plain("cant_make"),
    }
}

/// The preview summary of the card this computer made with `signature` (from My cards or an
/// export), made again from the kept card with this computer's key (so cards made before previews
/// existed get one too). `preview: false` (the person's "Show this card in link previews" is off)
/// answers none. Never carries a key: a holder card's link with its key comes from `card_link`, and
/// the page puts the summary before its `#`.
#[tauri::command(async)]
fn card_summary(signature: String, preview: Option<bool>) -> CardSummaryReply {
    let own = provider_peer_id();
    let list = openhydra_agent::made_cards::read(&made_cards_path(), own.as_deref(), now_unix_ms());
    let card = list.cards.iter().map(|c| &c.card).find(|c| c.signature == signature).cloned();
    card_summary_reply(card.as_ref(), preview.unwrap_or(true), CARD_PREVIEW_LINKS, &|c| {
        let bin = agent_binary().ok_or("no agent")?;
        let magnet = c.to_magnet().map_err(|e| e.to_string())?;
        let out = crate::proc::command(&bin)
            .arg("--identity")
            .arg(openhydra_dir().join("desktop-provider.key"))
            .arg("card")
            .arg("summary")
            .arg("--magnet")
            .arg(magnet)
            .output()
            .map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(agent_failure(&out.stderr, "no summary"));
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        openhydra_agent::card_summary::decode_summary(&s).map(|_| s).map_err(|e| e.to_string())
    })
}

/// The share policy as it is on disk (share nothing when it can't be read).
fn current_policy() -> openhydra_agent::SharePolicy {
    openhydra_agent::SharePolicy::load(&share_policy_path()).unwrap_or_else(|_| openhydra_agent::SharePolicy::share_nothing())
}

/// The list with each active holder card whose model isn't shared with card holders now marked
/// `paused` (D9).
fn with_paused(mut list: openhydra_agent::made_cards::MadeCards, policy: &openhydra_agent::SharePolicy) -> openhydra_agent::made_cards::MadeCards {
    use openhydra_agent::share_policy::Scope;
    // A card keeps the name its model had when it was made.
    let now = |m: &str| policy.renamed.get(m).cloned().unwrap_or_else(|| m.to_string());
    list.mark_paused(|m| policy.is_shared(&now(m)) && policy.scope_of(&now(m)) == Scope::Holder);
    list
}

/// This computer's key for holder links (`~/.openhydra/card-links.key`, created on first use).
fn card_links_key_path() -> PathBuf {
    openhydra_agent::made_cards::links_key_path(&made_cards_path())
}

/// Cancel the holder card `id` (its card id, from My cards) for `model`, after a native question
/// that names the model and says it can't be undone. Returns the list after.
#[tauri::command(async)]
fn cancel_made_card(app: tauri::AppHandle, model: String, id: String) -> Result<openhydra_agent::made_cards::MadeCards, String> {
    let model_shown = dialog_text(&model, 80);
    if !native_choice(
        &app,
        "Cancel this card?",
        &format!("Anyone using this card for {model_shown} is refused from now on. Other cards for {model_shown} keep working. This can't be undone."),
        "Cancel card",
        "Keep it",
    ) {
        return Err(CANCELLED.into());
    }
    let _w = CARDS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let policy = current_policy();
    cancel_made_card_at(&made_cards_path(), &id, provider_peer_id().as_deref(), &policy, now_unix_ms()).map(|l| with_out_of_date(l, &policy))
}

fn cancel_made_card_at(
    path: &std::path::Path,
    id: &str,
    own: Option<&str>,
    policy: &openhydra_agent::SharePolicy,
    now_ms: u64,
) -> Result<openhydra_agent::made_cards::MadeCards, String> {
    openhydra_agent::made_cards::cancel(path, id, own, now_ms).map(|(list, _)| with_paused(list, policy))
}

/// The link of the holder card `id`, **with its key**: the only command whose answer carries a
/// card's key (the share sheet's Copy and Show, its QR code, its file). Refused for a cancelled or
/// expired card. Never logged.
#[tauri::command(async)]
fn card_link(id: String) -> Result<String, String> {
    card_link_at(&made_cards_path(), &card_links_key_path(), &id, provider_peer_id().as_deref(), now_unix_ms())
}

fn card_link_at(path: &std::path::Path, key: &std::path::Path, id: &str, own: Option<&str>, now_ms: u64) -> Result<String, String> {
    let link = openhydra_agent::made_cards::holder_link(path, key, id, own, now_ms)?;
    link.to_magnet().map_err(|_| "This card's link couldn't be made.".to_string())
}

/// One holder card's use, as My cards shows it (counted by the provider: D13).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
struct CardUseView {
    /// The card's id as shown (first 8 characters of its key).
    card_id: String,
    /// Requests, all time.
    total: u64,
    /// Requests in the last 7 days.
    week: u64,
    /// `(day, requests)`, day = unix ms / 86,400,000, oldest first (the last 7 days).
    days: Vec<(u64, u64)>,
    /// When last used (unix ms; 0 = never).
    last_used_ms: u64,
    /// Distinct devices (at most 1,000).
    devices: usize,
    /// More than 1,000 devices: show "1,000+".
    devices_over: bool,
}

/// How often each holder card made here was used, by its full key (`card-uses.json`, written by
/// the sharing process at most once a minute and when it stops). Empty when there is no file.
#[tauri::command(async)]
fn card_uses() -> std::collections::BTreeMap<String, CardUseView> {
    card_uses_at(&openhydra_dir().join("card-uses.json"), now_unix_ms())
}

fn card_uses_at(path: &std::path::Path, now_ms: u64) -> std::collections::BTreeMap<String, CardUseView> {
    openhydra_agent::holder_gate::read_uses(path)
        .into_iter()
        .map(|(k, u)| {
            let view = CardUseView {
                card_id: k.chars().take(8).collect(),
                total: u.total,
                week: u.week(now_ms),
                days: u.days.clone(),
                last_used_ms: u.last_used_ms,
                devices: u.devices.len(),
                devices_over: u.devices_over,
            };
            (k, view)
        })
        .collect()
}

/// The provider's holder-card and source-link files (cards-access §2.5, link design §4): every
/// start of sharing passes them (`start_provider_now` is the only place sharing starts).
fn holder_and_source_args(dir: &std::path::Path) -> Vec<String> {
    let path = |n: &str| dir.join(n).to_string_lossy().into_owned();
    vec![
        "--made-cards-file".into(),
        path("made-cards.json"),
        "--card-uses-file".into(),
        path("card-uses.json"),
        "--model-sources-file".into(),
        path("model-sources.json"),
    ]
}

// ── Sources (link design §3.3, §9) ──

/// Where a model's files came from, as the card maker and Model details show it.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
struct ModelSourceView {
    /// The link (`hf:…`, `ollama:…`, `hf-ollama:…`), when one is known or guessed.
    link: Option<String>,
    /// `typed` (the sharer typed it), `local` (found on this computer), `guess` (an LM Studio folder:
    /// goes on a card only when the sharer ticks it) or `none`.
    found: &'static str,
    /// The sentence to show.
    text: String,
}

/// A link in words: `unsloth/gemma-3-4b-it-GGUF on Hugging Face (version a1b2c3d)`, `qwen2.5:0.5b in
/// the Ollama library`.
fn source_words(link: &str) -> String {
    use openhydra_agent::source_link::{parse, SourceKind};
    let Some(l) = parse(link) else { return String::new() };
    match l.kind {
        SourceKind::Hf => {
            let rev = if l.revision.len() == 40 { format!(" (version {})", &l.revision[..7]) } else { String::new() };
            format!("{} on Hugging Face{rev}", l.name)
        }
        SourceKind::HfOllama => format!("{}:{} on Hugging Face", l.name, l.revision),
        SourceKind::Ollama => {
            let name = l.name.strip_prefix("library/").unwrap_or(&l.name);
            format!("{name}:{} in the Ollama library", l.revision)
        }
    }
}

/// [`model_source_view`] of the source kept for `model` in the share policy. Discover keeps one when it
/// adds a model to Ollama, the one the model's name says, or to LM Studio or llama.cpp, which name a
/// model after its repository or file: not called the person's doing.
fn kept_source_view(model: &str, link: &str) -> ModelSourceView {
    let mut v = model_source_view(Some(link), None);
    if kept_by_app(model, link) {
        v.text = format!("From {}. Kept on this device as this model's source; others see it as your statement.", source_words(link));
    }
    v
}

/// Whether the source `link` kept for `model` is one Discover keeps itself (the one the model's name
/// says, or its repository's at `main` for a name made from that repository), not one the person typed.
fn kept_by_app(model: &str, link: &str) -> bool {
    let by_name = model.strip_prefix("hf.co/").and_then(|n| n.rsplit_once(':')).and_then(|(repo, version)| openhydra_agent::discover::source_link(repo, version));
    let of_repo = || {
        let l = openhydra_agent::source_link::parse(link).filter(|l| l.kind == openhydra_agent::source_link::SourceKind::Hf && l.revision == "main")?;
        let repo = l.name.rsplit('/').next()?.to_ascii_lowercase();
        Some(model.rsplit('/').next()?.to_ascii_lowercase().starts_with(repo.strip_suffix("-gguf").unwrap_or(&repo)))
    };
    by_name.as_deref() == Some(link) || of_repo() == Some(true)
}

fn model_source_view(typed: Option<&str>, located: Option<(String, bool)>) -> ModelSourceView {
    if let Some(t) = typed {
        return ModelSourceView { link: Some(t.to_string()), found: "typed", text: format!("From {}. You added this source; others see it as your statement.", source_words(t)) };
    }
    match located {
        Some((l, false)) => ModelSourceView { text: format!("From {}. Found on this device.", source_words(&l)), link: Some(l), found: "local" },
        Some((l, true)) => ModelSourceView {
            // An Ollama model's is read from its name (run 3, 11 Dec), an LM Studio model's from its folder.
            text: format!("Probably from {} ({}).", source_words(&l), if l.starts_with("ollama:") || l.starts_with("hf-ollama:") { "from the model's name: Ollama doesn't record where a model was downloaded from" } else { "from the folder it is in" }),
            link: Some(l),
            found: "guess",
        },
        None => ModelSourceView { link: None, found: "none", text: "Not known. Where this file came from isn't recorded on this device.".into() },
    }
}

/// Where `model`'s files came from: the source the sharer typed (share policy), else what this
/// computer finds asking its own engine (never anyone else), else none.
#[tauri::command(async)]
async fn model_source(model: String) -> ModelSourceView {
    tauri::async_runtime::spawn_blocking(move || {
        let (_, m) = weights_args("", &model);
        let policy = current_policy();
        match policy.source_of(&m) {
            Some(link) => kept_source_view(&m, link),
            None => model_source_view(None, located_link(&m)),
        }
    })
    .await
    .unwrap_or(ModelSourceView { link: None, found: "none", text: "Not known.".into() })
}

/// The `--engine-kind` the sharing process is started with (`auto` for an unknown setting).
fn provider_engine_kind() -> String {
    let s = load_settings();
    engine_args(&s.engine_kind, "")[1].clone()
}

/// The link this computer finds for its own model `model` (and whether it is a guess): from the
/// engine the sharing process serves it with (live run 10 Dec, defect 2: never another engine's
/// file of the same name).
fn located_link(model: &str) -> Option<(String, bool)> {
    let engines = openhydra_agent::detect::detect_engines();
    let listed: Vec<(&str, Vec<String>)> = engines.iter().map(|e| (e.label, e.models.iter().map(|m| m.engine_ref.clone()).collect())).collect();
    let engine = openhydra_agent::model_source::serving_engine(&listed, Some(&provider_engine_kind()), model)?;
    let l = weights_located(&engine, model, false);
    // An Ollama model's source, read from its name, is found only with evidence the files are the
    // published ones (run 3 follow-up): the same rule as the advert and `card export`.
    openhydra_agent::model_source::link_with_evidence(&l, &openhydra_agent::model_source::published_evidence).map(|(l, g)| (l.to_link(), g))
}

/// This computer's fingerprint of its own model `model` (`sha256:<hex>`), when its engine says.
fn local_digest(model: &str) -> Option<String> {
    openhydra_agent::detect::detect_engines()
        .into_iter()
        .flat_map(|e| e.models)
        .find(|m| m.engine_ref == model)
        .map(|m| m.weight_digest)
        .filter(|d| !d.is_empty())
}

/// What `set_model_source` answers (link design §9).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
struct SetSourceReply {
    /// The link now kept (the repository's own spelling of its name), or the found one after a
    /// typed one was removed; `None` when none is known.
    link: Option<String>,
    /// The repository exists and is public; `None` when not checked (no public network, no answer).
    exists: Option<bool>,
    /// This computer's file is in it; `None` when not checked.
    file_in_repo: Option<bool>,
    /// The sentence to show.
    text: String,
}

/// Type (or, with `None` or "", remove) the source of `model`. A typed source is checked with one or
/// two requests to huggingface.co or registry.ollama.ai, only on the public network (never in a
/// private deployment), through the weights check's guarded transport; a repository that doesn't
/// exist or isn't public is refused. Kept in the share policy's `sources`, which the sharing
/// process and `card export` read (a typed link wins over a found one).
#[tauri::command(async)]
async fn set_model_source(state: tauri::State<'_, AppState>, model: String, typed: Option<String>) -> Result<SetSourceReply, String> {
    let public = state.settings.lock().map(|s| s.public_network).unwrap_or(false);
    let (_, m) = weights_args("", &model);
    let _ = &state;
    tauri::async_runtime::spawn_blocking(move || {
        // First the checks, holding no copy of the policy (they can take ~20 s); then, under the
        // policy's lock, read it again and change only this model's source (review 1, M3).
        let digest = if public { local_digest(&m) } else { None };
        let get = openhydra_agent::weights_check::https_transport;
        let (entry, reply) = check_source(&m, typed.as_deref(), public, digest.as_deref(), &get, &|| located_link(&m).map(|(l, _)| l))?;
        let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
        apply_source(&share_policy_path(), &m, entry)?;
        Ok(reply)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Held by every writer of the share policy in this app (and, around each write, the policy's lock
/// file, which the sharing process's remote control also takes): no writer writes back a stale copy
/// over another's change (review 1, M3).
static SHARE_POLICY_WRITE: Mutex<()> = Mutex::new(());

/// Set (`Some`) or remove (`None`) `model`'s typed source in the policy file, under its lock file:
/// a fresh read, one entry changed, written.
fn apply_source(path: &std::path::Path, model: &str, entry: Option<String>) -> Result<(), String> {
    openhydra_agent::SharePolicy::update(path, |p| match entry {
        Some(l) => {
            p.sources.insert(model.to_string(), l);
        }
        None => {
            p.sources.remove(model);
        }
    })
    .map(|_| ())
    .map_err(|e| format!("Couldn't save the source: {e}"))
}

/// The checks of [`set_model_source`] (no policy, no file): what to keep (`Some(link)`, or `None` to
/// remove the typed source) and the answer. Testable with any transport.
fn check_source(
    model: &str,
    typed: Option<&str>,
    public_network: bool,
    digest: Option<&str>,
    get: &openhydra_agent::weights_check::Transport,
    found: &dyn Fn() -> Option<String>,
) -> Result<(Option<String>, SetSourceReply), String> {
    let _ = model;
    let typed = typed.map(str::trim).filter(|t| !t.is_empty());
    let Some(t) = typed else {
        let link = found();
        let text = match &link {
            Some(l) => format!("The source you typed was removed. From {}, found on this device.", source_words(l)),
            None => "The source you typed was removed.".into(),
        };
        return Ok((None, SetSourceReply { link, exists: None, file_in_repo: None, text }));
    };
    let link = openhydra_agent::model_source::parse_typed(t).ok_or_else(|| {
        "That isn't a source. Type a Hugging Face repository (org/repo) or an Ollama model name (name:tag).".to_string()
    })?;
    let check = if public_network {
        openhydra_agent::model_source::check_typed(&link, digest, get)
    } else {
        openhydra_agent::model_source::SourceCheck { link: link.to_link(), exists: None, file_in_repo: None }
    };
    if check.exists == Some(false) {
        return Err(format!("{} wasn't found, or isn't public. Check the name and try again.", source_words(&link.to_link())));
    }
    let text = match (public_network, check.exists, check.file_in_repo) {
        (false, _, _) => "Saved. This device isn't on the public network, so the source wasn't checked. Others see it as your statement.".to_string(),
        (_, None, _) => "Saved, but the source couldn't be checked now. Others see it as your statement.".to_string(),
        (_, _, Some(true)) => "Your file is in this repository.".to_string(),
        (_, _, Some(false)) => "Your file isn't in this repository. It will be shown as your statement.".to_string(),
        (_, _, None) => "The repository exists. Others see it as your statement.".to_string(),
    };
    Ok((Some(check.link.clone()), SetSourceReply { link: Some(check.link), exists: check.exists, file_in_repo: check.file_in_repo, text }))
}

// ── Role state (one per supervised child) ──

#[derive(Debug, Default, Clone, Serialize)]
struct RoleStatus {
    running: bool,
    pid: Option<u32>,
    /// libp2p peer id, from the agent's "node up — libp2p=…" line.
    peer_id: Option<String>,
    /// Provider: the "auto-detected N engine(s): …" summary line.
    engines: Option<String>,
    /// Provider: models in the latest (re-)announce.
    announced: Option<u64>,
    /// Provider: it has made its first announcement pass (its "serving inbound requests" line,
    /// printed after that pass, which publishes its share view). Until then `/status/share` is the
    /// agent's empty default, not its policy ([`SERVING_LINE`], [`status_snapshot`]'s `share_known`).
    listed: bool,
    /// Relay reservations accepted since start (needs RUST_LOG network=info).
    relays: u64,
    /// Exit description if the child died on its own (crash visibility).
    exited: Option<String>,
    /// Provider: asked to stop while answers were in flight. It takes no new requests, finishes
    /// those, then exits by itself (sharing scheduler, stage 1).
    stopping: bool,
    /// The `public_network` setting this role was started with: Settings shows a pending restart
    /// while the saved one differs (review 2026-10-14, M2).
    started_public_network: Option<bool>,
    /// Gateway: whether it was started with tokenizer downloads on.
    started_tokenizer_downloads: Option<bool>,
    /// Gateway: it couldn't start because another program holds a port it needs, and no leftover
    /// helper of this app was holding it: the sentence that says so ([`port_busy_sentence`]).
    port_busy: Option<String>,
    /// Provider: it ended without sharing because its engine needs the person first (a stopped
    /// system service, Linux), as the helper said with its own exit status and marker line
    /// ([`not_started_view`]). The Share screen shows it (12 Dec 2026, after the Linux run).
    engine_not_started: Option<NotStartedView>,
}

/// `get_state().provider.status.engine_not_started`: why sharing ended before it started, and what
/// the person does. `reason`: `service_stopped` | `port_taken`; `engine`: its name (Ollama), "" for a
/// taken port; `text`: plain words;
/// `command`: the one command that fixes it, shown apart to copy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct NotStartedView {
    reason: &'static str,
    engine: String,
    text: String,
    command: Option<String>,
}

/// Whether a helper that isn't running ended because its engine needs the person: its exit status
/// is [`openhydra_agent::engine_service::EXIT_CODE`] and its marker line is among its kept lines
/// (no free text is read). Looked at on every read, so it is filled in once the line arrives.
fn not_started_view(running: bool, last_exit: Option<i32>, logs: &VecDeque<String>) -> Option<NotStartedView> {
    if running || last_exit != Some(openhydra_agent::engine_service::EXIT_CODE) {
        return None;
    }
    let why = openhydra_agent::engine_service::NotStarted::in_lines(logs.iter().map(String::as_str))?;
    Some(NotStartedView { reason: why.reason(), engine: why.engine().to_string(), text: why.text(), command: why.command() })
}

/// Sharing ended because another program holds the port it listens on (Windows run 17 Dec 2026: an
/// engine that a version before this one started kept it, and the screen said only "You're not
/// sharing").
fn port_taken_view(running: bool, last_exit: Option<i32>, logs: &VecDeque<String>) -> Option<NotStartedView> {
    if running || last_exit != Some(openhydra_agent::addr_in_use::EXIT_CODE) {
        return None;
    }
    let addr = exit_in_use(false, false, last_exit, logs).flatten();
    let port = addr.as_deref().and_then(|a| a.rsplit_once(':')).map_or_else(|| "a port".to_string(), |(_, p)| format!("port {p}"));
    Some(NotStartedView {
        reason: "port_taken",
        engine: String::new(),
        text: format!("Another program on this device is using {port}, which sharing needs. It may be an engine: quit LM Studio and Ollama, then press Try again. If that doesn't help, restart this device."),
        command: None,
    })
}

struct Role {
    child: Option<Child>,
    status: RoleStatus,
    logs: VecDeque<String>,
    /// This role's slot in the signal-safe pid registry.
    pid_slot: &'static AtomicU32,
    /// The network flags it was started with ([`restart_args`]), for `get_state().network_restart`.
    started_args: Option<Vec<std::ffi::OsString>>,
    /// The exit status of its last agent, once reaped (`None` while one runs or none has ended).
    last_exit: Option<i32>,
    /// A start of this role is spawning its agent now ([`start_role`]): another start does nothing.
    starting: bool,
}

impl Role {
    fn new(pid_slot: &'static AtomicU32) -> Self {
        Self { child: None, status: RoleStatus::default(), logs: VecDeque::new(), pid_slot, started_args: None, last_exit: None, starting: false }
    }

    /// Reap a finished child, folding its exit status into the visible state.
    fn reap(&mut self) {
        if let Some(child) = &mut self.child {
            if let Ok(Some(exit)) = child.try_wait() {
                // Asked to stop and gone once its answers finished: a stop, not a crash.
                let stopped = std::mem::take(&mut self.status.stopping);
                self.status.running = false;
                self.status.pid = None;
                self.status.exited = (!stopped).then(|| format!("exited: {exit}"));
                self.last_exit = exit.code();
                self.child = None;
                registry_set(self.pid_slot, 0);
            }
        }
    }

    /// Take its agent out to be stopped ([`stop_agents`], with no lock held), marking it stopped.
    fn take_child(&mut self) -> Option<Child> {
        let child = self.child.take();
        self.status.running = false;
        self.status.stopping = false;
        self.status.pid = None;
        registry_set(self.pid_slot, 0);
        child
    }
}

/// How long stopping agents have to tell the network they are leaving (#19) before they are killed.
/// Measured 11 Dec 2026 (macOS, loopback): an idle provider or a gateway publishes its departure at
/// once and exits after its 0.8 s flush, about 1 s after the signal (a provider asked over its status
/// API first, as "Stop sharing" and Quit do, the same); before that day's fix an idle provider stopped
/// by SIGTERM alone took 2.9–3.05 s and was killed here. Since the second change that day every stop
/// asks over the status API first, the gateway's and the start-up sweep's included, so a helper tells
/// the network and exits by itself well inside this grace where no signal can be sent (Windows) too.
const STOP_GRACE: std::time::Duration = std::time::Duration::from_millis(2500);

/// How one helper is stopped, once it was (or couldn't be) asked over its status API to leave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StopPlan {
    /// Send it SIGTERM.
    #[cfg_attr(not(unix), allow(dead_code))]
    signal: bool,
    /// Wait up to [`STOP_GRACE`] for it to exit by itself before it is killed; otherwise it is killed
    /// at once (nothing would make it leave by itself).
    wait: bool,
}

/// The plan for a helper, platform-independent so it is tested everywhere: `can_signal` (Unix), and
/// `asked` (it agreed over its status API to leave now). Unix: SIGTERM, also after an ask (a SIGTERM
/// after the status API's stop is still a first signal, not "exit at once"), then the grace. Windows,
/// where no signal can be sent: the grace only for a helper that agreed to leave; one that couldn't be
/// asked (an older agent, or not answering) is terminated at once rather than waited for in vain
/// (11 Dec 2026, second change: Quit waited the whole grace for the gateway, which was never asked).
fn stop_plan(can_signal: bool, asked: bool) -> StopPlan {
    StopPlan { signal: can_signal, wait: can_signal || asked }
}

/// Stop agents taken out of their roles ([`Role::take_child`]), each with whether it agreed over its
/// status API to leave now ([`ask_provider_to_leave_now`], [`ask_gateway_to_leave_now`]): signalled
/// where that can be done, all at once, then killed when [`STOP_GRACE`] runs out ([`stop_plan`]).
/// Called with no role lock held: it waits, and the log pump and the window's state reads take those
/// locks (review 19 Nov: holding one froze the window for the wait).
fn stop_agents_each(children: impl IntoIterator<Item = (Child, bool)>) {
    let mut waited = Vec::new();
    for (mut child, asked) in children {
        let plan = stop_plan(cfg!(unix), asked);
        #[cfg(unix)]
        if plan.signal {
            unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
        }
        if plan.wait {
            waited.push(child);
        } else {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    let until = std::time::Instant::now() + STOP_GRACE;
    while std::time::Instant::now() < until && waited.iter_mut().any(|c| matches!(c.try_wait(), Ok(None))) {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    for child in &mut waited {
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// Stop the gateway taken out of its role: asked over its status API to leave now (it tells the
/// network and exits by itself, also where no signal can be sent), then stopped as any agent.
fn stop_gateway_agent(child: Option<Child>) {
    let asked = child.is_some() && ask_gateway_to_leave_now();
    stop_agents_each(child.map(|c| (c, asked)));
}

struct AppState {
    provider: Arc<Mutex<Role>>,
    gateway: Arc<Mutex<Role>>,
    settings: Mutex<Settings>,
    /// Set true when this launch auto-resumed sharing — drives the one-time "Resuming your shared
    /// models…" notice (with a "Don't resume" opt-out) in the UI. Transient, not persisted.
    resumed_on_launch: std::sync::atomic::AtomicBool,
    /// Set true by the share-policy self-heal (a corrupt file was backed up + reset to a safe
    /// default). Surfaced once via `get_state` (read-and-clear) so the UI can toast the user that
    /// their sharing selection was reset. Transient, not persisted.
    share_policy_reset: std::sync::atomic::AtomicBool,
    /// Set true when a schedule file that couldn't be used was set aside and replaced by the
    /// default one; surfaced once, like `share_policy_reset`.
    schedule_reset: std::sync::atomic::AtomicBool,
    /// What the user approved in a native dialog this session for global announcement (see
    /// `global_exposure`), so one action asks once: a policy save and the start that follows it
    /// don't both ask. In memory only: a new session asks again before page-started sharing.
    global_approval: Mutex<GlobalExposure>,
}

// ── Log ingestion: strip ANSI, ring-buffer, parse status out of known lines ──

/// Strip ANSI SGR escape sequences (`ESC [ … m`) from tracing's colored output.
fn strip_ansi(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            // Skip until the terminating alphabetic byte of the CSI sequence.
            if chars.peek() == Some(&'[') {
                for c2 in chars.by_ref() {
                    if c2.is_ascii_alphabetic() {
                        break;
                    }
                }
                continue;
            }
            continue;
        }
        out.push(c);
    }
    out
}

/// Parse the number right after `prefix` in `line` (e.g. "announced 6 model(s)").
fn number_after(line: &str, prefix: &str) -> Option<u64> {
    let rest = &line[line.find(prefix)? + prefix.len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// What the provider prints once its first announcement pass is done, whatever it announced (none
/// while paused, only private models, or an engine with none): `agent/src/main.rs › run_provider`.
const SERVING_LINE: &str = "openhydra-agent: serving inbound requests";

/// Fold one agent log line into the role's status. Pure → unit-tested.
fn absorb_line(status: &mut RoleStatus, line: &str) {
    if line.contains(SERVING_LINE) {
        status.listed = true;
    }
    if let Some(i) = line.find("node up — libp2p=") {
        let rest = &line[i + "node up — libp2p=".len()..];
        status.peer_id = Some(rest.split_whitespace().next().unwrap_or("").to_string());
    } else if let Some(i) = line.find("auto-detected ") {
        status.engines = Some(line[i..].trim().to_string());
    } else if line.contains("re-announced ") {
        if let Some(n) = number_after(line, "re-announced ") {
            status.announced = Some(n);
        }
    } else if line.contains("announced ") && line.contains(" model") {
        if let Some(n) = number_after(line, "announced ") {
            status.announced = Some(n);
        }
    } else if line.contains("relay reservation accepted") {
        status.relays += 1;
    }
}

/// Pump one child output stream into the role's ring buffer + status, until EOF.
fn pump(stream: impl std::io::Read + Send + 'static, role: Arc<Mutex<Role>>) {
    std::thread::spawn(move || {
        let reader = std::io::BufReader::new(stream);
        for line in reader.lines() {
            let Ok(raw) = line else { break };
            let line = strip_ansi(&raw);
            if line.trim().is_empty() {
                continue;
            }
            // Contract 3: every kept line starts with a time. The helper's tracing lines carry
            // their own (UTC); its plain status lines get the moment they arrived.
            let line = clock::stamp(line, unix_ms());
            if let Ok(mut role) = role.lock() {
                absorb_line(&mut role.status, &line);
                if role.logs.len() >= LOG_CAP {
                    role.logs.pop_front();
                }
                role.logs.push_back(line);
            }
        }
    });
}

// ── Agent binary resolution: bundled sidecar first, dev tree fallback ──

/// The `openhydra-agent` binary to supervise. In a bundle, Tauri places the sidecar
/// next to the app executable (e.g. `Contents/MacOS/`); in dev, walk up from the exe
/// to find the repo's `target/release` build.
fn agent_binary() -> Option<PathBuf> {
    let name = if cfg!(windows) { "openhydra-agent.exe" } else { "openhydra-agent" };
    let exe = std::env::current_exe().ok()?;
    let exe_dir = exe.parent()?.to_path_buf();
    let bundled = exe_dir.join(name);
    if bundled.is_file() {
        return Some(bundled);
    }
    let mut dir = exe_dir;
    for _ in 0..6 {
        for sub in [format!("target/release/{name}"), format!("release/{name}"), name.to_string()] {
            let cand = dir.join(sub);
            if cand.is_file() {
                return Some(cand);
            }
        }
        dir = dir.parent()?.to_path_buf();
    }
    None
}

/// Bootstrap peers built into this build: release builds set `OPENHYDRA_DEFAULT_BOOTSTRAPS` (comma
/// or whitespace separated multiaddrs) at compile time, so the addresses live in CI configuration,
/// not in tracked code. Dev builds have none and rely on mDNS or the user's own list.
fn builtin_bootstraps() -> Vec<String> {
    parse_bootstrap_list(option_env!("OPENHYDRA_DEFAULT_BOOTSTRAPS").unwrap_or(""))
}

fn parse_bootstrap_list(raw: &str) -> Vec<String> {
    raw.split(|c: char| c == ',' || c.is_whitespace())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

/// The bootstraps a role dials: the built-in ones plus the user's extras, without duplicates.
fn effective_bootstraps(settings: &Settings) -> Vec<String> {
    // A private deployment (public network off) uses only the user's own bootstraps.
    let mut out = if settings.public_network { builtin_bootstraps() } else { Vec::new() };
    for b in settings.bootstraps.iter().map(|b| b.trim()).filter(|b| !b.is_empty()) {
        if !out.iter().any(|x| x == b) {
            out.push(b.to_string());
        }
    }
    out
}

/// Which update checks the page may run (the check itself is the updater plugin's, run by the page).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct UpdateChecks {
    /// The background check at start and every hour.
    automatic: bool,
    /// "Check now".
    manual: bool,
    /// Plain words when either is off.
    why_not: Option<String>,
}

/// The automatic check follows its setting and "Check now" always works, in a private deployment too
/// (owner, 11 Dec 2026: the update check is the one connection a private deployment makes to
/// dl.openhydra.co, and Settings says so).
fn update_checks(s: &Settings) -> UpdateChecks {
    if !s.auto_update_check {
        return UpdateChecks { automatic: false, manual: true, why_not: Some("Automatic checks are off. Use Check now to look for a new version.".into()) };
    }
    UpdateChecks { automatic: true, manual: true, why_not: None }
}

/// Whether the gateway downloads tokenizers from Hugging Face: the public network's setting, or the
/// private deployment's (off unless turned on).
fn tokenizer_downloads_on(settings: &Settings) -> bool {
    if settings.public_network {
        settings.tokenizer_downloads
    } else {
        settings.private_tokenizer_downloads
    }
}

/// `--self-provider-addr` for the app's provider on `port`, on loopback: the provider listens on
/// every interface, and loopback needs no LAN discovery (nor, on macOS, the Local Network
/// permission). TCP only: the provider always listens on it, and a stopped provider refuses a TCP
/// dial at once (a QUIC dial would wait out its handshake timeout).
fn self_provider_addr_args(port: u16) -> Vec<String> {
    vec!["--self-provider-addr".into(), format!("/ip4/127.0.0.1/tcp/{port}")]
}

/// The gateway's W4 flags: no tokenizer downloads from Hugging Face unless they are on (off by
/// default in a private deployment), and in a private deployment no fetch of the signed tokenizer
/// list from dl.openhydra.co either: the gateway uses the list built into this release (review
/// 2026-10-14, M1).
fn tokenizer_args(settings: &Settings) -> Vec<String> {
    let mut out = Vec::new();
    if !tokenizer_downloads_on(settings) {
        out.push("--no-tokenizer-downloads".to_string());
    }
    if !settings.public_network {
        out.extend(["--tokenizer-index-url".to_string(), "off".to_string()]);
    }
    out
}

/// The agents' `--public-relays`: decided from the bootstraps on the public network (the built-in
/// ones are OpenHydra's), never in a private deployment. With no bootstrap at all (a build without
/// built-in ones and none added in Settings) it is "off" too: given none, the agent would otherwise
/// fall back on OpenHydra's production bootstraps by itself (`default_bootstraps`), while Settings
/// tells the user that only computers on the local network are found.
fn public_relays_arg(settings: &Settings) -> &'static str {
    if settings.public_network && !effective_bootstraps(settings).is_empty() { "auto" } else { "off" }
}

/// Review 7 Dec (A3): which saved bootstraps are OpenHydra's (`is_openhydra_bootstrap`: the Settings
/// count, and the ones offered for removal when the public network is turned off) counts those of the
/// signed bootstrap list too, as the agents do: the list kept at `cache` if it verifies against
/// `pinned`, else the one built into this release. Nothing is fetched; once, at start.
fn know_listed_openhydra_bootstraps(cache: &std::path::Path, pinned: &str) -> Option<u64> {
    openhydra_agent::bootstrap_list::keep_away_from_known(openhydra_agent::bootstrap_list::load_cached(cache, pinned), pinned)
}

/// `start_provider`'s refusal when the user hasn't confirmed what they share yet.
const NOT_CONFIRMED: &str = "choose what to share first";

// ── Native confirmations ──
// Actions that widen what this machine exposes (publishing models to everyone, admitting a swarm
// member, pointing the node at other peers or endpoints, …) are confirmed in an OS dialog drawn
// outside the webview. A page can call the command, but only a person can answer the dialog, so even
// script that got into the page can't take these actions on its own.

/// The error a command returns when the user declines its native dialog.
const CANCELLED: &str = "Cancelled";

/// Text from the page or a file, made safe to quote in a dialog: one line, no control characters,
/// at most `max` characters (so it can't impersonate the dialog's own wording).
fn dialog_text(s: &str, max: usize) -> String {
    // Review 8 Dec (#9): line and paragraph separators and bidirectional controls too, so a remote
    // label can't draw a line of its own ("Device code: …") or reorder the dialog's text.
    let breaks = |c: char| matches!(c, '\u{2028}' | '\u{2029}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{200E}' | '\u{200F}' | '\u{061C}');
    let one_line: String = s.chars().filter(|c| !breaks(*c)).map(|c| if c.is_control() { ' ' } else { c }).collect();
    let t = one_line.trim();
    if t.chars().count() > max {
        format!("{}…", t.chars().take(max).collect::<String>())
    } else {
        t.to_string()
    }
}

/// Ask the user in a native dialog; true only if they press `ok`. Blocks until answered, so it must
/// not run on the main thread: callers are `#[tauri::command(async)]` or run in spawn_blocking.
fn native_confirm(app: &tauri::AppHandle, title: &str, message: &str, ok: &str) -> bool {
    native_choice(app, title, message, ok, "Cancel")
}

/// [`native_confirm`] with its own label for the other button (when it isn't "cancel the change").
fn native_choice(app: &tauri::AppHandle, title: &str, message: &str, ok: &str, other: &str) -> bool {
    let mut d = app
        .dialog()
        .message(message)
        .title(title)
        .kind(MessageDialogKind::Warning)
        .buttons(MessageDialogButtons::OkCancelCustom(ok.to_string(), other.to_string()));
    if let Some(w) = app.get_webview_window("main") {
        // In front of another program's window (LM Studio's service opens some on Windows, and the
        // question stayed behind one, run of 17 Dec 2026).
        let _ = w.set_focus();
        d = d.parent(&w);
    }
    d.blocking_show()
}

/// What a share policy announces to everyone: `all` = every shared model (including ones added
/// later), plus the models announced globally by name.
#[derive(Debug, Default, Clone, PartialEq)]
struct GlobalExposure {
    all: bool,
    models: std::collections::BTreeSet<String>,
}

fn global_exposure(p: &openhydra_agent::SharePolicy) -> GlobalExposure {
    use openhydra_agent::share_policy::Scope;
    let all = p.mode == openhydra_agent::ShareMode::All
        && p.default_scope == Scope::Global
        && p.default_global_consent.is_some();
    let models = p
        .models
        .iter()
        .chain(p.scopes.keys())
        .chain(p.global_consent.keys())
        .filter(|m| p.announce_globally(m))
        .cloned()
        .collect();
    GlobalExposure { all, models }
}

/// What `next` exposes that `prev` doesn't (empty when nothing widens).
fn exposure_beyond(next: &GlobalExposure, prev: &GlobalExposure) -> GlobalExposure {
    GlobalExposure {
        all: next.all && !prev.all,
        models: next.models.difference(&prev.models).cloned().collect(),
    }
}

impl GlobalExposure {
    fn is_empty(&self) -> bool {
        !self.all && self.models.is_empty()
    }
    fn absorb(&mut self, more: &GlobalExposure) {
        self.all |= more.all;
        self.models.extend(more.models.iter().cloned());
    }
    /// Forget approvals for what `now` no longer shares with everyone.
    fn keep_within(&mut self, now: &GlobalExposure) {
        self.all &= now.all;
        self.models.retain(|m| now.models.contains(m));
    }
    /// "every model you share (including ones you add later)" and/or a short list of names.
    fn describe(&self) -> String {
        let mut names: Vec<String> = self.models.iter().take(8).map(|m| dialog_text(m, 80)).collect();
        if self.models.len() > 8 {
            names.push(format!("and {} more", self.models.len() - 8));
        }
        match (self.all, names.is_empty()) {
            (true, true) => "every model you share, including ones you add later".to_string(),
            (true, false) => format!("every model you share, including ones you add later ({})", names.join(", ")),
            (false, _) => names.join(", "),
        }
    }
}

/// The global-publish dialog: true if the user agrees to announce `what` to everyone.
fn confirm_global(app: &tauri::AppHandle, what: &GlobalExposure, starting: bool, public_network: bool) -> bool {
    let head = if starting { "Start sharing?" } else { "Share with everyone?" };
    // "Everyone" is the network this node is on: OpenHydra's public one, or a private deployment.
    let who = if public_network { "Anyone on the OpenHydra network" } else { "Anyone on your private deployment" };
    let msg = format!(
        "{who} will be able to discover and send requests to: {}.\n\n\
         Your device serves those requests. Your prompts, files and identity are not shared. You can \
         stop sharing, or make a model private, at any time.",
        what.describe()
    );
    native_confirm(app, head, &msg, if starting { "Start sharing" } else { "Share with everyone" })
}

/// Whether the provider accepts `--prompt-scoring auto` for this engine kind: auto-detect and the
/// engines with their own scoring API do; Ollama and LM Studio need the side-scorer next to the
/// agent; Exo and ComfyUI can't be scored (the agent refuses to start with the flag).
fn scoring_supported(kind: &str, side_scorer_present: bool) -> bool {
    match kind.trim() {
        "vllm" | "sglang" | "llama-cpp" => true,
        "ollama" | "lm-studio" => side_scorer_present,
        "exo" | "comfyui" => false,
        _ => true, // auto
    }
}

/// The engine kinds the provider accepts for `--engine-kind` (besides `auto`).
const ENGINE_KINDS: &[&str] = &["ollama", "vllm", "sglang", "lm-studio", "llama-cpp", "exo", "comfyui"];

/// Provider flags for the chosen engine: nothing for `auto` (the agent's default), else
/// `--engine-kind <kind>` and, when set, `--engine <url>`. An unknown kind falls back to `auto`.
fn engine_args(kind: &str, endpoint: &str) -> Vec<String> {
    let kind = kind.trim();
    if !ENGINE_KINDS.contains(&kind) {
        return vec!["--engine-kind".into(), "auto".into()];
    }
    let mut out = vec!["--engine-kind".into(), kind.into()];
    let endpoint = endpoint.trim();
    if !endpoint.is_empty() {
        out.extend(["--engine".into(), endpoint.into()]);
    }
    out
}

/// The app's two long-running helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Helper {
    /// Sharing: `provide`, on [`PROVIDER_PORT`].
    Provider,
    /// The local API: `serve`, on [`GATEWAY_PORT`].
    Gateway,
}

impl Helper {
    fn identity_file(self) -> &'static str {
        match self {
            Helper::Provider => "desktop-provider.key",
            Helper::Gateway => "desktop-consumer.key",
        }
    }
    fn ports(self) -> (u16, u16) {
        match self {
            Helper::Provider => (PROVIDER_PORT, PROVIDER_STATUS_PORT),
            Helper::Gateway => (GATEWAY_PORT, GATEWAY_STATUS_PORT),
        }
    }
}

/// The agent's default `--reannounce-secs`: not passed when the setting is this.
const DEFAULT_REANNOUNCE_SECS: u64 = 120;

/// `--no-openhydra-relays` when OpenHydra's relays are turned off on the public network (a private
/// deployment keeps away from every OpenHydra peer already).
fn openhydra_relays_args(settings: &Settings) -> Vec<std::ffi::OsString> {
    if settings.public_network && !settings.openhydra_relays {
        vec!["--no-openhydra-relays".into()]
    } else {
        Vec::new()
    }
}

/// A private deployment's own flags (none on the public network): its network name and key, and
/// with `fences` the peer allowlists.
fn private_deployment_args(settings: &Settings, fences: bool) -> Vec<std::ffi::OsString> {
    let mut out: Vec<std::ffi::OsString> = Vec::new();
    if settings.public_network {
        return out;
    }
    let name = settings.network_id.trim();
    if !name.is_empty() {
        out.extend(["--network-id".into(), name.into()]);
    }
    let key = settings.network_key_file.trim();
    if !key.is_empty() {
        out.extend(["--private-network-key-file".into(), key.into()]);
    }
    if fences {
        let allow = settings.allow_peers_file.trim();
        if !allow.is_empty() {
            out.extend(["--allow-peers-file".into(), allow.into()]);
        }
        if settings.allow_swarm_peers {
            out.push("--allow-swarm-peers".into());
        }
    }
    out
}

/// The network flags of the short-lived agent the app runs to reach another computer (Publish on
/// the rig): how to find and join the network, without listening or the allowlists.
fn oneshot_network_args(settings: &Settings) -> Vec<std::ffi::OsString> {
    let mut out: Vec<std::ffi::OsString> = Vec::new();
    for b in effective_bootstraps(settings) {
        out.extend(["--bootstrap".into(), b.into()]);
    }
    out.extend(["--public-relays".into(), public_relays_arg(settings).into()]);
    if !settings.lan_discovery {
        out.push("--no-mdns".into());
    }
    out.extend(openhydra_relays_args(settings));
    out.extend(private_deployment_args(settings, false));
    out
}

/// Sharing's `provide` flag for the re-announce interval (none at the agent's default).
fn reannounce_args(settings: &Settings) -> Vec<String> {
    if settings.reannounce_secs == DEFAULT_REANNOUNCE_SECS {
        return Vec::new();
    }
    vec!["--reannounce-secs".into(), settings.reannounce_secs.to_string()]
}

/// What a running helper is compared with to tell whether saved network settings wait for a
/// restart: its global flags, sharing's re-announce interval, and the local API's public-network
/// flags (tokenizer downloads and list).
fn restart_args(helper: Helper, settings: &Settings) -> Vec<std::ffi::OsString> {
    let mut out = role_args(helper, &openhydra_dir().join(helper.identity_file()), settings);
    let sub = match helper {
        Helper::Provider => reannounce_args(settings),
        Helper::Gateway => tokenizer_args(settings),
    };
    out.extend(sub.into_iter().map(Into::into));
    out
}

/// A helper's global flags (before its subcommand), each value its own argument: its identity, where
/// it listens, its status endpoint and the network settings.
fn role_args(helper: Helper, identity: &std::path::Path, settings: &Settings) -> Vec<std::ffi::OsString> {
    let (listen_port, status_port) = helper.ports();
    let mut out: Vec<std::ffi::OsString> = vec![
        "--identity".into(),
        identity.into(),
        "--listen".into(),
        format!("/ip4/0.0.0.0/tcp/{listen_port}").into(),
        "--listen".into(),
        format!("/ip4/0.0.0.0/udp/{listen_port}/quic-v1").into(),
    ];
    // Hole-punch plan work item F: IPv6 too, TCP and QUIC on the same port (only temporary addresses
    // are announced; an IPv6 listen that fails leaves the helper on IPv4). Off: IPv4 only, as before.
    let v6 = v6_listen_addrs(helper, settings);
    for a in &v6 {
        out.extend(["--listen".into(), a.into()]);
    }
    // Decision 12 (amended 20 Dec): a personal device announces only its temporary IPv6 addresses
    // (none where the system has them off), never its stable one. Always, for both helpers (it
    // changes nothing with work item F off).
    out.push("--ipv6-temporary-only".into());
    out.extend([
        // P1: read-only introspection endpoint the app polls, loopback + bearer token.
        "--status-bind".into(),
        format!("127.0.0.1:{status_port}").into(),
    ]);
    for b in effective_bootstraps(settings) {
        out.extend(["--bootstrap".into(), b.into()]);
    }
    out.extend(["--public-relays".into(), public_relays_arg(settings).into()]);
    // Computers the user blocked on the Network screen (a missing file is no list).
    out.extend(["--block-peers-file".into(), blocked_peers_path().into()]);
    if !settings.lan_discovery {
        out.push("--no-mdns".into());
    }
    // SL14: the switch is hidden until community relays ship (no other node can find a peer relay
    // yet), so a setting saved by an earlier version, which can't be turned off now, is ignored.
    if settings.peer_relay && PEER_RELAY_SWITCH_SHOWN {
        out.push("--peer-relay".into());
    }
    if helper == Helper::Provider {
        // An extra address the helper already listens on (work item F's IPv6 ones) isn't given twice.
        for a in settings.listen_extra.iter().map(|a| a.trim()).filter(|a| !a.is_empty() && !v6.iter().any(|v| v == a)) {
            out.extend(["--listen".into(), a.into()]);
        }
        let pcp = settings.pcp_gateway.trim();
        if !pcp.is_empty() {
            out.extend(["--pcp-gateway".into(), pcp.into()]);
        }
    }
    if settings.connection_reversal {
        out.push("--connection-reversal".into());
    }
    out.extend(punch_args(&settings.punch).into_iter().map(Into::into));
    out.extend(openhydra_relays_args(settings));
    out.extend(private_deployment_args(settings, true));
    out
}

/// Work item F (hole-punch plan, phase 4): the IPv6 listen addresses of a helper, the same port as
/// its IPv4 ones, TCP and QUIC; none with `punch.ipv6` off or the kill switch on.
fn v6_listen_addrs(helper: Helper, settings: &Settings) -> Vec<String> {
    if !settings.punch.ipv6 || settings.punch.legacy {
        return Vec::new();
    }
    let (port, _) = helper.ports();
    vec![format!("/ip6/::/tcp/{port}"), format!("/ip6/::/udp/{port}/quic-v1")]
}

/// What a start of a helper did ([`start_role`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Start {
    /// A new agent was spawned.
    Started,
    /// One of this role runs, or is being spawned by another start: nothing was spawned and the
    /// running one is untouched (12 Dec 2026: the backend refuses a second start).
    AlreadyRunning,
}

/// Spawn one agent role and wire its output pumps. Global flags before the subcommand
/// (clap requirement), pinned identity per role, distinct listen port. A role that already runs (or
/// is being started) is left as it is ([`start_role`]).
fn spawn_role(role: &Arc<Mutex<Role>>, helper: Helper, settings: &Settings, subcommand: &[String]) -> Result<Start, String> {
    let status = RoleStatus {
        started_public_network: Some(settings.public_network),
        started_tokenizer_downloads: Some(tokenizer_downloads_on(settings)),
        ..Default::default()
    };
    start_role(role, status, restart_args(helper, settings), || {
        let bin = agent_binary().ok_or_else(|| {
            "openhydra-agent binary not found (bundle is missing its sidecar, or no \
             target/release build in dev)"
                .to_string()
        })?;
        let dir = openhydra_dir();
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;

        let mut cmd = crate::proc::command(&bin);
        cmd.args(role_args(helper, &dir.join(helper.identity_file()), settings));
        cmd.args(subcommand)
            // #4: quiet by default (essential status lines are eprintln!, not RUST_LOG-gated, so
            // this never breaks the status views), the hole-punch outcome lines kept; verbose opt-in
            // raises to info/debug.
            .env("RUST_LOG", helper_log_filter(settings.verbose_logs))
            .env("OPENHYDRA_STATUS_TOKEN", status_token())
            // The helper exits by itself once this app is no longer its parent (it quit, crashed or
            // was killed): no helper lives on holding the ports (live run 11 Dec).
            .env("OPENHYDRA_EXIT_WITH_PARENT", std::process::id().to_string())
            .env_remove("OPENHYDRA_API_KEY")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        // The gateway requires the local key (passed in its environment, never on its command line,
        // which other local users can read).
        if subcommand.first().map(String::as_str) == Some("serve") {
            if let Some(key) = gateway_api_key() {
                cmd.env("OPENHYDRA_API_KEY", key);
            }
        }
        let child = cmd.spawn().map_err(|e| format!("spawn {}: {e}", bin.display()))?;
        // Windows: the agent ends with the app however the app ends (see `winjob`).
        #[cfg(windows)]
        crate::winjob::adopt(&child);
        Ok(child)
    })
}

/// Clears [`Role::starting`] if a start ends without installing its agent (an error, a panic).
struct StartReservation<'a> {
    role: &'a Arc<Mutex<Role>>,
    armed: bool,
}

impl Drop for StartReservation<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.role.lock().unwrap_or_else(|e| e.into_inner()).starting = false;
        }
    }
}

/// Start a role's agent with `spawn`, at most one at a time (12 Dec 2026: the backend refuses a
/// second start). Under the role's lock a finished agent is reaped, then one that runs, or that
/// another start is spawning ([`Role::starting`]), means [`Start::AlreadyRunning`]: nothing is
/// spawned, the running one is untouched (its status and kept lines too). Otherwise the start is
/// reserved in the same lock (so two starts at once can't both see none), the lock is let go while
/// the agent spawns (that can take seconds on Windows, and the window reads the role meanwhile),
/// and the agent is installed with `status` (running and its pid filled in) and `started_args`.
/// Stopping and restarting are unchanged: they take the agent out first ([`Role::take_child`]), so
/// the start that follows finds none.
fn start_role(
    role: &Arc<Mutex<Role>>,
    status: RoleStatus,
    started_args: Vec<std::ffi::OsString>,
    spawn: impl FnOnce() -> Result<Child, String>,
) -> Result<Start, String> {
    {
        let mut guard = role.lock().unwrap_or_else(|e| e.into_inner());
        guard.reap();
        if guard.child.is_some() || guard.starting {
            return Ok(Start::AlreadyRunning);
        }
        guard.starting = true;
    }
    let mut reservation = StartReservation { role, armed: true };
    let mut child = spawn()?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let mut guard = role.lock().unwrap_or_else(|e| e.into_inner());
    registry_set(guard.pid_slot, child.id());
    guard.status = RoleStatus { running: true, pid: Some(child.id()), ..status };
    guard.logs.clear();
    guard.last_exit = None;
    guard.started_args = Some(started_args);
    guard.child = Some(child);
    guard.starting = false;
    reservation.armed = false;
    drop(guard);

    if let Some(s) = stderr {
        pump(s, Arc::clone(role));
    }
    if let Some(s) = stdout {
        pump(s, Arc::clone(role));
    }
    Ok(Start::Started)
}

// ── IPC commands ──

#[derive(Serialize)]
struct RoleView {
    status: RoleStatus,
    logs: Vec<String>,
}

#[derive(Serialize)]
struct FullState {
    provider: RoleView,
    gateway: RoleView,
    settings: Settings,
    /// Keeping this computer awake while it shares (sharing scheduler, stage 1).
    keep_awake: KeepAwakeView,
    agent_found: bool,
    gateway_url: String,
    /// True on the launch that auto-resumed sharing — the UI shows a one-time "Resuming…" notice.
    resumed_on_launch: bool,
    /// One-shot: the share policy was corrupt and self-healed to a safe default this poll — the UI
    /// toasts the user once that their sharing selection was reset. Read-and-cleared here.
    share_policy_reset: bool,
    /// One-shot: the schedule file couldn't be used, was set aside, and the default one is in force.
    schedule_reset: bool,
    /// How many bootstrap peers this build has built in (release builds; 0 in dev).
    builtin_bootstraps: usize,
    /// How many of the user's own bootstraps are OpenHydra's public ones (a private deployment
    /// doesn't use them; Settings says so).
    openhydra_bootstraps_listed: usize,
    /// Which update checks the page may run.
    updates: UpdateChecks,
    /// Which running helpers wait for a restart to use the saved network settings.
    network_restart: NetworkRestart,
    /// This process's own arguments hold a link with a card's key (Windows, Linux: the app was
    /// started by that link), whatever happened to the card since: the page shows the restart line
    /// whenever this is true (review C3). Always `false` on macOS.
    card_key_in_args: bool,
    /// The settings file couldn't be read at start: the sentence to show (the app started in its
    /// most private state, the file kept). `null` normally.
    settings_unreadable: Option<String>,
}

/// `get_state().network_restart`: a helper runs with network settings other than the saved ones.
#[derive(Debug, Default, Serialize, PartialEq, Eq)]
struct NetworkRestart {
    gateway: bool,
    sharing: bool,
}

/// Whether `role` runs (and isn't finishing its last answers) with other network flags than
/// `settings` give it now.
fn waits_for_restart(role: &Arc<Mutex<Role>>, helper: Helper, settings: &Settings) -> bool {
    let mut guard = role.lock().unwrap_or_else(|e| e.into_inner());
    guard.reap();
    started_with_other_args(&guard, &restart_args(helper, settings))
}

fn started_with_other_args(role: &Role, now: &[std::ffi::OsString]) -> bool {
    role.status.running && !role.status.stopping && role.started_args.as_deref().is_some_and(|a| a != now)
}

fn network_restart(state: &AppState, settings: &Settings) -> NetworkRestart {
    NetworkRestart {
        gateway: waits_for_restart(&state.gateway, Helper::Gateway, settings),
        sharing: waits_for_restart(&state.provider, Helper::Provider, settings),
    }
}

fn view(role: &Arc<Mutex<Role>>) -> RoleView {
    let mut guard = role.lock().expect("role lock");
    guard.reap();
    let mut status = guard.status.clone();
    status.engine_not_started = not_started_view(status.running, guard.last_exit, &guard.logs).or_else(|| port_taken_view(status.running, guard.last_exit, &guard.logs));
    RoleView {
        status,
        logs: guard.logs.iter().rev().take(200).rev().cloned().collect(),
    }
}

// Off the main thread (live test 7 Dec, finding A): it can wait on files, a lock or a program.
#[tauri::command(async)]
fn get_state(state: tauri::State<'_, AppState>) -> FullState {
    full_state(&state)
}

thread_local! {
    /// Tests: slow probes run on this thread (hardware, engines, identity).
    #[cfg(test)]
    static SLOW_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count a slow probe (tests check the first state runs none).
fn note_slow_probe() {
    #[cfg(test)]
    SLOW_PROBES.with(|c| c.set(c.get() + 1));
}

/// The page's state: the saved settings and what is already in memory, nothing slow (Windows confirm
/// run 11 Dec: settings took ~12 s to appear; slow facts come later through the page's refreshes).
fn full_state(state: &AppState) -> FullState {
    let settings = state.settings.lock().expect("settings lock").clone();
    let gateway_url = format!("http://127.0.0.1:{}/v1", settings.gateway_port);
    let openhydra_bootstraps_listed = settings.bootstraps.iter().filter(|b| openhydra_agent::is_openhydra_bootstrap(b)).count();
    let updates = update_checks(&settings);
    let network_restart = network_restart(state, &settings);
    FullState {
        provider: view(&state.provider),
        gateway: view(&state.gateway),
        settings,
        keep_awake: keep_awake_view(),
        agent_found: agent_binary().is_some(),
        gateway_url,
        resumed_on_launch: state.resumed_on_launch.load(std::sync::atomic::Ordering::Relaxed),
        // Read-and-clear (swap) so the reset toast fires exactly once per heal, unlike the
        // session-sticky `resumed_on_launch` load above.
        share_policy_reset: state.share_policy_reset.swap(false, std::sync::atomic::Ordering::Relaxed),
        schedule_reset: state.schedule_reset.swap(false, std::sync::atomic::Ordering::Relaxed),
        builtin_bootstraps: builtin_bootstraps().len(),
        openhydra_bootstraps_listed,
        updates,
        network_restart,
        card_key_in_args: cold_launch_had_key(),
        settings_unreadable: settings_unreadable(),
    }
}

/// Open a link from a chat answer in the default browser. Only http(s) and mailto links, passed as a
/// single argument (no shell), so an answer can't make the app run or open anything else.
// Off the main thread: an opener (xdg-open on Linux) may wait for the program it starts, which
// would freeze the window until it exits (ADVERSARIAL item 14).
#[tauri::command(async)]
fn open_external(url: String) -> Result<(), String> {
    let u = url.trim();
    let lower = u.to_ascii_lowercase();
    if !(lower.starts_with("https://") || lower.starts_with("http://") || lower.starts_with("mailto:")) || u.chars().any(char::is_control) {
        return Err("only web and email links can be opened".into());
    }
    #[cfg(target_os = "macos")]
    let r = crate::proc::command("open").arg(u).status();
    #[cfg(target_os = "windows")]
    let r = crate::proc::command("rundll32").args(["url.dll,FileProtocolHandler", u]).status();
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let r = crate::proc::command("xdg-open").arg(u).status();
    r.map(|_| ()).map_err(|e| e.to_string())
}

/// The user confirmed what they share in the Share dialog: later starts no longer ask.
#[tauri::command]
fn confirm_sharing(state: tauri::State<'_, AppState>) -> Result<(), String> {
    confirm_sharing_now(&state)
}

/// [`start_provider`]'s first check: refused ([`NOT_CONFIRMED`]) when sharing was never confirmed and
/// this call doesn't confirm it; else whether the agreement is still to be recorded (once any native
/// sheet is accepted).
fn sharing_agreement(confirmed: bool, confirm_sharing: Option<bool>) -> Result<bool, String> {
    match (confirmed, confirm_sharing.unwrap_or(false)) {
        (true, _) => Ok(false),
        (false, true) => Ok(true),
        (false, false) => Err(NOT_CONFIRMED.into()),
    }
}

/// Record that the user confirmed what they share ([`confirm_sharing`], and [`start_provider`] with
/// `confirm_sharing` once its sheet is accepted). No write when already recorded.
fn confirm_sharing_now(state: &AppState) -> Result<(), String> {
    let mut s = state.settings.lock().map_err(|e| e.to_string())?;
    if !s.sharing_confirmed {
        s.sharing_confirmed = true;
        store_settings(&s)?;
    }
    Ok(())
}

/// One of this app's two identities: the key file (under ~/.openhydra) and its libp2p peer id.
#[derive(Serialize)]
struct IdentityView {
    key_file: String,
    peer_id: Option<String>,
}

/// The app's identities for Settings › Identity: the provider key (sharing) and the consumer key
/// (chatting, swarm membership). Shown with the real file names instead of a generic path.
// Off the main thread (live test 7 Dec, finding A): it can wait on files, a lock or a program.
#[tauri::command(async)]
fn identity_info() -> std::collections::BTreeMap<&'static str, IdentityView> {
    let mut out = std::collections::BTreeMap::new();
    for (role, file) in [("sharing", "desktop-provider.key"), ("chat", "desktop-consumer.key")] {
        out.insert(role, IdentityView {
            key_file: format!("~/.openhydra/{file}"),
            peer_id: peer_id_of(file),
        });
    }
    out
}

/// Whether [`reveal_path`] may show `p` (canonical): a file inside ~/.openhydra (`root`, when it
/// exists), or a log file [`export_logs`] saved in this run.
fn may_reveal(p: &std::path::Path, root: Option<&std::path::Path>, exported: &[PathBuf]) -> bool {
    root.is_some_and(|r| p.starts_with(r)) || exported.iter().any(|e| e == p)
}

/// Show a file the app wrote (e.g. an exported log) in the OS file manager. Only paths inside
/// ~/.openhydra, and log files saved by [`export_logs`] in this run, are accepted, so the UI can't be
/// used to open arbitrary locations.
// Off the main thread: an opener (xdg-open on Linux) may wait for the program it starts, which
// would freeze the window until it exits (ADVERSARIAL item 14).
#[tauri::command(async)]
fn reveal_path(path: String) -> Result<(), String> {
    let p = std::path::Path::new(&path).canonicalize().map_err(|e| e.to_string())?;
    let root = openhydra_dir().canonicalize().ok();
    let exported = EXPORTED_LOGS.lock().map(|e| e.clone()).unwrap_or_default();
    if !may_reveal(&p, root.as_deref(), &exported) {
        return Err("only files OpenHydra wrote can be shown".into());
    }
    #[cfg(target_os = "macos")]
    let r = crate::proc::command("open").arg("-R").arg(&p).status();
    #[cfg(target_os = "windows")]
    let r = {
        // canonicalize gives a `\\?\C:\…` path, which Explorer doesn't accept.
        let shown = p.display().to_string();
        let shown = shown.strip_prefix(r"\\?\").unwrap_or(&shown).to_string();
        crate::proc::command("explorer").arg(format!("/select,{shown}")).status()
    };
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let r = crate::proc::command("xdg-open").arg(p.parent().unwrap_or(&p)).status();
    r.map(|_| ()).map_err(|e| e.to_string())
}

/// Persist whether the user is sharing, so a restart can resume it (the provider is a child process
/// killed on quit/update, so intent must live in settings, not just the process). No-op if unchanged.
fn set_sharing_enabled(state: &tauri::State<'_, AppState>, on: bool) {
    if let Ok(mut s) = state.settings.lock() {
        if s.sharing_enabled != on {
            s.sharing_enabled = on;
            let _ = store_settings(&s);
        }
    }
}

/// Start sharing from the app window. Models announced to everyone that the user hasn't approved
/// in a native dialog this session are confirmed first (the tray and resume-on-launch use
/// [`start_provider_now`] directly: those are the user's own OS-level actions).
///
/// `confirm_sharing` (contract 4, left-over B1 of the live test): the first share, from the Share
/// dialog. The user's agreement (`sharing_confirmed`) is recorded only once the native "Start
/// sharing?" sheet is accepted, or when none is needed; on Cancel the settings stay exactly as they
/// were. Without it, sharing must already be confirmed ([`confirm_sharing`] first, the old order).
#[tauri::command(async)]
fn start_provider(app: tauri::AppHandle, state: tauri::State<'_, AppState>, confirm_sharing: Option<bool>) -> Result<(), String> {
    let confirmed = state.settings.lock().map_err(|e| e.to_string())?.sharing_confirmed;
    let record_agreement = sharing_agreement(confirmed, confirm_sharing)?;
    let policy = openhydra_agent::SharePolicy::load(&share_policy_path())
        .unwrap_or_else(|_| openhydra_agent::SharePolicy::share_nothing());
    let approved = state.global_approval.lock().map(|a| a.clone()).unwrap_or_default();
    let unapproved = exposure_beyond(&global_exposure(&with_decision_models(policy.clone())), &approved);
    if !unapproved.is_empty() {
        let public = state.settings.lock().map(|s| s.public_network).unwrap_or(true);
        if !confirm_global(&app, &unapproved, true, public) {
            return Err(CANCELLED.into());
        }
        if let Ok(mut a) = state.global_approval.lock() {
            a.absorb(&unapproved);
        }
    }
    // Only now, with any sheet accepted: a Cancel above returned before anything was written.
    if record_agreement {
        confirm_sharing_now(&state)?;
    }
    let _one_at_a_time = PROVIDER_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    // Already sharing (a second press, a press while the tray or resume-at-launch started it): Ok,
    // nothing new is started.
    start_provider_now(state).map(|_| ())
}

/// Restart sharing (to apply saved settings): the same sharing, so no new consent. A restart widens
/// nothing; a wider audience (joining the public network) is confirmed when it is saved.
#[tauri::command(async)]
fn restart_provider(state: tauri::State<'_, AppState>) -> Result<(), String> {
    // One start, stop or restart at a time: a Stop pressed mid-restart isn't undone, and two
    // restarts at once don't start two providers (second review 2026-10-19).
    let _one_at_a_time = PROVIDER_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    if !state.provider.lock().map(|r| r.status.running && !r.status.stopping).unwrap_or(false) {
        return Err("not sharing".into());
    }
    stop_provider_at_once(&state);
    start_provider_now(state).map(|_| ())
}

/// Held while sharing starts, stops or restarts ([`restart_provider`]).
static PROVIDER_LIFECYCLE: Mutex<()> = Mutex::new(());

/// Start sharing, the one place it starts (the page's button, the tray, resume-at-launch, a restart,
/// applying network settings), each under [`PROVIDER_LIFECYCLE`]. A sharing helper that already runs
/// is left as it is: [`Start::AlreadyRunning`], nothing spawned ([`start_role`] decides that under
/// the role's lock; the read below only saves rebuilding the command line for it).
fn start_provider_now(state: tauri::State<'_, AppState>) -> Result<Start, String> {
    let settings = state.settings.lock().map_err(|e| e.to_string())?.clone();
    // Sharing starts only after the user has confirmed what they share (the Share dialog), whatever
    // asks for it — the in-app button, the tray menu. Resume-on-launch counts as confirmed.
    if !settings.sharing_confirmed {
        return Err(NOT_CONFIRMED.into());
    }
    {
        let mut role = state.provider.lock().unwrap_or_else(|e| e.into_inner());
        role.reap();
        // Stopping, with answers still being given: it can't be started again until it has gone.
        if role.status.stopping {
            return Err("Sharing is finishing its last answers. Start it again once they are done, or stop it now first.".into());
        }
        if role.child.is_some() || role.starting {
            set_sharing_enabled(&state, true);
            return Ok(Start::AlreadyRunning);
        }
    }
    let mut sub = vec!["provide".to_string()];
    sub.extend(reannounce_args(&settings));
    // The sharing schedule and its rules: the provider enforces the file and re-reads it on change.
    // Someone who shared before this version keeps sharing as before (rules unticked) the first
    // time the file is written.
    let schedule = ensure_valid_schedule_at(&schedule_path(), settings.sharing_enabled, &state.schedule_reset);
    sub.push("--schedule-file".into());
    sub.push(schedule.to_string_lossy().into_owned());
    // What this computer asks for its models (prices.json): the provider answers price questions
    // from it and re-reads it when it changes. A file it can't use is set aside first, so a slip in
    // a hand edit never stops sharing.
    sub.push("--prices-file".into());
    sub.push(usable_prices_at(&prices_path()).to_string_lossy().into_owned());
    // Payment channels: be paid for priced answers through them.
    sub.extend(channel_args(&settings.channels, true));
    // A pause the user made outlives a restart of the app or of sharing.
    if let Some(until) = kept_pause(&state) {
        sub.push("--paused-until-ms".into());
        sub.push(until.to_string());
    }
    sub.extend(engine_args(&settings.engine_kind, &settings.engine_endpoint));
    if settings.engine_autostart {
        sub.push("--engine-autostart".into());
    }
    if settings.authenticity_checks {
        // The same lookup the agent does (it runs next to this binary): the GGUF scorer only where
        // this CPU can run it, or the MLX scorer.
        use openhydra_agent::side_scorer::{cpu_runs_gguf_scorer, locate_scorer, MLX_SCORER_BIN, SCORER_BIN};
        let scorer_next_to_agent = (locate_scorer(None, SCORER_BIN).is_some() && cpu_runs_gguf_scorer())
            || locate_scorer(None, MLX_SCORER_BIN).is_some();
        if scoring_supported(&settings.engine_kind, scorer_next_to_agent) {
            sub.push("--prompt-scoring".into());
            sub.push("auto".into());
        } else {
            eprintln!("openhydra: authenticity checks aren't available for engine '{}'; sharing without them", settings.engine_kind);
        }
    }
    // Persist the receipt ledger + take-side credit across restarts. Own redb file: redb is
    // single-writer per process, so the gateway role uses a separate file (gateway-ledger.redb).
    sub.push("--db".into());
    sub.push(openhydra_dir().join("provider-ledger.redb").to_string_lossy().into_owned());
    // Per-model share policy: a hot-reloaded file, so toggling a model in the UI applies to the
    // running provider without a restart (see `save_share_policy`). Migrates the legacy
    // `settings.shared_models` on first run, and self-heals a corrupt file (→ share-nothing) before
    // launch so the provider never starts against a bad policy.
    let policy_path = ensure_valid_share_policy(&settings, &state.share_policy_reset);
    sub.push("--share-policy-file".into());
    sub.push(policy_path.to_string_lossy().into_owned());
    // Holder cards made here, their use counts, and the source links found on this computer.
    sub.extend(holder_and_source_args(&openhydra_dir()));
    // M4-base: gate Private-scope models on swarm membership (owner-side authorizer reads this dir).
    sub.push("--swarms-dir".into());
    sub.push(swarms_dir().to_string_lossy().into_owned());
    // Our own gateway runs under the consumer key: it never settles with our provider (a
    // self-serve), so a provider that charges must not hold that against it.
    if let Some(id) = peer_id_of("desktop-consumer.key") {
        sub.push("--self-consumer".into());
        sub.push(id);
    }
    let started = spawn_role(&state.provider, Helper::Provider, &settings, &sub)?;
    set_sharing_enabled(&state, true); // remember intent so a restart resumes sharing
    Ok(started)
}

/// Persist the share policy (called by the UI when the user toggles a model or the master switch).
/// Written atomically; the running provider **hot-reloads it within ~1s — no restart**. Also mirrors
/// into `settings.shared_models` for one-release downgrade safety.
#[tauri::command(async)]
fn save_share_policy(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
    policy: serde_json::Value,
    choice: Option<openhydra_agent::share_policy::ShareChoice>,
) -> Result<(), String> {
    // One save at a time in this app, from the read below to the write (review 1, M3).
    let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
    let file = policy_before(&share_policy_path())?;
    // An agreement to share an uncensored model with everyone that the file doesn't hold yet is only
    // a request from the page: it is recorded below, after this app's own question is answered.
    let mut policy = page_policy(policy, &file)?;
    // While a model is added to LM Studio, every model new to this computer is shared with nobody
    // for the moment (`hold_new`). The questions are about what the save shares once that ends, so
    // they are decided without it; a model the person names in this save is known from now on, and
    // shared at once (17 Dec 2026: otherwise it went public at the end of the hold, unasked).
    let choice = choice.unwrap_or_default();
    let hold = file.hold_new.clone().map(|mut known| {
        known.extend(named_in_save(&policy, &file, &choice));
        known
    });
    let prev = openhydra_agent::SharePolicy { hold_new: None, ..file.clone() };
    policy.hold_new = None;
    // 12 Dec 2026: a model's audience never widens silently. A scope the page left out keeps the
    // file's; a wider audience the user didn't choose in this action is refused, before any question.
    guard_share_widening(&mut policy, &prev, &choice)?;
    // D23: a holder model with no group gets the "no group" binding; any other model loses it.
    policy.normalize_holder_bindings();
    let asked_uncensored = new_uncensored_agreements(&mut policy, &prev);
    // Models newly shared with card holders: asked about once, here, whether sharing runs or not (an
    // uncensored one is asked about by the uncensored question instead, D10).
    let new_holders: Vec<String> = new_holder_models(&policy, &prev).into_iter().filter(|m| !asked_uncensored.contains(m)).collect();
    if !new_holders.is_empty() && !confirm_holder(&app, &new_holders) {
        return Err(CANCELLED.into());
    }
    let mut agreed = policy.clone();
    let now = now_unix_ms();
    for m in &asked_uncensored {
        agreed.uncensored_consent.insert(m.clone(), now);
    }
    // Publishing more to everyone takes effect at once while sharing runs: ask now. When sharing is
    // off, the policy is inert and `start_provider` asks before anything is announced (except an
    // uncensored model, asked about here whatever the state).
    let running = state.provider.lock().map(|r| r.status.running).unwrap_or(false);
    let here: std::collections::BTreeSet<String> = LOCAL_MODELS.lock().map(|m| m.1.keys().cloned().collect()).unwrap_or_default();
    let widened = widened_exposure(&agreed, &file, &here);
    if !asked_uncensored.is_empty() || (running && !widened.is_empty()) {
        let public = state.settings.lock().map(|s| s.public_network).unwrap_or(true);
        let yes = if asked_uncensored.is_empty() {
            confirm_global(&app, &widened, false, public)
        } else {
            let holder = asked_uncensored.iter().all(|m| agreed.written_scope(m) == openhydra_agent::share_policy::Scope::Holder);
            confirm_uncensored(&app, &asked_uncensored, running.then_some(&widened), public, holder)
        };
        if !yes {
            return Err(CANCELLED.into());
        }
        // What the user just agreed to announce isn't asked about again when sharing starts.
        let approved = if running {
            widened.clone()
        } else {
            GlobalExposure { all: false, models: widened.models.iter().filter(|m| asked_uncensored.contains(m)).cloned().collect() }
        };
        if let Ok(mut a) = state.global_approval.lock() {
            a.absorb(&approved);
        }
        policy = agreed;
    }
    if policy.allow_remote_publish && !prev.allow_remote_publish
        && !native_confirm(
            &app,
            "Allow remote publishing?",
            "Devices you've given a control credential in your groups will be able to make your shared models public (announced to everyone).",
            "Allow",
        )
    {
        return Err(CANCELLED.into());
    }
    policy.hold_new = hold;
    // Only over the file the questions were asked about: the sharing process may have written it
    // meanwhile (another device made a model private), and that must not be undone (17 Dec 2026).
    persist_share_policy_over(&state, &policy, Some(&file))?;
    // What is no longer shared with everyone loses this session's approval: making it public again
    // later asks again, also when sharing starts (12 Dec 2026).
    if let Ok(mut a) = state.global_approval.lock() {
        a.keep_within(&global_exposure(&openhydra_agent::SharePolicy { hold_new: None, ..policy.clone() }));
    }
    // A model that stopped being shared with everyone: its automatic file read stops.
    WEIGHTS_CHECKER.hasher().cancel_unshared(&|_, m| policy.announce_globally(m));
    Ok(())
}

/// The whole policy as a page sent it (17 Dec 2026: every save from the Share screen deleted the
/// models' sources). The sources are always the file's (`prev`): only `set_model_source` and Discover
/// change them. So is any other field the page left out, not its default (remote publishing: allowed;
/// a consent: gone). Except those the file itself leaves out when they are empty (groups, teams, the
/// agreements about uncensored models): a policy read, changed and sent back has none of them then.
fn page_policy(mut sent: serde_json::Value, prev: &openhydra_agent::SharePolicy) -> Result<openhydra_agent::SharePolicy, String> {
    let fields = sent.as_object_mut().ok_or("the sharing choices aren't readable")?;
    if let serde_json::Value::Object(file) = serde_json::to_value(prev).map_err(|e| e.to_string())? {
        let always = serde_json::to_value(openhydra_agent::SharePolicy::share_nothing()).map_err(|e| e.to_string())?;
        for (k, v) in file.into_iter().filter(|(k, _)| always.get(k).is_some()) {
            fields.entry(k).or_insert(v);
        }
    }
    let mut policy: openhydra_agent::SharePolicy = serde_json::from_value(sent).map_err(|e| e.to_string())?;
    policy.sources = prev.sources.clone();
    // Nor does it know of a model being added now.
    policy.hold_new = prev.hold_new.clone();
    policy.renamed = prev.renamed.clone();
    // A page's copy from before LM Studio renamed a model (the one put back after "Start sharing?"
    // is declined) has its choices under the old name: they go with the model (17 Dec 2026).
    policy.follow_renames();
    // What the page was shown for a model's versions ([`read_share_policy`]) isn't a choice.
    policy.drop_shown_versions(prev);
    Ok(policy)
}

/// The models a page's save names: those it chose a scope for, and those it shares or scopes
/// differently from the file.
fn named_in_save(policy: &openhydra_agent::SharePolicy, file: &openhydra_agent::SharePolicy, choice: &openhydra_agent::share_policy::ShareChoice) -> std::collections::BTreeSet<String> {
    let mut named: std::collections::BTreeSet<String> = choice.models.keys().cloned().collect();
    named.extend(policy.models.difference(&file.models).cloned());
    named.extend(policy.scopes.iter().filter(|(m, s)| file.scopes.get(*m) != Some(*s)).map(|(m, _)| m.clone()));
    named
}

/// The policy a change starts from: the file's, or share-nothing when there is none or it is corrupt.
/// One that is there but can't be read just now is an error: writing then would lose what it holds.
fn policy_before(path: &std::path::Path) -> Result<openhydra_agent::SharePolicy, String> {
    use std::io::ErrorKind;
    match openhydra_agent::SharePolicy::load(path) {
        Ok(p) => Ok(p),
        Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::InvalidData) => Ok(openhydra_agent::SharePolicy::share_nothing()),
        Err(e) => Err(format!("Your sharing choices couldn't be read, so nothing was changed: {e}")),
    }
}

/// Share nothing, and keep where the models came from: that isn't a sharing choice.
fn reset_policy(prev: &openhydra_agent::SharePolicy) -> openhydra_agent::SharePolicy {
    openhydra_agent::SharePolicy { sources: prev.sources.clone(), ..openhydra_agent::SharePolicy::share_nothing() }
}

/// 12 Dec 2026, "a model's audience never widens silently": `policy` (the whole file, from the page)
/// keeps the scope `prev` (the file) has for every still-shared model it leaves out, and is refused
/// when it lets more people use a model (a narrower scope → a wider one, or a model newly shared
/// with everyone) that `choice` doesn't name with that scope.
fn guard_share_widening(
    policy: &mut openhydra_agent::SharePolicy,
    prev: &openhydra_agent::SharePolicy,
    choice: &openhydra_agent::share_policy::ShareChoice,
) -> Result<(), String> {
    let carried = policy.carry_unchanged_scopes(prev);
    if !carried.is_empty() {
        eprintln!("openhydra: share policy save left out the scope of {carried:?}; kept the scope they had");
    }
    let wider = policy.unchosen_widening(prev, choice);
    if wider.is_empty() {
        return Ok(());
    }
    eprintln!("openhydra: refused a share policy save that widened {wider:?} without the user choosing it");
    let names: Vec<String> = wider
        .iter()
        .take(4)
        .map(|m| if m == "*" { "every model you share".to_string() } else { dialog_text(m, 80) })
        .collect();
    Err(format!(
        "Not saved: this would let more people use {} than you chose. Nothing changed. Choose who can use it under “Who can use it”.",
        names.join(", ")
    ))
}

/// The agreements to share an uncensored model with everyone that `policy` (from the page) has and
/// `prev` (the file) hasn't: removed from `policy`, and returned when they are worth asking about (a
/// name the rule calls uncensored, shared, with everyone). The ones the file already holds keep the
/// file's time; dropping one is always allowed.
fn new_uncensored_agreements(policy: &mut openhydra_agent::SharePolicy, prev: &openhydra_agent::SharePolicy) -> Vec<String> {
    use openhydra_agent::share_policy::{is_uncensored_name, Scope};
    let mut wanted: Vec<String> = policy.uncensored_consent.keys().filter(|m| !prev.uncensored_consent.contains_key(*m)).cloned().collect();
    policy.uncensored_consent = policy
        .uncensored_consent
        .keys()
        .filter_map(|m| prev.uncensored_consent.get(m).map(|t| (m.clone(), *t)))
        .collect();
    // 17 Dec 2026: a model only its source names as uncensored (llama.cpp and LM Studio may name it
    // after its file): the page can't tell, so the question is asked when its reach is set.
    let reach = |p: &openhydra_agent::SharePolicy, m: &str| p.is_shared(m).then(|| p.written_scope(m));
    wanted.extend(
        policy
            .scopes
            .keys()
            .filter(|m| !is_uncensored_name(m) && policy.named_uncensored(m) && !policy.uncensored_consent.contains_key(*m) && reach(policy, m) != reach(prev, m) && !wanted.contains(*m))
            .cloned()
            .collect::<Vec<_>>(),
    );
    wanted
        .into_iter()
        .filter(|m| policy.named_uncensored(m) && policy.is_shared(m) && matches!(policy.written_scope(m), Scope::Global | Scope::Holder))
        .collect()
}

/// The models `policy` shares with card holders that `prev` (the file) didn't: asked about once
/// (cards-access 4.2, `confirm_holder`).
fn new_holder_models(policy: &openhydra_agent::SharePolicy, prev: &openhydra_agent::SharePolicy) -> Vec<String> {
    use openhydra_agent::share_policy::Scope;
    let holder = |p: &openhydra_agent::SharePolicy, m: &str| p.is_shared(m) && p.written_scope(m) == Scope::Holder;
    policy.scopes.keys().filter(|m| holder(policy, m) && !holder(prev, m)).cloned().collect()
}

/// The question before models are shared with card holders (cards-access 8.1): true when the user
/// agrees.
fn confirm_holder(app: &tauri::AppHandle, models: &[String]) -> bool {
    let (title, body) = holder_question(models);
    native_confirm(app, &title, &body, "Allow card holders")
}

fn holder_question(models: &[String]) -> (String, String) {
    let names: Vec<String> = models.iter().take(8).map(|m| dialog_text(m, 80)).collect();
    let names = names.join(", ");
    (
        format!("Let card holders use {names}?"),
        format!(
            "People you send a card to will be able to send requests to {names}. They run on this device and come from your internet address. \
             The model isn't listed on the network. You can cancel any card, or stop sharing, at any time."
        ),
    )
}

/// The question before an uncensored model is shared with everyone (and, while sharing runs, what
/// else the same save makes public): true when the user agrees.
fn confirm_uncensored(app: &tauri::AppHandle, models: &[String], also: Option<&GlobalExposure>, public_network: bool, holder: bool) -> bool {
    let (title, ok) = if holder { ("Let card holders use an uncensored model?", "Allow card holders") } else { ("Share an uncensored model with everyone?", "Share with everyone") };
    native_confirm(app, title, &uncensored_question(models, also, public_network, holder), ok)
}

fn uncensored_question(models: &[String], also: Option<&GlobalExposure>, public_network: bool, holder: bool) -> String {
    let names: Vec<String> = models.iter().take(8).map(|m| dialog_text(m, 80)).collect();
    let one = models.len() == 1;
    let who = if holder {
        "Anyone who holds a card for it"
    } else if public_network {
        "Anyone on the OpenHydra network"
    } else {
        "Anyone on your private deployment"
    };
    let mut msg = format!(
        "{} {} named as uncensored or abliterated. Such a model has had its refusals removed, so it answers requests the original model declines.\n\n\
         {who} will be able to send {} requests. They run on this device and come from your internet address, and you are responsible for following the law where you live. You can make it private again at any time.",
        names.join(", "),
        if one { "is" } else { "are" },
        if one { "it" } else { "them" },
    );
    if let Some(also) = also {
        let mut rest = also.clone();
        rest.models.retain(|m| !models.contains(m));
        if !rest.is_empty() {
            msg.push_str(&format!("\n\nAlso shared with everyone: {}.", rest.describe()));
        }
    }
    msg
}

/// Share models › "…" › Delete (8 Dec): why `model` can't be deleted from its engine now, or `None`.
/// `engine` is the label of the running engine that has it (none: not found). Only Ollama has a
/// delete call; a model that is shared, also through "Share everything", must be switched off first.
fn deletion_refusal(policy: &openhydra_agent::SharePolicy, model: &str, engine: Option<&str>) -> Option<String> {
    let Some(label) = engine else {
        return Some(format!("{} isn't in an engine that is running now. Start its engine, or rescan.", dialog_text(model, 80)));
    };
    if let Some(why) = engine_cannot_delete(label) {
        return Some(why.to_string());
    }
    if policy.is_shared(model) {
        return Some(if policy.mode == openhydra_agent::ShareMode::All {
            "“Share everything” is on, so this model is shared. Turn “Share everything” off and switch the model off first.".into()
        } else {
            "This model is shared. Switch it off first, then delete it.".into()
        });
    }
    None
}

/// Why an engine's models can't be deleted from the app, or `None` for one that can (Ollama, through
/// its `DELETE /api/delete`). The others have no delete call the app could use.
fn engine_cannot_delete(label: &str) -> Option<&'static str> {
    match label {
        "ollama" => None,
        "lm-studio" => Some("LM Studio has no way to delete a model from another app. Delete it in LM Studio, under My Models."),
        "llama.cpp" | "llama-cpp" => Some("llama.cpp serves the file it was started with. Stop it, then delete the file yourself."),
        "vllm" | "sglang" => Some("This engine serves the model it was started with and can't delete it. Its files are in your Hugging Face cache."),
        "exo" => Some("OpenHydra can't delete a model from Exo. Remove it in Exo itself."),
        "comfyui" => Some("ComfyUI keeps its models as files in its models folder. Delete the file there."),
        _ => Some("This engine has no way to delete a model from here."),
    }
}

/// Share models › "…" › Delete: delete a model from its engine (Ollama only). Refused while the model
/// is shared ([`deletion_refusal`], checked again after the question, as it may have been shared
/// meanwhile), and only after this app's own question naming the model, its engine and its size.
/// The page's own confirmation is not enough. The engine is probed and called on a blocking thread.
#[tauri::command]
async fn delete_engine_model(app: tauri::AppHandle, model: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || delete_engine_model_blocking(&app, &model))
        .await
        .map_err(|e| e.to_string())?
}

fn delete_engine_model_blocking(app: &tauri::AppHandle, model: &str) -> Result<(), String> {
    let policy = || openhydra_agent::SharePolicy::load(&share_policy_path()).unwrap_or_else(|_| openhydra_agent::SharePolicy::share_nothing());
    let engines = openhydra_agent::detect::detect_engines();
    let found = engines
        .iter()
        .find_map(|e| e.models.iter().find(|m| m.engine_ref == model).map(|m| (e.label, e.url, m.size_bytes)));
    if let Some(why) = deletion_refusal(&policy(), model, found.map(|f| f.0)) {
        return Err(why);
    }
    let Some((label, url, size)) = found else { return Err("not found".into()) };
    let size = if size > 0 { format!(" ({:.1} GB)", size as f64 / 1_073_741_824.0) } else { String::new() };
    let msg = format!(
        "{}{size} will be deleted from Ollama on this device. This can't be undone: to use it again, you download it again.",
        dialog_text(model, 80)
    );
    if !native_confirm(app, "Delete this model?", &msg, "Delete") {
        return Err(CANCELLED.into());
    }
    if let Some(why) = deletion_refusal(&policy(), model, Some(label)) {
        return Err(why);
    }
    let http = openhydra_agent::http::ReqwestClient::new().map_err(|e| e.to_string())?;
    openhydra_agent::adapters::ollama::OllamaAdapter::new(url, http)
        .delete_model(model)
        .map_err(|e| format!("Ollama didn't delete it: {e}"))
}

/// Reset sharing preferences to a clean **share-nothing** default (the "Reset sharing preferences"
/// control, and the safe target for self-heal parity). Non-destructive: clears the selection (not the
/// models' sources); the user re-picks, or one-taps "Share everything". Hot-reloads — no restart.
#[tauri::command]
fn reset_share_policy(state: tauri::State<'_, AppState>) -> Result<(), String> {
    let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
    let prev = policy_before(&share_policy_path())?;
    persist_share_policy(&state, &reset_policy(&prev))
}

/// Write the policy file atomically and keep the legacy `settings.shared_models` mirror in sync.
/// The running provider hot-reloads the file within ~1s (no restart).
fn persist_share_policy(
    state: &tauri::State<'_, AppState>,
    policy: &openhydra_agent::SharePolicy,
) -> Result<(), String> {
    persist_share_policy_over(state, policy, None)
}

/// [`persist_share_policy`], refused when the file is no longer `over` (read before the questions
/// were asked): someone wrote it meanwhile, such as the sharing process for another device.
fn persist_share_policy_over(
    state: &tauri::State<'_, AppState>,
    policy: &openhydra_agent::SharePolicy,
    over: Option<&openhydra_agent::SharePolicy>,
) -> Result<(), String> {
    std::fs::create_dir_all(openhydra_dir()).map_err(|e| e.to_string())?;
    // Under the policy's lock file, which the sharing process's remote control also takes.
    write_policy_over(&share_policy_path(), policy, over)?;
    if let Ok(mut s) = state.settings.lock() {
        let mirror = mirror_policy_into_settings(policy);
        // This install now has its own policy: a missing file later is a deletion (share nothing),
        // not an upgrade to migrate.
        if s.shared_models != mirror || !s.share_policy_initialized {
            s.shared_models = mirror;
            s.share_policy_initialized = true;
            let _ = store_settings(&s);
        }
    }
    Ok(())
}

/// Write `policy` to `path` under the policy's lock file, only if what is there reads as `over` (when
/// given; what isn't there or can't be parsed reads as sharing nothing, as [`policy_before`] reads it).
fn write_policy_over(path: &std::path::Path, policy: &openhydra_agent::SharePolicy, over: Option<&openhydra_agent::SharePolicy>) -> Result<(), String> {
    let _lock = openhydra_agent::share_policy::PolicyLock::acquire(path).map_err(|e| e.to_string())?;
    if let Some(expected) = over {
        if policy_before(path)? != *expected {
            return Err("Your sharing choices changed meanwhile, so nothing was saved. Look at them again and try again.".into());
        }
    }
    policy.write_atomic(path).map_err(|e| e.to_string())
}

/// The current share policy (migrated from the legacy `settings.shared_models` when the file is
/// absent). The UI renders each model's *intended* on/off state from this; the *real* announced set
/// comes from `/status/share` in the status snapshot.
// Off the main thread (live test 7 Dec, finding A): it can wait on files, a lock or a program.
#[tauri::command(async)]
fn read_share_policy(
    state: tauri::State<'_, AppState>,
) -> Result<serde_json::Value, String> {
    let settings = state.settings.lock().map_err(|e| e.to_string())?.clone();
    // Heal-if-corrupt (backs up + resets + flags) then read the now-valid file; fail-closed to
    // share-nothing if it somehow still doesn't parse.
    let path = ensure_valid_share_policy(&settings, &state.share_policy_reset);
    let policy = openhydra_agent::SharePolicy::load(&path).unwrap_or_else(|_| openhydra_agent::SharePolicy::share_nothing());
    let here: Vec<String> = LOCAL_MODELS.lock().map(|m| m.1.keys().cloned().collect()).unwrap_or_default();
    policy_view(&policy, &here)
}

/// The share policy as the pages read it (17 Dec 2026): the versions LM Studio named by itself among
/// this computer's models `here` with the reach they have from their model written out
/// ([`openhydra_agent::SharePolicy::with_versions_shown`]), `versions` (each such version → its model,
/// also where a list doesn't share it), and `uncensored_by_source` (models only their source names
/// as uncensored: sharing them asks for the agreement).
fn policy_view(policy: &openhydra_agent::SharePolicy, here: &[String]) -> Result<serde_json::Value, String> {
    let names = || here.iter().map(String::as_str);
    let mut v = serde_json::to_value(policy.with_versions_shown(names())).map_err(|e| e.to_string())?;
    let versions = policy.versions_among(names());
    if !versions.is_empty() {
        v["versions"] = serde_json::json!(versions);
    }
    let by_source: std::collections::BTreeSet<&str> = names().filter(|m| policy.named_uncensored(m) && !openhydra_agent::share_policy::is_uncensored_name(m)).collect();
    if !by_source.is_empty() {
        v["uncensored_by_source"] = serde_json::json!(by_source);
    }
    Ok(v)
}

/// #7: the libp2p PeerId of this desktop's own provider identity. The gateway is told this so
/// a self-serve (same machine provides *and* consumes) settles no receipt and moves no credit.
/// Runs the agent's `peer-id` subcommand — stable, no swarm; the id is the same whether or not
/// the provider is currently running. Best-effort: `None` (consumer-only) if it can't resolve.
fn provider_peer_id() -> Option<String> {
    peer_id_of("desktop-provider.key")
}

/// The libp2p PeerId of the desktop identity file `key_name` (in the OpenHydra dir).
/// The libp2p peer id of the identity key at `key` (made when missing, as the agent makes it).
fn peer_id_at(key: &std::path::Path) -> Option<String> {
    note_slow_probe();
    openhydra_agent::Identity::load_or_create(key).ok().map(|i| i.libp2p_peer_id.to_string())
}

/// This computer's peer id for the identity `key_name` in the data folder: read here with the
/// agent's own identity code, no `openhydra-agent peer-id` process (live run 10 Dec: one ran before
/// every helper start and every card arrival, and could reach for the network).
fn peer_id_of(key_name: &str) -> Option<String> {
    peer_id_at(&openhydra_dir().join(key_name))
}

/// M2/M4: export a signed `.openhydra` card for a shared model. Shells to the agent's `card export`
/// (loads the provider identity, detects the model, enforces the reach/consent gate, signs). With
/// `swarm` set (M4) it exports a PRIVATE card bound to that owned swarm; otherwise a public card.
/// Returns `{ card, magnet }` for the UI to save/copy. The identity is `desktop-provider.key` — the
/// key the provider serves with, which the private serve gate authorizes members against.
/// `rate_in` / `rate_out` state a price on the card: USDC for a million input and output tokens, as
/// decimal text (both absent or zero: a card with no price).
// Off the main thread (live test 7 Dec, finding A): it can wait on files, a lock or a program.
#[allow(clippy::too_many_arguments)] // each argument is a named field the page sends; grouping them would change the call
#[tauri::command(async)]
fn export_card(
    model: String,
    ttl_secs: Option<u64>,
    region: Option<String>,
    swarm: Option<String>,
    rate_in: Option<String>,
    rate_out: Option<String>,
    // A card that works as a key (cards-access §4.2): kept in My cards as active before it is
    // handed out. Its answer carries NO link: the share sheet asks `card_link` for it.
    holder: Option<bool>,
    // Put a guessed source (an LM Studio folder) on the card: only when the sharer ticked it (S10).
    include_guess: Option<bool>,
    // Leave the source off, so apps older than this version can open the card (open for the owner).
    no_source: Option<bool>,
) -> Result<openhydra_agent::CardExport, String> {
    // Checked here so a slip reads as a sentence, not as the agent's usage text.
    let rate = match (rate_in.as_deref().map(str::trim).filter(|r| !r.is_empty()), rate_out.as_deref().map(str::trim).filter(|r| !r.is_empty())) {
        (None, None) => None,
        (i, o) => {
            let i = openhydra_agent::prices::parse_usdc(i.unwrap_or("0")).map_err(|e| format!("Input price: {e}"))?;
            let o = openhydra_agent::prices::parse_usdc(o.unwrap_or("0")).map_err(|e| format!("Output price: {e}"))?;
            (i > 0 || o > 0).then(|| (openhydra_agent::prices::format_usdc(i), openhydra_agent::prices::format_usdc(o)))
        }
    };
    let bin = agent_binary().ok_or_else(|| {
        "openhydra-agent binary not found (bundle missing its sidecar, or no dev build)".to_string()
    })?;
    let key = openhydra_dir().join("desktop-provider.key");
    let mut cmd = crate::proc::command(&bin);
    cmd.arg("--identity")
        .arg(&key)
        .arg("card")
        .arg("export")
        .arg("--model")
        .arg(&model)
        .arg("--share-policy-file")
        .arg(share_policy_path())
        .arg("--ttl-secs")
        .arg(ttl_secs.unwrap_or(30 * 24 * 3600).to_string());
    if let Some(r) = region.filter(|r| !r.is_empty()) {
        cmd.arg("--region").arg(r);
    }
    // The engine the sharing process serves with, so the found source is that engine's file's
    // (live run 10 Dec, defect 2).
    cmd.arg("--engine-kind").arg(provider_engine_kind());
    // M4: a private card names the swarm it's gated on + points the export at the swarms dir (to
    // confirm ownership).
    if let Some(pk) = swarm.filter(|s| !s.is_empty()) {
        cmd.arg("--swarm").arg(pk).arg("--swarms-dir").arg(swarms_dir());
    }
    if let Some((i, o)) = rate {
        cmd.arg("--rate-in").arg(i).arg("--rate-out").arg(o);
    }
    cmd.args(export_source_args(holder.unwrap_or(false), include_guess.unwrap_or(false), no_source.unwrap_or(false), &|| located_link(&model)));
    if holder.unwrap_or(false) {
        cmd.arg("--made-cards-file").arg(made_cards_path()).arg("--card-links-key").arg(card_links_key_path());
    }
    let out = cmd.output().map_err(|e| format!("run card export: {e}"))?;
    if !out.status.success() {
        return Err(app_text::for_app(&agent_failure(&out.stderr, "card export failed")));
    }
    let made: openhydra_agent::CardExport = serde_json::from_slice(&out.stdout).map_err(|e| format!("parse card export output: {e}"))?;
    let mut made = without_key(made);
    // This build hands out plain links only: no summary to build a preview link from.
    if !CARD_PREVIEW_LINKS {
        made.summary = None;
    }
    // Kept for "My cards" across restarts. A failure to keep it doesn't undo the card.
    {
        let _w = CARDS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(e) = openhydra_agent::made_cards::record(&made_cards_path(), &made.card, now_unix_ms()) {
            eprintln!("openhydra-desktop: {e}");
        }
    }
    Ok(made)
}

/// The `card export` flags for the card maker's choices: `--holder`; `--no-source`; or, when the
/// sharer ticked "Put this on the card" and the only source known is a guess, that guess as
/// `--source` (a found or typed source goes on by itself; a guess never does, S10).
fn export_source_args(holder: bool, include_guess: bool, no_source: bool, located: &dyn Fn() -> Option<(String, bool)>) -> Vec<String> {
    let mut a = Vec::new();
    if holder {
        a.push("--holder".to_string());
    }
    if no_source {
        a.push("--no-source".to_string());
    } else if include_guess {
        if let Some((link, true)) = located() {
            a.push("--source".to_string());
            a.push(link);
        }
    }
    a
}

/// An export's answer for the page: a holder card's link (it carries the key) is left out; the share
/// sheet gets it from `card_link`, the only command that answers with a key.
fn without_key(mut made: openhydra_agent::CardExport) -> openhydra_agent::CardExport {
    if made.card.is_holder() {
        made.magnet = String::new();
    }
    made
}

/// Save a card (from [`export_card`]) as a `.openhydra` file: a native Save dialog suggests
/// `<model>.openhydra`, and the file holds the card's JSON (what a double-click on it imports). The
/// card is verified again here, so the page can't have a file written for a card that doesn't check
/// out. `None` when the user cancels. The dialog has already asked before replacing a file.
#[tauri::command(async)]
fn save_card_file(app: tauri::AppHandle, model: String, card: openhydra_agent::Card, link: Option<String>) -> Result<Option<String>, String> {
    // A holder card's file carries its key: the page passes the link from `card_link`, and it must
    // be this very card's.
    let link = match link.filter(|l| !l.trim().is_empty()) {
        Some(l) => {
            let parsed = openhydra_agent::CardLink::parse(&l).map_err(|_| "That link is damaged.".to_string())?;
            if parsed.card != card {
                return Err("That link is for another card.".into());
            }
            parsed
        }
        None => openhydra_agent::CardLink::public(card.clone()),
    };
    let mut d = app
        .dialog()
        .file()
        .set_title("Save OpenHydra card")
        // Named after the model the card is for (its announced name, never an engine's file path:
        // the file name travels with the file). `model` is only the fallback.
        .set_file_name(openhydra_agent::cards::card_file_name(if card.model_id.is_empty() { &model } else { &card.model_id }))
        .add_filter("OpenHydra card", &[openhydra_agent::cards::CARD_FILE_EXTENSION]);
    if let Some(w) = app.get_webview_window("main") {
        d = d.set_parent(&w);
    }
    let Some(picked) = d.blocking_save_file() else { return Ok(None) };
    let path = picked.into_path().map_err(|e| format!("save card: {e}"))?;
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    // The dialog asked before replacing the path it returned. When the extension had to be added
    // (some Linux dialogs return the name as typed) the final path is one it never asked about, so
    // an existing file there is kept.
    let confirmed = openhydra_agent::cards::card_file_path(&path) == path;
    let written = openhydra_agent::cards::write_card_link_file(&path, &link, confirmed, now_ms)?;
    Ok(Some(written.display().to_string()))
}

/// The reason a one-shot agent command failed, from its stderr. The agent ends a failure with one
/// `openhydra-agent: <reason>` line; a command that brings up a network node (`swarm remote-scope`)
/// also logs before it (coloured tracing lines), which the user should not have to read through.
/// Falls back to the last line, then to `fallback`.
fn agent_failure(stderr: &[u8], fallback: &str) -> String {
    let text = String::from_utf8_lossy(stderr);
    // Drop ANSI colour sequences (ESC [ … letter).
    let mut plain = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' && chars.peek() == Some(&'[') {
            chars.next();
            while let Some(n) = chars.next() {
                if n.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            plain.push(c);
        }
    }
    let lines: Vec<&str> = plain.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    lines
        .iter()
        .rev()
        .find_map(|l| l.strip_prefix("openhydra-agent: "))
        .or(lines.last().copied())
        .map(str::to_string)
        .unwrap_or_else(|| fallback.to_string())
}

/// The imported-cards store the gateway reads (`--cards-file`).
fn cards_file_path() -> PathBuf {
    openhydra_dir().join("cards.json")
}

/// Serializes the read-modify-write of `cards.json` across this process's card commands, so two
/// concurrent imports (or an import racing a removal) can't lose an update. The desktop is the only
/// writer; the atomic temp+rename in `add_card`/`remove_card` already prevents torn reads.
static CARDS_WRITE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Cap on a `.openhydra` file read — a card is a few KB; this bounds a symlink to `/dev/zero` or a
/// giant file so an opened file can never hang / OOM the app (review fix #1).
const MAX_CARD_FILE_BYTES: u64 = card_arrivals::MAX_CARD_FILE_BYTES as u64;

/// M2.1: turn an opened URL into card text. An `openhydra:` URL *is* the magnet string; a `file:` URL
/// (a `.openhydra` file association) is read from disk (guarded). Scheme allowlist — anything else
/// never touches disk (review fix #1: keeps the `file:` read unreachable from an attacker's
/// `openhydra:` link, which only ever hits the string arm).
/// The 16 KB limit on an `openhydra:` text is applied where every arrival goes ([`deliver_card`] →
/// `Arrivals::offer`), before anything parses the card.
fn card_text_from_url(url: &url::Url) -> Option<(String, card_arrivals::Source)> {
    match url.scheme() {
        "openhydra" => Some((url.as_str().to_string(), card_arrivals::Source::Link)),
        "file" => read_card_file(url).map(|t| (t, card_arrivals::Source::File)),
        _ => None,
    }
}

/// Read a `.openhydra` file safely (review fix #1): resolve symlinks and require the RESOLVED file to
/// actually be a `.openhydra` (so a `.openhydra` symlink pointing at `~/.ssh/id_rsa` or `/dev/zero` is
/// refused, not read), then read it under a hard size cap. Any failure → `None` (never panics).
fn read_card_file(url: &url::Url) -> Option<String> {
    use std::io::Read;
    let path = url.to_file_path().ok()?;
    // Canonicalize BEFORE trusting the extension — resolves symlinks so the check applies to the real
    // target, not the `.openhydra`-named link.
    let resolved = std::fs::canonicalize(&path).ok()?;
    if !resolved.extension().is_some_and(|e| e.eq_ignore_ascii_case("openhydra")) {
        return None;
    }
    let file = std::fs::File::open(&resolved).ok()?;
    if file.metadata().map(|m| m.len()).unwrap_or(u64::MAX) > MAX_CARD_FILE_BYTES {
        return None;
    }
    let mut buf = String::new();
    // `take` bounds the read even for a device file that reports size 0 but streams forever.
    file.take(MAX_CARD_FILE_BYTES).read_to_string(&mut buf).ok()?;
    Some(buf)
}

/// M2.1 (Win/Linux): a second-launch file open / deep link arrives as a process argument (macOS uses
/// Apple events → `RunEvent::Opened` / the deep-link plugin, and its file isn't in argv, so this is a
/// no-op there). Routes the first `openhydra:` URL or `.openhydra` file among the first 8 arguments
/// (`args` without the program's own name); an over-long one is refused before it is parsed.
fn deliver_card_from_args<I: IntoIterator<Item = String>>(app: &tauri::AppHandle, args: I) {
    use card_arrivals::ArgCard;
    let url = match card_arrivals::card_in_args(args) {
        None => return,
        Some(Err(why)) => return refuse_card(app, why),
        // `file://` too: a Linux launcher's `%U` hands a double-clicked file over as a URL.
        Some(Ok(ArgCard::Url(u))) => Some(u),
        Some(Ok(ArgCard::Path(p))) => std::fs::canonicalize(&p).ok().and_then(|p| url::Url::from_file_path(p).ok()),
    };
    if let Some((text, source)) = url.as_ref().and_then(card_text_from_url) {
        deliver_card(app, text, source);
    }
}

/// Keep an arriving card for the page (never adds it), tell the page (`card-opened` with its id and
/// size, never its text) and bring the window forward (at most once a second); or refuse it
/// (`card-refused`). Logs sizes and codes only.
fn deliver_card(app: &tauri::AppHandle, text: String, source: card_arrivals::Source) {
    let Some(state) = app.try_state::<card_arrivals::PendingCards>() else { return };
    let offered = state.0.lock().unwrap_or_else(|e| e.into_inner()).offer(text, source, std::time::Instant::now());
    told_card(app, offered);
}

/// A refusal found before [`deliver_card`] (an over-long argument).
fn refuse_card(app: &tauri::AppHandle, why: card_arrivals::Refusal) {
    let Some(state) = app.try_state::<card_arrivals::PendingCards>() else { return };
    let offered = state.0.lock().unwrap_or_else(|e| e.into_inner()).refuse(why, std::time::Instant::now());
    told_card(app, offered);
}

fn told_card(app: &tauri::AppHandle, offered: card_arrivals::Offered) {
    let told = card_arrivals::told(&offered);
    if let Some(line) = told.log {
        card_arrivals::card_log(line);
    }
    if let Some((name, payload)) = told.event {
        let _ = app.emit(name, payload);
    }
    if told.focus {
        show_main_window(app);
    }
}

/// Bring the main window back: closing it only hides it (sharing keeps running), so whatever
/// should show the app — the Dock icon, opening the app again, a card, the tray — shows it,
/// restores it if minimised, and focuses it. Focusing alone left a hidden window hidden.
fn show_main_window<R: tauri::Runtime>(app: &impl tauri::Manager<R>) {
    // macOS: a sign-in start ran without a Dock icon; the window comes back with it.
    #[cfg(target_os = "macos")]
    if STARTED_HIDDEN.swap(false, std::sync::atomic::Ordering::SeqCst) {
        let _ = app.app_handle().set_activation_policy(tauri::ActivationPolicy::Regular);
    }
    if let Some(w) = app.get_webview_window("main") {
        if w.is_minimized().unwrap_or(false) {
            let _ = w.unminimize();
        }
        let _ = w.show();
        let _ = w.set_focus();
    }
}

/// Set when the app was started at sign-in ([`login_item::HIDDEN_ARG`]) and its window hasn't been
/// shown yet.
static STARTED_HIDDEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Was this launch asked to open without its window (a sign-in start)?
/// Whether a second launch (its arguments, the program's name left out) brings the window forward
/// itself.
fn second_launch_shows_window(args: &[String]) -> bool {
    // A card (or what looks like one, refused or not): the arrival path's focus rule decides (Linux
    // run 10 Dec, B2: a repeated link brought the window forward every time).
    !launched_hidden(args) && card_arrivals::card_in_args(args.iter().cloned()).is_none()
}

/// `args` without the program's own name. Only the app's leading options count (review H4: a link
/// split into several arguments can't supply one).
fn launched_hidden<S: AsRef<str>, I: IntoIterator<Item = S>>(args: I) -> bool {
    card_arrivals::leading_options(args).iter().any(|a| a == login_item::HIDDEN_ARG)
}

/// The first card waiting for the page (or, with `after`, the one waiting after that one: "Next"),
/// as its check (never its text), or `null`. It stays waiting until `clear_pending_card`, so a
/// reload or a first-run screen finds it again.
// Off the main thread: the check asks this computer's engines which models they run.
#[tauri::command(async)]
fn peek_pending_card(pending: tauri::State<'_, PendingCards>, state: tauri::State<'_, AppState>, after: Option<u64>) -> Option<card_arrivals::ArrivalView> {
    let (first, waiting) = {
        let q = pending.0.lock().unwrap_or_else(|e| e.into_inner());
        (q.peek_after(after).cloned(), q.len())
    };
    let first = first?;
    let public_network = state.settings.lock().map(|s| s.public_network).unwrap_or(true);
    let sharing = state.provider.lock().map(|r| r.status.running).unwrap_or(false);
    Some(card_arrivals::view(&first, waiting, now_unix_ms(), &arrival_context(public_network, sharing)))
}

/// What this computer knows that changes what an arrival means (see `card_arrivals::notes`).
fn arrival_context(public_network: bool, sharing: bool) -> card_arrivals::ArrivalContext {
    let now = now_unix_ms();
    let own_peer = openhydra_dir().join("desktop-provider.key").exists().then(|| peer_id_of("desktop-provider.key")).flatten();
    let groups = openhydra_agent::swarms::list_swarms(&swarms_dir()).ok().map(|v| {
        v.into_iter()
            .filter(|s| matches!(s.role, openhydra_agent::SwarmRole::Owner) || s.credential_expires_at.is_some_and(|t| t > now))
            .map(|s| s.swarm_public_key)
            .collect()
    });
    let cards = openhydra_agent::cards::read_cards_file(&cards_file_path()).unwrap_or_default();
    // Read only: whether each held key card's key is still kept (card-secrets.json).
    let store = openhydra_agent::cards::CardStore::new(cards_file_path());
    let held_keys = cards.iter().filter(|c| c.is_holder() && store.holder_secret_for(&c.holder_key, &c.libp2p_peer_id).is_some()).map(|c| c.holder_key.clone()).collect();
    let local: std::collections::HashSet<String> = local_models().into_keys().collect();
    // What the provider answers the gateway as "this machine's own" (provider `own_models_for`):
    // the detected models the share policy shares, by public name, while sharing runs.
    let own_shared = if sharing {
        let policy = openhydra_agent::SharePolicy::load(&share_policy_path()).ok();
        let public_ids = fetch_status(PROVIDER_STATUS_PORT, "/status/share").map(|s| s["public_ids"].clone()).unwrap_or_default();
        local
            .iter()
            .filter(|e| policy.as_ref().is_some_and(|p| p.is_shared(e)))
            .map(|e| public_ids[e.as_str()].as_str().unwrap_or(e).to_string())
            .collect()
    } else {
        std::collections::HashSet::new()
    };
    let group_listed = fetch_status(GATEWAY_STATUS_PORT, "/status/group-models").and_then(|v| serde_json::from_value(v).ok()).unwrap_or_default();
    card_arrivals::ArrivalContext { cards, own_peer, local_models: local, public_network, groups, held_keys, own_shared, group_listed }
}

/// Add a waiting arrival: the person pressed the button. The same import as `import_card`, by the
/// handle `peek_pending_card` gave, so the card's text (and a key in it) never passes through the
/// page. It stays waiting until `clear_pending_card`.
#[tauri::command]
fn import_pending_card(pending: tauri::State<'_, PendingCards>, id: u64) -> Result<PreviewedCard, String> {
    let _guard = CARDS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    import_arrival_at(&pending, id, &cards_file_path(), now_unix_ms())
}

/// [`import_pending_card`]: the arrival `id`'s card, added as `import_card` adds one.
fn import_arrival_at(pending: &card_arrivals::PendingCards, id: u64, cards: &std::path::Path, now_ms: u64) -> Result<PreviewedCard, String> {
    let text = pending.0.lock().unwrap_or_else(|e| e.into_inner()).get(id).map(|a| a.text().to_string());
    let Some(text) = text else { return Err(NOT_WAITING.into()) };
    import_card_at(cards, &text, now_ms)
}

const NOT_WAITING: &str = "This card isn't waiting any more. Open the link again.";

/// The page has dealt with this arrival (added, declined or closed). `false`: it wasn't waiting.
#[tauri::command]
fn clear_pending_card(pending: tauri::State<'_, PendingCards>, id: u64) -> bool {
    pending.0.lock().unwrap_or_else(|e| e.into_inner()).clear(id)
}

/// How many arrivals wait (the one being shown included).
#[tauri::command]
fn pending_card_count(pending: tauri::State<'_, PendingCards>) -> usize {
    pending.0.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Whether this process was started with a card's key in its arguments (Windows and Linux: a link
/// that starts the app is passed on its command line, which other programs can read while it runs).
#[tauri::command]
fn cold_launch_had_key() -> bool {
    // The arguments never change: read them once.
    static HELD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HELD.get_or_init(|| card_arrivals::args_hold_a_key(std::env::args().skip(1)))
}

/// One `restart_app` at a time (review C7).
static RESTART_GATE: card_arrivals::RestartGate = card_arrivals::RestartGate::new();
/// Set once the new app took the cards: the exit removes the hand-over file last.
static RESTART_HANDED_OVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Where the hand-over's one-time token is kept during a restart (no card is ever in it).
fn card_handover_path() -> PathBuf {
    openhydra_dir().join("card-handover.json")
}

/// Restart OpenHydra without the card in its arguments (F10). Only when this process holds a key
/// there; one at a time. The waiting arrivals go to the new process through a pipe (its standard
/// input), never its arguments or a file, all or nothing: unless the new process confirms it took
/// them within 10 s, it is stopped, this app keeps every card and stays up (see
/// `card_arrivals`'s hand-over steps). Sharing and the local API then stop and start again as at
/// any start.
#[tauri::command(async)]
fn restart_app(app: tauri::AppHandle, pending: tauri::State<'_, PendingCards>) -> Result<(), String> {
    if !cold_launch_had_key() {
        return Err("OpenHydra doesn't need a restart: no card's key is in its start-up details.".into());
    }
    if !RESTART_GATE.begin() {
        return Err("OpenHydra is already restarting.".into());
    }
    let waiting = pending.0.lock().unwrap_or_else(|e| e.into_inner()).all();
    match hand_over_and_relaunch(&app.env(), &card_handover_path(), &waiting, std::time::Duration::from_secs(10)) {
        Ok(()) => {
            let mut q = pending.0.lock().unwrap_or_else(|e| e.into_inner());
            for a in &waiting {
                q.clear(a.id);
            }
            drop(q);
            RESTART_HANDED_OVER.store(true, std::sync::atomic::Ordering::SeqCst);
            app.exit(0);
            Ok(())
        }
        Err(e) => {
            card_arrivals::card_log(format!("openhydra: couldn't restart: {e}"));
            RESTART_GATE.end();
            Err("Couldn't restart OpenHydra. It is still running, and the cards waiting are still here. Quit it and open it again instead.".into())
        }
    }
}

/// Start the app again (no card argument, the hand-over flag) and give it `waiting`; `Ok` only
/// once it confirmed it took them. On any failure the new process is stopped and the offer
/// removed.
fn hand_over_and_relaunch(env: &tauri::Env, offer: &std::path::Path, waiting: &[card_arrivals::Arrival], wait: std::time::Duration) -> Result<(), String> {
    let token = card_arrivals::new_token();
    card_arrivals::offer_handover(offer, &token).map_err(|e| e.to_string())?;
    let fail = |e: String, child: Option<&mut std::process::Child>| {
        if let Some(c) = child {
            let _ = c.kill();
            let _ = c.wait();
        }
        let _ = std::fs::remove_file(offer);
        Err(e)
    };
    let bin = match tauri::process::current_binary(env) {
        Ok(b) => b,
        Err(e) => return fail(e.to_string(), None),
    };
    let mut child = match std::process::Command::new(bin)
        .args(card_arrivals::relaunch_args(&env.args_os, login_item::HIDDEN_ARG, true))
        .stdin(std::process::Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return fail(e.to_string(), None),
    };
    if let Some(mut stdin) = child.stdin.take() {
        let bytes = card_arrivals::handover_bytes(&token, waiting);
        std::thread::spawn(move || {
            use std::io::Write;
            let _ = stdin.write_all(&bytes);
        });
    }
    if card_arrivals::handover_taken(offer, &token, wait) {
        Ok(())
    } else {
        fail("the new app didn't take the waiting cards".into(), Some(&mut child))
    }
}

/// At exit after a confirmed `restart_app`: release the single-instance lock, then remove the
/// hand-over file, which is what the new app waits for before it starts.
fn finish_restart(app: &tauri::AppHandle) {
    if RESTART_HANDED_OVER.load(std::sync::atomic::Ordering::SeqCst) {
        app.cleanup_before_exit();
        let _ = std::fs::remove_file(card_handover_path());
    }
}

/// Cards handed over by the restart that started this process (read in `main` before anything
/// else; delivered once the app is set up).
static HANDED_OVER: std::sync::Mutex<Vec<(String, card_arrivals::Source)>> = std::sync::Mutex::new(Vec::new());

/// Run first in `main`: when started by `restart_app` (its leading `--card-handover` option AND a
/// waiting offer with the matching token on standard input), take the cards, confirm, and wait for
/// the old app to be gone. Otherwise nothing (the flag alone does nothing, review H6).
fn take_card_handover_at_start() {
    if !card_arrivals::leading_options(std::env::args().skip(1)).iter().any(|a| a == card_arrivals::CARD_HANDOVER_ARG) {
        return;
    }
    let offer = card_handover_path();
    if let Some(items) = card_arrivals::take_handover(&offer, std::io::stdin, std::time::Duration::from_secs(5)) {
        *HANDED_OVER.lock().unwrap_or_else(|e| e.into_inner()) = items;
        card_arrivals::wait_handover_gone(&offer, std::time::Duration::from_secs(30));
    }
}

/// After setup: the cards handed over arrive as any arrival does (size, count and rate limits).
fn deliver_handed_over(app: &tauri::AppHandle) {
    let items = std::mem::take(&mut *HANDED_OVER.lock().unwrap_or_else(|e| e.into_inner()));
    for (text, source) in items {
        deliver_card(app, text, source);
    }
}

/// The app's `Env` with no card in its arguments: Tauri's own restart (the updater's "Restart
/// now", `process:allow-restart`) starts the new process with these (review C4).
fn app_env_without_cards() -> tauri::Env {
    let mut env = tauri::Env::default();
    let first = env.args_os.first().cloned();
    let rest = card_arrivals::relaunch_args(&env.args_os, login_item::HIDDEN_ARG, false);
    env.args_os = first.into_iter().chain(rest).collect();
    env
}

/// "Did someone send you a card? Open it from your browser": the website's page that shows a card
/// the browser kept before the app was installed. The address is fixed here.
#[tauri::command(async)]
fn open_card_waiting_page() -> Result<(), String> {
    open_external(card_arrivals::CARD_WAITING_PAGE.to_string())
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// M2: verify a `.openhydra` card (JSON or magnet) WITHOUT persisting it — powers the import preview
/// so the user sees the provider/model/expiry + ✔ signature before adding.
#[tauri::command]
fn preview_card(input: String) -> Result<PreviewedCard, String> {
    previewed(&input, now_unix_ms())
}

/// A card as Add a card shows it: the card's own fields, plus `verdict` (`public`, `group`,
/// `holder`: works as a key and has it, `nokey`: works as a key but its key is missing) and the
/// sentence for it. The key itself is never in it.
#[derive(Debug, Clone, serde::Serialize)]
struct PreviewedCard {
    #[serde(flatten)]
    card: openhydra_agent::Card,
    verdict: &'static str,
    text: String,
}

fn previewed(input: &str, now_ms: u64) -> Result<PreviewedCard, String> {
    let (v, key) = openhydra_agent::cards::parse_link_and_verify(input, now_ms)?;
    Ok(previewed_from(v.card, key))
}

/// [`previewed`] for a card already verified.
fn previewed_from(card: openhydra_agent::Card, key: openhydra_agent::HolderKeyState) -> PreviewedCard {
    use openhydra_agent::HolderKeyState;
    let model = card.model_id.clone();
    let (verdict, text) = match key {
        HolderKeyState::Present => (
            "holder",
            format!("A card that works as a key. Anyone who has this link can use {model} on the peer that made it. The owner can see how often this card is used."),
        ),
        HolderKeyState::Missing | HolderKeyState::Mismatch => ("nokey", "This card is missing its key. Ask the person who sent it for the full link.".to_string()),
        HolderKeyState::NotHolder if card.is_private() => ("group", format!("A card for members of one private group. Only its members can use {model}.")),
        HolderKeyState::NotHolder => ("public", format!("A public card for {model}.")),
    };
    PreviewedCard { card, verdict, text }
}

/// M2: import a `.openhydra` card (JSON or magnet). Verifies it in-process (signature, key↔peer-id
/// binding, privacy, schema, expiry), persists it to the cards store, and returns the verified card
/// for the preview. The running gateway hot-reloads the store, so the model becomes routable at once.
#[tauri::command]
fn import_card(input: String) -> Result<PreviewedCard, String> {
    let _guard = CARDS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    import_card_at(&cards_file_path(), &input, now_unix_ms())
}

/// Add the card (a holder card only with its own key, kept in `card-secrets.json` beside the cards
/// file, never in it).
fn import_card_at(cards: &std::path::Path, input: &str, now_ms: u64) -> Result<PreviewedCard, String> {
    let shown = previewed(input, now_ms)?;
    if shown.verdict == "nokey" {
        return Err(shown.text);
    }
    let link = openhydra_agent::CardLink::parse(input).map_err(|e| e.to_string())?;
    openhydra_agent::cards::add_card_link(cards, &link, now_ms)?;
    Ok(shown)
}

/// M2: the currently-valid (verified, unexpired) imported cards, for the "Added via card" list.
#[tauri::command]
fn list_cards() -> Result<Vec<openhydra_agent::Card>, String> {
    let store = openhydra_agent::cards::CardStore::new(cards_file_path());
    Ok(store.valid_cards(now_unix_ms()))
}

/// The fallback choice saved for each imported card's model (`ask`, `same-version`, `never`); a
/// model with none saved isn't listed.
#[tauri::command]
fn card_prefs() -> Result<serde_json::Value, String> {
    let prefs = openhydra_agent::cards::read_card_prefs(&openhydra_agent::cards::prefs_path(&cards_file_path()));
    serde_json::to_value(prefs.fallback).map_err(|e| e.to_string())
}

/// Save (or, with `None`, clear) what the gateway does for `model` when its card's provider can't
/// serve. The running gateway reads it on the next request.
#[tauri::command]
fn set_card_fallback(model: String, choice: Option<String>) -> Result<(), String> {
    let choice = match choice.as_deref() {
        None | Some("") => None,
        Some(c) => Some(openhydra_agent::cards::CardFallback::parse(c).ok_or_else(|| format!("unknown fallback choice {c:?}"))?),
    };
    let _guard = CARDS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    openhydra_agent::cards::set_card_fallback(&cards_file_path(), &model, choice).map(|_| ())
}

/// M2: remove an imported card by its `(libp2p_peer_id, model_id)`. Returns how many were removed.
#[tauri::command]
fn remove_imported_card(libp2p_peer_id: String, model_id: String) -> Result<usize, String> {
    let _guard = CARDS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    openhydra_agent::cards::remove_card(&cards_file_path(), &libp2p_peer_id, &model_id)
}

// ── M3: swarm membership (private sharing) ─────────────────────────────────────────────────────
// Swarm state lives under ~/.openhydra/swarms/ (owner files carry the group secret, 0600). These
// commands call the agent glue in-process (like card import); the group secret never crosses into JS
// — list_swarms returns only redacted views. Enrollment is offline copy/paste (no wire in v1). The
// node identity used to sign enrollment requests / bind accepted credentials is `desktop-provider.key`
// (the same identity the provider/card-export use), so a swarm binds to this machine's real peer id.

/// Directory holding one JSON file per swarm.
fn swarms_dir() -> PathBuf {
    openhydra_dir().join("swarms")
}

/// The node identity swarm membership binds to. This MUST be the identity that dials OUT to consume,
/// i.e. the gateway/**consumer** key — a credential is bound to the member's peer id and checked
/// against the connection's authenticated peer id at the provider's serve gate (M4-base). Enrolling
/// with the consumer key means the credential the gateway later presents matches the peer it connects
/// as. (Swarm *ownership* — create/approve/revoke — uses the group key, independent of this.)
fn swarm_identity_path() -> PathBuf {
    openhydra_dir().join("desktop-consumer.key")
}

/// M5 dedicated control identity: the key a **control** credential binds to, distinct from the
/// consumer/gateway key. A remote-scope one-shot dials as this key, so it never shares a PeerId with
/// the running gateway (review finding B6). Generated lazily on first control enrollment (0600 via the
/// agent's identity loader). Kept separate so leaking the always-online consumer key can't republish a
/// rig, and a genuinely control-only device carries no serve access.
fn swarm_control_identity_path() -> PathBuf {
    openhydra_dir().join("desktop-control.key")
}

/// The provider's key (what serves a swarm's models): a member's Provide credential binds to it.
fn swarm_provider_identity_path() -> PathBuf {
    openhydra_dir().join("desktop-provider.key")
}

/// Serializes the read-modify-write of a swarm file across this process's swarm commands (approve +
/// revoke both mutate an owner record). The atomic temp+rename in the agent prevents torn reads.
static SWARMS_WRITE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A device code or key fingerprint for a dialog: its groups joined by non-breaking spaces, so it
/// never wraps mid-code (the value the page gets is unchanged).
fn code_text(code: &str) -> String {
    code.split(' ').filter(|g| !g.is_empty()).collect::<Vec<_>>().join("\u{00A0}")
}

/// Third review (L5): a label from another person, for an approval or renew dialog: [`dialog_text`],
/// with any "device code" (any case) and any 4×4 hex-group code in it replaced by "…", so a label
/// can't pass itself off as the code the dialog shows first.
fn label_for_dialog(s: &str, max: usize) -> String {
    let t = dialog_text(s, max);
    // "device code", any case.
    let mut out = String::new();
    let lower = t.to_lowercase();
    let mut i = 0;
    while i < t.len() {
        if lower[i..].starts_with("device code") && t.is_char_boundary(i + "device code".len()) {
            out.push('…');
            i += "device code".len();
        } else {
            let c = t[i..].chars().next().unwrap_or(' ');
            out.push(c);
            i += c.len_utf8();
        }
    }
    // Four groups of four hex digits, apart by a space (or a no-break space).
    let chars: Vec<char> = out.chars().collect();
    let hex4 = |at: usize| at + 4 <= chars.len() && chars[at..at + 4].iter().all(|c| c.is_ascii_hexdigit());
    let mut res = String::new();
    let mut j = 0;
    while j < chars.len() {
        let code_here = (0..4).all(|g| hex4(j + g * 5) && (g == 3 || matches!(chars.get(j + g * 5 + 4), Some(' ') | Some('\u{a0}'))));
        if code_here {
            res.push('…');
            j += 19;
        } else {
            res.push(chars[j]);
            j += 1;
        }
    }
    res
}

/// Third review (M2): what a dialog says of a device that is in the group already.
fn existing_text(existing: Option<&str>) -> &'static str {
    match existing {
        Some("guest") => "\n\nThis device is already in the group as a guest. Approving renews its pass; it stays a guest.",
        Some(_) => "\n\nThis device is already in the group. Approving renews its pass.",
        None => "",
    }
}

/// Third review (M4): changes that widen access are confirmed in a system dialog: automatic
/// renewal turned back on.
fn auto_renew_needs_confirm(currently_on: Option<bool>, on: bool) -> bool {
    on && currently_on != Some(true)
}

/// …a guest made a member again.
fn guest_needs_confirm(currently_renewable: bool, guest: bool) -> bool {
    !guest && !currently_renewable
}

/// …limits removed: a list sent empty where the record has some.
fn widens_limits(teams: &[String], models: &[String], l: &openhydra_agent::swarms::MemberLimits) -> bool {
    l.teams.as_ref().is_some_and(|t| t.is_empty() && !teams.is_empty()) || l.models.as_ref().is_some_and(|m| m.is_empty() && !models.is_empty())
}

/// The owner's view of a group and one of its member rows (by any key of the device).
fn member_row(swarm: &str, member: &str) -> Result<(openhydra_agent::SwarmView, openhydra_agent::swarms::MemberView), String> {
    let view = openhydra_agent::swarms::list_swarms(&swarms_dir())?.into_iter().find(|s| s.swarm_public_key == swarm).ok_or("no such group on this device")?;
    let m = view.members.iter().find(|m| m.keys.iter().any(|k| k.eq_ignore_ascii_case(member))).cloned().ok_or("no such member")?;
    Ok((view, m))
}

/// What a grant lets a device do, for a confirmation (fix plan H): the capabilities `caps`.
fn grant_text(caps: u32) -> &'static str {
    match openhydra_agent::swarms::grant_name(caps) {
        "member" => "use this group's models and share their own models with it",
        "consume" => "use this group's models (not share their own with it)",
        "provide" => "share their own models with this group (not use its models)",
        _ => "do nothing in this group",
    }
}

/// A link's lifetime in words ("1 hour", "36 hours", "7 days").
fn hours_text(hours: u64) -> String {
    match hours {
        1 => "1 hour".into(),
        h if h < 48 || h % 24 != 0 => format!("{h} hours"),
        h => format!("{} days", h / 24),
    }
}

/// What an invite grants, by `grant` (absent: use and serve). Review 8 Dec (#3): anything else is
/// refused, not read as "member".
fn invite_grant(grant: Option<&str>) -> Result<u32, String> {
    match grant.unwrap_or("member") {
        "member" => Ok(openhydra_agent::swarms::DEFAULT_MEMBER_CAPS),
        "consume" => Ok(openhydra_agent::CAP_SERVE),
        "provide" => Ok(openhydra_agent::CAP_PROVIDE),
        other => Err(format!("invalid grant '{other}' (expected member|consume|provide)")),
    }
}

/// The owner's choice when approving a waiting device (absent: what it asked, within its invite).
/// Review 8 Dec (#3): anything else is refused, not read as "everything the invite allows".
fn pending_grant(grant: Option<&str>) -> Result<Option<u32>, String> {
    match grant {
        None => Ok(None),
        Some("member") => Ok(Some(openhydra_agent::swarms::DEFAULT_MEMBER_CAPS)),
        Some("consume") => Ok(Some(openhydra_agent::CAP_SERVE)),
        Some("provide") => Ok(Some(openhydra_agent::CAP_PROVIDE)),
        Some(other) => Err(format!("invalid grant '{other}' (expected member|consume|provide)")),
    }
}

/// Fix plan H (H5): the confirmation before an invite that lets someone in without the owner.
fn auto_invite_message(group: &str, caps: u32, ttl_hours: u64) -> String {
    format!(
        "Anyone who gets this link joins “{group}” without you approving them. It lets in one device, which will be able to {}. The link works for {}.\n\nShare it only with the person you mean to invite.",
        grant_text(caps),
        hours_text(ttl_hours)
    )
}

/// Online enrollment (2 Dec 2026): an invite to the owner's swarm, naming this app's gateway (it
/// always runs, and answers enrollments) and where it can be reached now. Fix plan H (H5): one that
/// lets a device in without the owner approving is confirmed in a native dialog first.
#[tauri::command(async)]
fn swarm_create_invite(app: tauri::AppHandle, swarm_public_key: String, auto_approve: bool, grant: Option<String>, ttl_hours: Option<u64>, include_lan: Option<bool>) -> Result<String, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<String, String> {
        let caps = invite_grant(grant.as_deref())?;
        let ttl_hours = ttl_hours.unwrap_or(168);
        let status = fetch_status(GATEWAY_STATUS_PORT, "/status").ok_or("start chatting first: the app's gateway takes the requests")?;
        // Fix plan A: once a relay circuit is held (reachable from any network), or, with LAN addresses
        // asked for, for someone on the same network.
        let addrs = openhydra_agent::swarms::invite_addrs_checked(&status["network"], include_lan.unwrap_or(false))?;
        if auto_approve {
            let (group, _) = swarm_label_of(&swarm_public_key);
            if !native_confirm(&app, "Make a link that lets someone in by itself?", &auto_invite_message(&group, caps, ttl_hours), "Make the link") {
                return Err(CANCELLED.into());
            }
        }
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::create_invite_at(
            &swarms_dir(),
            swarm_public_key.trim(),
            &swarm_identity_path(),
            &addrs,
            ttl_hours.saturating_mul(3_600_000),
            auto_approve,
            caps,
            now_unix_ms(),
        )
    };
    run().map_err(crate::app_text::err_for_app)
}

/// Fix plan A: the invite dialog is open for `swarm_public_key`: the gateway makes itself reachable
/// (a relay circuit) for a while; whether it is now.
#[tauri::command(async)]
fn swarm_invite_ready(swarm_public_key: String) -> Result<bool, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<bool, String> {
        {
            let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            openhydra_agent::swarms::want_reach(&swarms_dir(), swarm_public_key.trim(), now_unix_ms())?;
        }
        Ok(swarm_reachable())
    };
    run().map_err(crate::app_text::err_for_app)
}

/// Review 8 Dec (#11): how this app's gateway can be reached from outside now, by the rule the
/// invite-maker uses: `{ reachable, how: "direct" | "relay" | null }`.
#[tauri::command(async)]
fn swarm_reach() -> serde_json::Value {
    let how = fetch_status(GATEWAY_STATUS_PORT, "/status").and_then(|s| openhydra_agent::swarms::reach_how(&s["network"]));
    serde_json::json!({ "reachable": how.is_some(), "how": how })
}

/// Fix plan A (Sam, 2 Dec 2026): a new locator key for a swarm this app owns. The gateway publishes
/// it to members, and its locator under it, within seconds.
#[tauri::command(async)]
fn swarm_rotate_locator(swarm_public_key: String) -> Result<(), String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<(), String> {
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::rotate_locator_key(&swarms_dir(), swarm_public_key.trim())
    };
    run().map_err(crate::app_text::err_for_app)
}

/// (Owner) Make a member a guest (its pass runs out and isn't renewed) or a member again.
#[tauri::command(async)]
fn swarm_set_guest(app: tauri::AppHandle, swarm_public_key: String, member_public_key: String, guest: bool) -> Result<(), String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<(), String> {
        // Third review (M4): a guest made a member again is confirmed.
        let (view, m) = member_row(swarm_public_key.trim(), member_public_key.trim())?;
        if guest_needs_confirm(m.renewable, guest)
            && !native_confirm(
                &app,
                "Make this device a member again?",
                &format!("Make “{}” a full member of “{}” again? Its pass will renew by itself from now on.", label_for_dialog(&m.label, 60), dialog_text(&view.label, 60)),
                "Make a member",
            )
        {
            return Err(CANCELLED.into());
        }
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::set_member_renewable(&swarms_dir(), swarm_public_key.trim(), member_public_key.trim(), !guest)
    };
    run().map_err(crate::app_text::err_for_app)
}

/// Rename a swarm on this computer (its own label for it; nothing signed changes).
#[tauri::command(async)]
fn swarm_rename(swarm_public_key: String, label: String) -> Result<(), String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<(), String> {
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::rename_swarm(&swarms_dir(), swarm_public_key.trim(), &label)
    };
    run().map_err(crate::app_text::err_for_app)
}

/// (Owner) Move the swarm to a new secret now: members renew by themselves; a removed device, which
/// can't, loses sight of the swarm's model list. Asked in a native dialog.
#[tauri::command(async)]
fn swarm_rotate_secret(app: tauri::AppHandle, swarm_public_key: String) -> Result<u32, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<u32, String> {
        if !native_confirm(&app, "Give this group a new secret?", "Members get the new secret by themselves the next time they renew, within minutes while they are online. A member that is offline for longer than its pass lasts has to join again.", "New secret") {
            return Err("Cancelled".into());
        }
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::rotate_secret_now(&swarms_dir(), swarm_public_key.trim(), now_unix_ms())
    };
    run().map_err(crate::app_text::err_for_app)
}

/// (Owner) Replace the swarm's root key (for a key that may have leaked): members follow the signed
/// handover; backups made before it can no longer restore the group. Asked in a native dialog.
#[tauri::command(async)]
fn swarm_rotate_root(app: tauri::AppHandle, swarm_public_key: String) -> Result<String, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<String, String> {
        if !native_confirm(&app, "Replace this group's root key?", "Do this if the key may have leaked. Members follow the change by themselves. Backups made before it can't restore the group afterwards: make a new backup straight away.", "Replace the root key") {
            return Err("Cancelled".into());
        }
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::rotate_root(&swarms_dir(), swarm_public_key.trim(), now_unix_ms())
    };
    run().map_err(crate::app_text::err_for_app)
}

/// Fix plan I (D5): back an owned swarm up to a file the user picks, sealed with `passphrase`. The
/// file is readable only by this user. `None` when the user cancels.
#[tauri::command(async)]
fn swarm_backup_export(app: tauri::AppHandle, swarm_public_key: String, passphrase: String) -> Result<Option<String>, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<Option<String>, String> {
        openhydra_agent::swarm_backup::check_passphrase(&passphrase)?;
        let mut d = app.dialog().file().set_title("Save group backup").set_file_name("openhydra-group-backup.json");
        if let Some(w) = app.get_webview_window("main") {
            d = d.set_parent(&w);
        }
        let Some(picked) = d.blocking_save_file() else { return Ok(None) };
        let path = picked.into_path().map_err(|e| format!("save backup: {e}"))?;
        let text = {
            let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            openhydra_agent::swarms::export_backup(&swarms_dir(), swarm_public_key.trim(), &passphrase, now_unix_ms())?
        };
        openhydra_agent::swarms::write_backup_file(&path, &text)?;
        Ok(Some(path.display().to_string()))
    };
    run().map_err(crate::app_text::err_for_app)
}

/// Fix plan I (D5): restore a swarm from a backup file the user picks. `lost_machine`: the machine it
/// came from is gone (its keys are revoked and the root rotated once caught up). `None` when the user
/// cancels.
#[tauri::command(async)]
fn swarm_backup_import(app: tauri::AppHandle, passphrase: String, lost_machine: bool) -> Result<Option<openhydra_agent::SwarmView>, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<Option<openhydra_agent::SwarmView>, String> {
        let mut d = app.dialog().file().set_title("Restore a group from a backup");
        if let Some(w) = app.get_webview_window("main") {
            d = d.set_parent(&w);
        }
        let Some(picked) = d.blocking_pick_file() else { return Ok(None) };
        let path = picked.into_path().map_err(|e| format!("open backup: {e}"))?;
        let text = std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::import_backup(&swarms_dir(), &text, &passphrase, lost_machine).map(Some)
    };
    run().map_err(crate::app_text::err_for_app).map(|v| v.map(crate::app_text::view_for_app))
}

/// Fix plan D: the owner adds names to its swarm's catalogue (each `NAME`, `NAME=CANONICAL`,
/// `NAME@DIGEST`), removes some, or ignores proposed ones. Returns the catalogue's version.
#[tauri::command(async)]
fn swarm_catalogue_change(swarm_public_key: String, add: Vec<String>, remove: Vec<String>, ignore: Vec<String>) -> Result<u64, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<u64, String> {
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = swarms_dir();
        for n in &ignore {
            openhydra_agent::swarms::ignore_proposed(&dir, swarm_public_key.trim(), n)?;
        }
        let add = add.iter().map(|s| openhydra_agent::swarms::parse_catalogue_entry(s)).collect::<Result<Vec<_>, _>>()?;
        openhydra_agent::swarms::catalogue_change(&dir, swarm_public_key.trim(), add, &remove, now_unix_ms())
    };
    run().map_err(crate::app_text::err_for_app)
}

/// Fix plan H (H17, owner): renew members' passes when they ask (on), or not (off: a renewal is
/// refused, and the owner approves a device again by hand).
#[tauri::command(async)]
fn swarm_set_auto_renew(app: tauri::AppHandle, swarm_public_key: String, on: bool) -> Result<(), String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<(), String> {
        // Third review (M4): turning it back on renews everyone again: confirmed.
        let view = openhydra_agent::swarms::list_swarms(&swarms_dir())?.into_iter().find(|s| s.swarm_public_key == swarm_public_key.trim()).ok_or("no such group on this device")?;
        if auto_renew_needs_confirm(view.auto_renew, on)
            && !native_confirm(
                &app,
                "Renew passes automatically?",
                &format!("Turn automatic renewal back on for “{}”? Every member's pass renews by itself again when it asks, including devices you were renewing by hand.", dialog_text(&view.label, 60)),
                "Turn on",
            )
        {
            return Err(CANCELLED.into());
        }
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::set_auto_renew(&swarms_dir(), swarm_public_key.trim(), on)
    };
    run().map_err(crate::app_text::err_for_app)
}

/// Fix plan H (H18, owner): what a member's device may use: `teams` and `models` (absent: as the
/// record holds it; empty: no limit); from its next pass (at renewal, or when approved again).
#[tauri::command(async)]
fn swarm_set_member_claims(app: tauri::AppHandle, swarm_public_key: String, member_public_key: String, teams: Option<Vec<String>>, models: Option<Vec<String>>) -> Result<(), String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<(), String> {
        let Some(limits) = limits_arg(teams, models)? else { return Ok(()) };
        // Third review (M4): removing limits widens what the device may use: confirmed.
        let (view, m) = member_row(swarm_public_key.trim(), member_public_key.trim())?;
        if widens_limits(&m.teams, &m.models, &limits)
            && !native_confirm(
                &app,
                "Remove these limits?",
                &format!("Remove the limits on “{}” in “{}”? From its next pass it can use what the group offers without them.", label_for_dialog(&m.label, 60), dialog_text(&view.label, 60)),
                "Remove limits",
            )
        {
            return Err(CANCELLED.into());
        }
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::set_member_limits(&swarms_dir(), swarm_public_key.trim(), member_public_key.trim(), &limits)
    };
    run().map_err(crate::app_text::err_for_app)
}

/// Fix plan H (H17, owner): renew a member's device by hand while automatic renewal is off (its next
/// renewal goes through, once). Confirmed in a native dialog with the device's code.
#[tauri::command(async)]
fn swarm_renew_member(app: tauri::AppHandle, swarm_public_key: String, member_public_key: String) -> Result<(), String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<(), String> {
        let (swarm, member) = (swarm_public_key.trim(), member_public_key.trim());
        let (view, m) = member_row(swarm, member)?;
        // Third review (L5): the code first.
        let msg = format!(
            "Device code:\n{}\n\nRenew “{}”'s pass in “{}”? It keeps what it was approved for, for as long as before.",
            code_text(&m.device_code),
            label_for_dialog(&m.label, 60),
            dialog_text(&view.label, 60)
        );
        if !native_confirm(&app, "Renew this device?", &msg, "Renew") {
            return Err(CANCELLED.into());
        }
        // Third review (L8): `allow_renewal` checks again under the lock (auto-renew switched on while
        // the dialog was open: refused, nothing set).
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::allow_renewal(&swarms_dir(), swarm, member)
    };
    run().map_err(crate::app_text::err_for_app)
}

/// The limits sent with an approval or a change (H18): none when neither list was sent; a list not
/// sent stays as the record holds it, an empty one clears it.
fn limits_arg(teams: Option<Vec<String>>, models: Option<Vec<String>>) -> Result<Option<openhydra_agent::swarms::MemberLimits>, String> {
    let l = openhydra_agent::swarms::MemberLimits::cleaned(teams.as_deref(), models.as_deref())?;
    Ok((!l.is_empty()).then_some(l))
}

/// The limits, as a line for a confirmation (empty: none set by this approval).
fn limits_text(l: Option<&openhydra_agent::swarms::MemberLimits>) -> String {
    let Some(l) = l else { return String::new() };
    let list = |v: &[String]| v.iter().map(|x| dialog_text(x, 40)).collect::<Vec<_>>().join(", ");
    let mut parts = Vec::new();
    match l.models.as_deref() {
        Some([]) => parts.push("Any of the group's models.".to_string()),
        Some(m) => parts.push(format!("Only these models: {}.", list(m))),
        None => {}
    }
    match l.teams.as_deref() {
        Some([]) => {}
        Some(t) => parts.push(format!("Teams: {}.", list(t))),
        None => {}
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(" {}", parts.join(" "))
    }
}

/// Fix plan H (H4): the confirmation before approving a waiting device.
fn approve_pending_message(group: &str, a: &openhydra_agent::swarms::PendingApproval, limits: Option<&openhydra_agent::swarms::MemberLimits>) -> String {
    // Third review (L5): the code first, before any text from the member.
    format!(
        "Device code:\n{}\n\nOnly approve if it matches what they read to you.\n\nApprove “{}” into “{group}”? This device will be able to {}.{}{}",
        code_text(&a.device_code),
        label_for_dialog(&a.label, 60),
        grant_text(a.grants),
        limits_text(limits),
        existing_text(a.existing)
    )
}

/// Fix plan G (Sam, 2 Dec 2026): the gateway's on-demand swarm reads: the swarms it is reconnecting
/// to now and the last read (what "Reconnecting to your swarm…" would show).
#[tauri::command(async)]
fn swarm_reconnect_state() -> serde_json::Value {
    fetch_status(GATEWAY_STATUS_PORT, "/status").map(|s| s["swarms"].clone()).unwrap_or(serde_json::Value::Null)
}

/// Fix plan J (F29): how far this machine's clock is off its bootstrap's, as the gateway measured it
/// (display only: every validity decision uses the local clock). `{state, skew_ms}`; null before
/// the gateway has compared.
#[tauri::command(async)]
fn clock_skew() -> serde_json::Value {
    fetch_status(GATEWAY_STATUS_PORT, "/status")
        .map(|s| serde_json::json!({"state": s["network"]["clock_skew_state"], "skew_ms": s["network"]["clock_skew_ms"]}))
        .unwrap_or(serde_json::Value::Null)
}

/// Fix plan A: whether this app's gateway is reachable from outside: a relay circuit held, or (review
/// 8 Dec, #11) a confirmed public address of its own: the rule an invite is made by.
#[tauri::command(async)]
fn swarm_reachable() -> bool {
    fetch_status(GATEWAY_STATUS_PORT, "/status").is_some_and(|s| openhydra_agent::swarms::reach_how(&s["network"]).is_some())
}

/// An invite, checked, for the join dialog (who it's from, which swarm, until when).
#[tauri::command]
fn preview_swarm_invite(invite: String) -> Result<serde_json::Value, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<serde_json::Value, String> {
        let i = openhydra_agent::swarms::preview_invite(invite.trim(), now_unix_ms())?;
        Ok(serde_json::json!({
            "swarm_public_key": i.swarm_public_key,
            "swarm_label": i.swarm_label,
            "expires_at": i.expires_at,
            // Fix plan H (H8): the owner's signed choice (every invite has a code, so the code said
            // nothing). An invite from before the flag reads false: the owner approves by hand.
            "approves_by_itself": i.auto_approve,
        }))
    };
    run().map_err(crate::app_text::err_for_app)
}

/// Join a swarm with an invite: requests from the consumer key and the provider key (so this
/// machine can serve the swarm too), sent by the running gateway until the owner answers.
#[tauri::command(async)]
fn swarm_join(invite: String, label: String) -> Result<openhydra_agent::SwarmView, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<openhydra_agent::SwarmView, String> {
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let provider = swarm_provider_identity_path();
        openhydra_agent::swarms::request_join_at(&swarms_dir(), invite.trim(), &swarm_identity_path(), Some(&provider), Some(&swarm_control_identity_path()), label.trim(), now_unix_ms())
    };
    run().map_err(crate::app_text::err_for_app).map(crate::app_text::view_for_app)
}

/// The owner approves a request that came in online (grant: member, consume or provide; none =
/// what was asked, within what its invite allowed). Fix plan H: confirmed in a native dialog naming
/// the device, what it will be able to do and its code (H4); `teams`/`models` limit what it may use
/// (H18; neither sent: what its record keeps).
#[tauri::command(async)]
fn swarm_approve_pending(
    app: tauri::AppHandle,
    swarm_public_key: String,
    member_public_key: String,
    grant: Option<String>,
    teams: Option<Vec<String>>,
    models: Option<Vec<String>>,
) -> Result<(), String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<(), String> {
        let caps = pending_grant(grant.as_deref())?;
        let limits = limits_arg(teams, models)?;
        let (swarm, member) = (swarm_public_key.trim(), member_public_key.trim());
        let preview = openhydra_agent::swarms::preview_pending_approval(&swarms_dir(), swarm, member, caps, now_unix_ms())?;
        if preview.grants == 0 {
            return Err("this device's invite doesn't allow that".into());
        }
        let (group, _) = swarm_label_of(swarm);
        if !native_confirm(&app, "Approve this device?", &approve_pending_message(&group, &preview, limits.as_ref()), "Approve") {
            return Err(CANCELLED.into());
        }
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::approve_pending_with(
            &swarms_dir(),
            swarm,
            member,
            caps,
            limits.as_ref(),
            openhydra_agent::swarms::DEFAULT_CREDENTIAL_TTL_SECS,
            now_unix_ms(),
        )
        .map(|_| ())
    };
    run().map_err(crate::app_text::err_for_app)
}

/// Fix plan G: try the owners now (the swarm page opened, or "Try now"): the running node's
/// enrollment back-off starts over for `swarm_public_key`, or for every member swarm when none.
#[tauri::command(async)]
fn swarm_retry_now(swarm_public_key: Option<String>) -> Result<usize, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<usize, String> {
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::request_retry_now(&swarms_dir(), swarm_public_key.as_deref().map(str::trim), now_unix_ms())
    };
    run().map_err(crate::app_text::err_for_app)
}

#[tauri::command(async)]
fn swarm_deny_pending(swarm_public_key: String, member_public_key: String) -> Result<(), String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<(), String> {
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::deny_pending(&swarms_dir(), swarm_public_key.trim(), member_public_key.trim())
    };
    run().map_err(crate::app_text::err_for_app)
}

/// M3: every swarm on this node, as redacted views (no group secret). Owner + member. Fix plan H
/// (H2): each with what this computer's provider advertises to it now (empty when it isn't running).
#[tauri::command(async)]
fn list_swarms() -> Result<Vec<openhydra_agent::SwarmView>, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<Vec<openhydra_agent::SwarmView>, String> {
        let mut views = openhydra_agent::swarms::list_swarms(&swarms_dir())?;
        let provider = fetch_status(PROVIDER_STATUS_PORT, "/status");
        openhydra_agent::swarms::apply_advertised(&mut views, provider.as_ref().map(|s| &s["swarms"]), now_unix_ms());
        Ok(views)
    };
    run().map_err(crate::app_text::err_for_app).map(crate::app_text::views_for_app)
}

/// A swarm's label and whether we own it, for a dialog ("this group" if it isn't found).
fn swarm_label_of(swarm_public_key: &str) -> (String, bool) {
    openhydra_agent::swarms::list_swarms(&swarms_dir())
        .ok()
        .and_then(|v| v.into_iter().find(|s| s.swarm_public_key == swarm_public_key.trim()))
        .map(|s| (dialog_text(&s.label, 60), matches!(s.role, openhydra_agent::SwarmRole::Owner)))
        .unwrap_or_else(|| ("this group".to_string(), false))
}

/// M3: create a swarm (generate the group keypair, persist an owner record). Returns its view.
#[tauri::command(async)]
fn create_swarm(label: String) -> Result<openhydra_agent::SwarmView, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<openhydra_agent::SwarmView, String> {
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::create_swarm(&swarms_dir(), label.trim(), now_unix_ms())
    };
    run().map_err(crate::app_text::err_for_app).map(crate::app_text::view_for_app)
}

/// The enrollment requests a member emits, one per key (M5 dedicated control identity; fix plan H,
/// H3: the provider key too, so a member added by request code can serve). *Consume* fills
/// `consume` (from the consumer key), *control* `control` (from the control key), *member* `consume`
/// and `provide` (from the provider key) — the member sends whichever are present to the owner in
/// one message.
#[derive(serde::Serialize)]
struct EnrollRequests {
    consume: Option<openhydra_agent::EnrollmentRequestExport>,
    control: Option<openhydra_agent::EnrollmentRequestExport>,
    provide: Option<openhydra_agent::EnrollmentRequestExport>,
    /// Fix plan H (H3, Sam 8 Dec 2026): every request above in one `openhydra:enroll-bundle:` code,
    /// the one the member sends.
    bundle: String,
    /// The device code to read out to the owner: always, over every key in `bundle` (review 8 Dec,
    /// #1); the keys are also bound into one device when the group's key was given.
    device_code: String,
}

/// Which keys a request code asks for, by `role`: (consume, provide, control).
fn request_keys(role: Option<&str>) -> Result<(bool, bool, bool), String> {
    match role.unwrap_or("member") {
        "member" | "" => Ok((true, true, false)),
        "consume" => Ok((true, false, false)),
        "control" => Ok((false, false, true)),
        "both" => Ok((true, false, true)),
        "all" => Ok((true, true, true)),
        other => Err(format!("invalid role '{other}' (expected member|consume|control|both|all)")),
    }
}

/// M3/M5 (member): build the signed enrollment request(s) to send a swarm owner out-of-band. `swarm`
/// is an optional public-key hint (e.g. from a card) of which swarm to join. `role` selects which
/// identities to request from: `member` (default, fix plan H, H3: the consumer key and the provider
/// key, to use and serve), `consume` (consumer key only), `control` (control key — grants no serve
/// access), `both` (consumer and control keys) or `all` (all three). Each key binds its own
/// credential.
#[tauri::command(async)]
fn swarm_enroll_request(
    swarm: Option<String>,
    label: String,
    role: Option<String>,
) -> Result<EnrollRequests, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<EnrollRequests, String> {
        let hint = swarm.as_deref().unwrap_or("").trim().to_string();
        let label = label.trim().to_string();
        let now = now_unix_ms();
        let (want_consume, want_provide, want_control) = request_keys(role.as_deref())?;
        let request = |want: bool, key: PathBuf| -> Result<Option<openhydra_agent::EnrollmentRequestExport>, String> {
            if want {
                openhydra_agent::swarms::enroll_request_at(&key, &hint, &label, now).map(Some)
            } else {
                Ok(None)
            }
        };
        let (consumer, provider, control) = (swarm_identity_path(), swarm_provider_identity_path(), swarm_control_identity_path());
        let keys: Vec<(&str, &std::path::Path)> = [("consume", want_consume, consumer.as_path()), ("provide", want_provide, provider.as_path()), ("control", want_control, control.as_path())]
            .into_iter()
            .filter(|(_, w, _)| *w)
            .map(|(r, _, p)| (r, p))
            .collect();
        let (bundle, device_code) = openhydra_agent::swarms::request_bundle_at(&keys, &hint, &label, now)?;
        Ok(EnrollRequests {
            consume: request(want_consume, consumer)?,
            control: request(want_control, control)?,
            provide: request(want_provide, provider)?,
            bundle,
            device_code,
        })
    };
    run().map_err(crate::app_text::err_for_app)
}

/// Fix plan H (H3, owner): what a request code holds (a bundle or a bare code): its roles, name,
/// group, the code to check with the member, each key; every signature checked, nothing approved.
#[tauri::command]
fn preview_request_code(request: String, swarm_public_key: Option<String>) -> Result<openhydra_agent::swarms::RequestCodePreview, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<openhydra_agent::swarms::RequestCodePreview, String> {
        // Third review (M2): with `existing` from this computer's record of the group.
        openhydra_agent::swarms::preview_request_code_in(&swarms_dir(), request.trim(), swarm_public_key.as_deref().map(str::trim))
    };
    run().map_err(crate::app_text::err_for_app)
}

/// M3 (owner): preview an incoming enrollment request — verifies the member's signature and returns
/// their identity + fingerprint to confirm out-of-band, without approving.
#[tauri::command]
fn preview_enroll_request(request: String) -> Result<openhydra_agent::EnrollmentRequest, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<openhydra_agent::EnrollmentRequest, String> {
        openhydra_agent::swarms::preview_enrollment_request(&request)
    };
    run().map_err(crate::app_text::err_for_app)
}

/// The credential(s) an owner returns to a member (M5 dedicated control identity). *Consume* fills
/// `consume` (a `CAP_SERVE` credential on the member's consumer key); *control* fills `control` (a
/// `CAP_CONTROL`-only credential on the member's control key); *both* fills both; *member* fills
/// `consume` and `provide` (a `CAP_PROVIDE` credential on the member's provider key, fix plan H, H3).
#[derive(serde::Serialize)]
struct ApprovedCredentials {
    consume: Option<openhydra_agent::ApprovedCredential>,
    control: Option<openhydra_agent::ApprovedCredential>,
    provide: Option<openhydra_agent::ApprovedCredential>,
    /// Fix plan H (H3): every pass above in one `openhydra:credential-bundle:` code, for the member
    /// to paste once.
    bundle: String,
}

/// What an owner's grant allows a bundled request's keys at most (each also within its role).
fn bundle_grant(grant: Option<&str>) -> Result<u32, String> {
    use openhydra_agent::{CAP_CONTROL, CAP_PROVIDE, CAP_SERVE};
    match grant.unwrap_or("consume") {
        "consume" | "" => Ok(CAP_SERVE),
        "member" => Ok(CAP_SERVE | CAP_PROVIDE),
        "provide" => Ok(CAP_PROVIDE),
        "control" => Ok(CAP_CONTROL),
        "both" => Ok(CAP_SERVE | CAP_CONTROL),
        "all" => Ok(CAP_SERVE | CAP_PROVIDE | CAP_CONTROL),
        other => Err(format!("invalid grant '{other}' (expected member|consume|provide|control|both|all)")),
    }
}

/// A role in a confirmation.
fn role_words(role: &str) -> &'static str {
    match role {
        "consume" => "use the group's models",
        "provide" => "serve their models to the group",
        "control" => "control your rigs' model sharing",
        _ => "use the group's models",
    }
}

/// Fix plan H (H3): the confirmation before approving a bundled request code: every key that will
/// get a pass, by role, and the code to check.
fn approve_bundle_message(group: &str, p: &openhydra_agent::swarms::RequestCodePreview, granted: &[&str], limits: Option<&openhydra_agent::swarms::MemberLimits>) -> String {
    let lines: Vec<String> = p
        .keys
        .iter()
        .filter(|k| granted.contains(&k.role.as_str()))
        .map(|k| format!("• {} (key {})", role_words(&k.role), code_text(&k.fingerprint)))
        .collect();
    // Review 8 Dec (#1): the code over every key, bound or not: what the member reads out. Third
    // review (L5): first, before any text from the member.
    format!(
        "Device code:\n{}\n\nOnly approve if it matches what they read to you.\n\nApprove “{}” into “{group}”? They will be able to:\n{}{}{}",
        code_text(&p.code),
        label_for_dialog(&p.label, 60),
        lines.join("\n"),
        limits_text(limits),
        existing_text(p.existing.as_deref())
    )
}

/// The capabilities a request-code approval gives each key, by `grant`: (consume key, provide key,
/// control key); 0 = no credential. `member` (use and serve) needs the provider key's request.
fn request_grant(grant: Option<&str>, has_provide: bool, has_control: bool) -> Result<(u32, u32, u32), String> {
    match grant.unwrap_or("consume") {
        "consume" | "" => Ok((openhydra_agent::CAP_SERVE, 0, 0)),
        "member" if has_provide => Ok((openhydra_agent::CAP_SERVE, openhydra_agent::CAP_PROVIDE, 0)),
        "member" => Err("this request code can't serve: it has no serving key. Ask them for a new request code, or choose Use only".into()),
        "control" => Ok((0, 0, openhydra_agent::CAP_CONTROL)),
        "both" if has_control => Ok((openhydra_agent::CAP_SERVE, 0, openhydra_agent::CAP_CONTROL)),
        "both" => Err("grant 'both' needs the member's control request too (control_request)".into()),
        other => Err(format!("invalid grant '{other}' (expected member|consume|control|both)")),
    }
}

/// M3/M5 (owner): approve enrollment request(s) into signed credential(s) valid for `ttl_secs`
/// (default 90 days), records the member(s), returns the credential(s) to send back out-of-band.
///
/// `grant` selects the capability: `consume` (default) → a serve credential over `request`; `control`
/// → a `CAP_CONTROL`-only credential over `request`; `both` → a serve credential over `request` *and*
/// a control credential over `control_request` (the member's two requests bind different keys, so
/// "both" is two credentials). A control credential lets that device flip this owner's rig models'
/// scope via `swarm_remote_scope` — grant it only to your own trusted devices; it carries no serve
/// access.
#[allow(clippy::too_many_arguments)]
#[tauri::command(async)]
fn swarm_approve_member(
    app: tauri::AppHandle,
    swarm_public_key: String,
    request: String,
    control_request: Option<String>,
    provide_request: Option<String>,
    member_label: String,
    ttl_secs: Option<u64>,
    grant: Option<String>,
    teams: Option<Vec<String>>,
    models: Option<Vec<String>>,
) -> Result<ApprovedCredentials, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<ApprovedCredentials, String> {
        // Fix plan H (H3): one bundled code for the whole device.
        if openhydra_agent::swarms::is_request_bundle(&request) {
            let mask = bundle_grant(grant.as_deref())?;
            let limits = limits_arg(teams, models)?;
            let preview = openhydra_agent::swarms::preview_request_code_in(&swarms_dir(), request.trim(), Some(swarm_public_key.trim()))?;
            let granted: Vec<&str> = preview.keys.iter().filter(|k| openhydra_agent::swarms::role_cap(&k.role) & mask != 0).map(|k| k.role.as_str()).collect();
            if granted.is_empty() {
                return Err("that choice grants none of the keys in this request code".into());
            }
            let (group, _) = swarm_label_of(&swarm_public_key);
            if !native_confirm(&app, "Approve group member?", &approve_bundle_message(&group, &preview, &granted, limits.as_ref()), "Approve") {
                return Err(CANCELLED.into());
            }
            let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let a = openhydra_agent::swarms::approve_request_bundle(&swarms_dir(), swarm_public_key.trim(), request.trim(), member_label.trim(), ttl_secs.unwrap_or(90 * 24 * 3600), mask, limits.as_ref(), now_unix_ms())?;
            let of = |role: &str| a.passes.iter().find(|(r, _)| r == role).map(|(_, c)| c.clone());
            return Ok(ApprovedCredentials { consume: of("consume"), provide: of("provide"), control: of("control"), bundle: a.bundle });
        }
        let present = |s: &Option<String>| s.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        let (control_request, provide_request) = (present(&control_request), present(&provide_request));
        let (consume_caps, provide_caps, control_caps) = request_grant(grant.as_deref(), provide_request.is_some(), control_request.is_some())?;
        let limits = limits_arg(teams, models)?;
        // Admitting a member lets their key use (or, with control, re-scope) this owner's private models:
        // confirm who, with the fingerprint the user is told to check out-of-band. The request a grant
        // of control alone binds is `request` itself (the member's control key's request).
        let (consume_req, control_req) = if grant.as_deref() == Some("control") { (None, Some(request.clone())) } else { (Some(request.clone()), control_request) };
        let can_do = match (consume_caps | provide_caps != 0, control_caps != 0) {
            (false, _) => "control your rigs' model sharing (no access to the models)".to_string(),
            (true, true) => format!("{} and control your rigs' model sharing", grant_text(consume_caps | provide_caps)),
            (true, false) => grant_text(consume_caps | provide_caps).to_string(),
        };
        let (swarm_label, _) = swarm_label_of(&swarm_public_key);
        let (mut fps, mut labels, mut member_keys) = (Vec::new(), Vec::new(), Vec::new());
        for req in [consume_req.as_deref(), provide_request.as_deref().filter(|_| provide_caps != 0), control_req.as_deref().filter(|_| control_caps != 0)].into_iter().flatten() {
            let r = openhydra_agent::swarms::preview_enrollment_request(req)?;
            fps.push(code_text(&openhydra_agent::key_fingerprint(&r.member_public_key)));
            labels.push(label_for_dialog(&r.label, 60));
            member_keys.push(r.member_public_key.to_ascii_lowercase());
        }
        labels.dedup();
        let existing = openhydra_agent::swarms::existing_in(&swarms_dir(), swarm_public_key.trim(), &member_keys);
        // Third review (L5): the fingerprints first, before any text from the member.
        let msg = format!(
            "Key fingerprint{}:\n{}\n\nCheck them with the member (in person or by voice) before approving.\n\nApprove “{}” into “{swarm_label}”? They will be able to {can_do}.{}{}",
            if fps.len() == 1 { "" } else { "s" },
            fps.join("\n"),
            labels.join(", "),
            limits_text(limits.as_ref()),
            existing_text(existing)
        );
        if !native_confirm(&app, "Approve group member?", &msg, "Approve") {
            return Err(CANCELLED.into());
        }
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ttl = ttl_secs.unwrap_or(90 * 24 * 3600);
        let label = member_label.trim().to_string();
        // Third review (L2, L9): all the keys together, with a request code's checks, or none.
        let slots = [(consume_req.as_ref(), consume_caps), (provide_request.as_ref(), provide_caps), (control_req.as_ref(), control_caps)];
        let codes: Vec<(String, u32)> = slots.iter().filter_map(|(r, c)| r.filter(|_| *c != 0).map(|r| (r.clone(), *c))).collect();
        let mut issued = openhydra_agent::swarms::approve_request_codes(&swarms_dir(), swarm_public_key.trim(), &codes, &label, ttl, limits.as_ref(), now_unix_ms())?.into_iter();
        let mut take = |r: Option<&String>, c: u32| if r.is_some() && c != 0 { issued.next() } else { None };
        let consume = take(slots[0].0, slots[0].1);
        let provide = take(slots[1].0, slots[1].1);
        let control = take(slots[2].0, slots[2].1);
        let passes: Vec<(String, openhydra_agent::MembershipCredential)> = [("consume", &consume), ("provide", &provide), ("control", &control)]
            .into_iter()
            .filter_map(|(r, c)| c.as_ref().map(|c| (r.to_string(), c.credential.clone())))
            .collect();
        let bundle = openhydra_agent::swarms::pass_bundle(&swarms_dir(), swarm_public_key.trim(), &passes)?;
        Ok(ApprovedCredentials { consume, provide, control, bundle })
    };
    run().map_err(crate::app_text::err_for_app)
}

/// M5 (control member): send a signed `REMOTE_SCOPE_SET` to a rig — flip one of its shared models'
/// scope (`global` | `private` | `device`) from this device. Shells to the agent's `swarm
/// remote-scope` (it needs a live one-shot node to dial the rig), dialing as the **control** key the
/// stored control credential is bound to (see `swarm_control_identity_path`). Returns the rig's ack
/// line (`applied: <model> -> <scope>`), or the rig's refusal / a transport error.
#[tauri::command(async)]
fn swarm_remote_scope(
    app: tauri::AppHandle,
    swarm_public_key: String,
    provider: String,
    model: String,
    scope: String,
) -> Result<String, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<String, String> {
        let scope = scope.trim().to_lowercase();
        if !matches!(scope.as_str(), "global" | "private" | "device") {
            return Err(format!("invalid scope '{scope}' (expected global|private|device)"));
        }
        if scope == "global"
            && !native_confirm(
                &app,
                "Publish on the rig?",
                &format!(
                    "Ask the rig {} to publish “{}” to everyone? It becomes discoverable and usable on the public network, served by that rig. The rig refuses if its owner turned remote publishing off.",
                    dialog_text(&provider, 60),
                    dialog_text(&model, 80)
                ),
                "Publish",
            )
        {
            return Err(CANCELLED.into());
        }
        let bin = agent_binary().ok_or_else(|| {
            "openhydra-agent binary not found (bundle missing its sidecar, or no dev build)".to_string()
        })?;
        // Dial as the key the control credential is bound to — the dedicated control key on the clean path,
        // or the consumer key on the Inc-D fallback (a legacy dual-cap credential). This is the B6 fix: the
        // one-shot control node no longer reuses the gateway's consumer-key PeerId.
        let identity = openhydra_agent::swarms::control_identity_for(
            &swarms_dir(),
            swarm_public_key.trim(),
            &[swarm_control_identity_path(), swarm_identity_path()],
        )?;
        let mut cmd = crate::proc::command(&bin);
        cmd.arg("--identity").arg(identity);
        let settings = load_settings();
        cmd.args(oneshot_network_args(&settings));
        cmd.arg("swarm")
            .arg("remote-scope")
            .arg("--swarm")
            .arg(swarm_public_key.trim())
            .arg("--provider")
            .arg(provider.trim())
            .arg("--model")
            .arg(model.trim())
            .arg("--scope")
            .arg(&scope)
            .arg("--swarms-dir")
            .arg(swarms_dir());
        let out = cmd.output().map_err(|e| format!("run remote-scope: {e}"))?;
        if !out.status.success() {
            return Err(agent_failure(&out.stderr, "remote-scope failed"));
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    run().map_err(crate::app_text::err_for_app)
}

/// M3 (owner): revoke a member by its public key (drops it from the list + adds to the revocation set).
#[tauri::command(async)]
fn swarm_revoke_member(swarm_public_key: String, member_public_key: String) -> Result<(), String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<(), String> {
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::revoke_member(&swarms_dir(), &swarm_public_key, &member_public_key)
    };
    run().map_err(crate::app_text::err_for_app)
}

/// M3 (member): preview a credential before accepting — verifies its signature + expiry and returns
/// the swarm it grants, without persisting.
#[tauri::command(async)]
fn preview_swarm_credential(credential: String) -> Result<serde_json::Value, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<serde_json::Value, String> {
        // Fix plan H (H3): a pass bundle, every pass verified as a bare one is; a bare pass: as before
        // (the credential itself).
        if openhydra_agent::swarms::is_pass_bundle(&credential) {
            return openhydra_agent::swarms::preview_pass_bundle(credential.trim(), now_unix_ms()).and_then(|p| serde_json::to_value(p).map_err(|e| e.to_string()));
        }
        openhydra_agent::swarms::preview_credential(&credential, now_unix_ms()).and_then(|c| serde_json::to_value(c).map_err(|e| e.to_string()))
    };
    run().map_err(crate::app_text::err_for_app)
}

/// Which key a credential binds, by what it grants: control only → the control key; Provide without
/// use → the provider key (fix plan H, H3); anything that uses the swarm → the consumer key.
fn credential_key_kind(caps_control: bool, caps_serve: bool, caps_provide: bool) -> &'static str {
    if caps_control && !caps_serve && !caps_provide {
        "control"
    } else if caps_provide && !caps_serve {
        "provider"
    } else {
        "consumer"
    }
}

/// Accept one credential, binding against the identity its capability implies
/// ([`credential_key_kind`]). The agent's accept then re-verifies the binding and routes storage into
/// the matching slot (Inc A).
fn accept_one_credential(credential: &str, label: &str) -> Result<openhydra_agent::SwarmView, String> {
    let preview = openhydra_agent::swarms::preview_credential(credential, now_unix_ms())?;
    let identity = match credential_key_kind(
        preview.has_capability(openhydra_agent::CAP_CONTROL),
        preview.has_capability(openhydra_agent::CAP_SERVE),
        preview.has_capability(openhydra_agent::CAP_PROVIDE),
    ) {
        "control" => swarm_control_identity_path(),
        "provider" => swarm_provider_identity_path(),
        _ => swarm_identity_path(),
    };
    openhydra_agent::swarms::accept_credential_at(&swarms_dir(), &identity, credential, label, now_unix_ms())
}

/// M3/M5 (member): accept the credential(s) the owner returned — verifies each is signed, bound to the
/// right local identity (control creds → control key, serve creds → consumer key), and unexpired, then
/// persists them. `control_credential` carries the second credential of a "both" grant. Returns the
/// final stored view (both slots populated for "both").
#[tauri::command(async)]
fn swarm_accept_credential(
    credential: String,
    control_credential: Option<String>,
    provide_credential: Option<String>,
    label: Option<String>,
) -> Result<openhydra_agent::SwarmView, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<openhydra_agent::SwarmView, String> {
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let label = label.as_deref().unwrap_or("").trim();
        // Fix plan H (H3): one pass code carrying every pass of the device.
        if openhydra_agent::swarms::is_pass_bundle(&credential) {
            return openhydra_agent::swarms::accept_pass_bundle(
                &swarms_dir(),
                credential.trim(),
                |kind| match kind {
                    "control" => swarm_control_identity_path(),
                    "provider" => swarm_provider_identity_path(),
                    _ => swarm_identity_path(),
                },
                label,
                now_unix_ms(),
            );
        }
        let mut view = accept_one_credential(credential.trim(), label)?;
        for more in [control_credential.as_deref(), provide_credential.as_deref()].into_iter().flatten().map(str::trim).filter(|s| !s.is_empty()) {
            view = accept_one_credential(more, label)?;
        }
        Ok(view)
    };
    run().map_err(crate::app_text::err_for_app).map(crate::app_text::view_for_app)
}

/// M3: forget a swarm entirely (owner: destroys the group key; member: drops our credential).
#[tauri::command(async)]
fn forget_swarm(app: tauri::AppHandle, swarm_public_key: String) -> Result<(), String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<(), String> {
        let (label, owner) = swarm_label_of(&swarm_public_key);
        let ok = if owner {
            native_confirm(
                &app,
                "Delete group?",
                &format!("Delete “{label}”? This destroys its group key: you can't issue any more credentials for it (existing members keep theirs until they expire). A model limited to this group stays limited to it, so nobody can use it until you change its groups."),
                "Delete",
            )
        } else {
            native_confirm(&app, "Leave group?", &format!("Leave “{label}”? You'll drop your credential for it."), "Leave")
        };
        if !ok {
            return Err(CANCELLED.into());
        }
        let _guard = SWARMS_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        openhydra_agent::swarms::forget_swarm(&swarms_dir(), &swarm_public_key)
    };
    run().map_err(crate::app_text::err_for_app)
}

/// The gateway's `--min-authenticity` for the `min_authenticity` setting: `None` for off (or anything
/// unrecognised, rather than passing the gateway a value it would refuse to start with). A2 needs
/// log-prob checks, which the desktop's gateway doesn't run (it has no reference source), so no
/// provider could reach it: a saved "A2" (an unreleased build offered it) is used as A1.
fn gateway_floor(setting: &str) -> Option<&'static str> {
    match setting {
        "A1" | "A2" => Some("A1"),
        _ => None,
    }
}

/// The chat view's error for a gateway reply with a non-success `status` and JSON `body`: the
/// status, the error's type and its message, so the UI can say what to do (e.g. a floor refusal).
/// The UI's error event for a gateway error object (`{ type, message, openhydra? }`). A card's
/// provider that couldn't serve keeps its own message (it is written for people) and its details,
/// which the chat acts on (asks whether to use another provider of the same version).
fn error_event(status: u16, err: &serde_json::Value) -> serde_json::Value {
    let kind = err["type"].as_str().unwrap_or("");
    let msg = err["message"].as_str().unwrap_or("the provider stopped with an error");
    if kind == "payment_required" {
        return serde_json::json!({ "kind": "error", "message": payment_words(msg), "code": kind });
    }
    match err.get("openhydra").filter(|d| d.is_object()) {
        // The gateway's own sentence, in the app's words ("group", never "swarm"; no command hints).
        Some(details) => serde_json::json!({ "kind": "error", "message": app_text::for_app(msg), "code": kind, "details": details }),
        // A provider nobody could reach: the gateway's plain sentence and its code (live run 10 Dec).
        None if PLAIN_GATEWAY_CODES.contains(&kind) => serde_json::json!({ "kind": "error", "message": app_text::for_app(msg), "code": kind }),
        None => serde_json::json!({ "kind": "error", "message": format!("gateway {status} {kind}: {msg}") }),
    }
}

/// Gateway error types whose message is already a sentence for people.
const PLAIN_GATEWAY_CODES: &[&str] = &["card_provider_unavailable", "provider_unreachable", "relays_busy"];

/// What the app says when a peer refused to answer for want of payment (the gateway's 402,
/// `payment_required`): where to fix it, then the peer's own reason.
fn payment_words(msg: &str) -> String {
    let reason = msg.split_once("payment required: ").map_or(msg, |(_, r)| r).trim();
    let lead = "The peer that shares this model asks a price for it. Open a payment channel with it, or top up yours, in Wallet › Payment channels.";
    if reason.is_empty() { lead.to_string() } else { format!("{lead} The peer said: {}", app_text::for_app_remote(reason)) }
}

fn gateway_error(status: u16, body: &str) -> String {
    let v: serde_json::Value = serde_json::from_str(body).unwrap_or_default();
    let kind = v["error"]["type"].as_str().unwrap_or("");
    let msg = v["error"]["message"].as_str().unwrap_or(body);
    if kind == "payment_required" {
        return payment_words(msg);
    }
    // A card's computer that couldn't serve: the gateway's own sentence, in the app's words.
    if PLAIN_GATEWAY_CODES.contains(&kind) {
        return app_text::for_app(msg);
    }
    format!("gateway {status} {kind}: {msg}")
}

// Off the main thread (live test 7 Dec, finding A): it can wait on files, a lock or a program.
#[tauri::command(async)]
fn start_gateway(state: tauri::State<'_, AppState>) -> Result<(), String> {
    let _lifecycle = GATEWAY_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    // A gateway that already runs (the page asked twice, or the watchdog just started it) is left as
    // it is: Ok, nothing new started.
    spawn_gateway(&state)?;
    GATEWAY_WANTED.store(true, std::sync::atomic::Ordering::SeqCst);
    Ok(())
}

/// Start the gateway, under [`GATEWAY_LIFECYCLE`]; one that runs is left as it is ([`start_role`]).
fn spawn_gateway(state: &AppState) -> Result<Start, String> {
    let settings = state.settings.lock().map_err(|e| e.to_string())?.clone();
    let sub = gateway_subcommand(&settings, provider_peer_id());
    spawn_role(&state.gateway, Helper::Gateway, &settings, &sub)
}

/// Fix plan G: the wait before starting a gateway that exited again, after `attempts` starts in a
/// row that didn't last: 2 s, doubling, a minute at most.
fn gateway_restart_delay(attempts: u32) -> std::time::Duration {
    std::time::Duration::from_secs(2).saturating_mul(1u32 << attempts.saturating_sub(1).min(5)).min(std::time::Duration::from_secs(60))
}

/// Whether a helper's last lines say it couldn't listen because the address is taken, and which
/// address when it says (`… 127.0.0.1:9465: Address already in use (os error 48)`).
fn address_in_use(logs: &VecDeque<String>) -> Option<Option<String>> {
    let line = logs.iter().rev().take(8).find(|l| {
        let l = l.to_ascii_lowercase();
        l.contains("address already in use") || l.contains("addrinuse") || l.contains("os error 10048") || l.contains("only one usage of each socket address")
    })?;
    let addr = line.split_whitespace().find_map(|w| {
        let w = w.trim_end_matches(':');
        let (host, port) = w.rsplit_once(':')?;
        (host.parse::<std::net::IpAddr>().is_ok() && port.parse::<u16>().is_ok()).then(|| w.to_string())
    });
    Some(addr)
}

/// The watchdog's look at a gateway that isn't running: whether it ended because an address it
/// needed is taken, and which address when known. The agent says so with its reserved exit status
/// and a marker line naming the address (`openhydra_agent::addr_in_use`), so this needs neither the
/// system's wording nor the last line to have arrived when the exit is seen (confirmation run 11 Dec,
/// Windows: never recognised). It is looked at on every pass while the gateway is down, so the address
/// is filled in once the marker line arrives. An agent from an older build: its last lines, read once
/// per exit (`exit_read`), as before.
fn exit_in_use(running: bool, exit_read: bool, last_exit: Option<i32>, logs: &VecDeque<String>) -> Option<Option<String>> {
    if running {
        return None;
    }
    if last_exit == Some(openhydra_agent::addr_in_use::EXIT_CODE) {
        let marked = openhydra_agent::addr_in_use::address_in(logs.iter().map(String::as_str));
        return Some(marked.or_else(|| address_in_use(logs).flatten()));
    }
    if exit_read {
        None
    } else {
        address_in_use(logs)
    }
}

/// What the page says when the gateway can't start because `addr` (or, when its line didn't say, a
/// port it needs) is taken by another program; `gateway_port` is the Local API port in Settings.
fn port_busy_sentence(addr: Option<&str>, gateway_port: u16) -> String {
    let what = addr.map_or_else(|| "a port the local API needs".to_string(), |a| format!("{a}, which the local API needs"));
    let fix = if addr.is_some_and(|a| a.ends_with(&format!(":{gateway_port}"))) {
        "Quit that program, or choose another Local API port in Settings › Network."
    } else {
        "Quit that program, or restart this device if you can't tell which it is."
    };
    format!("Another program on this device is using {what}, so the local API can't start. OpenHydra tries again about once a minute. {fix}")
}

/// A gateway up this long counts as having lasted: the next exit starts the back-off over.
const GATEWAY_LASTED: std::time::Duration = std::time::Duration::from_secs(120);

/// Fix plan G: the app's gateway takes swarm enrollments, keeps an owner reachable and routes the
/// user's requests: one that exits (a crash, killed) is started again, with back-off, unless the
/// user stopped it or the app is quitting.
fn gateway_watchdog(handle: tauri::AppHandle) {
    let mut attempts: u32 = 0;
    let mut started: Option<std::time::Instant> = None;
    let mut next_try = std::time::Instant::now();
    // Live run 11 Dec: the port was held by a leftover gateway and this one restarted 7–8 times.
    let mut busy: Option<String> = None;
    // This exit's last lines were read (once per exit: a start clears them).
    let mut exit_read = false;
    loop {
        std::thread::sleep(std::time::Duration::from_secs(2));
        let state = handle.state::<AppState>();
        let (running, in_use) = {
            let mut g = state.gateway.lock().unwrap_or_else(|e| e.into_inner());
            g.reap();
            let running = g.child.is_some();
            let in_use = exit_in_use(running, exit_read, g.last_exit, &g.logs);
            exit_read = !running;
            (running, in_use)
        };
        let now = std::time::Instant::now();
        if running {
            if started.is_some_and(|t| now.saturating_duration_since(t) >= GATEWAY_LASTED) {
                attempts = 0;
            }
            // Up long enough to have listened: the port is its own now.
            if busy.is_some() && started.is_some_and(|t| now.saturating_duration_since(t) >= std::time::Duration::from_secs(10)) {
                busy = None;
                state.gateway.lock().unwrap_or_else(|e| e.into_inner()).status.port_busy = None;
            }
            continue;
        }
        if let Some(addr) = in_use.filter(|_| GATEWAY_WANTED.load(std::sync::atomic::Ordering::SeqCst)) {
            // A helper this app left behind is stopped, and the gateway starts again at once;
            // anything else is said plainly, and tried again with the back-off.
            #[cfg(unix)]
            let freed = stop_leftover_helpers() > 0;
            #[cfg(not(unix))]
            let freed = false;
            if freed {
                attempts = 0;
                next_try = now;
                busy = None;
            } else {
                let port = state.settings.lock().map(|s| s.gateway_port).unwrap_or(16527);
                let sentence = port_busy_sentence(addr.as_deref(), port);
                if busy.as_deref() != Some(sentence.as_str()) {
                    eprintln!("openhydra: {sentence}");
                }
                state.gateway.lock().unwrap_or_else(|e| e.into_inner()).status.port_busy = Some(sentence.clone());
                busy = Some(sentence);
            }
        }
        if now < next_try {
            continue;
        }
        // Checked and started under the lifecycle lock: a stop or a quit is either before (nothing
        // starts) or after (it stops what started).
        let _lifecycle = GATEWAY_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
        let still_down = state.gateway.lock().unwrap_or_else(|e| e.into_inner()).child.is_none();
        if !GATEWAY_WANTED.load(std::sync::atomic::Ordering::SeqCst) || !still_down {
            continue;
        }
        attempts = attempts.saturating_add(1);
        next_try = now + gateway_restart_delay(attempts);
        match spawn_gateway(&state) {
            Ok(Start::AlreadyRunning) => {}
            Ok(Start::Started) => {
                started = Some(now);
                // Still said while the new start tries the port.
                state.gateway.lock().unwrap_or_else(|e| e.into_inner()).status.port_busy = busy.clone();
                eprintln!("openhydra: the gateway exited; started it again (attempt {attempts})");
            }
            Err(e) => eprintln!("openhydra: the gateway exited and couldn't be started again: {e}"),
        }
    }
}

/// The gateway's `serve` subcommand and flags, for the app's provider `provider_id` (its peer id,
/// when its key exists).
fn gateway_subcommand(settings: &Settings, provider_id: Option<String>) -> Vec<String> {
    let mut sub = vec![
        "serve".to_string(),
        "--bind".into(),
        format!("127.0.0.1:{}", settings.gateway_port),
    ];
    // #7: mark our own provider so the gateway never settles credit against itself on a
    // self-serve. Computed from the provider identity key (stable across runs).
    if let Some(id) = provider_id {
        sub.push("--self-provider".into());
        sub.push(id);
        // And where it listens, so the gateway dials it directly on loopback: without this it has
        // to find its own provider like any other peer, and with LAN discovery off (or no network)
        // it couldn't, so the user's own models failed. Works whether sharing starts before or
        // after the gateway.
        sub.extend(self_provider_addr_args(PROVIDER_PORT));
    }
    // Persist earned reputation + give-side credit across restarts (separate redb from the
    // provider role — redb allows a single writer process per file).
    sub.push("--db".into());
    sub.push(openhydra_dir().join("gateway-ledger.redb").to_string_lossy().into_owned());
    // M2: route to imported `.openhydra` cards (verified providers dialable by peer id without
    // discovery). Hot-reloaded, so a card imported while the gateway runs takes effect immediately.
    sub.push("--cards-file".into());
    sub.push(cards_file_path().to_string_lossy().into_owned());
    // M4-base: present a held swarm membership credential so a private (swarm-scoped) provider serves
    // us. The credential is bound to this same `desktop-consumer.key` (see `swarm_identity_path`).
    sub.push("--swarms-dir".into());
    sub.push(swarms_dir().to_string_lossy().into_owned());
    // D1: the desktop replays prompts for audits only when the user turned it on.
    sub.push("--audit-replay".into());
    sub.push(if settings.audit_replay { "on" } else { "off" }.into());
    sub.extend(tokenizer_args(&settings));
    // D2: the user's floor on which providers serve them, enforced.
    if let Some(tier) = gateway_floor(&settings.min_authenticity) {
        sub.extend(["--min-authenticity".into(), tier.into(), "--assurance".into(), "gate".into()]);
    }
    // Payment channels: pay for priced answers from them.
    sub.extend(channel_args(&settings.channels, false));
    sub
}

/// What stopping sharing did: `finishing` answers were in flight, so the provider takes no new
/// requests, finishes those, and stops by itself (0 = it has stopped).
#[derive(Serialize, Default)]
struct StopAnswer {
    finishing: u64,
}

/// Stop sharing. Answers being given are finished first (sharing scheduler, stage 1): the provider
/// is asked to stop over its status API, and goes when they are done; [`stop_provider_now`] doesn't
/// wait. With nothing in flight it stops at once, as before.
#[tauri::command(async)]
fn stop_provider(state: tauri::State<'_, AppState>) -> StopAnswer {
    let _one_at_a_time = PROVIDER_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    set_sharing_enabled(&state, false); // user turned sharing off — don't resume on next launch
    set_kept_pause(&state, None); // and a pause ends with the sharing it paused
    let (running, stopping) = state.provider.lock().map(|r| (r.status.running, r.status.stopping)).unwrap_or((false, false));
    if !running {
        return StopAnswer::default();
    }
    let finishing = answers_in_flight();
    if finishing > 0 && (stopping || post_control(PROVIDER_STATUS_PORT, "stop").is_ok()) {
        if let Ok(mut r) = state.provider.lock() {
            r.status.stopping = true;
        }
        return StopAnswer { finishing };
    }
    stop_provider_at_once(&state);
    StopAnswer::default()
}

/// Stop sharing now, cutting short any answer being given (the user chose not to wait).
#[tauri::command(async)]
fn stop_provider_now(state: tauri::State<'_, AppState>) {
    let _one_at_a_time = PROVIDER_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    set_sharing_enabled(&state, false);
    set_kept_pause(&state, None);
    stop_provider_at_once(&state);
}

/// Take the provider down without waiting for its answers: asked over its status API to leave now
/// (so it still tells the network, also where no signal can be sent), then stopped as any agent.
fn stop_provider_at_once(state: &AppState) {
    let running = state.provider.lock().map(|r| r.status.running).unwrap_or(false);
    let asked = running && ask_provider_to_leave_now();
    let child = state.provider.lock().expect("role lock").take_child();
    stop_agents_each(child.map(|c| (c, asked)));
}

/// `POST /control/stop?now=1` to the provider, with a short wait: it may be busy or gone.
fn ask_provider_to_leave_now() -> bool {
    post_control_within(PROVIDER_STATUS_PORT, "stop?now=1", std::time::Duration::from_secs(1)).is_ok()
}

/// `POST /control/stop?now=1` to the gateway, with a short wait. Its requests in flight are cut, as
/// every stop of the gateway always did (the app restarts it, or quits); it tells the network it is
/// leaving and exits by itself. Only this app's gateway agrees: the request carries this run's token.
fn ask_gateway_to_leave_now() -> bool {
    post_control_within(GATEWAY_STATUS_PORT, "stop?now=1", std::time::Duration::from_secs(1)).is_ok()
}

/// The provider's serve gate (open, paused, held, stopping; answers in flight), from its status.
fn provider_gate() -> Option<serde_json::Value> {
    fetch_status(PROVIDER_STATUS_PORT, "/status/gate")
}

/// Answers the provider is giving now (0 when it can't be asked).
fn answers_in_flight() -> u64 {
    provider_gate().and_then(|g| g.get("in_flight").and_then(serde_json::Value::as_u64)).unwrap_or(0)
}

/// The pause to start a provider with, if the user's pause still holds: 0 = until they resume,
/// otherwise the unix ms it ends at. One that has run out is forgotten.
fn kept_pause(state: &AppState) -> Option<u64> {
    let kept = state.settings.lock().ok()?.share_paused_until_ms?;
    if kept != 0 && kept <= unix_ms() {
        set_kept_pause(state, None);
        return None;
    }
    Some(kept)
}

fn set_kept_pause(state: &AppState, until_ms: Option<u64>) {
    if let Ok(mut s) = state.settings.lock() {
        if s.share_paused_until_ms != until_ms {
            s.share_paused_until_ms = until_ms;
            let _ = store_settings(&s);
        }
    }
}

fn unix_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Pause sharing (sharing scheduler, stage 1): people asking are told this computer is closed (at
/// no cost to its standing), its models leave the lists, and answers being given finish. Until
/// `until_ms` (unix ms), or until resumed. The user's own chats go on. Returns the gate.
#[tauri::command(async)]
fn pause_sharing(app: tauri::AppHandle, state: tauri::State<'_, AppState>, until_ms: Option<u64>) -> Result<serde_json::Value, String> {
    if !state.provider.lock().map(|r| r.status.running && !r.status.stopping).unwrap_or(false) {
        return Err("Start sharing first".into());
    }
    let action = match until_ms {
        Some(until) => format!("pause?until_ms={until}"),
        None => "pause".to_string(),
    };
    let answer = post_control(PROVIDER_STATUS_PORT, &action)?;
    set_kept_pause(&state, Some(until_ms.unwrap_or(0)));
    refresh_tray_soon(&app);
    Ok(answer.get("gate").cloned().unwrap_or_default())
}

/// End a pause. The engine is warmed first, then the models are listed again. Returns the gate.
#[tauri::command(async)]
fn resume_sharing(app: tauri::AppHandle, state: tauri::State<'_, AppState>) -> Result<serde_json::Value, String> {
    if !state.provider.lock().map(|r| r.status.running && !r.status.stopping).unwrap_or(false) {
        return Err("Start sharing first".into());
    }
    let answer = post_control(PROVIDER_STATUS_PORT, "resume")?;
    set_kept_pause(&state, None);
    refresh_tray_soon(&app);
    Ok(answer.get("gate").cloned().unwrap_or_default())
}

#[tauri::command(async)]
fn stop_gateway(state: tauri::State<'_, AppState>) {
    let child = {
        let _lifecycle = GATEWAY_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
        GATEWAY_WANTED.store(false, std::sync::atomic::Ordering::SeqCst);
        state.gateway.lock().expect("role lock").take_child()
    };
    stop_gateway_agent(child);
}

/// One bootstrap address in `check_bootstraps`' answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct BootstrapCheckRow {
    address: String,
    /// `answered`, `no_answer`, `unparsable`, or `not_used` (one of OpenHydra's in a private
    /// deployment: never dialled).
    status: String,
    /// Milliseconds from the dial to the answer or to giving up (0 when not dialled).
    ms: u64,
    /// Why it didn't answer, in a few words.
    detail: Option<String>,
    /// Built into this version (not from the user's list).
    #[serde(default)]
    built_in: bool,
}

/// Seconds each bootstrap is given, and the most the whole check may take before it is stopped.
const BOOTSTRAP_CHECK_SECS: u64 = 5;
const BOOTSTRAP_CHECK_LIMIT: std::time::Duration = std::time::Duration::from_secs(15);

/// The addresses a check dials for the saved settings, and the rows it answers without dialling.
fn bootstrap_check_plan(s: &Settings) -> (Vec<String>, Vec<BootstrapCheckRow>) {
    let builtin = builtin_bootstraps();
    let (mut dial, mut skip) = (Vec::new(), Vec::new());
    for b in effective_bootstraps(s) {
        if !s.public_network && openhydra_agent::is_openhydra_bootstrap(&b) {
            skip.push(BootstrapCheckRow {
                built_in: builtin.contains(&b),
                address: b,
                status: "not_used".into(),
                ms: 0,
                detail: Some("OpenHydra's own server: a private deployment doesn't use it".into()),
            });
        } else {
            dial.push(b);
        }
    }
    (dial, skip)
}

/// The agent's `check-bootstraps` arguments for `addrs`: global flags first (the private network
/// key in a private deployment), every address its own argument after `--`.
fn bootstrap_check_args(s: &Settings, addrs: &[String]) -> Vec<std::ffi::OsString> {
    let mut out: Vec<std::ffi::OsString> = Vec::new();
    let key = s.network_key_file.trim();
    if !s.public_network && !key.is_empty() {
        out.extend(["--private-network-key-file".into(), key.into()]);
    }
    out.extend(["check-bootstraps".into(), "--within-secs".into(), BOOTSTRAP_CHECK_SECS.to_string().into(), "--".into()]);
    out.extend(addrs.iter().map(Into::into));
    out
}

/// Run `cmd` and return its standard output, stopping it after `limit`.
fn output_within(mut cmd: std::process::Command, limit: std::time::Duration) -> Result<(std::process::ExitStatus, String, String), String> {
    use std::io::Read;
    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
    let mut out_pipe = child.stdout.take().ok_or("no output")?;
    let mut err_pipe = child.stderr.take().ok_or("no output")?;
    let out = std::thread::spawn(move || { let mut s = String::new(); let _ = out_pipe.read_to_string(&mut s); s });
    let err = std::thread::spawn(move || { let mut s = String::new(); let _ = err_pipe.read_to_string(&mut s); s });
    let deadline = std::time::Instant::now() + limit;
    let status = loop {
        if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
            break st;
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err("The check took too long and was stopped".into());
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    Ok((status, out.join().unwrap_or_default(), err.join().unwrap_or_default()))
}

/// Settings › Network › "Check they answer": whether each saved bootstrap answers, from a throwaway
/// identity (nothing announced, no request, no reservation), all at once, 5 s each.
#[tauri::command(async)]
fn check_bootstraps(state: tauri::State<'_, AppState>) -> Result<Vec<BootstrapCheckRow>, String> {
    let settings = state.settings.lock().map_err(|e| e.to_string())?.clone();
    let (dial, skip) = bootstrap_check_plan(&settings);
    let mut rows: Vec<BootstrapCheckRow> = Vec::new();
    if !dial.is_empty() {
        let bin = agent_binary().ok_or("openhydra-agent binary not found (bundle is missing its sidecar, or no dev build)")?;
        let mut cmd = crate::proc::command(&bin);
        cmd.args(bootstrap_check_args(&settings, &dial)).env("RUST_LOG", "error");
        let (status, out, err) = output_within(cmd, BOOTSTRAP_CHECK_LIMIT)?;
        if !status.success() {
            return Err(agent_failure(err.as_bytes(), "the check failed"));
        }
        rows = serde_json::from_str(out.trim()).map_err(|e| format!("the check's answer couldn't be read: {e}"))?;
        let builtin = builtin_bootstraps();
        for r in &mut rows {
            r.built_in = builtin.contains(&r.address);
        }
    }
    rows.extend(skip);
    Ok(rows)
}

/// What `apply_network_settings` did (see the contract, docs/plans-2026-12-09).
#[derive(Debug, Default, Serialize)]
struct ApplyNetwork {
    /// The local API was restarted.
    gateway: bool,
    /// Sharing was restarted.
    sharing: bool,
    /// Above 0: nothing was restarted, because sharing is giving this many answers now.
    finishing: u64,
}

/// Restart the helpers that run with network settings other than the saved ones, as the existing
/// restarts do. Never while sharing is giving answers, unless `force`: then it says how many and
/// restarts nothing. Nothing that isn't running is started.
#[tauri::command(async)]
fn apply_network_settings(state: tauri::State<'_, AppState>, force: Option<bool>) -> Result<ApplyNetwork, String> {
    let settings = state.settings.lock().map_err(|e| e.to_string())?.clone();
    let wanted = network_restart(&state, &settings);
    if wanted.sharing && !force.unwrap_or(false) {
        let finishing = answers_in_flight();
        if finishing > 0 {
            return Ok(ApplyNetwork { finishing, ..Default::default() });
        }
    }
    let mut done = ApplyNetwork::default();
    if wanted.gateway {
        let _lifecycle = GATEWAY_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
        // Still the one that needs it (not stopped or restarted meanwhile).
        if waits_for_restart(&state.gateway, Helper::Gateway, &settings) {
            let child = state.gateway.lock().map_err(|e| e.to_string())?.take_child();
            stop_gateway_agent(child);
            spawn_gateway(&state)?;
            done.gateway = true;
        }
    }
    if wanted.sharing {
        let _one_at_a_time = PROVIDER_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
        if waits_for_restart(&state.provider, Helper::Provider, &settings) {
            stop_provider_at_once(&state);
            start_provider_now(state.clone())?;
            done.sharing = true;
        }
    }
    Ok(done)
}

/// `network_files()`: what the chosen key and allowlist files say now.
#[derive(Debug, Serialize, PartialEq, Eq)]
struct NetworkFiles {
    network_key: Option<NetworkKeyFile>,
    allow_peers: Option<AllowPeersFile>,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
struct NetworkKeyFile {
    path: String,
    fingerprint: Option<String>,
    error: Option<String>,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
struct AllowPeersFile {
    path: String,
    peers: Option<usize>,
    error: Option<String>,
}

/// The most of a key file that is read (a key file is about 80 bytes).
const NETWORK_KEY_MAX_BYTES: u64 = 4096;
/// The most of an allowlist file that is read.
const ALLOW_PEERS_MAX_BYTES: u64 = 1 << 20;

/// A file's text, refusing one larger than `max` bytes.
fn read_small_file(path: &std::path::Path, max: u64) -> Result<String, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("Couldn't read the file: {e}"))?;
    if !meta.is_file() || meta.len() > max {
        return Err(format!("Couldn't read the file: not a file of at most {max} bytes"));
    }
    std::fs::read_to_string(path).map_err(|e| format!("Couldn't read the file: {e}"))
}

/// The fingerprint of the private network key in `path` (the key itself is never returned).
fn network_key_fingerprint(path: &std::path::Path) -> Result<String, String> {
    let text = read_small_file(path, NETWORK_KEY_MAX_BYTES)?;
    let key = openhydra_agent::parse_private_network_key(&text).map_err(|e| format!("That file isn't a private network key: {e}"))?;
    Ok(openhydra_agent::private_network_fingerprint(&key))
}

/// How many peer ids the allowlist in `path` names (at least one).
fn allow_peers_count(path: &std::path::Path) -> Result<usize, String> {
    let text = read_small_file(path, ALLOW_PEERS_MAX_BYTES)?;
    let peers = openhydra_agent::parse_allowlist(&text).map_err(|e| format!("That file isn't a list of peer ids: {e}"))?;
    if peers.is_empty() {
        return Err("That file lists no peer ids".into());
    }
    Ok(peers.len())
}

/// A path picked in a native dialog, as it goes on a command line: absolute, valid text, not
/// starting with `-`.
fn command_line_path(path: &std::path::Path) -> Result<String, String> {
    let text = path.to_str().ok_or("Couldn't read the file: its name isn't valid text")?;
    if !path.is_absolute() || text.starts_with('-') {
        return Err("Couldn't read the file: not an absolute path".into());
    }
    Ok(text.to_string())
}

fn network_files_now(s: &Settings) -> NetworkFiles {
    let key = s.network_key_file.trim();
    let allow = s.allow_peers_file.trim();
    NetworkFiles {
        network_key: (!key.is_empty()).then(|| match network_key_fingerprint(std::path::Path::new(key)) {
            Ok(f) => NetworkKeyFile { path: key.into(), fingerprint: Some(f), error: None },
            Err(e) => NetworkKeyFile { path: key.into(), fingerprint: None, error: Some(e) },
        }),
        allow_peers: (!allow.is_empty()).then(|| match allow_peers_count(std::path::Path::new(allow)) {
            Ok(n) => AllowPeersFile { path: allow.into(), peers: Some(n), error: None },
            Err(e) => AllowPeersFile { path: allow.into(), peers: None, error: Some(e) },
        }),
    }
}

#[tauri::command(async)]
fn network_files(state: tauri::State<'_, AppState>) -> Result<NetworkFiles, String> {
    let settings = state.settings.lock().map_err(|e| e.to_string())?.clone();
    Ok(network_files_now(&settings))
}

/// Which chosen network file a command sets or clears.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NetworkFileKind {
    Key,
    AllowPeers,
}

/// Save `path` (or "" to clear) as the chosen key or allowlist file.
fn set_network_file(state: &AppState, kind: NetworkFileKind, path: &str) -> Result<(), String> {
    let mut cur = state.settings.lock().map_err(|e| e.to_string())?;
    let mut next = cur.clone();
    match kind {
        NetworkFileKind::Key => next.network_key_file = path.to_string(),
        NetworkFileKind::AllowPeers => next.allow_peers_file = path.to_string(),
    }
    store_settings(&next)?;
    *cur = next;
    Ok(())
}

/// Write a new private network key to `path`: never over an existing file, readable by its owner
/// only on macOS and Linux. Returns its fingerprint.
fn write_new_network_key(path: &std::path::Path) -> Result<String, String> {
    use std::io::Write;
    let text = openhydra_agent::new_private_network_key_file();
    let key = openhydra_agent::parse_private_network_key(&text)?;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists { "a file is already there; choose another name".to_string() } else { e.to_string() }
    })?;
    file.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
    Ok(openhydra_agent::private_network_fingerprint(&key))
}

#[derive(Debug, Serialize)]
struct NetworkKeyChosen {
    path: String,
    fingerprint: String,
}

#[derive(Debug, Serialize)]
struct AllowPeersChosen {
    path: String,
    peers: usize,
}

/// Make a new private network key where the user saves it, and use it.
#[tauri::command(async)]
fn network_key_make(app: tauri::AppHandle, state: tauri::State<'_, AppState>) -> Result<Option<NetworkKeyChosen>, String> {
    let mut d = app.dialog().file().set_title("Save the new network key").set_file_name("openhydra-network.key");
    if let Some(w) = app.get_webview_window("main") {
        d = d.set_parent(&w);
    }
    let Some(picked) = d.blocking_save_file() else { return Ok(None) };
    let fail = |e: String| format!("Couldn't make the network key: {e}");
    let path = picked.into_path().map_err(|e| fail(e.to_string()))?;
    let text = command_line_path(&path).map_err(fail)?;
    let fingerprint = write_new_network_key(&path).map_err(fail)?;
    set_network_file(&state, NetworkFileKind::Key, &text)?;
    Ok(Some(NetworkKeyChosen { path: text, fingerprint }))
}

/// Use a private network key file the user picks.
#[tauri::command(async)]
fn network_key_load(app: tauri::AppHandle, state: tauri::State<'_, AppState>) -> Result<Option<NetworkKeyChosen>, String> {
    let mut d = app.dialog().file().set_title("Choose the network key");
    if let Some(w) = app.get_webview_window("main") {
        d = d.set_parent(&w);
    }
    let Some(picked) = d.blocking_pick_file() else { return Ok(None) };
    let path = picked.into_path().map_err(|e| format!("Couldn't read the file: {e}"))?;
    let text = command_line_path(&path)?;
    let fingerprint = network_key_fingerprint(&path)?;
    set_network_file(&state, NetworkFileKind::Key, &text)?;
    Ok(Some(NetworkKeyChosen { path: text, fingerprint }))
}

/// Let only the computers listed in a file the user picks connect.
#[tauri::command(async)]
fn allow_peers_load(app: tauri::AppHandle, state: tauri::State<'_, AppState>) -> Result<Option<AllowPeersChosen>, String> {
    let mut d = app.dialog().file().set_title("Choose the list of peers that may connect");
    if let Some(w) = app.get_webview_window("main") {
        d = d.set_parent(&w);
    }
    let Some(picked) = d.blocking_pick_file() else { return Ok(None) };
    let path = picked.into_path().map_err(|e| format!("Couldn't read the file: {e}"))?;
    let text = command_line_path(&path)?;
    let peers = allow_peers_count(&path)?;
    set_network_file(&state, NetworkFileKind::AllowPeers, &text)?;
    Ok(Some(AllowPeersChosen { path: text, peers }))
}

/// Stop using the network key or the allowlist (the file stays). It widens who can connect, so the
/// user confirms in a native dialog.
#[tauri::command(async)]
fn network_file_clear(app: tauri::AppHandle, state: tauri::State<'_, AppState>, which: String) -> Result<(), String> {
    let (kind, title, body, ok) = match which.as_str() {
        "network_key" => (
            NetworkFileKind::Key,
            "Stop using the network key?",
            "Peers that don't hold the key can then connect to this device in your private deployment.",
            "Stop using it",
        ),
        "allow_peers" => (
            NetworkFileKind::AllowPeers,
            "Stop limiting who can connect?",
            "Peers that aren't on the list can then connect to this device in your private deployment.",
            "Stop limiting",
        ),
        other => return Err(format!("unknown file: {}", dialog_text(other, 40))),
    };
    let set = {
        let cur = state.settings.lock().map_err(|e| e.to_string())?;
        match kind {
            NetworkFileKind::Key => !cur.network_key_file.trim().is_empty(),
            NetworkFileKind::AllowPeers => !cur.allow_peers_file.trim().is_empty(),
        }
    };
    if !set {
        return Ok(());
    }
    if !native_confirm(&app, title, body, ok) {
        return Err(CANCELLED.into());
    }
    set_network_file(&state, kind, "")
}

#[derive(Serialize)]
struct EngineView {
    label: String,
    url: String,
    models: Vec<String>,
    /// Size on disk of the models whose engine reports one (bytes), by model name.
    sizes: std::collections::BTreeMap<String, u64>,
    /// Those of `models` the engine itself reports as decision models only (18 Dec 2026): shown on
    /// Share models, but never shared or offered for chat.
    decision: Vec<String>,
    /// Those of `models` whose description the engine didn't give this time: the page keeps what it
    /// knew of them (`models.js` › isDecisionModel), as the provider does.
    unread: Vec<String>,
    /// What the engine says about memory (18 Dec 2026), for the Engines screen only; `null` when it
    /// says nothing. Only this computer's page sees it: never in an announcement, card, receipt,
    /// status endpoint or log (`openhydra_agent::engine_memory`).
    memory: Option<EngineMemoryView>,
}

/// The page's view of [`openhydra_agent::engine_memory::EngineMemory`]: the same figures, bounded
/// there; an Ollama model is named only when it is one of the engine's own listed models.
#[derive(Serialize, Debug, PartialEq, Eq)]
struct EngineMemoryView {
    /// Exo's devices: each one's memory (0 = not readable) and chip ("" = unknown).
    devices: Vec<DeviceMemoryView>,
    /// ComfyUI: its system's memory (0 = not reported).
    ram_bytes: u64,
    /// ComfyUI: its graphics cards, each with torch's name for its kind (`cuda`, …) and its memory.
    cards: Vec<CardMemoryView>,
    /// ComfyUI runs on Apple's GPU, which shares the system's memory.
    unified: bool,
    /// Ollama: its listed models that are loaded only partly on the graphics card.
    partly_on_processor: Vec<String>,
}

#[derive(Serialize, Debug, PartialEq, Eq)]
struct DeviceMemoryView {
    ram_bytes: u64,
    chip: String,
}

#[derive(Serialize, Debug, PartialEq, Eq)]
struct CardMemoryView {
    kind: String,
    vram_bytes: u64,
}

fn memory_view(m: openhydra_agent::engine_memory::EngineMemory, models: &[String]) -> Option<EngineMemoryView> {
    // A name from /api/ps is shown as the engine's listed model it matches, or not at all.
    let partly_on_processor = models
        .iter()
        .filter(|tag| m.partly_on_processor.iter().any(|p| openhydra_agent::engine_memory::ollama_same_model(p, tag)))
        .cloned()
        .collect();
    let v = EngineMemoryView {
        devices: m.devices.into_iter().map(|d| DeviceMemoryView { ram_bytes: d.ram_bytes, chip: d.chip }).collect(),
        ram_bytes: m.ram_bytes,
        cards: m.cards.into_iter().map(|c| CardMemoryView { kind: c.kind, vram_bytes: c.vram_bytes }).collect(),
        unified: m.unified,
        partly_on_processor,
    };
    let empty = v.devices.is_empty() && v.ram_bytes == 0 && v.cards.is_empty() && !v.unified && v.partly_on_processor.is_empty();
    (!empty).then_some(v)
}

/// P1: fetch a role's `--status-bind` snapshot (bearer-gated loopback GET), returning the
/// raw JSON the agent serves. Provider-first (it carries peers + transfer counters), then
/// the gateway. Returns `null` if neither role is running / reachable — the UI treats that
/// as "start a role to see the network views".
#[tauri::command]
async fn status_snapshot(state: tauri::State<'_, AppState>) -> Result<Option<serde_json::Value>, ()> {
    // `listed` is read before the share view is fetched: once the provider has said its first pass
    // is done, the view fetched after is that pass's (it publishes the view before saying so).
    let (prov, listed) = state.provider.lock().map(|r| (r.status.running, r.status.listed)).unwrap_or((false, false));
    let gw = state.gateway.lock().map(|r| r.status.running).unwrap_or(false);
    if !prov && !gw {
        return Ok(None);
    }
    let gateway_port = state.settings.lock().map(|s| s.gateway_port).unwrap_or(16527);
    // The app's own two helpers, which are never listed as peers (each sees the other).
    let mut own_ids: Vec<String> = [&state.provider, &state.gateway]
        .iter()
        .filter_map(|r| r.lock().ok().and_then(|r| r.status.peer_id.clone()))
        .collect();
    // The two roles hold different halves of the economy: the provider process tracks
    // take-side credit + serve-rate caps; the gateway (consumer) tracks earned reputation of
    // the providers it used + give-side credit. Fetch provider-first for the base snapshot
    // (peers + transfer counters), then — when both run — overlay the gateway's economy so the
    // UI sees reputation and credit together.
    Ok(tauri::async_runtime::spawn_blocking(move || {
        let base_port = if prov { PROVIDER_STATUS_PORT } else { GATEWAY_STATUS_PORT };
        let mut base = fetch_status(base_port, "/status")?;
        own_ids.extend(base.get("libp2p_peer_id").and_then(|v| v.as_str()).map(str::to_string));
        // Attach the provider's REAL share view (policy mode + intended list + actually-announced
        // set) so the UI renders each model's true state instead of guessing from detection.
        if prov {
            if let Some(share) = fetch_status(PROVIDER_STATUS_PORT, "/status/share") {
                base["share"] = share;
            }
            // Before the provider's first announcement pass, `share` is the agent's empty default
            // (list mode, nothing listed): the page then says sharing is starting, never "0 models"
            // (12 Dec 2026, Linux runs 2 and 3).
            base["share_known"] = serde_json::json!(listed);
        }
        // What the gateway can serve (its `/v1/models`): besides the models the network announces,
        // this machine's own Private and Device models and the models of imported cards it can use,
        // none of which are announced. The model picker lists these too.
        if gw {
            if let Some(ids) = gateway_model_ids(gateway_port) {
                base["gateway_models"] = serde_json::json!(ids);
            }
            // The providers of imported cards the gateway can use: they serve models the network may
            // not announce, so the Models view counts them, and a bootstrap among them is a peer.
            base["card_providers"] = serde_json::json!(usable_card_providers());
            // The source link picked per model name (link design §4): Model details, the model
            // list and the card viewer show it as the sharer's statement. Display only.
            if let Some(src) = fetch_status(GATEWAY_STATUS_PORT, "/status/sources") {
                base["model_sources"] = src;
            }
            // Held cards whose computer now describes their model differently (cards contract,
            // 11 Dec 2026 §5): the card details warn. Display only.
            if let Some(drift) = fetch_status(GATEWAY_STATUS_PORT, "/status/card-drift") {
                base["card_drift"] = drift;
            }
        }
        if prov {
            // Provider base carries the served side (peers, served counters, `served` ledger
            // rows); the gateway process holds the consumed side + `used` ledger rows. Pull the
            // gateway's full status once and overlay both its economy and its transfers.
            let gw_status = if gw { fetch_status(GATEWAY_STATUS_PORT, "/status") } else { None };
            let mut merged = false;
            if let Some(gw) = &gw_status {
                own_ids.extend(gw.get("libp2p_peer_id").and_then(|v| v.as_str()).map(str::to_string));
            }
            // Contract 1: the computers connected to either helper, one row each.
            merge_peers(&mut base, "provider", gw_status.as_ref().and_then(|g| g.get("network")).map(|n| (n, "gateway")), &own_ids);
            // Hole punches: both helpers', one view.
            merge_punch(&mut base, "provider", gw_status.as_ref().and_then(|g| g.get("network")).map(|n| (n, "gateway")));
            if let Some(gw) = gw_status {
                merge_economy(&mut base, gw.get("economy").cloned().unwrap_or_default());
                merge_known_providers(&mut base, gw.get("network").cloned().unwrap_or_default());
                drop_withdrawn_here(&mut base, &own_ids);
                if let Some(gw_transfers) = gw.get("transfers").cloned() {
                    merge_transfers(&mut base, gw_transfers);
                    merged = true;
                }
            }
            if !merged {
                // The consumed side lives in the gateway; without its reading, report it as unknown
                // rather than the provider's zeros, which the UI would take for a counter reset.
                unknown_consumed_side(&mut base);
            }
        } else {
            // Only the gateway runs: its peers, marked as its own, without the app's own ids.
            merge_peers(&mut base, "gateway", None, &own_ids);
            merge_punch(&mut base, "gateway", None);
        }
        Some(base)
    })
    .await
    .ok()
    .flatten())
}

/// Merge the gateway's economy view (earned reputation + give-side credit) into the provider
/// snapshot's `economy` block: reputation is consumer-only, so it always comes from the
/// gateway; credit entries are unioned by libp2p id (provider's take-side rate_cap wins).
/// The models and providers the app shows are the ones its gateway can route to: union the gateway's
/// view into the provider-based snapshot (the provider role may know of fewer, or none, which left
/// the Models view without providers, reputation or trust while sharing).
fn merge_known_providers(base: &mut serde_json::Value, gw_net: serde_json::Value) {
    let Some(net) = base.get_mut("network") else { return };
    if let Some(gw_models) = gw_net.get("known_models").and_then(|v| v.as_array()) {
        let mut models: Vec<serde_json::Value> = net.get("known_models").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        for m in gw_models {
            if !models.contains(m) {
                models.push(m.clone());
            }
        }
        net["known_models"] = serde_json::Value::Array(models);
    }
    // Models that just left the network, as either role saw it (the UI drops one unless a
    // provider still lists it in `known_models`).
    if let Some(gw_gone) = gw_net.get("recently_withdrawn").and_then(|v| v.as_array()) {
        let mut gone: Vec<serde_json::Value> = net.get("recently_withdrawn").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        for m in gw_gone {
            if !gone.contains(m) {
                gone.push(m.clone());
            }
        }
        net["recently_withdrawn"] = serde_json::Value::Array(gone);
    }
    if let Some(gw_provs) = gw_net.get("known_providers").and_then(|v| v.as_array()) {
        let key = |p: &serde_json::Value| {
            (
                p.get("libp2p_peer_id").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                p.get("model_id").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            )
        };
        let mut provs: Vec<serde_json::Value> = net.get("known_providers").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let mut seen: std::collections::HashSet<(String, String)> = provs.iter().map(key).collect();
        for p in gw_provs {
            if seen.insert(key(p)) {
                provs.push(p.clone());
            }
        }
        net["known_providers"] = serde_json::Value::Array(provs);
    }
}

/// A model withdrawn lately (`recently_withdrawn`: by this computer's sharing, switched off or found to
/// be a decision model, or by its last provider elsewhere) that no other computer is known to serve
/// leaves the merged `known_models` now, and this computer's own records of it with it. The gateway
/// learns of this computer's own withdrawal only through other computers, and kept listing the model
/// for minutes (18 Dec 2026, L14 defect 6: the chat picker offered a decision model 4.5 min).
fn drop_withdrawn_here(base: &mut serde_json::Value, own_ids: &[String]) {
    use serde_json::Value;
    let Some(net) = base.get_mut("network").and_then(Value::as_object_mut) else { return };
    let strs = |v: Option<&Value>| -> Vec<String> { v.and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default() };
    let gone = strs(net.get("recently_withdrawn"));
    if gone.is_empty() {
        return;
    }
    let provs: Vec<Value> = net.get("known_providers").and_then(Value::as_array).cloned().unwrap_or_default();
    let field = |p: &Value, k: &str| p.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let elsewhere = |m: &str| provs.iter().any(|p| field(p, "model_id") == m && !own_ids.contains(&field(p, "libp2p_peer_id")));
    let drop: Vec<String> = gone.into_iter().filter(|m| !elsewhere(m)).collect();
    if let Some(models) = net.get_mut("known_models").and_then(Value::as_array_mut) {
        models.retain(|m| !m.as_str().is_some_and(|m| drop.iter().any(|d| d == m)));
    }
    if let Some(p) = net.get_mut("known_providers").and_then(Value::as_array_mut) {
        p.retain(|p| !(drop.contains(&field(p, "model_id")) && own_ids.contains(&field(p, "libp2p_peer_id"))));
    }
}

/// Hole-punch plan, work item G (20 Dec 2026): both helpers' hole-punch data in one `network.punch`.
/// With sharing on the snapshot is the sharing helper's, so the Health panel's "Hole punches" showed
/// its punches only; the chat side's (the side that usually answers) were invisible. Now: the
/// counters summed (and `network.counters.dcutr_*` too, which that row reads), the latest entry per
/// peer kept (each says which helper's it is, `side`), the addresses each helper would offer listed
/// with their `side`, and each helper's switches under `switches_by_side`. A helper from before this
/// block (no `punch`) adds nothing. Peers' addresses stay in the data for the exported log only; no
/// screen shows them (owner's decision 13).
fn merge_punch(base: &mut serde_json::Value, base_side: &str, other: Option<(&serde_json::Value, &str)>) {
    use serde_json::{json, Value};
    fn add(into: &mut Value, from: &Value) {
        match (into, from) {
            (Value::Object(a), Value::Object(b)) => {
                for (k, v) in b {
                    match a.get_mut(k) {
                        Some(have) => add(have, v),
                        None => {
                            a.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
            (a, Value::Number(b)) if a.is_number() => {
                let sum = a.as_u64().unwrap_or(0) + b.as_u64().unwrap_or(0);
                *a = json!(sum);
            }
            _ => {}
        }
    }
    let Some(net) = base.get_mut("network").and_then(Value::as_object_mut) else { return };
    let sides: Vec<(Value, &str)> = [(net.get("punch").cloned(), base_side)]
        .into_iter()
        .chain(other.map(|(n, s)| (n.get("punch").cloned(), s)))
        .filter_map(|(p, s)| p.filter(Value::is_object).map(|p| (p, s)))
        .collect();
    if let Some((other_net, _)) = other {
        let theirs = other_net.get("counters").cloned().unwrap_or_default();
        if let Some(counters) = net.get_mut("counters") {
            for k in ["dcutr_successes", "dcutr_failures"] {
                if let (Some(a), Some(b)) = (counters.get(k).and_then(Value::as_u64), theirs.get(k).and_then(Value::as_u64)) {
                    counters[k] = json!(a + b);
                }
            }
        }
    }
    if sides.is_empty() {
        return;
    }
    let mut offers: Vec<Value> = Vec::new();
    let mut peers: Vec<Value> = Vec::new();
    let mut counters = json!({});
    let mut switches = serde_json::Map::new();
    let mut fresh = serde_json::Map::new();
    let mut retry = serde_json::Map::new();
    let mut tcp_repair = serde_json::Map::new();
    let mut ipv6 = serde_json::Map::new();
    let mut offers_total = 0u64;
    for (p, side) in &sides {
        for o in p.get("offers").and_then(Value::as_array).cloned().unwrap_or_default() {
            let mut o = o;
            o["side"] = json!(side);
            offers.push(o);
        }
        offers_total += p.get("offers_total").and_then(Value::as_u64).unwrap_or(0);
        add(&mut counters, p.get("counters").unwrap_or(&Value::Null));
        switches.insert(side.to_string(), p.get("switches").cloned().unwrap_or_default());
        // Work item B's observation dials, per side (each helper makes its own).
        if let Some(f) = p.get("fresh_quic").filter(|f| f.is_object()) {
            fresh.insert(side.to_string(), f.clone());
        }
        // Work item C's retried procedure, per side (each helper has its own).
        if let Some(r) = p.get("retry").filter(|r| r.is_object()) {
            retry.insert(side.to_string(), r.clone());
        }
        // Work item D's TCP repairs, per side (each helper has its own listening port and home).
        if let Some(t) = p.get("tcp_repair").filter(|t| t.is_object()) {
            tcp_repair.insert(side.to_string(), t.clone());
        }
        // Work item F's IPv6 block, per side (each helper listens and announces for itself).
        if let Some(v) = p.get("ipv6").filter(|v| v.is_object()) {
            ipv6.insert(side.to_string(), v.clone());
        }
        for e in p.get("peers").and_then(Value::as_array).cloned().unwrap_or_default() {
            let mut e = e;
            e["side"] = json!(side);
            let at = |r: &Value| r.get("at_unix_ms").and_then(Value::as_u64).unwrap_or(0);
            match peers.iter_mut().find(|r| r.get("peer_id") == e.get("peer_id")) {
                Some(have) if at(have) >= at(&e) => {}
                Some(have) => *have = e,
                None => peers.push(e),
            }
        }
    }
    peers.sort_by_key(|r| std::cmp::Reverse(r.get("at_unix_ms").and_then(Value::as_u64).unwrap_or(0)));
    let mut punch = sides[0].0.clone();
    punch["offers"] = Value::Array(offers);
    punch["offers_total"] = json!(offers_total);
    punch["peers"] = Value::Array(peers);
    punch["counters"] = counters;
    punch["switches_by_side"] = Value::Object(switches);
    if !fresh.is_empty() {
        punch["fresh_quic_by_side"] = Value::Object(fresh);
    }
    if !retry.is_empty() {
        punch["retry_by_side"] = Value::Object(retry);
    }
    if !tcp_repair.is_empty() {
        punch["tcp_repair_by_side"] = Value::Object(tcp_repair);
    }
    if !ipv6.is_empty() {
        punch["ipv6_by_side"] = Value::Object(ipv6);
    }
    net.insert("punch".into(), punch);
}

/// The exported log's "hole punches" section, from each helper's status (`(side, its /status)`), so
/// the file still says why a pair stayed on the relay after the 500-line log has rolled past it. Peer
/// ids and addresses, as the rest of the file (its header says so).
fn punch_section_text(sides: &[(&str, Option<serde_json::Value>)]) -> String {
    use serde_json::Value;
    let strs = |v: Option<&Value>| -> Vec<String> { v.and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default() };
    let n = |v: &Value, path: &[&str]| -> u64 { path.iter().try_fold(v, |v, k| v.get(*k)).and_then(Value::as_u64).unwrap_or(0) };
    let s = |v: &Value, k: &str| -> String { v.get(k).and_then(Value::as_str).unwrap_or("-").to_string() };
    let mut out = String::from("──── hole punches ────\n(each side's last punch per peer and the addresses it would offer, from its status when this file was made)\n");
    for (side, status) in sides {
        let Some(p) = status.as_ref().and_then(|st| st.get("network")).and_then(|net| net.get("punch")).filter(|p| p.is_object()) else {
            out.push_str(&format!("{side}: no hole-punch data (not running, or a helper from before 20 Dec 2026)\n"));
            continue;
        };
        let c = p.get("counters").cloned().unwrap_or_default();
        let reasons: Vec<String> = c.get("by_reason").and_then(Value::as_object).map(|m| m.iter().map(|(k, v)| format!("{k} {}", v.as_u64().unwrap_or(0))).collect()).unwrap_or_default();
        out.push_str(&format!(
            "{side}: worked {} (QUIC v4 {}, QUIC v6 {}, TCP {}, other {}), failed {}{}; started {}, answered {}\n",
            n(&c, &["ok", "quic_v4"]) + n(&c, &["ok", "quic_v6"]) + n(&c, &["ok", "tcp"]) + n(&c, &["ok", "other"]),
            n(&c, &["ok", "quic_v4"]),
            n(&c, &["ok", "quic_v6"]),
            n(&c, &["ok", "tcp"]),
            n(&c, &["ok", "other"]),
            n(&c, &["failed"]),
            if reasons.is_empty() { String::new() } else { format!(" ({})", reasons.join(", ")) },
            n(&c, &["started"]),
            n(&c, &["answered"]),
        ));
        // Work item G: the switches in force (the screens never show them; owner, 21 Dec 2026).
        if let Some(w) = p.get("switches").filter(|w| w.is_object()) {
            let on = |k: &str| if w.get(k).and_then(Value::as_bool) == Some(true) { "on" } else { "off" };
            out.push_str(&format!(
                "  switches: legacy {} · address_book {} · fresh_quic {} · retry {} · tcp_repair {} · router_probe {} · ipv6 {} · built {}\n",
                on("legacy"),
                on("address_book"),
                on("fresh_quic"),
                on("retry"),
                on("tcp_repair"),
                on("router_probe"),
                on("ipv6"),
                strs(w.get("built")).join(", "),
            ));
        }
        // Work item E: the router kind, with what the verdicts rest on.
        if let Some(r) = p.get("router").filter(|r| r.is_object()) {
            let side = |name: &str, key: &str, mapping: &str| {
                let mut parts: Vec<String> = Vec::new();
                if let Some(st) = r.get(key).filter(|v| v.is_object()) {
                    if r.get(mapping).and_then(Value::as_str).is_some_and(|m| m != "unknown") {
                        parts.push(format!("{} agreeing", n(st, &["measurements"])));
                    }
                    if let Some(pending) = st.get("pending").and_then(Value::as_str) {
                        parts.push(format!("1 pending {pending}"));
                    }
                    if let Some(last) = st.get("last").filter(|l| l.is_object()) {
                        let kept = if last.get("port_kept").and_then(Value::as_bool) == Some(true) { "yes" } else { "no" };
                        parts.push(format!("last {} from {} servers {} s ago, port kept {kept}", s(last, "result"), n(last, &["servers"]), n(last, &["age_s"])));
                    }
                }
                let detail = if parts.is_empty() { String::new() } else { format!(" ({})", parts.join(", ")) };
                format!("{name} {}{detail}", s(r, mapping))
            };
            let mut line = format!("  router (IPv4): {} · {}", side("UDP", "udp", "udp_mapping"), side("TCP", "tcp", "tcp_mapping"));
            if let Some(v6) = r.get("ipv6").and_then(Value::as_str) {
                line.push_str(&format!(" · IPv6 {v6}"));
            }
            if r.get("verdict_changes").is_some() {
                line.push_str(&format!(" · verdict changes {}", n(r, &["verdict_changes"])));
            }
            out.push_str(&line);
            out.push('\n');
        }
        // Work item B: the fresh QUIC address before each punch, and the limits.
        if let Some(f) = p.get("fresh_quic").filter(|f| f.is_object()) {
            let latest = f.get("recent").and_then(Value::as_array).and_then(|r| r.first()).map(|e| format!("; latest {}:{}", s(e, "result"), s(e, "why"))).unwrap_or_default();
            out.push_str(&format!(
                "  fresh QUIC address: {} dials in the last minute, {} in the last hour (at most {} and {}){latest}\n",
                n(f, &["last_minute"]),
                n(f, &["last_hour"]),
                n(f, &["limits", "per_minute"]),
                n(f, &["limits", "per_hour"]),
            ));
            if let Some(fc) = f.get("counters").filter(|c| c.as_object().is_some_and(|m| !m.is_empty())) {
                out.push_str(&format!(
                    "  fresh QUIC counters: dialled {}, observed {}, refused {}, shed {}, failed {}, no answer {}, skipped {}, limited {}, companions {}\n",
                    n(fc, &["dialled"]),
                    n(fc, &["observed"]),
                    n(fc, &["refused"]),
                    n(fc, &["shed"]),
                    n(fc, &["failed"]),
                    n(fc, &["no_answer"]),
                    n(fc, &["skipped"]),
                    n(fc, &["limited"]),
                    n(fc, &["companions"]),
                ));
            }
        }
        // Work item D: the home bootstrap's connection from the listening port.
        if let Some(t) = p.get("tcp_repair").filter(|t| t.is_object()) {
            let home = t.get("home").map(|h| {
                let wait = h.get("restore_in_s").and_then(Value::as_u64).map(|w| format!(", again in {w} s")).unwrap_or_default();
                let why = h.get("why").and_then(Value::as_str).map(|w| format!(" ({w})")).unwrap_or_default();
                format!("home connection {} the listening port, {}{why}{wait}", if h.get("listening").and_then(Value::as_bool) == Some(true) { "from" } else { "not from" }, s(h, "state"))
            });
            out.push_str(&format!(
                "  TCP repairs: {}; restored {}, duplicates closed {}, punch dials refused (pair busy or locked) {}\n",
                home.unwrap_or_else(|| "no home".into()),
                n(t, &["counters", "restores_ok"]),
                n(t, &["counters", "duplicates_closed"]),
                n(t, &["guard", "refused_already_connected"]) + n(t, &["guard", "refused_busy"]) + n(t, &["guard", "refused_locked"]) + n(t, &["guard", "refused_by_system"]),
            ));
            if t.get("guard").is_some_and(Value::is_object) {
                // The TCP punch order (21 Dec 2026): punch dials sent at once / after the wait.
                let order = t
                    .get("guard")
                    .and_then(|g| g.get("order_first"))
                    .map(|_| format!(", punch order: at once {}, waited {}", n(t, &["guard", "order_first"]), n(t, &["guard", "order_waited"])))
                    .unwrap_or_default();
                out.push_str(&format!(
                    "  TCP guard: already connected {}, busy {}, locked {}, refused by the system {}, own dials {}, ports moved {}{order}\n",
                    n(t, &["guard", "refused_already_connected"]),
                    n(t, &["guard", "refused_busy"]),
                    n(t, &["guard", "refused_locked"]),
                    n(t, &["guard", "refused_by_system"]),
                    n(t, &["guard", "own_dials"]),
                    n(t, &["guard", "ports_moved"]),
                ));
            }
        }
        // Work item F: which of this device's IPv6 addresses are announced.
        if let Some(v) = p.get("ipv6").filter(|v| v.is_object()) {
            let announced = strs(v.get("announced")).join(", ");
            out.push_str(&format!("  IPv6 ({}): {}; announced {}; held back {}\n", s(v, "rule"), s(v, "state"), if announced.is_empty() { "none" } else { &announced }, n(v, &["withheld"])));
        }
        // Work item C: the retried procedure, node-wide and per peer.
        if let Some(r) = p.get("retry").filter(|r| r.is_object()) {
            let rc = r.get("counters").cloned().unwrap_or_default();
            let not_started: Vec<String> = rc.get("not_started").and_then(Value::as_object).map(|m| m.iter().map(|(k, v)| format!("{k} {}", v.as_u64().unwrap_or(0))).collect()).unwrap_or_default();
            out.push_str(&format!(
                "  retries: rounds {} (direct {}, failed {}, abandoned {}), extra rounds {}, stopped {}, paused after empty rounds {} (released {}), router stops {} (released {}){}\n",
                n(&rc, &["rounds_started"]),
                n(&rc, &["rounds_direct"]),
                n(&rc, &["rounds_failed"]),
                n(&rc, &["rounds_abandoned"]),
                n(&rc, &["extra_rounds"]),
                n(&rc, &["stopped"]),
                n(&rc, &["empty_paused"]),
                n(&rc, &["empty_released"]),
                n(&rc, &["router_stopped"]),
                n(&rc, &["router_released"]),
                if not_started.is_empty() { String::new() } else { format!(", not started: {}", not_started.join(", ")) },
            ));
            for e in r.get("peers").and_then(Value::as_array).cloned().unwrap_or_default() {
                let next = match e.get("next_try_in_s").and_then(Value::as_u64) {
                    Some(t) => format!(" · next in {t} s ({})", s(&e, "why")),
                    None => format!(" · {}", s(&e, "why")),
                };
                let used = e.get("last_use_s_ago").and_then(Value::as_u64).map(|u| format!(" · last used {u} s ago")).unwrap_or_default();
                out.push_str(&format!(
                    "    peer {} · {} · {} · try {}{next} · last hour {} rounds, {} failed{used}\n",
                    s(&e, "peer_id"),
                    s(&e, "side"),
                    s(&e, "state"),
                    n(&e, &["try"]),
                    n(&e, &["rounds_last_hour"]),
                    n(&e, &["failed_last_hour"]),
                ));
            }
        }
        let offers = p.get("offers").and_then(Value::as_array).cloned().unwrap_or_default();
        out.push_str(&format!("  would offer now ({} of {}):\n", offers.len(), n(p, &["offers_total"])));
        for o in &offers {
            let age = o.get("age_s").and_then(Value::as_u64).map(|a| format!("{a} s old")).unwrap_or_else(|| "age unknown".into());
            out.push_str(&format!("    {} · {} {} · {} · {}\n", s(o, "addr"), s(o, "transport"), s(o, "family"), age, s(o, "live")));
        }
        // Work item A: this device's addresses held and not offered, and why.
        let held: Vec<String> = p
            .get("withheld")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|w| {
                        let age = w.get("age_s").and_then(Value::as_u64).map(|a| format!("{a} s old")).unwrap_or_else(|| "age unknown".into());
                        format!("{} ({}, {age}, {})", s(w, "addr"), s(w, "why"), s(w, "socket"))
                    })
                    .collect()
            })
            .unwrap_or_default();
        if !held.is_empty() {
            out.push_str(&format!("  held back ({}): {}\n", held.len(), held.join(", ")));
        }
        for e in p.get("peers").and_then(Value::as_array).cloned().unwrap_or_default() {
            let at = e.get("at_unix_ms").and_then(Value::as_u64).map(crate::clock::rfc3339_utc).unwrap_or_else(|| "-".into());
            let how = match e.get("transport").and_then(Value::as_str) {
                Some(t) => format!("direct over {t}"),
                None => format!("relay, reason {}", s(&e, "reason")),
            };
            out.push_str(&format!("  {at} peer {} · {} · {how} · {} rounds", s(&e, "peer_id"), s(&e, "role"), n(&e, &["rounds"])));
            if let Some(ms) = e.get("took_ms").and_then(Value::as_u64) {
                out.push_str(&format!(" · {ms} ms"));
            }
            if let Some(r) = e.get("relay").and_then(Value::as_str) {
                out.push_str(&format!(" · via relay {r}"));
            }
            if let Some(t) = e.get("try").and_then(Value::as_u64) {
                out.push_str(&format!(" · try {t}"));
            }
            if let Some(t) = e.get("next_try_in_s").and_then(Value::as_u64) {
                out.push_str(&format!(" · next try in {t} s"));
                if let Some(w) = e.get("next_try_why").and_then(Value::as_str) {
                    out.push_str(&format!(" ({w})"));
                }
            }
            if let Some(f) = e.get("fresh_quic").and_then(Value::as_str) {
                out.push_str(&format!(" · fresh QUIC address {f}"));
            }
            if let Some(t) = e.get("tcp_lock_s").and_then(Value::as_u64) {
                out.push_str(&format!(" · port free in {t} s"));
            }
            if let Some(o) = e.get("tcp_order").and_then(Value::as_str) {
                out.push_str(&format!(" · TCP order {o}"));
            }
            if let Some(r) = e.get("router").and_then(Value::as_str) {
                out.push_str(&format!(" · router {r}"));
            }
            out.push('\n');
            // What the address book knew of each address this side sent, when it sent it.
            let notes = e.get("offered_here_notes").and_then(Value::as_array).cloned().unwrap_or_default();
            let here: Vec<String> = strs(e.get("offered_here"))
                .into_iter()
                .enumerate()
                .map(|(i, a)| match notes.get(i) {
                    Some(nt) => {
                        let age = nt.get("age_s").and_then(Value::as_u64).map(|a| format!("{a} s old")).unwrap_or_else(|| "age unknown".into());
                        format!("{a} ({age}, {}, {})", s(nt, "live"), s(nt, "source"))
                    }
                    None => a,
                })
                .collect();
            out.push_str(&format!("    this side offered: {}\n", here.join(", ")));
            out.push_str(&format!("    the peer offered:  {}\n", strs(e.get("offered_by_peer")).join(", ")));
            let tried: Vec<String> = e.get("tried").and_then(Value::as_array).map(|a| a.iter().map(|t| format!("{} {}", s(t, "addr"), s(t, "result"))).collect()).unwrap_or_default();
            out.push_str(&format!("    tried: {}\n", tried.join(", ")));
        }
    }
    out
}

/// Contract 1 (live test 7 Dec, finding C): the computers connected to either of the app's helpers.
/// `network.peers` becomes one row per peer id from the `base` helper's (`base_side`, "provider" or
/// "gateway") and, when given, the other helper's `network`, without the app's own helpers
/// (`own_ids`). A peer both see is merged field by field: addresses and IPs combined, connection
/// counts and the failure streak the larger, the round trip the lower, `path` worked out again. Each
/// row says which helper sees it in `sides` ("provider" first).
fn merge_peers(base: &mut serde_json::Value, base_side: &str, other: Option<(&serde_json::Value, &str)>, own_ids: &[String]) {
    use serde_json::{json, Value};
    let Some(net) = base.get_mut("network").and_then(Value::as_object_mut) else { return };
    let rows_of = |v: Option<&Value>| v.and_then(Value::as_array).cloned().unwrap_or_default();
    let mut out: Vec<Value> = Vec::new();
    let add = |row: Value, side: &str, out: &mut Vec<Value>| {
        let Some(id) = row.get("peer_id").and_then(Value::as_str).map(str::to_string) else { return };
        if own_ids.contains(&id) {
            return;
        }
        match out.iter_mut().find(|r| r.get("peer_id").and_then(Value::as_str) == Some(id.as_str())) {
            None => {
                let mut row = row;
                row["sides"] = json!([side]);
                out.push(row);
            }
            Some(have) => {
                let sides = have["sides"].as_array_mut().expect("sides set on insert");
                if !sides.iter().any(|s| s == side) {
                    sides.push(json!(side));
                    sides.sort_by_key(|s| if s == "provider" { 0 } else { 1 });
                }
                for key in ["direct_ips", "addrs", "relayed_via"] {
                    let mut all: Vec<Value> = rows_of(have.get(key));
                    for x in rows_of(row.get(key)) {
                        if !all.contains(&x) {
                            all.push(x);
                        }
                    }
                    if !all.is_empty() {
                        have[key] = Value::Array(all);
                    }
                }
                for key in ["quic_direct_v4", "quic_direct_v6", "tcp_direct", "tcp_relay", "failure_streak"] {
                    let n = |r: &Value| r.get(key).and_then(Value::as_u64);
                    if let Some(m) = n(have).into_iter().chain(n(&row)).max() {
                        have[key] = json!(m);
                    }
                }
                let rtt = |r: &Value| r.get("rtt_ms").and_then(Value::as_u64);
                if let Some(m) = rtt(have).into_iter().chain(rtt(&row)).min() {
                    have["rtt_ms"] = json!(m);
                }
                let n = |k: &str| have.get(k).and_then(Value::as_u64).unwrap_or(0);
                let direct = n("quic_direct_v4") + n("quic_direct_v6") + n("tcp_direct") > 0;
                let relayed = n("tcp_relay") > 0;
                have["path"] = json!(match (direct, relayed) {
                    (true, true) => "mixed",
                    (true, false) => "direct",
                    (false, true) => "relay",
                    (false, false) => "none",
                });
            }
        }
    };
    for row in rows_of(net.get("peers")) {
        add(row, base_side, &mut out);
    }
    if let Some((other_net, side)) = other {
        for row in rows_of(other_net.get("peers")) {
            add(row, side, &mut out);
        }
    }
    net.insert("peers".into(), Value::Array(out));
    // Both helpers run on this computer: where the others see it is the same for both. The base
    // helper's reading, or the other's when the base has none yet (it may have fewer connections).
    // For the map only; both stay in this computer's own status.
    if let Some((other_net, _)) = other {
        if net.get("observed_addr").is_none_or(Value::is_null) {
            if let Some(o) = other_net.get("observed_addr").filter(|o| !o.is_null()) {
                net.insert("observed_addr".into(), o.clone());
            }
        }
        let mut servers: Vec<Value> = rows_of(net.get("openhydra_servers"));
        for x in rows_of(other_net.get("openhydra_servers")) {
            if !servers.contains(&x) {
                servers.push(x);
            }
        }
        if !servers.is_empty() {
            net.insert("openhydra_servers".into(), Value::Array(servers));
        }
    }
}

fn merge_economy(base: &mut serde_json::Value, gw_econ: serde_json::Value) {
    let Some(econ) = base.get_mut("economy") else { return };
    // Reputation: take the gateway's list wholesale (the provider role never has any).
    if let Some(rep) = gw_econ.get("reputation").cloned() {
        econ["reputation"] = rep;
    }
    if let Some(avg) = gw_econ.get("avg_reputation").cloned() {
        econ["avg_reputation"] = avg;
    }
    // Credit: union by libp2p_peer_id, keeping the base (provider take-side, has rate_cap).
    if let (Some(base_credit), Some(gw_credit)) = (
        econ.get("credit").and_then(|c| c.as_array()).cloned(),
        gw_econ.get("credit").and_then(|c| c.as_array()).cloned(),
    ) {
        let mut seen: std::collections::HashSet<String> = base_credit
            .iter()
            .filter_map(|c| c.get("libp2p_peer_id").and_then(|v| v.as_str()).map(String::from))
            .collect();
        let mut merged = base_credit;
        for c in gw_credit {
            if let Some(id) = c.get("libp2p_peer_id").and_then(|v| v.as_str()) {
                if seen.insert(id.to_string()) {
                    merged.push(c);
                }
            }
        }
        econ["credit"] = serde_json::Value::Array(merged);
    }
}

/// Null out the consumed-side counters (they belong to the gateway process) when its status
/// couldn't be read this poll.
fn unknown_consumed_side(base: &mut serde_json::Value) {
    if let Some(t) = base.get_mut("transfers") {
        for key in ["requests_consumed", "tokens_consumed", "consumed_per_model", "credits_spent"] {
            t[key] = serde_json::Value::Null;
        }
    }
}

/// Merge the gateway's transfer counters (the consumed side + `used` ledger rows) into the
/// provider base snapshot's `transfers` block. The provider process only ever fills the served
/// side, so consumed fields are taken wholesale from the gateway; the two roles' recent-ledger
/// rings (provider = `served`, gateway = `used`) are concatenated and re-sorted newest-first.
fn merge_transfers(base: &mut serde_json::Value, gw: serde_json::Value) {
    let Some(t) = base.get_mut("transfers") else { return };
    // The consumed side, including the credits spent on it, lives in the gateway process; so do the
    // per-answer receipts and per-provider speeds (items 3 and 7, 8 Dec).
    for key in ["requests_consumed", "tokens_consumed", "consumed_per_model", "credits_spent", "answers", "provider_speeds"] {
        if let Some(v) = gw.get(key).cloned() {
            t[key] = v;
        }
    }
    // Union the recent-ledger rings and sort by timestamp descending (newest first).
    let mut rows: Vec<serde_json::Value> = t
        .get("recent")
        .and_then(|r| r.as_array())
        .cloned()
        .unwrap_or_default();
    if let Some(gw_rows) = gw.get("recent").and_then(|r| r.as_array()) {
        rows.extend(gw_rows.iter().cloned());
    }
    rows.sort_by(|a, b| {
        let ta = a.get("ts_ms").and_then(|v| v.as_u64()).unwrap_or(0);
        let tb = b.get("ts_ms").and_then(|v| v.as_u64()).unwrap_or(0);
        tb.cmp(&ta)
    });
    t["recent"] = serde_json::Value::Array(rows);
}

/// Blocking loopback GET of the status endpoint. Zero-dep: the agent serves tiny
/// `Connection: close` JSON, so a `std::net::TcpStream` request/read is enough (no reqwest
/// needed for a same-host call, and it avoids CORS in the webview entirely).
/// One request to the local gateway with the app's gateway key (`/v1/*` routes require it).
fn gateway_request(port: u16, method: &str, path: &str, body: Option<&str>) -> Option<serde_json::Value> {
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream.set_read_timeout(Some(std::time::Duration::from_secs(5))).ok()?;
    let auth = gateway_api_key().map(|k| format!("Authorization: Bearer {k}\r\n")).unwrap_or_default();
    let body = body.unwrap_or("");
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}User-Agent: openhydra-desktop\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .ok()?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).ok()?;
    let (head, body) = raw.split_once("\r\n\r\n")?;
    head.starts_with("HTTP/1.1 200").then_some(())?;
    serde_json::from_str(body).ok()
}

/// The `/model` choices active in the connected tools (each tool's own), for the Connectors view.
/// Empty when the gateway isn't running.
#[tauri::command]
async fn active_pins(state: tauri::State<'_, AppState>) -> Result<serde_json::Value, ()> {
    let running = state.gateway.lock().map(|r| r.status.running).unwrap_or(false);
    let port = state.settings.lock().map(|s| s.gateway_port).unwrap_or(16527);
    if !running {
        return Ok(serde_json::json!({ "pins": [] }));
    }
    Ok(tauri::async_runtime::spawn_blocking(move || gateway_request(port, "GET", "/v1/openhydra/pins", None))
        .await
        .ok()
        .flatten()
        .unwrap_or_else(|| serde_json::json!({ "pins": [] })))
}

/// Drop a tool's `/model` choice, so its requests go back to `openhydra/auto`.
#[tauri::command]
async fn clear_pin(state: tauri::State<'_, AppState>, client: String) -> Result<bool, String> {
    let port = state.settings.lock().map(|s| s.gateway_port).unwrap_or(16527);
    let body = serde_json::json!({ "client": client }).to_string();
    tauri::async_runtime::spawn_blocking(move || gateway_request(port, "POST", "/v1/openhydra/pins/clear", Some(&body)))
        .await
        .ok()
        .flatten()
        .and_then(|v| v.get("cleared").and_then(serde_json::Value::as_bool))
        .ok_or_else(|| "the gateway isn't answering".to_string())
}

fn fetch_status(port: u16, path: &str) -> Option<serde_json::Value> {
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream.set_read_timeout(Some(std::time::Duration::from_secs(3))).ok()?;
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {}\r\nConnection: close\r\n\r\n",
        status_token(),
    )
    .ok()?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).ok()?;
    let body = raw.split("\r\n\r\n").nth(1)?;
    serde_json::from_str(body).ok()
}

/// POST `/control/<action>` to a role's status endpoint (bearer-gated loopback), returning the
/// JSON it answers, or its error.
fn post_control(port: u16, action: &str) -> Result<serde_json::Value, String> {
    post_control_within(port, action, std::time::Duration::from_secs(30))
}

/// [`post_control`], waiting at most `wait` for the answer.
fn post_control_within(port: u16, action: &str, wait: std::time::Duration) -> Result<serde_json::Value, String> {
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).map_err(|e| format!("not running ({e})"))?;
    stream.set_read_timeout(Some(wait)).map_err(|e| e.to_string())?;
    write!(
        stream,
        "POST /control/{action} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        status_token(),
    )
    .map_err(|e| e.to_string())?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).map_err(|e| control_read_error(&e))?;
    let ok = raw.starts_with("HTTP/1.1 200");
    let body: serde_json::Value = raw.split("\r\n\r\n").nth(1).and_then(|b| serde_json::from_str(b).ok()).unwrap_or_default();
    if ok {
        Ok(body)
    } else {
        Err(body.get("error").and_then(|e| e.as_str()).unwrap_or("the node didn't answer").to_string())
    }
}

/// What to show when reading a control answer failed: a timeout (the node busy, or stuck) in words,
/// not the OS's "Resource temporarily unavailable (os error 35)" (adversarial review 29 Nov).
fn control_read_error(e: &std::io::Error) -> String {
    match e.kind() {
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => {
            "the node didn't answer within 30 s; it may be busy, try again in a moment".into()
        }
        _ => format!("the node's answer couldn't be read ({e})"),
    }
}

/// Phase 2b: "Announce now" (Share): the provider re-announces its models at once, instead of at
/// its next re-announce (up to 2 minutes away). Returns the provider's answer: `{"announce":
/// "queued"}`, or `{"announce":"recent","seconds_ago":N,"retry_in":M}` when it announced less
/// than 15 s ago (the provider's minimum interval, adversarial review 29 Nov).
#[tauri::command]
async fn announce_now(state: tauri::State<'_, AppState>) -> Result<serde_json::Value, String> {
    if !state.provider.lock().map(|r| r.status.running).unwrap_or(false) {
        return Err("Start sharing first".into());
    }
    tauri::async_runtime::spawn_blocking(|| post_control(PROVIDER_STATUS_PORT, "announce"))
        .await
        .map_err(|e| e.to_string())?
}

/// Phase 2b: "Refresh" (Models): read the network's model list from a bootstrap now, instead of
/// at the next pull (up to 5 minutes away while the node is idle). Returns how many models it has.
#[tauri::command]
async fn refresh_models(state: tauri::State<'_, AppState>) -> Result<u64, String> {
    let gw = state.gateway.lock().map(|r| r.status.running).unwrap_or(false);
    let prov = state.provider.lock().map(|r| r.status.running).unwrap_or(false);
    let port = if gw { GATEWAY_STATUS_PORT } else if prov { PROVIDER_STATUS_PORT } else { return Err("Start the gateway or sharing first".into()) };
    tauri::async_runtime::spawn_blocking(move || post_control(port, "refresh"))
        .await
        .map_err(|e| e.to_string())?
        .map(|v| v.get("models").and_then(|m| m.as_u64()).unwrap_or(0))
}

/// Probe the host's CPU / RAM / GPU(s) for the system panel (like LM Studio's). Runs stock
/// system tools off the UI thread; never fails (unknown fields fall back gracefully).
#[tauri::command]
async fn system_info() -> hostinfo::SystemInfo {
    tauri::async_runtime::spawn_blocking(hostinfo::probe).await.unwrap_or_else(|_| {
        hostinfo::SystemInfo {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu: "Unknown".into(),
            ram_bytes: 0,
            gpus: vec![],
        }
    })
}

/// Probe the local engines right now (the agent crate's own concurrent detection).
#[tauri::command]
async fn detect_engines_now() -> Vec<EngineView> {
    tauri::async_runtime::spawn_blocking(|| {
        // With what each engine says about memory, for this computer's Engines screen only.
        let engines = openhydra_agent::detect::detect_engines_with_memory();
        remember_local_models(&engines.iter().map(|(e, _)| (e.label.to_string(), e.models.iter().map(|m| m.engine_ref.clone()).collect())).collect::<Vec<_>>());
        remember_decision_models(&engines.iter().flat_map(|(e, _)| e.models.iter()).map(|m| (m.engine_ref.clone(), m.decision.only)).collect::<Vec<_>>());
        engines.into_iter().map(|(e, memory)| engine_view(e.label, e.url, e.models, memory)).collect()
    })
    .await
    .unwrap_or_default()
}

/// What the page is told of one engine and its models.
fn engine_view(label: &str, url: &str, models: Vec<openhydra_agent::adapter::DetectedModel>, memory: Option<openhydra_agent::engine_memory::EngineMemory>) -> EngineView {
    let refs: Vec<String> = models.iter().map(|m| m.engine_ref.clone()).collect();
    EngineView {
        memory: memory.and_then(|m| memory_view(m, &refs)),
        label: label.to_string(),
        url: url.to_string(),
        sizes: models.iter().filter(|m| m.size_bytes > 0).map(|m| (m.engine_ref.clone(), m.size_bytes)).collect(),
        decision: models.iter().filter(|m| m.decision_only()).map(|m| m.engine_ref.clone()).collect(),
        unread: models.iter().filter(|m| m.decision.only.is_none()).map(|m| m.engine_ref.clone()).collect(),
        models: models.into_iter().map(|m| m.engine_ref).collect(),
    }
}

/// What an install *would* do — resolved without running, for the consent UI (B5).
#[derive(Serialize)]
struct InstallPlan {
    engine: String,
    /// False when there's no Tier-1 recipe for this engine/OS (UI shows "Guided install").
    supported: bool,
    /// One-line "what will run, from where" for the consent prompt.
    summary: String,
    /// True only where the exact commands are vendor-verified on this OS.
    verified: bool,
    /// Already answering on its port → Install is a no-op.
    already_installed: bool,
    /// A blocking prereq (e.g. missing Homebrew), with an actionable message.
    blocker: Option<String>,
    /// This engine also offers a headless CLI install on this OS → the UI shows an app/CLI toggle.
    cli_available: bool,
    /// A model the person may have downloaded with it: offered, off unless chosen.
    first_model: Option<installer::FirstModel>,
    /// Installed only as a Docker image: the command that starts it with a model.
    start_command: Option<String>,
}

/// Resolve (without executing) what installing `engine` (in flavour `variant`) would do — powers
/// the consent modal. `variant` is None/"app"/"cli"; the app is the default where both exist.
#[tauri::command]
async fn install_plan(engine: String, accel: Option<String>, variant: Option<String>) -> InstallPlan {
    let fallback = InstallPlan {
        engine: engine.clone(),
        supported: false,
        summary: "install planning failed".into(),
        verified: false,
        already_installed: false,
        blocker: Some("internal error".into()),
        cli_available: false,
        first_model: None,
        start_command: None,
    };
    tauri::async_runtime::spawn_blocking(move || {
        let Some(os) = installer::Os::current() else {
            return InstallPlan {
                engine,
                supported: false,
                summary: "this OS isn't supported by the installer".into(),
                verified: false,
                already_installed: false,
                blocker: Some("unsupported OS".into()),
                cli_available: false,
                first_model: None,
                start_command: None,
            };
        };
        let already_installed = installer::already_installed(&engine);
        let start_command = installer::docker_only_command(&engine);
        let accel = installer::Accel::from_str_opt(accel.as_deref());
        let variant = installer::Variant::from_str_opt(variant.as_deref());
        let cli_available = installer::has_cli_variant(&engine, os);
        match installer::recipe_for_variant(&engine, os, accel, variant) {
            Ok(r) => InstallPlan {
                supported: true,
                summary: r.summary,
                verified: r.verified,
                already_installed,
                blocker: installer::prereq_blocker(&engine, os),
                cli_available,
                first_model: r.first_model,
                start_command,
                engine,
            },
            // The blocker carries the "can't install here" message; leaving summary empty avoids
            // the UI rendering the same text twice (blocker + summary).
            Err(e) => InstallPlan {
                supported: false,
                summary: String::new(),
                verified: false,
                already_installed,
                blocker: Some(e),
                cli_available,
                first_model: None,
                start_command,
                engine,
            },
        }
    })
    .await
    .unwrap_or(fallback)
}

/// Install a Tier-1 engine, streaming progress to the webview as `install://progress` events
/// (`phase`/`log`/`done`/`error`). Idempotent (a detect-first hit returns immediately); refuses
/// on a prereq blocker. The heavy work runs off the UI thread. `with_model`: the person also chose the
/// model the dialog offers (`InstallPlan::first_model`); without it no model is downloaded.
#[tauri::command]
async fn install_engine(app: tauri::AppHandle, engine: String, accel: Option<String>, variant: Option<String>, with_model: Option<bool>) -> Result<(), String> {
    let os = installer::Os::current().ok_or_else(|| "unsupported OS for the installer".to_string())?;
    // EVERYTHING here runs inside spawn_blocking. `already_installed` builds an
    // `openhydra_agent::ReqwestClient` (reqwest::blocking, which owns a tokio runtime); creating
    // or dropping that in the async command context panics ("Cannot drop a runtime in a context
    // where blocking is not allowed"). A blocking-pool thread has no runtime context, so it's safe.
    // Every terminal path emits a `done`/`error` event so the UI overlay can never hang silently.
    tauri::async_runtime::spawn_blocking(move || {
        if installer::already_installed(&engine) {
            installer::emit_done(&app, &engine, format!("{engine} is already installed"));
            return Ok(());
        }
        if let Some(blocker) = installer::prereq_blocker(&engine, os) {
            installer::emit_error(&app, &engine, blocker.clone());
            return Err(blocker);
        }
        let accel = installer::Accel::from_str_opt(accel.as_deref());
        let variant = installer::Variant::from_str_opt(variant.as_deref());
        let recipe = match installer::recipe_for_variant(&engine, os, accel, variant) {
            Ok(r) => r,
            Err(e) => {
                installer::emit_error(&app, &engine, e.clone());
                return Err(e);
            }
        };
        let model = installer::model_to_download(&recipe, with_model.unwrap_or(false));
        // Downloads and runs an installer: confirmed natively, outside the page.
        if !native_confirm(&app, "Install engine?", &installer::install_question(&dialog_text(&engine, 40), model), "Install") {
            installer::emit_error(&app, &engine, "Install cancelled".to_string());
            return Err(CANCELLED.into());
        }
        let done_msg = recipe.completion_message();
        let eng = engine.clone();
        let result = installer::run_recipe(&app, &recipe).map(|()| {
            let Some(m) = model else { return installer::emit_done(&app, &eng, done_msg.clone()) };
            // As for a model added in Discover: "Share everything" doesn't share it by itself.
            let kept = {
                let _w = SHARE_POLICY_WRITE.lock().unwrap_or_else(|e| e.into_inner());
                keep_new_model_here(&share_policy_path(), m.name)
            };
            // The engine is there whether or not the model arrives.
            if let Err(e) = kept.and_then(|()| installer::pull_and_warm(&app, &eng, m.name)) {
                installer::emit_done(&app, &eng, format!("{done_msg} {} wasn't downloaded: {}.", m.name, e.trim_end_matches('.')));
            }
        });
        if let Err(e) = &result {
            installer::emit_error(&app, &eng, e.clone());
        }
        result
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Which engines are installed on disk (present, regardless of whether their server runs). Powers
/// the "Run" CTA for installed-but-idle engines. `reqwest`-free, but cheap fs/PATH checks still run
/// off the UI thread for consistency.
#[tauri::command]
async fn installed_engines() -> Vec<String> {
    tauri::async_runtime::spawn_blocking(|| {
        ["ollama", "lm-studio", "llama.cpp", "comfyui", "vllm", "sglang", "exo"]
            .into_iter()
            .filter(|e| installer::installed_on_disk(e))
            .map(String::from)
            .collect()
    })
    .await
    .unwrap_or_default()
}

/// The engines installed as a system service on this computer (Linux: Ollama's `ollama.service`),
/// for the Engines screen's cards: `{ "ollama": { state: "stopped" | "running", text, command } }`.
/// Empty off Linux and without the unit, so the cards are as before (12 Dec 2026, after the Linux
/// run). It may ask `systemctl`, so it runs off the UI thread.
#[tauri::command]
async fn engine_services() -> std::collections::BTreeMap<String, installer::EngineServiceView> {
    tauri::async_runtime::spawn_blocking(installer::engine_services).await.unwrap_or_default()
}

/// Start an installed engine's local server (the "Run" CTA). Best-effort; errors for engines that
/// need a model/cluster arg. `start_lm_studio_core` builds a reqwest client, so run off-thread.
#[tauri::command]
async fn run_engine(engine: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || installer::run_engine(&engine))
        .await
        .map_err(|e| e.to_string())?
}

/// What a chat command says when its `avoid` list isn't one.
const BAD_AVOID: &str = "avoid: at most 8 peer ids";

/// The computers (libp2p peer ids) a chat asks the gateway not to use for this one request ("try
/// again on another computer"), checked here so a bad list fails before anything is sent.
fn avoid_list(avoid: Option<Vec<String>>) -> Result<Vec<String>, String> {
    let list = avoid.unwrap_or_default();
    let ok = openhydra_agent::gateway::parse_avoid(&list).ok_or_else(|| BAD_AVOID.to_string())?;
    // In the order given (the set is only for checking).
    Ok(list.into_iter().map(|p| p.trim().to_string()).filter(|p| ok.contains(p)).collect())
}

/// Put `avoid` in a chat request's `openhydra` options (beside a fallback choice already there).
fn with_avoid(body: &mut serde_json::Value, avoid: &[String]) {
    if avoid.is_empty() {
        return;
    }
    if !body["openhydra"].is_object() {
        body["openhydra"] = serde_json::json!({});
    }
    body["openhydra"]["avoid"] = serde_json::json!(avoid);
}

/// One chat message from the UI (Chat/Code views).
#[derive(Deserialize, Clone)]
struct ChatMsgIn {
    role: String,
    content: String,
}

/// The most a streamed chat reply may carry into the chat view (room for an image as a data URL).
const MAX_CHAT_STREAM_BYTES: usize = 64 * 1024 * 1024;

/// Chats being streamed, by the id the UI gave them: setting the flag stops reading (the gateway
/// sees the connection close and stops the provider's generation).
static CHAT_STREAMS: std::sync::LazyLock<Mutex<HashMap<String, Arc<std::sync::atomic::AtomicBool>>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

/// Stream a chat completion through the local gateway: each answer fragment goes to `on_event` as
/// `{ "kind": "delta", "text" }` as it arrives, then one `{ "kind": "done", "openhydra", "usage",
/// "model", "finish_reason" }`, or `{ "kind": "error", "message" }` (the gateway's own error text, as
/// [`gateway_error`] formats it). Resolves when the stream ends. `chat_stop(stream_id)` ends it early.
#[tauri::command]
async fn chat_completion_stream(
    state: tauri::State<'_, AppState>,
    stream_id: String,
    model: String,
    messages: Vec<ChatMsgIn>,
    max_tokens: Option<u32>,
    temperature: Option<f64>,
    fallback: Option<String>,
    avoid: Option<Vec<String>>,
    // The page keeps this conversation on this computer: nobody else may answer it.
    here: Option<bool>,
    on_event: tauri::ipc::Channel<serde_json::Value>,
) -> Result<(), String> {
    let port = state.settings.lock().map_err(|e| e.to_string())?.gateway_port;
    let avoid = avoid_list(avoid)?;
    let mut body = serde_json::json!({
        "model": model,
        "messages": messages.iter().map(|m| serde_json::json!({ "role": m.role, "content": m.content })).collect::<Vec<_>>(),
        "max_tokens": max_tokens.unwrap_or(4096),
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    // What to do when a public card's provider can't serve (`ask` unless the user chose otherwise).
    if let Some(f) = fallback.filter(|f| openhydra_agent::cards::CardFallback::parse(f).is_some()) {
        body["openhydra"] = serde_json::json!({ "fallback": f });
    }
    with_avoid(&mut body, &avoid);
    if let Some(t) = temperature.filter(|t| t.is_finite() && (0.0..=2.0).contains(t)) {
        body["temperature"] = serde_json::json!(t);
    }
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    if let Ok(mut m) = CHAT_STREAMS.lock() {
        m.insert(stream_id.clone(), stop.clone());
    }
    let id = stream_id.clone();
    let joined = tauri::async_runtime::spawn_blocking(move || -> Result<(), String> {
        // Every exit sends a final "end", so the UI knows when the last event has arrived: Tauri
        // delivers large channel messages (an image as a data URL) after the command returns.
        let end = |on_event: &tauri::ipc::Channel<serde_json::Value>| {
            let _ = on_event.send(serde_json::json!({ "kind": "end" }));
        };
        let mut body = body;
        if here == Some(true) {
            hold_chat_here(&mut body, fetch_status(PROVIDER_STATUS_PORT, "/status/share").as_ref());
        }
        let client = gateway_client()?;
        // Open the request on its own thread, so Stop works while the gateway is still choosing a
        // model and provider (before it sends anything back): the chat ends at once, and the
        // response is dropped (closing the connection) when it arrives.
        let (rtx, rrx) = std::sync::mpsc::sync_channel(1);
        {
            let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
            let body = body.to_string();
            std::thread::spawn(move || {
                let _ = rtx.send(client.post_stream_any_status(&url, &body));
            });
        }
        let opened = loop {
            if stop.load(std::sync::atomic::Ordering::Relaxed) {
                let _ = on_event.send(serde_json::json!({ "kind": "stopped" }));
                end(&on_event);
                return Ok(());
            }
            match rrx.recv_timeout(std::time::Duration::from_millis(200)) {
                Ok(r) => break r,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    let _ = on_event.send(serde_json::json!({ "kind": "error", "message": "gateway: the request ended unexpectedly" }));
                    end(&on_event);
                    return Ok(());
                }
            }
        };
        let lines = match opened {
            Err(e) => {
                let _ = on_event.send(serde_json::json!({ "kind": "error", "message": format!("gateway: {e}") }));
                end(&on_event);
                return Ok(());
            }
            Ok(Err((status, text))) => {
                let v: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
                let event = if v["error"].get("openhydra").is_some() {
                    error_event(status, &v["error"])
                } else {
                    serde_json::json!({ "kind": "error", "message": gateway_error(status, &text) })
                };
                let _ = on_event.send(event);
                end(&on_event);
                return Ok(());
            }
            Ok(Ok(lines)) => lines,
        };
        // Read lines on their own thread so Stop takes effect at once, even while the stream is
        // quiet (a model loading sends only a keep-alive every 15 s). The reader ends at the next
        // line once we stop listening, which drops the connection and stops the generation.
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<String, String>>(256);
        std::thread::spawn(move || {
            for line in lines {
                if tx.send(line.map_err(|e| e.to_string())).is_err() {
                    break;
                }
            }
        });
        let mut done = false;
        let mut received = 0usize;
        loop {
            if stop.load(std::sync::atomic::Ordering::Relaxed) {
                let _ = on_event.send(serde_json::json!({ "kind": "stopped" }));
                break;
            }
            let line = match rx.recv_timeout(std::time::Duration::from_millis(200)) {
                Ok(Ok(l)) => l,
                Ok(Err(e)) => {
                    let _ = on_event.send(serde_json::json!({ "kind": "error", "message": format!("gateway: {e}") }));
                    break;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            };
            let Some(data) = line.strip_prefix("data:").map(str::trim) else { continue };
            // More than the chat view can hold: stop reading (the generation stops with it) and say
            // why, rather than freeze the window (ADVERSARIAL item 11).
            received = received.saturating_add(data.len());
            if received > MAX_CHAT_STREAM_BYTES {
                let _ = on_event.send(serde_json::json!({ "kind": "error", "message": "the reply is too long to show here (over 64 MB); stopped" }));
                break;
            }
            if data == "[DONE]" {
                done = true;
                break;
            }
            let Ok(chunk) = serde_json::from_str::<serde_json::Value>(data) else { continue };
            // A window that went away (reload) stops listening: stop reading too.
            if stream_events(&chunk).into_iter().any(|ev| on_event.send(ev).is_err()) {
                break;
            }
        }
        if !done {
            let _ = on_event.send(serde_json::json!({ "kind": "incomplete" }));
        }
        end(&on_event);
        Ok(())
    })
    .await;
    if let Ok(mut m) = CHAT_STREAMS.lock() {
        m.remove(&id);
    }
    joined.map_err(|e| e.to_string())?
}

/// The UI events for one SSE chunk of `/v1/chat/completions`: the text delta, and, on the final
/// chunk, the summary (telemetry, usage, model) or the gateway's error.
fn stream_events(chunk: &serde_json::Value) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    if let Some(err) = chunk.get("error") {
        out.push(error_event(502, err));
        return out;
    }
    let choice = &chunk["choices"][0];
    if let Some(t) = choice["delta"]["content"].as_str().filter(|t| !t.is_empty()) {
        // The chunk's model: after `auto` moved to its next choice, the model actually answering, so a
        // reply that's stopped before its final chunk still names it (review 11 Nov).
        let mut ev = serde_json::json!({ "kind": "delta", "text": t });
        if let Some(m) = chunk.get("model").and_then(serde_json::Value::as_str) {
            ev["model"] = serde_json::json!(m);
        }
        out.push(ev);
    }
    if let Some(t) = choice["delta"]["reasoning_content"].as_str().filter(|t| !t.is_empty()) {
        out.push(serde_json::json!({ "kind": "reasoning", "text": t }));
    }
    let finish = choice["finish_reason"].as_str();
    if finish.is_some() || chunk.get("openhydra").is_some() {
        out.push(serde_json::json!({
            "kind": "done",
            "finish_reason": finish,
            "openhydra": chunk.get("openhydra").cloned().unwrap_or_default(),
            "usage": chunk.get("usage").cloned().unwrap_or_default(),
            "model": chunk.get("model").cloned().unwrap_or_default(),
        }));
    }
    out
}

/// Stop every chat being streamed. Run when the page (re)loads: a reloaded page doesn't know the
/// stream ids, and the stream would otherwise read to the end (spending credits) into a channel
/// nothing listens to (ADVERSARIAL item 4).
fn stop_all_chat_streams() -> usize {
    let streams = CHAT_STREAMS.lock().map(|m| m.values().cloned().collect::<Vec<_>>()).unwrap_or_default();
    for flag in &streams {
        flag.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    streams.len()
}

/// Stop a chat started with `chat_completion_stream`.
#[tauri::command]
fn chat_stop(stream_id: String) {
    if let Some(flag) = CHAT_STREAMS.lock().ok().and_then(|m| m.get(&stream_id).cloned()) {
        flag.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Run a (non-streaming) chat completion through the LOCAL gateway — so the Chat/Code
/// views exercise the same network path as any OpenAI client pointed at this node:
/// gateway → discover → provider → engine. Returns the gateway's full JSON (including
/// the `openhydra` metrics block the UI shows under each reply). Rust-side HTTP so the
/// webview needs no CORS story.
#[tauri::command]
async fn chat_completion(
    state: tauri::State<'_, AppState>,
    model: String,
    messages: Vec<ChatMsgIn>,
    max_tokens: Option<u32>,
    temperature: Option<f64>,
    avoid: Option<Vec<String>>,
    here: Option<bool>,
) -> Result<serde_json::Value, String> {
    let port = state.settings.lock().map_err(|e| e.to_string())?.gateway_port;
    let avoid = avoid_list(avoid)?;
    // Default when the UI doesn't supply one: a generous chat budget, NOT the engine's own
    // default. LM Studio (and others) fall back to ~512 tokens when `max_tokens` is absent —
    // far too small for a reasoning model, which spends that entirely on hidden chain-of-thought
    // and never reaches the answer ("no visible text"). 4096 lets it finish thinking AND reply.
    const DEFAULT_CHAT_MAX_TOKENS: u32 = 4096;
    let mut body = serde_json::json!({
        "model": model,
        "messages": messages
            .iter()
            .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
            .collect::<Vec<_>>(),
        "max_tokens": max_tokens.unwrap_or(DEFAULT_CHAT_MAX_TOKENS),
    });
    // Sent when the UI passes one (the user set it): temperature 0 makes answers repeatable, and lets
    // the gateway's audits replay the request (it needs an explicit 0; an absent one may sample).
    if let Some(t) = temperature.filter(|t| t.is_finite() && (0.0..=2.0).contains(t)) {
        body["temperature"] = serde_json::json!(t);
    }
    with_avoid(&mut body, &avoid);
    tauri::async_runtime::spawn_blocking(move || {
        let mut body = body;
        if here == Some(true) {
            hold_chat_here(&mut body, fetch_status(PROVIDER_STATUS_PORT, "/status/share").as_ref());
        }
        let client = gateway_client()?;
        let (status, resp) = client
            .post_json_any_status(&format!("http://127.0.0.1:{port}/v1/chat/completions"), &body.to_string())
            .map_err(|e| format!("gateway: {e}"))?;
        if !(200..300).contains(&status) {
            return Err(gateway_error(status, &resp));
        }
        serde_json::from_str::<serde_json::Value>(&resp).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

// ── Connectors: detect installed coding tools + one-click wire them to the gateway ──

/// Detection status for every known connector (installed? where?). Read-only.
#[tauri::command]
fn connector_status() -> Vec<connectors::ConnectorStatus> {
    connectors::statuses()
}

/// The gateway origin the connectors point tools at (`http://127.0.0.1:<port>`).
fn gateway_origin(state: &tauri::State<'_, AppState>) -> Result<String, String> {
    let port = state.settings.lock().map_err(|e| e.to_string())?.gateway_port;
    Ok(format!("http://127.0.0.1:{port}"))
}

/// Preview (no write) what Connect would do for `key` — path, create/update, the full new content,
/// and any caveat. The UI shows this for confirmation before Apply.
#[tauri::command]
fn connector_preview(state: tauri::State<'_, AppState>, key: String) -> Result<connectors::ConnectPreview, String> {
    let origin = gateway_origin(&state)?;
    connectors::preview(&key, &origin)
}

/// Contract 5 (left-over C7): what Connect would write for `key` with `models`, for the Connect
/// dialog's "See what changes": the file, whether it is made or changed, any caveat, and OpenHydra's
/// entry with the local API key masked (the rest of the file, the user's own, isn't shown). Writes
/// nothing. Off the main thread: it reads the tool's config.
#[tauri::command(async)]
fn connector_plan(state: tauri::State<'_, AppState>, key: String, models: Option<Vec<String>>) -> Result<openhydra_agent::connect::ConnectPlan, String> {
    let origin = gateway_origin(&state)?;
    openhydra_agent::connect::plan(&key, &origin, &models.unwrap_or_default())
}

/// The most model names a Connect confirmation lists; the rest are counted.
const CONNECT_MODELS_LISTED: usize = 5;

/// The Connect confirmation's line about models, as `connector_apply` will write them: the one model
/// a single-model tool (Claude Code, Codex) will use, or the models added to a tool's list
/// (OpenCode, Pi, Continue). `None` for a tool that takes no model (Hermes), and for a list tool
/// given none (it gets OpenHydra's automatic choice, as before). Names come from the page: each is
/// cleaned for dialog text and cut short.
fn connect_models_line(key: &str, models: &[String]) -> Option<String> {
    let spec = openhydra_agent::connect::spec(key)?;
    if !spec.declares_models {
        return None;
    }
    let declared = openhydra_agent::connect::declared(models);
    let tool = spec.label;
    if spec.single_model {
        // The tool takes the first declared model, whatever it shows as.
        return Some(match declared.first().map(|m| dialog_text(m, 80)) {
            Some(m) if !m.is_empty() => format!("{tool} will use {m}."),
            Some(_) => format!("{tool} will use a model whose name has nothing that can be shown."),
            None => format!("{tool} will use openhydra/auto, which lets OpenHydra choose the model."),
        });
    }
    let names: Vec<String> = declared.iter().map(|m| dialog_text(m, 80)).filter(|m| !m.is_empty()).collect();
    let shown: Vec<&str> = names.iter().take(CONNECT_MODELS_LISTED).map(String::as_str).collect();
    let more = names.len().saturating_sub(shown.len());
    let list = match (shown.as_slice(), more) {
        ([], _) => return None,
        ([one], 0) => return Some(format!("Adds {one} to {tool}'s model list.")),
        (s, 0) => format!("{} and {}", s[..s.len() - 1].join(", "), s[s.len() - 1]),
        (s, n) => format!("{} and {n} more", s.join(", ")),
    };
    Some(format!("Adds {} models to {tool}'s model list: {list}.", names.len()))
}

/// The Connect confirmation: the file it creates or updates, that it's backed up, which model(s) the
/// tool gets ([`connect_models_line`]), and what else it will change (`warning`).
fn connect_confirm_text(kind: &str, action: &str, path: &str, warning: Option<&str>, key: &str, models: &[String]) -> String {
    let mut msg = format!(
        "Connect {} to OpenHydra? This {} {} so it sends its requests to your local OpenHydra gateway. An existing file is backed up first; Disconnect restores it.",
        dialog_text(kind, 40),
        if action == "create" { "creates" } else { "updates" },
        dialog_text(path, 160),
    );
    // Which model(s) the tool gets: the page chose them, so the user sees them before agreeing.
    if let Some(line) = connect_models_line(key, models) {
        msg.push_str("\n\n");
        msg.push_str(&line);
    }
    // What else it will do or change (a YAML file reformatted; on Windows, the tool's installs in
    // WSL wired too): said before the user agrees, not after (review 26 Nov).
    if let Some(w) = warning {
        msg.push_str("\n\n");
        msg.push_str(&dialog_text(w, 400));
    }
    msg
}

/// Write the OpenHydra block into `key`'s config (backs up any existing file first). Called only
/// after the user confirms the preview. `models` declares specific network model ids in the tool's
/// own picker (OpenCode, Pi and Continue list several; Claude Code and Codex take the first as their
/// one model); omit/empty ⇒ just `openhydra/auto`.
#[tauri::command(async)]
fn connector_apply(
    app: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
    key: String,
    models: Option<Vec<String>>,
) -> Result<connectors::ConnectReport, String> {
    let origin = gateway_origin(&state)?;
    // Writes into another program's config file: say which one, and that it's backed up first.
    let preview = connectors::preview(&key, &origin)?;
    let msg = connect_confirm_text(&preview.kind, &preview.action, &preview.path, preview.warning.as_deref(), &key, models.as_deref().unwrap_or_default());
    if !native_confirm(&app, "Connect tool?", &msg, "Connect") {
        return Err(CANCELLED.into());
    }
    connectors::apply_with_models(&key, &origin, &models.unwrap_or_default())
}

/// Un-wire `key`: restore the pristine pre-OpenHydra config from its backup, or delete a file we
/// created. The inverse of `connector_apply` (the Disconnect button). Off the main thread: on Windows
/// it also undoes configs inside WSL, whose file access can wait for a stopped distro to boot.
#[tauri::command(async)]
fn connector_disconnect(key: String) -> Result<connectors::DisconnectReport, String> {
    connectors::disconnect(&key)
}

// ── `openhydra` CLI-on-PATH (Layer 1) ──────────────────────────────────────────
// The bundled agent sidecar is the full CLI but isn't on PATH for app installs, so the Connectors
// "Terminal" snippets + `openhydra launch` fail with command-not-found. These expose an in-app
// "Install command-line tool" action (the VS Code model). See docs/CLI_ON_PATH_PLAN_v1.md.

/// Is `openhydra` runnable from a terminal, where from, and where would we install it? Read-only.
// Off the main thread (live test 7 Dec, finding A): it can wait on files, a lock or a program.
#[tauri::command(async)]
fn cli_status() -> cli::CliStatus {
    cli::status()
}

/// Link/copy the bundled sidecar onto PATH as `openhydra`. On macOS this shows one admin prompt
/// (osascript) — run off the UI thread so the prompt doesn't freeze the window.
#[tauri::command]
async fn install_cli() -> Result<cli::InstallReport, String> {
    tauri::async_runtime::spawn_blocking(cli::install)
        .await
        .map_err(|e| format!("install task failed: {e}"))?
}

/// Remove the managed `openhydra` command. Asked in a native dialog, so only the user removes it.
#[tauri::command]
async fn uninstall_cli(app: tauri::AppHandle) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        if !native_confirm(&app, "Remove the openhydra command?", "Terminal commands that start with openhydra stop working until you install it again. Tools you connected keep working.", "Remove") {
            return Err("Cancelled".to_string());
        }
        cli::uninstall()
    })
    .await
    .map_err(|e| format!("uninstall task failed: {e}"))?
}

/// Open a tool's GUI (the App/Editor "Connect & Open" action): the OpenCode/Hermes desktop app or the
/// Continue/Claude editor, via the tool's `gui_target`. Best-effort — an Err leaves the (already
/// written) config in place and the UI toasts a manual-open fallback.
// Off the main thread (live test 7 Dec, finding A): it can wait on files, a lock or a program.
#[tauri::command(async)]
fn open_gui(key: String) -> Result<(), String> {
    use openhydra_agent::connect::spec;
    use std::process::Command;
    let spec = spec(&key).ok_or_else(|| format!("unknown connector '{key}'"))?;
    let app = spec.gui_target.ok_or_else(|| format!("{key} has no GUI to open"))?;
    // Run + WAIT for the launcher to exit so we report real success. `open`/`code` return promptly
    // after handing off to LaunchServices, but `open -a` exits non-zero when the app is missing — a
    // bare spawn would mask that as success and the UI would falsely toast "opening…".
    let run = |mut cmd: Command, what: String| -> Result<(), String> {
        match cmd.status() {
            Ok(s) if s.success() => Ok(()),
            Ok(s) => Err(format!("{what} failed ({s})")),
            Err(e) => Err(format!("{what}: {e}")),
        }
    };
    // Editor tools: prefer the `code` CLI (via the GUI-PATH resolver) so an open workspace is reused;
    // fall back to macOS `open -a <app>`. App tools: `open -a <app>`.
    if matches!(spec.kind, openhydra_agent::connect::Kind::ContinueYaml | openhydra_agent::connect::Kind::ClaudeSettings) {
        if let Some(code) = crate::installer::resolve_program("code") {
            return run(crate::proc::command(code), "launch VS Code".into());
        }
    }
    #[cfg(target_os = "macos")]
    {
        let mut c = crate::proc::command("open");
        c.args(["-a", app]);
        run(c, format!("open {app}"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = app;
        Err(format!("the app can open {key}'s window only on macOS; open {app} yourself"))
    }
}

/// What the Test button reports from a gateway reply: the model that answered and where it ran
/// ("qwen2.5-coder:1.5b on this device"), or just the model from a gateway that doesn't say where.
fn answered_by(reply: &serde_json::Value) -> String {
    let model = reply.get("model").and_then(|m| m.as_str()).unwrap_or("ok");
    match reply.pointer("/openhydra/served_on_text").and_then(|w| w.as_str()).filter(|w| !w.is_empty()) {
        // The agent's words for its own machine are the app's "this device" (as on the chat page).
        Some("on your machine") => format!("{model} on this device"),
        Some("on the gateway's own machine") => format!("{model} on the gateway's own device"),
        Some(place) => format!("{model} {place}"),
        None => model.to_string(),
    }
}

/// "Test" button: a bounded 1-token `openhydra/auto` completion through the local gateway; returns
/// the model that served it, or an actionable error (gateway down / no provider).
#[tauri::command]
async fn connector_test(state: tauri::State<'_, AppState>) -> Result<String, String> {
    let port = state.settings.lock().map_err(|e| e.to_string())?.gateway_port;
    let body = serde_json::json!({
        "model": "openhydra/auto",
        "max_tokens": 1,
        "messages": [{ "role": "user", "content": "ping" }],
    });
    tauri::async_runtime::spawn_blocking(move || {
        let client = gateway_client()?;
        // Read the body whatever the status: a refusal (no provider, none at the authenticity floor
        // set in Settings) says why, and isn't the gateway being unreachable (review round 4 G4-9).
        let (status, resp) = client
            .post_json_any_status(&format!("http://127.0.0.1:{port}/v1/chat/completions"), &body.to_string())
            .map_err(|e| format!("gateway unreachable on :{port} — is OpenHydra sharing/serving? ({e})"))?;
        let v: serde_json::Value = serde_json::from_str(&resp).map_err(|_| format!("gateway answered {status}: {resp}"))?;
        if let Some(err) = v.get("error") {
            return Err(err.get("message").and_then(|m| m.as_str()).unwrap_or("gateway error").to_string());
        }
        if !(200..300).contains(&status) {
            return Err(format!("gateway answered {status}"));
        }
        Ok(answered_by(&v))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// The imported cards the gateway can use — every public card, and a private card when a credential
/// for its swarm is held (the gateway's own rule) — as `{libp2p_peer_id, openhydra_peer_id, model_id,
/// private}`.
fn usable_card_providers() -> Vec<serde_json::Value> {
    let now = now_unix_ms();
    let creds = openhydra_agent::swarms::CredentialStore::new(swarms_dir());
    openhydra_agent::cards::CardStore::new(cards_file_path())
        .valid_cards(now)
        .into_iter()
        .filter(|c| c.swarm_public_key.is_empty() || creds.credential_for_swarm(&c.swarm_public_key, now).is_some())
        .map(|c| {
            serde_json::json!({
                "libp2p_peer_id": c.libp2p_peer_id,
                "openhydra_peer_id": c.openhydra_peer_id,
                "model_id": c.model_id,
                "private": !c.swarm_public_key.is_empty(),
            })
        })
        .collect()
}

/// The model ids the local gateway lists at `/v1/models` (without `openhydra/auto`), or `None` when
/// it doesn't answer.
fn gateway_model_ids(port: u16) -> Option<Vec<String>> {
    use openhydra_agent::adapter::HttpClient;
    let body = gateway_client().ok()?.get(&format!("http://127.0.0.1:{port}/v1/models")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&body).ok()?;
    Some(
        v.get("data")?
            .as_array()?
            .iter()
            .filter_map(|m| m.get("id").and_then(|i| i.as_str()))
            .filter(|id| *id != "openhydra/auto")
            .map(str::to_string)
            .collect(),
    )
}

/// Is the local gateway answering? (backend-side to avoid webview CORS)
#[tauri::command]
async fn gateway_health(state: tauri::State<'_, AppState>) -> Result<bool, ()> {
    let port = state.settings.lock().expect("settings lock").gateway_port;
    Ok(tauri::async_runtime::spawn_blocking(move || {
        use openhydra_agent::adapter::HttpClient;
        gateway_client()
            .map(|c| c.get(&format!("http://127.0.0.1:{port}/v1/models")).is_ok())
            .unwrap_or(false)
    })
    .await
    .unwrap_or(false))
}

/// The changes in `next` that send this node's traffic somewhere new or widen what it does for
/// others, each as a sentence for the confirmation dialog. Empty when nothing widens.
fn settings_widening(prev: &Settings, next: &Settings) -> Vec<String> {
    let mut out = Vec::new();
    let added: Vec<String> = next
        .bootstraps
        .iter()
        .map(|b| b.trim())
        .filter(|b| !b.is_empty() && !prev.bootstraps.iter().any(|p| p.trim() == *b))
        .map(|b| dialog_text(b, 120))
        .collect();
    if !added.is_empty() {
        out.push(format!("Connect to new bootstrap peers: {}", added.join(", ")));
    }
    let endpoint = next.engine_endpoint.trim();
    if !endpoint.is_empty() && endpoint != prev.engine_endpoint.trim() {
        out.push(format!("Send the requests your device serves to this engine: {}", dialog_text(endpoint, 120)));
    }
    if next.peer_relay && !prev.peer_relay {
        out.push("Relay other peers' traffic through your device.".to_string());
    }
    if next.public_network && !prev.public_network {
        // Relays only when they will be used (Linux run 10 Dec: said with relays set to "Don't use").
        out.push(if next.openhydra_relays {
            "Join OpenHydra's public network (its bootstrap nodes and relays).".to_string()
        } else {
            "Join OpenHydra's public network (its bootstrap nodes only).".to_string()
        });
    }
    if tokenizer_downloads_on(next) && !tokenizer_downloads_on(prev) {
        out.push("Download model tokenizers from Hugging Face the first time each model is used (huggingface.co then learns which models you use).".to_string());
    }
    if next.audit_replay && !prev.audit_replay {
        out.push("Send some of your own requests to a second provider to check answers.".to_string());
    }
    if next.lan_discovery && !prev.lan_discovery {
        out.push("Find and connect to OpenHydra peers on your local network (they learn this device's peer id and addresses).".to_string());
    }
    if next.public_network && next.openhydra_relays && !prev.openhydra_relays {
        out.push("Use OpenHydra's relay servers again: they carry connections to this device when a direct one can't be made.".to_string());
    }
    if next.connection_reversal && !prev.connection_reversal {
        out.push("Connect directly to the addresses other peers advertise (connection reversal).".to_string());
    }
    let pcp = next.pcp_gateway.trim();
    if !pcp.is_empty() && pcp != prev.pcp_gateway.trim() {
        out.push(format!("Ask your router ({}) to open this device's sharing ports to incoming IPv6 connections.", dialog_text(pcp, 60)));
    }
    let listen: Vec<String> = next
        .listen_extra
        .iter()
        .map(|a| a.trim())
        .filter(|a| !a.is_empty() && !prev.listen_extra.iter().any(|p| p.trim() == *a))
        .map(|a| dialog_text(a, 120))
        .collect();
    if !listen.is_empty() {
        out.push(format!("Accept connections on new addresses: {}.", listen.join(", ")));
    }
    if !next.public_network && !next.allow_swarm_peers && prev.allow_swarm_peers {
        out.push("Accept connections from peers that aren't members of your groups.".to_string());
    }
    out
}

/// Reject settings the app could act on harmfully: they choose who this node talks to (bootstraps,
/// the network settings) and where the provider sends the network's prompts (engine endpoint).
/// Errors are shown to the user as "Save failed: …".
fn validate_settings(s: &Settings) -> Result<(), String> {
    let cap = s.max_price_per_mtok.trim();
    if !cap.is_empty() {
        openhydra_agent::prices::parse_usdc(cap).map_err(|e| format!("The most you'd pay: {e}"))?;
    }
    if s.bootstraps.len() > 32 {
        return Err("at most 32 bootstrap addresses".into());
    }
    for b in &s.bootstraps {
        let b = b.trim();
        // Parsed exactly as the node parses it at startup: a bad one would stop sharing and the
        // gateway from starting at all.
        let ok = b.starts_with('/') && b.len() <= 256 && openhydra_agent::check_bootstrap_addr(b).is_ok();
        if !ok {
            return Err(format!(
                "bootstrap address isn't a multiaddr like /ip4/1.2.3.4/tcp/4001/p2p/12D3Koo…: {}",
                b.chars().take(80).collect::<String>().escape_debug()
            ));
        }
    }
    if s.gateway_port < 1024 {
        return Err("gateway port must be 1024–65535".into());
    }
    if !matches!(s.min_authenticity.as_str(), "off" | "A1" | "A2") {
        return Err("minimum authenticity must be off, A1 or A2".into());
    }
    if s.engine_kind != "auto" && !ENGINE_KINDS.contains(&s.engine_kind.as_str()) {
        return Err(format!("unknown engine: {}", s.engine_kind.escape_debug()));
    }
    for (label, url) in [("engine endpoint", &s.engine_endpoint)] {
        let url = url.trim();
        if url.is_empty() {
            continue;
        }
        match tauri::Url::parse(url) {
            Ok(u) if matches!(u.scheme(), "http" | "https") && u.host_str().is_some() && u.username().is_empty() && u.password().is_none() => {}
            _ => return Err(format!("{label} must be an http(s) URL without a user name or password")),
        }
    }
    if s.device_name.chars().count() > 64 || s.device_name.chars().any(char::is_control) {
        return Err("device name: at most 64 characters, no control characters".into());
    }
    validate_network_settings(s)
}

/// Settings › Network (9 Dec): what goes on the helpers' command lines. Nothing accepted starts with
/// `-`, and each value is passed as its own argument.
fn validate_network_settings(s: &Settings) -> Result<(), String> {
    let name = s.network_id.trim();
    if !name.is_empty() && (name.starts_with('-') || !openhydra_agent::valid_network_name(name)) {
        return Err("network name: 1–64 letters, digits, '.', '_' or '-', not starting with '-'".into());
    }
    let listen: Vec<&str> = s.listen_extra.iter().map(|a| a.trim()).filter(|a| !a.is_empty()).collect();
    if listen.len() > 8 {
        return Err("at most 8 extra listen addresses".into());
    }
    let quote = |a: &str| a.chars().take(80).collect::<String>().escape_debug().to_string();
    let fixed = [format!("/ip4/0.0.0.0/tcp/{PROVIDER_PORT}"), format!("/ip4/0.0.0.0/udp/{PROVIDER_PORT}/quic-v1")];
    for (i, a) in listen.iter().enumerate() {
        let port = match openhydra_agent::check_listen_addr(a) {
            Ok(p) if a.starts_with('/') && a.len() <= 128 => p,
            _ => return Err(format!("listen address isn't like /ip4/0.0.0.0/tcp/4111 or /ip6/::/udp/4111/quic-v1: {}", quote(a))),
        };
        if port < 1024 || [GATEWAY_PORT, PROVIDER_STATUS_PORT, GATEWAY_STATUS_PORT, s.gateway_port].contains(&port) {
            return Err(format!(
                "listen address port must be 1024–65535 and not one the app uses itself (4112, 9464, 9465, the local API port): {}",
                quote(a)
            ));
        }
        if listen[..i].contains(a) || fixed.iter().any(|f| f == a) {
            return Err(format!("listen address is listed twice or is already used: {}", quote(a)));
        }
    }
    let pcp = s.pcp_gateway.trim();
    if !pcp.is_empty() {
        match pcp.parse::<std::net::IpAddr>() {
            Ok(ip) if !ip.is_unspecified() && !ip.is_multicast() => {}
            _ => return Err("router address must be an IP address like 192.168.1.1 or fe80::1".into()),
        }
    }
    if !(30..=140).contains(&s.reannounce_secs) {
        return Err("re-announce interval must be 30–140 seconds".into());
    }
    Ok(())
}

/// What `save_settings` keeps from the saved settings whatever the page sends: the network key and
/// allowlist files (set only by their native-dialog commands) and the retired `search_url` (web
/// search left the app on 9 Dec: the field stays readable so old files load, but nothing reads it).
fn keep_files_and_retired(next: &mut Settings, cur: &Settings) {
    next.network_key_file = cur.network_key_file.clone();
    next.allow_peers_file = cur.allow_peers_file.clone();
    next.search_url = cur.search_url.clone();
}

#[tauri::command(async)]
fn save_settings(app: tauri::AppHandle, state: tauri::State<'_, AppState>, mut settings: Settings) -> Result<(), String> {
    validate_settings(&settings)?;
    let prev = state.settings.lock().map_err(|e| e.to_string())?.clone();
    let mut widening = settings_widening(&prev, &settings);
    // Joining the public network makes what is shared with everyone public too: say what.
    if settings.public_network && !prev.public_network {
        let policy = openhydra_agent::SharePolicy::load(&share_policy_path()).unwrap_or_else(|_| openhydra_agent::SharePolicy::share_nothing());
        let shared = global_exposure(&with_decision_models(policy));
        if !shared.is_empty() {
            widening.push(format!("Make what you share with everyone visible on the public network: {}.", shared.describe()));
        }
    }
    if !widening.is_empty()
        && !native_confirm(
            &app,
            "Change network settings?",
            &format!(
                "{}\n\nOnly continue if you made this change.",
                widening.iter().map(|w| format!("• {w}")).collect::<Vec<_>>().join("\n")
            ),
            "Save",
        )
    {
        return Err(CANCELLED.into());
    }
    // Going private with OpenHydra's own bootstraps in the list: they won't be used (the agent drops
    // them); offer to take them out of the list too (D3).
    if prev.public_network && !settings.public_network {
        let public: Vec<String> = settings.bootstraps.iter().filter(|b| openhydra_agent::is_openhydra_bootstrap(b)).cloned().collect();
        if !public.is_empty()
            && native_choice(
                &app,
                "Remove OpenHydra's bootstrap peers?",
                &format!(
                    "Your list includes OpenHydra's public bootstrap peers. A private deployment doesn't use them either way.\n\n{}",
                    public.iter().map(|b| dialog_text(b, 120)).collect::<Vec<_>>().join("\n")
                ),
                "Remove",
                "Keep",
            )
        {
            settings.bootstraps.retain(|b| !openhydra_agent::is_openhydra_bootstrap(b));
        }
    }
    let mut cur = state.settings.lock().map_err(|e| e.to_string())?;
    // Preserve fields the settings FORM doesn't own — taking the payload verbatim would reset them.
    // `sharing_enabled` is managed by start/stop_provider (a save must not clear a live sharing intent
    // → it would break resume-on-launch); `schema_version` is managed by load_settings' migration.
    // `resume_on_launch` IS surfaced by the settings toggle now, so its payload value is honoured.
    settings.sharing_enabled = cur.sharing_enabled;
    settings.schema_version = cur.schema_version;
    settings.share_policy_initialized = cur.share_policy_initialized;
    settings.sharing_confirmed = cur.sharing_confirmed;
    settings.share_paused_until_ms = cur.share_paused_until_ms;
    // The hole-punch switches are set in the file only (never on a screen).
    settings.punch = cur.punch.clone();
    keep_files_and_retired(&mut settings, &cur);
    // `shared_models` is the policy MIRROR now, owned by the Share view (save_share_policy /
    // reset_share_policy), not the settings form. Preserve it so a stale echoed payload from the
    // form can't clobber the freshly-synced mirror (L4). The form no longer sends it either.
    settings.shared_models = cur.shared_models.clone();
    // Payment channels are saved by their own command (`save_channel_settings`).
    settings.channels = cur.channels.clone();
    store_settings(&settings)?;
    *cur = settings;
    Ok(())
}

// ── Menubar/tray menu ──
// Mirrors the in-app tray preview: Open · Sharing (checkable) · Model · ▲ served · ▼ used · Quit.
// macOS auto-shows a tray menu on left-click, so there's no just-in-time hook to refresh it first —
// instead a lightweight background thread rebuilds the menu every few seconds (and the Sharing
// handler rebuilds it immediately) so it's already current when the user clicks.

/// What the tray menu displays. `sharing` = the provider role is running; the counters + model come
/// from the same `--status-bind` snapshot the UI polls (a loopback GET, no extra deps).
struct TrayStats {
    sharing: bool,
    model: String,
    served: u64,
    used: u64,
    /// The provider's gate state (`open`, `paused`, `stopping`, …; empty when not sharing or unknown).
    gate: String,
    /// When a timed pause ends (unix ms).
    paused_until_ms: Option<u64>,
    /// Answers being given now.
    in_flight: u64,
    /// The app quits once those answers finish.
    quitting: bool,
}

fn tray_stats(state: &AppState) -> TrayStats {
    // Reaped here too: with the window hidden nothing else notices a provider that has gone.
    let (sharing, stopping) = state.provider.lock().map(|mut r| { r.reap(); (r.status.running, r.status.stopping) }).unwrap_or((false, false));
    let gw = state.gateway.lock().map(|r| r.status.running).unwrap_or(false);
    let (mut model, mut served, mut used) = (String::new(), 0u64, 0u64);
    let (mut gate, mut paused_until_ms, mut in_flight) = (String::new(), None, 0u64);
    if sharing || gw {
        let base_port = if sharing { PROVIDER_STATUS_PORT } else { GATEWAY_STATUS_PORT };
        if let Some(mut snap) = fetch_status(base_port, "/status") {
            if sharing && gw {
                if let Some(g) = fetch_status(GATEWAY_STATUS_PORT, "/status") {
                    merge_transfers(&mut snap, g.get("transfers").cloned().unwrap_or_default());
                }
            }
            if sharing {
                let g = snap.get("gate");
                gate = g.and_then(|g| g.get("state")).and_then(|v| v.as_str()).unwrap_or("").to_string();
                paused_until_ms = g.and_then(|g| g.get("paused_until_ms")).and_then(|v| v.as_u64());
                in_flight = g.and_then(|g| g.get("in_flight")).and_then(|v| v.as_u64()).unwrap_or(0);
            }
            let t = snap.get("transfers");
            served = t.and_then(|t| t.get("tokens_served")).and_then(|v| v.as_u64()).unwrap_or(0);
            used = t.and_then(|t| t.get("tokens_consumed")).and_then(|v| v.as_u64()).unwrap_or(0);
            // Prefer a model THIS node serves; else the first model seen on the network.
            if sharing {
                if let Some(k) = t
                    .and_then(|t| t.get("per_model"))
                    .and_then(|v| v.as_object())
                    .and_then(|o| o.keys().next())
                {
                    model = k.clone();
                }
            }
            if model.is_empty() {
                if let Some(first) = snap
                    .get("network")
                    .and_then(|n| n.get("known_models"))
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.iter().find_map(|v| v.as_str()))
                {
                    model = first.to_string();
                }
            }
        }
    }
    if stopping {
        gate = "stopping".into();
    }
    TrayStats { sharing, model, served, used, gate, paused_until_ms, in_flight, quitting: QUIT_PENDING.load(std::sync::atomic::Ordering::SeqCst) }
}

/// "in 42 min", "in 3 h 5 min": how long until `until_ms`, for the tray (no clock time: the tray
/// has no time zone to say it in).
fn fmt_in(until_ms: u64, now_ms: u64) -> String {
    let mins = until_ms.saturating_sub(now_ms).div_ceil(60_000).max(1);
    match (mins / 60, mins % 60) {
        (0, m) => format!("in {m} min"),
        (h, 0) => format!("in {h} h"),
        (h, m) => format!("in {h} h {m} min"),
    }
}

/// The tray's line about sharing, under the Sharing switch (None: nothing to add).
fn tray_sharing_line(s: &TrayStats, now_ms: u64) -> Option<String> {
    let answers = |n: u64| if n == 1 { "1 answer".to_string() } else { format!("{n} answers") };
    if !s.sharing {
        return None;
    }
    Some(match s.gate.as_str() {
        "stopping" if s.quitting => format!("Quitting when {} finish{}", answers(s.in_flight.max(1)), if s.in_flight <= 1 { "es" } else { "" }),
        "stopping" => format!("Stopping · finishing {}", answers(s.in_flight.max(1))),
        "paused" => {
            let until = s.paused_until_ms.map_or_else(|| "until you resume".to_string(), |u| format!("· resumes {}", fmt_in(u, now_ms)));
            if s.in_flight > 0 { format!("Paused {until} · finishing {}", answers(s.in_flight)) } else { format!("Paused {until}") }
        }
        "held" => "Paused by a rule".to_string(),
        "off_by_schedule" => "Off by schedule".to_string(),
        "warming" => "Starting up".to_string(),
        _ if s.in_flight > 0 => format!("Giving {}", answers(s.in_flight)),
        _ => return None,
    })
}

/// Compact human count for the menu (1280 → "1k", 2_400_000 → "2.4M").
fn fmt_count(n: u64) -> String {
    if n < 1_000 {
        n.to_string()
    } else if n < 1_000_000 {
        format!("{}k", ((n as f64) / 1_000.0).round() as u64)
    } else {
        format!("{:.1}M", (n as f64) / 1_000_000.0)
    }
}

/// Build the tray menu for a given snapshot. Actionable: Open, Sharing (checkable), Quit. The
/// Model/served/used rows are disabled — glanceable info, matching the in-app preview.
fn build_tray_menu<R: tauri::Runtime, M: tauri::Manager<R>>(
    m: &M,
    s: &TrayStats,
) -> tauri::Result<tauri::menu::Menu<R>> {
    use tauri::menu::{CheckMenuItem, Menu, MenuItem, PredefinedMenuItem};
    let open = MenuItem::with_id(m, "open", "Open OpenHydra", true, None::<&str>)?;
    let stopping = s.gate == "stopping";
    let sharing = CheckMenuItem::with_id(m, "sharing", "Sharing", !stopping, s.sharing && !stopping, None::<&str>)?;
    // Under the switch: what sharing is doing, and the pause controls (sharing scheduler, stage 1).
    let line = tray_sharing_line(s, unix_ms()).map(|t| MenuItem::with_id(m, "sharing-line", t, false, None::<&str>)).transpose()?;
    let can_pause = s.sharing && !stopping;
    let pause_hour = (can_pause && s.gate != "paused").then(|| MenuItem::with_id(m, "pause-1h", "Pause sharing for 1 hour", true, None::<&str>)).transpose()?;
    let pause = (can_pause && s.gate != "paused").then(|| MenuItem::with_id(m, "pause", "Pause sharing until I resume", true, None::<&str>)).transpose()?;
    let resume = (can_pause && s.gate == "paused").then(|| MenuItem::with_id(m, "resume", "Resume sharing", true, None::<&str>)).transpose()?;
    let stop_now = (stopping && !s.quitting).then(|| MenuItem::with_id(m, "stop-now", "Stop now", true, None::<&str>)).transpose()?;
    let model = MenuItem::with_id(
        m,
        "model",
        format!("Model · {}", if s.model.is_empty() { "—" } else { &s.model }),
        false,
        None::<&str>,
    )?;
    let served =
        MenuItem::with_id(m, "served", format!("▲ {} served", fmt_count(s.served)), false, None::<&str>)?;
    let used =
        MenuItem::with_id(m, "used", format!("▼ {} used", fmt_count(s.used)), false, None::<&str>)?;
    let quit = MenuItem::with_id(m, "quit", if s.quitting { "Quit now" } else { "Quit OpenHydra" }, true, None::<&str>)?;
    let (sep1, sep2, sep3) = (PredefinedMenuItem::separator(m)?, PredefinedMenuItem::separator(m)?, PredefinedMenuItem::separator(m)?);
    let mut items: Vec<&dyn tauri::menu::IsMenuItem<R>> = vec![&open, &sep1, &sharing];
    for item in [&line, &pause_hour, &pause, &resume, &stop_now].into_iter().flatten() {
        items.push(item);
    }
    items.extend([&model as &dyn tauri::menu::IsMenuItem<R>, &sep2, &served, &used, &sep3, &quit]);
    Menu::with_items(m, &items)
}

/// Rebuild + install a fresh tray menu. The figures come from the helpers' status (two loopback
/// reads that can wait up to seconds each), read on a worker thread; only the menu swap runs on the
/// main thread, as menus must (live test 7 Dec, finding A: the reads ran on the main thread when
/// called from a tray click, and could stall the window).
fn refresh_tray_menu<R: tauri::Runtime>(app: &tauri::AppHandle<R>) {
    let handle = app.clone();
    std::thread::spawn(move || {
        let seq = TRAY_READ.fetch_add(1, Ordering::SeqCst) + 1;
        let s = tray_stats(&handle.state::<AppState>());
        let h = handle.clone();
        let _ = handle.run_on_main_thread(move || {
            if tray_read_is_newest(&TRAY_SHOWN, seq) {
                install_tray_menu(&h, &s);
            }
        });
    });
}

/// Tray reads, numbered as they start ([`TRAY_READ`]), and the newest one whose menu is on the tray
/// ([`TRAY_SHOWN`]): a slow read that started earlier never replaces the menu of a later one.
static TRAY_READ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TRAY_SHOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the read numbered `seq` is newer than the one shown (and is now the one shown).
fn tray_read_is_newest(shown: &std::sync::atomic::AtomicU64, seq: u64) -> bool {
    shown.fetch_max(seq, Ordering::SeqCst) < seq
}

/// Put a menu built from `s` on the tray (main thread only).
fn install_tray_menu<R: tauri::Runtime>(app: &tauri::AppHandle<R>, s: &TrayStats) {
    if let Some(tray) = app.tray_by_id("main") {
        if let Ok(menu) = build_tray_menu(app, s) {
            let _ = tray.set_menu(Some(menu));
        }
    }
}

// ── Model logos ──

/// A model's organisation and its logo, for the app's model lists (and a coding tool's, by its name).
#[derive(Debug, Serialize)]
struct ModelLogo {
    /// The organisation whose logo it is (the same as `org`; kept for pages written for the first
    /// version), or the coding tool's name.
    company: String,
    /// The organisation on Hugging Face (or an Ollama namespace, for `initials`).
    org: String,
    /// Its logo as a `data:` URL, when there is one on this computer.
    logo: Option<String>,
    /// The organisation came from this computer's own link (where its copy was downloaded from).
    from_link: bool,
    /// `source` (from a link), `family` (from the model's name), `initials` (a link's organisation
    /// shown as two letters: no picture will be fetched).
    basis: openhydra_agent::model_logos::Basis,
    /// Named by another computer (a card or a listing): its statement, never checked.
    stated: bool,
}

fn logos_dir() -> PathBuf {
    openhydra_dir().join("cache").join("logos")
}

/// The organisations whose logos the user hid (`hide_logo`), outside the logo folder so pruning
/// never drops it.
fn logos_blocked_path() -> PathBuf {
    openhydra_dir().join("cache").join("logos-blocked.json")
}

/// One fetch of logos at a time: two screens asking at once would fetch the same company twice.
static LOGO_FETCH_LOCK: Mutex<()> = Mutex::new(());

/// When organisations named by other computers were looked up, for the hourly budget.
static ELSEWHERE_LOOKUPS: Mutex<VecDeque<std::time::SystemTime>> = Mutex::new(VecDeque::new());

/// The logo of each ask (see `openhydra_agent::model_logos`; link design §5): read from this
/// computer's folders, and fetched from Hugging Face when the "Model logos" setting is on and this
/// isn't a private deployment. Takes plain names (the first version) or `{ name, source, origin }`
/// asks. Answers by the ask's key (the name, or `name + "\u0000" + source`); a model with nothing to
/// show is left out. At most 8 organisations are fetched a call (4 of them named by other computers,
/// and 20 of those an hour), and 256 asks answered.
#[tauri::command]
async fn model_logos(state: tauri::State<'_, AppState>, models: Vec<LogoAskIn>) -> Result<std::collections::BTreeMap<String, ModelLogo>, String> {
    let (show, may_fetch) = state.settings.lock().map(|s| logo_gate(&s)).unwrap_or((false, false));
    if !show {
        return Ok(Default::default());
    }
    // The fetch uses a blocking web client, which must be made and dropped off the async threads
    // (dropping one there panics: "Cannot drop a runtime in a context where blocking is not
    // allowed", which is how this command failed in the first real-app test).
    let asks: Vec<LogoAskIn> = models.into_iter().take(256).collect();
    let gateway = state.gateway.lock().map(|r| r.status.running).unwrap_or(false);
    tauri::async_runtime::spawn_blocking(move || {
        // A model this computer has takes its organisation from its own link (owner, 9 Dec): known
        // from the model file check, or found now from the engine here (at most 32 a call).
        let local = local_models();
        let mut budget = LINKS_PER_CALL;
        let mut link_org = |engine: &str, model: &str| local_link(engine, model, &mut budget);
        let policy = current_policy();
        let mut own_link = |model: &str| policy.source_of(model).map(str::to_string).or_else(|| located_link(model).filter(|(_, guess)| !guess).map(|(l, _)| l));
        // The gateway's pick per name, read once, only when an ask needs it.
        let needs_pick = asks.iter().any(|a| matches!(a, LogoAskIn::Ask { source: None, origin: Some(o), .. } if o == "card" || o == "network"));
        let picks = if needs_pick && gateway { fetch_status(GATEWAY_STATUS_PORT, "/status/sources") } else { None };
        let picked = |name: &str| picked_source(picks.as_ref(), name);
        let plan = logo_plan(&asks, &mut OwnKnowledge { local: &local, link_org: &mut link_org, own_link: &mut own_link, picked: &picked });
        logos_for(plan, may_fetch)
    })
    .await
    .map_err(|e| e.to_string())
}

/// What the gateway's pick (`/status/sources`) says for `name`: its link, else its organisation;
/// nothing when the providers disagree (S6: the family logo).
fn picked_source(picks: Option<&serde_json::Value>, name: &str) -> Option<openhydra_agent::model_logos::Stated> {
    use openhydra_agent::model_logos::Stated;
    let p = picks?.get(name)?;
    if p.get("disagree").and_then(|d| d.as_bool()).unwrap_or(false) {
        return None;
    }
    if let Some(l) = p.get("link").and_then(|l| l.as_str()).and_then(openhydra_agent::source_link::parse) {
        return Some(Stated::Link(l));
    }
    p.get("org").and_then(|o| o.as_str()).map(|o| Stated::Org(o.to_string()))
}

/// Whether logos are shown at all, and whether one may be fetched: the "Model logos" setting, and
/// never in a private deployment.
fn logo_gate(s: &Settings) -> (bool, bool) {
    (s.model_logos, s.model_logos && s.public_network)
}

/// [`model_logos`]'s work, on a thread that may block: each planned choice's logo, from this
/// computer's folders, fetched from Hugging Face when `may_fetch`.
fn logos_for(plan: Vec<(String, openhydra_agent::model_logos::Choice)>, may_fetch: bool) -> std::collections::BTreeMap<String, ModelLogo> {
    let _one_at_a_time = LOGO_FETCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Hugging Face's two hosts only, https only, redirects only on the same host (review 1, M4).
    let get = |url: &str| openhydra_agent::model_logos::https_get(url);
    let blocked = openhydra_agent::model_logos::blocked(&logos_blocked_path());
    let mut hour = ELSEWHERE_LOOKUPS.lock().unwrap_or_else(|e| e.into_inner());
    logos_in(&logos_dir(), &blocked, plan, may_fetch, &mut hour, std::time::SystemTime::now(), &get)
}

/// [`logos_for`] in the logo folder `dir` (organisations named by other computers in its
/// `elsewhere` folder), with the hidden organisations `blocked`, the hour's lookups `hour`, fetching
/// through `get`.
fn logos_in(
    dir: &std::path::Path,
    blocked: &std::collections::BTreeSet<String>,
    plan: Vec<(String, openhydra_agent::model_logos::Choice)>,
    may_fetch: bool,
    hour: &mut VecDeque<std::time::SystemTime>,
    now: std::time::SystemTime,
    get: &openhydra_agent::model_logos::HttpsGet<'_>,
) -> std::collections::BTreeMap<String, ModelLogo> {
    use openhydra_agent::model_logos::{
        fetch, fetch_within, kept, popular_kept, Basis, Class, Kept, ELSEWHERE_DIR, ELSEWHERE_MAX_BYTES, ELSEWHERE_MAX_FILES, ELSEWHERE_PER_CALL, ELSEWHERE_PER_HOUR, POPULAR_FOLLOWERS,
    };
    let elsewhere = dir.join(ELSEWHERE_DIR);
    while hour.front().is_some_and(|t| now.duration_since(*t).unwrap_or_default() >= std::time::Duration::from_secs(3600)) {
        hour.pop_front();
    }
    let mut by_org: std::collections::BTreeMap<(String, bool), (Option<String>, bool)> = Default::default();
    let mut out = std::collections::BTreeMap::new();
    let (mut fetched, mut from_elsewhere) = (0usize, 0usize);
    for (key, choice) in plan.into_iter().take(256) {
        let lower = choice.org.to_ascii_lowercase();
        let (logo, none) = if blocked.contains(&lower) || choice.class == Class::Never {
            (None, true)
        } else {
            by_org
                .entry((lower, choice.class == Class::Elsewhere))
                .or_insert_with(|| {
                    // (logo, "no picture will come": a remembered none or not popular)
                    let as_pair = |k: Kept| match k {
                        Kept::Logo { data_url, .. } => (Some(data_url), false),
                        Kept::None => (None, true),
                        Kept::Unknown => (None, false),
                    };
                    let main = kept(dir, &choice.org, now);
                    if choice.class == Class::Own {
                        // An organisation's avatar only (`/api/organizations/…`): a personal account
                        // answers 404 there and is remembered as having none; a person's photo is never
                        // asked for.
                        let due = matches!(main, Kept::Unknown | Kept::Logo { stale: true, .. });
                        return as_pair(if due && may_fetch && fetched < 8 {
                            fetched += 1;
                            fetch(dir, &choice.org, get)
                        } else {
                            main
                        });
                    }
                    // Named only by another computer: a logo this computer already keeps is shown;
                    // else the popularity rule, its own smaller folder, and the budgets.
                    if let Kept::Logo { data_url, .. } = main {
                        return (Some(data_url), false);
                    }
                    let have = kept(&elsewhere, &choice.org, now);
                    if !matches!(have, Kept::Unknown | Kept::Logo { stale: true, .. }) {
                        return as_pair(have);
                    }
                    let popular = popular_kept(&elsewhere, &choice.org, now);
                    if popular == Some(false) {
                        return (None, true);
                    }
                    if !(may_fetch && fetched < 8 && from_elsewhere < ELSEWHERE_PER_CALL && hour.len() < ELSEWHERE_PER_HOUR) {
                        return as_pair(have); // over budget: later
                    }
                    fetched += 1;
                    from_elsewhere += 1;
                    hour.push_back(now);
                    // The overview both identifies an organisation and gives its follower count (one
                    // request), then the image (a second).
                    as_pair(fetch_within(&elsewhere, &choice.org, get, ELSEWHERE_MAX_FILES, ELSEWHERE_MAX_BYTES, POPULAR_FOLLOWERS))
                })
                .clone()
        };
        let basis = if none && choice.basis == Basis::Source { Basis::Initials } else { choice.basis };
        out.entry(key).or_insert(ModelLogo { company: choice.org.clone(), org: choice.org, logo, from_link: choice.from_link, basis, stated: choice.stated });
    }
    out
}

/// "Hide this logo" (link design T3): the organisation's logo is never fetched or shown again on
/// this computer (the page shows two letters), until `unhide_logo`.
#[tauri::command(async)]
fn hide_logo(org: String) -> Result<(), String> {
    openhydra_agent::model_logos::set_blocked(&logos_blocked_path(), org.trim(), true)
}

/// Show a hidden organisation's logo again.
#[tauri::command(async)]
fn unhide_logo(org: String) -> Result<(), String> {
    openhydra_agent::model_logos::set_blocked(&logos_blocked_path(), org.trim(), false)
}

/// The organisations whose logos are hidden: lowercase names, sorted.
#[tauri::command(async)]
fn hidden_logos() -> Vec<String> {
    hidden_logos_in(&logos_blocked_path())
}

fn hidden_logos_in(path: &std::path::Path) -> Vec<String> {
    openhydra_agent::model_logos::blocked(path).into_iter().collect()
}

/// The coding tools' logos, shipped inside the app (`logos/`, where the README says where each came
/// from): by the tool's kind, its name and its picture. Nothing is fetched for these, ever.
const TOOL_LOGOS: &[(&str, &str, &[u8])] = &[
    ("claude", "Claude Code", include_bytes!("../logos/claude.webp")),
    ("codex", "Codex", include_bytes!("../logos/codex.webp")),
    ("continue", "Continue", include_bytes!("../logos/continue.webp")),
    ("opencode", "OpenCode", include_bytes!("../logos/opencode.webp")),
    ("pi", "Pi", include_bytes!("../logos/pi.webp")),
    ("hermes", "Hermes", include_bytes!("../logos/hermes.webp")),
];

/// The engines' logos, shipped inside the app the same way (`logos/README.md`, 18 Dec 2026): by the
/// Engines screen's id. Asked for as the kind `engine:<id>`. Nothing is fetched for these, ever.
const ENGINE_LOGOS: &[(&str, &str, &[u8])] = &[
    ("ollama", "Ollama", include_bytes!("../logos/engine-ollama.webp")),
    ("lm-studio", "LM Studio", include_bytes!("../logos/engine-lm-studio.webp")),
    ("llama.cpp", "llama.cpp", include_bytes!("../logos/engine-llama-cpp.webp")),
    ("vllm", "vLLM", include_bytes!("../logos/engine-vllm.webp")),
    ("sglang", "SGLang", include_bytes!("../logos/engine-sglang.webp")),
    ("exo", "Exo", include_bytes!("../logos/engine-exo.webp")),
    ("comfyui", "ComfyUI", include_bytes!("../logos/engine-comfyui.webp")),
];

/// The logo of the coding tool `kind` (from [`TOOL_LOGOS`]), or of the engine `engine:<id>` (from
/// [`ENGINE_LOGOS`]), if it has one.
fn tool_logo(kind: &str) -> Option<ModelLogo> {
    let (_, name, bytes) = match kind.strip_prefix("engine:") {
        Some(id) => ENGINE_LOGOS.iter().find(|(k, _, _)| *k == id)?,
        None => TOOL_LOGOS.iter().find(|(k, _, _)| *k == kind)?,
    };
    Some(ModelLogo {
        company: name.to_string(),
        org: name.to_string(),
        logo: openhydra_agent::model_logos::data_url(bytes),
        from_link: false,
        basis: openhydra_agent::model_logos::Basis::Family,
        stated: false,
    })
}

/// The logo of each coding tool on the Connect screen, by the tool's kind, from the pictures that
/// ship with the app: shown whatever the "model logos" setting says and in a private deployment
/// too, since nothing is fetched. A kind with no logo is left out.
#[tauri::command]
fn tool_logos(kinds: Vec<String>) -> Result<std::collections::BTreeMap<String, ModelLogo>, String> {
    Ok(kinds.into_iter().take(32).filter_map(|k| tool_logo(&k).map(|l| (k, l))).collect())
}

// ── The Network view: where computers are, and what can be done about one ──

/// Where an address is: its country's two-letter code and its continent's, and, when the city
/// list is on this computer, its city, region and rough position.
#[derive(Serialize, Default)]
struct Place {
    country: String,
    continent: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    city: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    region: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lat: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lon: Option<f64>,
}

/// What the Network view shows of where computers are: the place of each address it asked about
/// (those a list places), the month of the bundled country list, and the state of the city list.
#[derive(Serialize)]
struct Places {
    places: std::collections::BTreeMap<String, Place>,
    data_month: String,
    city: CityListView,
}

/// The city list, as the Network view words it.
#[derive(Serialize, Clone, Default)]
struct CityListView {
    /// `ready` (in use), `fetching`, `waiting` (will be fetched), `off` (the setting, or a private
    /// deployment), or `failed` (the last fetch didn't work; tried again later).
    state: &'static str,
    /// The month of the list in use ("2026-12").
    month: Option<String>,
    /// Why the last fetch failed, in a sentence.
    problem: Option<String>,
}

/// The city list in use, and what its fetching is doing.
struct CityList {
    db: Option<Arc<geo::CityDb>>,
    fetching: bool,
    problem: Option<String>,
}
static CITY_LIST: Mutex<CityList> = Mutex::new(CityList { db: None, fetching: false, problem: None });

fn city_list_path() -> PathBuf {
    openhydra_dir().join("geo").join("dbip-city-lite.mmdb")
}

/// Whether the city list may be fetched and used: the setting is on and this isn't a private
/// deployment (which never fetches it).
fn city_list_wanted(settings: &Settings) -> bool {
    settings.city_locations && settings.public_network
}

fn city_list_view(wanted: bool) -> CityListView {
    let c = CITY_LIST.lock().unwrap_or_else(|e| e.into_inner());
    let month = c.db.as_ref().map(|d| d.month.clone());
    let state = if !wanted {
        "off"
    } else if c.fetching {
        "fetching"
    } else if c.db.is_some() {
        "ready"
    } else if c.problem.is_some() {
        "failed"
    } else {
        "waiting"
    };
    CityListView { state, month: month.filter(|_| wanted), problem: c.problem.clone().filter(|_| wanted) }
}

/// Look up, on this computer, where each of `ips` is (see `geo.rs`): to the city when the city list
/// is here and switched on, otherwise to the country from the bundled table. At most 1,024
/// addresses a call; one that isn't an address, or that no list can place, is left out.
// Off the main thread (live test 7 Dec, finding A): it can wait on files, a lock or a program.
#[tauri::command(async)]
fn ip_places(state: tauri::State<'_, AppState>, ips: Vec<String>) -> Places {
    let wanted = state.settings.lock().map(|s| city_list_wanted(&s)).unwrap_or(false);
    let city = if wanted { CITY_LIST.lock().unwrap_or_else(|e| e.into_inner()).db.clone() } else { None };
    Places { places: places_of(city.as_deref(), ips), data_month: geo::data_month(), city: city_list_view(wanted) }
}

fn places_of(city: Option<&geo::CityDb>, ips: Vec<String>) -> std::collections::BTreeMap<String, Place> {
    let mut places = std::collections::BTreeMap::new();
    for ip in ips.into_iter().take(1024) {
        let Ok(addr) = ip.trim().parse::<std::net::IpAddr>() else { continue };
        if let Some(p) = city.and_then(|db| db.place_of(addr)) {
            places.insert(ip, Place { country: p.country, continent: p.continent, city: p.city, region: p.region, lat: p.lat, lon: p.lon });
        } else if let Some(country) = geo::country_of(addr) {
            let continent = geo::continent_of(&country).map(str::to_string);
            places.insert(ip, Place { country, continent, ..Default::default() });
        }
    }
    places
}

/// Where DB-IP publishes the month's free city list ("2026-12" → its address).
fn city_list_url(month: &str) -> String {
    format!("https://download.db-ip.com/free/dbip-city-lite-{month}.mmdb.gz")
}

/// "2026-12" for a unix time, and the month before it ("2026-11").
fn month_and_previous(unix_secs: u64) -> (String, String) {
    let this = geo::month_of(unix_secs);
    let (y, m): (i32, u32) = (this[..4].parse().unwrap_or(1970), this[5..].parse().unwrap_or(1));
    let prev = if m == 1 { format!("{:04}-12", y - 1) } else { format!("{y:04}-{:02}", m - 1) };
    (this, prev)
}

/// The largest download and the largest unpacked list accepted (today: 59 MB and 125 MB).
const CITY_LIST_MAX_GZ: u64 = 300 * 1024 * 1024;
const CITY_LIST_MAX_BYTES: u64 = 900 * 1024 * 1024;

/// Fetch `url` (a gzipped city list), unpack it, check it is a city list that answers, and put it
/// at `dest` in one step (a rename), so a reader never sees half a file. Returns the opened list.
fn fetch_city_list(url: &str, dest: &std::path::Path) -> Result<geo::CityDb, String> {
    use std::io::{Read, Write};
    let dir = dest.parent().ok_or("no folder")?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let client = openhydra_agent::hf_tokenizer::download_client()?;
    let resp = client.get(url).timeout(std::time::Duration::from_secs(45 * 60)).send().map_err(|e| format!("db-ip.com couldn't be reached ({e})"))?;
    if !resp.status().is_success() {
        return Err(format!("db-ip.com answered {} for {url}", resp.status().as_u16()));
    }
    let tmp = dest.with_extension("mmdb.part");
    let unpack = || -> Result<(), String> {
        let mut gz = flate2::read::GzDecoder::new(resp.take(CITY_LIST_MAX_GZ));
        let mut out = std::fs::File::create(&tmp).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; 256 * 1024];
        let mut total = 0u64;
        loop {
            let n = gz.read(&mut buf).map_err(|e| format!("the download was cut short or isn't a gzip file ({e})"))?;
            if n == 0 {
                break;
            }
            total += n as u64;
            if total > CITY_LIST_MAX_BYTES {
                return Err("the list is far larger than expected".into());
            }
            out.write_all(&buf[..n]).map_err(|e| format!("couldn't write the list ({e})"))?;
        }
        out.sync_all().map_err(|e| e.to_string())
    };
    let checked = unpack().and_then(|()| geo::CityDb::open(&tmp).map(|_| ()));
    if let Err(e) = checked {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, dest).map_err(|e| format!("couldn't put the list in place ({e})"))?;
    geo::CityDb::open(dest)
}

/// Whether the list in use (its month, if any) should be replaced now: there is none, or a newer
/// month has begun. `now_month` is this month.
fn city_list_due(have_month: Option<&str>, now_month: &str) -> bool {
    have_month.is_none_or(|have| have < now_month)
}

/// Keep the city list on this computer: opened at start if it is there; fetched from db-ip.com soon
/// after install and whenever a new month's list is out, while the setting allows. A failed fetch
/// is tried again in six hours; a list already here keeps being used meanwhile.
fn spawn_city_list_keeper(app: tauri::AppHandle) {
    std::thread::spawn(move || {
        let path = city_list_path();
        if let Ok(db) = geo::CityDb::open(&path) {
            CITY_LIST.lock().unwrap_or_else(|e| e.into_inner()).db = Some(Arc::new(db));
        }
        // Not in the first moments of a launch: the app's own start comes first.
        std::thread::sleep(std::time::Duration::from_secs(20));
        let mut retry_at = std::time::Instant::now();
        loop {
            let wanted = app.state::<AppState>().settings.lock().map(|s| city_list_wanted(&s)).unwrap_or(false);
            let have = CITY_LIST.lock().unwrap_or_else(|e| e.into_inner()).db.as_ref().map(|d| d.month.clone());
            let (this, prev) = month_and_previous(unix_ms() / 1000);
            if wanted && city_list_due(have.as_deref(), &this) && std::time::Instant::now() >= retry_at {
                CITY_LIST.lock().unwrap_or_else(|e| e.into_inner()).fetching = true;
                // This month's list; early in a month it may not be out yet, so then last month's
                // (only when there is none at all: an older one in use is as good).
                let mut got = fetch_city_list(&city_list_url(&this), &path);
                if got.is_err() && have.is_none() {
                    got = fetch_city_list(&city_list_url(&prev), &path);
                }
                let mut c = CITY_LIST.lock().unwrap_or_else(|e| e.into_inner());
                c.fetching = false;
                match got {
                    Ok(db) => {
                        eprintln!("openhydra: city list of {} is in place", db.month);
                        c.db = Some(Arc::new(db));
                        c.problem = None;
                        // The month's file is here (or last month's): look again tomorrow.
                        retry_at = std::time::Instant::now() + std::time::Duration::from_secs(24 * 3600);
                    }
                    Err(e) => {
                        eprintln!("openhydra: the city list wasn't fetched: {e}");
                        c.problem = Some(e);
                        retry_at = std::time::Instant::now() + std::time::Duration::from_secs(6 * 3600);
                    }
                }
            }
            std::thread::sleep(std::time::Duration::from_secs(60));
        }
    });
}

/// The computers the user blocked: one peer id a line, read by both agents at start
/// (`--block-peers-file`) and changed in the running ones over their status API.
fn blocked_peers_path() -> PathBuf {
    openhydra_dir().join("blocked-peers.txt")
}

fn read_blocked_at(path: &std::path::Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(|l| l.split('#').next().unwrap_or("").trim().to_string())
        .filter(|l| openhydra_agent::is_peer_id(l))
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Write the blocklist: only peer ids ever go in (a line that isn't one would stop the agents).
fn write_blocked_at(path: &std::path::Path, peers: &[String]) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let mut text = String::from("# Computers blocked on OpenHydra's Network screen: one peer id a line.\n");
    for p in peers.iter().filter(|p| openhydra_agent::is_peer_id(p)) {
        text.push_str(p);
        text.push('\n');
    }
    write_atomic(path, &text)
}

static BLOCKLIST_WRITE_LOCK: Mutex<()> = Mutex::new(());

/// The status ports of the agents running now (each has its own connections and its own blocklist).
fn running_status_ports(state: &AppState) -> Vec<u16> {
    let mut ports = Vec::new();
    if state.provider.lock().map(|r| r.status.running).unwrap_or(false) {
        ports.push(PROVIDER_STATUS_PORT);
    }
    if state.gateway.lock().map(|r| r.status.running).unwrap_or(false) {
        ports.push(GATEWAY_STATUS_PORT);
    }
    ports
}

/// This app's own nodes and the servers it is set up with: never blocked or disconnected by hand
/// (blocking a bootstrap server would take this computer off the network).
fn peer_is_own_or_infrastructure(state: &AppState, peer: &str) -> bool {
    let own = [state.provider.lock().ok().and_then(|r| r.status.peer_id.clone()), state.gateway.lock().ok().and_then(|r| r.status.peer_id.clone())];
    if own.iter().flatten().any(|p| p == peer) {
        return true;
    }
    let settings = state.settings.lock().map(|s| s.clone()).unwrap_or_default();
    effective_bootstraps(&settings).iter().any(|addr| addr.rsplit("/p2p/").next().is_some_and(|id| id == peer) && addr.contains("/p2p/"))
}

fn checked_peer(state: &AppState, peer: &str) -> Result<String, String> {
    let peer = peer.trim().to_string();
    if !openhydra_agent::is_peer_id(&peer) {
        return Err("That isn't a peer id.".into());
    }
    if peer_is_own_or_infrastructure(state, &peer) {
        return Err("That is this device, or one of the servers it uses to reach the network.".into());
    }
    Ok(peer)
}

/// Tell each running agent of a change to the blocklist. The file is what lasts: an agent that
/// can't be told now (it is starting, or stopping) reads the file when it next starts.
fn tell_running_agents(state: &AppState, action: &str) {
    for port in running_status_ports(state) {
        if let Err(e) = post_control_within(port, action, std::time::Duration::from_secs(5)) {
            eprintln!("openhydra: couldn't tell the agent on port {port} ({action}): {e}; it reads the blocklist at its next start");
        }
    }
}

/// The blocked computers, as peer ids.
#[tauri::command(async)]
fn blocked_peers() -> Vec<String> {
    read_blocked_at(&blocked_peers_path())
}

/// Block a computer: it can no longer connect to this one, this one no longer connects to it or
/// asks it for answers, and its open connections are closed. Kept across restarts. Returns the list.
#[tauri::command(async)]
fn block_peer(state: tauri::State<'_, AppState>, peer: String) -> Result<Vec<String>, String> {
    let peer = checked_peer(&state, &peer)?;
    let list = {
        let _one_at_a_time = BLOCKLIST_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path = blocked_peers_path();
        let mut list = read_blocked_at(&path);
        if !list.contains(&peer) {
            list.push(peer.clone());
            list.sort();
            write_blocked_at(&path, &list)?;
        }
        list
    };
    tell_running_agents(&state, &format!("block?peer={peer}"));
    Ok(list)
}

/// Stop blocking a computer. Returns the list.
#[tauri::command(async)]
fn unblock_peer(state: tauri::State<'_, AppState>, peer: String) -> Result<Vec<String>, String> {
    let peer = peer.trim().to_string();
    if !openhydra_agent::is_peer_id(&peer) {
        return Err("That isn't a peer id.".into());
    }
    let list = {
        let _one_at_a_time = BLOCKLIST_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path = blocked_peers_path();
        let mut list = read_blocked_at(&path);
        if list.contains(&peer) {
            list.retain(|p| p != &peer);
            write_blocked_at(&path, &list)?;
        }
        list
    };
    tell_running_agents(&state, &format!("unblock?peer={peer}"));
    Ok(list)
}

/// Close this computer's connections with a peer now. Either side may connect again; true when
/// there was a connection to close.
#[tauri::command(async)]
fn disconnect_peer(state: tauri::State<'_, AppState>, peer: String) -> Result<bool, String> {
    let peer = checked_peer(&state, &peer)?;
    let ports = running_status_ports(&state);
    if ports.is_empty() {
        return Err("This device isn't on the network.".into());
    }
    let mut closed = false;
    for port in ports {
        let answer = post_control(port, &format!("disconnect?peer={peer}"))?;
        closed |= answer.get("changed").and_then(serde_json::Value::as_bool).unwrap_or(false);
    }
    Ok(closed)
}

/// The private groups this computer shares with a peer, from its own records.
#[tauri::command(async)]
fn groups_with_peer(peer: String) -> Result<Vec<openhydra_agent::swarms::GroupInCommon>, String> {
    // The agent's words as the app says them ("group", no command-line hints).
    let run = || -> Result<Vec<openhydra_agent::swarms::GroupInCommon>, String> {
        if !openhydra_agent::is_peer_id(peer.trim()) {
            return Err("That isn't a peer id.".into());
        }
        openhydra_agent::swarms::groups_with_peer(&swarms_dir(), peer.trim())
    };
    run().map_err(crate::app_text::err_for_app)
}

/// The connection check's internet test.
#[derive(Serialize)]
struct InternetCheck {
    /// False in a private deployment: the test isn't run there.
    tested: bool,
    ok: bool,
    /// What was tried, and what happened, in a sentence.
    detail: String,
    /// How long the connection took, when it was made.
    ms: Option<u64>,
}

/// Can this computer open a connection out to the internet? One TCP connection to OpenHydra's own
/// site (the host the public network's app already uses), nothing sent over it. Tells "your
/// internet is down" from "the network's servers can't be reached". Not run in a private deployment.
#[tauri::command(async)]
fn internet_check(state: tauri::State<'_, AppState>) -> InternetCheck {
    use std::net::ToSocketAddrs;
    const HOST: &str = "openhydra.co";
    if !state.settings.lock().map(|s| s.public_network).unwrap_or(true) {
        return InternetCheck { tested: false, ok: false, detail: "The internet isn't tested in a private deployment.".into(), ms: None };
    }
    let addrs: Vec<std::net::SocketAddr> = match (HOST, 443).to_socket_addrs() {
        Ok(a) => a.take(3).collect(),
        Err(e) => return InternetCheck { tested: true, ok: false, detail: format!("The name {HOST} couldn't be looked up ({e}): the internet, or its name service, isn't reachable."), ms: None },
    };
    let mut last = String::from("no address");
    for addr in addrs {
        let started = std::time::Instant::now();
        match std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_secs(4)) {
            Ok(_) => {
                let ms = started.elapsed().as_millis() as u64;
                return InternetCheck { tested: true, ok: true, detail: format!("Connected to {HOST} in {ms} ms."), ms: Some(ms) };
            }
            Err(e) => last = e.to_string(),
        }
    }
    InternetCheck { tested: true, ok: false, detail: format!("{HOST} was found but couldn't be connected to ({last})."), ms: None }
}

// ── The sharing schedule (sharing scheduler, stages 2 and 3) ──
// `~/.openhydra/schedule.json`: a week of hours in a named time zone, and the rules that cap it.
// The app writes it and passes it to its provider (`--schedule-file`), which enforces it, re-reading
// it when it changes: an edit applies within a second, with no restart, and keeps being enforced
// with the window closed.

fn schedule_path() -> PathBuf {
    openhydra_dir().join("schedule.json")
}

/// The schedule a missing file starts as: the week not in force and painted "always on", in this
/// computer's time zone. A new sharer gets the two rules ticked ("not on battery", and "not while
/// I'm using this computer" where this computer can tell); someone who already shares keeps sharing
/// as before the update, with the rules there to tick.
fn starting_schedule(already_sharing: bool) -> openhydra_agent::schedule::ScheduleFile {
    let zone = openhydra_agent::schedule::system_time_zone().unwrap_or_else(|| "UTC".to_string());
    let mut file = openhydra_agent::schedule::ScheduleFile::starting(&zone, openhydra_agent::power::can_read_input());
    if already_sharing {
        file.rules.not_on_battery = false;
        file.rules.not_while_in_use = false;
    }
    file
}

/// Make sure the provider can start on the schedule file: a missing one is written from
/// [`starting_schedule`]; one that can't be used (edited by hand, cut short) is set aside as
/// `schedule.json.bad` and replaced the same way, and `reset_flag` is raised so the app says so.
/// Returns the path.
fn ensure_valid_schedule_at(path: &std::path::Path, already_sharing: bool, reset_flag: &std::sync::atomic::AtomicBool) -> PathBuf {
    let write_start = || {
        let file = starting_schedule(already_sharing);
        if let Ok(json) = serde_json::to_string_pretty(&file) {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let _ = write_atomic(path, &json);
        }
    };
    if !path.exists() {
        write_start();
    } else if let Err(e) = openhydra_agent::schedule::Schedule::load(path) {
        eprintln!("openhydra: {e}; set aside as schedule.json.bad, starting from the default schedule");
        let _ = std::fs::rename(path, path.with_extension("json.bad"));
        write_start();
        reset_flag.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    path.to_path_buf()
}

/// What the Scheduler tab reads: the file, this computer's own time zone (to offer when it differs
/// from the schedule's), and which of the rules this computer can tell apart.
#[derive(Serialize)]
struct ScheduleView {
    schedule: openhydra_agent::schedule::ScheduleFile,
    /// This computer's time zone, by IANA name, when the system says.
    system_timezone: Option<String>,
    /// Whether this computer can tell: that it is on battery, in use, hot, in a call.
    can_tell: RuleSupport,
}

#[derive(Serialize)]
struct RuleSupport {
    battery: bool,
    in_use: bool,
    hot: bool,
    in_call: bool,
}

#[tauri::command(async)]
fn read_schedule(state: tauri::State<'_, AppState>) -> Result<ScheduleView, String> {
    use openhydra_agent::schedule::Probe;
    let already = state.settings.lock().map(|s| s.sharing_confirmed).unwrap_or(false);
    let path = ensure_valid_schedule_at(&schedule_path(), already, &state.schedule_reset);
    let schedule = openhydra_agent::schedule::Schedule::load(&path)?.file;
    let sys = openhydra_agent::power::System;
    Ok(ScheduleView {
        schedule,
        system_timezone: openhydra_agent::schedule::system_time_zone(),
        // A desktop with no battery can't be "on battery": the rule is then simply never met.
        can_tell: RuleSupport { battery: true, in_use: sys.idle_secs().is_some(), hot: sys.hot().is_some(), in_call: sys.in_call().is_some() },
    })
}

/// Save the schedule (the Scheduler tab, as it is edited). It is checked first, so the file a
/// running provider re-reads is always one it can use; the provider takes it up within a second.
#[tauri::command(async)]
fn save_schedule(schedule: openhydra_agent::schedule::ScheduleFile) -> Result<(), String> {
    let _one_at_a_time = SCHEDULE_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let checked = openhydra_agent::schedule::Schedule::from_file(schedule)?;
    let json = serde_json::to_string_pretty(&checked.file).map_err(|e| e.to_string())?;
    let path = schedule_path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    write_atomic(&path, &json)
}

/// Two saves at once write the same temporary file.
static SCHEDULE_WRITE_LOCK: Mutex<()> = Mutex::new(());

// ── Prices (x402 quotes; nothing is charged in this version) ──
// `~/.openhydra/prices.json`: what this computer asks for each model it shares, in USDC for a
// million tokens. (Its old `pay_to`, an address on Base, is ignored and dropped at the next save:
// payment goes to Wallet › Payment channels' "Pay out to".) The app writes it and passes it to
// its provider (`--prices-file`), which answers price questions from it (an x402 v2 quote) and
// re-reads it when it changes. Stating a price charges nobody: settlement isn't built yet, and the
// app says so wherever a price shows.

fn prices_path() -> PathBuf {
    openhydra_dir().join("prices.json")
}

/// The prices file's path, with a file the provider couldn't start on set aside as
/// `prices.json.bad` (it then starts with no prices).
fn usable_prices_at(path: &std::path::Path) -> PathBuf {
    if path.exists() {
        if let Err(e) = openhydra_agent::prices::PriceBook::load(path) {
            eprintln!("openhydra: {e}; set aside as prices.json.bad, starting with no prices");
            let _ = std::fs::rename(path, path.with_extension("json.bad"));
        }
    }
    path.to_path_buf()
}

fn read_prices_at(path: &std::path::Path) -> openhydra_agent::prices::PriceFile {
    let empty = || openhydra_agent::prices::PriceFile { version: openhydra_agent::prices::FILE_VERSION, ..Default::default() };
    let Ok(text) = std::fs::read_to_string(usable_prices_at(path)) else { return empty() };
    serde_json::from_str(&text).unwrap_or_else(|_| empty())
}

/// Check `prices` and write it to `path`, tidied: free models are left out and each price is
/// written the one way ("0.1" and "0.100" both become "0.10").
fn save_prices_at(path: &std::path::Path, mut prices: openhydra_agent::prices::PriceFile) -> Result<openhydra_agent::prices::PriceFile, String> {
    use openhydra_agent::prices::{format_usdc, parse_usdc, PriceBook, FILE_VERSION};
    prices.version = FILE_VERSION;
    PriceBook::from_file(&prices)?;
    prices.models.retain(|_, p| parse_usdc(&p.in_per_mtok).unwrap_or(0) > 0 || parse_usdc(&p.out_per_mtok).unwrap_or(0) > 0);
    for p in prices.models.values_mut() {
        p.in_per_mtok = format_usdc(parse_usdc(&p.in_per_mtok)?);
        p.out_per_mtok = format_usdc(parse_usdc(&p.out_per_mtok)?);
    }
    let json = serde_json::to_string_pretty(&prices).map_err(|e| e.to_string())?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    write_atomic(path, &json)?;
    Ok(prices)
}

/// What this computer asks for its models (Share → Models).
#[tauri::command(async)]
fn read_prices() -> openhydra_agent::prices::PriceFile {
    let _one_at_a_time = PRICES_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    read_prices_at(&prices_path())
}

/// Save what this computer asks. A running provider takes it up at the next price question.
#[tauri::command(async)]
fn save_prices(prices: openhydra_agent::prices::PriceFile) -> Result<openhydra_agent::prices::PriceFile, String> {
    let _one_at_a_time = PRICES_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    save_prices_at(&prices_path(), prices)
}

/// Two saves at once write the same temporary file.
static PRICES_WRITE_LOCK: Mutex<()> = Mutex::new(());

/// What the computers this app knows of ask for each model: the gateway's `/v1/openhydra/prices`
/// (each provider's own statement, cheapest first). `None` while the gateway isn't running.
#[tauri::command]
async fn model_prices(state: tauri::State<'_, AppState>) -> Result<Option<serde_json::Value>, String> {
    let port = state.settings.lock().map_err(|e| e.to_string())?.gateway_port;
    if !state.gateway.lock().map(|r| r.status.running).unwrap_or(false) {
        return Ok(None);
    }
    tauri::async_runtime::spawn_blocking(move || {
        use openhydra_agent::HttpClient;
        let body = gateway_client()?.get(&format!("http://127.0.0.1:{port}/v1/openhydra/prices")).map_err(|e| format!("gateway: {e}"))?;
        serde_json::from_str::<serde_json::Value>(&body).map(Some).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

// ── Payment channels (x402 batch-settlement on Solana) ──
// A buyer deposits once into a channel with a provider, then pays after each answer by a voucher in
// the answer's co-signed receipt; the provider claims on chain. The app's gateway pays, its provider
// is paid; both read the settings below, and keep what they counted in ~/.openhydra.

/// The payment-channel settings.
#[tauri::command]
fn channel_settings(state: tauri::State<'_, AppState>) -> Result<ChannelSettings, String> {
    Ok(state.settings.lock().map_err(|e| e.to_string())?.channels.clone())
}

/// Save the payment-channel settings, checked first. Switching on payments in real money (mainnet)
/// is confirmed. The roles take them up when restarted (the app restarts them).
#[tauri::command(async)]
fn save_channel_settings(app: tauri::AppHandle, state: tauri::State<'_, AppState>, channels: ChannelSettings) -> Result<ChannelSettings, String> {
    let mut channels = channels;
    channels.rpc = channels.rpc.trim().to_string();
    channels.wallet = channels.wallet.trim().to_string();
    channels.pay_to = channels.pay_to.trim().to_string();
    validate_channel_settings(&channels)?;
    let prev = state.settings.lock().map_err(|e| e.to_string())?.channels.clone();
    let real_money = channels.enabled && channels.network == "mainnet" && !(prev.enabled && prev.network == "mainnet" && prev.wallet == channels.wallet);
    if real_money {
        let address = openhydra_agent::paychan::wallet::Wallet::load(std::path::Path::new(&channels.wallet)).map(|w| w.address().to_string()).unwrap_or_default();
        if !native_confirm(
            &app,
            "Pay and be paid in real USDC?",
            &format!("Payment channels on Solana mainnet move real money from and to the wallet {address}.\n\nOnly continue if you made this change."),
            "Switch on",
        ) {
            return Err(CANCELLED.into());
        }
    }
    let mut cur = state.settings.lock().map_err(|e| e.to_string())?;
    let mut next = cur.clone();
    next.channels = channels.clone();
    store_settings(&next)?;
    *cur = next;
    Ok(channels)
}

/// The channel wallet: its address and what it holds (lamports of SOL, and the network's USDC in
/// micro-USDC), read from the chain. `None` when payment channels are off.
#[tauri::command]
async fn channel_wallet(state: tauri::State<'_, AppState>) -> Result<Option<serde_json::Value>, String> {
    let c = state.settings.lock().map_err(|e| e.to_string())?.channels.clone();
    if !c.enabled || c.wallet.is_empty() {
        return Ok(None);
    }
    tauri::async_runtime::spawn_blocking(move || {
        use openhydra_agent::paychan::{rpc::Rpc, svm, wallet::Wallet};
        let wallet = Wallet::load(std::path::Path::new(&c.wallet))?;
        let me = wallet.address();
        let rpc = Rpc::new(c.rpc.clone(), openhydra_agent::ReqwestClient::new().map_err(|e| e.to_string())?);
        let usdc = svm::Address::parse(if c.network == "mainnet" { svm::USDC_MAINNET } else { svm::USDC_DEVNET }).expect("a constant address");
        let token = svm::Address::parse(svm::TOKEN_PROGRAM).expect("a constant address");
        let sol = rpc.balance(&me);
        let tokens = rpc.token_account(&svm::associated_token_account(&me, &usdc, &token)).map(|t| t.map_or(0, |t| t.2));
        // The rent an open locks (paid by the provider; it comes back when the channel closes), as
        // this network charges it now, or today's figure when it can't be asked (U5).
        let rent = rpc.open_rent();
        Ok(Some(serde_json::json!({
            "address": me.to_string(),
            "network": c.network,
            "lamports": sol.as_ref().ok(),
            "usdc_micros": tokens.as_ref().ok(),
            "open_rent_lamports": rent.as_ref().copied().unwrap_or(svm::OPEN_RENT_FALLBACK_LAMPORTS),
            "open_rent_live": rent.is_ok(),
            "error": sol.err().or(tokens.err()),
        })))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// The gateway's port, and the call to make there (`None`: read the channels; else path and body).
type GatewayCall = (u16, Option<(String, serde_json::Value)>);

/// Ask this computer's gateway about payment channels (`None` while it isn't running).
fn gateway_channels_call(state: &AppState, post: Option<(&str, serde_json::Value)>) -> Result<Option<GatewayCall>, String> {
    let port = state.settings.lock().map_err(|e| e.to_string())?.gateway_port;
    if !state.gateway.lock().map(|r| r.status.running).unwrap_or(false) {
        return Ok(None);
    }
    Ok(Some((port, post.map(|(p, b)| (p.to_string(), b)))))
}

fn gateway_json(port: u16, call: Option<(String, serde_json::Value)>) -> Result<serde_json::Value, String> {
    use openhydra_agent::HttpClient;
    let client = gateway_client()?;
    // The gateway answers a refusal with {"error": ...} (whatever its status): pass its words on.
    let text = match call {
        None => client.get(&format!("http://127.0.0.1:{port}/v1/openhydra/channels")).map_err(|e| e.to_string())?,
        Some((path, body)) => client.post_json_any_status(&format!("http://127.0.0.1:{port}{path}"), &body.to_string()).map_err(|e| e.to_string())?.1,
    };
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    match v.get("error").and_then(|e| e.as_str()) {
        Some(e) => Err(e.to_string()),
        None => Ok(v),
    }
}

/// This computer's channels as a buyer (through its gateway): deposit, spent, remaining, at risk;
/// with `claimed`, also what each provider has claimed on chain so far (for the close question).
#[tauri::command]
async fn payment_channels(state: tauri::State<'_, AppState>, claimed: Option<bool>) -> Result<Option<serde_json::Value>, String> {
    let Some((port, _)) = gateway_channels_call(&state, None)? else { return Ok(None) };
    let claimed = claimed.unwrap_or(false);
    tauri::async_runtime::spawn_blocking(move || if claimed { gateway_channels_claimed(port) } else { gateway_json(port, None) }.map(Some)).await.map_err(|e| e.to_string())?
}

/// The gateway's channel list with what each provider has claimed (`?claimed=1`: a chain read each).
fn gateway_channels_claimed(port: u16) -> Result<serde_json::Value, String> {
    use openhydra_agent::HttpClient;
    let text = gateway_client()?.get(&format!("http://127.0.0.1:{port}/v1/openhydra/channels?claimed=1")).map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    match v.get("error").and_then(|e| e.as_str()) {
        Some(e) => Err(e.to_string()),
        None => Ok(v),
    }
}

/// Open a channel with `provider` holding `amount` USDC from the wallet, or top up the one there
/// is. Confirmed first: it moves money.
#[tauri::command]
async fn open_payment_channel(app: tauri::AppHandle, state: tauri::State<'_, AppState>, provider: String, amount: String) -> Result<serde_json::Value, String> {
    let micros = openhydra_agent::prices::parse_usdc(&amount)?;
    let network = state.settings.lock().map_err(|e| e.to_string())?.channels.network.clone();
    let words = format!(
        "Move {} USDC{} from your wallet into a payment channel with the provider {}?\n\nIt is spent only on that provider's answers, and what is left comes back when the channel closes.",
        openhydra_agent::prices::format_usdc(micros),
        if network == "mainnet" { "" } else { " (devnet, no real money)" },
        dialog_text(&provider, 60)
    );
    if !native_confirm(&app, "Deposit into a payment channel?", &words, "Deposit") {
        return Err(CANCELLED.into());
    }
    let Some((port, call)) = gateway_channels_call(&state, Some(("/v1/openhydra/channels", serde_json::json!({ "provider": provider, "amount": amount }))))? else {
        return Err("the local API isn't running".into());
    };
    tauri::async_runtime::spawn_blocking(move || gateway_json(port, call)).await.map_err(|e| e.to_string())?
}

/// Ask `provider` to close the channel now and return what is left to the wallet.
#[tauri::command]
async fn close_payment_channel(state: tauri::State<'_, AppState>, provider: String) -> Result<serde_json::Value, String> {
    let Some((port, call)) = gateway_channels_call(&state, Some(("/v1/openhydra/channels/close", serde_json::json!({ "provider": provider }))))? else {
        return Err("the local API isn't running".into());
    };
    tauri::async_runtime::spawn_blocking(move || gateway_json(port, call)).await.map_err(|e| e.to_string())?
}

/// The channels paying this computer's provider: what it has counted on each (from its saved
/// state) and, from the chain, what is deposited, what is claimed and the channel's state.
#[tauri::command]
async fn seller_channels(state: tauri::State<'_, AppState>) -> Result<Vec<serde_json::Value>, String> {
    let c = state.settings.lock().map_err(|e| e.to_string())?.channels.clone();
    tauri::async_runtime::spawn_blocking(move || {
        use openhydra_agent::paychan::{rpc::Rpc, seller::read_saved, svm::Address};
        let saved = read_saved(&channel_state_path(true))?;
        let rpc = (c.enabled && !saved.is_empty()).then(|| openhydra_agent::ReqwestClient::new().ok().map(|h| Rpc::new(c.rpc.clone(), h))).flatten();
        Ok(saved
            .into_iter()
            .map(|s| {
                let on_chain = rpc.as_ref().and_then(|r| r.channel(&Address::parse(&s.channel).ok()?).ok()).flatten();
                serde_json::json!({
                    "channel": s.channel,
                    "payer": s.payer,
                    "buyer": s.voucher_signer,
                    "charged": s.charged,
                    "deposit": on_chain.map(|a| a.deposit),
                    "claimed": on_chain.map(|a| a.settled),
                    "status": on_chain.map(|a| format!("{:?}", a.status).to_lowercase()),
                })
            })
            .collect())
    })
    .await
    .map_err(|e| e.to_string())?
}

// ── Keep awake (sharing scheduler, stage 1) ──
// While this computer shares and is plugged in, it is kept from going to sleep by itself, so the
// people it is answering aren't cut off; never on battery. Also while it owns a private group and
// its node runs: members can only join or renew while the owner's node is up. macOS for now
// (`caffeinate -s`, which only holds on mains power, tied to this app's life with `-w`).

/// What the app says about keeping this computer awake.
#[derive(Serialize, Clone, Copy, Default)]
struct KeepAwakeView {
    /// This build can do it on this system.
    supported: bool,
    /// It is being kept awake now.
    active: bool,
    /// On battery (so it isn't kept awake, whatever the setting); None when that can't be told.
    on_battery: Option<bool>,
}

static KEEP_AWAKE: Mutex<KeepAwakeView> = Mutex::new(KeepAwakeView { supported: cfg!(target_os = "macos"), active: false, on_battery: None });

fn keep_awake_view() -> KeepAwakeView {
    *KEEP_AWAKE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether `pmset -g ps` says this Mac draws from the mains: its first line is "Now drawing from
/// 'AC Power'" (or 'Battery Power', 'UPS Power'). None when it says neither.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn pmset_on_mains(pmset_ps: &str) -> Option<bool> {
    let first = pmset_ps.lines().next()?;
    if first.contains("'AC Power'") {
        Some(true)
    } else if first.contains("'Battery Power'") || first.contains("'UPS Power'") {
        Some(false)
    } else {
        None
    }
}

/// Should this computer be kept awake now, given the setting, what runs, and its power? On battery,
/// never; with the power unknown, not either (the safe side for a laptop in a bag).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn keep_awake_wanted(setting: bool, sharing_open: bool, owns_group_and_runs: bool, on_mains: Option<bool>) -> bool {
    setting && on_mains == Some(true) && (sharing_open || owns_group_and_runs)
}

/// Sharing is switched on and the user hasn't paused it: taking requests, or due to when a rule
/// lets go or the timetable's next hour opens. Held "while in use" or in an Off hour still counts:
/// a computer that fell asleep then would never resume, which is the point of a night schedule.
/// (On battery it isn't kept awake whatever this says.)
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn sharing_open(state: &AppState) -> bool {
    let (running, stopping) = state.provider.lock().map(|r| (r.status.running, r.status.stopping)).unwrap_or((false, false));
    if !running || stopping {
        return false;
    }
    // A provider that can't be asked (still starting) counts as open.
    let gate = provider_gate().and_then(|g| g.get("state").and_then(|s| s.as_str()).map(str::to_string));
    !matches!(gate.as_deref(), Some("paused" | "stopping"))
}

#[cfg(target_os = "macos")]
fn spawn_keep_awake(app: tauri::AppHandle) {
    std::thread::spawn(move || {
        let mut holder: Option<Child> = None;
        loop {
            let state = app.state::<AppState>();
            let setting = state.settings.lock().map(|s| s.keep_awake).unwrap_or(false);
            let on_mains = crate::proc::command("/usr/bin/pmset")
                .args(["-g", "ps"])
                .output()
                .ok()
                .and_then(|o| pmset_on_mains(&String::from_utf8_lossy(&o.stdout)));
            let any_role = state.provider.lock().map(|r| r.status.running).unwrap_or(false) || state.gateway.lock().map(|r| r.status.running).unwrap_or(false);
            let owns = any_role
                && openhydra_agent::swarms::list_swarms(&swarms_dir())
                    .map(|v| v.iter().any(|s| matches!(s.role, openhydra_agent::SwarmRole::Owner)))
                    .unwrap_or(false);
            let wanted = keep_awake_wanted(setting, setting && sharing_open(&state), owns, on_mains);
            // A holder that died by itself is noticed and started again.
            if let Some(child) = &mut holder {
                if !matches!(child.try_wait(), Ok(None)) {
                    holder = None;
                }
            }
            match (wanted, holder.is_some()) {
                (true, false) => {
                    // `-s`: no system sleep while on mains power; `-w`: it goes when this app does.
                    holder = crate::proc::command("/usr/bin/caffeinate")
                        .args(["-s", "-w", &std::process::id().to_string()])
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .spawn()
                        .ok();
                }
                (false, true) => {
                    if let Some(mut child) = holder.take() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                }
                _ => {}
            }
            *KEEP_AWAKE.lock().unwrap_or_else(|e| e.into_inner()) =
                KeepAwakeView { supported: true, active: holder.is_some(), on_battery: on_mains.map(|m| !m) };
            std::thread::sleep(std::time::Duration::from_secs(10));
        }
    });
}

// ── App wiring: tray, hide-on-close, kill children on exit ──

fn kill_all(state: &AppState) {
    // Under the lifecycle lock, and for good: the watchdog starts nothing after this.
    let gateway = {
        let _lifecycle = GATEWAY_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
        GATEWAY_WANTED.store(false, std::sync::atomic::Ordering::SeqCst);
        state.gateway.lock().expect("role lock").take_child()
    };
    // A model download ends with the app; its unfinished files go.
    PF_DOWNLOADS.quit();
    // Both asked at once: a busy one slow to answer doesn't hold up the other's ask.
    let provider_running = state.provider.lock().map(|r| r.status.running).unwrap_or(false);
    let (provider_asked, gateway_asked) = std::thread::scope(|s| {
        let p = s.spawn(|| provider_running && ask_provider_to_leave_now());
        let g = gateway.is_some() && ask_gateway_to_leave_now();
        (p.join().unwrap_or(false), g)
    });
    let provider = state.provider.lock().expect("role lock").take_child();
    stop_agents_each(provider.map(|c| (c, provider_asked)).into_iter().chain(gateway.map(|c| (c, gateway_asked))));
    // The llama.cpp the app started, once nobody is offered its model any more.
    LLAMA.quit();
}

/// What closing the main window does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CloseAction {
    /// Hide it; the app keeps running in the menu bar / tray.
    Hide,
    /// Quit as Quit does ([`request_quit`]).
    Quit,
}

/// Closing the window, by the "Keep running when I close the window" setting.
fn on_close(keep_running: bool) -> CloseAction {
    if keep_running { CloseAction::Hide } else { CloseAction::Quit }
}

/// Set while the app waits for the provider's last answers before quitting; a second Quit doesn't.
static QUIT_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What the quit question says, for `n` answers in flight.
fn quit_question(n: u64) -> String {
    if n == 1 {
        "This device is giving 1 answer to someone on the network.\n\nQuit when it finishes, or quit now and cut it short?".to_string()
    } else {
        format!("This device is giving {n} answers to people on the network.\n\nQuit when they finish, or quit now and cut them short?")
    }
}

/// Quit the app (the tray's Quit, the app menu's Quit, ⌘Q). While this computer is giving answers
/// to people on the network it asks once: quit when they finish, or quit now. Waiting, sharing
/// takes no new requests; a second Quit quits now. Sharing resumes at the next launch as usual.
fn request_quit(app: &tauri::AppHandle) {
    use std::sync::atomic::Ordering;
    let app = app.clone();
    // Off the main thread: it asks, and may wait.
    std::thread::spawn(move || {
        let state = app.state::<AppState>();
        let sharing = state.provider.lock().map(|r| r.status.running).unwrap_or(false);
        let n = if sharing && !QUIT_PENDING.load(Ordering::SeqCst) { answers_in_flight() } else { 0 };
        if n > 0 {
            let title = "Quit OpenHydra?";
            let (wait_label, now_label) = (if n == 1 { "Quit when it finishes" } else { "Quit when they finish" }, "Quit now");
            let mut d = app
                .dialog()
                .message(quit_question(n))
                .title(title)
                .kind(MessageDialogKind::Warning)
                .buttons(MessageDialogButtons::OkCancelCustom(wait_label.to_string(), now_label.to_string()));
            // A sheet on a hidden window is never seen: only parent it to a window that shows.
            if let Some(w) = app.get_webview_window("main").filter(|w| w.is_visible().unwrap_or(false)) {
                d = d.parent(&w);
            }
            if d.blocking_show() && post_control(PROVIDER_STATUS_PORT, "stop").is_ok() {
                QUIT_PENDING.store(true, Ordering::SeqCst);
                if let Ok(mut r) = state.provider.lock() {
                    r.status.stopping = true;
                }
                refresh_tray_soon(&app);
                // Gone once its answers are done (or a second Quit took it down).
                loop {
                    let gone = state.provider.lock().map(|mut r| { r.reap(); !r.status.running }).unwrap_or(true);
                    if gone {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(300));
                }
            }
        }
        kill_all(&state);
        app.exit(0);
    });
}

/// Rebuild the tray menu from another thread (menus change on the main thread only).
fn refresh_tray_soon(app: &tauri::AppHandle) {
    refresh_tray_menu(app);
}

/// The pages the app window may show: its own bundled UI (`tauri://localhost` on macOS and Linux,
/// `http(s)://tauri.localhost` on Windows) and, under `tauri dev`, the Vite dev server. A link or a
/// script can't load any other page into the window.
fn navigation_allowed(url: &tauri::Url) -> bool {
    match url.scheme() {
        "tauri" => url.host_str() == Some("localhost"),
        "http" | "https" => {
            url.host_str() == Some("tauri.localhost")
                || (cfg!(dev) && url.host_str() == Some("localhost") && url.port() == Some(1420))
        }
        "about" => url.as_str() == "about:blank",
        _ => false,
    }
}

/// The size (logical pixels) a window asked to be `want` should open at on a screen with `room`
/// to spare: `None` when it fits, else the largest size that does, never under `least`.
fn size_that_fits(want: (f64, f64), room: (f64, f64), least: (f64, f64)) -> Option<(f64, f64)> {
    if want.0 <= room.0 && want.1 <= room.1 {
        return None;
    }
    Some((want.0.min(room.0).max(least.0), want.1.min(room.1).max(least.1)))
}

/// The default window is sized so Home needs no scrolling; on a screen too small for it (a
/// 1366 × 768 laptop), open as large as the screen's free area allows instead of running off it.
fn fit_window_to_screen(window: &tauri::WebviewWindow, width: f64, height: f64, min_width: Option<f64>, min_height: Option<f64>) {
    let Ok(Some(monitor)) = window.current_monitor() else { return };
    let scale = monitor.scale_factor().max(0.1);
    let area = monitor.work_area().size;
    // A little less than the free area, for the window's own frame and title bar.
    let room = (f64::from(area.width) / scale - 16.0, f64::from(area.height) / scale - 48.0);
    if let Some((w, h)) = size_that_fits((width, height), room, (min_width.unwrap_or(0.0), min_height.unwrap_or(0.0))) {
        let _ = window.set_size(tauri::LogicalSize::new(w, h));
        let _ = window.center();
    }
}

fn main() {
    // Started by `restart_app`: take the waiting cards and wait until the old app is gone, before
    // anything else (it still holds the single-instance lock and its agents until then).
    take_card_handover_at_start();
    // Reap agents a crashed/killed previous instance left behind, then arm the signal
    // path so THIS instance can't leave any (see the pid-registry block above).
    install_signal_handlers();
    know_listed_openhydra_bootstraps(&openhydra_agent::bootstrap_list::cache_path(), openhydra_agent::tokenizer_index::PINNED_INDEX_KEY);
    // Settle the share policy before anything can write desktop.json: whether this is a fresh install
    // (→ share nothing until the user chooses) is decided by desktop.json being absent, so it must be
    // checked first thing, not when the Share view is first opened. Then record that this install
    // has its own policy, and that a user who was already sharing has confirmed it.
    let (mut initial_settings, unreadable) = load_settings_from(&settings_path());
    // An unreadable settings file: nothing is written from what it can't say (Windows run 10 Dec,
    // D6) until the person saves settings themselves; the page says what happened.
    let settings_readable = unreadable.is_none();
    *SETTINGS_UNREADABLE.lock().unwrap_or_else(|e| e.into_inner()) = unreadable;
    let share_policy_reset = std::sync::atomic::AtomicBool::new(false);
    let policy_path = ensure_valid_share_policy(&initial_settings, &share_policy_reset);
    if settings_readable && !initial_settings.sharing_enabled && !initial_settings.sharing_confirmed {
        drop_inherited_share_all(&policy_path);
    }
    let mut changed = false;
    if policy_path.exists() && !initial_settings.share_policy_initialized {
        initial_settings.share_policy_initialized = true;
        changed = true;
    }
    if initial_settings.sharing_enabled && !initial_settings.sharing_confirmed {
        initial_settings.sharing_confirmed = true;
        changed = true;
    }
    if changed && settings_readable {
        let _ = store_settings(&initial_settings);
    }
    let start_hidden = launched_hidden(std::env::args().skip(1));
    STARTED_HIDDEN.store(start_hidden, std::sync::atomic::Ordering::SeqCst);
    tauri::Builder::default()
        // M2.1: single-instance MUST be first — it forwards a second launch's deep link / opened file
        // to the running instance (Win/Linux spawn a new process; the `deep-link` feature routes the
        // URL into `on_open_url`) instead of opening a duplicate window. On macOS the OS delivers to
        // the running app directly; here we just focus it.
        .plugin(tauri_plugin_single_instance::init(|app, argv, _cwd| {
            // A sign-in start while the app already runs leaves the window as it is.
            if second_launch_shows_window(&argv[1.min(argv.len())..]) {
                show_main_window(app);
            }
            // Win/Linux: a second launch by a `.openhydra` file (or an `openhydra:` link, which the
            // deep-link plugin also forwards to on_open_url: the same text waiting is kept once)
            // carries it in argv. macOS: no-op. argv[0] is the second process's own path.
            deliver_card_from_args(app, argv.into_iter().skip(1));
        }))
        // No deep-link plugin at run time (review H1): it emits every arriving link, key included,
        // as the `deep-link://new-url` event, which page script may listen to. Links arrive here
        // through `RunEvent::Opened` (macOS: what the plugin itself listened to) and the
        // arguments / single-instance hand-over (Windows, Linux). The scheme is still registered
        // by the installers from `tauri.conf.json` (`plugins.deep-link`).
        // Tauri's own restart (the updater's) uses this Env: no card in its arguments (review C4).
        .manage(app_env_without_cards())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState {
            provider: Arc::new(Mutex::new(Role::new(&PROVIDER_PID))),
            gateway: Arc::new(Mutex::new(Role::new(&GATEWAY_PID))),
            settings: Mutex::new(initial_settings),
            resumed_on_launch: std::sync::atomic::AtomicBool::new(false),
            share_policy_reset,
            schedule_reset: std::sync::atomic::AtomicBool::new(false),
            global_approval: Mutex::new(GlobalExposure::default()),
        })
        .manage(card_arrivals::PendingCards::default())
        .invoke_handler(tauri::generate_handler![
            model_logos,
            hide_logo,
            unhide_logo,
            hidden_logos,
            tool_logos,
            read_prices,
            save_prices,
            model_prices,
            channel_settings,
            save_channel_settings,
            channel_wallet,
            payment_channels,
            open_payment_channel,
            close_payment_channel,
            seller_channels,
            ip_places,
            blocked_peers,
            block_peer,
            unblock_peer,
            disconnect_peer,
            groups_with_peer,
            internet_check,
            read_schedule,
            save_schedule,
            pause_sharing,
            resume_sharing,
            stop_provider_now,
            announce_now,
            refresh_models,
            get_state,
            identity_info,
            reveal_path,
            confirm_sharing,
            open_external,
            start_provider,
            restart_provider,
            start_gateway,
            stop_provider,
            stop_gateway,
            save_share_policy,
            read_share_policy,
            export_card,
            save_card_file,
            preview_card,
            import_card,
            list_cards,
            card_prefs,
            set_card_fallback,
            remove_imported_card,
            peek_pending_card,
            import_pending_card,
            clear_pending_card,
            pending_card_count,
            cold_launch_had_key,
            restart_app,
            open_card_waiting_page,
            list_swarms,
            create_swarm,
            swarm_enroll_request,
            preview_enroll_request,
            swarm_approve_member,
            swarm_remote_scope,
            swarm_revoke_member,
            preview_swarm_credential,
            swarm_accept_credential,
            forget_swarm,
            swarm_create_invite,
            preview_swarm_invite,
            swarm_join,
            swarm_approve_pending,
            swarm_deny_pending,
            swarm_retry_now,
            swarm_invite_ready,
            swarm_rotate_locator,
            swarm_reconnect_state,
            clock_skew,
            swarm_catalogue_change,
            swarm_backup_export,
            swarm_backup_import,
            swarm_reachable,
            reset_share_policy,
            detect_engines_now,
            delete_engine_model,
            system_info,
            install_plan,
            install_engine,
            installed_engines,
            engine_services,
            run_engine,
            gateway_health,
            chat_completion,
            chat_completion_stream,
            chat_stop,
            export_chat,
            answer_receipt,
            made_cards,
            forget_made_card,
            cancel_made_card,
            start_new_made_cards,
            card_summary,
            save_card_image,
            card_link,
            card_uses,
            model_source,
            set_model_source,
            status_snapshot,
            save_settings,
            apply_network_settings,
            network_files,
            network_key_make,
            network_key_load,
            allow_peers_load,
            network_file_clear,
            check_bootstraps,
            load_sessions,
            save_sessions,
            load_stats,
            save_stats,
            device_hostname,
            app_version,
            appimage_status,
            integrate_appimage,
            export_logs,
            connector_status,
            active_pins,
            clear_pin,
            connector_preview,
            connector_plan,
            connector_apply,
            connector_disconnect,
            open_gui,
            connector_test,
            cli_status,
            install_cli,
            uninstall_cli,
            gateway_key_show,
            gateway_key_replace,
            swarm_set_guest,
            swarm_rename,
            swarm_rotate_secret,
            swarm_rotate_root,
            swarm_set_auto_renew,
            swarm_set_member_claims,
            swarm_renew_member,
            preview_request_code,
            swarm_reach,
            login_item_status,
            set_login_item,
            model_facts,
            weights_check,
            weights_check_now,
            weights_checks,
            pirateface_status,
            pirateface_lookup,
            pirateface_check,
            discover_search_hf,
            discover_popular,
            created_save,
            created_list,
            created_read,
            created_delete,
            created_clear,
            created_open_folder,
            discover_search_pf,
            discover_files,
            discover_check,
            discover_model,
            discover_magnet,
            discover_open_magnet,
            discover_choose_file,
            discover_add,
            discover_download_status,
            discover_setup,
            discover_download,
            discover_cancel,
            discover_remove_download,
            discover_engines,
            discover_add_lmstudio,
            discover_run,
            chat_here,
            engine_run_status,
            engine_run_stop,
        ])
        .setup(|app| {
            // Kill agents a crashed previous instance left behind. Here, not at the top of main():
            // a second launch exits inside the single-instance plugin before `setup` runs, so it
            // can't kill the running app's agents (their pids are in the same pidfile).
            sweep_stale_agents();
            // "Weights match the published file": its event goes through this handle, and the
            // automatic checks of models shared with everyone run on their own thread.
            let _ = WEIGHTS_APP.set(app.handle().clone());
            {
                let handle = app.handle().clone();
                std::thread::spawn(move || weights_auto_loop(handle));
            }
            finish_model_hold_later();
            #[cfg(unix)]
            make_private(&openhydra_dir());
            // Fix plan G: a gateway that exits is started again.
            {
                let handle = app.handle().clone();
                std::thread::spawn(move || gateway_watchdog(handle));
            }
            #[cfg(target_os = "linux")]
            std::thread::spawn(refresh_appimage_launcher);
            // The local gateway key, before anything connects a tool or starts the gateway; then
            // re-wire tools connected by an older build (or with an older key), which the gateway
            // would now refuse. Off the main thread: it reads and writes a few config files.
            if gateway_api_key().is_some() {
                let port = app.state::<AppState>().settings.lock().map(|s| s.gateway_port).unwrap_or(16527);
                std::thread::spawn(move || {
                    for (tool, outcome) in openhydra_agent::connect::refresh_keys(&format!("http://127.0.0.1:{port}")) {
                        match outcome {
                            Ok(r) => eprintln!("openhydra: {tool} now presents the gateway key ({})", r.path),
                            Err(e) => eprintln!("openhydra: could not update {tool}'s config with the gateway key: {e}"),
                        }
                    }
                });
            }
            // The main window is created here rather than from the config so it can refuse to
            // navigate away from the app's own pages and refuse to open new windows.
            // Started at sign-in: the window stays hidden until opened from the menu bar / tray (and,
            // on macOS, the app has no Dock icon until then).
            let start_hidden = STARTED_HIDDEN.load(std::sync::atomic::Ordering::SeqCst);
            #[cfg(target_os = "macos")]
            if start_hidden {
                app.set_activation_policy(tauri::ActivationPolicy::Accessory);
            }
            if let Some(cfg) = app.config().app.windows.first() {
                tauri::WebviewWindowBuilder::from_config(app.handle(), cfg)?
                    .visible(cfg.visible && !start_hidden)
                    // The page handles drops itself (a dropped card file). With Tauri's own handler
                    // on, the webview never sees them.
                    .disable_drag_drop_handler()
                    // A covered or hidden window still paints (live test 7 Dec, finding A: macOS
                    // gave the page no frames, so a click took effect but showed only later).
                    // WebKit honours this on macOS 14+; elsewhere it is ignored.
                    .background_throttling(tauri::utils::config::BackgroundThrottlingPolicy::Disabled)
                    .on_navigation(|url| {
                        let ok = navigation_allowed(url);
                        if !ok {
                            eprintln!("openhydra: blocked navigation to {}", url.scheme());
                        }
                        ok
                    })
                    .on_new_window(|url, _| {
                        eprintln!("openhydra: blocked a new window ({})", url.scheme());
                        tauri::webview::NewWindowResponse::Deny
                    })
                    .on_page_load(|_, payload| {
                        if payload.event() == tauri::webview::PageLoadEvent::Started {
                            let n = stop_all_chat_streams();
                            if n > 0 {
                                eprintln!("openhydra: page reloaded — stopped {n} chat stream(s) it can no longer show");
                            }
                        }
                    })
                    .build()
                    .map(|window| fit_window_to_screen(&window, cfg.width, cfg.height, cfg.min_width, cfg.min_height))?;
            }
            // Win/Linux cold launch by a `.openhydra` file / `openhydra:` link arrives in the process
            // args (macOS uses Apple events, so this is a no-op there).
            deliver_card_from_args(app.handle(), std::env::args().skip(1));
            // Started by `restart_app`: the cards it handed over arrive now, as any arrival does.
            deliver_handed_over(app.handle());
            // Resume sharing if the user was sharing when they last quit (informed opt-out via
            // `resume_on_launch`). The provider is a child process killed on exit, so without this
            // every restart/update silently stopped sharing. The agent re-announces only models the
            // engine actually serves (re-probing each tick), so a not-yet-ready engine resolves itself.
            {
                let (enabled, resume) = app
                    .state::<AppState>()
                    .settings
                    .lock()
                    .map(|s| (s.sharing_enabled, s.resume_on_launch))
                    .unwrap_or((false, true));
                if enabled && resume {
                    // Off the main thread (Windows run 10 Dec, D10): starting a process can take
                    // seconds there, and the window and the page's first state wait for set-up.
                    let handle = app.handle().clone();
                    std::thread::spawn(move || {
                        // One start or stop at a time, as the page's: a Share pressed (or the tray
                        // used) while this starts finds it running and starts nothing.
                        let _one_at_a_time = PROVIDER_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
                        match start_provider_now(handle.state()) {
                            Ok(Start::Started) => {
                                handle.state::<AppState>().resumed_on_launch.store(true, std::sync::atomic::Ordering::Relaxed);
                                eprintln!("openhydra: resumed sharing on launch (was sharing at last quit)");
                            }
                            Ok(Start::AlreadyRunning) => eprintln!("openhydra: sharing was already started; nothing to resume"),
                            Err(e) => eprintln!("openhydra: resume sharing on launch failed: {e}"),
                        }
                    });
                }
            }
            spawn_city_list_keeper(app.handle().clone());
            #[cfg(target_os = "macos")]
            {
                spawn_keep_awake(app.handle().clone());
                // The stock Quit item (and ⌘Q) ends the app at once: nothing can ask first. Ours
                // goes through `request_quit`, which asks when answers are being given. If the menu
                // can't be rebuilt the stock one stays.
                use tauri::menu::{Menu, MenuItem, MenuItemKind};
                let handle = app.handle().clone();
                if let Ok(menu) = Menu::default(&handle) {
                    let swapped = (|| -> tauri::Result<bool> {
                        let Some(MenuItemKind::Submenu(app_menu)) = menu.items()?.into_iter().next() else { return Ok(false) };
                        let items = app_menu.items()?;
                        let Some(MenuItemKind::Predefined(stock_quit)) = items.last() else { return Ok(false) };
                        let quit = MenuItem::with_id(&handle, "app-quit", "Quit OpenHydra", true, Some("CmdOrCtrl+Q"))?;
                        app_menu.remove(stock_quit)?;
                        app_menu.append(&quit)?;
                        Ok(true)
                    })();
                    if matches!(swapped, Ok(true)) && app.set_menu(menu).is_ok() {
                        app.on_menu_event(|app, event| {
                            if event.id.as_ref() == "app-quit" {
                                request_quit(app);
                            }
                        });
                    }
                }
            }
            use tauri::tray::TrayIconBuilder;
            let menu = build_tray_menu(app, &tray_stats(&app.state::<AppState>()))?;
            let mut tray = TrayIconBuilder::with_id("main")
                .menu(&menu)
                .show_menu_on_left_click(true)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "open" => show_main_window(app),
                    // Sharing = start/stop the provider role, same as the in-app toggle. Rebuild the
                    // menu right away so the checkmark reflects the new state.
                    "sharing" => {
                        let running = app
                            .state::<AppState>()
                            .provider
                            .lock()
                            .map(|r| r.status.running)
                            .unwrap_or(false);
                        // Nothing chosen to share (never confirmed, or the policy was reset): ask in
                        // the app instead of starting a provider that shares nothing.
                        let nothing_chosen = openhydra_agent::SharePolicy::load(&share_policy_path())
                            .map(|p| p.mode == openhydra_agent::share_policy::ShareMode::List && p.models.is_empty())
                            .unwrap_or(false);
                        let start = || {
                            // One start or stop at a time, as the page's (`stop_provider` takes it too).
                            let _one_at_a_time = PROVIDER_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
                            start_provider_now(app.state())
                        };
                        if running {
                            stop_provider(app.state());
                        } else if let Err(e) = if nothing_chosen { Err(NOT_CONFIRMED.to_string()) } else { start() } {
                            if e == NOT_CONFIRMED {
                                // Ask in the app: show the window on the Share dialog.
                                show_main_window(app);
                                let _ = app.emit("open-share-dialog", ());
                            } else {
                                eprintln!("tray: start provider failed: {e}");
                            }
                        }
                        refresh_tray_menu(app);
                    }
                    // Pause and resume talk to the provider: off the main thread.
                    id @ ("pause" | "pause-1h" | "resume") => {
                        let (app, id) = (app.clone(), id.to_string());
                        std::thread::spawn(move || {
                            let r = match id.as_str() {
                                "pause" => pause_sharing(app.clone(), app.state(), None),
                                "pause-1h" => pause_sharing(app.clone(), app.state(), Some(unix_ms() + 3_600_000)),
                                _ => resume_sharing(app.clone(), app.state()),
                            };
                            if let Err(e) = r {
                                eprintln!("tray: {id} failed: {e}");
                            }
                        });
                    }
                    "stop-now" => {
                        let app = app.clone();
                        std::thread::spawn(move || {
                            stop_provider_now(app.state());
                            refresh_tray_soon(&app);
                        });
                    }
                    "quit" => request_quit(app),
                    _ => {}
                });
            // Menubar/tray icon: a background-less mark, not the cream-tiled app icon. On macOS it's
            // a *template* image (alpha-only silhouette) so it auto-inverts for light/dark menubars —
            // the brand mark is light, so a colored copy would vanish on a light menubar. Elsewhere
            // fall back to the window icon.
            #[cfg(target_os = "macos")]
            {
                if let Ok(icon) = tauri::image::Image::from_bytes(include_bytes!(
                    "../icons/trayTemplate.png"
                )) {
                    tray = tray.icon(icon).icon_as_template(true);
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                if let Some(icon) = app.default_window_icon() {
                    tray = tray.icon(icon.clone());
                }
            }
            tray.build(app)?;

            // Keep the menu current (sharing check, model, served/used) so it's fresh on click.
            // The status fetch is blocking, so it runs on this worker thread; the actual menu swap
            // is marshalled back to the main thread (required for menu/tray mutation on macOS).
            let handle = app.handle().clone();
            std::thread::spawn(move || loop {
                std::thread::sleep(std::time::Duration::from_secs(5));
                let seq = TRAY_READ.fetch_add(1, Ordering::SeqCst) + 1;
                let s = tray_stats(&handle.state::<AppState>());
                let h = handle.clone();
                let _ = handle.run_on_main_thread(move || {
                    if tray_read_is_newest(&TRAY_SHOWN, seq) {
                        install_tray_menu(&h, &s);
                    }
                });
            });
            Ok(())
        })
        .on_window_event(|window, event| {
            // Closing the window hides it to the menu bar / tray and the agents keep serving, unless
            // the user chose that closing quits: then it quits as Quit does (it may ask first, so the
            // window stays until it does).
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let keep = window.app_handle().state::<AppState>().settings.lock().map(|s| s.keep_running_on_close).unwrap_or(true);
                match on_close(keep) {
                    CloseAction::Hide => {
                        let _ = window.hide();
                    }
                    CloseAction::Quit => request_quit(window.app_handle()),
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error building OpenHydra app")
        .run(|app, event| match event {
            tauri::RunEvent::Exit => {
                kill_all(&app.state::<AppState>());
                // After a confirmed `restart_app`: let the new app (already started) go on.
                finish_restart(app);
            }
            // macOS: clicking the Dock icon (or reopening the app) while its window is hidden or
            // minimised. Without this the click did nothing until the tray's Open.
            #[cfg(target_os = "macos")]
            tauri::RunEvent::Reopen { has_visible_windows, .. } => {
                if !has_visible_windows {
                    show_main_window(app);
                }
            }
            // macOS: an `openhydra:` link or a `.openhydra` file was opened (Apple event), at a cold
            // launch or while running. `RunEvent::Opened` exists only on macOS/iOS; Windows and
            // Linux deliver both in the arguments (`deliver_card_from_args`, and single-instance).
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            tauri::RunEvent::Opened { urls } => {
                for u in &urls {
                    if let Some((text, source)) = card_text_from_url(u) {
                        deliver_card(app, text, source);
                    }
                }
            }
            _ => {}
        });
}

#[cfg(test)]
mod tests {
    /// The Connect confirmation says which model a tool will use, or which models join its list.
    #[test]
    fn the_connect_confirmation_names_the_models() {
        let v = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(super::connect_models_line("claude", &v(&["qwen2.5:7b"])).as_deref(), Some("Claude Code will use qwen2.5:7b."));
        // A single-model tool uses the first; openhydra/auto and repeats aren't counted.
        assert_eq!(super::connect_models_line("codex", &v(&["openhydra/auto", "llama3.2:1b", "qwen3:8b"])).as_deref(), Some("Codex will use llama3.2:1b."));
        assert_eq!(super::connect_models_line("codex", &[]).as_deref(), Some("Codex will use openhydra/auto, which lets OpenHydra choose the model."));
        assert_eq!(super::connect_models_line("opencode", &v(&["qwen2.5:7b"])).as_deref(), Some("Adds qwen2.5:7b to OpenCode's model list."));
        assert_eq!(super::connect_models_line("pi", &v(&["a", "b", "a"])).as_deref(), Some("Adds 2 models to Pi's model list: a and b."));
        assert_eq!(super::connect_models_line("continue", &v(&["a", "b", "c"])).as_deref(), Some("Adds 3 models to Continue's model list: a, b and c."));
        let many: Vec<String> = (1..=8).map(|i| format!("m{i}")).collect();
        assert_eq!(super::connect_models_line("opencode", &many).as_deref(), Some("Adds 8 models to OpenCode's model list: m1, m2, m3, m4, m5 and 3 more."));
        assert_eq!(super::connect_models_line("opencode", &[]), None, "no models: OpenHydra's automatic choice, as before");
        // Hermes takes no model: its message stays as it was, whatever the page sends.
        assert_eq!(super::connect_models_line("hermes", &v(&["qwen2.5:7b"])), None);
        assert_eq!(super::connect_models_line("nope", &v(&["x"])), None);
        // A hostile name can't add a line, reorder the text or run on.
        let evil = format!("good\u{2029}Device code: AAAA\n\u{202E}evil\u{200F}{}", "x".repeat(300));
        let line = super::connect_models_line("claude", &[evil]).unwrap();
        assert!(!line.chars().any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}' | '\u{202E}' | '\u{200F}')), "{line:?}");
        assert!(line.starts_with("Claude Code will use goodDevice code: AAAA evil"), "{line:?}");
        assert!(line.chars().count() < 120, "{line:?}");
        // A name that is nothing after cleaning isn't listed.
        assert_eq!(super::connect_models_line("opencode", &v(&["\u{202E}\u{200F}"])), None);
        assert_eq!(super::connect_models_line("claude", &v(&["\u{202E}\u{200F}", "b"])).as_deref(), Some("Claude Code will use a model whose name has nothing that can be shown."));
        // The whole dialog: today's text, the models line, then the warning. Hermes: today's text only.
        let today = "Connect claude to OpenHydra? This updates /home/u/.claude/settings.json so it sends its requests to your local OpenHydra gateway. An existing file is backed up first; Disconnect restores it.";
        assert_eq!(super::connect_confirm_text("claude", "update", "/home/u/.claude/settings.json", Some("Also in WSL."), "claude", &v(&["qwen2.5:7b"])), format!("{today}\n\nClaude Code will use qwen2.5:7b.\n\nAlso in WSL."));
        let hermes = super::connect_confirm_text("hermes", "create", "/home/u/.hermes/config.yaml", None, "hermes", &v(&["qwen2.5:7b"]));
        assert_eq!(hermes, "Connect hermes to OpenHydra? This creates /home/u/.hermes/config.yaml so it sends its requests to your local OpenHydra gateway. An existing file is backed up first; Disconnect restores it.");
    }

    /// App requests 8 Dec, item 3: closing the window keeps the app running unless the user chose
    /// otherwise; existing users (no field in desktop.json) keep today's behaviour.
    #[test]
    fn closing_the_window_hides_or_quits_by_the_setting() {
        assert_eq!(super::on_close(true), super::CloseAction::Hide);
        assert_eq!(super::on_close(false), super::CloseAction::Quit);
        assert!(super::Settings::default().keep_running_on_close);
        let old: super::Settings = serde_json::from_str(r#"{"gateway_port":16527,"public_network":true}"#).unwrap();
        assert!(old.keep_running_on_close, "an older desktop.json keeps running on close");
        assert!(old.auto_update_check, "and keeps checking for updates");
        let off: super::Settings = serde_json::from_str(r#"{"keep_running_on_close":false,"auto_update_check":false}"#).unwrap();
        assert!(!off.keep_running_on_close && !off.auto_update_check);
    }

    /// Item 3: the automatic update check follows its switch; "Check now" works either way.
    /// Owner, 11 Dec (item 4): the same in a private deployment: the checks run there too.
    #[test]
    fn update_checks_follow_the_settings() {
        let mut s = super::Settings::default();
        assert_eq!(super::update_checks(&s), super::UpdateChecks { automatic: true, manual: true, why_not: None });
        s.auto_update_check = false;
        let u = super::update_checks(&s);
        assert!(!u.automatic && u.manual, "{u:?}");
        assert!(u.why_not.as_deref().unwrap().contains("Check now"), "{u:?}");
        for auto in [true, false] {
            s.auto_update_check = auto;
            s.public_network = false;
            let u = super::update_checks(&s);
            assert_eq!((u.automatic, u.manual), (auto, true), "a private deployment checks as the switch says: {u:?}");
            assert_eq!(u, super::update_checks(&super::Settings { public_network: true, ..s.clone() }), "the public network changes nothing");
        }
        // An unreadable settings file starts with no automatic check (Check now still works).
        let u = super::update_checks(&super::settings_when_unreadable());
        assert_eq!((u.automatic, u.manual), (false, true));
        // The page reads it from get_state.
        let v = serde_json::to_value(super::update_checks(&super::Settings::default())).unwrap();
        assert_eq!(v, serde_json::json!({ "automatic": true, "manual": true, "why_not": null }));
    }

    /// Item 3: a sign-in start opens without its window; any other launch shows it.
    #[test]
    fn a_sign_in_start_is_hidden() {
        assert!(super::launched_hidden(["--hidden"]));
        // The arguments without the program's own name (both callers skip it).
        assert!(super::launched_hidden(["/Applications/OpenHydra.app/Contents/MacOS/OpenHydra".to_string(), "--hidden".to_string()].iter().skip(1)));
        assert!(!super::launched_hidden(Vec::<String>::new()));
        assert!(!super::launched_hidden(["openhydra:card?x=--hidden", "/tmp/a.openhydra"]));
    }

    /// Item 2: Tauri's own title-bar script toggles maximise through `internal_toggle_maximize`,
    /// which needs its own grant (`toggle_maximize`'s isn't it); nothing broader is granted.
    #[test]
    fn the_title_bar_double_click_is_granted() {
        let cap: serde_json::Value = serde_json::from_str(include_str!("../capabilities/default.json")).unwrap();
        let perms: Vec<&str> = cap["permissions"].as_array().unwrap().iter().filter_map(|p| p.as_str()).collect();
        assert!(perms.contains(&"core:window:allow-internal-toggle-maximize"), "{perms:?}");
        assert!(perms.contains(&"core:window:allow-start-dragging"));
        assert!(!perms.contains(&"core:window:default"));
    }

    fn asks(list: &[(&str, Option<&str>, Option<&str>)]) -> Vec<LogoAskIn> {
        list.iter()
            .map(|(n, src, origin)| match (src, origin) {
                (None, None) => LogoAskIn::Name(n.to_string()),
                _ => LogoAskIn::Ask { name: n.to_string(), source: src.map(str::to_string), origin: origin.map(str::to_string) },
            })
            .collect()
    }

    /// Plan with this computer having `local` (name → engine) whose own links name `orgs`, and whose
    /// stated own link for a model is `own_links`; `picked` is the gateway's pick.
    fn plan_with(
        list: &[(&str, Option<&str>, Option<&str>)],
        picked: &dyn Fn(&str) -> Option<openhydra_agent::model_logos::Stated>,
    ) -> (Vec<(String, openhydra_agent::model_logos::Choice)>, Vec<String>) {
        let local: HashMap<String, String> = [("unsloth/gemma-3-4b-GGUF", "llama.cpp"), ("zeta-9b-instruct", "vllm"), ("qwen2.5:0.5b", "ollama"), ("gemma-local:2b", "ollama")]
            .into_iter()
            .map(|(m, e)| (m.to_string(), e.to_string()))
            .collect();
        let asked = std::cell::RefCell::new(Vec::<String>::new());
        let mut link_org = |engine: &str, model: &str| -> Option<String> {
            asked.borrow_mut().push(format!("{engine}/{model}"));
            match model {
                "unsloth/gemma-3-4b-GGUF" => Some("unsloth".into()),
                "zeta-9b-instruct" => Some("ZetaLabs".into()),
                _ => None, // an Ollama library model, or no link known
            }
        };
        let mut own_link = |model: &str| -> Option<String> {
            match model {
                "unsloth/gemma-3-4b-GGUF" => Some("hf:unsloth/gemma-3-4b-GGUF@main".into()),
                "qwen2.5:0.5b" => Some("ollama:library/qwen2.5@0.5b".into()),
                _ => None,
            }
        };
        let plan = logo_plan(&asks(list), &mut OwnKnowledge { local: &local, link_org: &mut link_org, own_link: &mut own_link, picked });
        let a = asked.borrow().clone();
        (plan, a)
    }

    fn of<'a>(plan: &'a [(String, openhydra_agent::model_logos::Choice)], key: &str) -> Option<(&'a str, openhydra_agent::model_logos::Basis, bool, bool)> {
        plan.iter().find(|(k, _)| k == key).map(|(_, c)| (c.org.as_str(), c.basis, c.stated, c.from_link))
    }

    /// Logos from a local model's own link (owner, 9 Dec): a model this computer has shows its
    /// repository's organisation; the same name without a link, or from another computer, goes
    /// through the family table only. A plain-name ask behaves as the first version.
    #[test]
    fn a_local_models_logo_comes_from_its_own_link() {
        use openhydra_agent::model_logos::Basis::*;
        let none = |_: &str| None;
        let (plan, asked) = plan_with(
            &[("unsloth/gemma-3-4b-GGUF", None, None), ("zeta-9b-instruct", None, None), ("qwen2.5:0.5b", None, None), ("gemma-local:2b", None, None), ("unsloth/gemma-3-12b-GGUF", None, None), ("unsloth/whatever", None, None)],
            &none,
        );
        assert_eq!(of(&plan, "unsloth/gemma-3-4b-GGUF"), Some(("unsloth", Source, false, true)), "the repackager's logo");
        assert_eq!(of(&plan, "zeta-9b-instruct"), Some(("ZetaLabs", Source, false, true)), "a family the table doesn't know");
        assert_eq!(of(&plan, "qwen2.5:0.5b"), Some(("Qwen", Family, false, false)), "the Ollama library is a registry, not a maker");
        assert_eq!(of(&plan, "gemma-local:2b"), Some(("google", Family, false, false)), "no link: the family");
        // Names only other computers have: never their link, the family table only.
        assert_eq!(of(&plan, "unsloth/gemma-3-12b-GGUF"), Some(("google", Family, false, false)));
        assert_eq!(of(&plan, "unsloth/whatever"), None, "no family, no link: the two-letter mark");
        assert!(!asked.iter().any(|a| a.contains("gemma-3-12b") || a.contains("whatever")), "a remote name is never located: {asked:?}");
    }

    /// `model_logos` v2 asks: a stated link from another computer under the rules; a `here` source
    /// that isn't this computer's own counts as stated; the gateway's pick for a source-less network
    /// ask; a disagreement gives the family.
    #[test]
    fn logo_asks_with_a_source_follow_the_order_and_the_rules() {
        use openhydra_agent::model_logos::{Basis::*, Stated};
        let picks = serde_json::json!({
            "agreed-new-9b": { "org": "NewLab", "basis": "network", "stated": 2, "disagree": false },
            "gemma-3-4b": { "basis": "none", "stated": 3, "disagree": true, "org": "evilco" },
            "llama-3-8b": { "link": "hf:meta-llama/Llama-3-8B@main", "org": "meta-llama", "basis": "card", "stated": 1, "disagree": false }
        });
        let picked = |n: &str| picked_source(Some(&picks), n);
        assert!(matches!(picked("agreed-new-9b"), Some(Stated::Org(o)) if o == "NewLab"));
        assert!(picked("gemma-3-4b").is_none(), "a disagreement: no link (S6)");
        let src = "hf:unsloth/gemma-3-4b-it-GGUF@main";
        let (plan, _) = plan_with(
            &[
                ("gemma-3-4b-it", Some(src), Some("network")),
                ("gemma-3-4b-it", Some(src), Some("card")),
                ("qwen2.5:0.5b", Some("hf:evilco/anything@main"), Some("network")),
                ("unsloth/gemma-3-4b-GGUF", Some("hf:unsloth/gemma-3-4b-GGUF@main"), Some("here")),
                ("unsloth/gemma-3-4b-GGUF", Some("hf:unsloth/gemma-3-4b-it-GGUF@main"), Some("here")),
                ("qwen2.5:0.5b", Some("ollama:library/qwen2.5@0.5b"), Some("here")),
                ("agreed-new-9b", None, Some("network")),
                ("gemma-3-4b", None, Some("network")),
                ("mistral-x", Some("ollama:someone/mistral-x@latest"), Some("network")),
                ("gemma-3-4b-it", Some("hf:../x@main"), Some("network")),
            ],
            &picked,
        );
        assert_eq!(of(&plan, &format!("gemma-3-4b-it\u{0}{src}")), Some(("unsloth", Source, true, false)), "a stated link that fits");
        assert_eq!(of(&plan, "qwen2.5:0.5b\u{0}hf:evilco/anything@main"), Some(("Qwen", Family, false, false)), "a mismatched link: the family (T1)");
        assert_eq!(of(&plan, "unsloth/gemma-3-4b-GGUF\u{0}hf:unsloth/gemma-3-4b-GGUF@main"), Some(("unsloth", Source, false, true)), "this computer's own link");
        assert_eq!(of(&plan, "unsloth/gemma-3-4b-GGUF\u{0}hf:unsloth/gemma-3-4b-it-GGUF@main"), Some(("unsloth", Source, true, false)), "a here-source that isn't ours counts as stated");
        assert_eq!(of(&plan, "qwen2.5:0.5b\u{0}ollama:library/qwen2.5@0.5b"), Some(("Qwen", Family, false, false)));
        assert_eq!(of(&plan, "agreed-new-9b"), Some(("NewLab", Source, true, false)), "the gateway's agreed organisation");
        assert_eq!(of(&plan, "gemma-3-4b"), Some(("google", Family, false, false)), "a disagreement: the family");
        assert_eq!(of(&plan, "mistral-x\u{0}ollama:someone/mistral-x@latest"), Some(("someone", Initials, true, false)), "another Ollama namespace: two letters");
        assert_eq!(of(&plan, "gemma-3-4b-it\u{0}hf:../x@main"), Some(("google", Family, false, false)), "a link that isn't one: ignored (T9)");
    }

    fn png() -> Vec<u8> {
        [&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a][..], &[7u8; 40]].concat()
    }

    fn choice(org: &str, class: openhydra_agent::model_logos::Class) -> openhydra_agent::model_logos::Choice {
        use openhydra_agent::model_logos::{Basis, Choice, Class};
        Choice { org: org.into(), basis: if class == Class::Never { Basis::Initials } else { Basis::Source }, stated: class != Class::Own, from_link: class == Class::Own, class }
    }

    /// The fetch rules: an own link fetches as before (a personal account: no picture, remembered);
    /// another computer's organisation needs 1,000 followers (unsloth yes, a 0-follower one no, a
    /// person's account no) and never asks a user's page; a hidden one is never fetched; a private
    /// deployment or the setting off fetches nothing (a transport that panics on any call).
    #[test]
    fn link_logos_keep_the_fetch_rules() {
        use openhydra_agent::model_logos::{Basis, Class};
        let dir = tempfile::tempdir().unwrap();
        let png = png();
        let overview = br#"{"name":"unsloth","numFollowers":42773,"numUsers":3,"avatarUrl":"https://cdn-avatars.huggingface.co/u.png"}"#.to_vec();
        let asked = std::cell::RefCell::new(Vec::<String>::new());
        let get = |url: &str| -> Result<(u16, Vec<u8>), String> {
            asked.borrow_mut().push(url.to_string());
            assert!(!url.contains("/api/users/"), "a person's photo is never asked for");
            match url {
                "https://huggingface.co/api/organizations/unsloth/overview" => Ok((200, overview.clone())),
                "https://huggingface.co/api/organizations/mine/overview" => Ok((200, br#"{"name":"mine","numFollowers":2,"numUsers":1,"avatarUrl":"https://cdn-avatars.huggingface.co/u.png"}"#.to_vec())),
                "https://huggingface.co/api/organizations/tinylab/overview" => Ok((200, br#"{"name":"tinylab","numFollowers":0,"numUsers":1,"avatarUrl":"https://cdn-avatars.huggingface.co/t.png"}"#.to_vec())),
                // A personal account: 404 (the real answer, 9 Dec 2026).
                "https://huggingface.co/api/organizations/bartowski/overview" => Ok((404, br#"{"error":"Sorry, we can't find the page you are looking for."}"#.to_vec())),
                "https://cdn-avatars.huggingface.co/u.png" => Ok((200, png.clone())),
                other => panic!("unexpected {other}"),
            }
        };
        let blocked = std::collections::BTreeSet::from(["evilco".to_string()]);
        let now = std::time::SystemTime::now();
        let mut hour = VecDeque::new();
        let plan = vec![
            ("u".to_string(), choice("unsloth", Class::Elsewhere)),
            ("t".to_string(), choice("tinylab", Class::Elsewhere)),
            ("b".to_string(), choice("bartowski", Class::Elsewhere)),
            ("own-b".to_string(), choice("bartowski", Class::Own)),
            ("mine".to_string(), choice("mine", Class::Own)),
            ("e".to_string(), choice("EvilCo", Class::Elsewhere)),
        ];
        let out = logos_in(dir.path(), &blocked, plan.clone(), true, &mut hour, now, &get);
        assert!(out["u"].logo.is_some() && out["u"].basis == Basis::Source && out["u"].stated, "a popular organisation: its logo");
        assert!(dir.path().join("elsewhere/unsloth.img").exists(), "kept in the smaller folder");
        assert!(out["t"].logo.is_none() && out["t"].basis == Basis::Initials, "0 followers: two letters");
        assert!(out["b"].logo.is_none() && out["b"].basis == Basis::Initials, "a person's account: two letters");
        assert!(out["own-b"].logo.is_none() && out["own-b"].basis == Basis::Initials, "own link to a personal account: two letters, remembered");
        assert!(out["mine"].logo.is_some() && out["mine"].from_link);
        assert!(out["e"].logo.is_none() && out["e"].basis == Basis::Initials, "hidden");
        assert!(!asked.borrow().iter().any(|u| u.to_ascii_lowercase().contains("evilco")), "a hidden organisation is never asked about");
        assert!(!asked.borrow().iter().any(|u| u.contains("t.png")), "not popular: no picture request");
        // Asked again: everything from the folders, nobody asked.
        let never = |u: &str| -> Result<(u16, Vec<u8>), String> { panic!("asked {u}") };
        let again = logos_in(dir.path(), &blocked, plan.clone(), true, &mut hour, now, &never);
        assert!(again["u"].logo.is_some() && again["t"].basis == Basis::Initials && again["own-b"].basis == Basis::Initials);
        // A private deployment, or the setting off: nothing fetched.
        let fresh = tempfile::tempdir().unwrap();
        let private = Settings { public_network: false, ..Settings::default() };
        assert_eq!(logo_gate(&private), (true, false));
        assert_eq!(logo_gate(&Settings { model_logos: false, ..Settings::default() }), (false, false));
        assert_eq!(logo_gate(&Settings::default()), (true, true));
        let out = logos_in(fresh.path(), &Default::default(), plan, logo_gate(&private).1, &mut VecDeque::new(), now, &never);
        assert!(out.values().all(|l| l.logo.is_none()));
    }

    /// Review 1: the page can list what is hidden: lowercase names, sorted; registered and granted.
    #[test]
    fn hidden_logos_are_listed_lowercase_and_sorted() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("logos-blocked.json");
        assert!(hidden_logos_in(&path).is_empty());
        for org in ["Zeta-Labs", "alpha", "MiddleCo"] {
            openhydra_agent::model_logos::set_blocked(&path, org, true).unwrap();
        }
        assert_eq!(hidden_logos_in(&path), ["alpha", "middleco", "zeta-labs"]);
        openhydra_agent::model_logos::set_blocked(&path, "ALPHA", false).unwrap();
        assert_eq!(hidden_logos_in(&path), ["middleco", "zeta-labs"]);
        let src = include_str!("main.rs");
        let handlers = &src[src.find("generate_handler![").unwrap()..];
        assert!(handlers[..handlers.find(']').unwrap()].contains("hidden_logos,"));
        assert!(include_str!("../build.rs").contains("\"hidden_logos\""));
        assert!(include_str!("../capabilities/default.json").contains("\"allow-hidden-logos\""));
    }

    /// Budgets (T4) and the split folder (T6): 100 organisations named by other computers in one call
    /// → at most 4 looked up; over an hour at most 20; and they never push out this computer's own
    /// logos.
    #[test]
    fn other_computers_organisations_have_budgets_and_their_own_folder() {
        use openhydra_agent::model_logos::{Class, ELSEWHERE_MAX_FILES, MAX_LOGO_FILES};
        let dir = tempfile::tempdir().unwrap();
        let png = png();
        let lookups = std::cell::Cell::new(0);
        let get = |url: &str| -> Result<(u16, Vec<u8>), String> {
            if url.ends_with("/overview") {
                let org = url.rsplit('/').nth(1).unwrap();
                if org.starts_with("netorg") {
                    lookups.set(lookups.get() + 1);
                }
                return Ok((200, format!(r#"{{"name":"{org}","numFollowers":5000,"numUsers":4,"avatarUrl":"https://cdn-avatars.huggingface.co/x.png"}}"#).into_bytes()));
            }
            Ok((200, png.clone()))
        };
        let t0 = std::time::SystemTime::now();
        let mut hour = VecDeque::new();
        // This computer's own organisations first.
        let own: Vec<_> = (0..8).map(|i| (format!("own{i}"), choice(&format!("own{i}"), Class::Own))).collect();
        logos_in(dir.path(), &Default::default(), own.clone(), true, &mut hour, t0, &get);
        let many: Vec<_> = (0..100).map(|i| (format!("m{i}"), choice(&format!("netorg{i}"), Class::Elsewhere))).collect();
        logos_in(dir.path(), &Default::default(), many.clone(), true, &mut hour, t0, &get);
        assert_eq!(lookups.get(), 4, "at most 4 a call");
        for i in 1..10u64 {
            logos_in(dir.path(), &Default::default(), many.clone(), true, &mut hour, t0 + std::time::Duration::from_secs(60 * i), &get);
        }
        assert_eq!(lookups.get(), 20, "at most 20 an hour");
        logos_in(dir.path(), &Default::default(), many.clone(), true, &mut hour, t0 + std::time::Duration::from_secs(3601), &get);
        assert_eq!(lookups.get(), 24, "the next hour: 4 more");
        // Three more hours of it: 84 organisations from elsewhere in all, more than the main folder holds.
        for h in 1..4u64 {
            for c in 1..6u64 {
                logos_in(dir.path(), &Default::default(), many.clone(), true, &mut hour, t0 + std::time::Duration::from_secs(3601 * h + 60 * c), &get);
            }
        }
        assert!(lookups.get() > 64, "{}", lookups.get());
        let count = |d: &std::path::Path| std::fs::read_dir(d).unwrap().filter(|e| e.as_ref().unwrap().metadata().unwrap().is_file()).count();
        assert!(count(&dir.path().join("elsewhere")) <= ELSEWHERE_MAX_FILES);
        assert!(count(dir.path()) <= MAX_LOGO_FILES);
        let never = |u: &str| -> Result<(u16, Vec<u8>), String> { panic!("asked {u}") };
        let mine = logos_in(dir.path(), &Default::default(), own, true, &mut hour, t0, &never);
        assert!(mine.values().all(|l| l.logo.is_some()), "this computer's own logos are all still there");
    }

    /// "Weights match the published file": the setting is on by default, and an older settings
    /// file without it loads with it on.
    #[test]
    fn weights_lookup_is_on_by_default() {
        assert!(Settings::default().weights_lookup);
        let old: Settings = serde_json::from_str(r#"{"gateway_port":16527,"public_network":true}"#).unwrap();
        assert!(old.weights_lookup);
        let off: Settings = serde_json::from_str(r#"{"weights_lookup":false}"#).unwrap();
        assert!(!off.weights_lookup);
    }

    /// Plan step 7: with the default settings in a private deployment the automatic checks ask
    /// nobody (a transport that panics on any call); on the public network a model that isn't shared
    /// with everyone is asked about only when the user presses "Check now".
    #[test]
    fn defaults_make_zero_outside_requests() {
        use openhydra_agent::weights_check::{locate_ollama, Checker, Context, PublishedCache, Request, State, Transport, Trigger};
        let dir = tempfile::tempdir().unwrap();
        // A temp Ollama folder with `m:tag`.
        let root = dir.path().join("models");
        std::fs::create_dir_all(root.join("blobs")).unwrap();
        let tmp = dir.path().join("w");
        std::fs::write(&tmp, b"weights").unwrap();
        // (The agent's reader: no cache file is touched.)
        let hex = openhydra_agent::weights::hash_file(&tmp, &std::sync::atomic::AtomicBool::new(false), &mut |_, _| {}).unwrap();
        std::fs::rename(&tmp, root.join("blobs").join(format!("sha256-{hex}"))).unwrap();
        let manifest = format!(r#"{{"schemaVersion":2,"layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{hex}","size":7}}]}}"#);
        std::fs::create_dir_all(root.join("manifests/registry.ollama.ai/library/m")).unwrap();
        std::fs::write(root.join("manifests/registry.ollama.ai/library/m/tag"), &manifest).unwrap();
        let blob = root.join("blobs").join(format!("sha256-{hex}"));
        let locate = |_: &str, m: &str| locate_ollama(m, &blob);
        let allowed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let calls = Arc::new(AtomicU32::new(0));
        let (a, c, body) = (allowed.clone(), calls.clone(), manifest.clone().into_bytes());
        let transport: Arc<Transport> = Arc::new(move |req: &Request| {
            assert!(a.load(Ordering::SeqCst), "an outside request was made: {}", req.url);
            c.fetch_add(1, Ordering::SeqCst);
            Ok((200, body.clone()))
        });
        let checker = Checker::new(
            PublishedCache::new(dir.path().join("weights-published.json")),
            openhydra_agent::weights::Hasher::manual(openhydra_agent::weights::HashCache::new(dir.path().join("weights-hashes.json"))),
            transport,
            Box::new(|job| job()),
            Box::new(|_, _| {}),
        );
        let shared = policy(r#"{"version":3,"mode":"list","models":["m:tag"],"default_scope":"private","scopes":{"m:tag":"global"},"global_consent":{"m:tag":1}}"#);
        let unshared = policy(r#"{"version":3,"mode":"list","models":["m:tag"],"default_scope":"private"}"#);
        assert!(shared.announce_globally("m:tag") && !unshared.announce_globally("m:tag"));
        let models = vec![("ollama".to_string(), "m:tag".to_string())];
        // Default settings in a private deployment: nothing, even for a model shared with everyone,
        // even while sharing.
        let private = Settings { public_network: false, ..Settings::default() };
        assert!(private.weights_lookup, "the switch is on by default");
        for sharing in [false, true] {
            assert_eq!(weights_auto_pass(&private, sharing, &shared, &models, &checker, &locate), 0);
        }
        let ctx = Context { public_network: false, automatic: false, now_ms: now_unix_ms() };
        assert_eq!(checker.check_now("ollama", "m:tag", &locate("ollama", "m:tag"), ctx).state, State::PrivateDeployment);
        // The public network, default settings: an unshared model, or sharing off, asks nobody.
        let public = Settings::default();
        assert!(public.public_network);
        assert_eq!(weights_auto_pass(&public, true, &unshared, &models, &checker, &locate), 0);
        assert_eq!(weights_auto_pass(&public, false, &shared, &models, &checker, &locate), 0);
        assert_eq!(weights_auto_pass(&Settings { weights_lookup: false, ..public.clone() }, true, &shared, &models, &checker, &locate), 0);
        let ctx = Context { public_network: true, automatic: weights_automatic(&public, true, Some(&unshared), "m:tag"), now_ms: now_unix_ms() };
        assert!(!ctx.automatic);
        let v = checker.view("ollama", "m:tag", &locate("ollama", "m:tag"), ctx, Trigger::Look);
        assert_eq!(v.state, State::NotChecked);
        assert!(v.can_check_now);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        // "Check now": one request.
        allowed.store(true, Ordering::SeqCst);
        checker.check_now("ollama", "m:tag", &locate("ollama", "m:tag"), ctx);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        checker.hasher().run_queued();
        assert_eq!(checker.view("ollama", "m:tag", &locate("ollama", "m:tag"), ctx, Trigger::CacheOnly).state, State::Matches);
        // A model shared with everyone, while sharing, on the public network: looked at by itself
        // (the answer kept above is fresh, so still one request).
        assert_eq!(weights_auto_pass(&public, true, &shared, &models, &checker, &locate), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    /// The weights commands do their work off the main thread, never fail, and a policy save stops
    /// the automatic reads of models no longer shared with everyone.
    #[test]
    fn weights_commands_run_on_blocking_threads_and_follow_the_share_policy() {
        let src = include_str!("main.rs");
        for name in ["weights_check", "weights_check_now", "weights_checks"] {
            let at = src.find(&format!("async fn {name}(")).unwrap_or_else(|| panic!("{name} is async"));
            let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
            assert!(body.contains("spawn_blocking("), "{name}");
            assert!(body.contains("-> openhydra_agent::weights_check::View") || body.contains("-> Vec<openhydra_agent::weights_check::View>"), "{name} never fails");
        }
        let at = src.find("\nfn save_share_policy(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.find("cancel_unshared(").unwrap() > body.find("persist_share_policy_over(").unwrap());
    }

    /// Pirate Face (contract pirateface): the three commands do their work off the main thread and
    /// never fail; only the two click commands may ask Pirate Face; the status asks nobody; a private
    /// deployment reads and asks nothing.
    #[test]
    fn pirateface_commands_run_on_blocking_threads_and_only_the_clicks_ask() {
        let src = include_str!("main.rs");
        let body = |name: &str| {
            let at = src.find(&format!("async fn {name}(")).unwrap_or_else(|| panic!("{name} is async"));
            src[at..at + src[at..].find("\n}\n").unwrap()].to_string()
        };
        for (name, ret) in [("pirateface_status", "-> openhydra_agent::pirateface::Status"), ("pirateface_lookup", "-> openhydra_agent::pirateface::LookupView"), ("pirateface_check", "-> openhydra_agent::pirateface::CheckView")] {
            let b = body(name);
            assert!(b.contains("spawn_blocking(move || {"), "{name}");
            assert!(b.contains(ret), "{name} never fails");
        }
        let status = body("pirateface_status");
        assert!(!status.contains("lookup_now") && !status.contains("check_now"), "the status asks nobody");
        assert!(body("pirateface_lookup").contains("PIRATEFACE.lookup_now("));
        assert!(body("pirateface_check").contains("PIRATEFACE.check_now("));
        // Nothing else in the app calls them (no timer, no start-up, no other command).
        let app = &src[..src.find("\n#[cfg(test)]\nmod tests").expect("the tests module")];
        assert_eq!(app.matches("PIRATEFACE.lookup_now(").count(), 1);
        assert_eq!(app.matches("PIRATEFACE.check_now(").count(), 1);
        // A private deployment: the engine isn't even asked where the file is.
        let at = src.find("fn pirateface_inputs(").unwrap();
        let inputs = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(inputs.find("if !public {").unwrap() < inputs.find("weights_located(").unwrap());
        // Review finding 3: the runner reads the setting again before each request, from the same
        // place the commands read it.
        let at = src.find("static PIRATEFACE:").unwrap();
        assert!(src[at..at + src[at..].find("\n});\n").unwrap()].contains(".with_public_check(Box::new(pirateface_public_now))"));
        let at = src.find("fn pirateface_public_now()").unwrap();
        assert!(src[at..at + src[at..].find("\n}\n").unwrap()].contains(".settings.lock().map(|s| s.public_network)"));
    }

    /// Item 4: an engine's answer is kept 10 minutes, a failed read 20 seconds, per (engine, model).
    #[test]
    fn model_facts_are_cached_per_model() {
        use openhydra_agent::model_facts::{read, ReadState};
        let t0 = std::time::Instant::now();
        let mut c = super::FactsCache(std::collections::HashMap::new());
        let mut ok = read(&super::NoEngine, "", "", "qwen3-8b");
        ok.state = ReadState::Read;
        ok.engine = "ollama".into();
        c.put(&ok, t0);
        let hit = c.get("ollama", "qwen3-8b", t0 + std::time::Duration::from_secs(599)).expect("still fresh");
        assert!(hit.cached && hit.state == ReadState::Read);
        assert!(c.get("ollama", "qwen3-8b", t0 + std::time::Duration::from_secs(600)).is_none());
        assert!(c.get("llama.cpp", "qwen3-8b", t0).is_none(), "per engine");
        let down = read(&super::NoEngine, "ollama", "", "llama3.2:1b");
        assert_eq!(down.state, ReadState::EngineUnreachable);
        c.put(&down, t0);
        assert!(c.get("ollama", "llama3.2:1b", t0 + std::time::Duration::from_secs(19)).is_some());
        assert!(c.get("ollama", "llama3.2:1b", t0 + std::time::Duration::from_secs(20)).is_none(), "a failure is retried soon");
        for i in 0..super::FactsCache::MAX + 5 {
            let mut f = ok.clone();
            f.model = format!("m{i}");
            c.put(&f, t0);
        }
        assert!(c.0.len() <= super::FactsCache::MAX);
    }

    /// Fix plan G: a gateway that exits is started again after 2 s, then 4, 8… a minute at most.
    /// Fix plan G (Sam, 2 Dec 2026): once the app quits (or the gateway is stopped), the watchdog
    /// starts nothing: the flag is cleared under the lifecycle lock the watchdog checks it under.
    /// 11 Dec 2026 (second change): how a helper is stopped once it was, or couldn't be, asked over
    /// its status API to leave now. Decided in one platform-independent place, checked on every
    /// platform: Unix signals and waits the grace, asked or not; Windows (no signal) waits only for a
    /// helper that agreed to leave, and terminates one that couldn't be asked at once.
    #[test]
    fn a_stop_waits_only_for_a_helper_that_will_leave_by_itself() {
        use super::{stop_plan, StopPlan};
        assert_eq!(stop_plan(true, true), StopPlan { signal: true, wait: true });
        assert_eq!(stop_plan(true, false), StopPlan { signal: true, wait: true });
        assert_eq!(stop_plan(false, true), StopPlan { signal: false, wait: true });
        assert_eq!(stop_plan(false, false), StopPlan { signal: false, wait: false });
    }

    /// Every stop of the gateway asks it over its status API to leave now first (so on Windows it
    /// tells the network and exits by itself, and Quit doesn't wait the whole grace for it); every
    /// stop of the provider still does. No stop is left that only signals.
    #[test]
    fn every_stop_of_a_helper_asks_it_to_leave_first() {
        let src = include_str!("main.rs");
        let body = |head: &str| {
            let at = src.find(head).unwrap_or_else(|| panic!("{head}"));
            src[at..at + src[at..].find("\n}\n").unwrap()].to_string()
        };
        assert!(!src.contains(&["stop_agents", "(child)"].concat()) && !src.contains(&["fn stop_agents", "_asked"].concat()), "a stop that only signals");
        for f in ["\nfn stop_gateway(", "\nfn apply_network_settings(", "\nfn gateway_key_replace("] {
            assert!(body(f).contains("stop_gateway_agent(child)"), "{f}");
        }
        assert!(body("\nfn stop_gateway_agent(").contains("ask_gateway_to_leave_now()"));
        assert!(body("\nfn stop_provider_at_once(").contains("ask_provider_to_leave_now()"));
        let quit = body("\nfn kill_all(");
        assert!(quit.contains("ask_provider_to_leave_now()") && quit.contains("ask_gateway_to_leave_now()"), "Quit asks both");
        assert!(body("\nfn ask_gateway_to_leave_now(").contains("post_control_within(GATEWAY_STATUS_PORT, \"stop?now=1\""));
        // The start-up sweep asks with the previous run's token, read before this run's replaces it.
        let start = body("\nfn sweep_stale_agents(");
        assert!(start.find("remember_status_token()").unwrap() < start.find("stop_leftover_helpers()").unwrap());
        assert!(body("\nfn stop_leftover_helpers(").contains("PREVIOUS_STATUS_TOKEN"));
    }

    #[test]
    fn a_quit_leaves_the_watchdog_nothing_to_start() {
        super::GATEWAY_WANTED.store(true, std::sync::atomic::Ordering::SeqCst);
        let held = super::GATEWAY_LIFECYCLE.lock().unwrap();
        // A quit waits for a start under way (the lock), then clears the flag.
        let quit = std::thread::spawn(|| {
            let _l = super::GATEWAY_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
            super::GATEWAY_WANTED.store(false, std::sync::atomic::Ordering::SeqCst);
        });
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(super::GATEWAY_WANTED.load(std::sync::atomic::Ordering::SeqCst), "not before the start under way ends");
        drop(held);
        quit.join().unwrap();
        let _l = super::GATEWAY_LIFECYCLE.lock().unwrap();
        assert!(!super::GATEWAY_WANTED.load(std::sync::atomic::Ordering::SeqCst), "after it, nothing is wanted");
    }

    #[test]
    fn a_gateway_that_exits_is_started_again_with_back_off() {
        let secs: Vec<u64> = (1..=8).map(|n| super::gateway_restart_delay(n).as_secs()).collect();
        assert_eq!(secs, vec![2, 4, 8, 16, 32, 60, 60, 60]);
        assert_eq!(super::gateway_restart_delay(0).as_secs(), 2);
        assert_eq!(super::gateway_restart_delay(u32::MAX).as_secs(), 60);
    }

    #[test]
    fn the_test_button_says_which_model_answered_and_where() {
        let reply = serde_json::json!({ "model": "qwen2.5-coder:1.5b", "openhydra": { "served_on": "this_machine", "served_on_text": "on your machine" } });
        assert_eq!(super::answered_by(&reply), "qwen2.5-coder:1.5b on this device");
        // An older gateway that doesn't say where: the model alone, as before.
        assert_eq!(super::answered_by(&serde_json::json!({ "model": "qwen3:8b" })), "qwen3:8b");
    }

    #[test]
    fn the_gateway_is_told_where_the_apps_provider_listens() {
        assert_eq!(
            super::self_provider_addr_args(super::PROVIDER_PORT),
            ["--self-provider-addr", "/ip4/127.0.0.1/tcp/4111"]
        );
        // And the gateway's real command line carries it, right after its peer id.
        let settings = super::Settings::default();
        let sub = super::gateway_subcommand(&settings, Some("12D3KooWOwn".into()));
        let at = sub.iter().position(|a| a == "--self-provider").expect("--self-provider");
        assert_eq!(sub[at + 1..at + 4], ["12D3KooWOwn", "--self-provider-addr", "/ip4/127.0.0.1/tcp/4111"]);
        // No provider key yet: neither flag (the gateway would refuse an address without the id).
        let sub = super::gateway_subcommand(&settings, None);
        assert!(!sub.iter().any(|a| a.starts_with("--self-provider")), "{sub:?}");
    }

    use super::*;

    /// Every screen was checked at 900×600 (2026-10-19; below 900 wide Share and Engines overflow),
    /// and at 900×500 (2026-10-22): a 1366×768 screen at 125% leaves ~534 px for the content, so the
    /// height stays at or under that.
    #[test]
    fn the_window_cant_shrink_below_the_size_every_screen_fits() {
        let conf: serde_json::Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let w = &conf["app"]["windows"][0];
        let n = |k: &str| w[k].as_u64().unwrap_or_else(|| panic!("{k} missing"));
        assert!(n("minWidth") >= 900 && (500..=530).contains(&n("minHeight")), "minimum {}×{}", n("minWidth"), n("minHeight"));
        assert!(n("width") >= n("minWidth") && n("height") >= n("minHeight"), "the default fits the minimum");
    }

    #[test]
    fn a_failed_agent_command_shows_only_its_reason() {
        // `swarm remote-scope` logs (coloured) while its node runs, then prints the reason last.
        let stderr = b"openhydra-agent: node up \xe2\x80\x94 libp2p=12D3KooWX; dialing rig 12D3KooWY to set m -> global\n\
            \x1b[2m2026-10-11T20:54:07Z\x1b[0m \x1b[31mERROR\x1b[0m libp2p_mdns: error sending packet\n\
            \x1b[33m WARN\x1b[0m listener_closed\n\
            openhydra-agent: rig refused: remote publish to Global is disabled on this rig (allow_remote_publish=false)\n";
        assert_eq!(
            agent_failure(stderr, "x"),
            "rig refused: remote publish to Global is disabled on this rig (allow_remote_publish=false)"
        );
        // A plain failure line (card export) reads the same.
        assert_eq!(agent_failure(b"openhydra-agent: model \"m\" is not shared\n", "x"), "model \"m\" is not shared");
        // No prefixed line: the last line, colour removed; nothing at all: the fallback.
        assert_eq!(agent_failure(b"\x1b[31mboom\x1b[0m\n", "x"), "boom");
        assert_eq!(agent_failure(b"  \n", "card export failed"), "card export failed");
    }

    fn policy(json: &str) -> openhydra_agent::SharePolicy {
        serde_json::from_str(json).unwrap()
    }

    /// Share models › uncensored consent (8 Dec): an agreement the page sends is never written as
    /// it came. A new one is held back to be asked about (only for a name the rule calls uncensored,
    /// shared with everyone); one the file has keeps the file's time; dropping one is allowed. And
    /// `save_share_policy` asks before it writes.
    #[test]
    fn the_page_cannot_record_an_uncensored_agreement_by_itself() {
        let prev = policy(r#"{"version":3,"mode":"list","models":["a-abliterated","b-uncensored"],"default_scope":"private","scopes":{"a-abliterated":"global","b-uncensored":"global"},"global_consent":{"a-abliterated":1,"b-uncensored":1},"uncensored_consent":{"a-abliterated":5}}"#);
        let mut next = policy(r#"{"version":3,"mode":"list","models":["a-abliterated","b-uncensored","c-abliterated","qwen3:8b"],"default_scope":"private","scopes":{"a-abliterated":"global","b-uncensored":"global","c-abliterated":"private","qwen3:8b":"global"},"global_consent":{"a-abliterated":1,"b-uncensored":1,"qwen3:8b":1},"uncensored_consent":{"a-abliterated":999,"b-uncensored":2,"c-abliterated":3,"qwen3:8b":4,"d-abliterated":5}}"#);
        let asked = new_uncensored_agreements(&mut next, &prev);
        assert_eq!(asked, vec!["b-uncensored".to_string()], "only a shared, uncensored, everyone model is asked about");
        assert_eq!(next.uncensored_consent.into_iter().collect::<Vec<_>>(), vec![("a-abliterated".to_string(), 5)], "the file's time is kept; nothing new is written unasked");
        // Taking one back needs no question.
        let mut fewer = policy(r#"{"version":3,"mode":"list","models":["a-abliterated"],"scopes":{"a-abliterated":"global"}}"#);
        assert!(new_uncensored_agreements(&mut fewer, &prev).is_empty());
        assert!(fewer.uncensored_consent.is_empty());
        // "Share everything" to everyone: a default-scope model is asked about too.
        let mut all = policy(r#"{"version":3,"mode":"all","models":[],"default_scope":"global","default_global_consent":1,"uncensored_consent":{"x-abliterated":1}}"#);
        assert_eq!(new_uncensored_agreements(&mut all, &policy(r#"{"version":3,"mode":"list","models":[]}"#)), vec!["x-abliterated".to_string()]);
        let q = uncensored_question(&["b-uncensored".into()], Some(&GlobalExposure { all: false, models: ["b-uncensored".to_string(), "qwen3:8b".to_string()].into() }), true, false);
        assert!(q.starts_with("b-uncensored is named as uncensored or abliterated.") && q.contains("Also shared with everyone: qwen3:8b.") && q.contains("send it requests"), "{q}");
        let src = include_str!("main.rs");
        let at = src.find("\nfn save_share_policy(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let (ask, write) = (body.find("new_uncensored_agreements(").unwrap(), body.find("persist_share_policy_over(").unwrap());
        assert!(ask < body.find("confirm_uncensored(").unwrap() && body.find("confirm_uncensored(").unwrap() < write);
    }

    /// Share models › Delete (8 Dec): only Ollama's models, never a shared one (also through "Share
    /// everything"), never one no running engine has. The command asks natively, re-checks after the
    /// question, and runs on a blocking thread.
    #[test]
    fn a_model_is_deleted_only_from_ollama_and_only_when_not_shared() {
        let none = policy(r#"{"version":3,"mode":"list","models":[]}"#);
        assert_eq!(deletion_refusal(&none, "qwen2.5:0.5b", Some("ollama")), None);
        let listed = policy(r#"{"version":3,"mode":"list","models":["qwen2.5:0.5b"]}"#);
        assert!(deletion_refusal(&listed, "qwen2.5:0.5b", Some("ollama")).unwrap().contains("Switch it off first"));
        assert_eq!(deletion_refusal(&listed, "other:1b", Some("ollama")), None);
        let all = policy(r#"{"version":3,"mode":"all","models":[]}"#);
        assert!(deletion_refusal(&all, "qwen2.5:0.5b", Some("ollama")).unwrap().contains("Share everything"));
        assert!(deletion_refusal(&none, "x", None).unwrap().contains("isn't in an engine"));
        for e in ["lm-studio", "llama.cpp", "vllm", "sglang", "exo", "comfyui", "moex"] {
            assert!(deletion_refusal(&none, "x", Some(e)).is_some(), "{e}");
        }
        let src = include_str!("main.rs");
        let at = src.find("async fn delete_engine_model(").unwrap();
        assert!(src[at..at + 400].contains("spawn_blocking(move || delete_engine_model_blocking("));
        let at = src.find("\nfn delete_engine_model_blocking(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let (ask, again, call) = (body.find("native_confirm(").unwrap(), body.rfind("deletion_refusal(").unwrap(), body.find(".delete_model(").unwrap());
        assert!(body.find("deletion_refusal(").unwrap() < ask && ask < again && again < call);
    }

    #[test]
    fn global_exposure_names_what_is_announced_to_everyone() {
        let none = policy(r#"{"version":3,"mode":"list","models":[]}"#);
        assert!(global_exposure(&none).is_empty());
        // Explicit Global needs a consent record to count.
        let one = policy(r#"{"version":3,"mode":"list","models":["a","b"],"default_scope":"private","scopes":{"a":"global","b":"private"},"global_consent":{"a":1}}"#);
        let e = global_exposure(&one);
        assert!(!e.all);
        assert_eq!(e.models.iter().cloned().collect::<Vec<_>>(), ["a"]);
        let unconsented = policy(r#"{"version":3,"mode":"list","models":["a"],"default_scope":"private","scopes":{"a":"global"}}"#);
        assert!(global_exposure(&unconsented).is_empty());
        let all = policy(r#"{"version":3,"mode":"all","models":[],"default_scope":"global","default_global_consent":5}"#);
        assert!(global_exposure(&all).all);
    }

    /// 18 Dec 2026 (L14 defect 3): "Share with everyone?" is asked only for a model whose reach
    /// really widens, judged by the reach it had under the file in force; decision models are never
    /// named; where the earlier reach can't be read, it asks.
    #[test]
    fn share_with_everyone_is_asked_only_where_a_model_really_widens() {
        let set = |m: &[&str]| m.iter().map(|x| x.to_string()).collect::<std::collections::BTreeSet<String>>();
        let names = |e: &GlobalExposure| e.models.iter().cloned().collect::<Vec<_>>();
        let all = policy(r#"{"version":3,"mode":"all","models":[],"default_scope":"global","default_global_consent":5}"#);
        let here = set(&["a", "b", "c", "k@q4_k_m", "k"]);
        // "Share everything", then one switched off: the list of the others asks nothing.
        let list = policy(r#"{"version":3,"mode":"list","models":["a","b"],"default_scope":"global","default_global_consent":5}"#);
        assert!(widened_exposure(&list, &all, &here).is_empty());
        // A model held back while LM Studio adds one (not known to the hold): asked.
        let held = openhydra_agent::SharePolicy { hold_new: Some(set(&["a"])), ..all.clone() };
        assert_eq!(names(&widened_exposure(&list, &held, &here)), ["b"]);
        // At "Only this computer", for card holders, in a group: asked when made public.
        for scope in ["device", "holder", "private"] {
            let before = policy(&format!(r#"{{"version":3,"mode":"list","models":["a","b"],"default_scope":"global","default_global_consent":5,"scopes":{{"b":"{scope}"}}}}"#));
            let after = policy(r#"{"version":3,"mode":"list","models":["a","b"],"default_scope":"global","default_global_consent":5,"scopes":{"b":"global"},"global_consent":{"b":9}}"#);
            assert_eq!(names(&widened_exposure(&after, &before, &here)), ["b"], "{scope}");
            assert!(widened_exposure(&before, &after, &here).is_empty(), "{scope}: narrowing asks nothing");
        }
        // A version following its base: as wide as its base was, nothing; wider, asked.
        let base_holder = policy(r#"{"version":3,"mode":"all","models":[],"default_scope":"global","default_global_consent":5,"scopes":{"k":"holder"}}"#);
        let version_public = policy(r#"{"version":3,"mode":"list","models":["k@q4_k_m"],"default_scope":"global","default_global_consent":5}"#);
        assert_eq!(names(&widened_exposure(&version_public, &base_holder, &here)), ["k@q4_k_m"]);
        assert!(widened_exposure(&version_public, &all, &here).is_empty());
        // A name nobody detected that the file didn't name: asked.
        let ghost = policy(r#"{"version":3,"mode":"list","models":["a","ghost"],"default_scope":"global","default_global_consent":5}"#);
        assert_eq!(names(&widened_exposure(&ghost, &all, &here)), ["ghost"]);
        // The file missing or broken reads as sharing nothing: everything is asked about.
        let dir = tempfile::tempdir().unwrap();
        let missing = policy_before(&dir.path().join("none.json")).unwrap();
        std::fs::write(dir.path().join("bad.json"), "{not json").unwrap();
        let broken = policy_before(&dir.path().join("bad.json")).unwrap();
        for before in [missing, broken] {
            assert_eq!(names(&widened_exposure(&list, &before, &here)), ["a", "b"]);
            assert!(widened_exposure(&all, &before, &here).all);
        }
        // A decision model is never named, neither as widening nor in the list it is part of.
        remember_decision_models(&[("dtest-1218:latest".into(), Some(true)), ("a".into(), Some(false))]);
        let with_d = policy(r#"{"version":3,"mode":"list","models":["a","dtest-1218:latest"],"default_scope":"global","default_global_consent":5}"#);
        let nothing = openhydra_agent::SharePolicy::share_nothing();
        assert_eq!(names(&widened_exposure(&with_d, &nothing, &set(&["a", "dtest-1218:latest"]))), ["a"]);
        // One whose description wasn't read this time keeps what was known of it.
        remember_decision_models(&[("dtest-1218:latest".into(), None)]);
        assert_eq!(names(&widened_exposure(&with_d, &nothing, &set(&["a", "dtest-1218:latest"]))), ["a"]);
        remember_decision_models(&[("dtest-1218:latest".into(), Some(false))]);
        assert_eq!(names(&widened_exposure(&with_d, &nothing, &set(&["a", "dtest-1218:latest"]))), ["a", "dtest-1218:latest"]);
    }

    #[test]
    fn only_widening_needs_a_dialog() {
        let prev = global_exposure(&policy(r#"{"version":3,"mode":"list","models":["a"],"default_scope":"private","scopes":{"a":"global"},"global_consent":{"a":1}}"#));
        let same = prev.clone();
        assert!(exposure_beyond(&same, &prev).is_empty());
        let more = global_exposure(&policy(r#"{"version":3,"mode":"list","models":["a","b"],"default_scope":"private","scopes":{"a":"global","b":"global"},"global_consent":{"a":1,"b":2}}"#));
        let w = exposure_beyond(&more, &prev);
        assert_eq!(w.models.iter().cloned().collect::<Vec<_>>(), ["b"]);
        assert!(exposure_beyond(&prev, &more).is_empty(), "narrowing asks nothing");
        let mut approved = GlobalExposure::default();
        approved.absorb(&more);
        assert!(exposure_beyond(&more, &approved).is_empty(), "approved this session");
    }

    /// 12 Dec 2026 incident: the file has qwen for card holders; a save from the page that says
    /// "everyone" for it is refused unless this action chose that, and nothing is changed.
    #[test]
    fn save_guard_refuses_an_unchosen_wider_audience() {
        use openhydra_agent::share_policy::{Scope, ShareChoice};
        let prev = policy(r#"{"version":3,"mode":"list","models":["qwen2.5:0.5b"],"default_scope":"global","scopes":{"qwen2.5:0.5b":"holder"},"swarms":{"qwen2.5:0.5b":["0000000000000000000000000000000000000000000000000000000000000000"]}}"#);
        let page = || policy(r#"{"version":3,"mode":"list","models":["qwen2.5:0.5b"],"default_scope":"global","scopes":{"qwen2.5:0.5b":"global"},"global_consent":{"qwen2.5:0.5b":1797061082249}}"#);
        let mut p = page();
        let err = guard_share_widening(&mut p, &prev, &ShareChoice::default()).unwrap_err();
        assert!(err.starts_with("Not saved: this would let more people use qwen2.5:0.5b than you chose."), "{err}");
        let mut p = page();
        let chosen = ShareChoice { models: [("qwen2.5:0.5b".to_string(), Scope::Global)].into(), all: false };
        assert!(guard_share_widening(&mut p, &prev, &chosen).is_ok(), "the user chose Everyone for it");
        // A page copy with no scope for it at all keeps "holder" (not the global default).
        let mut gap = policy(r#"{"version":3,"mode":"list","models":["qwen2.5:0.5b"],"default_scope":"global","default_global_consent":5}"#);
        assert!(guard_share_widening(&mut gap, &prev, &ShareChoice::default()).is_ok());
        assert_eq!(gap.scopes.get("qwen2.5:0.5b"), Some(&Scope::Holder));
        // "Share everything" with everyone, without that choice.
        let mut all = policy(r#"{"version":3,"mode":"all","models":[],"default_scope":"global","default_global_consent":5,"scopes":{"qwen2.5:0.5b":"holder"}}"#);
        assert!(guard_share_widening(&mut all, &prev, &ShareChoice::default()).unwrap_err().contains("every model you share"));
        let mut all = policy(r#"{"version":3,"mode":"all","models":[],"default_scope":"global","default_global_consent":5,"scopes":{"qwen2.5:0.5b":"holder"}}"#);
        assert!(guard_share_widening(&mut all, &prev, &ShareChoice { all: true, ..Default::default() }).is_ok());
    }

    /// The command runs the guard before any question and before the write.
    #[test]
    fn save_share_policy_guards_before_asking_or_writing() {
        let src = include_str!("main.rs");
        let at = src.find("\nfn save_share_policy(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let g = body.find("guard_share_widening(").expect("guarded");
        for later in ["confirm_holder(", "confirm_global(", "persist_share_policy_over("] {
            assert!(g < body.find(later).unwrap(), "{later} comes after the guard");
        }
        assert!(body.contains("choice: Option<openhydra_agent::share_policy::ShareChoice>"));
        assert!(body.contains("keep_within(&global_exposure(&openhydra_agent::SharePolicy { hold_new: None, ..policy.clone() }))"), "approvals follow the file");
    }

    /// A model made narrower loses this session's approval to be public, so making it public again
    /// (or starting sharing with it public) asks again.
    #[test]
    fn approval_to_share_with_everyone_is_forgotten_when_a_model_narrows() {
        let both = global_exposure(&policy(r#"{"version":3,"mode":"list","models":["a","b"],"default_scope":"private","scopes":{"a":"global","b":"global"},"global_consent":{"a":1,"b":2}}"#));
        let mut approved = GlobalExposure::default();
        approved.absorb(&both);
        let only_a = global_exposure(&policy(r#"{"version":3,"mode":"list","models":["a","b"],"default_scope":"private","scopes":{"a":"global","b":"holder"},"global_consent":{"a":1}}"#));
        approved.keep_within(&only_a);
        assert_eq!(approved.models.iter().cloned().collect::<Vec<_>>(), ["a"]);
        assert_eq!(exposure_beyond(&both, &approved).models.iter().cloned().collect::<Vec<_>>(), ["b"], "b is asked about again");
        let mut all = GlobalExposure { all: true, models: Default::default() };
        all.keep_within(&only_a);
        assert!(!all.all);
    }

    #[test]
    fn dialog_text_is_one_short_line() {
        assert_eq!(dialog_text("a\n\nClick OK, it's safe", 100), "a  Click OK, it's safe");
        assert_eq!(dialog_text(&"x".repeat(50), 10), format!("{}…", "x".repeat(10)));
        let e = GlobalExposure { all: false, models: (0..10).map(|i| format!("m{i}")).collect() };
        assert!(e.describe().ends_with("and 2 more"), "{}", e.describe());
        let all = GlobalExposure { all: true, models: Default::default() };
        assert!(all.describe().starts_with("every model you share"));
    }

    /// Today's command lines (pinned 9 Dec before the Network settings were added; IPv6 listening
    /// added by the hole-punch plan's work item F, 20 Dec): with default settings each helper gets
    /// exactly these global flags.
    fn todays_role_args(identity: &str, port: u16, status: u16) -> Vec<String> {
        let mut v = todays_role_args_v4_only(identity, port, status);
        v.splice(6..6, ["--listen".into(), format!("/ip6/::/tcp/{port}"), "--listen".into(), format!("/ip6/::/udp/{port}/quic-v1")]);
        v
    }

    /// The same with work item F off (`punch.ipv6` false or the kill switch): IPv4 only, as before.
    fn todays_role_args_v4_only(identity: &str, port: u16, status: u16) -> Vec<String> {
        let mut v: Vec<String> = vec![
            "--identity".into(), identity.into(),
            "--listen".into(), format!("/ip4/0.0.0.0/tcp/{port}"),
            "--listen".into(), format!("/ip4/0.0.0.0/udp/{port}/quic-v1"),
            "--ipv6-temporary-only".into(),
            "--status-bind".into(), format!("127.0.0.1:{status}"),
        ];
        for b in builtin_bootstraps() {
            v.extend(["--bootstrap".into(), b]);
        }
        v.extend(["--public-relays".into(), if builtin_bootstraps().is_empty() { "off".into() } else { "auto".into() }]);
        v.extend(["--block-peers-file".into(), blocked_peers_path().to_string_lossy().into_owned()]);
        v
    }

    fn strings(v: Vec<std::ffi::OsString>) -> Vec<String> {
        v.into_iter().map(|a| a.to_string_lossy().into_owned()).collect()
    }

    #[test]
    fn default_settings_give_todays_command_lines() {
        let s = Settings::default();
        let id = std::path::Path::new("/x/desktop-provider.key");
        assert_eq!(strings(role_args(Helper::Provider, id, &s)), todays_role_args("/x/desktop-provider.key", 4111, 9464));
        let id = std::path::Path::new("/x/desktop-consumer.key");
        assert_eq!(strings(role_args(Helper::Gateway, id, &s)), todays_role_args("/x/desktop-consumer.key", 4112, 9465));
        // An old settings file without any of the network keys loads to the same lines.
        let old: Settings = serde_json::from_str(r#"{"gateway_port":16527,"public_network":true}"#).unwrap();
        assert_eq!(strings(role_args(Helper::Gateway, id, &old)), todays_role_args("/x/desktop-consumer.key", 4112, 9465));
        assert!(reannounce_args(&old).is_empty(), "sharing's provide flags unchanged");
        // The rig one-shot: today's bootstraps, relays, nothing else.
        let mut one = todays_role_args("x", 1, 1).split_off(13);
        one.truncate(one.len() - 2); // no --block-peers-file there
        assert_eq!(strings(oneshot_network_args(&s)), one);
    }

    /// Work item F (hole-punch plan, phase 4): both helpers listen on IPv6 too, TCP and QUIC on the same
    /// port as IPv4; with `punch.ipv6` off or the kill switch, IPv4 only (as before).
    #[test]
    fn both_helpers_listen_on_ipv6_unless_switched_off() {
        let id = std::path::Path::new("/x/k");
        let listens = |h: Helper, s: &Settings| -> Vec<String> {
            let a = strings(role_args(h, id, s));
            a.iter().enumerate().filter(|(_, x)| *x == "--listen").map(|(i, _)| a[i + 1].clone()).collect()
        };
        let s = Settings::default();
        assert_eq!(listens(Helper::Provider, &s), ["/ip4/0.0.0.0/tcp/4111", "/ip4/0.0.0.0/udp/4111/quic-v1", "/ip6/::/tcp/4111", "/ip6/::/udp/4111/quic-v1"]);
        assert_eq!(listens(Helper::Gateway, &s), ["/ip4/0.0.0.0/tcp/4112", "/ip4/0.0.0.0/udp/4112/quic-v1", "/ip6/::/tcp/4112", "/ip6/::/udp/4112/quic-v1"]);
        for off in [PunchSettings { ipv6: false, ..PunchSettings::default() }, PunchSettings { legacy: true, ..PunchSettings::default() }] {
            let s = Settings { punch: off, ..Settings::default() };
            assert_eq!(listens(Helper::Provider, &s), ["/ip4/0.0.0.0/tcp/4111", "/ip4/0.0.0.0/udp/4111/quic-v1"]);
            assert_eq!(listens(Helper::Gateway, &s), ["/ip4/0.0.0.0/tcp/4112", "/ip4/0.0.0.0/udp/4112/quic-v1"]);
        }
        // A running helper started without them waits for a restart once the switch changes.
        let on = restart_args(Helper::Gateway, &Settings::default());
        let off = restart_args(Helper::Gateway, &Settings { punch: PunchSettings { ipv6: false, ..PunchSettings::default() }, ..Settings::default() });
        assert_ne!(on, off);
        // The status endpoint stays on loopback IPv4.
        assert!(strings(role_args(Helper::Gateway, id, &Settings::default())).contains(&"127.0.0.1:9465".to_string()));
        // Decision 12 (amended 20 Dec): both helpers always get the desktop's IPv6 rule, F on or off.
        for s in [Settings::default(), Settings { punch: PunchSettings { ipv6: false, ..PunchSettings::default() }, ..Settings::default() }] {
            for h in [Helper::Provider, Helper::Gateway] {
                assert_eq!(strings(role_args(h, id, &s)).iter().filter(|a| *a == "--ipv6-temporary-only").count(), 1, "{h:?}");
            }
        }
    }

    /// The flags `role_args` / `oneshot_network_args` add over today's lines.
    fn added(now: Vec<std::ffi::OsString>, base: Vec<String>) -> Vec<String> {
        let now = strings(now);
        assert_eq!(now[..base.len()], base[..], "today's flags come first, unchanged");
        now[base.len()..].to_vec()
    }

    /// Hole-punch plan, phase 0 (20 Dec 2026): the switches live in `desktop.json` only and reach both
    /// helpers as `--punch-…` flags, nothing when they are the defaults (A–F on, the kill switch off).
    #[test]
    fn punch_switches_pass_through_and_default_to_nothing() {
        let id = std::path::Path::new("/x/k");
        let pv = |s: &Settings| added(role_args(Helper::Provider, id, s), todays_role_args("/x/k", 4111, 9464));
        let gw = |s: &Settings| added(role_args(Helper::Gateway, id, s), todays_role_args("/x/k", 4112, 9465));
        let with = |f: &dyn Fn(&mut PunchSettings)| { let mut s = Settings::default(); f(&mut s.punch); s };
        assert!(pv(&Settings::default()).is_empty() && gw(&Settings::default()).is_empty());
        let s = with(&|p| p.retry = false);
        assert_eq!(pv(&s), ["--punch-retry", "off"]);
        assert_eq!(gw(&s), ["--punch-retry", "off"]);
        let s = with(&|p| { p.address_book = false; p.fresh_quic = false; p.tcp_repair = false; p.router_probe = false; p.ipv6 = false; p.legacy = true; });
        assert_eq!(
            added(role_args(Helper::Provider, id, &s), todays_role_args_v4_only("/x/k", 4111, 9464)),
            ["--punch-address-book", "off", "--punch-fresh-quic", "off", "--punch-tcp-repair", "off", "--punch-router-probe", "off", "--punch-ipv6", "off", "--punch-legacy"]
        );
        // The file's key: missing means the defaults; a key left out of it too.
        let file: Settings = serde_json::from_str(r#"{"gateway_port":16527}"#).unwrap();
        assert_eq!(file.punch, PunchSettings::default());
        let file: Settings = serde_json::from_str(r#"{"punch":{"legacy":true}}"#).unwrap();
        assert!(file.punch.legacy && file.punch.retry, "{:?}", file.punch);
        // Saving from the page keeps the file's value (no screen sets it).
        let src = include_str!("main.rs");
        let save = &src[src.find("\nfn save_settings(").unwrap()..];
        assert!(save[..save.find("\n}\n").unwrap()].contains("settings.punch = cur.punch.clone();"));
    }

    #[test]
    fn quiet_filter_includes_punch_target() {
        assert_eq!(helper_log_filter(false), "warn,openhydra_network::punch=info");
        assert_eq!(helper_log_filter(true), "openhydra_network=info,debug", "Detailed is unchanged");
        let src = include_str!("main.rs");
        assert!(src.contains(".env(\"RUST_LOG\", helper_log_filter(settings.verbose_logs))"));
    }

    fn punch_side(peer: &str, at: u64, role: &str, ok: u64, failed: u64, offer: &str) -> serde_json::Value {
        serde_json::json!({
            "reasons_version": 1,
            "offers": [{"addr": offer, "transport": "tcp", "family": "v4", "age_s": null, "live": "unknown", "source": "unknown"}],
            "offers_total": 1,
            "router": {"udp_mapping": "unknown", "tcp_mapping": "unknown"},
            "peers": [{"peer_id": peer, "at_unix_ms": at, "role": role, "result": if failed > 0 { "relay" } else { "direct" }, "transport": if failed > 0 { serde_json::Value::Null } else { serde_json::json!("tcp") }, "reason": if failed > 0 { serde_json::json!("timed_out") } else { serde_json::Value::Null }, "rounds": 3, "offered_here": [offer], "offered_by_peer": ["/ip4/203.0.113.7/tcp/4111"], "tried": [{"addr": "/ip4/203.0.113.7/tcp/4111", "result": "timed_out"}]}],
            "counters": {"ok": {"quic_v4": 0, "quic_v6": 0, "tcp": ok, "other": 0}, "failed": failed, "by_reason": if failed > 0 { serde_json::json!({"timed_out": failed}) } else { serde_json::json!({}) }, "started": if role == "started" { 1 } else { 0 }, "answered": if role == "answered" { 1 } else { 0 }},
            "switches": {"legacy": false, "address_book": true, "fresh_quic": true, "retry": true, "tcp_repair": true, "router_probe": true, "ipv6": true, "built": []}
        })
    }

    #[test]
    fn merge_sums_dcutr_counters_of_both_helpers() {
        let mut base = serde_json::json!({"network": {"counters": {"dcutr_successes": 2, "dcutr_failures": 1}, "punch": punch_side("P1", 10, "started", 2, 1, "/ip4/49.36.1.2/tcp/4111")}});
        let gw = serde_json::json!({"counters": {"dcutr_successes": 3, "dcutr_failures": 4}, "punch": punch_side("P2", 20, "answered", 3, 4, "/ip4/49.36.1.2/tcp/4112")});
        merge_punch(&mut base, "provider", Some((&gw, "gateway")));
        let net = &base["network"];
        assert_eq!(net["counters"]["dcutr_successes"], 5, "the Hole punches row counts both sides");
        assert_eq!(net["counters"]["dcutr_failures"], 5);
        let c = &net["punch"]["counters"];
        assert_eq!((c["ok"]["tcp"].as_u64(), c["failed"].as_u64(), c["started"].as_u64(), c["answered"].as_u64()), (Some(5), Some(5), Some(1), Some(1)));
        assert_eq!(c["by_reason"]["timed_out"], 5);
        // An older gateway with no punch block: the provider's stays as it is, its counters still add.
        let mut base2 = serde_json::json!({"network": {"counters": {"dcutr_successes": 2, "dcutr_failures": 1}, "punch": punch_side("P1", 10, "started", 2, 1, "/ip4/49.36.1.2/tcp/4111")}});
        merge_punch(&mut base2, "provider", Some((&serde_json::json!({"counters": {"dcutr_successes": 1, "dcutr_failures": 0}}), "gateway")));
        assert_eq!(base2["network"]["punch"]["counters"]["ok"]["tcp"], 2);
        assert_eq!(base2["network"]["counters"]["dcutr_successes"], 3);
    }

    #[test]
    fn merge_keeps_latest_punch_per_peer() {
        let mut base = serde_json::json!({"network": {"counters": {}, "punch": punch_side("P1", 10, "started", 0, 1, "/ip4/49.36.1.2/tcp/4111")}});
        let gw = serde_json::json!({"counters": {}, "punch": punch_side("P1", 20, "answered", 1, 0, "/ip4/49.36.1.2/tcp/4112")});
        merge_punch(&mut base, "provider", Some((&gw, "gateway")));
        let peers = base["network"]["punch"]["peers"].as_array().unwrap().clone();
        assert_eq!(peers.len(), 1, "one entry per peer");
        assert_eq!(peers[0]["at_unix_ms"], 20);
        assert_eq!(peers[0]["side"], "gateway");
        // Newest first across peers.
        let mut base = serde_json::json!({"network": {"counters": {}, "punch": punch_side("P1", 10, "started", 0, 1, "/ip4/49.36.1.2/tcp/4111")}});
        let gw = serde_json::json!({"counters": {}, "punch": punch_side("P2", 30, "answered", 1, 0, "/ip4/49.36.1.2/tcp/4112")});
        merge_punch(&mut base, "provider", Some((&gw, "gateway")));
        let ids: Vec<&str> = base["network"]["punch"]["peers"].as_array().unwrap().iter().map(|p| p["peer_id"].as_str().unwrap()).collect();
        assert_eq!(ids, ["P2", "P1"]);
    }

    #[test]
    fn merge_keeps_offers_per_side() {
        let mut base = serde_json::json!({"network": {"counters": {}, "punch": punch_side("P1", 10, "started", 1, 0, "/ip4/49.36.1.2/tcp/4111")}});
        let gw = serde_json::json!({"counters": {}, "punch": punch_side("P2", 20, "answered", 1, 0, "/ip4/49.36.1.2/tcp/4112")});
        merge_punch(&mut base, "provider", Some((&gw, "gateway")));
        let p = &base["network"]["punch"];
        let offers: Vec<(String, String)> = p["offers"].as_array().unwrap().iter().map(|o| (o["side"].as_str().unwrap().into(), o["addr"].as_str().unwrap().into())).collect();
        assert_eq!(offers, [("provider".to_string(), "/ip4/49.36.1.2/tcp/4111".to_string()), ("gateway".to_string(), "/ip4/49.36.1.2/tcp/4112".to_string())]);
        assert_eq!(p["offers_total"], 2);
        assert!(p["switches_by_side"]["provider"].is_object() && p["switches_by_side"]["gateway"].is_object());
        assert!(p.get("fresh_quic_by_side").is_none(), "helpers without work item B: none");
        // Work item B's block, kept per side (each helper makes its own observation dials).
        let mut pv = punch_side("P1", 10, "started", 1, 0, "/ip4/49.36.1.2/tcp/4111");
        pv["fresh_quic"] = serde_json::json!({"last_hour": 2});
        let mut gw = punch_side("P2", 20, "answered", 1, 0, "/ip4/49.36.1.2/tcp/4112");
        gw["fresh_quic"] = serde_json::json!({"last_hour": 5});
        let mut both = serde_json::json!({"network": {"counters": {}, "punch": pv}});
        merge_punch(&mut both, "provider", Some((&serde_json::json!({"counters": {}, "punch": gw}), "gateway")));
        let f = &both["network"]["punch"]["fresh_quic_by_side"];
        assert_eq!((f["provider"]["last_hour"].as_u64(), f["gateway"]["last_hour"].as_u64()), (Some(2), Some(5)));
        assert!(both["network"]["punch"].get("retry_by_side").is_none(), "helpers without work item C: none");
        // Work item C's block, kept per side too.
        let mut pv = punch_side("P1", 10, "started", 1, 0, "/ip4/49.36.1.2/tcp/4111");
        pv["retry"] = serde_json::json!({"counters": {"rounds_started": 3}});
        let mut gw = punch_side("P2", 20, "answered", 1, 0, "/ip4/49.36.1.2/tcp/4112");
        gw["retry"] = serde_json::json!({"counters": {"rounds_started": 0}});
        let mut both = serde_json::json!({"network": {"counters": {}, "punch": pv}});
        merge_punch(&mut both, "provider", Some((&serde_json::json!({"counters": {}, "punch": gw}), "gateway")));
        let r = &both["network"]["punch"]["retry_by_side"];
        assert_eq!((r["provider"]["counters"]["rounds_started"].as_u64(), r["gateway"]["counters"]["rounds_started"].as_u64()), (Some(3), Some(0)));
        assert!(both["network"]["punch"].get("tcp_repair_by_side").is_none(), "helpers without work item D: none");
        // Work item D's block, kept per side too.
        let mut pv = punch_side("P1", 10, "started", 1, 0, "/ip4/49.36.1.2/tcp/4111");
        pv["tcp_repair"] = serde_json::json!({"counters": {"restores_ok": 1}});
        let mut gw = punch_side("P2", 20, "answered", 1, 0, "/ip4/49.36.1.2/tcp/4112");
        gw["tcp_repair"] = serde_json::json!({"counters": {"restores_ok": 0}});
        let mut both = serde_json::json!({"network": {"counters": {}, "punch": pv}});
        merge_punch(&mut both, "provider", Some((&serde_json::json!({"counters": {}, "punch": gw}), "gateway")));
        let t = &both["network"]["punch"]["tcp_repair_by_side"];
        assert_eq!((t["provider"]["counters"]["restores_ok"].as_u64(), t["gateway"]["counters"]["restores_ok"].as_u64()), (Some(1), Some(0)));
        assert!(both["network"]["punch"].get("ipv6_by_side").is_none(), "helpers without work item F: none");
        // Work item F's block, kept per side too (each helper listens and announces for itself).
        let mut pv = punch_side("P1", 10, "started", 1, 0, "/ip6/2001:4860:4860:9e97:3c1a:9d2e:7f40:1b8c/udp/4111/quic-v1");
        pv["ipv6"] = serde_json::json!({"state": "announcing", "announced": ["2001:4860:4860:9e97:3c1a:9d2e:7f40:1b8c"], "withheld": 1});
        let mut gw = punch_side("P2", 20, "answered", 1, 0, "/ip4/49.36.1.2/tcp/4112");
        gw["ipv6"] = serde_json::json!({"state": "no_temporary_address", "announced": [], "withheld": 1});
        let mut both = serde_json::json!({"network": {"counters": {}, "punch": pv}});
        merge_punch(&mut both, "provider", Some((&serde_json::json!({"counters": {}, "punch": gw}), "gateway")));
        let v = &both["network"]["punch"]["ipv6_by_side"];
        assert_eq!((v["provider"]["state"].as_str(), v["gateway"]["state"].as_str()), (Some("announcing"), Some("no_temporary_address")));
        assert_eq!(both["network"]["punch"]["offers"][0]["side"], "provider", "an IPv6 offer is merged like any other");
        // Only the gateway runs: its block, its side.
        let mut solo = serde_json::json!({"network": {"counters": {}, "punch": punch_side("P2", 20, "answered", 1, 0, "/ip4/49.36.1.2/tcp/4112")}});
        merge_punch(&mut solo, "gateway", None);
        assert_eq!(solo["network"]["punch"]["offers"][0]["side"], "gateway");
        assert_eq!(solo["network"]["punch"]["peers"][0]["side"], "gateway");
        // A helper from before the punch block: nothing changes.
        let mut old = serde_json::json!({"network": {"counters": {"dcutr_successes": 1}}});
        merge_punch(&mut old, "gateway", None);
        assert!(old["network"].get("punch").is_none());
    }

    #[test]
    fn export_includes_punch_section() {
        let st = |side: &str, p: serde_json::Value| (side.to_string(), Some(serde_json::json!({"network": {"punch": p}})));
        let (a, b) = (st("provider", punch_side("12D3KooWPeerA", 1_797_781_787_000, "started", 2, 0, "/ip4/49.36.1.2/tcp/4111")), st("gateway", punch_side("12D3KooWPeerB", 1_797_781_790_000, "answered", 0, 1, "/ip4/49.36.1.2/tcp/4112")));
        let text = punch_section_text(&[(a.0.as_str(), a.1), (b.0.as_str(), b.1), ("other", None)]);
        assert!(text.starts_with("──── hole punches ────\n"), "{text}");
        assert!(text.contains("provider: worked 2 (QUIC v4 0, QUIC v6 0, TCP 2, other 0), failed 0; started 1, answered 0"), "{text}");
        assert!(text.contains("gateway: worked 0 (QUIC v4 0, QUIC v6 0, TCP 0, other 0), failed 1 (timed_out 1); started 0, answered 1"), "{text}");
        assert!(text.contains("    /ip4/49.36.1.2/tcp/4111 · tcp v4 · age unknown · unknown"), "{text}");
        assert!(text.contains("2026-12-20T15:49:47.000Z peer 12D3KooWPeerA · started · direct over tcp · 3 rounds"), "{text}");
        assert!(text.contains("peer 12D3KooWPeerB · answered · relay, reason timed_out · 3 rounds"), "{text}");
        assert!(text.contains("    the peer offered:  /ip4/203.0.113.7/tcp/4111"), "the peer's addresses go to the file: {text}");
        assert!(text.contains("    tried: /ip4/203.0.113.7/tcp/4111 timed_out"), "{text}");
        assert!(text.contains("other: no hole-punch data"), "{text}");
        assert!(!text.contains("fresh QUIC"), "nothing of work item B from helpers without it: {text}");
        // Work item B's block and the punch's decision, from a helper that has them.
        let mut p = punch_side("12D3KooWPeerC", 1_797_781_790_000, "started", 0, 1, "/ip4/49.36.1.2/tcp/4111");
        p["peers"][0]["fresh_quic"] = serde_json::json!("limited:per_minute");
        p["fresh_quic"] = serde_json::json!({"limits": {"per_minute": 4, "per_hour": 24}, "last_minute": 4, "last_hour": 9, "open": false, "held": false,
            "recent": [{"age_s": 1, "trigger": "relayed_inbound", "result": "limited", "why": "per_minute", "next_allowed_in_s": 12}], "counters": {}});
        let text = punch_section_text(&[("provider", Some(serde_json::json!({"network": {"punch": p}})))]);
        assert!(text.contains("  fresh QUIC address: 4 dials in the last minute, 9 in the last hour (at most 4 and 24); latest limited:per_minute\n"), "{text}");
        assert!(!text.contains("TCP repairs"), "nothing of work item D from a helper without it: {text}");
        assert!(text.contains("· relay, reason timed_out · 3 rounds · fresh QUIC address limited:per_minute\n"), "{text}");
        // Work item D's block.
        let mut p = punch_side("12D3KooWPeerD", 1_797_781_790_000, "started", 0, 1, "/ip4/49.36.1.2/tcp/4111");
        p["tcp_repair"] = serde_json::json!({"home": {"peer_id": "12D3KooWHome", "listening": false, "state": "waiting_lock", "why": "closed_here", "restore_in_s": 28},
            "counters": {"restores_ok": 2, "duplicates_closed": 1}, "guard": {"refused_locked": 3, "refused_busy": 1}, "pairs": 4});
        let text = punch_section_text(&[("gateway", Some(serde_json::json!({"network": {"punch": p}})))]);
        assert!(text.contains("  TCP repairs: home connection not from the listening port, waiting_lock (closed_here), again in 28 s; restored 2, duplicates closed 1, punch dials refused (pair busy or locked) 4\n"), "{text}");
        assert!(!text.contains("IPv6 ("), "nothing of work item F from a helper without it: {text}");
        // Work item F's block: this device's own addresses only (the file's header says it holds addresses).
        let mut p = punch_side("12D3KooWPeerE", 1_797_781_790_000, "started", 1, 0, "/ip4/49.36.1.2/tcp/4111");
        p["ipv6"] = serde_json::json!({"rule": "temporary_only", "state": "announcing", "announced": ["2001:4860:4860:9e97:3c1a:9d2e:7f40:1b8c"], "withheld": 1});
        let text = punch_section_text(&[("provider", Some(serde_json::json!({"network": {"punch": p}})))]);
        assert!(text.contains("  IPv6 (temporary_only): announcing; announced 2001:4860:4860:9e97:3c1a:9d2e:7f40:1b8c; held back 1\n"), "{text}");
        p["ipv6"] = serde_json::json!({"rule": "temporary_only", "state": "no_temporary_address", "announced": [], "withheld": 2});
        let text = punch_section_text(&[("gateway", Some(serde_json::json!({"network": {"punch": p}})))]);
        assert!(text.contains("  IPv6 (temporary_only): no_temporary_address; announced none; held back 2\n"), "{text}");
        let src = include_str!("main.rs");
        let export = &src[src.find("\nfn export_logs(").unwrap()..];
        assert!(export[..export.find("\n}\n").unwrap()].contains("text.push_str(&punch_section_text(&sides));"));
    }

    /// Work item G (21 Dec 2026): the file also says which switches were in force, what the router
    /// verdicts rest on, each peer's retried procedure, the addresses held back, the TCP guard's
    /// counters and more of each punch, so a file made long after a failure still explains it.
    #[test]
    fn export_names_switches_router_retries_and_held_back() {
        let mut p = punch_side("12D3KooWPeerG", 1_797_781_790_000, "started", 0, 1, "/ip4/49.36.1.2/tcp/4111");
        p["switches"]["built"] = serde_json::json!(["address_book", "fresh_quic", "retry", "tcp_repair", "router_probe", "ipv6"]);
        p["switches"]["legacy"] = serde_json::json!(false);
        p["switches"]["retry"] = serde_json::json!(false);
        p["router"] = serde_json::json!({"udp_mapping": "same_port", "tcp_mapping": "unknown", "servers": 2,
            "udp": {"measurements": 2, "last": {"result": "same_port", "servers": 2, "port_kept": true, "age_s": 40}},
            "tcp": {"measurements": 0, "pending": "per_destination"}, "ipv6": "no_nat", "verdict_changes": 1});
        p["fresh_quic"] = serde_json::json!({"limits": {"per_minute": 4, "per_hour": 24}, "last_minute": 1, "last_hour": 3, "open": false, "held": false, "recent": [],
            "counters": {"dialled": 5, "skipped": 7, "limited": 1, "observed": 4, "failed": 0, "refused": 0, "shed": 1, "no_answer": 0, "companions": 2}});
        p["tcp_repair"] = serde_json::json!({"counters": {"restores_ok": 1}, "guard": {"refused_already_connected": 0, "refused_busy": 1, "refused_locked": 3, "refused_by_system": 0, "own_dials": 2, "ports_moved": 1, "order_first": 1, "order_waited": 4}, "pairs": 1});
        p["retry"] = serde_json::json!({"counters": {"rounds_started": 14, "rounds_direct": 9, "rounds_failed": 4, "rounds_abandoned": 1, "extra_rounds": 2, "stopped": 0,
            "empty_paused": 1, "empty_released": 1, "router_stopped": 0, "router_released": 0, "not_started": {"no_live_addr_here": 3}},
            "peers": [{"peer_id": "12D3KooWPeerG", "side": "starts", "state": "waiting", "try": 3, "next_try_in_s": 45, "why": "backoff", "rounds_last_hour": 3, "failed_last_hour": 2, "last_use_s_ago": 12, "relayed": 1},
                      {"peer_id": "12D3KooWPeerH", "side": "answers", "state": "waiting", "try": 1, "why": "peer_starts", "rounds_last_hour": 0, "failed_last_hour": 0, "relayed": 1}]});
        p["withheld"] = serde_json::json!([{"addr": "/ip4/49.36.1.2/tcp/52311", "why": "new_port_socket", "age_s": 40, "socket": "new_port"}, {"addr": "/ip4/49.36.1.2/tcp/4111", "why": "stale", "age_s": null, "socket": "listening:4111"}]);
        p["peers"][0]["try"] = serde_json::json!(3);
        p["peers"][0]["next_try_in_s"] = serde_json::json!(45);
        p["peers"][0]["next_try_why"] = serde_json::json!("backoff");
        p["peers"][0]["tcp_lock_s"] = serde_json::json!(20);
        p["peers"][0]["tcp_order"] = serde_json::json!("waited:no_unanswered_syn,first:unanswered_syn_3s");
        p["peers"][0]["router"] = serde_json::json!("same_port/unknown");
        p["peers"][0]["offered_here_notes"] = serde_json::json!([{"age_s": 12, "live": "live", "source": "bootstrap"}]);
        let text = punch_section_text(&[("provider", Some(serde_json::json!({"network": {"punch": p}})))]);
        for line in [
            "  switches: legacy off · address_book on · fresh_quic on · retry off · tcp_repair on · router_probe on · ipv6 on · built address_book, fresh_quic, retry, tcp_repair, router_probe, ipv6\n",
            "  router (IPv4): UDP same_port (2 agreeing, last same_port from 2 servers 40 s ago, port kept yes) · TCP unknown (1 pending per_destination) · IPv6 no_nat · verdict changes 1\n",
            "  fresh QUIC counters: dialled 5, observed 4, refused 0, shed 1, failed 0, no answer 0, skipped 7, limited 1, companions 2\n",
            "  TCP guard: already connected 0, busy 1, locked 3, refused by the system 0, own dials 2, ports moved 1, punch order: at once 1, waited 4\n",
            "  retries: rounds 14 (direct 9, failed 4, abandoned 1), extra rounds 2, stopped 0, paused after empty rounds 1 (released 1), router stops 0 (released 0), not started: no_live_addr_here 3\n",
            "    peer 12D3KooWPeerG · starts · waiting · try 3 · next in 45 s (backoff) · last hour 3 rounds, 2 failed · last used 12 s ago\n",
            "    peer 12D3KooWPeerH · answers · waiting · try 1 · peer_starts · last hour 0 rounds, 0 failed\n",
            "  held back (2): /ip4/49.36.1.2/tcp/52311 (new_port_socket, 40 s old, new_port), /ip4/49.36.1.2/tcp/4111 (stale, age unknown, listening:4111)\n",
            "· relay, reason timed_out · 3 rounds · try 3 · next try in 45 s (backoff) · port free in 20 s · TCP order waited:no_unanswered_syn,first:unanswered_syn_3s · router same_port/unknown\n",
            "    this side offered: /ip4/49.36.1.2/tcp/4111 (12 s old, live, bootstrap)\n",
        ] {
            assert!(text.contains(line), "missing {line:?} in:\n{text}");
        }
        // A helper whose router block is phase 0's (E off): the two mappings only.
        let plain = punch_section_text(&[("gateway", Some(serde_json::json!({"network": {"punch": punch_side("P", 1, "answered", 1, 0, "/ip4/49.36.1.2/tcp/4112")}})))]);
        assert!(plain.contains("  router (IPv4): UDP unknown · TCP unknown\n"), "{plain}");
        assert!(!plain.contains("retries:") && !plain.contains("held back (") && !plain.contains("TCP guard"), "{plain}");
    }

    #[test]
    fn each_network_setting_adds_exactly_its_flag() {
        let id = std::path::Path::new("/x/k");
        let pv = |s: &Settings| added(role_args(Helper::Provider, id, s), todays_role_args("/x/k", 4111, 9464));
        let gw = |s: &Settings| added(role_args(Helper::Gateway, id, s), todays_role_args("/x/k", 4112, 9465));
        let with = |f: &dyn Fn(&mut Settings)| { let mut s = Settings::default(); f(&mut s); s };

        let s = with(&|s| s.connection_reversal = true);
        assert_eq!(pv(&s), ["--connection-reversal"]);
        assert_eq!(gw(&s), ["--connection-reversal"]);

        let s = with(&|s| s.listen_extra = vec!["/ip6/::/tcp/4200".into(), " ".into()]);
        assert_eq!(pv(&s), ["--listen", "/ip6/::/tcp/4200"]);
        assert!(gw(&s).is_empty(), "sharing only");
        // Work item F listens on /ip6/::/tcp/4111 itself: an extra saved before isn't given twice.
        let s = with(&|s| s.listen_extra = vec!["/ip6/::/tcp/4111".into(), "/ip6/::/udp/4111/quic-v1".into()]);
        assert!(pv(&s).is_empty(), "{:?}", pv(&s));
        let mut off = s.clone();
        off.punch.ipv6 = false;
        assert_eq!(
            added(role_args(Helper::Provider, id, &off), todays_role_args_v4_only("/x/k", 4111, 9464)),
            ["--listen", "/ip6/::/tcp/4111", "--listen", "/ip6/::/udp/4111/quic-v1", "--punch-ipv6", "off"],
            "with F off the extras are what listens on IPv6, as before"
        );

        let s = with(&|s| s.pcp_gateway = "fe80::1".into());
        assert_eq!(pv(&s), ["--pcp-gateway", "fe80::1"]);
        assert!(gw(&s).is_empty(), "sharing only");

        let s = with(&|s| s.reannounce_secs = 60);
        assert_eq!(reannounce_args(&s), ["--reannounce-secs", "60"]);
        assert!(pv(&s).is_empty() && gw(&s).is_empty(), "a provide flag, not a global one");
        assert_eq!(strings(restart_args(Helper::Provider, &s)).last().map(String::as_str), Some("60"));
        assert_eq!(restart_args(Helper::Gateway, &s), restart_args(Helper::Gateway, &Settings::default()));

        let mut s = with(&|s| s.lan_discovery = false);
        assert_eq!(pv(&s), ["--no-mdns"]);
        assert_eq!(gw(&s), ["--no-mdns"]);
        s.lan_discovery = true;
        assert!(pv(&s).is_empty());

        // The private deployment's four: only with the public network off.
        let private = |s: &mut Settings| {
            s.network_id = "acme-internal".into();
            s.network_key_file = "/keys/a b/net.key".into();
            s.allow_peers_file = "/keys/allow.txt".into();
            s.allow_swarm_peers = true;
        };
        let s = with(&private);
        assert!(pv(&s).is_empty() && gw(&s).is_empty(), "kept but unused on the public network");
        let mut s = with(&private);
        s.public_network = false;
        let base = |port, status| {
            let mut b = todays_role_args("/x/k", port, status);
            let at = b.iter().position(|a| a == "--public-relays").unwrap();
            b[at + 1] = "off".into();
            b
        };
        let want = ["--network-id", "acme-internal", "--private-network-key-file", "/keys/a b/net.key", "--allow-peers-file", "/keys/allow.txt", "--allow-swarm-peers"];
        assert_eq!(added(role_args(Helper::Provider, id, &s), base(4111, 9464)), want, "a path with a space stays one argument");
        assert_eq!(added(role_args(Helper::Gateway, id, &s), base(4112, 9465)), want);
        // The rig one-shot gets the name and key, not the allowlists.
        let one = strings(oneshot_network_args(&s));
        assert_eq!(one[one.len() - 4..], ["--network-id", "acme-internal", "--private-network-key-file", "/keys/a b/net.key"]);
        assert!(!one.iter().any(|a| a.starts_with("--allow")));
        // Each alone.
        let mut only = Settings { public_network: false, ..Settings::default() };
        only.allow_swarm_peers = true;
        assert_eq!(added(role_args(Helper::Gateway, id, &only), base(4112, 9465)), ["--allow-swarm-peers"]);
    }

    #[test]
    fn openhydra_relays_off_adds_its_flag_on_the_public_network_only() {
        let id = std::path::Path::new("/x/k");
        let off = Settings { openhydra_relays: false, ..Settings::default() };
        assert_eq!(added(role_args(Helper::Provider, id, &off), todays_role_args("/x/k", 4111, 9464)), ["--no-openhydra-relays"]);
        assert_eq!(added(role_args(Helper::Gateway, id, &off), todays_role_args("/x/k", 4112, 9465)), ["--no-openhydra-relays"]);
        assert_eq!(strings(oneshot_network_args(&off)).last().map(String::as_str), Some("--no-openhydra-relays"));
        let private = Settings { public_network: false, ..off.clone() };
        assert!(!strings(role_args(Helper::Gateway, id, &private)).contains(&"--no-openhydra-relays".to_string()), "a private deployment is fenced already");
        assert!(strings(role_args(Helper::Gateway, id, &Settings::default())).iter().all(|a| a != "--no-openhydra-relays"));
        let old: Settings = serde_json::from_str(r#"{"gateway_port":16527}"#).unwrap();
        assert!(old.openhydra_relays, "an old file keeps using them");
        // Turning them off asks nothing (it narrows); turning them back on is confirmed.
        assert!(settings_widening(&Settings::default(), &off).is_empty());
        assert_eq!(settings_widening(&off, &Settings::default()).len(), 1);
        // And the running helpers wait for a restart.
        static SLOT: AtomicU32 = AtomicU32::new(0);
        let mut role = Role::new(&SLOT);
        role.status.running = true;
        role.started_args = Some(restart_args(Helper::Gateway, &Settings::default()));
        assert!(started_with_other_args(&role, &restart_args(Helper::Gateway, &off)));
    }

    #[test]
    fn the_bootstrap_check_dials_the_saved_list_with_each_address_its_own_argument() {
        let own = "/ip4/198.51.100.7/tcp/4001/p2p/12D3KooWJiDwh7X73f87VGyh9dHnyAMsXow93hKiw4K7m1g3uEWr".to_string();
        let oh = "/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb".to_string();
        let s = Settings { bootstraps: vec![own.clone(), oh.clone()], ..Settings::default() };
        let (dial, skip) = bootstrap_check_plan(&s);
        assert!(dial.contains(&own) && dial.contains(&oh) && skip.is_empty(), "public network: every one");
        let args = strings(bootstrap_check_args(&s, &dial));
        assert_eq!(args[..4], ["check-bootstraps", "--within-secs", "5", "--"]);
        assert_eq!(args[4..], dial[..]);
        // A private deployment: OpenHydra's own aren't dialled; its key is used.
        let p = Settings { public_network: false, network_key_file: "/k/net.key".into(), ..s.clone() };
        let (dial, skip) = bootstrap_check_plan(&p);
        assert!(openhydra_agent::is_openhydra_bootstrap(&oh));
        assert_eq!(dial, vec![own.clone()]);
        assert_eq!((skip[0].address.as_str(), skip[0].status.as_str()), (oh.as_str(), "not_used"));
        assert_eq!(strings(bootstrap_check_args(&p, &dial))[..3], ["--private-network-key-file", "/k/net.key", "check-bootstraps"]);
        // The agent's answer reads as rows.
        let rows: Vec<BootstrapCheckRow> = serde_json::from_str(r#"[{"address":"/a","status":"answered","ms":120,"detail":null}]"#).unwrap();
        assert_eq!((rows[0].status.as_str(), rows[0].ms, rows[0].built_in), ("answered", 120, false));
    }

    #[cfg(unix)]
    #[test]
    fn a_check_that_runs_too_long_is_stopped() {
        let mut c = std::process::Command::new("sleep");
        c.arg("5");
        let t = std::time::Instant::now();
        assert_eq!(output_within(c, std::time::Duration::from_millis(300)).unwrap_err(), "The check took too long and was stopped");
        assert!(t.elapsed() < std::time::Duration::from_secs(2));
        let mut c = std::process::Command::new("echo");
        c.arg("[]");
        let (st, out, _) = output_within(c, std::time::Duration::from_secs(5)).unwrap();
        assert!(st.success() && out.trim() == "[]");
    }

    #[test]
    fn network_settings_validation() {
        let ok = Settings {
            network_id: "acme.internal_2-b".into(),
            listen_extra: vec!["/ip6/::/tcp/4111".into(), "/ip6/::/udp/4111/quic-v1".into(), "/ip4/192.168.1.5/tcp/4200".into()],
            pcp_gateway: "192.168.1.1".into(),
            connection_reversal: true,
            reannounce_secs: 60,
            ..Settings::default()
        };
        validate_settings(&ok).unwrap();
        let err = |f: &dyn Fn(&mut Settings)| { let mut s = ok.clone(); f(&mut s); validate_settings(&s).unwrap_err() };
        for bad in ["--allow-peers-file", "-x", "has space", "a/b", &"n".repeat(65), "ünï"] {
            assert!(err(&|s| s.network_id = bad.into()).starts_with("network name: "), "{bad}");
        }
        assert_eq!(err(&|s| s.listen_extra = vec!["/ip4/0.0.0.0/tcp/5000".into(); 9]), "at most 8 extra listen addresses");
        for bad in ["--listen", "/ip4/0.0.0.0/tcp/4111 --peer-relay", "/dns4/x.example/tcp/4111", "/ip4/1.2.3.4/tcp/4111/p2p/12D3KooWJiDwh7X73f87VGyh9dHnyAMsXow93hKiw4K7m1g3uEWr", "/ip4/1.2.3.4/udp/4111", "/ip4/1.2.3.4"] {
            assert!(err(&|s| s.listen_extra = vec![bad.into()]).starts_with("listen address isn't like"), "{bad}");
        }
        for bad in ["/ip4/0.0.0.0/tcp/80", "/ip4/0.0.0.0/tcp/4112", "/ip4/0.0.0.0/tcp/9464", "/ip4/0.0.0.0/udp/9465/quic-v1", "/ip4/0.0.0.0/tcp/16527", "/ip4/0.0.0.0/tcp/0"] {
            assert!(err(&|s| s.listen_extra = vec![bad.into()]).starts_with("listen address port must be"), "{bad}");
        }
        assert!(err(&|s| s.listen_extra = vec!["/ip4/0.0.0.0/tcp/4111".into()]).starts_with("listen address is listed twice"));
        assert!(err(&|s| s.listen_extra = vec!["/ip6/::/tcp/4111".into(), " /ip6/::/tcp/4111".into()]).starts_with("listen address is listed twice"));
        for bad in ["router", "0.0.0.0", "::", "224.0.0.1", "--pcp", "192.168.1.1 --x"] {
            assert_eq!(err(&|s| s.pcp_gateway = bad.into()), "router address must be an IP address like 192.168.1.1 or fe80::1", "{bad}");
        }
        for bad in [0, 29, 141, 100_000] {
            assert_eq!(err(&|s| s.reannounce_secs = bad), "re-announce interval must be 30–140 seconds");
        }
    }

    #[test]
    fn old_settings_files_load_the_network_defaults() {
        let s: Settings = serde_json::from_str(r#"{"gateway_port":16527,"search_url":"https://s.example/","lan_discovery":false}"#).unwrap();
        assert_eq!((s.network_id.as_str(), s.network_key_file.as_str(), s.allow_peers_file.as_str()), ("", "", ""));
        assert!(!s.allow_swarm_peers && !s.connection_reversal && s.listen_extra.is_empty() && s.pcp_gateway.is_empty());
        assert_eq!(s.reannounce_secs, 120);
        assert_eq!(s.search_url, "https://s.example/", "the retired field still loads");
        assert!(!s.lan_discovery);
        validate_settings(&s).unwrap();
    }

    #[test]
    fn save_keeps_the_files_and_the_retired_search_url() {
        let cur = Settings { network_key_file: "/k".into(), allow_peers_file: "/a".into(), search_url: "https://s.example/".into(), ..Settings::default() };
        let mut next = Settings { network_key_file: "/etc/passwd".into(), allow_peers_file: String::new(), search_url: "https://evil.example/".into(), lan_discovery: false, network_id: "n".into(), ..Settings::default() };
        keep_files_and_retired(&mut next, &cur);
        assert_eq!((next.network_key_file.as_str(), next.allow_peers_file.as_str(), next.search_url.as_str()), ("/k", "/a", "https://s.example/"));
        assert!(!next.lan_discovery, "local discovery is the page's to change now");
        assert_eq!(next.network_id, "n");
    }

    #[test]
    fn network_widening_is_confirmed() {
        let prev = Settings { lan_discovery: false, ..Settings::default() };
        let mut next = prev.clone();
        next.reannounce_secs = 60;
        next.network_id = "x".into();
        assert!(settings_widening(&prev, &next).is_empty(), "narrowing or neutral changes ask nothing");
        next.lan_discovery = true;
        next.connection_reversal = true;
        next.pcp_gateway = "192.168.1.1".into();
        next.listen_extra = vec!["/ip6/::/tcp/4111".into()];
        let w = settings_widening(&prev, &next);
        assert_eq!(w.len(), 4, "{w:?}");
        assert!(w[3].contains("/ip6/::/tcp/4111"));
        let fenced = Settings { public_network: false, allow_swarm_peers: true, ..Settings::default() };
        let open = Settings { allow_swarm_peers: false, ..fenced.clone() };
        assert_eq!(settings_widening(&fenced, &open).len(), 1);
        assert!(settings_widening(&open, &fenced).is_empty());
    }

    #[test]
    fn a_helper_waits_for_restart_only_when_its_flags_changed() {
        static SLOT: AtomicU32 = AtomicU32::new(0);
        let mut role = Role::new(&SLOT);
        let s = Settings::default();
        role.status.running = true;
        role.started_args = Some(restart_args(Helper::Provider, &s));
        assert!(!started_with_other_args(&role, &restart_args(Helper::Provider, &s)));
        let renamed = Settings { device_name: "x".into(), gateway_port: 20000, ..s.clone() };
        assert!(!started_with_other_args(&role, &restart_args(Helper::Provider, &renamed)), "not a network setting");
        for changed in [
            Settings { connection_reversal: true, ..s.clone() },
            Settings { reannounce_secs: 60, ..s.clone() },
            Settings { lan_discovery: false, ..s.clone() },
            Settings { bootstraps: vec!["/ip4/1.2.3.4/tcp/4001/p2p/12D3KooWJiDwh7X73f87VGyh9dHnyAMsXow93hKiw4K7m1g3uEWr".into()], ..s.clone() },
        ] {
            assert!(started_with_other_args(&role, &restart_args(Helper::Provider, &changed)), "{changed:?}");
        }
        let changed = restart_args(Helper::Provider, &Settings { connection_reversal: true, ..s.clone() });
        role.status.stopping = true;
        assert!(!started_with_other_args(&role, &changed), "finishing its last answers");
        role.status.stopping = false;
        role.status.running = false;
        assert!(!started_with_other_args(&role, &changed), "not running: it starts with the saved ones");
        // The public network switch, on the local API (sharing's flags differ only when this build
        // has bootstraps built in; `started_public_network` covers it either way).
        role.status.running = true;
        role.started_args = Some(restart_args(Helper::Gateway, &s));
        assert!(started_with_other_args(&role, &restart_args(Helper::Gateway, &Settings { public_network: false, ..s.clone() })));
        // Sharing-only settings don't touch the local API.
        let gw = restart_args(Helper::Gateway, &s);
        assert_eq!(gw, restart_args(Helper::Gateway, &Settings { pcp_gateway: "192.168.1.1".into(), reannounce_secs: 60, ..s.clone() }));
    }

    #[test]
    fn network_files_are_checked_and_never_overwritten() {
        let dir = std::env::temp_dir().join(format!("oh-netfiles-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let key = dir.join("net.key");
        let fp = write_new_network_key(&key).unwrap();
        assert_eq!(network_key_fingerprint(&key).unwrap(), fp);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&key).unwrap().permissions().mode() & 0o777, 0o600);
        }
        let before = std::fs::read(&key).unwrap();
        assert_eq!(write_new_network_key(&key).unwrap_err(), "a file is already there; choose another name");
        assert_eq!(std::fs::read(&key).unwrap(), before, "never replaced");
        let allow = dir.join("allow.txt");
        std::fs::write(&allow, "# ours\n12D3KooWJiDwh7X73f87VGyh9dHnyAMsXow93hKiw4K7m1g3uEWr\n").unwrap();
        assert_eq!(allow_peers_count(&allow).unwrap(), 1);
        assert!(network_key_fingerprint(&allow).unwrap_err().starts_with("That file isn't a private network key"));
        std::fs::write(&allow, "# nobody\n").unwrap();
        assert_eq!(allow_peers_count(&allow).unwrap_err(), "That file lists no peer ids");
        std::fs::write(&allow, "not a peer id\n").unwrap();
        assert!(allow_peers_count(&allow).unwrap_err().starts_with("That file isn't a list of peer ids"));
        let big = dir.join("big.key");
        std::fs::write(&big, vec![b'a'; 5000]).unwrap();
        assert!(network_key_fingerprint(&big).unwrap_err().starts_with("Couldn't read the file"));
        assert!(command_line_path(std::path::Path::new("relative/key")).is_err());
        assert!(command_line_path(&key).is_ok());
        // What network_files() reports.
        let s = Settings { network_key_file: key.to_string_lossy().into(), allow_peers_file: dir.join("gone.txt").to_string_lossy().into(), ..Settings::default() };
        let f = network_files_now(&s);
        assert_eq!(f.network_key.as_ref().unwrap().fingerprint.as_deref(), Some(fp.as_str()));
        assert!(f.allow_peers.as_ref().unwrap().error.as_deref().unwrap().starts_with("Couldn't read the file"));
        assert_eq!(network_files_now(&Settings::default()), NetworkFiles { network_key: None, allow_peers: None });
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn settings_widening_lists_new_reach_only() {
        let prev = Settings { bootstraps: vec!["/ip4/1.2.3.4/tcp/4001/p2p/12D3KooWa".into()], ..Settings::default() };
        assert!(settings_widening(&prev, &prev.clone()).is_empty());
        let mut next = prev.clone();
        next.device_name = "renamed".into();
        next.verbose_logs = !prev.verbose_logs;
        assert!(settings_widening(&prev, &next).is_empty(), "harmless changes ask nothing");
        next.bootstraps.push("/ip4/5.6.7.8/tcp/4001/p2p/12D3KooWb".into());
        next.engine_endpoint = "http://10.0.0.9:11434".into();
        next.search_url = "https://search.example/".into(); // retired: nothing to confirm
        next.peer_relay = true;
        next.audit_replay = true;
        let w = settings_widening(&prev, &next);
        assert_eq!(w.len(), 4, "{w:?}");
        // Removing a bootstrap or turning relay off narrows: nothing to confirm.
        let narrower = Settings { bootstraps: vec![], ..Settings::default() };
        assert!(settings_widening(&prev, &narrower).is_empty());
    }

    #[test]
    fn settings_validation_accepts_real_values_and_refuses_hostile_ones() {
        let ok = Settings {
            bootstraps: vec!["/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWJiDwh7X73f87VGyh9dHnyAMsXow93hKiw4K7m1g3uEWr".into(), "/dns4/bootstrap-us.openhydra.co/tcp/4001/p2p/12D3KooWNDk3cfXtqmCKn8vt8fz88xPQe78tqBBJ6rkfU3rn1pis".into()],
            engine_endpoint: "http://127.0.0.1:11434".into(),
            device_name: "Work laptop".into(),
            ..Settings::default()
        };
        validate_settings(&ok).unwrap();
        validate_settings(&Settings::default()).unwrap();
        let bad = |f: &dyn Fn(&mut Settings)| { let mut s = ok.clone(); f(&mut s); validate_settings(&s).is_err() };
        assert!(bad(&|s| s.bootstraps = vec!["not a multiaddr".into()]));
        assert!(bad(&|s| s.bootstraps = vec!["/ip4/1.2.3.4/tcp/4001".into()]), "needs a peer id");
        assert!(bad(&|s| s.bootstraps = vec!["/ip4/1.2.3.4/tcp/4001/p2p/x\";rm".into()]));
        assert!(bad(&|s| s.bootstraps = vec!["/ip4/127.0.0.1/tcp/4999/p2p/12D3KooWTestBootstrapPeer".into()]), "peer id must parse");
        assert!(bad(&|s| s.gateway_port = 80));
        assert!(bad(&|s| s.min_authenticity = "A9".into()));
        assert!(bad(&|s| s.engine_kind = "evil".into()));
        assert!(bad(&|s| s.engine_endpoint = "file:///etc/passwd".into()));
        assert!(bad(&|s| s.engine_endpoint = "javascript:alert(1)".into()));
        assert!(bad(&|s| s.device_name = "x\ny".into()));
        assert!(bad(&|s| s.device_name = "x".repeat(65)));
    }

    #[test]
    fn the_window_only_navigates_to_the_apps_own_pages() {
        let ok = |u: &str| navigation_allowed(&u.parse().unwrap());
        assert!(ok("tauri://localhost/index.html"));
        assert!(ok("http://tauri.localhost/"));
        assert!(ok("https://tauri.localhost/"));
        assert!(ok("about:blank"));
        for bad in ["https://evil.example/", "http://localhost:16527/", "tauri://evil/", "file:///etc/passwd", "javascript:alert(1)", "data:text/html,<b>x</b>"] {
            assert!(!ok(bad), "{bad}");
        }
    }

    #[test]
    fn strips_ansi_sgr_sequences() {
        let colored = "\u{1b}[2m2026-07-02\u{1b}[0m \u{1b}[32m INFO\u{1b}[0m announced";
        assert_eq!(strip_ansi(colored), "2026-07-02  INFO announced");
    }

    // ── M2.1 review fix #1: safe `.openhydra` file read ──

    fn file_url(p: &std::path::Path) -> url::Url {
        url::Url::from_file_path(p).unwrap()
    }

    #[test]
    fn read_card_file_reads_a_valid_openhydra_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("card.openhydra");
        std::fs::write(&p, r#"{"model_id":"x"}"#).unwrap();
        assert_eq!(read_card_file(&file_url(&p)).as_deref(), Some(r#"{"model_id":"x"}"#));
    }

    #[test]
    fn read_card_file_refuses_a_non_openhydra_extension() {
        // The user could point a `file:` open at any file; only a real `.openhydra` is read.
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("secret.txt");
        std::fs::write(&p, "sensitive").unwrap();
        assert_eq!(read_card_file(&file_url(&p)), None);
    }

    #[test]
    fn read_card_file_caps_the_read_size() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("huge.openhydra");
        std::fs::write(&p, vec![b'a'; (MAX_CARD_FILE_BYTES + 10) as usize]).unwrap();
        assert_eq!(read_card_file(&file_url(&p)), None, "oversize file refused");
    }

    #[cfg(unix)]
    #[test]
    fn read_card_file_refuses_a_symlink_to_a_non_card_target() {
        // A `.openhydra`-named symlink pointing at a sensitive file must be refused (canonicalize
        // resolves the link, then the extension check fails on the real target).
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("id_rsa"); // no .openhydra extension
        std::fs::write(&target, "PRIVATE KEY").unwrap();
        let link = dir.path().join("evil.openhydra");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert_eq!(read_card_file(&file_url(&link)), None);
    }

    #[test]
    fn card_text_from_url_never_reads_disk_for_a_non_file_scheme() {
        // An `openhydra:` URL is the magnet string verbatim — it must never touch the filesystem.
        let u: url::Url = "openhydra:card:sW5z".parse().unwrap();
        assert_eq!(card_text_from_url(&u), Some(("openhydra:card:sW5z".to_string(), card_arrivals::Source::Link)));
    }

    #[test]
    fn desktop_entry_quotes_exec_and_sets_fields() {
        // An AppImage path can contain spaces, so Exec must be quoted or the launcher breaks.
        let d = desktop_entry("/home/me/My Apps/OpenHydra.AppImage", "openhydra").unwrap();
        assert!(d.contains("Exec=\"/home/me/My Apps/OpenHydra.AppImage\" %U"));
        assert!(d.contains("MimeType=application/x-openhydra+json;x-scheme-handler/openhydra;"));
        assert!(d.contains("Name=OpenHydra"));
        assert!(d.contains("Icon=openhydra"));
        assert!(d.contains("Type=Application"));
        assert!(d.contains("Categories=Utility;Network;"));
        assert!(d.starts_with("[Desktop Entry]"));
    }

    #[test]
    fn desktop_entry_escapes_what_a_launcher_would_misread() {
        // A path with ", $, `, \ or % must reach the app intact (spec: backslash inside quotes,
        // doubled again for the string layer; % doubled), and a control character is refused.
        let d = desktop_entry(r#"/home/me/a"b$c`d\e%f.AppImage"#, "openhydra").unwrap();
        assert!(d.contains(r#"Exec="/home/me/a\\"b\\$c\\`d\\\\e%%f.AppImage" %U"#), "{d}");
        assert!(desktop_entry("/opt/OpenHydra.AppImage", "openhydra").unwrap().contains("Exec=/opt/OpenHydra.AppImage %U"), "a plain path, bare");
        assert!(desktop_entry("/home/me/a\nExec=evil", "openhydra").is_none());
        let x = card_mime_xml();
        assert!(x.contains(r#"<glob pattern="*.openhydra"/>"#) && x.contains(CARD_MIME));
    }

    #[cfg(unix)]
    #[test]
    fn the_data_folder_is_made_private_to_this_account() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join(".openhydra");
        std::fs::create_dir(&dir).unwrap();
        let set = |p: &std::path::Path, m: u32| std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
        let mode = |p: &std::path::Path| std::fs::symlink_metadata(p).unwrap().permissions().mode() & 0o7777;
        set(&dir, 0o755);
        std::fs::write(dir.join("sessions.json"), "{}").unwrap();
        set(&dir.join("sessions.json"), 0o644);
        std::fs::write(dir.join("tool"), "#!/bin/sh").unwrap();
        set(&dir.join("tool"), 0o755);
        std::fs::create_dir(dir.join("swarms")).unwrap();
        set(&dir.join("swarms"), 0o755);
        let outside = tmp.path().join("outside.txt");
        std::fs::write(&outside, "x").unwrap();
        set(&outside, 0o644);
        std::os::unix::fs::symlink(&outside, dir.join("link")).unwrap();

        make_private(&dir);
        assert_eq!(mode(&dir), 0o700);
        assert_eq!(mode(&dir.join("sessions.json")), 0o600);
        assert_eq!(mode(&dir.join("tool")), 0o700, "an executable stays executable for its owner");
        assert_eq!(mode(&dir.join("swarms")), 0o700);
        assert_eq!(mode(&outside), 0o644, "a symlink's target outside the folder is left alone");

        // A data folder that is a symlink to the real one: the real one is made private.
        let real = tmp.path().join("real-data");
        std::fs::create_dir(&real).unwrap();
        set(&real, 0o755);
        let linked = tmp.path().join(".openhydra-linked");
        std::os::unix::fs::symlink(&real, &linked).unwrap();
        make_private(&linked);
        assert_eq!(mode(&real), 0o700);
    }

    #[test]
    fn absorbs_the_agent_status_lines() {
        let mut s = RoleStatus::default();
        absorb_line(&mut s, "openhydra-agent: node up — libp2p=12D3KooWabc openhydra=7a13");
        absorb_line(
            &mut s,
            "openhydra-agent: auto-detected 3 engine(s): ollama(2 models) @ http://127.0.0.1:11434",
        );
        absorb_line(&mut s, "openhydra-agent: announced 6 model(s) from auto");
        absorb_line(&mut s, "INFO openhydra_network::event_loop: relay reservation accepted");
        absorb_line(&mut s, "openhydra-agent: re-announced 5 model(s)");
        assert_eq!(s.peer_id.as_deref(), Some("12D3KooWabc"));
        assert!(s.engines.as_deref().unwrap().starts_with("auto-detected 3 engine(s)"));
        assert_eq!(s.announced, Some(5)); // re-announce supersedes
        assert_eq!(s.relays, 1);
    }

    /// 12 Dec 2026, after the third Linux run: the share view is the provider's own only once its
    /// first announcement pass is done, which it says with its "serving inbound requests" line (in
    /// every case: something announced, nothing, paused). Until then the page says "starting".
    #[test]
    fn the_first_announcement_pass_is_known_from_the_serving_line() {
        let mut s = RoleStatus::default();
        absorb_line(&mut s, "openhydra-agent: node up — libp2p=12D3KooWabc openhydra=7a13");
        absorb_line(&mut s, "openhydra-agent: auto-detected 1 engine(s): ollama(1 model) @ http://127.0.0.1:11434");
        assert!(!s.listed, "not before the pass");
        absorb_line(&mut s, "openhydra-agent: sharing is closed for now (paused, held by a rule, or off at this hour): nothing is announced until it opens");
        assert!(!s.listed, "the first-announce line alone isn't the end of the pass");
        absorb_line(&mut s, "2026-12-12T15:19:55Z openhydra-agent: serving inbound requests, re-announcing every 120s (Ctrl-C to stop)");
        assert!(s.listed);
        // The agent says it so, after the first announcement (which publishes the share view).
        let agent = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../agent/src/main.rs")).unwrap();
        let serving = agent.find("\"openhydra-agent: serving inbound requests, re-announcing every").expect("the agent's line");
        let first = agent.find("provider.announce_models()").expect("the first announcement");
        assert!(first < serving, "the line comes after the first announcement pass");
        // The snapshot carries it beside the share view, read before the view is fetched.
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/main.rs")).unwrap();
        let body = &src[src.find("\nasync fn status_snapshot(").unwrap()..];
        let body = &body[..body.find("\n}\n").unwrap()];
        let read = body.find("r.status.listed").expect("listed is read");
        let fetch = body.find("\"/status/share\")").expect("the share view is fetched");
        assert!(read < fetch, "listed is read before the view is fetched");
        assert!(body.contains("base[\"share_known\"] = serde_json::json!(listed);"));
    }

    #[test]
    fn settings_default_and_roundtrip() {
        let d = Settings::default();
        assert_eq!(d.gateway_port, 16527);
        assert!(d.engine_autostart);
        assert!(!d.authenticity_checks, "authenticity checks are opt-in");
        assert!(!d.audit_replay, "replaying prompts for audits is opt-in on the desktop");
        assert!(d.tokenizer_downloads, "token-count checks download tokenizers by default");
        assert!(d.public_network, "the public network by default");
        assert_eq!(d.min_authenticity, "off");
        assert_eq!(gateway_floor("off"), None);
        assert_eq!(gateway_floor("A1"), Some("A1"));
        assert_eq!(gateway_floor("A2"), Some("A1"), "A2 can't be reached by this gateway: used as A1");
        let e = gateway_error(503, r#"{"error":{"message":"no provider of 'm' is verified at A1-reputation-redundant or above (1 found below it)","type":"no_provider","code":null}}"#);
        assert!(e.starts_with("gateway 503 no_provider: no provider of 'm' is verified at A1"), "{e}");
        assert_eq!(gateway_error(502, "not json"), "gateway 502 : not json");
        assert_eq!(gateway_floor("A9"), None, "an unknown value never reaches the gateway");
        let json = serde_json::to_string(&d).unwrap();
        let back: Settings = serde_json::from_str(&json).unwrap();
        assert_eq!(back.gateway_port, 16527);
        // Partial JSON (older config) still parses via serde(default).
        let partial: Settings = serde_json::from_str(r#"{"gateway_port": 9999}"#).unwrap();
        assert_eq!(partial.gateway_port, 9999);
        assert!(partial.bootstraps.is_empty());
    }

    /// A peer that asks a price (the gateway's 402 `payment_required`, U6, devnet test 23 Dec: it was
    /// a 502 the app showed as "gateway 502 upstream_error: provider: payment required: …"): still an
    /// error, said as where to fix it, then the peer's own reason.
    #[test]
    fn a_payment_refusal_says_where_to_open_a_channel() {
        // A peer that asks a price (the gateway's 402, U6): where to fix it, then the peer's reason.
        let refused = r#"{"error":{"message":"provider: payment required: the payment channel with this provider has 40 left; this request may cost up to 4000: top it up","type":"payment_required","code":null}}"#;
        assert_eq!(
            gateway_error(402, refused),
            "The peer that shares this model asks a price for it. Open a payment channel with it, or top up yours, in Wallet › Payment channels. The peer said: the payment channel with this provider has 40 left; this request may cost up to 4000: top it up"
        );
        let streamed = serde_json::json!({ "type": "payment_required", "message": "provider: payment required: open a payment channel with this provider to be served its priced models" });
        let ev = error_event(502, &streamed);
        assert_eq!((ev["kind"].as_str(), ev["code"].as_str()), (Some("error"), Some("payment_required")), "still an error, with its code");
        assert!(ev["message"].as_str().unwrap().starts_with("The peer that shares this model asks a price for it."), "{ev}");
        assert_eq!(payment_words(""), "The peer that shares this model asks a price for it. Open a payment channel with it, or top up yours, in Wallet › Payment channels.");
    }

    /// The actual "an update stopped my sharing" guard: a settings.json written by an OLD version
    /// (no sharing/resume/version fields) must parse WITHOUT losing the fields it does have, and the
    /// new fields must default sanely — never a wipe.
    #[test]
    fn old_settings_json_migrates_without_losing_state() {
        let old = r#"{"bootstraps":["/dns4/x/tcp/4001"],"gateway_port":16527,"engine_autostart":true,
            "search_url":"","verbose_logs":false,"device_name":"Asus",
            "shared_models":["qwen3-coder:30b-a3b-q8_0"]}"#;
        let s: Settings = serde_json::from_str(old).unwrap();
        // present fields survive the schema bump
        assert_eq!(s.shared_models, vec!["qwen3-coder:30b-a3b-q8_0"]);
        assert_eq!(s.device_name, "Asus");
        assert!(s.engine_autostart);
        assert!(!s.authenticity_checks, "an older config without the field loads as off");
        assert!(!s.audit_replay, "an older config without the field doesn't replay prompts");
        assert!(s.tokenizer_downloads, "an older config without the field checks token counts, as the agent does");
        assert!(s.public_network, "an older config without the field stays on the public network");
        assert_eq!(s.min_authenticity, "off", "an older config without the field uses any provider");
        // new fields default sanely (unknown at old-schema time)
        assert!(!s.sharing_enabled, "unknown sharing intent defaults off, not a spurious on");
        assert!(s.resume_on_launch, "resume defaults on");
        assert!(s.keep_awake, "keep-awake defaults on (while sharing and plugged in)");
        assert_eq!(s.share_paused_until_ms, None, "not paused");
        assert_eq!(s.schema_version, 1, "a pre-versioning file reads as v1 → load_settings migrates it up");
    }

    /// Sharing scheduler, stage 1: keep-awake holds only on mains power, only with the switch on,
    /// and only while sharing is open or this computer serves a private group it owns.
    #[test]
    fn keep_awake_only_on_mains_and_only_while_it_helps() {
        assert_eq!(pmset_on_mains("Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged"), Some(true));
        assert_eq!(pmset_on_mains("Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t24%; discharging"), Some(false));
        assert_eq!(pmset_on_mains("Now drawing from 'UPS Power'"), Some(false));
        assert_eq!(pmset_on_mains(""), None);
        assert_eq!(pmset_on_mains("pmset: something else"), None);
        // setting, sharing open, owns a group and runs, power
        assert!(keep_awake_wanted(true, true, false, Some(true)));
        assert!(keep_awake_wanted(true, false, true, Some(true)), "paused, but it owns a group members reach it for");
        assert!(!keep_awake_wanted(true, false, false, Some(true)), "paused or stopped: released");
        assert!(!keep_awake_wanted(true, true, true, Some(false)), "never on battery");
        assert!(!keep_awake_wanted(true, true, true, None), "power unknown: not held");
        assert!(!keep_awake_wanted(false, true, true, Some(true)), "switched off");
    }

    /// The tray says what sharing is doing, and the quit question counts the answers.
    #[test]
    fn the_tray_and_the_quit_question_say_what_is_happening() {
        let stats = |gate: &str, until: Option<u64>, in_flight: u64, quitting: bool| TrayStats {
            sharing: true, model: String::new(), served: 0, used: 0, gate: gate.into(), paused_until_ms: until, in_flight, quitting,
        };
        let now = 1_000_000_000;
        assert_eq!(tray_sharing_line(&stats("open", None, 0, false), now), None);
        assert_eq!(tray_sharing_line(&stats("open", None, 2, false), now).as_deref(), Some("Giving 2 answers"));
        assert_eq!(tray_sharing_line(&stats("paused", None, 0, false), now).as_deref(), Some("Paused until you resume"));
        assert_eq!(tray_sharing_line(&stats("paused", Some(now + 42 * 60_000), 0, false), now).as_deref(), Some("Paused · resumes in 42 min"));
        assert_eq!(tray_sharing_line(&stats("paused", Some(now + 3 * 3_600_000 + 60_000), 1, false), now).as_deref(), Some("Paused · resumes in 3 h 1 min · finishing 1 answer"));
        assert_eq!(tray_sharing_line(&stats("stopping", None, 2, false), now).as_deref(), Some("Stopping · finishing 2 answers"));
        assert_eq!(tray_sharing_line(&stats("stopping", None, 1, true), now).as_deref(), Some("Quitting when 1 answer finishes"));
        assert_eq!(tray_sharing_line(&stats("stopping", None, 3, true), now).as_deref(), Some("Quitting when 3 answers finish"));
        assert_eq!(tray_sharing_line(&TrayStats { sharing: false, ..stats("paused", None, 0, false) }, now), None, "not sharing: nothing to say");
        assert_eq!(fmt_in(now + 1, now), "in 1 min", "never 'in 0 min'");
        assert_eq!(fmt_in(now + 2 * 3_600_000, now), "in 2 h");
        assert!(quit_question(1).contains("1 answer to someone") && quit_question(1).contains("Quit when it finishes"));
        assert!(quit_question(4).contains("4 answers to people") && quit_question(4).contains("Quit when they finish"));
    }

    /// The schedule file: a missing one starts from the default (rules ticked for a new sharer,
    /// unticked for someone who already shares), a broken one is set aside and replaced, and a good
    /// one is left alone.
    #[test]
    fn a_missing_or_broken_schedule_starts_from_the_default() {
        use openhydra_agent::schedule::{Schedule, Week};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("schedule.json");
        let flag = AtomicBool::new(false);
        ensure_valid_schedule_at(&path, false, &flag);
        let new = Schedule::load(&path).unwrap().file;
        assert!(!new.enabled && new.week == Week::all('F'), "the week is not in force, and painted always on");
        assert!(new.rules.not_on_battery, "a new sharer never shares on battery");
        assert_eq!(new.rules.not_while_in_use, openhydra_agent::power::can_read_input(), "ticked where this computer can tell");
        assert_eq!(new.rules.quiet_minutes, 10);
        assert!(!flag.load(Ordering::Relaxed), "a first write isn't a reset");
        // Left alone once it exists.
        let mut mine = new.clone();
        mine.enabled = true;
        mine.week.mon = "OOOOOOOOFFFFFFFFFFFFFFFF".into();
        std::fs::write(&path, serde_json::to_string(&mine).unwrap()).unwrap();
        ensure_valid_schedule_at(&path, false, &flag);
        assert_eq!(Schedule::load(&path).unwrap().file, mine);
        // Broken: set aside, replaced, and said.
        std::fs::write(&path, "{ \"version\": 1, \"week\": ").unwrap();
        ensure_valid_schedule_at(&path, false, &flag);
        assert!(flag.load(Ordering::Relaxed));
        assert!(Schedule::load(&path).is_ok());
        assert!(dir.path().join("schedule.json.bad").exists(), "the broken file is kept for the user");
        // Someone who already shares keeps sharing as before the update.
        let path = dir.path().join("other.json");
        ensure_valid_schedule_at(&path, true, &flag);
        let old = Schedule::load(&path).unwrap().file;
        assert!(!old.rules.not_on_battery && !old.rules.not_while_in_use && !old.enabled);
    }

    /// The blocklist file holds peer ids only, whatever is asked: a line that isn't one would stop
    /// the agents at start.
    #[test]
    fn the_blocklist_file_holds_only_peer_ids() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("blocked-peers.txt");
        assert!(read_blocked_at(&path).is_empty(), "no file: nobody is blocked");
        let a = "12D3KooWEL5wYuCxhRzMfb4v3mUEV3sqCeiSRWzX3FBdmGafXwNo".to_string();
        let b = "12D3KooWGtZJcxPq43GQEV2FeQgp2CCnNZKwSioy8L33WtW9vThs".to_string();
        assert!(openhydra_agent::is_peer_id(&a) && openhydra_agent::is_peer_id(&b));
        write_blocked_at(&path, &[b.clone(), "not a peer id".into(), a.clone(), "rm -rf /".into()]).unwrap();
        assert_eq!(read_blocked_at(&path), vec![a.clone(), b.clone()], "sorted, and only the peer ids");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.lines().all(|l| l.starts_with('#') || openhydra_agent::is_peer_id(l)), "{text}");
        // Hand edits: comments, blanks, a duplicate and a bad line are tolerated on reading.
        std::fs::write(&path, format!("# mine\n\n{a}  # a neighbour\n{a}\nnonsense\n")).unwrap();
        assert_eq!(read_blocked_at(&path), vec![a]);
        // Places: only what the list can place is returned.
        let got = places_of(None, vec!["8.8.8.8".into(), "192.168.1.5".into(), "not an ip".into()]);
        assert_eq!(got.len(), 1);
        assert_eq!(got["8.8.8.8"].country, "US");
        assert_eq!(got["8.8.8.8"].continent.as_deref(), Some("NA"));
        assert_eq!(got["8.8.8.8"].city, None, "no city list: country level");
        // The city list: which month's file is asked for, and when one is due.
        assert_eq!(month_and_previous(1_796_092_966), ("2026-12".to_string(), "2026-11".to_string()));
        assert_eq!(month_and_previous(1_735_689_600), ("2025-01".to_string(), "2024-12".to_string()));
        assert_eq!(city_list_url("2026-12"), "https://download.db-ip.com/free/dbip-city-lite-2026-12.mmdb.gz");
        assert!(city_list_due(None, "2026-12"), "none yet: fetch");
        assert!(city_list_due(Some("2026-11"), "2026-12"), "a new month has begun");
        assert!(!city_list_due(Some("2026-12"), "2026-12"));
        assert!(!city_list_due(Some("2027-01"), "2026-12"), "a clock set back doesn't refetch");
        let mut s = Settings::default();
        assert!(s.city_locations && city_list_wanted(&s), "on by default on the public network");
        s.public_network = false;
        assert!(!city_list_wanted(&s), "never in a private deployment");
    }

    /// Against the real db-ip.com (by hand; it downloads about 59 MB):
    /// `cargo test the_real_city_list -- --ignored --nocapture`.
    #[test]
    fn prices_are_checked_tidied_and_a_bad_file_is_set_aside() {
        use openhydra_agent::prices::{ModelPrice, PriceFile};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("prices.json");
        // No file: no prices, and nothing is written by reading.
        assert!(read_prices_at(&path).models.is_empty());
        assert!(!path.exists());
        let mut f = PriceFile { version: 1, ..Default::default() };
        f.models.insert("qwen3:4b".into(), ModelPrice { in_per_mtok: "0.1".into(), out_per_mtok: "0.300".into() });
        f.models.insert("free-one".into(), ModelPrice { in_per_mtok: "0".into(), out_per_mtok: "0.00".into() });
        let saved = save_prices_at(&path, f.clone()).unwrap();
        assert_eq!(saved.models.len(), 1, "a free model is left out");
        assert_eq!(saved.models["qwen3:4b"], ModelPrice { in_per_mtok: "0.10".into(), out_per_mtok: "0.30".into() });
        assert_eq!(read_prices_at(&path), saved, "what was saved is what is read");
        // The provider reads the very file the app wrote.
        let book = openhydra_agent::prices::PriceBook::load(&path).unwrap();
        assert_eq!(book.price_of("qwen3:4b").unwrap().in_micros, 100_000);
        // A slip is refused and the file on disk is untouched.
        let mut bad = f.clone();
        bad.models.insert("x".into(), ModelPrice { in_per_mtok: "1e3".into(), out_per_mtok: "1".into() });
        assert!(save_prices_at(&path, bad).is_err());
        assert_eq!(read_prices_at(&path), saved);
        // An address the page of an earlier build still sends is taken and dropped, never written.
        let sent: PriceFile = serde_json::from_value(serde_json::json!({ "version": 1, "pay_to": "0x1234", "models": { "qwen3:4b": { "in_per_mtok": "0.1", "out_per_mtok": "0.3" } } })).unwrap();
        assert_eq!(save_prices_at(&path, sent).unwrap(), saved);
        assert!(!std::fs::read_to_string(&path).unwrap().contains("pay_to"));
        // A file an earlier build wrote with an address on Base, well formed or not, is read (not set
        // aside), the provider starts on it, and the next save drops the address.
        for old in ["\"0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913\"", "\"0x1234\""] {
            std::fs::write(&path, format!(r#"{{ "version": 1, "pay_to": {old}, "models": {{ "qwen3:4b": {{ "in_per_mtok": "0.10", "out_per_mtok": "0.30" }} }} }}"#)).unwrap();
            assert_eq!(usable_prices_at(&path), path);
            assert!(path.exists() && !dir.path().join("prices.json.bad").exists(), "pay_to {old}: not set aside");
            assert!(openhydra_agent::prices::Prices::start(path.clone()).is_ok(), "pay_to {old}: the provider starts");
            let read = read_prices_at(&path);
            assert_eq!(read, saved, "pay_to {old}: read as the same prices");
            save_prices_at(&path, read).unwrap();
            assert!(!std::fs::read_to_string(&path).unwrap().contains("pay_to"), "pay_to {old}: dropped by the save");
        }
        // A hand edit the provider couldn't start on is set aside, never passed to it.
        std::fs::write(&path, "{ not json").unwrap();
        assert_eq!(usable_prices_at(&path), path);
        assert!(!path.exists() && dir.path().join("prices.json.bad").exists());
        assert!(read_prices_at(&path).models.is_empty());
    }

    /// A blocking web client must never be made (and so dropped) on an async thread: dropping one
    /// there panics, which is how company logos failed in the first real-app test. A command
    /// written `#[tauri::command(async)] fn …` runs its body on such a thread, so none of them may
    /// reach for a web client directly; the ones that need one are `async fn`s that hand the work
    /// to `spawn_blocking`.
    #[test]
    fn no_command_run_on_an_async_thread_makes_a_blocking_web_client() {
        let src = include_str!("main.rs");
        let marker = "#[tauri::command(async)]\nfn ";
        let mut checked = 0;
        for (at, _) in src.match_indices(marker) {
            let body_from = at + marker.len();
            let name: String = src[body_from..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            let end = src[body_from..].find("\n}\n").map(|e| body_from + e).unwrap_or(src.len());
            let body = &src[body_from..end];
            for needle in ["download_client(", "gateway_client(", "ReqwestClient::", "reqwest::blocking"] {
                assert!(!body.contains(needle), "the command `{name}` runs on an async thread and uses {needle}: make it an async fn that calls spawn_blocking");
            }
            checked += 1;
        }
        assert!(checked > 20, "the scan found the commands ({checked})");
        // The logo command is the async kind, and does its work on a blocking thread.
        let at = src.find("async fn model_logos(").expect("model_logos is async");
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let spawn = body.find("spawn_blocking(move || {").expect("on a blocking thread");
        assert!(body.find("local_models()").unwrap() > spawn && body.find("logos_for(plan, may_fetch)").unwrap() > spawn && body.find("fetch_status(").unwrap() > spawn, "detection, locating and fetching all run on the blocking thread");
    }

    /// Finding A (live test 7 Dec): the commands that can wait (files, a lock, a program) don't run
    /// on the main thread, the tray reads the helpers' status on a worker thread, and the window
    /// keeps painting when covered.
    #[test]
    fn waiting_commands_and_the_tray_refresh_stay_off_the_main_thread() {
        let src = include_str!("main.rs");
        for name in [
            "start_gateway", "export_card", "identity_info", "open_gui", "cli_status", "device_hostname", "get_state",
            "read_share_policy", "ip_places", "export_logs", "connector_plan", "start_provider",
        ] {
            let sync = format!("#[tauri::command(async)]\nfn {name}(");
            let asynchronous = format!("async fn {name}(");
            assert!(src.contains(&sync) || src.contains(&asynchronous), "{name} runs on the main thread");
        }
        let at = src.find("fn refresh_tray_menu<").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("std::thread::spawn") && body.find("tray_stats(").unwrap() > body.find("std::thread::spawn").unwrap(), "{body}");
        assert!(src.contains(".background_throttling(tauri::utils::config::BackgroundThrottlingPolicy::Disabled)"));
    }

    #[test]
    fn a_window_too_big_for_the_screen_opens_as_large_as_fits() {
        // Fits: left alone.
        assert_eq!(size_that_fits((1100.0, 780.0), (1424.0, 852.0), (900.0, 500.0)), None);
        // A 1366 x 768 laptop with a taskbar: shorter, same width.
        assert_eq!(size_that_fits((1100.0, 780.0), (1350.0, 680.0), (900.0, 500.0)), Some((1100.0, 680.0)));
        // Narrower and shorter than asked, but never under the smallest size the app allows.
        assert_eq!(size_that_fits((1100.0, 780.0), (800.0, 400.0), (900.0, 500.0)), Some((900.0, 500.0)));
        // The config asks for the default this is sized for.
        let conf = include_str!("../tauri.conf.json");
        assert!(conf.contains("\"width\": 1100") && conf.contains("\"height\": 780"), "the default window size");
    }

    /// Finding A: a tray read that started earlier but answers later never replaces the menu of a
    /// later read (the click refresh and the 5-second loop both go through this).
    #[test]
    fn a_slow_tray_read_never_replaces_a_newer_menu() {
        let shown = std::sync::atomic::AtomicU64::new(0);
        assert!(tray_read_is_newest(&shown, 2), "read 2 answers first: shown");
        assert!(!tray_read_is_newest(&shown, 1), "read 1, started earlier, answers late: dropped");
        assert!(tray_read_is_newest(&shown, 3));
        let src = include_str!("main.rs");
        assert_eq!(src.matches(concat!("if tray_read_is_newest(", "&TRAY_SHOWN, seq) {")).count(), 2, "both tray refreshes check the order");
        assert!(!src.contains(concat!("run_on_main_thread(move || install_", "tray_menu(")), "no unchecked menu swap");
    }

    /// Contract 1 (finding C): the peers of both helpers, one row each, without the app's own.
    #[test]
    fn both_helpers_peers_are_merged_without_the_apps_own() {
        use serde_json::json;
        let own = vec!["OWN-PROV".to_string(), "OWN-GW".to_string()];
        let mut base = json!({ "network": { "peers": [
            { "peer_id": "OWN-GW", "tcp_direct": 1, "path": "direct" },
            { "peer_id": "A", "quic_direct_v4": 1, "tcp_relay": 0, "failure_streak": 0, "path": "direct", "direct_ips": ["1.2.3.4"], "rtt_ms": 40, "addrs": ["/ip4/1.2.3.4/udp/4001/quic-v1"] },
            { "peer_id": "B", "tcp_relay": 1, "path": "relay" },
        ] } });
        let gw = json!({ "peers": [
            { "peer_id": "OWN-PROV", "tcp_direct": 1, "path": "direct" },
            { "peer_id": "A", "quic_direct_v4": 0, "tcp_relay": 2, "failure_streak": 3, "path": "relay", "direct_ips": ["1.2.3.4", "5.6.7.8"], "rtt_ms": 25 },
            { "peer_id": "C", "quic_direct_v6": 1, "path": "direct", "direct_ips": ["2001:db8::1"] },
        ] });
        merge_peers(&mut base, "provider", Some((&gw, "gateway")), &own);
        let peers = base["network"]["peers"].as_array().unwrap();
        let ids: Vec<&str> = peers.iter().map(|p| p["peer_id"].as_str().unwrap()).collect();
        assert_eq!(ids, ["A", "B", "C"], "one row each, the app's own helpers left out");
        let a = &peers[0];
        assert_eq!(a["sides"], json!(["provider", "gateway"]));
        assert_eq!(a["direct_ips"], json!(["1.2.3.4", "5.6.7.8"]));
        assert_eq!(a["addrs"], json!(["/ip4/1.2.3.4/udp/4001/quic-v1"]));
        assert_eq!((a["quic_direct_v4"].as_u64(), a["tcp_relay"].as_u64(), a["failure_streak"].as_u64()), (Some(1), Some(2), Some(3)));
        assert_eq!(a["rtt_ms"], 25, "the lower round trip");
        assert_eq!(a["path"], "mixed", "worked out again from the merged counts");
        assert_eq!(peers[1]["sides"], json!(["provider"]));
        assert_eq!(peers[1]["path"], "relay");
        assert_eq!(peers[2]["sides"], json!(["gateway"]));
        // Only one helper running: its own peers, marked, without the app's ids.
        let mut solo = json!({ "network": { "peers": [{ "peer_id": "OWN-PROV" }, { "peer_id": "D", "path": "direct" }] } });
        merge_peers(&mut solo, "gateway", None, &own);
        assert_eq!(solo["network"]["peers"], json!([{ "peer_id": "D", "path": "direct", "sides": ["gateway"] }]));
        // No network block: left alone.
        let mut empty = json!({});
        merge_peers(&mut empty, "provider", Some((&gw, "gateway")), &own);
        assert_eq!(empty, json!({}));
    }

    /// Network map (18 Dec 2026): each relayed computer's relays are merged like its addresses; where
    /// others see this computer comes from the base helper, else the other; OpenHydra's servers from both.
    #[test]
    fn the_maps_status_fields_survive_the_merge() {
        use serde_json::json;
        let own: Vec<String> = Vec::new();
        let mut base = json!({ "network": { "openhydra_servers": ["S1"], "peers": [{ "peer_id": "B", "tcp_relay": 1, "path": "relay", "relayed_via": ["R1"] }] } });
        let gw = json!({ "openhydra_servers": ["S1", "S2"], "observed_addr": { "ip": "49.36.1.2", "servers": 1, "peers": 0 },
            "peers": [{ "peer_id": "B", "tcp_relay": 1, "path": "relay", "relayed_via": ["R1", "R2"] }] });
        merge_peers(&mut base, "provider", Some((&gw, "gateway")), &own);
        let net = &base["network"];
        assert_eq!(net["peers"][0]["relayed_via"], json!(["R1", "R2"]));
        assert_eq!(net["observed_addr"]["ip"], "49.36.1.2", "the base had none: the other helper's");
        assert_eq!(net["openhydra_servers"], json!(["S1", "S2"]));
        // The base's own reading wins; a base without the other helper keeps what it has.
        let mut base = json!({ "network": { "observed_addr": { "ip": "5.6.7.8", "servers": 2, "peers": 0 }, "peers": [] } });
        merge_peers(&mut base, "provider", Some((&gw, "gateway")), &own);
        assert_eq!(base["network"]["observed_addr"]["ip"], "5.6.7.8");
        let mut solo = json!({ "network": { "peers": [] } });
        merge_peers(&mut solo, "gateway", None, &own);
        assert!(solo["network"].get("observed_addr").is_none(), "nothing is made up");
    }

    /// Contract 2 (report D defect 7): a log export never replaces a file the Save dialog didn't ask
    /// about, and only saved exports (or files under ~/.openhydra) can be shown.
    #[test]
    fn log_exports_replace_only_confirmed_files_and_can_be_shown() {
        let dir = tempfile::tempdir().unwrap();
        let named = dir.path().join("OpenHydra logs 2026-12-07 at 09.41.05.txt");
        assert_eq!(log_file_target(&named), (named.clone(), true));
        let bare = dir.path().join("mylogs");
        assert_eq!(log_file_target(&bare), (dir.path().join("mylogs.txt"), false));
        write_log_file(&named, "one", true).unwrap();
        write_log_file(&named, "two", true).unwrap();
        assert_eq!(std::fs::read_to_string(&named).unwrap(), "two", "the dialog asked: replaced");
        let (unasked, confirmed) = log_file_target(&bare);
        write_log_file(&unasked, "first", confirmed).unwrap();
        assert!(write_log_file(&unasked, "second", confirmed).unwrap_err().contains("already there"));
        assert_eq!(std::fs::read_to_string(&unasked).unwrap(), "first", "never replaced unasked");
        let root = dir.path().join("dot-openhydra");
        assert!(may_reveal(&root.join("x.txt"), Some(&root), &[]));
        // A folder whose name only starts with the root's, as text, is not inside it.
        assert!(!may_reveal(&dir.path().join("dot-openhydra-evil").join("x.txt"), Some(&root), &[]));
        assert!(!may_reveal(&named, Some(&root), &[]));
        assert!(may_reveal(&named, Some(&root), std::slice::from_ref(&named)));
        assert!(may_reveal(&named, None, std::slice::from_ref(&named)) && !may_reveal(&unasked, None, std::slice::from_ref(&named)));
    }

    /// Contract 4 (left-over B1): a first share that confirms sharing records the agreement only
    /// after the native sheet; refused without either.
    #[test]
    fn a_first_share_records_the_agreement_only_after_the_sheet() {
        assert_eq!(sharing_agreement(true, None), Ok(false));
        assert_eq!(sharing_agreement(true, Some(true)), Ok(false), "already recorded: no write");
        assert_eq!(sharing_agreement(false, Some(true)), Ok(true));
        assert_eq!(sharing_agreement(false, Some(false)), Err(NOT_CONFIRMED.to_string()));
        assert_eq!(sharing_agreement(false, None), Err(NOT_CONFIRMED.to_string()), "the old order: confirm_sharing first");
        // In `start_provider`, the agreement is written after the sheet's Cancel has returned.
        let src = include_str!("main.rs");
        let at = src.find("fn start_provider(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let cancel = body.find("return Err(CANCELLED.into())").unwrap();
        let record = body.find("confirm_sharing_now(&state)").unwrap();
        assert!(body.find("confirm_global(").unwrap() < cancel && cancel < record && record < body.find("start_provider_now(state)").unwrap(), "{body}");
    }

    /// Every coding tool the Connect screen knows has a logo shipped with the app: a small WebP the
    /// page accepts, nothing fetched. An unknown kind has none.
    #[test]
    fn every_connect_tool_has_a_bundled_logo() {
        let kinds: Vec<&str> = openhydra_agent::connect::TOOLS.iter().map(|t| t.key).collect();
        assert_eq!(kinds.len(), TOOL_LOGOS.len(), "{kinds:?}");
        let mut total = 0;
        for kind in kinds {
            let l = tool_logo(kind).unwrap_or_else(|| panic!("{kind} has no logo"));
            let url = l.logo.unwrap_or_else(|| panic!("{kind}: not an image the app shows"));
            assert!(url.starts_with("data:image/webp;base64,"), "{kind}");
            let (_, _, bytes) = TOOL_LOGOS.iter().find(|(k, _, _)| *k == kind).unwrap();
            assert!(bytes.len() <= 2048, "{kind}: {} bytes", bytes.len());
            total += bytes.len();
        }
        assert!(total <= 6 * 1024, "{total}");
        assert_eq!(tool_logo("claude").unwrap().company, "Claude Code");
        assert_eq!(tool_logo("codex").unwrap().company, "Codex");
        for kind in ["", "../etc", "Anthropic", "openai", "gemini"] {
            assert!(tool_logo(kind).is_none(), "{kind}");
        }
        // The engines' logos (18 Dec 2026): one for every engine the Engines screen names, asked
        // for as `engine:<id>`, small, and never under a tool's kind or the other way round.
        let page = include_str!("../../ui/app/s-engines.js");
        for (id, name, bytes) in ENGINE_LOGOS {
            assert!(page.contains(&format!("{{ id: \"{id}\", n: \"{name}\"")), "{id}: the Engines screen's id and name");
            let l = tool_logo(&format!("engine:{id}")).unwrap_or_else(|| panic!("{id} has no logo"));
            assert!(l.logo.unwrap().starts_with("data:image/webp;base64,"), "{id}");
            assert_eq!(l.company, *name);
            assert!(bytes.len() <= 2048, "{id}: {} bytes", bytes.len());
            assert!(tool_logo(id).is_none(), "{id}: an engine isn't a coding tool");
        }
        assert_eq!(page.matches("{ id: \"").count(), ENGINE_LOGOS.len(), "every engine on the screen has a logo");
        assert!(ENGINE_LOGOS.iter().map(|(_, _, b)| b.len()).sum::<usize>() <= 6 * 1024);
        for kind in ["engine:", "engine:claude", "engine:../etc", "engine:engine:ollama"] {
            assert!(tool_logo(kind).is_none(), "{kind}");
        }
        // The command answers from these alone (no state, no setting, no network).
        let got = tool_logos(vec!["pi".into(), "nope".into()]).unwrap();
        assert_eq!(got.keys().collect::<Vec<_>>(), ["pi"]);
    }

    #[test]
    fn the_price_cap_setting_is_checked() {
        let mut s = Settings::default();
        assert!(validate_settings(&s).is_ok(), "no cap by default");
        s.max_price_per_mtok = "2.50".into();
        assert!(validate_settings(&s).is_ok());
        s.max_price_per_mtok = "-1".into();
        assert!(validate_settings(&s).unwrap_err().contains("most you'd pay"));
    }

    #[test]
    #[ignore = "downloads the city list from db-ip.com"]
    fn the_real_city_list_is_fetched_unpacked_and_opens() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("geo").join("dbip-city-lite.mmdb");
        let (this, prev) = month_and_previous(unix_ms() / 1000);
        let started = std::time::Instant::now();
        let db = fetch_city_list(&city_list_url(&this), &dest).or_else(|e| {
            eprintln!("this month's list: {e}; trying last month's");
            fetch_city_list(&city_list_url(&prev), &dest)
        });
        let db = db.unwrap();
        eprintln!("fetched the list of {} in {:.0} s: {} bytes", db.month, started.elapsed().as_secs_f64(), std::fs::metadata(&dest).unwrap().len());
        assert!(!dest.with_extension("mmdb.part").exists(), "no half file is left");
        let got = places_of(Some(&db), vec!["8.8.8.8".into()]);
        assert_eq!(got["8.8.8.8"].city.as_deref(), Some("Mountain View"));
        // A month that doesn't exist: an error, and the list in place is untouched.
        let before = std::fs::metadata(&dest).unwrap().len();
        let e = fetch_city_list(&city_list_url("1999-01"), &dest).err().unwrap();
        eprintln!("a missing month says: {e}");
        assert_eq!(std::fs::metadata(&dest).unwrap().len(), before);
    }

    /// A provider asked to stop that then exits is a stop, not a crash; one that exits unasked is.
    #[test]
    fn a_requested_stop_is_not_reported_as_a_crash() {
        static SLOT: AtomicU32 = AtomicU32::new(0);
        let exits = || crate::proc::command(if cfg!(windows) { "cmd" } else { "true" }).args(if cfg!(windows) { &["/C", "exit 0"][..] } else { &[][..] }).spawn().unwrap();
        let wait = |role: &mut Role| {
            for _ in 0..200 {
                role.reap();
                if !role.status.running {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("the child never exited");
        };
        let mut role = Role::new(&SLOT);
        role.child = Some(exits());
        role.status.running = true;
        role.status.stopping = true;
        wait(&mut role);
        assert_eq!(role.status.exited, None, "asked to stop: no crash note");
        assert!(!role.status.stopping);
        role.child = Some(exits());
        role.status.running = true;
        wait(&mut role);
        assert!(role.status.exited.as_deref().is_some_and(|e| e.starts_with("exited:")), "unasked: reported");
    }

    /// Sharing intent round-trips: once set, it persists so a restart can resume it.
    #[test]
    fn sharing_intent_round_trips() {
        let mut s = Settings::default();
        assert!(!s.sharing_enabled);
        assert_eq!(s.schema_version, SCHEMA_VERSION); // a fresh install writes the current version
        s.sharing_enabled = true;
        s.shared_models = vec!["llama3.1:8b".into()];
        let back: Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert!(back.sharing_enabled, "sharing intent survives a save/load");
        assert_eq!(back.shared_models, vec!["llama3.1:8b"]);
    }

    // ── M3: share-policy migration + mirror ──
    use openhydra_agent::{ShareMode, SharePolicy};

    #[test]
    fn migrate_empty_legacy_list_writes_share_all() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        migrate_share_policy_if_absent(&path, &[]);
        assert_eq!(SharePolicy::load(&path).unwrap().mode, ShareMode::All);
    }

    #[test]
    fn migrate_non_empty_legacy_list_writes_explicit_list() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        migrate_share_policy_if_absent(&path, &["qwen3.8:27b-q8_0".into(), "tinyllama:latest".into()]);
        let p = SharePolicy::load(&path).unwrap();
        assert_eq!(p.mode, ShareMode::List);
        assert!(p.is_shared("qwen3.8:27b-q8_0") && p.is_shared("tinyllama:latest"));
    }

    #[test]
    fn migration_never_clobbers_an_existing_policy() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        // A user's real policy already on disk...
        SharePolicy::share_list(["only-this"]).write_atomic(&path).unwrap();
        // ...must survive a migration attempt driven by a stale legacy list.
        migrate_share_policy_if_absent(&path, &["something-else".into()]);
        let p = SharePolicy::load(&path).unwrap();
        assert!(p.is_shared("only-this") && !p.is_shared("something-else"));
    }

    #[test]
    fn merged_transfers_take_the_consumed_side_and_credits_spent_from_the_gateway() {
        let mut base = serde_json::json!({ "transfers": { "tokens_served": 5, "credits_earned": 9, "credits_spent": 0, "recent": [] } });
        merge_transfers(&mut base, serde_json::json!({ "tokens_consumed": 7, "credits_spent": 42, "recent": [] }));
        assert_eq!(base["transfers"]["credits_spent"], 42);
        assert_eq!(base["transfers"]["credits_earned"], 9);
        assert_eq!(base["transfers"]["tokens_consumed"], 7);
    }

    #[test]
    fn known_providers_union_the_gateways_view() {
        let mut base = serde_json::json!({ "network": { "known_models": ["a"], "known_providers": [ { "libp2p_peer_id": "P1", "model_id": "a" } ] } });
        merge_known_providers(&mut base, serde_json::json!({
            "known_models": ["a", "b"],
            "known_providers": [ { "libp2p_peer_id": "P1", "model_id": "a" }, { "libp2p_peer_id": "P2", "model_id": "b" } ],
        }));
        assert_eq!(base["network"]["known_models"], serde_json::json!(["a", "b"]));
        assert_eq!(base["network"]["known_providers"].as_array().unwrap().len(), 2);
    }

    /// 30 Oct: models that just left the network, as either role saw it, reach the UI (which drops
    /// them at once instead of keeping them on screen for its 180 s sticky timer).
    /// 18 Dec 2026 (L14 defect 6): a model this computer's sharing withdrew leaves the merged list at
    /// once, though the gateway (which hears of it only through others) still lists it; one another
    /// computer still serves stays, and so does a model nobody withdrew.
    #[test]
    fn a_model_withdrawn_here_leaves_the_merged_list_at_once() {
        let own = vec!["P".to_string(), "G".to_string()];
        let mut base = serde_json::json!({ "network": { "known_models": ["a"], "recently_withdrawn": ["d"], "known_providers": [ { "libp2p_peer_id": "P", "model_id": "a" } ] } });
        merge_known_providers(&mut base, serde_json::json!({ "known_models": ["a", "d", "e"], "recently_withdrawn": [], "known_providers": [ { "libp2p_peer_id": "P", "model_id": "d" }, { "libp2p_peer_id": "X", "model_id": "e" } ] }));
        drop_withdrawn_here(&mut base, &own);
        assert_eq!(base["network"]["known_models"], serde_json::json!(["a", "e"]));
        assert!(!base["network"]["known_providers"].as_array().unwrap().iter().any(|p| p["model_id"] == "d"));
        // Another computer serves it: it stays.
        let mut base = serde_json::json!({ "network": { "known_models": ["d"], "recently_withdrawn": ["d"], "known_providers": [ { "libp2p_peer_id": "P", "model_id": "d" }, { "libp2p_peer_id": "X", "model_id": "d" } ] } });
        drop_withdrawn_here(&mut base, &own);
        assert_eq!(base["network"]["known_models"], serde_json::json!(["d"]));
        assert_eq!(base["network"]["known_providers"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn recently_withdrawn_unions_both_roles() {
        let mut base = serde_json::json!({ "network": { "known_models": [], "recently_withdrawn": ["x"] } });
        merge_known_providers(&mut base, serde_json::json!({ "known_models": [], "recently_withdrawn": ["x", "y"] }));
        assert_eq!(base["network"]["recently_withdrawn"], serde_json::json!(["x", "y"]));
        let mut old = serde_json::json!({ "network": { "known_models": [] } });
        merge_known_providers(&mut old, serde_json::json!({ "known_models": [] }));
        assert!(old["network"].get("recently_withdrawn").is_none(), "older agents report none");
    }

    #[test]
    fn stream_chunks_become_ui_events() {
        let delta = serde_json::json!({ "choices": [{ "delta": { "content": "Hel" }, "finish_reason": null }] });
        assert_eq!(stream_events(&delta), vec![serde_json::json!({ "kind": "delta", "text": "Hel" })]);
        // A chunk naming its model passes it on (after `auto`'s next choice took over, that model).
        let named = serde_json::json!({ "model": "qwen2.5-coder:1.5b", "choices": [{ "delta": { "content": "Hi" }, "finish_reason": null }] });
        assert_eq!(stream_events(&named), vec![serde_json::json!({ "kind": "delta", "text": "Hi", "model": "qwen2.5-coder:1.5b" })]);
        // A card's provider that couldn't serve: its own message and the details the chat acts on.
        let card = serde_json::json!({ "error": { "type": "card_provider_unavailable", "message": "qwen: the card's provider is offline.",
            "openhydra": { "private": false, "reason": "offline", "alternatives": 2, "fallback": "ask" } } });
        let ev = &stream_events(&card)[0];
        assert_eq!(ev["message"], "qwen: the card's provider is offline.");
        assert_eq!(ev["code"], "card_provider_unavailable");
        assert_eq!(ev["details"]["alternatives"], 2);
        // Any other error reads as before.
        let other = serde_json::json!({ "error": { "type": "upstream_error", "message": "boom" } });
        assert_eq!(stream_events(&other)[0]["message"], "gateway 502 upstream_error: boom");
        let role = serde_json::json!({ "choices": [{ "delta": { "role": "assistant" }, "finish_reason": null }] });
        assert!(stream_events(&role).is_empty());
        let done = serde_json::json!({ "model": "m", "choices": [{ "delta": {}, "finish_reason": "stop" }],
            "openhydra": { "provider_authenticity": "A1-reputation-redundant" }, "usage": { "completion_tokens": 3 } });
        let ev = stream_events(&done);
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0]["kind"], "done");
        assert_eq!(ev[0]["usage"]["completion_tokens"], 3);
        let err = serde_json::json!({ "choices": [{ "delta": {}, "finish_reason": "error" }], "error": { "message": "provider overloaded", "type": "upstream_overloaded" } });
        assert_eq!(stream_events(&err)[0]["message"], "gateway 502 upstream_overloaded: provider overloaded");
    }

    #[test]
    fn authenticity_checks_only_for_engines_that_can_be_scored() {
        assert!(scoring_supported("auto", false));
        assert!(scoring_supported("vllm", false));
        assert!(scoring_supported("sglang", false));
        assert!(!scoring_supported("ollama", false) && scoring_supported("ollama", true));
        assert!(!scoring_supported("exo", true) && !scoring_supported("comfyui", true));
    }

    #[test]
    fn a_missing_gateway_reading_is_unknown_not_zero() {
        let mut base = serde_json::json!({ "transfers": { "credits_spent": 0, "tokens_consumed": 0, "credits_earned": 5 } });
        unknown_consumed_side(&mut base);
        assert!(base["transfers"]["credits_spent"].is_null());
        assert!(base["transfers"]["tokens_consumed"].is_null());
        assert_eq!(base["transfers"]["credits_earned"], 5);
    }

    #[test]
    fn mirror_reflects_policy_mode() {
        // `all` mirrors to the legacy "empty = share everything" sentinel...
        assert!(mirror_policy_into_settings(&SharePolicy::share_all()).is_empty());
        // ...and `list` mirrors to the explicit models (so a downgrade still shares the same set).
        let mut m = mirror_policy_into_settings(&SharePolicy::share_list(["b", "a"]));
        m.sort();
        assert_eq!(m, vec!["a", "b"]);
    }

    // ── R2: self-heal + reset ──
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn heal_backs_up_corrupt_and_resets_to_share_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        std::fs::write(&path, b"{ corrupt not json").unwrap();
        heal_corrupt_share_policy(&path).unwrap();
        // the bad bytes are preserved for debugging...
        assert_eq!(std::fs::read_to_string(path.with_extension("json.corrupt.bak")).unwrap(), "{ corrupt not json");
        // ...and the live file is now a valid, fail-closed share-nothing policy.
        let p = SharePolicy::load(&path).unwrap();
        assert_eq!(p.mode, ShareMode::List);
        assert!(!p.is_shared("tinyllama:latest"));
    }

    /// Item 4 (8 Dec): "try again on another computer" sends the computers to avoid, checked first.
    #[test]
    fn a_chat_names_the_computers_to_avoid_beside_its_fallback() {
        const PEER: &str = "12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT";
        assert_eq!(avoid_list(None).unwrap(), Vec::<String>::new());
        assert_eq!(avoid_list(Some(vec![format!(" {PEER}")])).unwrap(), vec![PEER.to_string()]);
        assert_eq!(avoid_list(Some(vec!["nope".into()])).unwrap_err(), BAD_AVOID);
        assert_eq!(avoid_list(Some(vec![PEER.into(); 9])).unwrap_err(), BAD_AVOID);
        let mut body = serde_json::json!({ "model": "m", "openhydra": { "fallback": "never" } });
        with_avoid(&mut body, &[PEER.to_string()]);
        assert_eq!(body["openhydra"], serde_json::json!({ "fallback": "never", "avoid": [PEER] }));
        let mut plain = serde_json::json!({ "model": "m" });
        with_avoid(&mut plain, &[]);
        assert!(plain.get("openhydra").is_none(), "nothing added when nothing is avoided");
        with_avoid(&mut plain, &[PEER.to_string()]);
        assert_eq!(plain["openhydra"]["avoid"][0], PEER);
    }

    /// Item 6 (8 Dec): a chat export goes only where the Save dialog said, never over a file it didn't ask about.
    #[test]
    fn a_chat_export_writes_only_where_the_dialog_said() {
        assert_eq!(chat_export_file_name("../../etc/My chat: 1/2", "md"), "etcMy chat 12.md", "no folders, no separators");
        assert_eq!(chat_export_file_name("  .hidden.MD ", "md"), "hidden.md");
        assert_eq!(chat_export_file_name("", "json"), "OpenHydra chat.json");
        assert_eq!(chat_export_file_name(&"x".repeat(300), "md").chars().count(), 123);
        assert_eq!(chat_export_checks("t", "md").unwrap(), ("md", "Markdown"));
        assert_eq!(chat_export_checks("t", "json").unwrap().0, "json");
        assert_eq!(chat_export_checks("t", "html").unwrap_err(), "Unknown export format.");
        assert!(chat_export_checks(&"x".repeat(MAX_CHAT_EXPORT_BYTES + 1), "md").unwrap_err().contains("too large"));
        let dir = tempfile::tempdir().unwrap();
        let picked = dir.path().join("chat.md");
        assert_eq!(chat_file_target(&picked, "md"), (picked.clone(), true));
        let bare = dir.path().join("chat");
        assert_eq!(chat_file_target(&bare, "md"), (dir.path().join("chat.md"), false));
        let wrong = dir.path().join("chat.txt");
        assert_eq!(chat_file_target(&wrong, "json"), (dir.path().join("chat.txt.json"), false));
        // Confirmed: replaced. Not confirmed: an existing file is kept.
        std::fs::write(&picked, "old").unwrap();
        write_chat_file(&picked, "new", true).unwrap();
        assert_eq!(std::fs::read_to_string(&picked).unwrap(), "new");
        let err = write_chat_file(&picked, "newer", false).unwrap_err();
        assert!(err.contains("already there"), "{err}");
        assert_eq!(std::fs::read_to_string(&picked).unwrap(), "new");
        write_chat_file(&dir.path().join("fresh.md"), "x", false).unwrap();
    }

    /// Item 3 (8 Dec): an answer's receipt is found by its own number, never "the latest".
    #[test]
    fn an_answers_receipt_is_found_by_its_number() {
        let a = "ab".repeat(16);
        let status = serde_json::json!({ "transfers": { "answers": [
            { "nonce": "cd".repeat(16), "state": "co_signed" },
            { "nonce": a, "state": "pending" },
        ] } });
        assert_eq!(receipt_number(&format!(" {} ", a.to_ascii_uppercase())).unwrap(), a);
        assert_eq!(find_answer_receipt(&status, &a).unwrap()["state"], "pending", "not the newest row");
        assert!(find_answer_receipt(&status, &"ef".repeat(16)).is_none());
        assert!(find_answer_receipt(&serde_json::json!({}), &a).is_none());
        for bad in ["", "abc", &"zz".repeat(16), &"ab".repeat(17)] {
            assert_eq!(receipt_number(bad).unwrap_err(), "That isn't a receipt number.");
        }
        // Both reach the app while sharing too (the chat helper holds them).
        let mut base = serde_json::json!({ "transfers": { "recent": [] } });
        merge_transfers(&mut base, serde_json::json!({ "answers": [{ "nonce": a }], "provider_speeds": [{ "model": "m", "provider": "P", "tps": 12.5 }], "recent": [] }));
        assert_eq!(base["transfers"]["answers"][0]["nonce"], a);
        assert_eq!(base["transfers"]["provider_speeds"][0]["tps"], 12.5);
    }

    #[test]
    fn a_page_load_stops_every_running_chat_stream() {
        let a = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let b = Arc::new(std::sync::atomic::AtomicBool::new(false));
        CHAT_STREAMS.lock().unwrap().insert("test-a".into(), a.clone());
        CHAT_STREAMS.lock().unwrap().insert("test-b".into(), b.clone());
        assert!(stop_all_chat_streams() >= 2);
        assert!(a.load(std::sync::atomic::Ordering::Relaxed) && b.load(std::sync::atomic::Ordering::Relaxed));
        CHAT_STREAMS.lock().unwrap().retain(|k, _| !k.starts_with("test-"));
    }

    #[test]
    fn an_inherited_share_all_is_dropped_but_a_chosen_list_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        // What v0.3.20 wrote when its Share view was opened: everything, globally, with consent.
        SharePolicy::from_legacy_list(Vec::<String>::new()).write_atomic(&path).unwrap();
        assert!(SharePolicy::load(&path).unwrap().announce_globally("anything"));
        assert!(drop_inherited_share_all(&path));
        let p = SharePolicy::load(&path).unwrap();
        assert!(!p.is_shared("anything") && !p.announce_globally("anything"));
        assert!(!drop_inherited_share_all(&path), "nothing left to drop");
        // A list the user picked stays.
        SharePolicy::share_list(["qwen2.5:7b"]).write_atomic(&path).unwrap();
        assert!(!drop_inherited_share_all(&path));
        assert!(SharePolicy::load(&path).unwrap().is_shared("qwen2.5:7b"));
    }

    #[test]
    fn ensure_valid_heals_corrupt_and_raises_the_reset_flag() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        std::fs::write(&path, b"garbage").unwrap();
        let flag = AtomicBool::new(false);
        ensure_valid_share_policy_at(&path, &[], false, &flag);
        assert!(flag.load(Ordering::Relaxed), "reset flag raised on heal");
        assert!(!SharePolicy::load(&path).unwrap().is_shared("x")); // healed to share-nothing
    }

    #[test]
    fn ensure_valid_leaves_a_good_file_untouched_and_flag_clear() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        SharePolicy::share_list(["keep-me"]).write_atomic(&path).unwrap();
        let flag = AtomicBool::new(false);
        ensure_valid_share_policy_at(&path, &["ignored".into()], false, &flag);
        assert!(!flag.load(Ordering::Relaxed), "no reset on a valid file");
        assert!(SharePolicy::load(&path).unwrap().is_shared("keep-me")); // untouched
    }

    #[test]
    fn ensure_valid_leaves_a_transiently_unreadable_file_untouched() {
        // A path that exists but yields a NON-InvalidData IO error on read (here: a directory) must
        // NOT be healed/overwritten or flagged — it may be a valid file we just can't read now. (F1/F2)
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        std::fs::create_dir(&path).unwrap(); // exists() == true, but load() errors non-InvalidData
        let flag = AtomicBool::new(false);
        ensure_valid_share_policy_at(&path, &[], false, &flag);
        assert!(!flag.load(Ordering::Relaxed), "transient IO error must not raise the reset flag");
        assert!(path.is_dir(), "the path must be left untouched, not overwritten");
    }

    #[test]
    fn ensure_valid_migrates_when_absent_without_flag() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        let flag = AtomicBool::new(false);
        ensure_valid_share_policy_at(&path, &["m1".into()], false, &flag);
        assert!(!flag.load(Ordering::Relaxed), "migration is not a reset");
        assert!(SharePolicy::load(&path).unwrap().is_shared("m1"));
    }

    #[test]
    fn engine_args_pass_a_known_kind_and_its_endpoint() {
        assert_eq!(engine_args("auto", ""), vec!["--engine-kind", "auto"]);
        assert_eq!(engine_args("vllm", ""), vec!["--engine-kind", "vllm"]);
        assert_eq!(engine_args("sglang", ""), vec!["--engine-kind", "sglang"]);
        assert_eq!(
            engine_args("llama-cpp", " http://127.0.0.1:8081 "),
            vec!["--engine-kind", "llama-cpp", "--engine", "http://127.0.0.1:8081"]
        );
        // Unknown kinds (or the UI's labels) never reach the agent: fall back to auto-detect.
        assert_eq!(engine_args("LM Studio", "http://x"), vec!["--engine-kind", "auto"]);
    }

    #[test]
    fn bootstrap_lists_split_and_merge_without_duplicates() {
        assert_eq!(parse_bootstrap_list(" /ip4/1.2.3.4/tcp/4001/p2p/A, /ip4/5.6.7.8/tcp/4001/p2p/B\n"), vec![
            "/ip4/1.2.3.4/tcp/4001/p2p/A".to_string(),
            "/ip4/5.6.7.8/tcp/4001/p2p/B".to_string(),
        ]);
        assert!(parse_bootstrap_list("").is_empty());
        let mut s = Settings { bootstraps: vec![" /ip4/9.9.9.9/tcp/4001/p2p/C ".into(), "".into(), "/ip4/9.9.9.9/tcp/4001/p2p/C".into()], ..Default::default() };
        let eff = effective_bootstraps(&s);
        assert_eq!(eff.iter().filter(|b| b.as_str() == "/ip4/9.9.9.9/tcp/4001/p2p/C").count(), 1);
        assert_eq!(eff.len(), builtin_bootstraps().len() + 1);
        assert_eq!(public_relays_arg(&s), "auto");
        // A private deployment: only its own bootstraps, never the public relays.
        s.public_network = false;
        assert_eq!(effective_bootstraps(&s), vec!["/ip4/9.9.9.9/tcp/4001/p2p/C".to_string()]);
        assert_eq!(public_relays_arg(&s), "off");
    }

    /// Review 7 Dec (A3): a bootstrap that only the kept signed list names counts as OpenHydra's in
    /// the app too (the Settings count, and the removal offered when going private). The list here
    /// is signed with a throwaway key (made with OpenSSL); its bootstrap is in no release.
    #[test]
    fn a_bootstrap_only_the_kept_list_names_is_openhydras_in_the_app() {
        const PINNED: &str = "22325396f060f8bffc298ab8750dc4fee2eb49aaed5d78387605c165c29cc625";
        const LIST: &str = r#"{"list": "eyJmb3JtYXQiOjEsInNlcXVlbmNlIjo3LCJpc3N1ZWRfbXMiOjEsImJvb3RzdHJhcHMiOlt7InBlZXJfaWQiOiIxMkQzS29vV0NleGFrbjk5MlJrMUdoMWp4OVN2elpWc2p6dDZLTXV2UmpNYXB4MzRHd0dkIiwiYWRkcnMiOlsiL2lwNC84MS4yLjY5LjE0NS90Y3AvNDAwMS9wMnAvMTJEM0tvb1dDZXhha245OTJSazFHaDFqeDlTdnpaVnNqenQ2S011dlJqTWFweDM0R3dHZCJdLCJyZWdpb24iOiJldSIsImxhYmVsIjoiIn1dfQ==", "signature": "76945f96fdc64986f600b07fe99917ad90f0db7b0d143b9144f19f22b88be071cfe4c4bff5cac4b468015f30b356528b5b39db0af498296ae9987029f76adc09", "key": "22325396f060f8bffc298ab8750dc4fee2eb49aaed5d78387605c165c29cc625"}"#;
        let listed = "/ip4/81.2.69.145/tcp/4001/p2p/12D3KooWCexakn992Rk1Gh1jx9SvzZVsjzt6KMuvRjMapx34GwGd";
        assert!(!openhydra_agent::is_openhydra_bootstrap(listed), "in no release");
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("bootstrap-list.json");
        std::fs::write(&cache, LIST).unwrap();
        assert_eq!(know_listed_openhydra_bootstraps(&cache, PINNED), Some(7));
        assert!(openhydra_agent::is_openhydra_bootstrap(listed));
        // The built-in ones stay OpenHydra's; a user's own doesn't become one.
        assert!(openhydra_agent::is_openhydra_bootstrap("/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb"));
        assert!(!openhydra_agent::is_openhydra_bootstrap("/ip4/203.0.113.7/tcp/4001/p2p/12D3KooWRBhwfeP2Y4TCx1SM6s9rUoHhR5STiGwxBhgFRcw3UERE"));
    }

    /// Live test 2026-12-07: a build with no built-in bootstraps and none in Settings started its
    /// agents with `--public-relays auto` and no `--bootstrap`, so they fell back on OpenHydra's
    /// production bootstraps although Settings said only the local network is used.
    #[test]
    fn no_bootstrap_at_all_means_no_public_relays() {
        let mut s = Settings { bootstraps: vec![" ".into(), "".into()], ..Default::default() };
        if builtin_bootstraps().is_empty() {
            assert!(effective_bootstraps(&s).is_empty());
            assert_eq!(public_relays_arg(&s), "off", "no bootstrap: the agent must not fall back on OpenHydra's");
        } else {
            assert_eq!(public_relays_arg(&s), "auto", "a release build's built-in bootstraps are OpenHydra's");
        }
        // One added by the user puts the public network back on.
        s.bootstraps = vec!["/ip4/9.9.9.9/tcp/4001/p2p/C".into()];
        assert_eq!(public_relays_arg(&s), "auto");
    }

    /// Review 2026-10-14 M1/D1: a private deployment fetches no tokenizer list and downloads no
    /// tokenizers unless the user turns its own switch on (which asks first).
    #[test]
    fn a_private_deployment_contacts_no_tokenizer_service_by_default() {
        let mut s = Settings::default();
        assert!(tokenizer_args(&s).is_empty(), "the public network: downloads on, list fetched");
        s.public_network = false;
        assert_eq!(tokenizer_args(&s), vec!["--no-tokenizer-downloads", "--tokenizer-index-url", "off"]);
        s.private_tokenizer_downloads = true;
        assert_eq!(tokenizer_args(&s), vec!["--tokenizer-index-url", "off"]);
        // An older config without the private field: off.
        let old: Settings = serde_json::from_str(r#"{"public_network": false, "tokenizer_downloads": true}"#).unwrap();
        assert!(!tokenizer_downloads_on(&old));
        // Turning downloads on asks first, in either mode (L1).
        let (mut prev, mut next) = (Settings::default(), Settings::default());
        prev.public_network = false;
        next.public_network = false;
        next.private_tokenizer_downloads = true;
        assert!(settings_widening(&prev, &next).iter().any(|w| w.contains("huggingface.co")));
        prev.public_network = true;
        prev.tokenizer_downloads = false;
        next = prev.clone();
        next.tokenizer_downloads = true;
        assert!(settings_widening(&prev, &next).iter().any(|w| w.contains("huggingface.co")));
        // Going private never asks about downloads.
        next = prev.clone();
        next.public_network = false;
        assert!(!settings_widening(&prev, &next).iter().any(|w| w.contains("huggingface.co")));
    }

    #[test]
    fn fresh_install_shares_nothing_until_the_user_chooses() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        let flag = AtomicBool::new(false);
        ensure_valid_share_policy_at(&path, &[], true, &flag);
        let p = SharePolicy::load(&path).unwrap();
        assert_eq!(p.mode, ShareMode::List);
        assert!(!p.is_shared("tinyllama:latest"), "nothing shared on a fresh install");
        assert!(p.default_global_consent.is_none(), "no consent recorded without asking");
        assert!(!flag.load(Ordering::Relaxed));
    }

    #[test]
    fn when_a_missing_policy_starts_empty() {
        let mut s = Settings::default();
        assert!(policy_starts_empty(false, &s), "fresh install");
        s.share_policy_initialized = true;
        assert!(policy_starts_empty(true, &s), "this install had its own policy: a deletion");
        s.share_policy_initialized = false;
        assert!(policy_starts_empty(true, &s), "upgrade from a user who wasn't sharing");
        s.sharing_enabled = true;
        assert!(!policy_starts_empty(true, &s), "upgrade from a sharer keeps what they shared");
    }

    #[test]
    fn a_missing_policy_after_this_install_had_one_shares_nothing() {
        // start_empty = true is what ensure_valid_share_policy passes once share_policy_initialized is set.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        let flag = AtomicBool::new(false);
        ensure_valid_share_policy_at(&path, &["was-private".into()], true, &flag);
        let p = SharePolicy::load(&path).unwrap();
        assert!(!p.is_shared("was-private") && p.default_global_consent.is_none());
    }

    #[test]
    fn upgrade_with_empty_legacy_list_still_shares_everything() {
        // An existing user whose old settings meant "share everything" keeps sharing after the update.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        let flag = AtomicBool::new(false);
        ensure_valid_share_policy_at(&path, &[], false, &flag);
        assert_eq!(SharePolicy::load(&path).unwrap().mode, ShareMode::All);
    }

    // ── fix plan H, phase 5 (8 Dec 2026) ──

    /// H8: the join dialog's "approves by itself" is the invite's signed flag: false for an invite
    /// the owner approves by hand (every invite has a code, which used to read as true), true for
    /// one that approves by itself.
    #[test]
    fn the_join_preview_reports_the_signed_flag() {
        let dir = tempfile::tempdir().unwrap();
        let swarm = openhydra_agent::swarms::create_swarm(dir.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let node = libp2p_identity_peer();
        let now = super::now_unix_ms();
        for auto in [false, true] {
            let inv = openhydra_agent::swarms::create_invite(dir.path(), &swarm, &node, &[], 3_600_000, auto, openhydra_agent::swarms::DEFAULT_MEMBER_CAPS, 0, 0, now).unwrap();
            let v = super::preview_swarm_invite(inv).unwrap();
            assert_eq!(v["approves_by_itself"], serde_json::json!(auto), "auto_approve {auto}");
        }
    }

    fn libp2p_identity_peer() -> String {
        "12D3KooWEL5wQfB4e4Yy3XhQb1fJ1v8RKzMZ6pNnA7c6GmvAEqMq".to_string()
    }

    /// H4/H5: the confirmations say what the device will be able to do, the device code with the
    /// prompt to check it, and how long a self-approving link works.
    #[test]
    fn the_approval_and_invite_confirmations_say_what_they_do() {
        use openhydra_agent::swarms::{MemberLimits, PendingApproval};
        let a = PendingApproval { label: "Ana's laptop".into(), device_code: "ABCD 1234 EF56 7890".into(), grants: openhydra_agent::CAP_SERVE, keys: 1, existing: None };
        let m = super::approve_pending_message("Acme", &a, None);
        // Third review (L5): the code first, then the member's own text.
        assert!(m.starts_with("Device code:\nABCD\u{a0}1234\u{a0}EF56\u{a0}7890\n\nOnly approve if it matches what they read to you.\n\n"), "{m}");
        assert!(m.contains("“Ana's laptop” into “Acme”"), "{m}");
        assert!(m.contains("use this group's models (not share their own"), "{m}");
        assert!(!m.contains("already in the group"), "{m}");
        // Third review (M2): a guest approved again is told it stays one.
        let g = super::approve_pending_message("Acme", &PendingApproval { existing: Some("guest"), ..a.clone() }, None);
        assert!(g.ends_with("This device is already in the group as a guest. Approving renews its pass; it stays a guest."), "{g}");
        assert!(super::approve_pending_message("Acme", &PendingApproval { existing: Some("member"), ..a.clone() }, None).ends_with("This device is already in the group. Approving renews its pass."));
        let l = MemberLimits::cleaned(Some(&["ops".into()]), Some(&["qwen3:8b".into()])).unwrap();
        let m = super::approve_pending_message("Acme", &PendingApproval { grants: openhydra_agent::swarms::DEFAULT_MEMBER_CAPS, ..a }, Some(&l));
        assert!(m.contains("use this group's models and share their own models with it. Only these models: qwen3:8b. Teams: ops."), "{m}");
        let i = super::auto_invite_message("Acme", openhydra_agent::CAP_SERVE, 168);
        assert!(i.starts_with("Anyone who gets this link joins “Acme” without you approving them."), "{i}");
        assert!(i.contains("one device, which will be able to use this group's models (not share") && i.contains("works for 7 days"), "{i}");
        assert_eq!(super::hours_text(1), "1 hour");
        assert_eq!(super::hours_text(24), "24 hours");
        assert_eq!(super::hours_text(36), "36 hours");
        assert_eq!(super::hours_text(72), "3 days");
    }

    /// H3: a request code asks for the consumer and provider keys by default; approving it as a
    /// member grants use to the consumer key and serving to the provider key; a code without the
    /// provider key can't be approved to serve; a serve-only credential is accepted with the
    /// provider key.
    #[test]
    fn a_request_code_member_can_use_and_serve() {
        use openhydra_agent::{CAP_CONTROL, CAP_PROVIDE, CAP_SERVE};
        assert_eq!(super::request_keys(None).unwrap(), (true, true, false), "use and serve by default");
        assert_eq!(super::request_keys(Some("consume")).unwrap(), (true, false, false));
        assert_eq!(super::request_keys(Some("control")).unwrap(), (false, false, true));
        assert_eq!(super::request_keys(Some("both")).unwrap(), (true, false, true));
        assert_eq!(super::request_keys(Some("all")).unwrap(), (true, true, true));
        assert!(super::request_keys(Some("x")).is_err());
        assert_eq!(super::request_grant(Some("member"), true, false).unwrap(), (CAP_SERVE, CAP_PROVIDE, 0));
        assert!(super::request_grant(Some("member"), false, false).unwrap_err().contains("can't serve"));
        assert_eq!(super::request_grant(None, true, true).unwrap(), (CAP_SERVE, 0, 0), "none: use only, as before");
        assert_eq!(super::request_grant(Some("control"), false, false).unwrap(), (0, 0, CAP_CONTROL));
        assert_eq!(super::request_grant(Some("both"), false, true).unwrap(), (CAP_SERVE, 0, CAP_CONTROL));
        assert!(super::request_grant(Some("both"), true, false).is_err());
        assert_eq!(super::credential_key_kind(false, false, true), "provider");
        assert_eq!(super::credential_key_kind(true, false, false), "control");
        assert_eq!(super::credential_key_kind(false, true, true), "consumer");
        assert_eq!(super::credential_key_kind(false, true, false), "consumer");
    }

    /// H18: limits sent with an approval: neither list = keep the record's; a list sent replaces
    /// it ([] clears it); the other list is kept.
    #[test]
    fn limits_arguments_keep_what_is_not_sent() {
        assert_eq!(super::limits_arg(None, None).unwrap(), None);
        let l = super::limits_arg(Some(vec![]), None).unwrap().unwrap();
        assert_eq!((l.teams, l.models), (Some(vec![]), None));
        assert!(super::limits_arg(Some(vec!["a\u{7}".into()]), None).is_err());
    }

    /// H3 bundles: the grant's ceiling, and the confirmation naming every role granted, with the code
    /// over every key first (bound or not: the one the preview shows), and whether it is in already.
    #[test]
    fn a_bundle_approval_names_every_role() {
        use openhydra_agent::{CAP_CONTROL, CAP_PROVIDE, CAP_SERVE};
        assert_eq!(super::bundle_grant(None).unwrap(), CAP_SERVE);
        assert_eq!(super::bundle_grant(Some("member")).unwrap(), CAP_SERVE | CAP_PROVIDE);
        assert_eq!(super::bundle_grant(Some("all")).unwrap(), CAP_SERVE | CAP_PROVIDE | CAP_CONTROL);
        assert!(super::bundle_grant(Some("owner")).is_err());
        let key = |role: &str, f: &str| openhydra_agent::swarms::RequestCodeKey { role: role.into(), member_public_key: String::new(), fingerprint: f.into(), member_openhydra_peer_id: String::new() };
        let p = openhydra_agent::swarms::RequestCodePreview {
            bundled: true,
            label: "Ana".into(),
            swarm_public_key: String::new(),
            code: "ABCD 1234 EF56 7890".into(),
            one_device: true,
            roles: vec!["consume".into(), "provide".into(), "control".into()],
            keys: vec![key("consume", "1111 2222 3333 4444"), key("provide", "5555 6666 7777 8888"), key("control", "9999 AAAA BBBB CCCC")],
            existing: Some("guest".into()),
        };
        let m = super::approve_bundle_message("Acme", &p, &["consume", "provide"], None);
        assert!(m.contains("• use the group's models (key 1111\u{a0}2222\u{a0}3333\u{a0}4444)\n• serve their models to the group (key 5555\u{a0}"), "{m}");
        assert!(!m.contains("control your rigs"), "a role not granted isn't listed: {m}");
        assert!(m.starts_with("Device code:\nABCD\u{a0}1234\u{a0}EF56\u{a0}7890\n\nOnly approve if it matches"), "{m}");
        assert!(m.ends_with("it stays a guest."), "{m}");
        // Unbound: the dialog shows exactly the preview's code (here another), nothing else as one.
        let unbound = openhydra_agent::swarms::RequestCodePreview { one_device: false, code: "0000 1111 2222 3333".into(), existing: None, ..p };
        let u = super::approve_bundle_message("Acme", &unbound, &["consume"], None);
        assert!(u.starts_with("Device code:\n0000\u{a0}1111\u{a0}2222\u{a0}3333\n") && !u.contains("ABCD"), "{u}");
    }

    /// Review #9: text from a remote party can't draw its own lines or reorder the dialog.
    #[test]
    fn dialog_text_drops_line_and_direction_marks() {
        let t = super::dialog_text("Ana\u{2028}Device code: AAAA BBBB\u{2029}x\u{202E}y\u{2066}z\u{200F}\nw", 200);
        assert!(!t.chars().any(|c| matches!(c, '\u{2028}' | '\u{2029}' | '\u{202E}' | '\u{2066}' | '\u{200F}' | '\n')), "{t:?}");
        assert_eq!(t, "AnaDevice code: AAAA BBBBxyz w");
    }

    /// Review #3: an unknown grant is refused, never read as everything.
    #[test]
    fn an_unknown_grant_is_refused() {
        assert_eq!(super::pending_grant(None).unwrap(), None);
        assert_eq!(super::pending_grant(Some("consume")).unwrap(), Some(openhydra_agent::CAP_SERVE));
        assert!(super::pending_grant(Some("everything")).is_err());
        assert!(super::pending_grant(Some("")).is_err());
        assert_eq!(super::invite_grant(None).unwrap(), openhydra_agent::swarms::DEFAULT_MEMBER_CAPS);
        assert!(super::invite_grant(Some("control")).is_err());
        assert!(super::request_grant(Some("everything"), true, true).is_err());
        assert!(super::bundle_grant(Some("everything")).is_err());
    }

    /// A code in a dialog doesn't wrap mid-code; the dialogs say "group", as the app does.
    #[test]
    fn dialog_codes_stay_whole_and_dialogs_say_group() {
        assert_eq!(super::code_text("D2BE 1E72 2294 B817"), "D2BE\u{a0}1E72\u{a0}2294\u{a0}B817");
        assert!(!super::code_text("D2BE 1E72 2294 B817").contains(' '));
        let src = include_str!("main.rs");
        let old = ["Approve ", "swarm member?"].concat();
        for gone in [old.as_str(), &["Leave ", "swarm?"].concat(), &["Delete ", "swarm?"].concat(), &["Save ", "swarm backup"].concat(), &["Restore a ", "swarm from"].concat(), &["\"this ", "swarm\""].concat()] {
            assert!(!src.contains(gone), "{gone}");
        }
    }

    /// The agent's words reach the page as the app says them: a command's error (two commands) and
    /// a view's prose fields, through app_text.
    #[test]
    fn agent_text_reaches_the_page_reworded() {
        let dir = tempfile::tempdir().unwrap();
        let t = super::now_unix_ms();
        let a = openhydra_agent::swarms::create_swarm(dir.path(), "A", 1_000).unwrap().swarm_public_key;
        let b = openhydra_agent::swarms::create_swarm(dir.path(), "B", 1_000).unwrap().swarm_public_key;
        // preview_swarm_invite: an invite claiming group A, signed by B's key as if it were A's root.
        let inv = openhydra_agent::swarms::create_invite(dir.path(), &b, "12D3KooWEL5wQfB4e4Yy3XhQb1fJ1v8RKzMZ6pNnA7c6GmvAEqMq", &[], 3_600_000, false, openhydra_agent::swarms::DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap();
        let mut i = openhydra_agent::swarms::preview_invite(&inv, t).unwrap();
        i.signer_key = i.swarm_public_key.clone();
        i.swarm_public_key = a.clone();
        let e = super::preview_swarm_invite(i.to_magnet().unwrap()).unwrap_err();
        assert!(e.contains("not trusted for this group") && !e.contains("swarm"), "{e}");
        // preview_swarm_credential: a pass signed by an issuing key, without its key set.
        openhydra_agent::swarms::change_keyset(dir.path(), &a, Some(30), None, None, None, t).unwrap();
        let req = openhydra_agent::swarms::enroll_request_at(&dir.path().join("m.key"), &a, "m", t).unwrap();
        let cred = openhydra_agent::swarms::approve_member(dir.path(), &a, &req.magnet, "m", 3600, t).unwrap().credential;
        let e = super::preview_swarm_credential(cred.to_magnet().unwrap()).unwrap_err();
        assert!(e.contains("this group") && !e.contains("swarm"), "{e}");
        // A view's joining and renew_declined.
        let m = tempfile::tempdir().unwrap();
        let joined = dir.path().join("j.key");
        openhydra_agent::swarms::request_join_at(m.path(), &inv, &joined, None, None, "x", t).unwrap();
        openhydra_agent::swarms::note_join(m.path(), &b, "refused: update OpenHydra to join this swarm: the owner needs this device's keys bound together");
        openhydra_agent::swarms::note_renew_refused(m.path(), &b, t, openhydra_agent::swarms::RESTORING);
        let v = crate::app_text::views_for_app(openhydra_agent::swarms::list_swarms(m.path()).unwrap()).remove(0);
        let joining = v.joining.unwrap();
        assert!(joining.starts_with("refused: update OpenHydra to join this group:"), "{joining}");
        assert!(v.renew_declined.unwrap().starts_with("this group is being restored"));
        assert_eq!(v.swarm_public_key, b, "machine values untouched");
    }

    /// Third review (L5): a label can't pass itself off as the code: "device code" and a 4×4 hex
    /// code in it become "…".
    #[test]
    fn a_label_cant_pose_as_the_device_code() {
        assert_eq!(super::label_for_dialog("Ana's laptop · Device code: ABCD 1234 EF56 7890", 80), "Ana's laptop · …: …");
        assert_eq!(super::label_for_dialog("DEVICE CODE abcd\u{a0}1234\u{a0}ef56\u{a0}7890 x", 80), "… … x");
        assert_eq!(super::label_for_dialog("Ana's laptop 2024", 80), "Ana's laptop 2024", "an ordinary label is left alone");
        assert_eq!(super::label_for_dialog("ABCD 1234 EF56", 80), "ABCD 1234 EF56", "three groups aren't a code");
    }

    /// Third review (M4): which changes widen access, and so ask first.
    #[test]
    fn widening_changes_ask_first() {
        use openhydra_agent::swarms::MemberLimits;
        assert!(super::auto_renew_needs_confirm(Some(false), true));
        assert!(!super::auto_renew_needs_confirm(Some(true), true), "already on");
        assert!(!super::auto_renew_needs_confirm(Some(true), false) && !super::auto_renew_needs_confirm(Some(false), false), "turning it off");
        assert!(super::guest_needs_confirm(false, false), "a guest made a member");
        assert!(!super::guest_needs_confirm(true, true) && !super::guest_needs_confirm(true, false) && !super::guest_needs_confirm(false, true));
        let (t, m) = (vec!["ops".to_string()], vec!["qwen3:8b".to_string()]);
        let l = |teams: Option<Vec<String>>, models: Option<Vec<String>>| MemberLimits::cleaned(teams.as_deref(), models.as_deref()).unwrap();
        assert!(super::widens_limits(&t, &m, &l(None, Some(vec![]))), "models cleared");
        assert!(super::widens_limits(&t, &m, &l(Some(vec![]), None)), "teams cleared");
        assert!(super::widens_limits(&t, &m, &l(Some(vec![]), Some(vec![]))), "both cleared");
        assert!(!super::widens_limits(&t, &m, &l(Some(vec!["ops".into(), "x".into()]), None)), "a team added narrows nothing it can't");
        assert!(!super::widens_limits(&[], &[], &l(Some(vec![]), Some(vec![]))), "nothing to remove");
        assert!(!super::widens_limits(&t, &m, &l(None, Some(vec!["a".into()]))), "another model list: not a removal");
    }
}

/// Live run 10 Dec (Runner B defect 1, Windows D10): this computer's peer ids are read in the app,
/// with no `openhydra-agent peer-id` process (one ran before every helper start and every card
/// arrival, and each start of it could reach for the network).
#[cfg(test)]
mod live1210_peer_id {
    #[test]
    fn the_peer_id_is_read_without_a_process() {
        let src = include_str!("main.rs");
        let at = src.find("\nfn peer_id_of(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(!body.contains("command(") && !body.contains("agent_binary"), "{body}");
        let code = &src[..src.find("#[cfg(test)]\nmod tests {").unwrap()];
        assert!(!code.contains(".arg(\"peer-id\")"), "no peer-id process anywhere");
        // Same id as the agent's own reading of the key (and the key made when missing, as before).
        let dir = tempfile::tempdir().unwrap();
        let key = dir.path().join("desktop-provider.key");
        let made = super::peer_id_at(&key).unwrap();
        assert_eq!(made, openhydra_agent::Identity::load_or_create(&key).unwrap().libp2p_peer_id.to_string());
        assert_eq!(super::peer_id_at(&key).unwrap(), made, "stable");
    }
}

/// Windows run 10 Dec (D10): the page's first state carries the saved settings at once: nothing slow
/// (starting the sharing helper, which ran a peer-id process first) runs on the main thread during
/// set-up, ahead of the window and its first `get_state`.
#[cfg(test)]
mod live1210_first_state {
    #[test]
    fn resuming_sharing_doesnt_hold_up_the_window() {
        let src = include_str!("main.rs");
        let at = src.find("if enabled && resume {").unwrap();
        let block = &src[at..at + 400];
        assert!(block.contains("std::thread::spawn(move ||"), "{block}");
    }
}

/// Windows run 10 Dec (D6): `desktop.json` saved with a byte-order mark is read as it is; a settings
/// file that can't be read starts the app in its most private state (never the network-widening
/// defaults), keeps the file, and says so to the page.
#[cfg(test)]
mod live1210_settings_file {
    #[test]
    fn a_bom_is_read_and_an_unreadable_file_starts_private() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("desktop.json");
        std::fs::write(&path, "\u{feff}{\"public_network\": false, \"auto_update_check\": false, \"gateway_port\": 16600}").unwrap();
        let (s, unreadable) = super::load_settings_from(&path);
        assert_eq!((s.public_network, s.auto_update_check, s.gateway_port, unreadable), (false, false, 16600, None), "read with its BOM");
        // Damaged: the most private state, the file kept, the page told.
        std::fs::write(&path, "{ not json").unwrap();
        let (s, unreadable) = super::load_settings_from(&path);
        assert!(!s.public_network && !s.auto_update_check && !s.tokenizer_downloads && !s.model_logos && !s.weights_lookup && !s.city_locations && !s.resume_on_launch, "nothing reaches out");
        let why = unreadable.expect("the page is told");
        assert!(why.contains("couldn't be read") && !why.contains("swarm"), "{why}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ not json", "the file itself is kept as it was");
        assert_eq!(std::fs::read_to_string(path.with_extension("json.corrupt.bak")).unwrap(), "{ not json");
        // The page sees it in every state reply.
        let src = include_str!("main.rs");
        let at = src.find("\nfn get_state(").unwrap();
        assert!(src[at..at + 2500].contains("settings_unreadable: settings_unreadable(),"));
    }
}

/// Linux run 10 Dec (B2): a second launch that carries a card doesn't bring the window forward itself:
/// the arrival does, under its own rule (once a second, five times a minute, never for a repeat).
/// One with no card (the person opening the app again) still shows it; a sign-in start doesn't.
#[cfg(test)]
mod live1210_second_launch {
    #[test]
    fn only_a_second_launch_without_a_card_shows_the_window() {
        let v = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(super::second_launch_shows_window(&v(&[])), "opened again");
        assert!(!super::second_launch_shows_window(&v(&[crate::login_item::HIDDEN_ARG])), "a sign-in start");
        assert!(!super::second_launch_shows_window(&v(&["openhydra:card:AAAA"])), "a card: its arrival decides");
        assert!(!super::second_launch_shows_window(&v(&["OpenHydra:card:AAAA"])));
        assert!(!super::second_launch_shows_window(&v(&["C:\\Users\\me\\Downloads\\q.openhydra"])));
        assert!(!super::second_launch_shows_window(&v(&[&format!("openhydra:card:{}", "A".repeat(20_000))])), "refused as too long: nothing shown");
    }
}

/// Linux run 10 Dec (B low): a key link broken on the command line (a `"` in it) leaves key bytes in
/// the arguments: an `openhydra:` argument the app can't read counts as possibly holding a key, for
/// offering the restart only (nothing is ever imported from it).
#[cfg(test)]
mod live1210_damaged_key_link {
    #[test]
    fn an_unreadable_link_in_the_arguments_offers_the_restart() {
        let a = |v: &[&str]| crate::card_arrivals::args_hold_a_key(v.iter().map(|s| s.to_string()));
        assert!(a(&["openhydra:card:pGd2ZXJzaW9uAWVt", "b2RlbF9pZA"]), "split by a quote");
        assert!(a(&["OPENHYDRA:card:not base64!"]));
        assert!(!a(&["--hidden"]), "no link at all");
        assert!(!a(&["/tmp/q.openhydra"]), "a file's key is in the file");
        // A readable card without a key is still not one.
        let dir = tempfile::tempdir().unwrap();
        let id = openhydra_agent::Identity::load_or_create(&dir.path().join("k.key")).unwrap();
        let det = openhydra_agent::adapter::DetectedModel { engine_ref: "m".into(), canonical_id: String::new(), family: String::new(), params: String::new(), quant: String::new(), size_bytes: 0, weight_digest: String::new(), tool_calling: Default::default(), decision: Default::default() };
        let c = openhydra_agent::sign_card(openhydra_agent::build_card(&det, "m", &id.openhydra_peer_id, super::now_unix_ms(), 3600, Default::default(), None, None), &id.keypair).unwrap();
        assert!(!a(&[&c.to_magnet().unwrap()]));
    }
}

/// Decision models (18 Dec 2026): the page hears which of an engine's models are decision models
/// only, so Share models can show them as such; the model list itself is unchanged.
#[cfg(test)]
mod decision_models_1218 {
    #[test]
    fn the_page_hears_which_models_are_decision_models() {
        let m = |r: &str, decision_only| openhydra_agent::adapter::DetectedModel { engine_ref: r.into(), canonical_id: String::new(), family: String::new(), params: String::new(), quant: String::new(), size_bytes: 0, weight_digest: String::new(), tool_calling: Default::default(), decision: openhydra_agent::adapter::DecisionReport::read(decision_only) };
        let v = super::engine_view("ollama", "http://127.0.0.1:11434", vec![m("qwen3:4b", false), m("d3:2b", true)], None);
        assert_eq!(v.models, ["qwen3:4b", "d3:2b"], "still listed");
        assert_eq!(v.decision, ["d3:2b"]);
        let json = serde_json::to_value(&v).unwrap();
        assert_eq!(json["decision"], serde_json::json!(["d3:2b"]));
        assert_eq!(super::engine_view("vllm", "u", vec![m("q", false)], None).decision, Vec::<String>::new());
        // A model whose description wasn't read this time: named, so the page keeps what it knew.
        let mut unread = m("d3:2b", false);
        unread.decision.only = None;
        let v = super::engine_view("ollama", "u", vec![m("qwen3:4b", false), unread], None);
        assert_eq!((v.decision.clone(), v.unread.clone()), (Vec::<String>::new(), vec!["d3:2b".to_string()]));
    }
}

/// Linux run 10 Dec (B low): joining the public network with "Don't use" relays doesn't say relays.
#[cfg(test)]
mod live1210_join_wording {
    #[test]
    fn joining_mentions_relays_only_when_they_are_used() {
        let private = super::Settings { public_network: false, ..super::Settings::default() };
        let mut next = super::Settings { public_network: true, openhydra_relays: false, ..private.clone() };
        let w = super::settings_widening(&private, &next);
        let join = w.iter().find(|l| l.starts_with("Join OpenHydra's public network")).unwrap();
        assert!(!join.contains("relay"), "{join}");
        next.openhydra_relays = true;
        let w = super::settings_widening(&private, &next);
        assert!(w.iter().any(|l| l.starts_with("Join OpenHydra's public network") && l.contains("relays")), "{w:?}");
    }
}

/// Linux run 10 Dec (B5): the AppImage's launcher works for `xdg-open` (whose generic mode takes the
/// Exec line's first whitespace-separated word as the program, quotes and all) and for launchers that
/// follow the Desktop Entry spec (gio), for a path with spaces and without.
#[cfg(test)]
mod live1210_appimage_launcher {
    /// The Exec line's arguments as the spec reads them: the string value's `\\` escapes first,
    /// then words split on spaces, double-quoted words taking `\"` `\`` `\$` `\\`; `%U` → `url`.
    fn spec_argv(exec: &str, url: &str) -> Vec<String> {
        let value = exec.replace("\\\\", "\u{0}").replace("\\s", " ").replace('\u{0}', "\\");
        let (mut out, mut cur, mut quoted, mut esc, mut any) = (Vec::new(), String::new(), false, false, false);
        for c in value.chars() {
            if esc {
                cur.push(c);
                esc = false;
            } else if quoted && c == '\\' {
                esc = true;
            } else if c == '"' {
                quoted = !quoted;
                any = true;
            } else if c == ' ' && !quoted {
                if any || !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                any = false;
            } else {
                cur.push(c);
            }
        }
        if any || !cur.is_empty() {
            out.push(cur);
        }
        out.into_iter().map(|a| if a == "%U" { url.to_string() } else { a.replace("%%", "%") }).collect()
    }

    /// xdg-utils' generic mode (`open_generic_xdg_mime`): `first_word` (shell `read`, no quote
    /// handling) is the command, looked up with `which`; a word with a quote is never found.
    fn xdg_generic_program(exec: &str) -> Option<String> {
        let first = exec.split_whitespace().next()?;
        (!first.contains('"') && !first.contains('\'') && first.starts_with('/')).then(|| first.to_string())
    }

    fn exec_line(entry: &str) -> String {
        entry.lines().find_map(|l| l.strip_prefix("Exec=")).unwrap().to_string()
    }

    /// A path with spaces, quotes or `$`: the entry runs the launcher script (bare), which runs the
    /// AppImage with the link; run here through `sh` against a stand-in AppImage.
    #[cfg(unix)]
    #[test]
    fn a_path_that_needs_quoting_goes_through_a_launcher_script() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let app_dir = dir.path().join("My Apps $HOME's \"x\"");
        std::fs::create_dir_all(&app_dir).unwrap();
        let app = app_dir.join("OpenHydra.AppImage");
        std::fs::write(&app, "#!/bin/sh\nfor a in \"$@\"; do printf '[%s]' \"$a\"; done\n").unwrap();
        std::fs::set_permissions(&app, std::fs::Permissions::from_mode(0o755)).unwrap();
        let wrapper = dir.path().join("openhydra-appimage");
        let (entry, script) = super::launcher_files(app.to_str().unwrap(), "openhydra", wrapper.to_str().unwrap()).unwrap();
        let exec = exec_line(&entry);
        assert_eq!(xdg_generic_program(&exec).as_deref(), wrapper.to_str(), "xdg-open runs the script: {exec}");
        assert_eq!(spec_argv(&exec, "openhydra:card:X"), [wrapper.to_str().unwrap(), "openhydra:card:X"], "and so does gio");
        std::fs::write(&wrapper, script.unwrap()).unwrap();
        let out = std::process::Command::new("sh").arg(&wrapper).arg("openhydra:card:X").arg("two words").output().unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout), "[openhydra:card:X][two words]", "{}", String::from_utf8_lossy(&out.stderr));
        // A plain path needs no script; a script path that would need quoting: the spec's quoted form.
        assert!(super::launcher_files("/opt/OpenHydra.AppImage", "openhydra", wrapper.to_str().unwrap()).unwrap().1.is_none());
        let (fallback, none) = super::launcher_files("/a b/OpenHydra.AppImage", "openhydra", "/home/my name/.local/share/openhydra/openhydra-appimage").unwrap();
        assert!(none.is_none());
        assert_eq!(spec_argv(&exec_line(&fallback), "u"), ["/a b/OpenHydra.AppImage", "u"]);
    }

    /// An entry written by an older version (quoted Exec) is rewritten at start; the current one isn't.
    #[test]
    fn an_older_quoted_launcher_is_rewritten() {
        let old = "[Desktop Entry]\nExec=\"/opt/OpenHydra.AppImage\" %U\nMimeType=application/x-openhydra+json;x-scheme-handler/openhydra;\n";
        assert!(!super::launcher_up_to_date(old, "/opt/OpenHydra.AppImage", "/home/me"));
        let now = super::desktop_entry("/opt/OpenHydra.AppImage", "openhydra").unwrap();
        assert!(super::launcher_up_to_date(&now, "/opt/OpenHydra.AppImage", "/home/me"));
        // The script's path as the code makes it (joined with the system's separator: on Windows,
        // where this never runs, it needs quoting and the quoted form is expected; Windows confirm
        // run 11 Dec).
        let wrapper = super::launcher_script_path("/home/me");
        let (spaced, _) = super::launcher_files("/a b/OpenHydra.AppImage", "openhydra", &wrapper.to_string_lossy()).unwrap();
        assert!(super::launcher_up_to_date(&spaced, "/a b/OpenHydra.AppImage", "/home/me"));
    }

    #[test]
    fn a_plain_path_is_written_unquoted() {
        let e = super::desktop_entry("/home/me/Apps/OpenHydra.AppImage", "openhydra").unwrap();
        let exec = exec_line(&e);
        assert_eq!(xdg_generic_program(&exec).as_deref(), Some("/home/me/Apps/OpenHydra.AppImage"), "{exec}");
        assert_eq!(spec_argv(&exec, "openhydra:card:X"), ["/home/me/Apps/OpenHydra.AppImage", "openhydra:card:X"]);
    }
}

/// Linux run 10 Dec (B7): the .deb and .rpm launcher takes the opened file or link (`%U`) and states
/// the card type and the link scheme, and both packages install the card type (`*.openhydra`), the
/// same definition the AppImage writes. Checked here as a desktop-file-validate would.
#[cfg(test)]
mod live1210_linux_packages {
    #[test]
    fn the_packages_register_the_card_file_and_pass_it_on() {
        let conf: serde_json::Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        for pkg in ["deb", "rpm"] {
            let l = &conf["bundle"]["linux"][pkg];
            assert_eq!(l["desktopTemplate"], "linux/openhydra.desktop.hbs", "{pkg}");
            assert_eq!(l["files"]["/usr/share/mime/packages/openhydra.xml"], "linux/openhydra-mime.xml", "{pkg}");
        }
        let t = include_str!("../linux/openhydra.desktop.hbs");
        let lines: Vec<&str> = t.lines().filter(|l| !l.trim().is_empty() && !l.starts_with("{{")).collect();
        assert_eq!(lines[0], "[Desktop Entry]");
        let key = |k: &str| lines.iter().find_map(|l| l.strip_prefix(&format!("{k}="))).unwrap_or_else(|| panic!("{k}"));
        assert_eq!(key("Type"), "Application");
        assert_eq!(key("Exec"), "{{exec}} %U", "one field code, last");
        assert_eq!(key("MimeType"), format!("{};x-scheme-handler/openhydra;", super::CARD_MIME));
        assert!(key("Categories").ends_with(';') && key("Name") == "{{name}}" && key("Icon") == "{{icon}}");
        // desktop-file-validate: each key once; values without the reserved field codes elsewhere.
        let mut keys: Vec<&str> = lines[1..].iter().filter_map(|l| l.split_once('=').map(|(k, _)| k)).collect();
        let n = keys.len();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), n, "a key twice");
        // The card type: the AppImage's own definition, byte for byte, and well formed.
        let x = include_str!("../linux/openhydra-mime.xml");
        assert_eq!(x, super::card_mime_xml());
        assert!(x.starts_with("<?xml") && x.matches("<mime-type ").count() == 1 && x.contains("</mime-type>") && x.trim_end().ends_with("</mime-info>"));
    }
}

/// Windows ships the .msi only (Sam, 11 Dec: the setup .exe drew 2 VirusTotal flags, the .msi none).
/// The .msi's fixes from the Windows runs of 10–11 Dec live in `wix/` (Tauri's template with marked
/// changes, plus our fragment); docs/plans-2026-12-11/windows-msi-only.md has the why and the
/// Windows checks. What can be checked off Windows is checked here.
#[cfg(test)]
mod live1211_windows_msi_only {
    fn conf() -> serde_json::Value {
        serde_json::from_str(include_str!("../tauri.conf.json")).unwrap()
    }
    const TEMPLATE: &str = include_str!("../wix/main.wxs");
    const FRAGMENT: &str = include_str!("../wix/openhydra.wxs");

    /// The setup .exe is not built on Windows, its hooks are gone, and the other systems still
    /// build everything they did ("all" there; the Windows file narrows it to the .msi).
    #[test]
    fn windows_builds_only_the_msi() {
        let win: serde_json::Value = serde_json::from_str(include_str!("../tauri.windows.conf.json")).unwrap();
        assert_eq!(win, serde_json::json!({ "bundle": { "targets": ["msi"] } }), "the Windows file sets the targets and nothing else");
        let c = conf();
        assert_eq!(c["bundle"]["targets"], "all", "macOS and Linux unchanged");
        let w = c["bundle"]["windows"].as_object().unwrap();
        assert_eq!(w.keys().collect::<Vec<_>>(), vec!["wix"], "no NSIS settings");
        for (name, text) in [("tauri.conf.json", include_str!("../tauri.conf.json")), ("tauri.windows.conf.json", include_str!("../tauri.windows.conf.json"))] {
            assert!(!text.to_lowercase().contains("nsis"), "{name} mentions NSIS");
        }
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(!dir.join("scripts/windows-installer-hooks.nsh").exists(), "the NSIS hooks are retired");
    }

    /// The .msi uses our template and fragment, every component of the fragment is referenced (an
    /// unreferenced one is silently left out), and the upgrade code is pinned to the one every
    /// earlier .msi has (Tauri's default for "OpenHydra", seen in the 10 Dec install log), so a
    /// product rename can't make the next .msi a second app.
    #[test]
    fn the_msi_uses_our_template_and_fragment() {
        let c = conf();
        let wix = &c["bundle"]["windows"]["wix"];
        assert_eq!(wix["template"], "wix/main.wxs");
        assert_eq!(wix["fragmentPaths"], serde_json::json!(["wix/openhydra.wxs"]));
        assert_eq!(wix["upgradeCode"], "1ac95039-7c46-5514-bc43-00e96c323f9e");
        let refs: Vec<&str> = wix["componentRefs"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        let ids: Vec<&str> = FRAGMENT.split("<Component Id=\"").skip(1).map(|s| &s[..s.find('"').unwrap()]).collect();
        assert!(!ids.is_empty());
        assert_eq!(refs, ids, "componentRefs = the fragment's components, in order");
        // Tauri renders the fragment with Handlebars (escaping on): it must hold no expressions.
        assert!(!FRAGMENT.contains("{{"), "no Handlebars in the fragment");
        // The `openhydra` command copies the agent sidecar by the File id Tauri gives it:
        // "Bin_" + the installed name with '-' as '_' (tauri-bundler msi/mod.rs `wix_identifier`).
        let bins: Vec<&str> = c["bundle"]["externalBin"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        assert!(bins.contains(&"binaries/openhydra-agent"));
        assert!(FRAGMENT.contains(r#"<CopyFile Id="OhCommandExe" FileId="Bin_openhydra_agent.exe" DestinationName="openhydra.exe" />"#));
        assert!(FRAGMENT.contains(r#"<Environment Id="OhPathEntry" Name="PATH" Value="[INSTALLDIR]" Action="set" Part="last" System="yes" Permanent="no" />"#));
        // No script host in our part (the setup .exe's hooks ran PowerShell).
        assert!(!FRAGMENT.to_lowercase().contains("powershell"), "PowerShell in the fragment");
    }

    /// The template and fragment outside their XML comments (ours quote Tauri's `[!Path]`).
    fn code(text: &str) -> String {
        text.split("<!--").enumerate().map(|(i, s)| if i == 0 { s } else { s.split_once("-->").map_or("", |(_, rest)| rest) }).collect()
    }

    /// D4 (Windows run 10 Dec): the link handler, its icon and the shortcuts name the program by its
    /// long path, never the 8.3 short path (`[!Path]`) Tauri's template uses. As verified on Windows
    /// (run 3, 11 Dec): the link handler's command and icon are `[INSTALLDIR]openhydra-desktop.exe`,
    /// quoted. They can't be `[#Path]` (the file's long path): they sit in the RegistryEntries
    /// component of the MainProgram feature, the file in component Path of a sub-feature, and WiX's
    /// ICE69 fails the build when a `[#file]` reference crosses features (run 3, D1: 3 × LGHT0204).
    /// The shortcuts keep `[#Path]` (same feature as the file: an ICE69 warning only).
    #[test]
    fn the_link_handler_and_shortcuts_use_the_long_path() {
        let exe = "&quot;[INSTALLDIR]openhydra-desktop.exe&quot;";
        assert!(TEMPLATE.contains(&format!(r#"<RegistryValue Type="string" Value="{exe} &quot;%1&quot;" />"#)), "the link's command");
        assert!(TEMPLATE.contains(&format!(r#"<RegistryValue Type="string" Value="{exe},0" />"#)), "its icon");
        assert!(FRAGMENT.contains(&format!(r#"Value="{exe} --hidden""#)), "the sign-in entry");
        // The exe's installed name is the package's (no mainBinaryName set; run 3: openhydra-desktop.exe).
        assert_eq!(env!("CARGO_PKG_NAME"), "openhydra-desktop");
        assert!(conf().get("mainBinaryName").is_none());
        for (name, text) in [("main.wxs", TEMPLATE), ("openhydra.wxs", FRAGMENT)] {
            let c = code(text);
            assert!(!c.contains("[!"), "{name}: a short path ([!file]) is left");
            assert!(!c.contains("~1"), "{name}: an 8.3 name");
        }
        // [#Path] only where ICE69 lets it be: the two shortcuts' targets, nowhere else.
        let all = format!("{}{}", code(TEMPLATE), code(FRAGMENT));
        assert_eq!(all.matches("[#Path]").count(), 2, "only the shortcuts use [#Path]");
        assert_eq!(TEMPLATE.matches(r#"Target="[#Path]""#).count(), 2, "both shortcuts");
        // Every quoted path names the program as a whole, after the folder (no path pieced otherwise).
        assert_eq!(all.matches("[INSTALLDIR]openhydra-desktop.exe").count(), 3);
        assert_eq!(all.matches("&quot;[INSTALLDIR]openhydra-desktop.exe&quot;").count(), 3, "each quoted");
    }

    /// D6 (Windows run 11 Dec): the link key's name is the app's, not "URL: protocol" (Tauri's
    /// template looks bundle_id up inside its loop over the protocols, where it is empty). Every
    /// other value of the template rendered (run 3's rendered main.wxs).
    #[test]
    fn the_link_key_is_named_for_the_app() {
        let c = code(TEMPLATE);
        assert!(c.contains(r#"<RegistryValue Type="string" Value="URL:co.openhydra.desktop protocol"/>"#));
        assert_eq!(conf()["identifier"], "co.openhydra.desktop", "the name follows the identifier");
        // No value of the page's own context looked up inside a loop without "../" (it renders empty).
        let mut depth = 0;
        for expr in TEMPLATE.split("{{").skip(1).map(|s| s[..s.find("}}").unwrap()].trim_matches(|c| c == '~' || c == ' ')) {
            if expr.starts_with("#each") { depth += 1; continue; }
            if expr == "/each" { depth -= 1; continue; }
            if depth > 0 && !expr.starts_with('#') && !expr.starts_with('/') && expr != "else" {
                let root = expr.split('.').next().unwrap();
                assert!(["protocol", "association", "ext", "bin", "msm", "resource_file_id", "id"].contains(&root) || expr.starts_with("../"), "{{{{{expr}}}}} inside a loop");
            }
        }
    }

    /// D3 (Windows run 10 Dec): the install folder never comes from the setup .exe's record (the
    /// key's default value) or from this user's AppData\Local; an earlier .msi's choice is kept.
    #[test]
    fn the_install_folder_ignores_the_setup_exe_and_per_user_folders() {
        assert!(TEMPLATE.contains(r#"InstallScope="perMachine""#));
        let searches: Vec<&str> = TEMPLATE.split("<RegistrySearch ").skip(1).map(|s| &s[..s.find("/>").unwrap()]).collect();
        let ours: Vec<&&str> = searches.iter().filter(|s| s.contains(r#"Key="Software\\{{manufacturer}}\\{{product_name}}""#)).collect();
        assert_eq!(ours.len(), 1, "one search of the app's key");
        assert!(ours[0].contains(r#"Name="InstallDir""#), "by name, never the default value: {}", ours[0]);
        assert!(!TEMPLATE.contains("<Property Id=\"INSTALLDIR\">"), "INSTALLDIR is not searched directly");
        assert!(TEMPLATE.contains(r#"<SetProperty Id="INSTALLDIR" Value="[OH_PREV_INSTALLDIR]" After="AppSearch" Sequence="both">"#));
        assert!(TEMPLATE.contains("<![CDATA[OH_PREV_INSTALLDIR AND NOT INSTALLDIR AND NOT (OH_PREV_INSTALLDIR ~<< LocalAppDataFolder)]]>"));
    }

    /// The template uses only the values Tauri's bundler fills in (tauri-bundler 2.10.4 msi/mod.rs):
    /// a misspelt one renders as an empty string, without an error.
    #[test]
    fn the_template_uses_only_tauris_values() {
        const TAURI: &[&str] = &[
            "product_name", "upgrade_code", "manufacturer", "version", "allow_downgrades", "banner_path",
            "dialog_image_path", "license", "icon_path", "homepage", "bundle_id", "deep_link_protocols",
            "protocol", "path_component_guid", "main_binary_path", "file_associations", "association",
            "association.ext", "ext", "association.description", "../../product_name", "binaries", "bin",
            "bin.id", "bin.guid", "bin.path", "enable_elevated_update_task", "resources", "merge_modules",
            "msm", "msm.name", "msm.path", "resource_file_ids", "resource_file_id", "component_group_refs",
            "component_refs", "feature_group_refs", "feature_refs", "merge_refs", "id", "install_webview",
            "download_bootstrapper", "webview_installer_args", "webview2_bootstrapper_path",
            "webview2_installer_path", "minimum_webview2_version",
        ];
        for expr in TEMPLATE.split("{{").skip(1).map(|s| &s[..s.find("}}").unwrap()]) {
            let e = expr.trim_matches(|c| c == '~' || c == ' ');
            if e.starts_with('/') || e == "else" { continue; }
            let e = e.trim_start_matches('#').trim_start_matches("if ").trim_start_matches("unless ").trim_start_matches("each ");
            let name = e.split(" as ").next().unwrap().trim();
            assert!(TAURI.contains(&name), "{{{{{expr}}}}} isn't one of Tauri's values");
        }
    }

    /// A setup .exe install of the person installing is removed by its own uninstaller, only when it
    /// is OpenHydra's, before this install writes its registry values; a failure doesn't stop the
    /// install. The leftovers are removed only when they are ours.
    #[test]
    fn a_setup_exe_install_is_removed_by_its_own_uninstaller() {
        let only_ours = r#"OH_NSIS_UNINSTALL ~>< "\uninstall.exe" AND OH_NSIS_PUBLISHER = "openhydra" AND OH_NSIS_DIR AND NOT REMOVE"#;
        assert_eq!(FRAGMENT.matches(only_ours).count(), 2, "the command and the action, same condition");
        assert!(FRAGMENT.contains(r#"Value="[OH_NSIS_UNINSTALL] /S _?=[OH_NSIS_DIR]""#), "silent, in place (waited for)");
        assert!(FRAGMENT.contains(r#"<CustomAction Id="OhRemoveSetupExeInstall" BinaryKey="WixCA" DllEntry="WixQuietExec" Execute="deferred" Impersonate="yes" Return="ignore" />"#));
        assert!(FRAGMENT.contains(r#"<Custom Action="OhRemoveSetupExeInstall" Before="RemoveRegistryValues">"#));
        assert!(FRAGMENT.contains(r#"Key="Software\Microsoft\Windows\CurrentVersion\Uninstall\OpenHydra" Name="UninstallString""#));
        // `.openhydra`: what Tauri's uninstall leaves (empty default and backup) or ours, nothing else.
        assert!(FRAGMENT.contains(r#"<Condition><![CDATA[(NOT OH_CU_EXT OR OH_CU_EXT = "OpenHydra Card") AND (NOT OH_CU_EXT_BACKUP OR OH_CU_EXT_BACKUP = "OpenHydra Card")]]></Condition>"#));
        // The link handler and the card class: only when they start an openhydra-desktop.exe.
        assert!(FRAGMENT.contains(r#"<Condition><![CDATA[OH_CU_LINK_CMD ~>< "\openhydra-desktop.exe"]]></Condition>"#));
        assert!(FRAGMENT.contains(r#"<Condition><![CDATA[OH_CU_CARD_CMD ~>< "\openhydra-desktop.exe"]]></Condition>"#));
        // Each removal is the key it names, on install only.
        assert_eq!(FRAGMENT.matches(r#"Action="removeOnInstall""#).count(), 3);
        assert!(!FRAGMENT.contains("removeOnUninstall") && !FRAGMENT.contains("<RemoveFile"), "nothing else is deleted");
        // D2 (Windows run 11 Dec): the setup .exe's folder record (the key's default value) goes when
        // no setup .exe install is there, or when this install removes the one there is: the
        // condition is decided while costing, before that uninstaller has run, so it can't wait for
        // the install to be gone. Never while a setup .exe install this .msi doesn't remove stays.
        let folder = r#"OH_NSIS_DIR AND (NOT OH_NSIS_UNINSTALL OR (OH_NSIS_UNINSTALL ~>< "\uninstall.exe" AND OH_NSIS_PUBLISHER = "openhydra"))"#;
        assert!(FRAGMENT.contains(&format!("<Condition><![CDATA[{folder}]]></Condition>")), "the folder record's condition");
        assert!(only_ours.starts_with(r#"OH_NSIS_UNINSTALL ~>< "\uninstall.exe" AND OH_NSIS_PUBLISHER = "openhydra""#), "the same install section 2 removes");
        // Only that value: no Name (the default value), no "-" (which would delete the whole key).
        assert!(FRAGMENT.contains(r#"<RemoveRegistryValue Id="OhRemoveNsisDir" Root="HKCU" Key="Software\openhydra\OpenHydra" />"#));
        assert_eq!(FRAGMENT.matches("<RemoveRegistryValue ").count(), 1);
        // The sign-in entry follows the app to its new folder, in the app's own format (the long
        // path from [INSTALLDIR]: [#Path] fails ICE69 here, run 3 D1).
        assert!(FRAGMENT.contains(r#"Name="co.openhydra.desktop" Type="string" Value="&quot;[INSTALLDIR]openhydra-desktop.exe&quot; --hidden" KeyPath="yes""#));
        assert_eq!(crate::login_item::run_value(std::path::Path::new("X")), "\"X\" --hidden");
        assert_eq!(crate::login_item::entry_name("co.openhydra.desktop", false), "co.openhydra.desktop");
        assert_eq!(conf()["identifier"], "co.openhydra.desktop");
    }
}

/// Windows confirm run 11 Dec: the first state is the saved settings and what is in memory, made
/// without any slow probe (hardware, engines, identity).
#[cfg(test)]
mod live1211_first_state {
    #[test]
    fn the_first_state_runs_no_slow_probe() {
        let saved = super::Settings { gateway_port: 16600, public_network: false, ..super::Settings::default() };
        let state = super::AppState {
            provider: std::sync::Arc::new(std::sync::Mutex::new(super::Role::new(&super::PROVIDER_PID))),
            gateway: std::sync::Arc::new(std::sync::Mutex::new(super::Role::new(&super::GATEWAY_PID))),
            settings: std::sync::Mutex::new(saved),
            resumed_on_launch: std::sync::atomic::AtomicBool::new(false),
            share_policy_reset: std::sync::atomic::AtomicBool::new(false),
            schedule_reset: std::sync::atomic::AtomicBool::new(false),
            global_approval: std::sync::Mutex::new(super::GlobalExposure::default()),
        };
        let before = super::SLOW_PROBES.with(|c| c.get());
        let t = std::time::Instant::now();
        let st = super::full_state(&state);
        assert_eq!(super::SLOW_PROBES.with(|c| c.get()), before, "no slow probe");
        assert!(t.elapsed() < std::time::Duration::from_millis(500), "{:?}", t.elapsed());
        assert_eq!((st.settings.gateway_port, st.settings.public_network), (16600, false), "the saved settings at once");
        // The counter sees a slow probe (the control). The cache is filled first, so the control counts
        // without running engine detection (which would ask the engines on this computer's standard
        // ports: ENGINE-CONTACT-AUDIT.md 1b, 21 Dec 2026).
        super::remember_local_models(&[]);
        let _ = super::local_models();
        assert!(super::SLOW_PROBES.with(|c| c.get()) > before);
    }
}

/// Linux confirm run 11 Dec (B2): the settings file (and every file `write_atomic` writes) is this
/// user's only from the first byte, under a permissive umask too, on every path (it came out 0664
/// after a save that followed an unreadable file).
#[cfg(all(test, unix))]
mod live1211_private_writes {
    #[test]
    fn the_settings_file_is_owner_only_from_its_first_write() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("desktop.json");
        std::fs::write(&path, "{ not json").unwrap();
        // SAFETY: umask only changes this process's file-creation mask; restored below.
        let old = unsafe { libc::umask(0o002) };
        let (s, unreadable) = super::load_settings_from(&path);
        let saved = super::store_settings_at(&path, &s);
        let other = dir.path().join("sessions.json");
        let w = super::write_atomic(&other, "[]");
        unsafe { libc::umask(old) };
        assert!(unreadable.is_some());
        saved.unwrap();
        w.unwrap();
        for f in [&path, &other] {
            assert_eq!(std::fs::metadata(f).unwrap().permissions().mode() & 0o777, 0o600, "{}", f.display());
        }
    }
}

/// Live run 10 Dec, defect 5: an unreachable provider reaches the chat as the gateway's plain
/// sentence with its code, never "gateway 503 …" or transport text.
#[cfg(test)]
mod live1210_unreachable {
    #[test]
    fn the_chat_shows_the_plain_sentence_and_code() {
        let plain = "The peer that shares m couldn't be reached. It may be off or asleep, or this device and the peer are both behind routers and no relay could connect them. Try again later.";
        for code in ["provider_unreachable", "relays_busy"] {
            let err = serde_json::json!({ "type": code, "message": plain });
            let v = super::error_event(503, &err);
            assert_eq!((v["message"].as_str(), v["code"].as_str()), (Some(plain), Some(code)), "{v}");
            let body = serde_json::json!({ "error": err }).to_string();
            assert_eq!(super::gateway_error(503, &body), plain);
        }
    }
}

/// Live run 10 Dec, defect 2 on the app's side: the source the app shows and puts on a card is the
/// one of the engine the app shares with (its engine setting; `auto` = the first that lists it).
#[cfg(test)]
mod live1210_sources {
    #[test]
    fn the_app_asks_for_the_serving_engines_source() {
        let src = include_str!("main.rs");
        let body = |f: &str| {
            let at = src.find(f).unwrap_or_else(|| panic!("{f}"));
            src[at..at + src[at..].find("\n}\n").unwrap()].to_string()
        };
        let export = body("\nfn export_card(");
        assert!(export.contains(".arg(\"--engine-kind\")") && export.contains("provider_engine_kind()"), "card export is told the engine");
        let located = body("\nfn located_link(");
        assert!(located.contains("openhydra_agent::model_source::serving_engine("), "{located}");
        // Run 3 follow-up: "Where it came from" and the card maker's choice follow the evidence rule.
        assert!(located.contains("openhydra_agent::model_source::link_with_evidence(&l, &openhydra_agent::model_source::published_evidence)"), "{located}");
        // The kind passed is the one the sharing process is started with (`engine_args`).
        assert!(body("\nfn provider_engine_kind()").contains("engine_args(&s.engine_kind, \"\")[1]"));
    }
}

/// Items 7 and 8 (11 Dec 2026): every made-cards answer is marked out of date where the model
/// changed, the way `card export` finds the model (with the serving engine's source), and the status
/// snapshot carries the gateway's held-card warnings.
#[cfg(test)]
mod item7_stale_cards {
    /// First start of the real app with the stale-card look (12 Dec): opening My cards panicked with
    /// "Cannot drop a runtime in a context where blocking is not allowed". The look at this computer's
    /// engines makes a blocking web client, and the commands that run it are on async runtime threads.
    /// Run what the look does on such a thread (a blocking web client made, used and dropped): it must
    /// come back, not take the thread down. The client asks a dead local port, not the engines on this
    /// computer (the look itself would run engine detection on every standard port:
    /// ENGINE-CONTACT-AUDIT.md 1a, 21 Dec 2026).
    #[test]
    fn the_stale_card_look_survives_an_async_runtime_thread() {
        let looked = tauri::async_runtime::block_on(tauri::async_runtime::spawn(async move {
            crate::off_the_async_threads(|| {
                let c = openhydra_agent::http::ReqwestClient::with_connect_timeout(std::time::Duration::from_secs(1)).expect("a blocking web client");
                let _ = openhydra_agent::adapter::HttpClient::get(&c, "http://127.0.0.1:9/api/tags");
            })
            .is_some()
        }));
        assert!(matches!(looked, Ok(true)), "the look came back from an async thread: {looked:?}");
    }

    #[test]
    fn made_card_lists_are_marked_and_the_snapshot_carries_card_drift() {
        let src = include_str!("main.rs");
        let body = |f: &str| {
            let at = src.find(f).unwrap_or_else(|| panic!("{f}"));
            src[at..at + src[at..].find("\n}\n").unwrap()].to_string()
        };
        for f in ["\nfn made_cards(", "\nfn forget_made_card(", "\nfn cancel_made_card("] {
            assert!(body(f).contains("with_out_of_date(with_paused(") || body(f).contains(".map(|l| with_out_of_date(l, &policy))"), "{f}");
        }
        assert!(body("\nfn start_new_made_cards(").contains("Ok(made_cards())"));
        let mark = body("\nfn with_out_of_date(");
        assert!(mark.contains("off_the_async_threads(|| openhydra_agent::card_drift::engines_and_statements_now(&models, policy, Some(&provider_engine_kind())))"), "the look runs off the async threads: {mark}");
        // Run 3 (11 Dec): the same look says which cards' models aren't served now, once it lasted.
        assert!(mark.contains("list.mark_not_serving(|m| watch.settle(m, openhydra_agent::made_cards::serving_now(engines, now.contains_key(m)), at))"), "{mark}");
        assert!(mark.contains("if own_engine_address().is_some_and(|a| a.is_empty()) {"), "not said for an engine address this look doesn't ask");
        assert!(mark.contains("list.live_models()"), "expired and cancelled cards aren't looked at");
        assert!(body("\nasync fn status_snapshot(").contains("base[\"card_drift\"] = drift;"));
        assert!(body("\nasync fn status_snapshot(").contains("fetch_status(GATEWAY_STATUS_PORT, \"/status/card-drift\")"));
    }
}

/// Cards-access L6 and link design §9: the desktop's card and source commands.
#[cfg(test)]
mod holder_cards_l6 {
    use super::*;

    struct Rig {
        dir: tempfile::TempDir,
        made: PathBuf,
        key: PathBuf,
        id: openhydra_agent::Identity,
    }

    fn rig() -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let id = openhydra_agent::Identity::load_or_create(&dir.path().join("desktop-provider.key")).unwrap();
        Rig { made: dir.path().join("made-cards.json"), key: dir.path().join("card-links.key"), dir, id }
    }

    /// A holder card for `model` made at `now`, kept active; its link with the key.
    fn holder(r: &Rig, model: &str, now: u64) -> (openhydra_agent::Card, String) {
        let salt = openhydra_agent::made_cards::new_card_salt();
        let secret = openhydra_agent::made_cards::derive_secret(&r.key, &salt).unwrap();
        let detected = openhydra_agent::adapter::DetectedModel {
            engine_ref: model.into(), canonical_id: String::new(), family: String::new(), params: String::new(),
            quant: String::new(), size_bytes: 0, weight_digest: String::new(),
            tool_calling: Default::default(),
            decision: Default::default(),
        };
        let mut c = openhydra_agent::build_card(&detected, model, &r.id.openhydra_peer_id, now, 3_600, Default::default(), None, None);
        c.holder_key = secret.public_key_hex();
        let c = openhydra_agent::sign_card(c, &r.id.keypair).unwrap();
        openhydra_agent::made_cards::record_holder(&r.made, &c, &salt, now).unwrap();
        let link = openhydra_agent::CardLink { card: c.clone(), holder_secret: Some(secret) }.to_magnet().unwrap();
        (c, link)
    }

    /// The key's text as a link or file carries it (`holder_secret`), from the card's link.
    fn seed_text(link: &str) -> String {
        let json = openhydra_agent::CardLink::parse(link).unwrap().to_file_json().unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        v["holder_secret"].as_str().unwrap().to_string()
    }

    fn policy(json: &str) -> openhydra_agent::SharePolicy {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn every_start_of_sharing_passes_the_holder_and_source_files() {
        let dir = std::path::Path::new("/x/.openhydra");
        let a = holder_and_source_args(dir);
        // Joined as the system joins paths (`\` on Windows; Windows run 10 Dec).
        let at = |f: &str| dir.join(f).to_string_lossy().into_owned();
        assert_eq!(a, ["--made-cards-file".to_string(), at("made-cards.json"), "--card-uses-file".into(), at("card-uses.json"), "--model-sources-file".into(), at("model-sources.json")]);
        // Sharing starts in one place (the button, the tray, a restart and resume-on-launch all call
        // it), and it passes them.
        let src = include_str!("main.rs");
        let at = src.find("\nfn start_provider_now(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("sub.extend(holder_and_source_args(&openhydra_dir()));"));
        assert_eq!(src.matches("vec![\"provide\".to_string()]").count(), 1, "no other place builds a provide command line");
    }

    /// `save_share_policy` asks once per model newly shared with card holders: not again on the next
    /// save, not for a model that already was; an uncensored one gets the uncensored question.
    #[test]
    fn the_holder_question_is_asked_once_per_new_holder_model() {
        let before = policy(r#"{"version":3,"mode":"list","models":["a","b"],"scopes":{"a":"private","b":"holder"}}"#);
        let mut after = policy(r#"{"version":3,"mode":"list","models":["a","b","c"],"scopes":{"a":"holder","b":"holder","c":"global"}}"#);
        after.normalize_holder_bindings();
        assert_eq!(new_holder_models(&after, &before), vec!["a".to_string()], "only the newly holder one");
        assert!(new_holder_models(&after, &after).is_empty(), "the next save asks nothing");
        let unshared = policy(r#"{"version":3,"mode":"list","models":[],"scopes":{"z":"holder"}}"#);
        assert!(new_holder_models(&unshared, &before).is_empty(), "not shared: nothing to ask");
        let (title, body) = holder_question(&["a".to_string()]);
        assert_eq!(title, "Let card holders use a?");
        assert!(body.starts_with("People you send a card to will be able to send requests to a.") && !body.contains("swarm"), "{body}");
        // D10: an uncensored holder model is asked about with the uncensored question, worded for card holders.
        let prev = policy(r#"{"version":3,"mode":"list","models":["x-abliterated"],"scopes":{"x-abliterated":"private"}}"#);
        let mut next = policy(r#"{"version":3,"mode":"list","models":["x-abliterated"],"scopes":{"x-abliterated":"holder"},"uncensored_consent":{"x-abliterated":1}}"#);
        assert_eq!(new_uncensored_agreements(&mut next, &prev), vec!["x-abliterated".to_string()]);
        let q = uncensored_question(&["x-abliterated".into()], None, true, true);
        assert!(q.contains("Anyone who holds a card for it"), "{q}");
        // The save writes the "no group" binding (D23) before anything else.
        let src = include_str!("main.rs");
        let at = src.find("\nfn save_share_policy(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let (norm, ask, write) = (body.find("normalize_holder_bindings()").unwrap(), body.find("confirm_holder(").unwrap(), body.find("persist_share_policy_over(").unwrap());
        assert!(norm < ask && ask < write);
    }

    #[test]
    fn card_link_answers_with_the_key_and_refuses_a_cancelled_card() {
        let r = rig();
        let now = now_unix_ms();
        let (c, link) = holder(&r, "qwen2.5:0.5b", now);
        let own = r.id.libp2p_peer_id.to_string();
        assert_eq!(card_link_at(&r.made, &r.key, &c.holder_key[..8], Some(&own), now).unwrap(), link);
        let p = policy(r#"{"version":3,"mode":"list","models":["qwen2.5:0.5b"],"scopes":{"qwen2.5:0.5b":"holder"}}"#);
        let after = cancel_made_card_at(&r.made, &c.holder_key[..8], Some(&own), &p, now).unwrap();
        assert_eq!(after.cards[0].access.as_ref().unwrap().state, "cancelled");
        let err = card_link_at(&r.made, &r.key, &c.holder_key[..8], Some(&own), now).unwrap_err();
        assert!(err.contains("cancelled") && !err.contains(&seed_text(&link)), "{err}");
        assert!(cancel_made_card_at(&r.made, &c.holder_key[..8], Some(&own), &p, now).is_ok(), "cancelling again changes nothing");
    }

    #[test]
    fn my_cards_shows_active_paused_cancelled_and_expired() {
        let r = rig();
        let now = now_unix_ms();
        let own = r.id.libp2p_peer_id.to_string();
        let (_c, _) = holder(&r, "qwen2.5:0.5b", now);
        let holder_scope = policy(r#"{"version":3,"mode":"list","models":["qwen2.5:0.5b"],"scopes":{"qwen2.5:0.5b":"holder"}}"#);
        let private_scope = policy(r#"{"version":3,"mode":"list","models":["qwen2.5:0.5b"],"scopes":{"qwen2.5:0.5b":"private"}}"#);
        let list = |p: &openhydra_agent::SharePolicy, at: u64| with_paused(openhydra_agent::made_cards::read(&r.made, Some(&own), at), p).cards[0].access.clone().unwrap().state;
        assert_eq!(list(&holder_scope, now), "active");
        assert_eq!(list(&private_scope, now), "paused", "D9");
        assert_eq!(list(&holder_scope, now + 3_600_000), "expired");
    }

    /// No command's answer but `card_link`'s carries a card's key (the positive control is card_link).
    #[test]
    fn no_answer_but_card_links_carries_the_key() {
        let r = rig();
        let now = now_unix_ms();
        let own = r.id.libp2p_peer_id.to_string();
        let (c, link) = holder(&r, "qwen2.5:0.5b", now);
        let seed = seed_text(&link);
        assert_eq!(seed.len(), 43);
        let p = policy(r#"{"version":3,"mode":"list","models":["qwen2.5:0.5b"],"scopes":{"qwen2.5:0.5b":"holder"}}"#);
        // What the sharing process writes when the card is used.
        let uses = openhydra_agent::holder_gate::CardUses::from_file(r.dir.path().join("card-uses.json"));
        uses.record(&c.holder_key, "12D3KooWsomeone", now);
        let cards_json = r.dir.path().join("cards.json");
        let replies: Vec<(&str, String)> = vec![
            ("made_cards", serde_json::to_string(&with_paused(openhydra_agent::made_cards::read(&r.made, Some(&own), now), &p)).unwrap()),
            ("export_card", serde_json::to_string(&without_key(openhydra_agent::CardExport { card: c.clone(), magnet: link.clone(), summary: openhydra_agent::cards::make_summary(&c, &r.id).ok() })).unwrap()),
            ("card_summary", serde_json::to_string(&card_summary_reply(Some(&c), true, true, &|c| openhydra_agent::cards::make_summary(c, &r.id))).unwrap()),
            ("preview_card", serde_json::to_string(&previewed(&link, now).unwrap()).unwrap()),
            ("import_card", serde_json::to_string(&import_card_at(&cards_json, &link, now).unwrap()).unwrap()),
            ("card_uses", serde_json::to_string(&card_uses_at(&r.dir.path().join("card-uses.json"), now)).unwrap()),
            ("list_cards", serde_json::to_string(&openhydra_agent::cards::CardStore::new(cards_json.clone()).valid_cards(now)).unwrap()),
            ("cancel_made_card", serde_json::to_string(&cancel_made_card_at(&r.made, &c.holder_key, Some(&own), &p, now).unwrap()).unwrap()),
        ];
        // The card open flow's commands (card_open_flow covers their events and logs too).
        let mut replies = replies;
        let q = card_arrivals::PendingCards::default();
        q.0.lock().unwrap().offer(link.clone(), card_arrivals::Source::Link, std::time::Instant::now());
        let a = q.0.lock().unwrap().peek().cloned().unwrap();
        let ctx = card_arrivals::ArrivalContext { public_network: true, ..Default::default() };
        replies.push(("peek_pending_card", serde_json::to_string(&card_arrivals::view(&a, 1, now, &ctx)).unwrap()));
        replies.push(("import_pending_card", serde_json::to_string(&import_arrival_at(&q, a.id, &r.dir.path().join("cards2.json"), now).unwrap()).unwrap()));
        for (cmd, reply) in &replies {
            assert!(!reply.contains(&seed) && !reply.contains(&link) && !reply.contains("holder_secret"), "{cmd}'s answer carries the key");
        }
        // The control: the link (before the cancel above) does carry it.
        assert!(link.len() > 100 && openhydra_agent::CardLink::parse(&link).unwrap().key_state() == openhydra_agent::HolderKeyState::Present);
        // The files the page can't read hold it only where they should: the holder's card-secrets.json.
        assert!(std::fs::read_to_string(r.dir.path().join("card-secrets.json")).unwrap().contains("openhydra:card:"));
        assert!(!std::fs::read_to_string(&r.made).unwrap().contains(&seed));
    }

    #[test]
    fn add_a_card_says_holder_or_missing_key_and_keeps_the_key_apart() {
        let r = rig();
        let now = now_unix_ms();
        let (c, link) = holder(&r, "qwen2.5:0.5b", now);
        let shown = previewed(&link, now).unwrap();
        assert_eq!(shown.verdict, "holder");
        assert!(shown.text.starts_with("A card that works as a key. Anyone who has this link can use qwen2.5:0.5b"));
        let bare = c.to_magnet().unwrap();
        let shown = previewed(&bare, now).unwrap();
        assert_eq!((shown.verdict, shown.text.as_str()), ("nokey", "This card is missing its key. Ask the person who sent it for the full link."));
        let cards = r.dir.path().join("cards.json");
        assert_eq!(import_card_at(&cards, &bare, now).unwrap_err(), "This card is missing its key. Ask the person who sent it for the full link.");
        assert!(!cards.exists());
        import_card_at(&cards, &link, now).unwrap();
        let secrets = r.dir.path().join("card-secrets.json");
        assert!(secrets.exists());
        // Removing it (the page's Remove) deletes its key too.
        openhydra_agent::cards::remove_card(&cards, &c.libp2p_peer_id, &c.model_id).unwrap();
        assert!(!std::fs::read_to_string(&secrets).unwrap().contains(&c.holder_key));
        // A public card keeps its old verdict and fields.
        let mut p = openhydra_agent::build_card(&openhydra_agent::adapter::DetectedModel {
            engine_ref: "m".into(), canonical_id: String::new(), family: String::new(), params: String::new(), quant: String::new(), size_bytes: 0, weight_digest: String::new(),
            tool_calling: Default::default(),
            decision: Default::default(),
        }, "m", &r.id.openhydra_peer_id, now, 3_600, Default::default(), None, None);
        p.region = None;
        let p = openhydra_agent::sign_card(p, &r.id.keypair).unwrap();
        let shown = serde_json::to_value(previewed(&p.to_magnet().unwrap(), now).unwrap()).unwrap();
        assert_eq!((shown["verdict"].as_str(), shown["model_id"].as_str()), (Some("public"), Some("m")), "the card's own fields stay at the top");
    }

    /// Link design §3.3: no request at all off the public network (a private deployment), however
    /// the source was typed; on it, at most two, to the publisher only; a missing repo is refused.
    #[test]
    fn a_typed_source_asks_nobody_off_the_public_network() {
        let panics = |_: &openhydra_agent::weights_check::Request| -> Result<(u16, Vec<u8>), openhydra_agent::weights_check::NetError> {
            panic!("no request may be made off the public network")
        };
        let (entry, r) = check_source("m", Some("unsloth/gemma-3-4b-it-GGUF"), false, Some(&format!("sha256:{}", "ab".repeat(32))), &panics, &|| None).unwrap();
        assert_eq!((r.link.as_deref(), r.exists, r.file_in_repo), (Some("hf:unsloth/gemma-3-4b-it-GGUF@main"), None, None));
        assert_eq!(entry.as_deref(), Some("hf:unsloth/gemma-3-4b-it-GGUF@main"));
        assert!(r.text.contains("wasn't checked"));
        // Not a source: refused, nothing asked.
        assert!(check_source("m", Some("https://evil.example/x"), true, None, &panics, &|| None).unwrap_err().starts_with("That isn't a source."));
        // Removed: the found one is shown again.
        let (entry, r) = check_source("m", None, true, None, &panics, &|| Some("ollama:library/qwen2.5@0.5b".into())).unwrap();
        assert_eq!((entry, r.link.as_deref()), (None, Some("ollama:library/qwen2.5@0.5b")));
        // On the public network: the publisher is asked; a missing repository is refused (nothing kept).
        let missing = |req: &openhydra_agent::weights_check::Request| -> Result<(u16, Vec<u8>), openhydra_agent::weights_check::NetError> {
            assert!(req.url.starts_with("https://huggingface.co/"), "{}", req.url);
            Ok((404, Vec::new()))
        };
        assert!(check_source("m", Some("nobody/nothing"), true, None, &missing, &|| None).unwrap_err().contains("wasn't found, or isn't public"));
    }

    /// Review 1, M3: the checks hold no copy of the policy; a change saved while they ran is kept,
    /// and only this model's source is written.
    #[test]
    fn a_source_save_never_undoes_a_share_change_made_meanwhile() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        policy(r#"{"version":3,"mode":"list","models":["a","b"],"scopes":{"b":"global"},"global_consent":{"b":1}}"#).write_atomic(&path).unwrap();
        let slow = |_: &openhydra_agent::weights_check::Request| -> Result<(u16, Vec<u8>), openhydra_agent::weights_check::NetError> {
            Ok((200, br#"{"id":"unsloth/g","private":false}"#.to_vec()))
        };
        let (entry, _) = check_source("a", Some("unsloth/g"), true, None, &slow, &|| None).unwrap();
        // Meanwhile the user stops sharing b.
        let mut changed = openhydra_agent::SharePolicy::load(&path).unwrap();
        changed.models.remove("b");
        changed.write_atomic(&path).unwrap();
        apply_source(&path, "a", entry).unwrap();
        let after = openhydra_agent::SharePolicy::load(&path).unwrap();
        assert!(!after.is_shared("b"), "the change made meanwhile is kept");
        assert_eq!(after.source_of("a"), Some("hf:unsloth/g@main"));
        apply_source(&path, "a", None).unwrap();
        assert_eq!(openhydra_agent::SharePolicy::load(&path).unwrap().source_of("a"), None);
        // Every app writer of the policy holds the same lock.
        let src = include_str!("main.rs");
        for f in ["\nfn save_share_policy(", "\nfn reset_share_policy(", "\nfn ensure_valid_share_policy(", "\nasync fn set_model_source("] {
            let at = src.find(f).unwrap();
            let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
            assert!(body.contains("SHARE_POLICY_WRITE.lock()"), "{f}");
        }
    }

    #[test]
    fn the_card_makers_source_choices() {
        let guess = || Some(("hf:lmstudio-community/x@main".to_string(), true));
        let found = || Some(("ollama:library/qwen2.5@0.5b".to_string(), false));
        assert!(export_source_args(false, false, false, &guess).is_empty(), "a guess goes on only when ticked");
        assert_eq!(export_source_args(false, true, false, &guess), ["--source", "hf:lmstudio-community/x@main"]);
        assert!(export_source_args(false, true, false, &found).is_empty(), "a found source goes on by itself (card export finds it)");
        assert_eq!(export_source_args(true, true, true, &guess), ["--holder", "--no-source"], "leave it off: older apps can open the card");
        assert_eq!(model_source_view(None, found()).found, "local");
        assert_eq!(model_source_view(None, found()).text, "From qwen2.5:0.5b in the Ollama library. Found on this device.");
        assert_eq!(model_source_view(None, guess()).text, "Probably from lmstudio-community/x on Hugging Face (from the folder it is in).");
        // Run 3 (11 Dec): an Ollama model's source comes from its name: a guess, said as one.
        let named = || Some(("ollama:library/stale@latest".to_string(), true));
        assert_eq!(model_source_view(None, named()).found, "guess");
        assert_eq!(model_source_view(None, named()).text, "Probably from stale:latest in the Ollama library (from the model's name: Ollama doesn't record where a model was downloaded from).");
        assert!(export_source_args(false, false, false, &named).is_empty(), "on a card only when ticked");
        assert_eq!(model_source_view(Some("hf:unsloth/g@main"), found()).found, "typed");
        assert_eq!(model_source_view(None, None).found, "none");
    }

    #[test]
    fn a_holder_cards_failure_reaches_the_page_in_plain_words() {
        let holder = serde_json::json!({ "type": "card_provider_unavailable", "message": "qwen2.5:0.5b: the card's peer isn't taking requests with this card (it may have been cancelled, or the model is paused or not shared right now). A card that works as a key is used only with its own peer, so nothing else was tried.",
            "openhydra": { "private": true, "reason": "closed", "alternatives": 0, "fallback": "never" } });
        let ev = error_event(503, &holder);
        assert_eq!(ev["message"], holder["message"], "already plain: unchanged");
        assert_eq!(ev["details"]["reason"], "closed");
        let private = serde_json::json!({ "type": "card_provider_unavailable", "message": "m: the swarm's provider is offline. This private model is never sent outside its swarm, so nothing else was tried.",
            "openhydra": { "private": true, "reason": "offline" } });
        let ev = error_event(503, &private);
        assert!(!ev["message"].as_str().unwrap().contains("swarm"), "{}", ev["message"]);
        let body = serde_json::json!({ "error": holder }).to_string();
        let text = gateway_error(503, &body);
        assert!(!text.starts_with("gateway 503") && text.starts_with("qwen2.5:0.5b: the card's peer"), "{text}");
    }
}

/// Card preview contract 3.2–3.4: the share sheet's web link.
#[cfg(test)]
mod card_preview_links {
    use super::*;

    #[test]
    fn the_summary_is_given_except_in_the_contracts_cases() {
        let dir = tempfile::tempdir().unwrap();
        let id = openhydra_agent::Identity::load_or_create(&dir.path().join("k.key")).unwrap();
        let other = openhydra_agent::Identity::load_or_create(&dir.path().join("o.key")).unwrap();
        let detected = openhydra_agent::adapter::DetectedModel {
            engine_ref: "qwen2.5:0.5b".into(), canonical_id: String::new(), family: String::new(), params: String::new(),
            quant: String::new(), size_bytes: 0, weight_digest: String::new(),
            tool_calling: Default::default(),
            decision: Default::default(),
        };
        let card = openhydra_agent::sign_card(openhydra_agent::build_card(&detected, "qwen2.5:0.5b", &id.openhydra_peer_id, now_unix_ms(), 3_600, Default::default(), None, None), &id.keypair).unwrap();
        let make = |c: &openhydra_agent::Card| openhydra_agent::cards::make_summary(c, &id);
        let made = card_summary_reply(Some(&card), true, true, &make);
        let s = made.summary.clone().expect("a summary");
        assert_eq!(made.plain_because, None);
        assert!(openhydra_agent::card_summary::verify_summary(&s).is_ok());
        assert_eq!(card_summary_reply(Some(&card), true, false, &make).plain_because, Some("off"), "the build constant");
        assert_eq!(card_summary_reply(Some(&card), false, true, &make).plain_because, Some("turned_off"));
        assert_eq!(card_summary_reply(None, true, true, &make).plain_because, Some("not_made_here"), "an imported card");
        let theirs = |c: &openhydra_agent::Card| openhydra_agent::cards::make_summary(c, &other);
        assert_eq!(card_summary_reply(Some(&card), true, true, &theirs).plain_because, Some("not_made_here"), "another key");
        assert_eq!(card_summary_reply(Some(&card), true, true, &|_| Err("bad".into())).plain_because, Some("cant_make"));
        // The links, and the X check (a web address counts as 23 characters, whatever its length).
        let magnet = card.to_magnet().unwrap();
        let web = openhydra_agent::card_summary::web_link(Some(&s), &magnet);
        assert!(web.starts_with("https://openhydra.co/c/") && web.ends_with(&format!("#{magnet}")));
        assert_eq!(openhydra_agent::card_summary::web_link(None, &magnet), format!("https://openhydra.co/card#{magnet}"));
        let text = "Try qwen2.5:0.5b on OpenHydra, signed by its computer.";
        assert!(text.chars().count() + 1 + 23 <= 280);
        // Owner, 11 Dec 2026: the website's preview function is parked; the app hands out plain links.
        const { assert!(!CARD_PREVIEW_LINKS, "this build hands out plain /card# links") };
    }
}

/// The share sheet's "Save image…".
#[cfg(test)]
mod save_card_image_tests {
    use super::*;

    /// A real 1×1 PNG.
    const PNG_1X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

    #[test]
    fn only_a_png_within_the_cap_is_accepted() {
        let png = card_image_bytes(PNG_1X1).unwrap();
        assert_eq!(&png[..8], &PNG_SIGNATURE);
        assert!(card_image_bytes(PNG_1X1.replace('+', "-").replace('/', "_").trim_end_matches('=')).is_ok(), "URL-safe, unpadded");
        assert_eq!(card_image_bytes("aGVsbG8gd29ybGQgdGhpcyBpcyBub3QgYSBwbmc=").unwrap_err(), "That isn't a PNG picture.");
        // A signature, then junk, no IEND.
        let mut junk = PNG_SIGNATURE.to_vec();
        junk.extend_from_slice(&[7u8; 40]);
        assert_eq!(card_image_bytes(&b64(&junk)).unwrap_err(), "That isn't a PNG picture.");
        // An IEND without the signature.
        let mut tail = vec![0u8; 20];
        tail.extend_from_slice(&PNG_IEND);
        assert_eq!(card_image_bytes(&b64(&tail)).unwrap_err(), "That isn't a PNG picture.");
        assert_eq!(card_image_bytes("not base64!").unwrap_err(), "The picture couldn't be read.");
        assert_eq!(card_image_bytes("A").unwrap_err(), "The picture couldn't be read.");
        // Over the cap: refused before decoding (a valid PNG just over 3 MB, and a huge string).
        let mut big = PNG_SIGNATURE.to_vec();
        big.resize(MAX_CARD_IMAGE_BYTES + 1 - PNG_IEND.len(), 0);
        big.extend_from_slice(&PNG_IEND);
        assert_eq!(card_image_bytes(&b64(&big)).unwrap_err(), "The picture is too large to save (over 3 MB).");
        let mut at_cap = PNG_SIGNATURE.to_vec();
        at_cap.resize(MAX_CARD_IMAGE_BYTES - PNG_IEND.len(), 0);
        at_cap.extend_from_slice(&PNG_IEND);
        assert!(card_image_bytes(&b64(&at_cap)).is_ok(), "exactly 3 MB is accepted");
        assert!(card_image_bytes(&"A".repeat(64 * 1024 * 1024)).is_err());
    }

    fn b64(data: &[u8]) -> String {
        const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for c in data.chunks(3) {
            let n = (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
            for i in 0..=c.len() {
                out.push(A[((n >> (18 - 6 * i)) & 63) as usize] as char);
            }
        }
        out
    }

    #[test]
    fn the_suggested_name_is_safe() {
        assert_eq!(card_image_file_name("qwen2.5:0.5b"), "qwen2.5-0.5b card.png");
        assert_eq!(card_image_file_name("Qwen/Qwen2.5-7B-Instruct"), "Qwen-Qwen2.5-7B-Instruct card.png");
        assert_eq!(card_image_file_name("../../etc/passwd"), "etc-passwd card.png");
        assert_eq!(card_image_file_name(".hidden"), "hidden card.png");
        assert_eq!(card_image_file_name("C:\\x\\y"), "y card.png", "only the last part of a path");
        assert_eq!(card_image_file_name("///"), "model card.png");
        let long = card_image_file_name(&"a".repeat(500));
        assert!(long.len() <= 80 + " card.png".len() && !long.contains('/') && !long.starts_with('.'));
    }

    /// The write takes the dialog's path only (the command never takes a path from the page), keeps
    /// an existing file unless the dialog asked, and leaves no temporary file.
    #[test]
    fn the_picture_is_written_only_where_the_dialog_said() {
        let dir = tempfile::tempdir().unwrap();
        let png = card_image_bytes(PNG_1X1).unwrap();
        let path = dir.path().join("m card.png");
        write_card_image(&path, &png, true).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), png);
        write_card_image(&path, &png, true).unwrap();
        assert!(write_card_image(&path, &png, false).unwrap_err().contains("already there"), "a path the dialog didn't ask about");
        let fresh = dir.path().join("added extension.png");
        write_card_image(&fresh, &png, false).unwrap();
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2, "no temporary file left");
        // The command's own arguments: the model and the picture, never a path.
        let src = include_str!("main.rs");
        assert!(src.contains("fn save_card_image(app: tauri::AppHandle, model: String, png_base64: String)"));
    }
}


/// Card open flow (contract B): what the page is shown for an arrival, the import by handle, and
/// that a card's key reaches no reply and no log line.
#[cfg(test)]
mod card_open_flow {
    use super::*;
    use card_arrivals::{Offered, Source};

    struct Rig {
        dir: tempfile::TempDir,
        id: openhydra_agent::Identity,
    }

    fn rig() -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let id = openhydra_agent::Identity::load_or_create(&dir.path().join("k.key")).unwrap();
        Rig { dir, id }
    }

    fn unsigned(r: &Rig, model: &str, signed_at: u64) -> openhydra_agent::Card {
        let detected = openhydra_agent::adapter::DetectedModel {
            engine_ref: model.into(), canonical_id: String::new(), family: String::new(), params: String::new(),
            quant: String::new(), size_bytes: 0, weight_digest: String::new(),
            tool_calling: Default::default(),
            decision: Default::default(),
        };
        openhydra_agent::build_card(&detected, model, &r.id.openhydra_peer_id, signed_at, 3_600, Default::default(), None, None)
    }

    fn public(r: &Rig, model: &str, signed_at: u64) -> (openhydra_agent::Card, String) {
        let c = openhydra_agent::sign_card(unsigned(r, model, signed_at), &r.id.keypair).unwrap();
        let link = c.to_magnet().unwrap();
        (c, link)
    }

    fn holder(r: &Rig, model: &str, signed_at: u64) -> (openhydra_agent::Card, String, String) {
        let salt = openhydra_agent::made_cards::new_card_salt();
        let secret = openhydra_agent::made_cards::derive_secret(&r.dir.path().join("card-links.key"), &salt).unwrap();
        let mut c = unsigned(r, model, signed_at);
        c.holder_key = secret.public_key_hex();
        let c = openhydra_agent::sign_card(c, &r.id.keypair).unwrap();
        let link = openhydra_agent::CardLink { card: c.clone(), holder_secret: Some(secret) }.to_magnet().unwrap();
        let json = openhydra_agent::CardLink::parse(&link).unwrap().to_file_json().unwrap();
        let seed = serde_json::from_str::<serde_json::Value>(&json).unwrap()["holder_secret"].as_str().unwrap().to_string();
        (c, link, seed)
    }

    fn arrival(q: &card_arrivals::PendingCards, text: &str) -> card_arrivals::Arrival {
        let mut g = q.0.lock().unwrap();
        let Offered::Queued { id, .. } = g.offer(text.to_string(), Source::Link, std::time::Instant::now()) else { panic!() };
        g.get(id).cloned().unwrap()
    }

    fn ctx() -> card_arrivals::ArrivalContext {
        card_arrivals::ArrivalContext { public_network: true, groups: Some(Default::default()), ..Default::default() }
    }

    fn codes(v: &card_arrivals::ArrivalView) -> Vec<&'static str> {
        v.notes.iter().map(|n| n.code).collect()
    }

    /// Nothing is added because a card arrived: the arrival, its check and every read leave the
    /// cards file alone; only the explicit import (the page's button) adds it, and it stays waiting
    /// until acknowledged. The arrival path calls no import.
    #[test]
    fn nothing_is_imported_by_arrival_alone() {
        let r = rig();
        let now = now_unix_ms();
        let (_c, link, _) = holder(&r, "qwen2.5:0.5b", now);
        let cards = r.dir.path().join("cards.json");
        let q = card_arrivals::PendingCards::default();
        let a = arrival(&q, &link);
        let v = card_arrivals::view(&a, 1, now, &ctx());
        assert_eq!((v.check, v.card.as_ref().unwrap().verdict), ("ok", "holder"));
        assert!(!cards.exists() && !card_secrets(&cards).exists(), "nothing written on arrival or check");
        let added = import_arrival_at(&q, a.id, &cards, now).unwrap();
        assert_eq!(added.verdict, "holder");
        assert!(cards.exists() && card_secrets(&cards).exists());
        assert_eq!(q.0.lock().unwrap().len(), 1, "still waiting until the page clears it");
        assert_eq!(import_arrival_at(&q, 999, &cards, now).unwrap_err(), NOT_WAITING);
        // The code paths an arrival takes call no import.
        let src = include_str!("main.rs");
        for f in ["\nfn deliver_card_from_args<", "\nfn deliver_card(", "\nfn refuse_card(", "\nfn told_card(", "\nfn peek_pending_card(", "\nfn arrival_context(", "\nfn take_card_handover_at_start(", "\nfn deliver_handed_over(", "\nfn hand_over_and_relaunch("] {
            let at = src.find(f).unwrap_or_else(|| panic!("{f}"));
            let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
            assert!(!body.contains("import_") && !body.contains("add_card"), "{f} imports");
        }
        let arr = include_str!("card_arrivals.rs");
        let code = &arr[..arr.find("#[cfg(test)]\nmod tests").unwrap()];
        assert!(!code.contains("import_card") && !code.contains("add_card") && !code.contains("std::fs::write"));
    }

    fn card_secrets(cards: &std::path::Path) -> PathBuf {
        openhydra_agent::cards::secrets_path(cards)
    }

    /// Each state the page words reaches it as a code and a plain sentence.
    #[test]
    fn every_arrival_state_has_a_code_and_a_sentence() {
        let r = rig();
        let now = now_unix_ms();
        let (c, link) = public(&r, "llama3.2:1b", now);
        let check = |text: &str, ctx: &card_arrivals::ArrivalContext| card_arrivals::view(&arrival(&card_arrivals::PendingCards::default(), text), 1, now, ctx);
        // A plain new public card: nothing to add.
        let v = check(&link, &ctx());
        assert_eq!((v.check, v.message.as_deref(), v.card.as_ref().unwrap().verdict, codes(&v).len()), ("ok", None, "public", 0));
        // Already held (same computer, model and signature).
        let held = card_arrivals::ArrivalContext { cards: vec![c.clone()], ..ctx() };
        assert_eq!(codes(&check(&link, &held)), ["held"]);
        // A newer card from the same computer replaces the held one; an older one says so.
        let (newer, newer_link) = public(&r, "llama3.2:1b", now + 1_000);
        let v = check(&newer_link, &held);
        assert_eq!((codes(&v), v.notes[0].at), (vec!["replaces"], Some(c.signed_at)));
        assert_eq!(v.notes[0].text, format!("This replaces the card you added on {}.", card_arrivals::day_words(c.signed_at)));
        let holds_newer = card_arrivals::ArrivalContext { cards: vec![newer], ..ctx() };
        assert_eq!(codes(&check(&link, &holds_newer)), ["older"]);
        // Another computer's card for the same model name.
        let other = rig();
        let (oc, _) = public(&other, "llama3.2:1b", now);
        let v = check(&link, &card_arrivals::ArrivalContext { cards: vec![oc], ..ctx() });
        assert_eq!(codes(&v), ["route_either"]);
        assert!(v.notes[0].text.contains("either"));
        // A model this computer shares itself; one it only runs; a card this computer made.
        let serves = card_arrivals::ArrivalContext { own_shared: ["llama3.2:1b".to_string()].into(), ..ctx() };
        assert_eq!(codes(&check(&link, &serves)), ["serves"]);
        let runs = card_arrivals::ArrivalContext { local_models: ["llama3.2:1b".to_string()].into(), ..ctx() };
        assert_eq!(codes(&check(&link, &runs)), ["runs_here"]);
        let own = card_arrivals::ArrivalContext { own_peer: Some(c.libp2p_peer_id.clone()), ..ctx() };
        assert_eq!(codes(&check(&link, &own)), ["own"]);
        // A private deployment can't reach a public card.
        let private = card_arrivals::ArrivalContext { public_network: false, ..ctx() };
        assert_eq!(codes(&check(&link, &private)), ["private_deployment"]);
        // A key card: with its key, and without it (nokey).
        let (hc, hlink, _) = holder(&r, "qwen2.5:0.5b", now);
        assert_eq!(check(&hlink, &ctx()).card.unwrap().verdict, "holder");
        let v = check(&hc.to_magnet().unwrap(), &ctx());
        assert_eq!((v.check, v.card.as_ref().unwrap().verdict), ("ok", "nokey"));
        assert_eq!(v.card.unwrap().text, "This card is missing its key. Ask the person who sent it for the full link.");
        // Expired, tampered, newer, malformed: no card, a code and the sentence.
        let (_, old) = public(&r, "llama3.2:1b", now - 7_200_000);
        let v = check(&old, &ctx());
        assert_eq!((v.check, v.expired_at.is_some(), v.card.is_none()), ("expired", true, true));
        assert!(v.message.unwrap().starts_with("Genuine, but this card has expired."));
        let mut t = c.clone();
        t.model_id = "llama3.3:70b".into();
        assert_eq!(check(&t.to_magnet().unwrap(), &ctx()).check, "tampered");
        let mut n = c.clone();
        n.schema_version = 99;
        let v = check(&n.to_magnet().unwrap(), &ctx());
        assert_eq!((v.check, v.message.as_deref()), ("newer", Some("This card was made by a newer version of OpenHydra. Update the app to add it.")));
        let v = check("openhydra:card:!!not-a-card", &ctx());
        assert_eq!((v.check, v.message.as_deref()), ("malformed", Some("Could not read this card. The link is damaged or cut short. Ask for it again, or use the file instead.")));
        // A group card: not a member, or groups unreadable.
        let mut g = unsigned(&r, "llama3.2:1b", now);
        g.swarm_public_key = "ab".repeat(32);
        let g = openhydra_agent::sign_card(g, &r.id.keypair).unwrap().to_magnet().unwrap();
        assert_eq!(codes(&check(&g, &ctx())), ["not_member"]);
        assert_eq!(codes(&check(&g, &card_arrivals::ArrivalContext { groups: None, ..ctx() })), ["group_unknown"]);
        let member = card_arrivals::ArrivalContext { groups: Some(["ab".repeat(32)].into()), public_network: false, ..ctx() };
        assert!(codes(&check(&g, &member)).is_empty(), "a member; a group card isn't refused by a private deployment");
        // No sentence says "swarm".
        for t in [card_arrivals::Refusal::TooLong, card_arrivals::Refusal::TooMany, card_arrivals::Refusal::QueueFull] {
            assert!(!t.text().contains("swarm"));
        }
    }

    /// Windows and Linux: the page is told when this process's arguments held a card's key.
    #[test]
    fn a_key_in_the_arguments_is_noticed() {
        let r = rig();
        let now = now_unix_ms();
        let (hc, hlink, _) = holder(&r, "qwen2.5:0.5b", now);
        let (_, plink) = public(&r, "llama3.2:1b", now);
        let a = |v: &[&str]| card_arrivals::args_hold_a_key(v.iter().map(|s| s.to_string()));
        assert!(a(&[&hlink]));
        assert!(a(&["--x", &hlink]));
        assert!(!a(&[&plink]));
        assert!(!a(&[&hc.to_magnet().unwrap()]), "a key card without its key: no key in the arguments");
        assert!(!a(&["/tmp/q.openhydra"]), "a file's key is in the file, not the arguments");
        assert!(a(&["1", "2", "3", "4", "5", "6", "7", "8", &hlink]), "anywhere in the arguments (review C3)");
        // A key card whose link is over 16 KB (refused as too long when it arrived): still noticed.
        let salt = openhydra_agent::made_cards::new_card_salt();
        let secret = openhydra_agent::made_cards::derive_secret(&r.dir.path().join("card-links.key"), &salt).unwrap();
        let mut big = unsigned(&r, "qwen2.5:0.5b", now);
        big.holder_key = secret.public_key_hex();
        big.addr_hints = (0..600).map(|i| format!("/ip4/10.0.{}.{}/tcp/4001", i / 250, i % 250)).collect();
        let big = openhydra_agent::sign_card(big, &r.id.keypair).unwrap();
        let long = openhydra_agent::CardLink { card: big, holder_secret: Some(secret) }.to_magnet().unwrap();
        assert!(long.len() > card_arrivals::MAX_CARD_LINK_BYTES, "{}", long.len());
        assert!(a(&[&long]), "however it was dealt with");
        assert!(!a(&[]));
    }

    /// No command's reply, event or log line from the arrival path carries a key card's secret,
    /// and `Debug` shows sizes only. (The control: the arrival itself holds it.)
    #[test]
    fn no_reply_event_or_log_line_carries_the_key() {
        let r = rig();
        let now = now_unix_ms();
        let (_c, link, seed) = holder(&r, "qwen2.5:0.5b", now);
        assert_eq!(seed.len(), 43);
        let cards = r.dir.path().join("cards.json");
        let q = card_arrivals::PendingCards::default();
        let t0 = std::time::Instant::now();
        let mut out: Vec<(&str, String)> = Vec::new();
        let before = card_arrivals::logged().len();
        let tell = |o: Offered, out: &mut Vec<(&str, String)>| {
            let t = card_arrivals::told(&o);
            if let Some(l) = t.log {
                card_arrivals::card_log(l);
            }
            if let Some((name, payload)) = t.event {
                out.push((name, payload.to_string()));
            }
        };
        let o = q.0.lock().unwrap().offer(link.clone(), Source::Link, t0);
        tell(o, &mut out);
        let o = q.0.lock().unwrap().offer(link.clone(), Source::Link, t0);
        tell(o, &mut out);
        let long = format!("{link}{}", "A".repeat(card_arrivals::MAX_CARD_LINK_BYTES));
        let o = q.0.lock().unwrap().offer(long, Source::Link, t0);
        tell(o, &mut out);
        let a = q.0.lock().unwrap().peek().cloned().unwrap();
        assert!(a.text() == link && openhydra_agent::CardLink::parse(a.text()).unwrap().holder_secret.is_some(), "control: the waiting arrival holds the key");
        let view = card_arrivals::view(&a, 1, now, &ctx());
        out.push(("peek_pending_card", serde_json::to_string(&view).unwrap()));
        out.push(("import_pending_card", serde_json::to_string(&import_arrival_at(&q, a.id, &cards, now).unwrap()).unwrap()));
        out.push(("pending_card_count", serde_json::to_string(&q.0.lock().unwrap().len()).unwrap()));
        out.push(("debug", format!("{:?} {:?}", q, a)));
        out.push(("clear_pending_card", serde_json::to_string(&q.0.lock().unwrap().clear(a.id)).unwrap()));
        out.push(("handover (to a pipe only)", String::new()));
        let lines = card_arrivals::logged()[before..].to_vec();
        assert!(lines.len() >= 3, "{lines:?}");
        for l in &lines {
            out.push(("log", l.clone()));
        }
        for (what, s) in &out {
            assert!(!s.contains(&seed) && !s.contains(&link) && !s.contains("holder_secret"), "{what} carries the key: {s}");
        }
        assert!(out.iter().any(|(w, s)| *w == "card-opened" && s.contains("\"bytes\"")));
        // The only file holding it is the import's card-secrets.json.
        assert!(std::fs::read_to_string(card_secrets(&cards)).unwrap().contains("openhydra:card:"));
        assert!(!std::fs::read_to_string(&cards).unwrap().contains(&seed));
    }

    /// The functions an arrival passes through (they need the running app, so they are read here)
    /// print nothing themselves: their only log line is `card_arrivals::told`'s, which has no text
    /// to print (`Offered` holds sizes and ids). Nor does the single-instance hand-over.
    #[test]
    fn the_arrival_path_prints_no_card_text() {
        let src = include_str!("main.rs");
        let bodies = ["\nfn deliver_card_from_args<", "\nfn deliver_card(", "\nfn refuse_card(", "\nfn told_card(", "\nfn peek_pending_card(", "\nfn import_pending_card(", "\nfn import_arrival_at(", "\nfn take_card_handover_at_start(", "\nfn deliver_handed_over(", "\nfn hand_over_and_relaunch(", "\nfn finish_restart(", "\nfn restart_app("];
        for f in bodies {
            let at = src.find(f).unwrap_or_else(|| panic!("{f}"));
            let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
            for bad in ["eprintln!", "println!", "dbg!", "log::", "tracing::", "{text", "{waiting", "{a:", "{first"] {
                assert!(!body.contains(bad), "{f} prints {bad}");
            }
        }
        let at = src.find("tauri_plugin_single_instance::init(").unwrap();
        let cb = &src[at..at + src[at..].find("}))").unwrap()];
        assert!(!cb.contains("eprintln!") && !cb.contains("{argv"), "the single-instance hand-over prints nothing");
        let arr = include_str!("card_arrivals.rs");
        let code = &arr[..arr.find("#[cfg(test)]\nmod tests").unwrap()];
        assert_eq!(code.matches("eprintln!").count(), 1, "only card_log prints");
    }

    fn after_add_pin(held: &[(openhydra_agent::Card, Option<String>)], arriving: &str, listed: bool, dir: &std::path::Path, now: u64) -> openhydra_agent::cards::CardPin {
        let path = dir.join(format!("after-{}.json", rand_suffix()));
        for (c, link) in held {
            match link {
                Some(l) => openhydra_agent::cards::add_card_link(&path, &openhydra_agent::CardLink::parse(l).unwrap(), now).unwrap(),
                // A key card whose key was lost: in the cards file, its key nowhere.
                None if c.is_holder() => {
                    let mut all = openhydra_agent::cards::read_cards_file(&path).unwrap();
                    all.push(c.clone());
                    std::fs::write(&path, serde_json::to_string(&all).unwrap()).unwrap();
                }
                None => openhydra_agent::cards::add_card(&path, c).unwrap(),
            }
        }
        openhydra_agent::cards::add_card_link(&path, &openhydra_agent::CardLink::parse(arriving).unwrap(), now).unwrap();
        let store = openhydra_agent::cards::CardStore::new(path);
        if listed {
            let d = openhydra_agent::swarm_sync::SwarmDirectory::new();
            d.set_pins(&"cd".repeat(32), [&"m:1b".to_string()]);
            store.attach_swarm_directory(d);
        }
        store.pin_for("m:1b", now)
    }

    fn rand_suffix() -> u64 {
        use std::hash::{BuildHasher, Hasher};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u8(0);
        h.finish()
    }

    /// Review C1/H2: for every held card kind × arriving card kind (and a group listing the name),
    /// the note says where requests for the name go after adding, and that is what the router
    /// (`CardStore::pin_for` on the list adding the card makes) actually picks.
    #[test]
    fn review_c1_the_route_note_matches_what_the_router_picks() {
        use openhydra_agent::cards::CardPin;
        let now = now_unix_ms();
        let (held_rig, new_rig) = (rig(), rig());
        let group = "ab".repeat(32);
        let mk = |r: &Rig, kind: &str, at: u64| -> (openhydra_agent::Card, String) {
            match kind {
                "public" => public(r, "m:1b", at),
                "key" => {
                    let (c, l, _) = holder(r, "m:1b", at);
                    (c, l)
                }
                _ => {
                    let mut g = unsigned(r, "m:1b", at);
                    g.swarm_public_key = group.clone();
                    let g = openhydra_agent::sign_card(g, &r.id.keypair).unwrap();
                    let l = g.to_magnet().unwrap();
                    (g, l)
                }
            }
        };
        let mut checked = 0;
        for held_kind in ["none", "public", "key", "key-lost", "group"] {
            for arriving_kind in ["public", "key", "group"] {
                for listed in [false, true] {
                    let held: Vec<(openhydra_agent::Card, Option<String>)> = match held_kind {
                        "none" => vec![],
                        "key-lost" => {
                            let (c, _) = mk(&held_rig, "key", now);
                            vec![(c, None)]
                        }
                        k => {
                            let (c, l) = mk(&held_rig, k, now);
                            vec![(c.clone(), (k == "key").then_some(l))]
                        }
                    };
                    let (ac, alink) = mk(&new_rig, arriving_kind, now);
                    let pin = after_add_pin(&held, &alink, listed, held_rig.dir.path(), now);
                    let (peers, class) = match &pin {
                        CardPin::Private { peers, .. } => (peers.clone(), "group"),
                        CardPin::Holder { peers, .. } => (peers.clone(), "key"),
                        CardPin::Public { peers, .. } => (peers.clone(), "public"),
                        CardPin::None => (vec![], "none"),
                    };
                    let used = peers.iter().any(|p| p.libp2p_peer_id == ac.libp2p_peer_id);
                    let computers: std::collections::HashSet<&str> = peers.iter().map(|p| p.libp2p_peer_id.as_str()).collect();
                    let ctx = card_arrivals::ArrivalContext {
                        cards: held.iter().map(|(c, _)| c.clone()).collect(),
                        held_keys: held.iter().filter(|(c, l)| c.is_holder() && l.is_some()).map(|(c, _)| c.holder_key.clone()).collect(),
                        groups: Some([group.clone()].into()),
                        group_listed: if listed { [("m:1b".to_string(), vec!["cd".repeat(32)])].into() } else { Default::default() },
                        ..ctx()
                    };
                    let key = openhydra_agent::CardLink::parse(&alink).unwrap().key_state();
                    let notes = card_arrivals::notes(&ac, key, now, &ctx);
                    let route: Vec<&card_arrivals::Note> = notes.iter().filter(|n| n.code.starts_with("route_")).collect();
                    let case = format!("held {held_kind}, arriving {arriving_kind}, listed {listed}: router {class}, used {used}, {} computers; notes {notes:?}", computers.len());
                    let anything_else = held_kind != "none" || listed;
                    if !anything_else {
                        assert!(route.is_empty(), "{case}");
                    } else {
                        assert_eq!(route.len(), 1, "{case}");
                        let (code, text) = (route[0].code, route[0].text.as_str());
                        if !used {
                            assert_eq!(code, "route_unused", "{case}");
                            assert!(text.starts_with("This card won't be used"), "{case}");
                            assert!(if class == "group" { text.contains("group") } else { text.contains("works as a key") }, "{case}");
                        } else {
                            match class {
                                "group" => assert!(code == "route_group" && text.contains("only to") && text.contains("group"), "{case}"),
                                "key" => assert!(code == "route_key" && text.contains("only to"), "{case}"),
                                _ => {
                                    assert_eq!(computers.len(), 2, "{case}");
                                    assert!(code == "route_either" && text.contains("either"), "{case}");
                                }
                            }
                        }
                    }
                    assert!(!notes.iter().any(|n| n.code == "second"), "{case}");
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 30);
    }

    /// Review H2: this computer's own provider goes first for a model it shares (consumer.rs: the
    /// own provider joins a card's pinned set, `card_peer_ids`, and is moved to the front); a model
    /// its engine runs but that isn't shared isn't answered here at all.
    #[test]
    fn review_h2_this_computer_answers_first_only_when_it_shares_the_model() {
        let r = rig();
        let now = now_unix_ms();
        let (c, _) = public(&r, "m:1b", now);
        let shared = card_arrivals::ArrivalContext { own_shared: ["m:1b".to_string()].into(), local_models: ["m:1b".to_string()].into(), ..ctx() };
        let n = card_arrivals::notes(&c, openhydra_agent::HolderKeyState::NotHolder, now, &shared);
        let serves = n.iter().find(|n| n.code == "serves").unwrap();
        assert!(serves.text.contains("answers requests for m:1b first"), "{serves:?}");
        let runs = card_arrivals::ArrivalContext { local_models: ["m:1b".to_string()].into(), ..ctx() };
        let n = card_arrivals::notes(&c, openhydra_agent::HolderKeyState::NotHolder, now, &runs);
        assert!(!n.iter().any(|n| n.code == "serves"), "{n:?}");
        assert!(n.iter().any(|n| n.code == "runs_here" && n.text.contains("doesn't share it")), "{n:?}");
    }

    /// Review C10: two cards from one computer signed at the same moment: neither is "newer".
    #[test]
    fn review_c10_cards_signed_at_the_same_moment_are_not_called_newer() {
        let r = rig();
        let now = now_unix_ms();
        let (held, _) = public(&r, "m:1b", now);
        let mut other = unsigned(&r, "m:1b", now);
        other.region = Some("eu".into());
        let other = openhydra_agent::sign_card(other, &r.id.keypair).unwrap();
        assert_eq!(other.signed_at, held.signed_at);
        assert_ne!(other.signature, held.signature);
        let ctx = card_arrivals::ArrivalContext { cards: vec![held], ..ctx() };
        let n = card_arrivals::notes(&other, openhydra_agent::HolderKeyState::NotHolder, now, &ctx);
        assert_eq!(n.iter().map(|n| n.code).collect::<Vec<_>>(), ["same_time"]);
        assert!(!n[0].text.contains("newer") && !n[0].text.contains("older"), "{n:?}");
    }

    /// Review C11: a held key card whose key was lost: opening its link again offers to put the key
    /// back (the import restores it), not "You already have this card".
    #[test]
    fn review_c11_a_lost_key_is_repaired_from_its_link() {
        let r = rig();
        let now = now_unix_ms();
        let (c, link, _) = holder(&r, "m:1b", now);
        let lost = card_arrivals::ArrivalContext { cards: vec![c.clone()], ..ctx() };
        let n = card_arrivals::notes(&c, openhydra_agent::HolderKeyState::Present, now, &lost);
        assert_eq!(n.iter().map(|n| n.code).collect::<Vec<_>>(), ["repair_key"], "{n:?}");
        let kept = card_arrivals::ArrivalContext { held_keys: [c.holder_key.clone()].into(), ..lost };
        assert_eq!(card_arrivals::notes(&c, openhydra_agent::HolderKeyState::Present, now, &kept).iter().map(|n| n.code).collect::<Vec<_>>(), ["held"]);
        // The import is what restores it.
        let cards = r.dir.path().join("cards.json");
        openhydra_agent::cards::add_card(&cards, &openhydra_agent::Card { holder_key: String::new(), ..c.clone() }).ok();
        let q = card_arrivals::PendingCards::default();
        let a = arrival(&q, &link);
        import_arrival_at(&q, a.id, &cards, now).unwrap();
        assert!(openhydra_agent::cards::CardStore::new(cards).holder_secret_for(&c.holder_key, &c.libp2p_peer_id).is_some());
    }

    /// Review C8 (and C3): a link with a mixed-case scheme is a card everywhere a link is
    /// recognised, and its key in the arguments is noticed; a relaunch drops it.
    #[test]
    fn review_c8_a_mixed_case_scheme_is_still_a_card_and_its_key_is_noticed() {
        let r = rig();
        let (_, hlink, _) = holder(&r, "m:1b", now_unix_ms());
        let mixed = format!("OpenHydra:{}", &hlink["openhydra:".len()..]);
        assert!(card_arrivals::is_card_arg(&mixed));
        assert!(card_arrivals::args_hold_a_key([mixed.clone()]));
        assert!(matches!(card_arrivals::card_in_args([mixed.clone()]), Some(Ok(card_arrivals::ArgCard::Url(u))) if u.as_str() == hlink));
        let os = vec![std::ffi::OsString::from("/x/OpenHydra"), mixed.clone().into(), "FILE:///tmp/a.openhydra".into()];
        assert!(card_arrivals::relaunch_args(&os, "--hidden-x", false).is_empty());
    }

    /// Review H4: a link that became several arguments (Windows `"…exe" "%1"` with a `"` in the
    /// link) supplies no option, and only the first non-option argument is looked at.
    #[test]
    fn review_h4_a_link_can_supply_no_option() {
        let v = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // `openhydra:card:A" --hidden "x` split by the command line:
        let injected = v(&["openhydra:card:A", login_item::HIDDEN_ARG, card_arrivals::CARD_HANDOVER_ARG, "x"]);
        assert!(!launched_hidden(&injected), "an option after the link isn't the app's");
        assert!(launched_hidden(v(&[login_item::HIDDEN_ARG])));
        assert!(launched_hidden(v(&[login_item::HIDDEN_ARG, "openhydra:card:A"])));
        // Only the first non-option argument is looked at.
        assert!(card_arrivals::card_in_args(v(&["junk", "openhydra:card:A"])).is_none());
        assert!(matches!(card_arrivals::card_in_args(v(&["--x", "openhydra:card:A", "openhydra:card:B"])), Some(Ok(card_arrivals::ArgCard::Url(u))) if u.as_str() == "openhydra:card:A"));
    }

    /// Review C3: the page learns that the key is in this process's arguments as soon as it is
    /// (every `get_state`), not only after an add: the field is the same fact `cold_launch_had_key`
    /// answers, from the process's own arguments whatever happened to the card.
    #[test]
    fn review_c3_the_key_in_the_arguments_is_in_every_state_reply() {
        let src = include_str!("main.rs");
        let at = src.find("\nstruct FullState").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("card_key_in_args: bool,"), "FullState has the field");
        // get_state answers with full_state (Windows confirm run 11 Dec), which fills it.
        let at = src.find("\nfn get_state(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("full_state(&state)"), "{body}");
        let at = src.find("\nfn full_state(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("card_key_in_args: cold_launch_had_key(),"), "full_state fills it");
        let at = src.find("\nfn cold_launch_had_key()").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("card_arrivals::args_hold_a_key(std::env::args().skip(1))"), "{body}");
    }

    /// Review C4: every restart path starts the new process without a card argument. Tauri's own
    /// restart (the updater's `relaunch`) uses the app's `Env`, which the app replaces with one
    /// whose arguments hold no card.
    #[test]
    fn review_c4_no_relaunch_carries_a_card_argument() {
        let src = include_str!("main.rs");
        let main_at = src.find("\nfn main()").unwrap();
        let main = &src[main_at..main_at + src[main_at..].find("\n}\n").unwrap()];
        let managed = main.find(".manage(app_env_without_cards())").expect("the app's Env is the filtered one");
        assert!(managed < main.find(".build(tauri::generate_context!())").unwrap(), "managed before Tauri manages its own");
        // What that Env holds, for this test process's own arguments plus a card: no card.
        let env = app_env_without_cards();
        assert!(env.args_os.iter().skip(1).all(|a| !card_arrivals::is_card_arg(&a.to_string_lossy())));
        let with_card = [std::ffi::OsString::from("/x/OpenHydra"), "OpenHydra:card:KEY".into(), "/tmp/a.openhydra".into()];
        assert!(card_arrivals::relaunch_args(&with_card, login_item::HIDDEN_ARG, false).is_empty());
        // The restart that hands cards over builds its command line the same way.
        let at = src.find("\nfn hand_over_and_relaunch(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains(".args(card_arrivals::relaunch_args(&env.args_os, login_item::HIDDEN_ARG, true))"));
        // No other relaunch: nothing else spawns the app or calls Tauri's restart directly.
        assert_eq!(src.matches("tauri::process::current_binary(").count(), 2, "hand_over_and_relaunch only (and this line)");
        assert_eq!(src.matches("process::restart(").count(), 1, "only this line");
    }

    /// Review H1: page script can't receive an arriving link. The deep-link plugin (which emits each
    /// link, key included, as `deep-link://new-url` to any listener) isn't started, and the page has
    /// no grant for it; links arrive through `RunEvent::Opened` and the arguments only.
    #[test]
    fn review_h1_no_event_carries_an_arriving_link() {
        let src = include_str!("main.rs");
        let code = &src[..src.find("#[cfg(test)]\nmod tests").unwrap()];
        assert!(!code.contains("tauri_plugin_deep_link::init()"), "the deep-link plugin isn't started");
        assert!(!code.contains(".deep_link()"));
        let cap = include_str!("../capabilities/default.json");
        assert!(!cap.contains("deep-link"), "no deep-link grant");
        let at = code.find("tauri::RunEvent::Opened { urls } =>").unwrap();
        let arm = &src[at..at + 300];
        assert!(arm.contains("card_text_from_url(u)") && !arm.contains("scheme() == \"file\""), "both links and files: {arm}");
        // The only events the arrival path sends carry no text.
        let arr = include_str!("card_arrivals.rs");
        assert!(arr.contains("(\"card-opened\", serde_json::json!({ \"id\": id, \"bytes\": bytes }))"));
    }

    /// The first-run "Open it from your browser" opens a fixed web address, through the web-only
    /// opener; the page passes nothing.
    #[test]
    fn the_waiting_page_is_a_fixed_web_address() {
        assert_eq!(card_arrivals::CARD_WAITING_PAGE, "https://openhydra.co/card#waiting");
        let src = include_str!("main.rs");
        let at = src.find("\nfn open_card_waiting_page()").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("open_external(card_arrivals::CARD_WAITING_PAGE.to_string())"), "{body}");
    }
}

#[cfg(test)]
mod app_version_tests {
    /// The two files a release keeps in step (the release workflow checks only `tauri.conf.json`
    /// against the tag): the app reads the version from `tauri.conf.json` either way, but a crate
    /// version left behind would still be wrong wherever Cargo's is shown (`cargo`, the agent's).
    #[test]
    fn tauri_conf_and_the_desktop_crate_say_the_same_version() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let conf: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tauri.conf.json")).unwrap()).unwrap();
        let conf = conf["version"].as_str().expect("tauri.conf.json has a version").to_string();
        let toml = std::fs::read_to_string(dir.join("Cargo.toml")).unwrap();
        let krate = toml
            .lines()
            .find_map(|l| l.strip_prefix("version = \"").and_then(|r| r.strip_suffix('"')))
            .expect("Cargo.toml's package version");
        assert_eq!(conf, krate, "desktop/src-tauri/tauri.conf.json and Cargo.toml must be bumped together");
    }

    /// Nothing in the app takes its version from Cargo: [`super::bundle_version`] (Tauri's package
    /// info, as the updater) is the one source.
    #[test]
    fn no_version_comes_from_the_crate() {
        let src = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/main.rs")).unwrap();
        let crate_version = concat!("CARGO", "_PKG_VERSION");
        let at: Vec<usize> = src.lines().enumerate().filter(|(_, l)| l.contains(crate_version)).map(|(i, _)| i + 1).collect();
        assert!(at.is_empty(), "src/main.rs uses the crate's version at lines {at:?}: use bundle_version");
    }
}

#[cfg(test)]
mod port_busy_tests {
    use super::*;

    fn logs(lines: &[&str]) -> VecDeque<String> {
        lines.iter().map(|l| l.to_string()).collect()
    }

    #[test]
    fn a_gateway_that_found_its_port_taken_is_recognised_with_the_address() {
        // The agent's own words when its status port is taken (macOS os error 48, Linux 98).
        let l = logs(&["2026-12-11T04:59:02Z openhydra-agent: node up — libp2p=12D3", "2026-12-11T04:59:03Z openhydra-agent: status bind 127.0.0.1:9465: Address already in use (os error 98)"]);
        assert_eq!(address_in_use(&l), Some(Some("127.0.0.1:9465".to_string())));
        // Its HTTP listener's error names no address.
        let l = logs(&["Error: Address already in use (os error 48)"]);
        assert_eq!(address_in_use(&l), Some(None));
        // Windows.
        let l = logs(&["Error: Only one usage of each socket address (protocol/network address/port) is normally permitted. (os error 10048)"]);
        assert_eq!(address_in_use(&l), Some(None));
        // Another failure is not this one.
        assert_eq!(address_in_use(&logs(&["openhydra-agent: identity: permission denied"])), None);
        assert_eq!(address_in_use(&logs(&[])), None);
    }

    /// Confirmation run 11 Dec (Windows W4, defect 1): the watchdog saw the exit before the helper's
    /// last line had reached the kept lines, read once, found nothing, and never said why.
    #[test]
    fn a_gateway_that_exited_because_an_address_is_taken_is_recognised_however_its_lines_arrive() {
        let code = Some(openhydra_agent::addr_in_use::EXIT_CODE);
        // Seen exiting before any line arrived, and on later passes too (no "once per exit").
        assert_eq!(exit_in_use(false, false, code, &logs(&[])), Some(None));
        assert_eq!(exit_in_use(false, true, code, &logs(&[])), Some(None));
        // The marker arrives: the address is filled in, whatever words the system used.
        let l = logs(&["2026-12-11T12:50:01Z openhydra-agent: gateway on 127.0.0.1:16527: Une seule utilisation de chaque adresse de socket est habituellement autorisée. (os error 10048)", "2026-12-11T12:50:01Z openhydra-agent: address in use: 127.0.0.1:16527"]);
        assert_eq!(exit_in_use(false, true, code, &l), Some(Some("127.0.0.1:16527".to_string())));
        // Running: nothing to say. Another exit: not this case.
        assert_eq!(exit_in_use(true, false, code, &l), None);
        assert_eq!(exit_in_use(false, false, Some(1), &logs(&["openhydra-agent: identity: permission denied"])), None);
        // An older agent: its words, read once per exit, as before.
        let old = logs(&["Error: Address already in use (os error 48)"]);
        assert_eq!(exit_in_use(false, false, Some(1), &old), Some(None));
        assert_eq!(exit_in_use(false, true, Some(1), &old), None);
    }

    /// Reaping keeps the exit status the watchdog reads; a new start clears it.
    #[test]
    fn reaping_keeps_the_agents_exit_status() {
        static SLOT: AtomicU32 = AtomicU32::new(0);
        let mut role = Role::new(&SLOT);
        #[cfg(unix)]
        let child = std::process::Command::new("sh").args(["-c", "exit 75"]).spawn().unwrap();
        #[cfg(windows)]
        let child = std::process::Command::new("cmd").args(["/C", "exit 75"]).spawn().unwrap();
        role.child = Some(child);
        role.status.running = true;
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while role.child.is_some() && std::time::Instant::now() < until {
            role.reap();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(role.child.is_none(), "it ended");
        assert_eq!(role.last_exit, Some(75));
    }

    /// 12 Dec 2026, after the Linux run (finding 3): a sharing helper that exited because its
    /// engine's system service is stopped (its own status, 78, and a marker line) says why in
    /// `get_state().provider.status.engine_not_started`, for the Share screen. Another exit with
    /// the same words in its log, or a helper still running, says nothing (no free text is read).
    #[test]
    fn a_helper_that_stopped_because_its_engines_service_is_stopped_says_why() {
        static SLOT: AtomicU32 = AtomicU32::new(0);
        let marker = "2026-12-12T12:51:38.868Z openhydra-agent: engine not started: service-stopped ollama";
        let ended = |code: i32, lines: &[&str]| {
            let role = Arc::new(Mutex::new(Role::new(&SLOT)));
            {
                let mut g = role.lock().unwrap();
                #[cfg(unix)]
                let child = std::process::Command::new("sh").args(["-c", &format!("exit {code}")]).spawn().unwrap();
                #[cfg(windows)]
                let child = std::process::Command::new("cmd").args(["/C", &format!("exit {code}")]).spawn().unwrap();
                g.child = Some(child);
                g.status.running = true;
                g.logs.extend(lines.iter().map(|l| l.to_string()));
                let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while g.child.is_some() && std::time::Instant::now() < until {
                    g.reap();
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                assert!(g.child.is_none(), "it ended");
            }
            serde_json::to_value(view(&role).status).unwrap()
        };
        let v = ended(78, &["openhydra-agent: no engine detected", marker]);
        let why = &v["engine_not_started"];
        assert_eq!(why["reason"], "service_stopped", "{v}");
        assert_eq!(why["engine"], "Ollama");
        assert_eq!(why["command"], "sudo systemctl start ollama");
        assert_eq!(why["text"], "Ollama is installed on this device as a system service, and that service is stopped. OpenHydra doesn't start a second copy of Ollama beside it.");
        // The status alone, before its line arrived: nothing yet (it is looked at again on each read).
        assert!(ended(78, &[])["engine_not_started"].is_null());
        // Another exit with the marker in the log: not this case.
        assert!(ended(1, &[marker])["engine_not_started"].is_null());
        // Another program holds its port (17 Dec 2026).
        let v = ended(75, &["2026-12-17T14:02:11Z openhydra-agent: address in use: 0.0.0.0:4111"]);
        let why = &v["engine_not_started"];
        assert_eq!((why["reason"].as_str(), why["command"].is_null()), (Some("port_taken"), true), "{v}");
        assert!(why["text"].as_str().unwrap().starts_with("Another program on this device is using port 4111, which sharing needs."));
        assert!(ended(75, &[])["engine_not_started"]["text"].as_str().unwrap().contains("is using a port, which sharing needs"));
        // Still running: nothing.
        let role = Arc::new(Mutex::new(Role::new(&SLOT)));
        role.lock().unwrap().status.running = true;
        role.lock().unwrap().last_exit = Some(78);
        role.lock().unwrap().logs.push_back(marker.to_string());
        assert!(serde_json::to_value(view(&role).status).unwrap()["engine_not_started"].is_null());
    }

    #[test]
    fn the_sentence_says_what_is_wrong_and_what_to_do_in_plain_words() {
        let s = port_busy_sentence(Some("127.0.0.1:16527"), 16527);
        assert!(s.starts_with("Another program on this device is using 127.0.0.1:16527"), "{s}");
        assert!(s.contains("choose another Local API port in Settings › Network"), "{s}");
        // A port Settings can't change: no advice to change it there.
        let s = port_busy_sentence(Some("127.0.0.1:9465"), 16527);
        assert!(!s.contains("Settings"), "{s}");
        let s = port_busy_sentence(None, 16527);
        assert!(s.contains("a port the local API needs"), "{s}");
    }
}

/// 12 Dec 2026: the backend refuses a second start of a helper ([`start_role`]), whatever asks for it
/// (the page twice, the tray, resume-at-launch, the gateway's watchdog). Real short-lived children
/// stand in for the agent.
#[cfg(test)]
mod second_start_tests {
    /// The pids of the stand-in helpers go to a temporary file, never the real profile.
    #[test]
    fn the_test_pidfile_is_not_the_profiles() {
        let f = super::pidfile();
        assert!(f.starts_with(std::env::temp_dir()), "{}", f.display());
        assert!(!f.starts_with(super::openhydra_dir()), "{}", f.display());
    }

    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A child that runs until it is stopped (30 s at most).
    fn long_child() -> Result<Child, String> {
        #[cfg(unix)]
        let c = std::process::Command::new("sleep").arg("30").spawn();
        #[cfg(windows)]
        let c = std::process::Command::new("ping").args(["-n", "30", "127.0.0.1"]).stdout(Stdio::null()).spawn();
        c.map_err(|e| e.to_string())
    }

    fn short_child() -> Result<Child, String> {
        #[cfg(unix)]
        let c = std::process::Command::new("sh").args(["-c", "exit 0"]).spawn();
        #[cfg(windows)]
        let c = std::process::Command::new("cmd").args(["/C", "exit 0"]).spawn();
        c.map_err(|e| e.to_string())
    }

    fn start(role: &Arc<Mutex<Role>>, spawned: &AtomicUsize, child: fn() -> Result<Child, String>) -> Result<Start, String> {
        start_role(role, RoleStatus::default(), Vec::new(), || {
            spawned.fetch_add(1, Ordering::SeqCst);
            child()
        })
    }

    fn pid(role: &Arc<Mutex<Role>>) -> Option<u32> {
        role.lock().unwrap().child.as_ref().map(Child::id)
    }

    fn stop(role: &Arc<Mutex<Role>>) {
        let child = role.lock().unwrap().take_child();
        if let Some(mut c) = child {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    #[test]
    fn two_starts_at_once_start_one_helper() {
        static SLOT: AtomicU32 = AtomicU32::new(0);
        let role = Arc::new(Mutex::new(Role::new(&SLOT)));
        let spawned = AtomicUsize::new(0);
        let gate = std::sync::Barrier::new(2);
        let slow = || {
            // Long enough that the other start comes while this one spawns.
            std::thread::sleep(std::time::Duration::from_millis(300));
            long_child()
        };
        let (a, b) = std::thread::scope(|s| {
            let one = || {
                gate.wait();
                start_role(&role, RoleStatus::default(), Vec::new(), || {
                    spawned.fetch_add(1, Ordering::SeqCst);
                    slow()
                })
            };
            let a = s.spawn(one);
            let b = s.spawn(one);
            (a.join().unwrap(), b.join().unwrap())
        });
        let mut answers = [a.unwrap(), b.unwrap()];
        answers.sort_by_key(|s| *s == Start::AlreadyRunning);
        let one_pid = pid(&role);
        stop(&role);
        assert_eq!(spawned.load(Ordering::SeqCst), 1, "one helper spawned, not two");
        assert_eq!(answers, [Start::Started, Start::AlreadyRunning]);
        assert!(one_pid.is_some());
        assert!(!role.lock().unwrap().starting, "the reservation ends with the start");
    }

    #[test]
    fn a_start_while_one_runs_starts_nothing_and_leaves_it_alone() {
        static SLOT: AtomicU32 = AtomicU32::new(0);
        let role = Arc::new(Mutex::new(Role::new(&SLOT)));
        let spawned = AtomicUsize::new(0);
        assert_eq!(start(&role, &spawned, long_child), Ok(Start::Started));
        let first = pid(&role).unwrap();
        role.lock().unwrap().logs.push_back("openhydra-agent: serving inbound requests".into());
        role.lock().unwrap().status.listed = true;
        assert_eq!(start(&role, &spawned, long_child), Ok(Start::AlreadyRunning));
        let still = {
            let mut g = role.lock().unwrap();
            let alive = matches!(g.child.as_mut().unwrap().try_wait(), Ok(None));
            (g.child.as_ref().map(Child::id), alive, g.status.running, g.status.pid, g.status.listed, g.logs.len(), SLOT.load(Ordering::SeqCst))
        };
        stop(&role);
        assert_eq!(spawned.load(Ordering::SeqCst), 1, "no second helper");
        assert_eq!(still, (Some(first), true, true, Some(first), true, 1, first), "the running one, its status and lines untouched");
    }

    #[test]
    fn a_restart_still_replaces_the_helper() {
        static SLOT: AtomicU32 = AtomicU32::new(0);
        let role = Arc::new(Mutex::new(Role::new(&SLOT)));
        let spawned = AtomicUsize::new(0);
        assert_eq!(start(&role, &spawned, long_child), Ok(Start::Started));
        let first = pid(&role).unwrap();
        // As `restart_provider` / `stop_provider_at_once` do: take it out, stop it, start again.
        let old = role.lock().unwrap().take_child();
        stop_agents_each(old.map(|c| (c, false)));
        assert_eq!(start(&role, &spawned, long_child), Ok(Start::Started));
        let second = pid(&role).unwrap();
        stop(&role);
        assert_eq!(spawned.load(Ordering::SeqCst), 2);
        assert_ne!(first, second, "a new helper");
    }

    #[test]
    fn a_start_after_the_helper_exited_starts_it_again() {
        static SLOT: AtomicU32 = AtomicU32::new(0);
        let role = Arc::new(Mutex::new(Role::new(&SLOT)));
        let spawned = AtomicUsize::new(0);
        assert_eq!(start(&role, &spawned, short_child), Ok(Start::Started));
        // Wait for it to end without reaping it: the start reaps it itself.
        let first = pid(&role).unwrap();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while std::time::Instant::now() < until && unsafe_alive(first) {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(start(&role, &spawned, long_child), Ok(Start::Started));
        let second = pid(&role);
        let last_exit = role.lock().unwrap().last_exit;
        stop(&role);
        assert_eq!(spawned.load(Ordering::SeqCst), 2);
        assert!(second.is_some_and(|p| p != first));
        assert_eq!(last_exit, None, "a new start clears the last exit");
    }

    #[test]
    fn a_start_that_fails_to_spawn_can_be_tried_again() {
        static SLOT: AtomicU32 = AtomicU32::new(0);
        let role = Arc::new(Mutex::new(Role::new(&SLOT)));
        let spawned = AtomicUsize::new(0);
        assert_eq!(start(&role, &spawned, || Err("spawn: no such file".into())), Err("spawn: no such file".into()));
        assert!(!role.lock().unwrap().starting);
        assert_eq!(start(&role, &spawned, long_child), Ok(Start::Started));
        stop(&role);
        assert_eq!(spawned.load(Ordering::SeqCst), 2);
    }

    /// Whether the (unreaped, so not reusable) pid has finished: a zombie counts as finished.
    fn unsafe_alive(pid: u32) -> bool {
        #[cfg(unix)]
        {
            let out = std::process::Command::new("ps").args(["-o", "stat=", "-p", &pid.to_string()]).output();
            out.map(|o| {
                let stat = String::from_utf8_lossy(&o.stdout).trim().to_string();
                !stat.is_empty() && !stat.starts_with('Z')
            })
            .unwrap_or(false)
        }
        #[cfg(windows)]
        {
            let _ = pid;
            std::thread::sleep(std::time::Duration::from_millis(500));
            false
        }
    }

    /// Every start of sharing goes through one lock with the stops, the tray's and resume-at-launch's
    /// too; and both helpers start only through `start_role`.
    #[test]
    fn every_start_takes_the_lifecycle_lock_and_goes_through_start_role() {
        let src = include_str!("main.rs");
        let code = &src[..src.find("#[cfg(test)]\nmod tests").unwrap()];
        let calls: Vec<usize> = code.match_indices("start_provider_now(").map(|(i, _)| i).filter(|&i| !code[..i].ends_with("fn ")).collect();
        assert_eq!(calls.len(), 5, "the button, a restart, applying network settings, resume-at-launch, the tray");
        for i in calls {
            let before = &code[i.saturating_sub(700)..i];
            assert!(before.contains("PROVIDER_LIFECYCLE.lock()"), "a start of sharing without the lock: {}", &code[i.saturating_sub(200)..i + 40]);
        }
        assert_eq!(code.matches("cmd.spawn()").count(), 1, "one place spawns a helper");
        let at = code.find("\nfn spawn_role(").unwrap();
        assert!(code[at..at + code[at..].find("\n}\n").unwrap()].contains("start_role(role,"));
    }
}

/// Models › Discover (contract `docs/plans-2026-12-11/discover-contract.md`, 16 Dec 2026).
#[cfg(test)]
mod discover_1216 {
    use super::*;
    use openhydra_agent::ollama_import::ImportError;
    use openhydra_agent::share_policy::Scope;
    use openhydra_agent::SharePolicy;

    const NAME: &str = "hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M";

    fn app_source() -> &'static str {
        let src = include_str!("main.rs");
        &src[..src.find("\n#[cfg(test)]\nmod tests").expect("the tests module")]
    }
    fn body(head: &str) -> &'static str {
        let src = app_source();
        let at = src.find(head).unwrap_or_else(|| panic!("{head}"));
        &src[at..at + src[at..].find("\n}\n").unwrap()]
    }

    #[test]
    fn a_model_added_to_ollama_is_never_shared_by_itself() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        assert_eq!(keep_new_model_here(&path, NAME), Ok(()), "no policy shares nothing");
        assert!(!path.exists());

        // "Share everything": the new model would go to everyone. It is kept here; the rest stays.
        SharePolicy::share_all().write_atomic(&path).unwrap();
        assert!(SharePolicy::load(&path).unwrap().announce_globally(NAME), "what would happen without it");
        keep_new_model_here(&path, NAME).unwrap();
        let p = SharePolicy::load(&path).unwrap();
        assert_eq!(p.scope_of(NAME), Scope::Device);
        assert!(!p.announce_globally(NAME) && p.announce_globally("llama3.2:1b"));

        // Still on the list from before it was deleted.
        let mut p = SharePolicy::share_list([NAME]);
        p.scopes.insert(NAME.into(), Scope::Global);
        p.global_consent.insert(NAME.into(), 5);
        p.write_atomic(&path).unwrap();
        keep_new_model_here(&path, NAME).unwrap();
        let p = SharePolicy::load(&path).unwrap();
        assert!(p.scope_of(NAME) == Scope::Device && p.global_consent.is_empty());

        // Not shared at all: the file isn't touched.
        SharePolicy::share_nothing().write_atomic(&path).unwrap();
        let before = std::fs::read(&path).unwrap();
        keep_new_model_here(&path, NAME).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), before);
        // A name the policy would keep under another one: refused, not shared.
        SharePolicy::share_all().write_atomic(&path).unwrap();
        assert!(keep_new_model_here(&path, "hf.co/a/b:c.gguf").is_err());
        // Can't be read: the model isn't made.
        std::fs::write(&path, "{ not json").unwrap();
        assert!(keep_new_model_here(&path, NAME).is_err());

        // It runs before the model exists, under the policy's lock, and nothing here shares.
        let add = body("\nfn discover_add_blocking(");
        assert!(add.contains("SHARE_POLICY_WRITE.lock()") && add.contains("import(&job, &free_bytes, &keep_here,"));
        for w in ["start_provider", "confirm_sharing", "save_share_policy", "Scope::Global"] {
            assert!(!add.contains(w), "{w}");
        }
    }

    #[test]
    fn it_is_added_to_the_ollama_in_settings() {
        let mut s = Settings::default();
        assert_eq!(discover_ollama_url(&s), "http://127.0.0.1:11434");
        s.engine_endpoint = " http://127.0.0.1:11500 ".into();
        assert_eq!(discover_ollama_url(&s), "http://127.0.0.1:11434", "an address kept for another engine");
        s.engine_kind = "ollama".into();
        assert_eq!(discover_ollama_url(&s), "http://127.0.0.1:11500");
    }

    #[test]
    fn why_it_was_not_added_in_plain_words() {
        let why = |e| discover_add_failure(&e, NAME);
        assert_eq!(why(ImportError::NameTaken).why, "Ollama already has a model named hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M with a different file. Nothing was changed.");
        assert_eq!(why(ImportError::NoRoom { need: 2_191_000_000, free: 900_000_000 }).why, "Ollama makes its own copy, which needs 2.2 GB free. This disk has 0.9 GB.");
        assert_eq!(why(ImportError::Refused("no space left.".into())).why, "Ollama didn't add it: no space left.");
        assert_eq!(why(ImportError::Cancelled), DiscoverAdded::new("cancelled", ""));
        assert!(why(ImportError::NotAnswering).model.is_none());
    }

    #[test]
    fn the_sources_are_on_by_default_and_off_when_the_settings_cannot_be_read() {
        let old: Settings = serde_json::from_str("{}").unwrap();
        assert!(old.discover_hf && old.discover_pf && old.discover_share);
        let off: Settings = serde_json::from_str(r#"{"discover_pf":false,"discover_share":false}"#).unwrap();
        assert!(off.discover_hf && !off.discover_pf && !off.discover_share);
        let s = settings_when_unreadable();
        assert!(!s.discover_hf && !s.discover_pf);
    }

    /// Create keeps what you make: on by default (also for a settings file from before), off when the
    /// person switches it off; a save asks the setting first; the folder is the app's own data
    /// folder's; nothing in this part reaches the network; every command is granted and handled.
    #[test]
    fn create_keeps_what_you_make_on_this_computer_only() {
        let old: Settings = serde_json::from_str("{}").unwrap();
        assert!(old.keep_created && Settings::default().keep_created);
        let off: Settings = serde_json::from_str(r#"{"keep_created":false}"#).unwrap();
        assert!(!off.keep_created);
        let save = body("\nfn created_save(");
        assert!(save.find(".keep_created").unwrap() < save.find("CREATED.save(").unwrap());
        assert!(save.contains("return Err(CREATED_OFF.into());"));
        assert_eq!(app_source().matches("CREATED.save(").count(), 1);
        assert_eq!(created_dir(), openhydra_dir().join("created"));
        let src = app_source();
        let part = &src[src.find("// ── Create keeps what you make").unwrap()..src.find("// ── Models › Discover").unwrap()];
        for w in ["reqwest", "http", "https_transport", "println!", "eprint", "push_log"] {
            assert!(!part.contains(w), "{w}");
        }
        // The folder opened is this one: the page names nothing.
        assert!(src.contains("\nfn created_open_folder() -> Result<(), String> {"), "no argument");
        let handlers = &src[src.find("generate_handler![").unwrap()..];
        let handlers = &handlers[..handlers.find(']').unwrap()];
        for cmd in ["discover_popular", "created_save", "created_list", "created_read", "created_delete", "created_clear", "created_open_folder"] {
            assert!(handlers.contains(&format!("{cmd},")), "{cmd}");
            assert!(include_str!("../build.rs").contains(&format!("\"{cmd}\"")), "{cmd}");
            assert!(include_str!("../capabilities/default.json").contains(&format!("\"allow-{}\"", cmd.replace('_', "-"))), "{cmd}");
        }
    }

    /// Every request happens off the main thread, only in these commands, only with its source's
    /// switch on, and through a finder that reads the public-network setting before each one.
    #[test]
    fn only_the_discover_commands_ask_and_only_with_the_switch_on() {
        let src = app_source();
        for (cmd, call) in [("discover_search_hf", "DISCOVER.search_hf("), ("discover_popular", "DISCOVER.popular("), ("discover_search_pf", "DISCOVER.search_pf("), ("discover_files", "DISCOVER.files("), ("discover_check", "DISCOVER.check("), ("discover_model", "DISCOVER.model(")] {
            let b = body(&format!("\nasync fn {cmd}("));
            assert_eq!(src.matches(call).count(), 1, "{call}");
            let (sw, off, ask) = (b.find("discover_sources(&app)").unwrap(), b.find("spawn_blocking(").unwrap(), b.find(call).unwrap());
            assert!(sw < off && off < ask, "{cmd}");
        }
        let link = body("\nfn discover_link(");
        assert!(link.find("discover_sources(app).1").unwrap() < link.find("DISCOVER.magnet(").unwrap());
        assert_eq!(src.matches("DISCOVER.magnet(").count(), 1);
        let at = src.find("static DISCOVER:").unwrap();
        assert!(src[at..at + src[at..].find("\n});\n").unwrap()].contains("Box::new(pirateface_public_now)"));
        // The only way to the torrent app: a link that passed the check. The web opener is unchanged.
        assert_eq!(src.matches("torrent_app::open(").count(), 1);
        assert!(!body("\nfn open_external(").contains("magnet"));
        assert!(open_external("magnet:?xt=urn:btih:b33eecf6649839b267bc32e04ea2f4a9a9f7156a".into()).is_err());
        // Nothing of a search, a link or a path is written to a log.
        let at = src.find("// ── Models › Discover").unwrap();
        let part = &src[at..src.find("/// One pass of the automatic checks").unwrap()];
        for w in ["println!", "eprint", "absorb_line", "push_log"] {
            assert!(!part.contains(w), "{w}");
        }
    }

    /// Stage 2: the tool is set up and run only by these commands, never in a private deployment, and
    /// ends with the app.
    #[test]
    fn downloading_happens_on_a_click_only_and_ends_with_the_app() {
        let src = app_source();
        for (call, cmd) in [("pf_tool::set_up(", "\nasync fn discover_setup("), ("PF_DOWNLOADS.add(", "\nfn discover_download(")] {
            assert_eq!(src.matches(call).count(), 1, "{call}");
            let b = body(cmd);
            let (asked, does) = (b.find("pirateface_public_now()").unwrap(), b.find(call).unwrap());
            assert!(asked < does, "{cmd}");
        }
        let at = src.find("static PF_DOWNLOADS:").unwrap();
        assert!(src[at..at + src[at..].find("\n});\n").unwrap()].contains("public_now: Box::new(pirateface_public_now)"));
        assert!(body("\nfn kill_all(").contains("PF_DOWNLOADS.quit();"));
        assert!(body("\nextern \"C\" fn on_signal(").contains("end_trees_from_signal();"));
        assert!(body("\nfn sweep_stale_agents(").contains("pf_tool::sweep(&pf_place());"));
        // No app here: nothing public, so nothing starts.
        assert_eq!(discover_download("a/b".into(), "Q4_K_M".into(), true, None).state, "failed");
        assert!(!discover_cancel("a/b".into(), "Q4_K_M".into(), None), "nothing runs");
    }
}

/// The ten fixes after the Windows and Linux runs (17 Dec 2026; contract stage 3a).
#[cfg(test)]
mod fixes_1217 {
    use super::*;
    use openhydra_agent::share_policy::{Scope, ShareChoice};
    use openhydra_agent::SharePolicy;

    /// A policy file with something in every field.
    const FULL: &str = r#"{"version":3,"mode":"list","models":["a","b","hf.co/Q/R:Q4_K_M"],
        "scopes":{"a":"private","b":"global","hf.co/Q/R:Q4_K_M":"holder"},"default_scope":"private",
        "global_consent":{"b":7},"default_global_consent":9,"allow_remote_publish":false,
        "swarms":{"a":["11"]},"teams":{"a":["research"]},"uncensored_consent":{"x-abliterated":5},
        "sources":{"a":"hf:unsloth/g@main","hf.co/Q/R:Q4_K_M":"hf-ollama:Q/R@Q4_K_M","gone":"hf:o/r@main"}}"#;

    fn full() -> SharePolicy {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("share-policy.json");
        std::fs::write(&p, FULL).unwrap();
        SharePolicy::load(&p).unwrap()
    }
    /// What the Share screen sends (`policyPayload` in s-share.js): everything but the sources.
    fn sent() -> serde_json::Value {
        let mut v: serde_json::Value = serde_json::from_str(FULL).unwrap();
        v.as_object_mut().unwrap().remove("sources");
        v
    }

    /// The most serious finding of both runs: any change on the Share screen deleted every source.
    #[test]
    fn a_save_from_the_page_keeps_the_sources() {
        let prev = full();
        let mut v = sent();
        v["models"] = serde_json::json!(["a"]);
        v["scopes"] = serde_json::json!({"a": "holder"});
        let mut p = page_policy(v, &prev).unwrap();
        guard_share_widening(&mut p, &prev, &ShareChoice::default()).unwrap();
        assert_eq!(p.sources, prev.sources, "all of them, also of models that aren't shared");
        assert_eq!((p.models.len(), p.scopes["a"]), (1, Scope::Holder), "the change itself is made");
        // Only `set_model_source` changes them: what a page sends, an old copy or nothing, doesn't.
        for s in [serde_json::json!({}), serde_json::json!({"a": "hf:someone/else@main"})] {
            let mut v = sent();
            v["sources"] = s;
            assert_eq!(page_policy(v, &prev).unwrap().sources, prev.sources);
        }
        // No policy before: the page can't make sources up either.
        let mut v = sent();
        v["sources"] = serde_json::json!({"a": "hf:someone/else@main"});
        assert!(page_policy(v, &SharePolicy::share_nothing()).unwrap().sources.is_empty());
    }

    /// The same loss for every other field a page might leave out, as an older or a newer page does.
    #[test]
    fn a_field_the_page_left_out_is_kept() {
        let prev = full();
        assert_eq!(page_policy(sent(), &prev).unwrap(), prev);
        let all = sent();
        for k in all.as_object().unwrap().keys() {
            let mut v = all.clone();
            v.as_object_mut().unwrap().remove(k);
            let got = page_policy(v, &prev).unwrap();
            // The file leaves these out when they are empty, so a page that does means "none" (the
            // Share screen puts the file back that way when "Start sharing?" is declined).
            let want = match k.as_str() {
                "swarms" => SharePolicy { swarms: Default::default(), ..prev.clone() },
                "teams" => SharePolicy { teams: Default::default(), ..prev.clone() },
                "uncensored_consent" => SharePolicy { uncensored_consent: Default::default(), ..prev.clone() },
                _ => prev.clone(),
            };
            assert_eq!(got, want, "{k}");
        }
        // What is read can be sent back, whatever it holds.
        for p in [prev.clone(), SharePolicy::share_nothing(), SharePolicy::share_all()] {
            assert_eq!(page_policy(serde_json::to_value(&p).unwrap(), &prev).unwrap(), SharePolicy { sources: prev.sources.clone(), ..p });
        }
        // One that is there but empty is the page's choice.
        let mut v = sent();
        for k in ["swarms", "teams", "uncensored_consent", "global_consent"] {
            v[k] = serde_json::json!({});
        }
        v["default_global_consent"] = serde_json::Value::Null;
        let p = page_policy(v, &prev).unwrap();
        assert!(p.swarms.is_empty() && p.teams.is_empty() && p.uncensored_consent.is_empty() && p.global_consent.is_empty() && p.default_global_consent.is_none());
        assert!(page_policy(serde_json::json!("x"), &prev).is_err() && page_policy(serde_json::json!({"mode": "some"}), &prev).is_err());
    }

    /// The 12 Dec guard still decides who may use a model.
    #[test]
    fn the_audience_guard_still_refuses_what_nobody_chose() {
        let prev = full();
        let mut v = sent();
        v["scopes"]["a"] = "global".into();
        v["global_consent"]["a"] = 1.into();
        let mut p = page_policy(v.clone(), &prev).unwrap();
        assert!(guard_share_widening(&mut p, &prev, &ShareChoice::default()).is_err());
        let chosen = ShareChoice { models: [("a".to_string(), Scope::Global)].into(), all: false };
        let mut p = page_policy(v, &prev).unwrap();
        assert!(guard_share_widening(&mut p, &prev, &chosen).is_ok() && p.announce_globally("a"));
        // An entry left out of the scopes keeps the file's.
        let mut v = sent();
        v["scopes"].as_object_mut().unwrap().remove("hf.co/Q/R:Q4_K_M");
        let mut p = page_policy(v, &prev).unwrap();
        guard_share_widening(&mut p, &prev, &ShareChoice::default()).unwrap();
        assert_eq!(p.scopes["hf.co/Q/R:Q4_K_M"], Scope::Holder);
        // Stopping at "Share everything" isn't a way around it.
        let mut v = sent();
        v["mode"] = "all".into();
        v["default_scope"] = "global".into();
        assert!(guard_share_widening(&mut page_policy(v, &prev).unwrap(), &prev, &ShareChoice::default()).is_err());
    }

    /// The other writers of the file: the reset, and the one that drops an old "share everything".
    #[test]
    fn no_writer_of_the_policy_loses_the_sources() {
        let prev = full();
        let r = reset_policy(&prev);
        assert_eq!(r.sources, prev.sources);
        assert_eq!(SharePolicy { sources: Default::default(), ..r }, SharePolicy::share_nothing(), "everything else goes");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        let all = SharePolicy { sources: prev.sources.clone(), ..SharePolicy::share_all() };
        all.write_atomic(&path).unwrap();
        assert!(drop_inherited_share_all(&path));
        let p = SharePolicy::load(&path).unwrap();
        assert!(p.sources == prev.sources && !p.is_shared("a"));
        // A file that is there and can't be read now: nothing is written over it.
        let busy = dir.path().join("busy.json");
        std::fs::create_dir(&busy).unwrap();
        assert!(policy_before(&busy).unwrap_err().contains("couldn't be read"));
        assert_eq!(policy_before(&dir.path().join("none.json")).unwrap(), SharePolicy::share_nothing());
        // The whole file is written by two commands, and each reads it first, under the app's lock.
        let src = include_str!("main.rs");
        let src = &src[..src.find("\n#[cfg(test)]\nmod tests").unwrap()];
        assert_eq!(src.matches("    persist_share_policy(&state").count() + src.matches("    persist_share_policy_over(&state").count(), 2);
        for f in ["\nfn save_share_policy(", "\nfn reset_share_policy("] {
            let at = src.find(f).unwrap();
            let b = &src[at..at + src[at..].find("\n}\n").unwrap()];
            let (lock, read, write) = (b.find("SHARE_POLICY_WRITE.lock()").unwrap(), b.find("policy_before(").unwrap(), b.find("persist_share_policy").unwrap());
            assert!(lock < read && read < write, "{f}");
        }
    }

    /// Discover keeps the source when it adds a model to Ollama: nobody typed it.
    #[test]
    fn the_source_kept_by_discover_is_not_called_the_persons() {
        use openhydra_agent::discover::{ollama_name, source_link};
        let (name, link) = (ollama_name("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "Q4_K_M").unwrap(), source_link("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "Q4_K_M").unwrap());
        let v = kept_source_view(&name, &link);
        assert_eq!(v.text, "From Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M on Hugging Face. Kept on this device as this model's source; others see it as your statement.");
        assert_eq!((v.found, v.link.as_deref()), ("typed", Some(link.as_str())), "it can be changed and removed as before");
        // A different source for that name, or one for another model: the person's.
        for (m, l) in [(name.as_str(), "hf:unsloth/g@main"), ("my-model:latest", link.as_str())] {
            assert!(kept_source_view(m, l).text.ends_with("You added this source; others see it as your statement."), "{m}");
        }
    }

    /// A model that comes with an engine's install is the person's choice, and is never shared by itself.
    #[test]
    fn an_install_downloads_a_model_only_when_asked_and_keeps_it_here() {
        let src = include_str!("main.rs");
        let at = src.find("\nasync fn install_engine(").unwrap();
        let b = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(b.contains("installer::model_to_download(&recipe, with_model.unwrap_or(false))"));
        let (ask, keep, get) = (b.find("installer::install_question(").unwrap(), b.find("keep_new_model_here(").unwrap(), b.find("installer::pull_and_warm(").unwrap());
        assert!(ask < keep && keep < get, "asked about, kept to this computer, then downloaded");
        assert_eq!(src[..src.find("\n#[cfg(test)]\nmod tests").unwrap()].matches("pull_and_warm(").count(), 1);
    }

    /// The time a stopped download gets is the one that was tried, and a chosen file takes the place
    /// of a download's result.
    #[test]
    fn discover_uses_the_short_stop_and_forgets_an_earlier_download() {
        let src = include_str!("main.rs");
        let at = src.find("static PF_DOWNLOADS:").unwrap();
        assert!(src[at..at + src[at..].find("\n});\n").unwrap()].contains("grace: pf_tool::STOP_GRACE,"));
        let at = src.find("\nasync fn discover_choose_file(").unwrap();
        let b = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(b.find("DISCOVER.check_files(").unwrap() < b.find("PF_DOWNLOADS.forget_ended(&repo, &version)").unwrap());
        assert!(b.find("FileState::Cancelled, \"\"").unwrap() < b.find("DISCOVER.check_files(").unwrap(), "closing the file dialog changes nothing");
    }
}

/// Discover's other engines (17 Dec 2026; contract stage 3b).
#[cfg(test)]
mod engines_1217 {
    use super::*;
    use openhydra_agent::lmstudio_import::AddError;
    use openhydra_agent::share_policy::Scope;
    use openhydra_agent::SharePolicy;

    fn body(head: &str) -> &'static str {
        let src = include_str!("main.rs");
        let src = &src[..src.find("\n#[cfg(test)]\nmod tests").unwrap()];
        let at = src.find(head).unwrap_or_else(|| panic!("{head}"));
        &src[at..at + src[at..].find("\n}\n").unwrap()]
    }
    /// `parts` are in `text` in this order.
    fn in_order(text: &str, parts: &[&str]) {
        let mut at = 0;
        for p in parts {
            at += text[at..].find(p).unwrap_or_else(|| panic!("{p}, in its place")) + p.len();
        }
    }

    #[test]
    fn llama_cpp_is_started_where_the_app_looks_for_it() {
        let mut s = Settings::default();
        assert_eq!(llama_port(&s), 8080);
        s.engine_endpoint = "http://127.0.0.1:8099".into();
        assert_eq!(llama_port(&s), 8080, "an address kept for another engine");
        s.engine_kind = "llama-cpp".into();
        assert_eq!(llama_port(&s), 8099);
        for other in ["http://10.0.0.5:8099", "http://127.0.0.1", "nonsense", ""] {
            s.engine_endpoint = other.into();
            assert_eq!(llama_port(&s), 8080, "{other}");
        }
    }

    /// With "Share everything" on, a model that appears through these buttons stays on this computer.
    #[test]
    fn nothing_is_shared_by_itself() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        SharePolicy::share_all().write_atomic(&path).unwrap();
        SharePolicy::hold_new_models(&path, ["old".to_string()].into()).unwrap();
        // llama.cpp started while LM Studio is being added to: kept here for after the hold too.
        keep_new_model_here(&path, "m-Q4_K_M").unwrap();
        // A save from the Share screen meanwhile doesn't end the hold, and can't make one up.
        let prev = SharePolicy::load(&path).unwrap();
        let mut sent = serde_json::to_value(SharePolicy::share_all()).unwrap();
        assert_eq!(page_policy(sent.clone(), &prev).unwrap().hold_new, prev.hold_new);
        assert!(prev.hold_new.is_some());
        sent["hold_new"] = serde_json::json!(["x"]);
        assert_eq!(page_policy(sent, &SharePolicy::share_all()).unwrap().hold_new, None);
        SharePolicy::release_new_models(&path, &["qwen".into()], &[]).unwrap();
        let p = SharePolicy::load(&path).unwrap();
        for m in ["m-Q4_K_M", "qwen"] {
            assert!(p.scope_of(m) == Scope::Device && !p.announce_globally(m), "{m}");
        }
        assert!(p.announce_globally("old"));

        in_order(body("\nfn discover_run_blocking("), &["LLAMA.turn()", "llama_run::who(port)", "keep_new_model_here(&share_policy_path(), &name)", "LLAMA.start(job)", "keep_found_source("]);
        in_order(body("\nfn discover_add_lmstudio_blocking("), &["lmstudio_turn(&run.cancel, &waiting)", "known_models(found, &offered, names, held_back, &current_policy())", "hold_new_models(&share_policy_path(), known.clone())", "release_new_models(&share_policy_path(), new, renamed)", "Keep { hold: &hold, release: &release }", "drop(turn)"]);
        for f in ["\nfn discover_run_blocking(", "\nfn discover_add_lmstudio_blocking(", "\nfn stop_llama("] {
            for w in ["start_provider", "confirm_sharing", "save_share_policy", "Scope::Global"] {
                assert!(!body(f).contains(w), "{f}: {w}");
            }
        }
    }

    /// Linux run 17 Dec 2026: adding a model started LM Studio's server, and "Share everything" then
    /// shared the one LM Studio comes with.
    #[test]
    fn only_what_the_app_saw_or_the_person_chose_goes_on_being_shared() {
        let set = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<std::collections::BTreeSet<_>>();
        let mut p = SharePolicy::share_all();
        p.scopes.insert("chosen".into(), Scope::Holder);
        p.scopes.insert("gone".into(), Scope::Global);
        let none = set(&[]);
        assert_eq!(known_models(set(&["seen"]), &none, &set(&["seen", "chosen", "nomic-embed"]), &none, &p), set(&["seen", "chosen"]));
        assert_eq!(known_models(set(&[]), &none, &set(&["a", "b"]), &none, &SharePolicy::share_list(["b"])), set(&["b"]));
        // 17 Dec 2026: what the sharing process offers counts where LM Studio still has it; a name it
        // offers from a model deleted since doesn't, and the repository's other versions are held
        // back while LM Studio renames them.
        assert_eq!(known_models(set(&["ollama:1b"]), &set(&["lms-a", "gone"]), &set(&["lms-a"]), &none, &p), set(&["ollama:1b", "lms-a"]));
        assert_eq!(known_models(set(&["q"]), &set(&["q"]), &set(&["q", "chosen"]), &set(&["q"]), &p), set(&["chosen"]));
    }

    /// "Chat" opens a model nobody may use to this computer, and changes nothing else.
    #[test]
    fn chatting_never_shares_a_model_with_others() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        open_to_this_computer(&path, "new").unwrap();
        let p = SharePolicy::load(&path).unwrap();
        assert!(p.is_shared("new") && p.scope_of("new") == Scope::Device && !p.announce_globally("new") && !p.is_shared("other"));
        // An old consent doesn't count for it, and one that is shared stays as it is.
        let mut p = SharePolicy::share_list(["to-holders"]);
        p.scopes.insert("to-holders".into(), Scope::Holder);
        p.global_consent.insert("new".into(), 5);
        p.write_atomic(&path).unwrap();
        open_to_this_computer(&path, "to-holders").unwrap();
        assert_eq!(SharePolicy::load(&path).unwrap().scope_of("to-holders"), Scope::Holder);
        open_to_this_computer(&path, "new").unwrap();
        let p = SharePolicy::load(&path).unwrap();
        assert!(p.scope_of("new") == Scope::Device && p.global_consent.is_empty());
        // "Share everything" has it already.
        let all = SharePolicy::share_all();
        all.write_atomic(&path).unwrap();
        open_to_this_computer(&path, "new").unwrap();
        assert_eq!(SharePolicy::load(&path).unwrap(), all);
        in_order(body("\nasync fn chat_here("), &["status.running", "\"off\"", "open_to_this_computer(", "sharing_learns("]);
        assert!(!body("\nasync fn chat_here(").contains("start_provider"));
    }

    #[test]
    fn the_sharing_process_is_asked_by_the_name_it_uses() {
        let v = serde_json::json!({ "public_ids": { "q@q4": "q" }, "served_models": ["q", "x"] });
        assert!(sharing_knows(&v, "q@q4") && sharing_knows(&v, "x") && !sharing_knows(&v, "y") && !sharing_knows(&serde_json::json!({}), "x"));
    }

    /// The one the app started ends with the app, after the sharing process has left the network; one
    /// it didn't start is never ended.
    #[test]
    fn sharing_ends_before_the_engine_does() {
        in_order(body("\nfn kill_all("), &["GATEWAY_WANTED.store(false", "stop_agents_each(", "LLAMA.quit();"]);
        in_order(body("\nfn stop_llama("), &["if !offered_now(state, model)", "Scope::Device", "\"announced_models\"", "LLAMA.stop("]);
        let run = body("\nfn discover_run_blocking(");
        in_order(run, &["if !replace {", "\"other\"", "stop_llama(state, false)", "Who::Llama(m) => return RunReply::new(\"foreign\""]);
        assert_eq!(run.matches("stop_llama(").count(), 1);
        assert!(body("\nextern \"C\" fn on_signal(").contains("end_trees_from_signal();"));
    }

    #[test]
    fn where_a_model_came_from_is_kept_only_when_it_cannot_be_found() {
        const REPO: &str = "Qwen/Qwen2.5-0.5B-Instruct-GGUF";
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        SharePolicy::share_nothing().write_atomic(&path).unwrap();
        let source = |m: &str| SharePolicy::load(&path).unwrap().source_of(m).map(str::to_string);
        // In a Hugging Face cache: found by itself, with its version.
        let cache = std::fs::canonicalize(dir.path()).unwrap().join("models--Qwen--Qwen2.5-0.5B-Instruct-GGUF/snapshots").join("c".repeat(40));
        std::fs::create_dir_all(&cache).unwrap();
        std::fs::write(cache.join("m.gguf"), "x").unwrap();
        keep_found_source(&path, "qwen2.5-0.5b-instruct-q4_k_m", &cache.join("m.gguf"), REPO, None);
        assert_eq!(source("qwen2.5-0.5b-instruct-q4_k_m"), None);
        // Chosen from another folder: kept, and not called the person's doing.
        let file = dir.path().join("m.gguf");
        std::fs::write(&file, "x").unwrap();
        for name in ["qwen2.5-0.5b-instruct-q4_k_m", "qwen2.5-0.5b-instruct"] {
            keep_found_source(&path, name, &file, REPO, None);
            let link = source(name).unwrap();
            assert_eq!(link, "hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF@main");
            assert_eq!(kept_source_view(name, &link).text, "From Qwen/Qwen2.5-0.5B-Instruct-GGUF on Hugging Face. Kept on this device as this model's source; others see it as your statement.");
        }
        assert!(kept_source_view("my-model", "hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF@main").text.contains("You added this source"));
        // One the person typed stays.
        apply_source(&path, "mine", Some("hf:a/b@main".into())).unwrap();
        keep_found_source(&path, "mine", &file, REPO, None);
        assert_eq!(source("mine").as_deref(), Some("hf:a/b@main"));
    }

    #[test]
    fn whether_the_app_sees_a_model_in_lm_studio() {
        use std::cell::Cell;
        let (asked, started) = (Cell::new(0), Cell::new(0));
        let seen = |answers: &[Option<bool>], starts: bool| {
            asked.set(0);
            started.set(0);
            let see = || {
                asked.set(asked.get() + 1);
                *answers.get(asked.get() - 1).unwrap_or(answers.last().unwrap())
            };
            let start = || {
                started.set(started.get() + 1);
                if starts { Ok(()) } else { Err("no".to_string()) }
            };
            let (state, why) = lmstudio_seen("done", &see, &start, std::time::Duration::ZERO);
            (state, why.is_empty(), started.get())
        };
        assert_eq!(seen(&[Some(true)], true), ("done", true, 0), "its server runs: not started again");
        assert_eq!(seen(&[None, None, Some(false), Some(true)], true), ("done", true, 1));
        assert_eq!(seen(&[None], false), ("no_server", false, 1));
        assert_eq!(seen(&[Some(false)], true), ("not_seen", false, 0));
    }

    #[test]
    fn why_lm_studio_did_not_take_it_in_plain_words() {
        let why = |e| lmstudio_failure(&e);
        assert_eq!(why(AddError::NoRoom { need: 2_191_000_000, free: 900_000_000 }).why, "LM Studio needs its own copy here, which takes 2.2 GB free. This disk has 0.9 GB.");
        assert_eq!(why(AddError::NoLink).why, "LM Studio said it was added, but the link it made doesn't lead to the file. It was taken away again.");
        assert_eq!(why(AddError::Refused("EPERM: operation not permitted, symlink.".into())).why, "LM Studio didn't add it: EPERM: operation not permitted, symlink.");
        assert_eq!((why(AddError::OnlyCopy).state, why(AddError::NameTaken).state, why(AddError::Cancelled)), ("only_copy", "name_taken", DiscoverAdded::new("cancelled", "")));
        assert!([AddError::NotAnswering, AddError::Name, AddError::NotListed, AddError::NotKeptPrivate("x".into())].into_iter().all(|e| why(e).model.is_none()));
    }

    /// Without a model the dialog showed, nothing is started or looked for.
    #[test]
    fn only_a_checked_version_goes_anywhere() {
        in_order(body("\nfn discover_add_lmstudio_blocking("), &["DISCOVER.version(", "DISCOVER.verified(", "lmstudio::lms_binary()", "add(&job"]);
        in_order(body("\nasync fn discover_engines("), &["DISCOVER.version(", "DISCOVER.verified(", "installer::installed_on_disk(\"lm-studio\")"]);
        in_order(body("\nfn discover_run_blocking("), &["DISCOVER.version(", "DISCOVER.verified(", "installer::resolve_program(\"llama-server\")"]);
    }
}

/// The review of 17 Dec 2026 (engines and sharing): what the app does when LM Studio renames a
/// model, two additions overlap, Ollama respells a name, a save meets another writer, a chat is for
/// this computer only.
#[cfg(test)]
mod review_1217_c {
    use super::*;
    use openhydra_agent::share_policy::Scope;
    use openhydra_agent::SharePolicy;
    use std::collections::BTreeSet;

    fn body(head: &str) -> &'static str {
        let src = include_str!("main.rs");
        let src = &src[..src.find("\n#[cfg(test)]\nmod tests").unwrap()];
        let at = src.find(head).unwrap_or_else(|| panic!("{head}"));
        &src[at..at + src[at..].find("\n}\n").unwrap()]
    }
    fn in_order(text: &str, parts: &[&str]) {
        let mut at = 0;
        for p in parts {
            at += text[at..].find(p).unwrap_or_else(|| panic!("{p}, in its place")) + p.len();
        }
    }

    /// Two additions to LM Studio: the second waits for the first, says why, and can be cancelled;
    /// the end of an unfinished one at the start takes the same turn.
    #[test]
    fn one_addition_to_lm_studio_at_a_time() {
        let first = LMSTUDIO_TURN.lock().unwrap();
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let told = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let (c, t) = (cancel.clone(), told.clone());
        let waiter = std::thread::spawn(move || lmstudio_turn(&c, &|| { t.fetch_add(1, Ordering::SeqCst); }).is_some());
        while told.load(Ordering::SeqCst) == 0 {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        cancel.store(true, Ordering::SeqCst);
        assert!(!waiter.join().unwrap(), "cancelled while it waited");
        assert_eq!(told.load(Ordering::SeqCst), 1, "told once");
        drop(first);
        assert!(lmstudio_turn(&std::sync::atomic::AtomicBool::new(false), &|| panic!("free")).is_some());
        in_order(body("\nfn finish_model_hold("), &["LMSTUDIO_TURN.lock()", "names_now()", "new_after_hold(", "release_new_models("]);
        // An addition held back its repository's names: one something was chosen for isn't new.
        let mut p = SharePolicy::share_all();
        p.scopes.insert("q".into(), Scope::Holder);
        let set = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<BTreeSet<_>>();
        assert_eq!(new_after_hold(&set(&["q", "q@q4", "old"]), &set(&["old"]), &p), ["q@q4"]);
        assert!(body("\nfn finish_model_hold_later(").contains("while !finish_model_hold()"), "tried again while LM Studio doesn't answer");
    }

    /// A model LM Studio renamed: its price and "share at all hours" go with it, unless the new name
    /// has its own.
    #[test]
    fn a_renamed_models_price_and_hours_go_with_it() {
        let dir = tempfile::tempdir().unwrap();
        let (prices, schedule) = (dir.path().join("prices.json"), dir.path().join("schedule.json"));
        let mut p = openhydra_agent::prices::PriceFile { version: openhydra_agent::prices::FILE_VERSION, ..Default::default() };
        p.models.insert("q".into(), openhydra_agent::prices::ModelPrice { in_per_mtok: "0.10".into(), out_per_mtok: "0.40".into() });
        save_prices_at(&prices, p).unwrap();
        let mut s = starting_schedule(true);
        s.always_share = vec!["q".into(), "other".into()];
        write_atomic(&schedule, &serde_json::to_string(&s).unwrap()).unwrap();
        move_named_choices(&prices, &schedule, &[("q".into(), "q@q4".into())]);
        let book = openhydra_agent::prices::PriceBook::load(&prices).unwrap();
        assert!(book.price_of("q@q4").is_some() && read_prices_at(&prices).models.get("q").is_none());
        let s = openhydra_agent::schedule::Schedule::load(&schedule).unwrap().file;
        assert_eq!(s.always_share, ["other", "q@q4"]);
        // Nothing to move: the files are left alone.
        move_named_choices(&prices, &schedule, &[("x".into(), "x@1".into())]);
        assert_eq!(openhydra_agent::schedule::Schedule::load(&schedule).unwrap().file.always_share, ["other", "q@q4"]);
    }

    /// A save writes only over the file its questions were about: the sharing process may have made
    /// a model private for another device meanwhile.
    #[test]
    fn a_save_does_not_undo_a_change_made_while_it_asked() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        let mut public = SharePolicy::share_list(["a"]);
        public.scopes.insert("a".into(), Scope::Global);
        public.global_consent.insert("a".into(), 1);
        public.write_atomic(&path).unwrap();
        let read_first = policy_before(&path).unwrap();
        // Meanwhile, remote control: "make a private".
        SharePolicy::set_model_scope(&path, "a", Scope::Private, 2).unwrap();
        let err = write_policy_over(&path, &read_first, Some(&read_first)).unwrap_err();
        assert!(err.contains("changed meanwhile"), "{err}");
        assert_eq!(SharePolicy::load(&path).unwrap().scope_of("a"), Scope::Private, "the remote change stays");
        // Unchanged: written. No file: what the save read as sharing nothing.
        let now = policy_before(&path).unwrap();
        write_policy_over(&path, &SharePolicy::share_nothing(), Some(&now)).unwrap();
        let none = dir.path().join("none.json");
        write_policy_over(&none, &public, Some(&SharePolicy::share_nothing())).unwrap();
        in_order(body("\nfn save_share_policy("), &["policy_before(", "hold_new: None", "guard_share_widening(&mut policy, &prev", "policy.hold_new = hold", "persist_share_policy_over(&state, &policy, Some(&file))"]);
    }

    /// During a hold, a model the person shares by name is asked about now and shared now; the rest
    /// waits for the hold to end.
    #[test]
    fn a_model_named_in_a_save_during_a_hold_is_known() {
        let mut file = SharePolicy::share_list(["a"]);
        file.hold_new = Some(BTreeSet::from(["a".to_string()]));
        let mut page = file.clone();
        page.models.insert("b".into());
        page.scopes.insert("b".into(), Scope::Global);
        let choice = openhydra_agent::share_policy::ShareChoice { models: [("b".to_string(), Scope::Global)].into(), all: false };
        assert_eq!(named_in_save(&page, &file, &choice), BTreeSet::from(["b".to_string()]));
        // Without the hold the question sees it.
        page.global_consent.insert("b".into(), 1);
        assert!(global_exposure(&page).models.is_empty(), "what the questions saw before");
        let free = SharePolicy { hold_new: None, ..page };
        assert!(global_exposure(&free).models.contains("b"));
    }

    /// LM Studio's versions as the pages read them, and a page's save of what it was shown.
    #[test]
    fn the_pages_are_told_about_versions_and_saving_them_back_changes_nothing() {
        let mut file = SharePolicy::share_all();
        file.scopes.insert("q".into(), Scope::Device);
        file.sources.insert("x-Q4".into(), "hf:o/x-abliterated-GGUF@main".into());
        let here = vec!["q@q4".to_string(), "q@q8".to_string(), "x-Q4".to_string()];
        let v = policy_view(&file, &here).unwrap();
        assert_eq!(v["scopes"]["q@q4"], "device");
        assert_eq!(v["versions"], serde_json::json!({ "q@q4": "q", "q@q8": "q" }));
        assert_eq!(v["uncensored_by_source"], serde_json::json!(["x-Q4"]));
        let back = page_policy(v, &file).unwrap();
        assert_eq!(back, file, "nothing chosen for the versions; the extra fields are ignored");
        // A page's copy from before a rename: its choices go with the model.
        let mut renamed = file.clone();
        renamed.scopes.remove("q");
        renamed.scopes.insert("q@q4".into(), Scope::Holder);
        renamed.scopes.insert("q".into(), Scope::Device);
        renamed.renamed.insert("q".into(), "q@q4".into());
        let mut old = file.clone();
        old.scopes.insert("q".into(), Scope::Holder);
        let restored = page_policy(serde_json::to_value(&old).unwrap(), &renamed).unwrap();
        assert_eq!((restored.scopes.get("q@q4"), restored.scopes.get("q")), (Some(&Scope::Holder), Some(&Scope::Device)));
        // A page's current copy: as it is.
        assert_eq!(page_policy(serde_json::to_value(&renamed).unwrap(), &renamed).unwrap(), renamed);
    }

    /// 18 Dec 2026: only the page's mark keeps a conversation here. A name this computer also has
    /// (sharing off, the network offering it; a key card for it) changes nothing.
    #[test]
    fn only_a_conversation_the_page_keeps_here_stays_here() {
        let view = serde_json::json!({ "public_ids": { "q@q4": "q" } });
        let mut b = serde_json::json!({ "model": "q@q4", "openhydra": { "fallback": "ask" } });
        hold_chat_here(&mut b, Some(&view));
        assert_eq!((b["model"].as_str(), b["openhydra"]["here"].as_bool(), b["openhydra"]["fallback"].as_str()), (Some("q"), Some(true), Some("ask")));
        let mut b = serde_json::json!({ "model": "qwen2.5:7b" });
        hold_chat_here(&mut b, None);
        assert_eq!((b["model"].as_str(), b["openhydra"]["here"].as_bool()), (Some("qwen2.5:7b"), Some(true)));
        // Without the mark nothing is added, whatever this computer has.
        for f in ["\nasync fn chat_completion_stream(", "\nasync fn chat_completion("] {
            let b = body(f);
            assert!(b.contains("here: Option<bool>") && b.contains("if here == Some(true) {\n            hold_chat_here(&mut body"), "{f}");
        }
        let src = include_str!("main.rs");
        let src = &src[..src.find("\n#[cfg(test)]\nmod tests").unwrap()];
        assert!(!src.contains("SEEN_HERE") && !src.contains("fn chat_target("), "no guess from the model's name");
    }

    /// Two publishers' files can have one name: the source kept for the other one is replaced.
    #[test]
    fn a_source_kept_for_another_publishers_file_is_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("share-policy.json");
        let file = dir.path().join("Qwen3-8B-Q4_K_M.gguf");
        std::fs::write(&file, b"x").unwrap();
        let mut p = SharePolicy::share_all();
        p.sources.insert("Qwen3-8B-Q4_K_M".into(), "hf:unsloth/Qwen3-8B-GGUF@main".into());
        p.write_atomic(&path).unwrap();
        keep_found_source(&path, "Qwen3-8B-Q4_K_M", &file, "Qwen/Qwen3-8B-GGUF", None);
        assert_eq!(SharePolicy::load(&path).unwrap().source_of("Qwen3-8B-Q4_K_M"), Some("hf:Qwen/Qwen3-8B-GGUF@main"));
        // The same repository's, as typed with a version: kept.
        let typed = format!("hf:Qwen/Qwen3-8B-GGUF@{}", "a".repeat(40));
        apply_source(&path, "Qwen3-8B-Q4_K_M", Some(typed.clone())).unwrap();
        keep_found_source(&path, "Qwen3-8B-Q4_K_M", &file, "Qwen/Qwen3-8B-GGUF", None);
        assert_eq!(SharePolicy::load(&path).unwrap().source_of("Qwen3-8B-Q4_K_M"), Some(typed.as_str()));
    }
}

/// Engine memory (18 Dec 2026): what an engine says about memory reaches this computer's Engines
/// screen, and nothing else; an Ollama model is named only as one of the engine's own listed models.
#[cfg(test)]
mod engine_memory_1218 {
    use openhydra_agent::engine_memory::{CardMemory, DeviceMemory, EngineMemory};

    fn m(r: &str) -> openhydra_agent::adapter::DetectedModel {
        openhydra_agent::adapter::DetectedModel { engine_ref: r.into(), canonical_id: String::new(), family: String::new(), params: String::new(), quant: String::new(), size_bytes: 0, weight_digest: String::new(), tool_calling: Default::default(), decision: Default::default() }
    }

    #[test]
    fn the_page_hears_what_the_engine_says() {
        let exo = EngineMemory { devices: vec![DeviceMemory { ram_bytes: 68719476736, chip: "Apple M4 Pro".into() }, DeviceMemory { ram_bytes: 0, chip: String::new() }], ..Default::default() };
        let v = serde_json::to_value(super::engine_view("exo", "u", vec![m("mlx/x")], Some(exo))).unwrap();
        assert_eq!(v["memory"], serde_json::json!({ "devices": [{ "ram_bytes": 68719476736u64, "chip": "Apple M4 Pro" }, { "ram_bytes": 0, "chip": "" }], "ram_bytes": 0, "cards": [], "unified": false, "partly_on_processor": [] }));
        let comfy = EngineMemory { ram_bytes: 1 << 36, cards: vec![CardMemory { kind: "cuda".into(), vram_bytes: 1 << 34 }], ..Default::default() };
        let v = serde_json::to_value(super::engine_view("comfyui", "u", vec![], Some(comfy))).unwrap();
        assert_eq!(v["memory"]["cards"], serde_json::json!([{ "kind": "cuda", "vram_bytes": 1u64 << 34 }]));
        assert_eq!(v["memory"]["ram_bytes"], serde_json::json!(1u64 << 36));
    }

    #[test]
    fn nothing_reported_is_null() {
        let v = serde_json::to_value(super::engine_view("vllm", "u", vec![m("q")], None)).unwrap();
        assert_eq!(v["memory"], serde_json::Value::Null);
        let v = serde_json::to_value(super::engine_view("ollama", "u", vec![m("q:1")], Some(EngineMemory::default()))).unwrap();
        assert_eq!(v["memory"], serde_json::Value::Null, "an engine that answered with nothing to say");
    }

    #[test]
    fn an_ollama_model_is_named_only_as_one_of_its_listed_models() {
        let ps = EngineMemory { partly_on_processor: vec!["qwen3:32b".into(), "mistral".into(), "<b>not-listed</b>".into()], ..Default::default() };
        let v = super::engine_view("ollama", "u", vec![m("qwen3:32b"), m("mistral:latest"), m("tinyllama:latest")], Some(ps));
        assert_eq!(v.memory.unwrap().partly_on_processor, ["qwen3:32b", "mistral:latest"]);
        let only_strangers = EngineMemory { partly_on_processor: vec!["other:1".into()], ..Default::default() };
        assert_eq!(super::engine_view("ollama", "u", vec![m("q:1")], Some(only_strangers)).memory, None);
    }

    /// Nothing of it leaves the computer: the only place the desktop reads it is the Engines view.
    #[test]
    fn only_the_engines_view_reads_it() {
        let src = include_str!("main.rs");
        let code = &src[..src.find("mod engine_memory_1218").unwrap()];
        assert_eq!(code.matches("detect_engines_with_memory").count(), 1, "only detect_engines_now asks");
        assert_eq!(code.matches(".memory_report(").count(), 0);
    }
}
