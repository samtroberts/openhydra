// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! `openhydra-agent` — the runnable pure-protocol host.
//!
//! Two roles, one binary (the single static daemon the plan targets):
//!
//! * **provide** — join the swarm, detect the operator's local engine (Ollama) models,
//!   advertise their canonical ids, and serve inbound inference by proxying to the engine.
//!   Never runs a model itself.
//! * **serve** — the consumer front door: an OpenAI-compatible HTTP/SSE gateway that
//!   discovers a provider for each request, streams the completion over libp2p, and
//!   settles a co-signed receipt at EOS.
//!
//! Both roles drive the swarm through [`NetworkHandle`] synchronously (no tokio in the
//! libp2p path), so `main` is a plain function — the gateway builds its own runtime
//! internally. A single node can't yet be both provider and gateway at once
//! (`NetworkHandle` is owned by one role); run two processes for the M3.1 two-node test.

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

use openhydra_agent::side_scorer::SideScored;
use std::path::PathBuf;
use std::time::Duration;

use clap::{Args, Parser, Subcommand};

use openhydra_agent::adapters::scoring::ScoringChoice;
use openhydra_agent::{
    live_comfyui, live_comfyui_with_workflows, live_exo, live_llamacpp, live_ollama, live_openai,
    serve_http, AupPolicy,
    ByokConfig, EconomyStats, EmbeddingConfig, EngineAdapter, Provider, RateLimitConfig,
    StatusServer, TransferStats, DEFAULT_ANTHROPIC_URL, DEFAULT_COMFYUI_URL, DEFAULT_EXO_URL,
    DEFAULT_GEMINI_URL, DEFAULT_LLAMACPP_URL, DEFAULT_LM_STUDIO_URL, DEFAULT_OLLAMA_URL,
    DEFAULT_OPENAI_EMBEDDINGS_URL, DEFAULT_SGLANG_URL, DEFAULT_VLLM_URL,
};
use openhydra_network::handle::NetworkHandle;
use openhydra_network::node::NodeConfig;
use openhydra_protocol::store::Store;

mod launch;
mod connect_cli;
mod refbuild;
mod refbuild_texts;
mod registry_cli;

/// OpenHydra agent — a gateway in front of whatever inference engine you already run.
#[derive(Parser)]
#[command(name = "openhydra-agent", version, about)]
struct Cli {
    #[command(flatten)]
    node: NodeArgs,

    #[command(subcommand)]
    role: Role,
}

/// Swarm-node flags shared by both roles. Omitted flags fall back to [`NodeConfig`]'s
/// defaults (per-user identity file, dual-stack TCP+QUIC on :4001, no bootstrap peers).
#[derive(Args)]
struct NodeArgs {
    /// Path to the ed25519 identity key (created if absent).
    #[arg(long)]
    identity: Option<PathBuf>,

    /// libp2p listen multiaddr (repeatable). Defaults to dual-stack TCP+QUIC on :4001.
    #[arg(long = "listen")]
    listen: Vec<String>,

    /// Bootstrap peer multiaddr to dial on start (repeatable). On a LAN, mDNS discovers
    /// peers without this (not on a private network: see `--no-mdns`); across networks, point at a
    /// known peer/relay.
    #[arg(long = "bootstrap")]
    bootstrap: Vec<String>,

    /// Opt into acting as a temporary circuit-relay for other peers (off by default).
    #[arg(long)]
    peer_relay: bool,

    /// Relay through OpenHydra's production relays as well as your bootstraps. `auto` (default):
    /// yes on the public network (no --bootstrap, or one of them is a production bootstrap), no for
    /// a private deployment whose bootstraps are all its own. `on` / `off` force it.
    #[arg(long = "public-relays", default_value = "auto", value_parser = ["auto", "on", "off"])]
    public_relays: String,

    /// Never use OpenHydra's own relays as a relay hop: no reservation on them, no connection through
    /// them. The node stays on the public network (it still dials OpenHydra's bootstraps directly,
    /// finds peers and announces through them), but behind NAT nobody can reach it unless a direct
    /// connection works (a public or mapped port, IPv6, the LAN, or a relay of your own given with
    /// `--bootstrap`), and it can use only providers it can dial directly. No effect with
    /// `--public-relays off`, which already keeps away from every OpenHydra peer.
    #[arg(long = "no-openhydra-relays")]
    no_openhydra_relays: bool,

    /// Where the signed list of OpenHydra's bootstraps is fetched from (HTTPS, or http:// to
    /// localhost), or `off`: start from the bootstraps built into this release. Default: OpenHydra's
    /// (dl.openhydra.co) on the public network, `off` on a private deployment (`--public-relays off`,
    /// a peer allowlist, a private network key, or only bootstraps of its own). With a list, OpenHydra's
    /// bootstraps are the list's, however they were given; your own stay.
    #[arg(long = "bootstrap-list-url")]
    bootstrap_list_url: Option<String>,

    /// Which relays to hold a slot on, so peers behind NAT can reach this node. `sharing`
    /// (default): only while it shares models, on the two nearest relays. `all`: on every relay from
    /// the start, as 0.3.25 and before did. The probe always uses `all`.
    #[arg(long = "reserve-relays", default_value = "sharing", value_parser = ["sharing", "all"])]
    reserve_relays: String,

    /// Whether this node, when it only uses the network and has been idle for 3 minutes, closes
    /// its connections and reads the model list every few minutes instead. `on-demand` (default):
    /// yes; its next request reconnects it. `held`: it stays connected, as 0.3.25 and before did.
    /// A node that shares models always stays connected.
    #[arg(long = "consumer-connection", default_value = "on-demand", value_parser = ["on-demand", "held"])]
    consumer_connection: String,

    /// Experimental: Tier-2 connection reversal — when this node holds only a relayed
    /// connection to a peer that advertises globally-routable direct addresses, dial
    /// those directly to escape the relay (off by default). The one NAT escape that
    /// works on symmetric CGNAT. See docs/PEER_CONNECTIVITY.md.
    #[arg(long)]
    connection_reversal: bool,

    /// Experimental (#43-W2): CPE gateway IP for the PCP (RFC 6887) inbound-v6
    /// firewall-pinhole maintainer. Off unless set. When your router speaks PCP,
    /// this opens the listen ports inbound on your global IPv6 so AutoNAT can
    /// confirm reachability and promote the node to a relay/server — the v6
    /// sibling of the v4 UPnP/NAT-PMP mapping. See docs/IPV6_REACHABILITY.md.
    #[arg(long = "pcp-gateway")]
    pcp_gateway: Option<std::net::IpAddr>,

    /// Turn LAN discovery (mDNS) off. On by default: peers on the same network find each other and
    /// connect directly, with or without internet. An off switch in case it misbehaves somewhere.
    /// Always off with `--private-network-key-file`: mDNS tells everyone on the LAN a node's peer id
    /// and addresses, and a private deployment's nodes find each other through its bootstraps.
    #[arg(long = "no-mdns")]
    no_mdns: bool,

    /// Hole punch, one verified address book: offer peers in a hole punch only addresses of this
    /// device that are known to be live (seen from its listening port, with a connection behind
    /// them), freshest first. `on` (default) or `off` (the candidate list as in 0.3.25).
    #[arg(long = "punch-address-book", default_value = "on", value_parser = ["on", "off"])]
    punch_address_book: String,

    /// Hole punch, a fresh address at the moment of the punch: before an exchange, a short QUIC
    /// connection to a bootstrap from the listening port, so a live QUIC address is on offer. `on`
    /// (default) or `off`. Works with the address book only (`--punch-address-book on`).
    #[arg(long = "punch-fresh-quic", default_value = "on", value_parser = ["on", "off"])]
    punch_fresh_quic: String,

    /// Hole punch, tried again: a punch that failed is tried again on the same relayed connection,
    /// with growing waits and caps, instead of staying on the relay. `on` (default) or `off`.
    /// Works with the address book only (`--punch-address-book on`).
    #[arg(long = "punch-retry", default_value = "on", value_parser = ["on", "off"])]
    punch_retry: String,

    /// Hole punch, chat side: hold a dial through a relay up to 300 ms until a fresh QUIC address
    /// is in, so the first punch can offer it. `off` (default) or `on`. Works with `--punch-retry on`
    /// and `--punch-fresh-quic on`.
    #[arg(long = "punch-hold-relay-dial", default_value = "off", value_parser = ["on", "off"])]
    punch_hold_relay_dial: String,

    /// Hole punch, chat side: after a failed punch, one new circuit through the relay in use, so the
    /// sharing peer tries again (also a released one). `off` (default) or `on`; at most 3 an hour per
    /// peer. Works with `--punch-retry on`.
    #[arg(long = "punch-retry-circuit", default_value = "off", value_parser = ["on", "off"])]
    punch_retry_circuit: String,

    /// Hole punch, TCP repairs: an earlier dial or a just-closed connection no longer holds the
    /// address pair a punch needs ("address in use"), and the listening-port connection to the home
    /// bootstrap is restored when the pair's lock ends. `on` (default) or `off`.
    #[arg(long = "punch-tcp-repair", default_value = "on", value_parser = ["on", "off"])]
    punch_tcp_repair: String,

    /// Hole punch, the router's kind: measure from what two bootstraps see whether this device's
    /// router gives each destination its own port, and act only on a verdict two measurements agree on.
    /// `on` (default) or `off`. Works with the address book only (`--punch-address-book on`).
    #[arg(long = "punch-router-probe", default_value = "on", value_parser = ["on", "off"])]
    punch_router_probe: String,

    /// Hole punch over IPv6: announce only this device's preferred global IPv6 addresses (never
    /// link-local, loopback, unique-local, Teredo, deprecated or tentative ones; temporary ones only
    /// with `--ipv6-temporary-only`), keep running over IPv4 when an IPv6 listen fails, and treat a
    /// rotated temporary address as no network change. `on` (default) or `off` (every IPv6 address
    /// announced, as before). The desktop app also listens on IPv6 with it on.
    #[arg(long = "punch-ipv6", default_value = "on", value_parser = ["on", "off"])]
    punch_ipv6: String,

    /// Announce only this device's temporary (privacy) IPv6 addresses, and no IPv6 address at all
    /// where the system has temporary addresses turned off: its stable address, which names this
    /// device across networks, is never sent to peers. For a personal device; the desktop app always
    /// sets it. Without it a node announces its global IPv6 addresses, stable ones included (what a
    /// server needs). Part of `--punch-ipv6` (nothing with it off or with `--punch-legacy`).
    #[arg(long = "ipv6-temporary-only")]
    ipv6_temporary_only: bool,

    /// The hole punch's kill switch: every `--punch-…` change off at once, so this node punches as
    /// 0.3.25 did, whatever the other `--punch-…` flags say. Also `OPENHYDRA_PUNCH_LEGACY=1`.
    #[arg(long = "punch-legacy")]
    punch_legacy: bool,

    /// Name of this private network (letters, digits, `.`, `_`, `-`). By default a private
    /// deployment is told apart by its bootstraps' ids, so nodes given different subsets of them
    /// count as different networks (and don't join up on a LAN); give every node the same name
    /// instead. Ignored on OpenHydra's public network.
    #[arg(long = "network-id")]
    network_id: Option<String>,

    /// Allow connections only with the peers listed in this file (one peer id per line; `#` starts a
    /// comment). Any other peer is refused, on TCP, QUIC and relay circuits alike, so outsiders can't
    /// join a private deployment's network even if they know its addresses. The `--bootstrap` peers
    /// are always allowed. Off unless set.
    #[arg(long = "allow-peers-file")]
    allow_peers_file: Option<std::path::PathBuf>,

    /// Refuse the peers listed in this file (one peer id per line; `#` starts a comment): no
    /// connection with them is made or taken, and this node never asks them for an answer. The
    /// desktop app keeps the list its "Block this computer" makes here. A peer can also be blocked
    /// while the node runs (the status API's `POST /control/block?peer=<id>`); that lasts until it
    /// stops. A missing file is no list; a line that isn't a peer id stops the agent.
    #[arg(long = "block-peers-file")]
    block_peers_file: Option<std::path::PathBuf>,

    /// Allow connections with the peers this node's swarms and cards name, kept current while it
    /// runs: the members of every swarm it owns (`--swarms-dir`; a member approved now gets in, one
    /// revoked or expired is cut off within seconds) and, while an invite is open, the nodes whose
    /// joins wait; the owner nodes of the swarms it belongs to; the providers their verified adverts
    /// name; on a provider its `--self-consumer`, on a gateway the providers of its imported cards
    /// (`--cards-file`) and its `--self-provider`. Any other peer is refused, as with
    /// `--allow-peers-file` (the two add up). The `--bootstrap` peers are always allowed.
    ///
    /// It is checked when a connection is made, before any credential is presented. Members are
    /// listed to no one but the owner, so on a provider that only belongs to a swarm the other
    /// members can't connect under it: there, leave it off and rely on the membership check every
    /// request gets (the provider warns at start-up).
    #[arg(long = "allow-swarm-peers")]
    allow_swarm_peers: bool,

    /// Join the private network keyed by this file (a `swarm.key` in the `/base16/` encoding, as
    /// go-libp2p / IPFS write it; their `/base64/` and `/bin/` keys aren't read. Make one with
    /// `openhydra-agent network-key --out <file>`). Every TCP connection and relay circuit is
    /// encrypted with the key, so a node without it can't connect or relay at all. QUIC is off (it
    /// can't carry the key; see `--private-network-quic`), and so are OpenHydra's public bootstraps
    /// and relays: give the
    /// deployment's own with `--bootstrap`. Every node of the deployment needs the same file.
    #[arg(long = "private-network-key-file")]
    private_network_key_file: Option<std::path::PathBuf>,

    /// Keep QUIC on with `--private-network-key-file`. QUIC can't carry the network key, so its
    /// connections are guarded by a peer allowlist instead (`--allow-peers-file` or
    /// `--allow-swarm-peers`, required): TCP and relay circuits need the key, QUIC needs an allowed
    /// peer id. QUIC punches through NATs better than TCP.
    #[arg(long = "private-network-quic", requires = "private_network_key_file")]
    private_network_quic: bool,

    /// Serve a read-only introspection endpoint (peers / DHT / swarm / transfer
    /// counters as JSON) on this address, e.g. `127.0.0.1:9464` or `127.0.0.1:0`
    /// (ephemeral). Off unless set; bind loopback unless you mean to expose it. If
    /// `OPENHYDRA_STATUS_TOKEN` is set, requests must send it as a bearer token.
    #[arg(long = "status-bind")]
    status_bind: Option<String>,
}

/// How many times the first announcement is retried when the engine fails the request, and how long
/// apart (an engine that has just started can fail one or two).
const FIRST_ANNOUNCE_RETRIES: u32 = 6;
const FIRST_ANNOUNCE_RETRY_WAIT: Duration = Duration::from_secs(5);

/// `--allow-swarm-peers` was given: the provider or gateway keeps the peers its credentials name
/// allowed ([`keep_credential_peers`]).
static ALLOW_SWARM_PEERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The node's identity file, for the private-swarm loop (it signs adverts and opens sealed swarm
/// secrets with the node's key).
static IDENTITY_PATH: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// The node's identity, as loaded from [`IDENTITY_PATH`].
fn node_identity() -> Option<openhydra_network::identity::Identity> {
    openhydra_network::identity::Identity::load_or_create(IDENTITY_PATH.get()?).ok()
}

/// How often the peers the credentials name are worked out again (a few small files are read).
const CREDENTIAL_PEERS_EVERY: Duration = Duration::from_secs(5);

/// With `--allow-swarm-peers`, allow the peers `peers` names (asked with the time now, unix ms) now
/// and every few seconds while the process runs, so an approval or a revocation takes effect without
/// a restart. Without it, nothing.
fn keep_credential_peers(what: &'static str, peers: impl Fn(u64) -> std::collections::HashSet<String> + Send + 'static) {
    if !ALLOW_SWARM_PEERS.load(std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    let now = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
    let first = peers(now());
    eprintln!("openhydra-agent: --allow-swarm-peers: {} peer(s) allowed by {what}, kept current", first.len());
    for p in first.iter().filter(|p| !openhydra_network::fence::is_peer_id(p)) {
        eprintln!("openhydra-agent: --allow-swarm-peers: {p:?} is not a peer id; ignored");
    }
    openhydra_network::fence::set_credential_peer_ids(first.iter().map(String::as_str));
    std::thread::spawn(move || {
        let mut last = first;
        loop {
            std::thread::sleep(CREDENTIAL_PEERS_EVERY);
            // A panic working the set out must not leave it frozen (revocations would stop
            // applying, silently): it is logged and the next round tries again.
            let next = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| peers(now()))) {
                Ok(next) => next,
                Err(_) => {
                    eprintln!("openhydra-agent: --allow-swarm-peers: working out the allowed peers failed; keeping the last set");
                    continue;
                }
            };
            if next != last {
                let added = next.difference(&last).count();
                let removed = last.difference(&next).count();
                eprintln!("openhydra-agent: --allow-swarm-peers: {} peer(s) allowed by {what} ({added} added, {removed} removed)", next.len());
                openhydra_network::fence::set_credential_peer_ids(next.iter().map(String::as_str));
                last = next;
            }
        }
    });
}

/// The cards file the desktop app's gateway reads: `~/.openhydra/cards.json` (the home folder from
/// `HOME`, or `USERPROFILE` on Windows, as the app finds it).
/// The list of cards made here, as the desktop app keeps it (`~/.openhydra/made-cards.json`).
fn default_made_cards_file() -> std::path::PathBuf {
    default_cards_file().with_file_name("made-cards.json")
}

fn default_cards_file() -> std::path::PathBuf {
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).unwrap_or_else(|| ".".into());
    std::path::PathBuf::from(home).join(".openhydra").join("cards.json")
}

/// The start-up line for `--no-openhydra-relays`, saying what is true (live run 10 Dec, defect 6): a
/// bootstrap of your own (not OpenHydra's) is still used as a relay, so through it this node can be
/// reached from outside; with none, only directly (or from the same network).
fn no_openhydra_relays_line(bootstraps: &[String]) -> String {
    let own = bootstraps
        .iter()
        .filter(|a| openhydra_network::fence::peer_id_in(a).is_some() && !openhydra_network::node::is_openhydra_bootstrap(a))
        .count();
    let start = "openhydra-agent: not using OpenHydra's relays (--no-openhydra-relays): reachable from outside";
    match own {
        0 => format!("{start} only directly, or from the same network"),
        n => format!(
            "{start} directly, or through a relay of your own ({n} bootstrap{} you gave, when {} a relay)",
            if n == 1 { "" } else { "s" },
            if n == 1 { "it runs" } else { "they run" }
        ),
    }
}

impl NodeArgs {
    /// Whether this node is on OpenHydra's public network and not fenced (no peer allowlist, no
    /// private network key): the only node that fetches or starts from the signed bootstrap list.
    /// Review 7 Dec (A2): `kept` is the list kept from an earlier run (verified, not fetched); its
    /// bootstraps count as OpenHydra's here, so a node given only one that the list added since this
    /// release is on the public network (it then starts from that list: `set_signed`).
    fn public_and_unfenced(&self, kept: Option<&openhydra_network::bootstrap_list::BootstrapList>) -> bool {
        let fenced = self.allow_peers_file.is_some() || self.allow_swarm_peers || self.private_network_key_file.is_some();
        let public = match openhydra_network::relay::PublicRelays::parse(&self.public_relays).unwrap_or_default() {
            openhydra_network::relay::PublicRelays::Off => false,
            openhydra_network::relay::PublicRelays::On => true,
            openhydra_network::relay::PublicRelays::Auto => {
                let mut production = openhydra_network::relay::bootstrap_relay_peer_ids();
                production.extend(kept.map(|l| l.peer_ids()).unwrap_or_default());
                self.bootstrap.is_empty()
                    || self.bootstrap.iter().any(|a| openhydra_network::fence::peer_id_in(a).is_some_and(|p| production.contains(&p)))
            }
        };
        !fenced && public
    }

    /// Where to fetch the signed bootstrap list from, or `None` (`off`, or not the public network:
    /// a private deployment never fetches anything from OpenHydra). `kept`: as
    /// [`Self::public_and_unfenced`].
    fn bootstrap_list_url(&self, kept: Option<&openhydra_network::bootstrap_list::BootstrapList>) -> Option<String> {
        match self.bootstrap_list_url.as_deref() {
            Some("off") => None,
            _ if !self.public_and_unfenced(kept) => None,
            Some(url) => Some(url.to_string()),
            None => Some(openhydra_agent::bootstrap_list::DEFAULT_URL.to_string()),
        }
    }

    /// Phase 3 (7 Dec 2026): OpenHydra's bootstraps from the signed list kept at `cache` (checked
    /// against `pinned`), on the public network only; process-wide, before any node starts. Review 7
    /// Dec (A3): a private or fenced node never starts from or fetches it, but keeps away from the
    /// bootstraps it names (the kept list, else the one built into this release). Returns the list's
    /// URL when it is used.
    fn apply_bootstrap_list(&self, cache: std::path::PathBuf, pinned: &str) -> Option<String> {
        let kept = openhydra_agent::bootstrap_list::load_cached(&cache, pinned);
        if let Some(url) = self.bootstrap_list_url(kept.as_ref()) {
            if !openhydra_agent::registry_client::registry_url_allowed(&url) {
                eprintln!("openhydra-agent: --bootstrap-list-url {url}: HTTPS, or http:// to localhost");
                std::process::exit(2);
            }
            openhydra_agent::bootstrap_list::start_from(&url, pinned, cache, kept);
            return Some(url);
        }
        if !self.public_and_unfenced(kept.as_ref()) {
            openhydra_agent::bootstrap_list::keep_away_from_known(kept, pinned);
        }
        None
    }

    /// Build a [`NodeConfig`], overriding defaults only where a flag was given. `starts_node`: the
    /// command goes on to start a node; only then is OpenHydra's signed bootstrap list used (and
    /// fetched): a command that starts none makes no network request (live run 10 Dec, defect 4).
    /// The hole-punch switches the `--punch-…` flags (and `OPENHYDRA_PUNCH_LEGACY`) set.
    fn punch_config(&self) -> openhydra_network::punch::PunchConfig {
        let on = |v: &str| v != "off";
        let env_legacy = std::env::var("OPENHYDRA_PUNCH_LEGACY").is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"));
        openhydra_network::punch::PunchConfig {
            legacy: self.punch_legacy || env_legacy,
            address_book: on(&self.punch_address_book),
            fresh_quic: on(&self.punch_fresh_quic),
            retry: on(&self.punch_retry),
            tcp_repair: on(&self.punch_tcp_repair),
            router_probe: on(&self.punch_router_probe),
            ipv6: on(&self.punch_ipv6),
            hold_relay_dial: on(&self.punch_hold_relay_dial),
            retry_circuit: on(&self.punch_retry_circuit),
        }
    }

    fn into_config(self, starts_node: bool) -> NodeConfig {
        // The hole-punch switches: process-wide (see `punch::set_config`), before any node starts.
        openhydra_network::punch::set_config(self.punch_config());
        // Work item F's IPv6 rule (decision 12, amended 20 Dec): process-wide too.
        openhydra_network::ipv6_announce::set_temporary_only(self.ipv6_temporary_only);
        if self.no_mdns {
            // A process-wide setting (see `disable_mdns`), applied before any node starts.
            openhydra_network::node::disable_mdns();
        }
        if self.no_openhydra_relays {
            // Process-wide too (see `disable_openhydra_relays`), before any node starts.
            openhydra_network::relay::disable_openhydra_relays();
            eprintln!("{}", no_openhydra_relays_line(&self.bootstrap));
        }
        if let Some(name) = &self.network_id {
            // Process-wide too (see `set_network_name`).
            if let Err(e) = openhydra_network::relay::set_network_name(name) {
                eprintln!("openhydra-agent: --network-id: {e}");
                std::process::exit(2);
            }
        }
        if self.private_network_quic && self.allow_peers_file.is_none() && !self.allow_swarm_peers {
            eprintln!("openhydra-agent: --private-network-quic needs a peer allowlist: --allow-peers-file or --allow-swarm-peers");
            std::process::exit(2);
        }
        if let Some(path) = &self.block_peers_file {
            match std::fs::read_to_string(path) {
                Ok(text) => {
                    let peers = openhydra_network::fence::parse_allowlist(&text).unwrap_or_else(|e| {
                        eprintln!("openhydra-agent: --block-peers-file {}: {e}", path.display());
                        std::process::exit(2);
                    });
                    if !peers.is_empty() {
                        eprintln!("openhydra-agent: {} blocked peer(s) from {}", peers.len(), path.display());
                    }
                    openhydra_network::fence::set_blocked_peers(peers);
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    eprintln!("openhydra-agent: --block-peers-file {}: {e}", path.display());
                    std::process::exit(2);
                }
            }
        }
        if self.allow_peers_file.is_some() || self.allow_swarm_peers {
            // Process-wide, before any node starts. The configured bootstraps are always allowed (a
            // node that can't reach them can't join anything). The peers the credentials name are
            // added once the provider or gateway starts (`keep_credential_peers`).
            let mut peers = std::collections::HashSet::new();
            if let Some(path) = &self.allow_peers_file {
                let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
                    eprintln!("openhydra-agent: --allow-peers-file {}: {e}", path.display());
                    std::process::exit(2);
                });
                peers = openhydra_network::fence::parse_allowlist(&text).unwrap_or_else(|e| {
                    eprintln!("openhydra-agent: --allow-peers-file {}: {e}", path.display());
                    std::process::exit(2);
                });
            }
            peers.extend(self.bootstrap.iter().filter_map(|a| openhydra_network::fence::peer_id_in(a)));
            let from = match (&self.allow_peers_file, self.allow_swarm_peers) {
                (Some(p), true) => format!("{} and this node's swarm credentials", p.display()),
                (Some(p), false) => p.display().to_string(),
                (None, _) => "the bootstraps and this node's swarm credentials".to_string(),
            };
            eprintln!("openhydra-agent: peer allowlist: {} peer(s) may connect (from {from})", peers.len());
            if let Err(e) = openhydra_network::fence::set_allowed_peers(peers) {
                eprintln!("openhydra-agent: {e}");
                std::process::exit(2);
            }
            ALLOW_SWARM_PEERS.store(self.allow_swarm_peers, std::sync::atomic::Ordering::SeqCst);
        }
        if let Some(path) = &self.private_network_key_file {
            // Process-wide, before any node starts. Only the fingerprint is ever printed.
            let fail = |e: String| -> ! {
                eprintln!("openhydra-agent: --private-network-key-file {}: {e}", path.display());
                std::process::exit(2);
            };
            let text = std::fs::read_to_string(path).unwrap_or_else(|e| fail(e.to_string()));
            let key = openhydra_network::transport::parse_private_network_key(&text).unwrap_or_else(|e| fail(e));
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if std::fs::metadata(path).is_ok_and(|m| m.permissions().mode() & 0o077 != 0) {
                    eprintln!(
                        "openhydra-agent: warning: {} can be read by other users; anyone with it can join the network (chmod 600 it)",
                        path.display()
                    );
                }
            }
            if let Err(e) = openhydra_network::transport::set_private_network_key(key) {
                fail(e);
            }
            // The allowlist was set above, so this can check it is there.
            if self.private_network_quic {
                if let Err(e) = openhydra_network::transport::allow_quic_on_private_network() {
                    eprintln!("openhydra-agent: --private-network-quic: {e}");
                    std::process::exit(2);
                }
            }
            let quic = if self.private_network_quic { "QUIC for allowlisted peers" } else { "no QUIC" };
            eprintln!(
                "openhydra-agent: private network {} (TCP and relay circuits keyed; {quic}; no OpenHydra public bootstraps or relays)",
                openhydra_network::transport::private_network_fingerprint(&key)
            );
        }
        // Phase 3 (7 Dec 2026): OpenHydra's bootstraps from the signed list, on the public network
        // only. Process-wide, before any node starts; never for a command that starts none.
        if starts_node {
            self.apply_bootstrap_list(openhydra_agent::bootstrap_list::cache_path(), openhydra_agent::tokenizer_index::PINNED_INDEX_KEY);
        }
        let mut config = NodeConfig {
            enable_peer_relay: self.peer_relay,
            public_relays: openhydra_network::relay::PublicRelays::parse(&self.public_relays).unwrap_or_default(),
            reserve_relays: openhydra_network::relay::ReservePolicy::parse(&self.reserve_relays).unwrap_or_default(),
            consumer_connection: openhydra_network::on_demand::ConsumerConnection::parse(&self.consumer_connection).unwrap_or_default(),
            enable_connection_reversal: self.connection_reversal,
            bootstrap_peers: self.bootstrap,
            pcp_gateway: self.pcp_gateway,
            ..NodeConfig::default()
        };
        if let Some(identity) = self.identity {
            config.identity_path = identity;
        }
        if !self.listen.is_empty() {
            config.listen_addrs = self.listen;
        }
        config
    }
}

#[derive(Subcommand)]
enum Role {
    /// Advertise a local engine's models and serve inbound inference requests.
    Provide(ProvideArgs),
    /// Run the consumer HTTP/SSE gateway (the front door for OpenAI-compatible clients).
    Serve(ServeArgs),
    /// Print the libp2p PeerId for the `--identity` key (creating it if absent) and exit —
    /// no swarm. Used to wire `serve --self-provider <id>` when one machine both provides and
    /// consumes (#7 self-serve credit skip).
    PeerId,
    /// Re-announce a running provider's models now, instead of at its next re-announce (up to 2
    /// minutes away; at most once every 15 s). For a provider you started yourself with
    /// `--status-bind` and OPENHYDRA_STATUS_TOKEN set to a secret of your choosing, e.g.
    /// `OPENHYDRA_STATUS_TOKEN=<secret> openhydra-agent --status-bind 127.0.0.1:9464 provide …`;
    /// run this with the same OPENHYDRA_STATUS_TOKEN, and `--status-url` set to that address if it
    /// isn't 127.0.0.1:9464. The desktop app's agents use a random token of each run, kept (this
    /// user's only) just so its next start can stop what a crash left: use its Announce now button
    /// instead. No swarm.
    Announce(ControlArgs),
    /// Read a running gateway's model list from a bootstrap now, instead of at its next pull (up to
    /// 5 minutes away while it is idle). For a gateway you started yourself with `--status-bind`
    /// and OPENHYDRA_STATUS_TOKEN set, as for `announce`; run this with the same token, and
    /// `--status-url` set to that address if it isn't 127.0.0.1:9465. In the desktop app, use the
    /// Refresh button on the Models view. No swarm.
    Refresh(ControlArgs),
    /// Pause a running provider's sharing: new requests are told it is closed (no penalty to
    /// it), its models are withdrawn, and the answers it is giving finish. It stays paused until
    /// `resume`. For a provider you started yourself with `--status-bind` and
    /// OPENHYDRA_STATUS_TOKEN set, as for `announce`. In the desktop app, use Pause. No swarm.
    Pause(PauseArgs),
    /// End a pause made with `pause`: the engine is warmed, then the models are announced again.
    /// A rule or the timetable that holds sharing still holds it. No swarm.
    Resume(ControlArgs),
    /// Check or read a sharing schedule (`schedule.json`: a week of hours in a named time zone,
    /// and the rules that cap it). `validate` says what is wrong with a file before a provider is
    /// started on it (`provide --schedule-file`); `show` says what it means right now. No swarm.
    Schedule(ScheduleArgs),
    /// Launch a coding tool (Claude Code, OpenCode, …) wired to the local OpenHydra gateway:
    /// sets its endpoint env, defaults the model to `openhydra/auto`, then execs it. No swarm.
    /// See `openhydra launch --list`.
    Launch(launch::LaunchArgs),
    /// Persistently wire a coding tool to the local gateway by writing an OpenHydra block into its
    /// own config file (Claude Code, OpenCode, Continue, Hermes, Pi) — the CLI twin of the desktop
    /// "Connect" button. Backs up any existing config first. No swarm. See `openhydra connect --list`.
    Connect(connect_cli::ConnectArgs),
    /// Un-wire a coding tool: restore the pristine pre-OpenHydra config from its backup (or delete a
    /// file we created). The inverse of `connect`, and the CLI twin of the desktop "Disconnect" button.
    Disconnect(connect_cli::DisconnectArgs),
    /// Export a signed `.openhydra` card — a secret-free "magnet for a model" others import to dial
    /// you directly, no live discovery. Only for a globally-shared model. No swarm. See `card export`.
    Card(CardArgs),
    /// Manage swarm membership (M3/M4): create a swarm, enroll members, accept a credential. The
    /// scriptable twin of the desktop Swarms panel — enrollment is offline copy/paste. See `swarm`.
    Swarm(SwarmArgs),
    /// Build a reference set for the log-prob identity check (for gateway operators): tokenize texts,
    /// score them on the reference, honest and substitute engine configurations, then assemble a
    /// reference with a calibrated cut-off for `serve --logprob-reference`. No swarm.
    Refbuild(refbuild::RefbuildArgs),
    /// Look at the public network from outside, for monitoring (for network operators): joins it,
    /// checks every OpenHydra bootstrap answers and grants a relay reservation, which seed models
    /// are online, and optionally sends one short request to a seed. Prints JSON; exits 1 when
    /// something needs a person, so a timer can alert on it.
    Probe(ProbeArgs),
    /// Run a reference registry (for network operators): holds reference texts built with
    /// `refbuild` and hands gateways signed round packs, issuing every text once network-wide.
    /// See `registry init`. No swarm.
    Registry(registry_cli::RegistryArgs),
    /// Write a new private-network key file for a private deployment (every node then runs with
    /// `--private-network-key-file <file>`). Never overwrites a file. On macOS and Linux it is readable
    /// by you only; on Windows it takes its folder's permissions, so keep it in a folder only you can
    /// read. No swarm.
    NetworkKey(NetworkKeyArgs),
    /// Check that bootstrap addresses answer (the desktop's Settings › Network › "Check they
    /// answer"): dials each at once from a throwaway identity and waits for the identify handshake,
    /// nothing else (no announcement, no request, no reservation, no listening). Uses
    /// `--private-network-key-file` if given. Prints a JSON array, one object per address in the order
    /// given: `{address, status: answered|no_answer|unparsable, ms, detail}`. No swarm of its own.
    CheckBootstraps(CheckBootstrapsArgs),
}

/// `check-bootstraps` — see [`Role::CheckBootstraps`].
#[derive(Args)]
struct CheckBootstrapsArgs {
    /// Seconds each address is given (all are dialled at once), 1–10.
    #[arg(long = "within-secs", default_value_t = 5, value_parser = clap::value_parser!(u64).range(1..=10))]
    within_secs: u64,
    /// The addresses, each `/…/p2p/<peer id>` (at most 40; the rest are left out).
    #[arg(value_name = "ADDR")]
    addrs: Vec<String>,
}

/// `check-bootstraps`: the check, with the private network key from `key_file` if given.
fn check_bootstraps(args: CheckBootstrapsArgs, key_file: Option<&std::path::Path>) -> Result<(), String> {
    if let Some(path) = key_file {
        let text = std::fs::read_to_string(path).map_err(|e| format!("--private-network-key-file {}: {e}", path.display()))?;
        let key = openhydra_network::transport::parse_private_network_key(&text)?;
        openhydra_network::transport::set_private_network_key(key)?;
    }
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| e.to_string())?;
    let within = std::time::Duration::from_secs(args.within_secs);
    let report = rt.block_on(openhydra_network::bootstrap_check::check_bootstraps(&args.addrs, within));
    println!("{}", serde_json::to_string(&report).map_err(|e| e.to_string())?);
    Ok(())
}

/// `network-key` — see [`Role::NetworkKey`].
#[derive(Args)]
struct NetworkKeyArgs {
    /// Where to write the key file.
    #[arg(long)]
    out: std::path::PathBuf,
}

/// Write a new private-network key to `out`, created readable by its owner only, failing if the
/// file exists. Returns the key's fingerprint.
fn write_network_key(out: &std::path::Path) -> Result<String, String> {
    use std::io::Write;
    let text = openhydra_network::transport::new_private_network_key_file();
    let key = openhydra_network::transport::parse_private_network_key(&text)?;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(out).map_err(|e| format!("{}: {e}", out.display()))?;
    file.write_all(text.as_bytes()).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(openhydra_network::transport::private_network_fingerprint(&key))
}

/// `probe` — see [`Role::Probe`].
#[derive(Args)]
struct ProbeArgs {
    /// Seconds to let the node connect and reserve before judging (it stops early once every
    /// bootstrap is connected and reserved).
    #[arg(long = "settle-secs", default_value_t = 40)]
    settle_secs: u64,
    /// Seconds to listen before counting peers, models and providers (they announce every two
    /// minutes; ~150 for a full count). 0: count as soon as the bootstraps are checked.
    #[arg(long = "observe-secs", default_value_t = 0)]
    observe_secs: u64,
    /// How many seed models must have a seed provider online; fewer is a problem. Leave at 0 while
    /// no seed is meant to run.
    #[arg(long = "expect-seeds", default_value_t = 0)]
    expect_seeds: usize,
    /// Don't send the short test request to a seed model.
    #[arg(long = "no-test-request")]
    no_test_request: bool,
    /// Also count models and providers through the bootstrap registry (about 170 lookups: for a
    /// daily count, not every alert run).
    #[arg(long = "count-models")]
    count_models: bool,
    /// Where the signed seed list is fetched from.
    #[arg(long = "seed-list-url", default_value = openhydra_agent::seed_list::DEFAULT_SEED_URL)]
    seed_list_url: String,
}

/// `swarm <action>` — the membership CLI (M3/M4). State lives under `--swarms-dir`.
#[derive(Args)]
struct SwarmArgs {
    #[command(subcommand)]
    action: SwarmAction,
}

#[derive(Subcommand)]
enum SwarmAction {
    /// Create a swarm (generate the group keypair, persist an owner record). Prints its JSON view.
    Create(SwarmCreateArgs),
    /// Build a signed enrollment request from THIS node's `--identity`, to send to a swarm owner.
    /// Prints the `openhydra:enroll:...` magnet.
    Request(SwarmRequestArgs),
    /// Build one request code for several keys of this device (`openhydra:enroll-bundle:...`): its
    /// consume (use), provide (serve) and control keys, each signing its own request, as the app's
    /// "request to join" makes. Prints the code on stdout and the device code to read out on stderr.
    /// The owner approves it with `swarm approve --request`.
    RequestBundle(SwarmRequestBundleArgs),
    /// (Owner) Approve an enrollment request into a signed credential. Prints the `openhydra:cred:...`
    /// magnet to send back to the member (for a bundled request code, one
    /// `openhydra:credential-bundle:...` code). A key that was removed (revoked) from the group can
    /// never be approved again, and neither can any key of a device one of whose keys was removed.
    Approve(SwarmApproveArgs),
    /// (Member) Accept a credential the owner returned (verifies + binds to `--identity`). Prints the
    /// stored JSON view.
    Accept(SwarmAcceptArgs),
    /// List this node's swarms as redacted JSON views (no secrets).
    List(SwarmDirArg),
    /// (Owner) Revoke a member by its public key.
    Revoke(SwarmRevokeArgs),
    /// (Member) Leave a swarm: delete this node's credential for it, so it no longer presents one.
    /// Refused for a swarm you own (see `forget`). The owner can revoke the credential as well.
    Leave(SwarmLeaveArgs),
    /// Leave or forget a swarm: delete this node's record of it. A member's credential is dropped;
    /// an owner's group key is destroyed (needs `--yes`).
    Forget(SwarmForgetArgs),
    /// (Control member, M5) Send a signed `REMOTE_SCOPE_SET` to a rig: flip one of its models'
    /// share scope (Private/Global/Device) from this device. Needs a stored control credential.
    RemoteScope(SwarmRemoteScopeArgs),
    /// (Owner) Make an online invite (`openhydra:invite:`) to share with someone joining: they join
    /// with `swarm join`, and their running node sends the request to this node.
    Invite(SwarmInviteArgs),
    /// (Member) Join with an invite: the request is saved here and sent by this node's running agent
    /// (`serve` or `provide` with the same `--swarms-dir`) until the owner answers.
    Join(SwarmJoinArgs),
    /// (Owner) The requests that came in online and wait for your approval (JSON).
    Pending(SwarmPendingArgs),
    /// (Owner) Approve a request that came in online; the member's node collects the credential.
    ApprovePending(SwarmDecideArgs),
    /// (Owner) Turn a request that came in online down.
    Deny(SwarmDenyArgs),
    /// (Owner, credentials v2) Change the swarm's key set: add, retire or revoke an issuing key, or
    /// accept only credentials v2 (`--min-schema 3`). Members and providers get it with the swarm's
    /// blobs.
    Keyset(SwarmKeysetArgs),
    /// (Owner) Rotate the swarm's root key: a new root takes over (members renew on their own); the
    /// old one is retired. For a root key that may have leaked.
    RotateRoot(SwarmRotateRootArgs),
    /// (Owner) Change the swarm's locator key: where its nodes say they are is sealed under a new
    /// one. Members get it with the swarm's blobs; old invites no longer locate the owner (their
    /// addresses still work). Revocations don't need this: a revoked member knew the addresses.
    RotateLocator(SwarmRotateRootArgs),
    /// (Owner) The swarm's catalogue: the model names it routes (fix plan D). `--add NAME`, with an
    /// optional canonical id (`NAME=CANONICAL`) and weights digest (`...@sha256:HEX`); `--remove NAME`;
    /// `--ignore NAME` (a name members proposed). With none, prints the catalogue and what members
    /// propose.
    Catalogue(SwarmCatalogueArgs),
    /// (Owner) Move the swarm's secret on now (fix plan I): members renew for the new one, on their
    /// own; one who leaked the old secret learns nothing from the swarm's blobs from then on.
    RotateSecret(SwarmRotateRootArgs),
    /// (Owner) Back the swarm up to `--out`, sealed with a passphrase (fix plan I) read from the
    /// environment variable `--passphrase-env` names (never the command line). A lost passphrase
    /// can't be recovered. Invite codes aren't kept.
    Backup(SwarmBackupArgs),
    /// Restore a swarm this machine is to own from a backup (`--file`). `--lost-machine`: the machine
    /// it came from is gone; its keys are revoked and the root rotated once the restore has caught
    /// up (the running node does that online; it signs nothing before).
    Restore(SwarmRestoreArgs),
}

#[derive(Args)]
struct SwarmBackupArgs {
    #[arg(long)]
    swarm: String,
    #[arg(long)]
    out: PathBuf,
    #[arg(long = "passphrase-env", default_value = "OPENHYDRA_BACKUP_PASSPHRASE")]
    passphrase_env: String,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmRestoreArgs {
    #[arg(long)]
    file: PathBuf,
    #[arg(long = "lost-machine")]
    lost_machine: bool,
    #[arg(long = "passphrase-env", default_value = "OPENHYDRA_BACKUP_PASSPHRASE")]
    passphrase_env: String,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmCatalogueArgs {
    #[arg(long)]
    swarm: String,
    #[arg(long = "add")]
    add: Vec<String>,
    #[arg(long = "remove")]
    remove: Vec<String>,
    #[arg(long = "ignore")]
    ignore: Vec<String>,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmRotateRootArgs {
    #[arg(long)]
    swarm: String,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmInviteArgs {
    #[arg(long)]
    swarm: String,
    /// This node's peer id (default: the `--identity` key's), and the addresses members dial it at
    /// (repeatable; include a relay circuit address when it is behind NAT).
    #[arg(long)]
    owner_peer: Option<String>,
    #[arg(long = "addr")]
    addrs: Vec<String>,
    /// How long the invite is good for (hours).
    #[arg(long, default_value_t = 168)]
    ttl_hours: u64,
    /// Approve a request carrying this invite's code without asking.
    #[arg(long)]
    auto_approve: bool,
    /// How many joins an `--auto-approve` invite lets in (default 1; 0: no limit).
    #[arg(long, default_value_t = 1)]
    max_uses: u32,
    /// What an approval grants at most: member (consume + provide), consume, provide.
    #[arg(long, default_value = "member")]
    grant: String,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmJoinArgs {
    /// The `openhydra:invite:` string.
    #[arg(long)]
    invite: String,
    /// A label for this device (the owner sees it).
    #[arg(long, default_value = "")]
    label: String,
    /// The provider's identity, when it isn't `--identity` (the desktop's two keys): it is enrolled
    /// to serve the swarm.
    #[arg(long)]
    provider_identity: Option<std::path::PathBuf>,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmPendingArgs {
    #[arg(long)]
    swarm: String,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmDecideArgs {
    #[arg(long)]
    swarm: String,
    /// The requester's member public key (from `swarm pending`).
    #[arg(long)]
    member: String,
    /// What to grant (default: what they asked for): member, consume, provide.
    #[arg(long)]
    grant: Option<String>,
    #[arg(long, default_value_t = 90 * 24 * 3600)]
    ttl_secs: u64,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmDenyArgs {
    #[arg(long)]
    swarm: String,
    /// The requester's member public key (from `swarm pending`).
    #[arg(long)]
    member: String,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmKeysetArgs {
    #[arg(long)]
    swarm: String,
    /// Add an issuing key valid this many days (new credentials are signed with it).
    #[arg(long)]
    add_issuer_days: Option<u64>,
    /// Accept only credentials of this schema or newer (3: credentials v2 only; 1: all).
    #[arg(long)]
    min_schema: Option<u32>,
    /// Retire an issuing key now (its public key): it signs nothing more; what it signed stays valid
    /// until it expires.
    #[arg(long)]
    retire_issuer: Option<String>,
    /// Revoke an issuing key now (its public key, for a key that leaked): everything it signed is
    /// refused from the next key set on.
    #[arg(long)]
    revoke_issuer: Option<String>,
    #[command(flatten)]
    dir: SwarmDirArg,
}

/// `member` (consume + provide, the default grant), `consume` (or the older `serve`), `provide`.
fn grant_caps(grant: &str) -> Result<u32, String> {
    use openhydra_network::membership::{CAP_PROVIDE, CAP_SERVE};
    match grant.trim().to_lowercase().as_str() {
        "member" | "" => Ok(CAP_SERVE | CAP_PROVIDE),
        "consume" | "serve" => Ok(CAP_SERVE),
        "provide" => Ok(CAP_PROVIDE),
        other => Err(format!("invalid grant '{other}' (expected member|consume|provide)")),
    }
}

/// The swarms directory, shared by every action. Defaults to `~/.openhydra/swarms`.
#[derive(Args)]
struct SwarmDirArg {
    #[arg(long = "swarms-dir")]
    swarms_dir: Option<std::path::PathBuf>,
}

#[derive(Args)]
struct SwarmCreateArgs {
    /// Human label (e.g. "Home rig").
    #[arg(long)]
    label: String,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmRequestArgs {
    /// A label for this device (the owner sees it).
    #[arg(long)]
    label: String,
    /// Optional group-public-key hint of which swarm to join.
    #[arg(long)]
    swarm: Option<String>,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmRequestBundleArgs {
    /// A label for this device (shown to the owner).
    #[arg(long)]
    label: String,
    /// The group's key, when you have it (the owner's "Group key"): the keys are then bound
    /// together and the owner sees one device. Without it, one line per key.
    #[arg(long)]
    swarm: Option<String>,
    /// The key that uses the group's models (role `consume`).
    #[arg(long = "consume-key")]
    consume_key: Option<std::path::PathBuf>,
    /// The key that serves this device's models to the group (role `provide`).
    #[arg(long = "provide-key")]
    provide_key: Option<std::path::PathBuf>,
    /// The key that controls the owner's rigs (role `control`).
    #[arg(long = "control-key")]
    control_key: Option<std::path::PathBuf>,
}

/// `swarm request-bundle`: the code and its device code.
fn request_bundle_from(a: &SwarmRequestBundleArgs, now_ms: u64) -> Result<(String, String), String> {
    let keys: Vec<(&str, &std::path::Path)> = [("consume", &a.consume_key), ("provide", &a.provide_key), ("control", &a.control_key)]
        .into_iter()
        .filter_map(|(role, p)| p.as_deref().map(|p| (role, p)))
        .collect();
    if keys.is_empty() {
        return Err("name at least one key: --consume-key, --provide-key or --control-key".into());
    }
    openhydra_agent::swarms::request_bundle_at(&keys, a.swarm.as_deref().unwrap_or("").trim(), a.label.trim(), now_ms)
}

#[derive(Args)]
struct SwarmApproveArgs {
    /// The swarm (group public key) to approve into — must be one you own.
    #[arg(long)]
    swarm: String,
    /// The enrollment request the member sent: a bare code (`openhydra:enroll:...`, from `swarm
    /// request`, or JSON) or a bundled request code (`openhydra:enroll-bundle:...`, from `swarm
    /// request-bundle` or the app's "Request to join").
    #[arg(long)]
    request: String,
    /// A label for this member.
    #[arg(long, default_value = "")]
    label: String,
    /// Credential validity in seconds (default 90 days).
    #[arg(long, default_value_t = 90 * 24 * 3600)]
    ttl_secs: u64,
    /// What this credential grants: `member` (default, decision D1 of 11 Nov) → use the swarm's
    /// models and serve one's own to it; `consume` (or `serve`) → use only; `provide` → serve only
    /// (a provider key's credential); `control` → a **remote-control**-only
    /// credential (`CAP_CONTROL`) that can send `swarm remote-scope` commands to flip this owner's rig
    /// models' scope. A control credential is minted against the member's *control* key and carries no
    /// serve access. For a bare code, granting "both" is two approvals — run this once per request (the
    /// member sends a consume request from their consumer key and a control request from their control
    /// key). For a bundled request code (also `both`: use and control, and `all`), each key gets at
    /// most what its role allows: a `consume` key use only, a `provide` key serving only, a `control`
    /// key control only; so `member` gives a device its consume key's use and its provide key's
    /// serving, and a bundle with only a `consume` key gets use only.
    #[arg(long, default_value = "member")]
    grant: String,
    /// For a bundled request code (`openhydra:enroll-bundle:`): the device code the member read out
    /// to you. Approving is refused when it doesn't match. Without it, the code is shown and, at a
    /// terminal, you are asked to confirm.
    #[arg(long)]
    expect_code: Option<String>,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmRemoteScopeArgs {
    /// The swarm (group public key) whose stored control credential to present. This node must hold a
    /// control credential for it (from `swarm accept` of a `--grant control` credential), and the
    /// global `--identity` must be the **control key** that credential is bound to.
    #[arg(long)]
    swarm: String,
    /// The target rig's libp2p peer id (the provider to command).
    #[arg(long)]
    provider: String,
    /// The model (engine handle) to re-scope on the rig.
    #[arg(long)]
    model: String,
    /// The new scope: `global` | `private` | `device`.
    #[arg(long)]
    scope: String,
    /// Round-trip timeout in seconds.
    #[arg(long, default_value_t = 30)]
    timeout_secs: u64,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmAcceptArgs {
    /// The credential (magnet or JSON) the owner returned.
    #[arg(long)]
    credential: String,
    /// Optional local label override (defaults to the swarm's label on the credential).
    #[arg(long, default_value = "")]
    label: String,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmForgetArgs {
    /// The swarm (group public key) to forget.
    #[arg(long)]
    swarm: String,
    /// Confirm forgetting a swarm you OWN: its group key is deleted, so no credential can be issued
    /// or checked for it again and every member's access ends.
    #[arg(long)]
    yes: bool,
    /// The share-policy file, to name the models still bound to a swarm you own once it is gone
    /// (they stay bound, and so are served to nobody, until you change their swarms).
    #[arg(long = "share-policy-file")]
    share_policy_file: Option<PathBuf>,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmLeaveArgs {
    /// The swarm (group public key) to leave.
    #[arg(long)]
    swarm: String,
    #[command(flatten)]
    dir: SwarmDirArg,
}

#[derive(Args)]
struct SwarmRevokeArgs {
    /// The swarm (group public key) you own.
    #[arg(long)]
    swarm: String,
    /// The member's public key to revoke.
    #[arg(long)]
    member: String,
    #[command(flatten)]
    dir: SwarmDirArg,
}

/// `card <action>` — the `.openhydra` card CLI (M2).
#[derive(Args)]
struct CardArgs {
    #[command(subcommand)]
    action: CardAction,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)] // a CLI command parsed once per run; boxing `Export` buys nothing here
enum CardAction {
    /// Sign and print a card as JSON `{ "card": {...}, "magnet": "openhydra:card:..." }` for MODEL.
    Export(CardExportArgs),
    /// Verify a card (from `--magnet`, `--file`, or stdin) and print its model + provider peer id,
    /// or the reason it's invalid/expired. Exit non-zero on failure.
    Verify(CardVerifyArgs),
    /// Verify a card (from `--magnet`, `--file`, or stdin) and add it to the cards file that
    /// `serve --cards-file` reads. A card for the same provider and model replaces the old one.
    Import(CardImportArgs),
    /// Choose what the gateway does for MODEL (a public card's model) when the card's provider is
    /// offline, busy or refuses: `ask` (fail, saying how many other providers serve the same
    /// version), `same-version` (use one of them, and say so in the reply; the default) or `never`.
    /// A request's `x-openhydra-fallback` header wins. A private card's model never falls back.
    Fallback(CardFallbackArgs),
    /// Print the link of a card made here that works as a key (`card export --holder`), with its
    /// key, made again from this computer's card-links key. Anyone who has the link can use the
    /// model: send it only to people you trust. Refused for a cancelled or expired card.
    Link(CardLinkArgs),
    /// Cancel a card made here that works as a key: from then on its link opens nothing. This
    /// can't be undone; other cards for the same model keep working.
    Cancel(CardCancelArgs),
    /// Print the signed preview summary of a card made with this identity: the part of its web link
    /// before the `#` (`https://openhydra.co/c/<summary>#<card>`), from which the website draws the
    /// link's preview. It carries no secret. Refused for a card another key made.
    Summary(CardSummaryArgs),
}

#[derive(Args)]
struct CardSummaryArgs {
    /// A `.openhydra` file.
    #[arg(long, conflicts_with = "magnet")]
    file: Option<std::path::PathBuf>,
    /// A link `openhydra:card:...`.
    #[arg(long)]
    magnet: Option<String>,
    /// The maker the preview names (a Hugging Face organisation). Default: the organisation of the
    /// card's source link, else the model family's, else none.
    #[arg(long)]
    maker: Option<String>,
}

#[derive(Args)]
struct CardLinkArgs {
    /// The card's id: its holder key, or at least its first 8 characters (My cards shows them).
    #[arg(long)]
    id: String,
    /// The list of cards made here (default `~/.openhydra/made-cards.json`).
    #[arg(long = "made-cards-file")]
    made_cards_file: Option<std::path::PathBuf>,
    /// This computer's card-links key (default: `card-links.key` beside the list).
    #[arg(long = "card-links-key")]
    card_links_key: Option<std::path::PathBuf>,
}

#[derive(Args)]
struct CardCancelArgs {
    /// The card's id: its holder key, or at least its first 8 characters.
    #[arg(long)]
    id: String,
    /// The list of cards made here (default `~/.openhydra/made-cards.json`).
    #[arg(long = "made-cards-file")]
    made_cards_file: Option<std::path::PathBuf>,
}

#[derive(Args)]
struct CardFallbackArgs {
    /// The model (as its card names it).
    #[arg(long)]
    model: String,
    /// `ask`, `same-version` or `never`.
    #[arg(long, required_unless_present = "clear", conflicts_with = "clear")]
    set: Option<String>,
    /// Remove the saved choice (back to the default).
    #[arg(long)]
    clear: bool,
    /// The cards file whose choices to change (default `~/.openhydra/cards.json`).
    #[arg(long = "cards-file")]
    cards_file: Option<std::path::PathBuf>,
}

#[derive(Args)]
struct CardImportArgs {
    /// A magnet string `openhydra:card:...`.
    #[arg(long, conflicts_with = "file")]
    magnet: Option<String>,
    /// A `.openhydra` JSON file.
    #[arg(long)]
    file: Option<std::path::PathBuf>,
    /// The cards file to add it to (default `~/.openhydra/cards.json`, the one the desktop app uses).
    #[arg(long = "cards-file")]
    cards_file: Option<std::path::PathBuf>,
}

#[derive(Args)]
struct CardVerifyArgs {
    /// A magnet string `openhydra:card:...`.
    #[arg(long, conflicts_with = "file")]
    magnet: Option<String>,
    /// A `.openhydra` JSON file.
    #[arg(long)]
    file: Option<std::path::PathBuf>,
}

#[derive(Args)]
struct CardExportArgs {
    /// The engine handle of the model to export (e.g. `qwen3:1.7b`). Must be detected locally.
    #[arg(long)]
    model: String,
    /// Share-policy file consulted for the global-share/consent export gate.
    #[arg(long = "share-policy-file")]
    share_policy_file: Option<std::path::PathBuf>,
    /// Card validity in seconds from now (default 30 days).
    #[arg(long, default_value_t = 30 * 24 * 3600)]
    ttl_secs: u64,
    /// Pricing posture the card declares (a self-claim).
    #[arg(long, value_enum, default_value_t = CardPricingArg::Reciprocal)]
    pricing: CardPricingArg,
    /// State a price on the card: USDC for a million input tokens (plain decimals, such as 0.10).
    /// With `--rate-out`; the card then says "paid". It is your own statement to whoever holds the
    /// card: nothing is charged from a card.
    #[arg(long = "rate-in", requires = "rate_out")]
    rate_in: Option<String>,
    /// USDC for a million output tokens, with `--rate-in`.
    #[arg(long = "rate-out", requires = "rate_in")]
    rate_out: Option<String>,
    /// Optional region hint (e.g. "in", "us").
    #[arg(long)]
    region: Option<String>,
    /// M4: export a PRIVATE card bound to this swarm (hex group public key). The model must be shared
    /// with reach Private and you must own the swarm (`--swarms-dir`). Omit for a public card.
    #[arg(long = "swarm")]
    swarm: Option<String>,
    /// M4: swarms directory (`~/.openhydra/swarms/`), to confirm you own the `--swarm` you're binding.
    #[arg(long = "swarms-dir")]
    swarms_dir: Option<std::path::PathBuf>,
    /// Make a card that works as a key: only people who hold it can use the model (its reach must
    /// be "holder"). The card is kept in the list of cards made here as active, and its link, with
    /// the key, is printed as `magnet`. Anyone who has the link can use the model.
    #[arg(long, conflicts_with = "swarm")]
    holder: bool,
    /// With `--holder`: the list of cards made here (default `~/.openhydra/made-cards.json`).
    #[arg(long = "made-cards-file", requires = "holder")]
    made_cards_file: Option<std::path::PathBuf>,
    /// With `--holder`: this computer's card-links key, created on first use (default:
    /// `card-links.key` beside the list).
    #[arg(long = "card-links-key", requires = "holder")]
    card_links_key: Option<std::path::PathBuf>,
    /// Put this source link on the card: `hf:<org>/<repo>@<revision>`,
    /// `ollama:<namespace>/<model>@<tag>` or `hf-ollama:<org>/<repo>@<tag>`. Default: the link
    /// typed for the model in the share policy, if any. Older apps can't open a card with a source.
    #[arg(long, conflicts_with = "no_source")]
    source: Option<String>,
    /// Put no source link on the card.
    #[arg(long = "no-source")]
    no_source: bool,
    /// The engine the sharing process serves the model with (as `provide --engine-kind`: `auto`,
    /// `ollama`, `llama-cpp`, `lm-studio`, …), so the source found on this computer is that engine's
    /// file's. Not given: a found source goes on only when every engine with a model of this name
    /// agrees on it.
    #[arg(long = "engine-kind")]
    engine_kind: Option<String>,
    /// Save the card as a `.openhydra` file here (the extension is added if missing) — the file the
    /// desktop app opens on a double-click, and `card import --file` reads. Prints the magnet link.
    /// Without it, prints the card and magnet as JSON.
    #[arg(long)]
    out: Option<std::path::PathBuf>,
    /// With `--out`: replace the file if it exists.
    #[arg(long, requires = "out")]
    force: bool,
    /// A model served by the built-in Mac engine (`provide --engine-kind mlx-swift`): its MLX model
    /// folder, as given to `provide --model-dir`. That engine runs inside the provider's process, where
    /// nothing else can detect it, so the card is built from the folder (name, canonical id and weight
    /// digest, without loading it). `--model` must then be the name it is served under.
    #[arg(long = "model-dir")]
    model_dir: Option<std::path::PathBuf>,
    /// With `--model-dir`: the name the provider serves it under, when `provide` was given one
    /// (`--model-name`). Default: the name `provide` would choose.
    #[arg(long = "model-name", requires = "model_dir")]
    model_name: Option<String>,
    /// With `--model-dir`: the status address of the provider running the built-in engine (its
    /// `--status-bind`; default 127.0.0.1:9464), asked which models it serves: the card's name must
    /// be one of them. OPENHYDRA_STATUS_TOKEN is sent when set.
    #[arg(long = "status-url", requires = "model_dir")]
    status_url: Option<String>,
}

#[derive(Copy, Clone, clap::ValueEnum)]
enum CardPricingArg {
    Reciprocal,
    Paid,
    AdSupported,
}
impl From<CardPricingArg> for openhydra_agent::PricingMode {
    fn from(p: CardPricingArg) -> Self {
        match p {
            CardPricingArg::Reciprocal => openhydra_agent::PricingMode::Reciprocal,
            CardPricingArg::Paid => openhydra_agent::PricingMode::Paid,
            CardPricingArg::AdSupported => openhydra_agent::PricingMode::AdSupported,
        }
    }
}

/// Which local engine an agent proxies to. Selects the adapter; the `--engine` URL
/// defaults to the kind's standard port when omitted.
#[derive(Copy, Clone, Debug, PartialEq, Eq, clap::ValueEnum)]
enum EngineKind {
    /// Auto-detect (the default): probe the standard ports, serve **every** engine found
    /// (the union of their models), and — with `--engine-autostart` — start one if none is
    /// up. Zero-config for the common case where you just run one engine.
    Auto,
    /// Ollama native API (`/api/*`) — rich metadata, full canonical ids.
    Ollama,
    /// vLLM (OpenAI-compatible `/v1/*`).
    Vllm,
    /// SGLang (OpenAI-compatible `/v1/*`, default port 30000).
    Sglang,
    /// LM Studio (OpenAI-compatible `/v1/*`).
    LmStudio,
    /// llama.cpp (`llama-server`) — OpenAI serve route + `/props` canonical-id detection.
    LlamaCpp,
    /// Exo MLX cluster — OpenAI serve route + `/state` detection (announces only
    /// placed-and-ready models, not Exo's whole downloadable catalog).
    Exo,
    /// ComfyUI (image generation) — announces Stable-Diffusion checkpoints as models;
    /// serves txt2img, returning the image as a data-URL in the completion. Steps = tokens.
    Comfyui,
    /// Any other OpenAI-compatible server (LocalAI, …).
    Openai,
    /// The built-in Mac engine: Apple's MLX running inside this process, serving one MLX model folder
    /// (`--model-dir`), one request at a time (builds with the built-in engine only: `--features
    /// mlx-swift` on Apple Silicon).
    MlxSwift,
}

impl EngineKind {
    /// The engine's conventional local base URL, used when `--engine` is omitted.
    fn default_url(self) -> &'static str {
        match self {
            // Auto never resolves a single URL (it scans standard ports and branches to
            // `provide_auto` before this is called); map it to Ollama's for exhaustiveness.
            EngineKind::Auto | EngineKind::Ollama => DEFAULT_OLLAMA_URL,
            EngineKind::Vllm | EngineKind::Openai => DEFAULT_VLLM_URL,
            EngineKind::Sglang => DEFAULT_SGLANG_URL,
            EngineKind::LmStudio => DEFAULT_LM_STUDIO_URL,
            EngineKind::LlamaCpp => DEFAULT_LLAMACPP_URL,
            EngineKind::Exo => DEFAULT_EXO_URL,
            EngineKind::Comfyui => DEFAULT_COMFYUI_URL,
            // In-process: there is no URL to reach.
            EngineKind::MlxSwift => "",
        }
    }
}

/// Acceptable-use policy limits (the AUP floor). Every limit defaults to off (permissive);
/// set any to opt in. Shared by `provide` (applied to inbound serve requests from the open
/// network — the security-critical point) and `serve` (the gateway front door).
#[derive(Args, Clone)]
struct AupArgs {
    /// Reject a request with more than this many messages (0 = unlimited).
    #[arg(long, default_value_t = 0)]
    aup_max_messages: usize,

    /// Reject a request whose total prompt exceeds this many characters (0 = unlimited).
    #[arg(long, default_value_t = 0)]
    aup_max_prompt_chars: usize,

    /// Reject a request whose explicit `max_tokens` exceeds this (0 = unlimited).
    #[arg(long, default_value_t = 0)]
    aup_max_completion_tokens: u32,

    /// Refuse any request containing this (case-insensitive) substring. Repeatable.
    #[arg(long = "aup-deny")]
    aup_deny: Vec<String>,
}

impl AupArgs {
    fn into_policy(self) -> AupPolicy {
        AupPolicy {
            max_messages: self.aup_max_messages,
            max_prompt_chars: self.aup_max_prompt_chars,
            max_completion_tokens: self.aup_max_completion_tokens,
            denied_substrings: self.aup_deny,
        }
    }
}

/// Ingress DoS rate-limit (the gateway's own front door — `serve` only). Every lever defaults
/// to off; concurrency is the primary one (each completion ties up a generation for seconds),
/// rps/burst the secondary anti-flood guard. Keyed by API key → socket IP (never a spoofable
/// header unless `--trusted-proxy`).
#[derive(Args, Clone)]
struct RateLimitArgs {
    /// Max concurrent in-flight requests per identity (0 = off — the primary lever).
    #[arg(long, default_value_t = 0)]
    rate_limit_max_inflight: u32,

    /// Sustained requests/sec per identity (0 = off).
    #[arg(long, default_value_t = 0)]
    rate_limit_rps: u32,

    /// Token-bucket burst capacity (0 → defaults to the rps value).
    #[arg(long, default_value_t = 0)]
    rate_limit_burst: u32,

    /// Hard cap on distinct tracked identities (memory bound; idle ones are evicted).
    #[arg(long, default_value_t = 10_000)]
    rate_limit_max_tracked: usize,

    /// Trust `X-Forwarded-For` for per-IP keying — only set this behind a reverse proxy you
    /// control, since the header is otherwise client-spoofable.
    #[arg(long)]
    trusted_proxy: bool,
}

impl RateLimitArgs {
    fn into_config(&self) -> RateLimitConfig {
        RateLimitConfig {
            rps: self.rate_limit_rps as f64,
            burst: self.rate_limit_burst as f64,
            max_inflight: self.rate_limit_max_inflight,
            max_tracked: self.rate_limit_max_tracked,
        }
    }
}

/// BYOK passthrough (#34, `serve` only): map specific model names to a hosted frontier
/// backend the gateway calls directly with the operator's key. Keys fall back to the
/// providers' standard env vars; a caller may override per-request via `X-Provider-Api-Key`.
#[derive(Args, Clone)]
struct ByokArgs {
    /// Route this model name to Anthropic (Claude). Repeatable.
    #[arg(long = "byok-anthropic-model")]
    byok_anthropic_model: Vec<String>,

    /// Route this model name to Google Gemini. Repeatable.
    #[arg(long = "byok-gemini-model")]
    byok_gemini_model: Vec<String>,

    /// Operator Anthropic key (falls back to `ANTHROPIC_API_KEY`).
    #[arg(long)]
    anthropic_key: Option<String>,

    /// Operator Gemini key (falls back to `GEMINI_API_KEY`).
    #[arg(long)]
    gemini_key: Option<String>,

    /// Override the Anthropic base URL (default `https://api.anthropic.com`; for proxies/tests).
    #[arg(long)]
    anthropic_url: Option<String>,

    /// Override the Gemini base URL (default Google's; for proxies/tests).
    #[arg(long)]
    gemini_url: Option<String>,

    /// Route this model name to the OpenAI-compatible embeddings backend (`/v1/embeddings`).
    /// Repeatable.
    #[arg(long = "byok-embedding-model")]
    byok_embedding_model: Vec<String>,

    /// Embeddings backend base URL (default OpenAI; point at a Gemini-OAI-compat / Voyage /
    /// local endpoint).
    #[arg(long)]
    embedding_url: Option<String>,

    /// Operator embeddings key (falls back to `OPENAI_API_KEY`).
    #[arg(long)]
    embedding_key: Option<String>,
}

impl ByokArgs {
    fn into_config(self) -> ByokConfig {
        let anthropic_key = self.anthropic_key.or_else(|| std::env::var("ANTHROPIC_API_KEY").ok());
        let gemini_key = self.gemini_key.or_else(|| std::env::var("GEMINI_API_KEY").ok());
        ByokConfig::new(
            self.byok_anthropic_model,
            self.anthropic_url.unwrap_or_else(|| DEFAULT_ANTHROPIC_URL.to_string()),
            anthropic_key,
            self.byok_gemini_model,
            self.gemini_url.unwrap_or_else(|| DEFAULT_GEMINI_URL.to_string()),
            gemini_key,
        )
    }

    fn embedding_config(&self) -> EmbeddingConfig {
        let key = self.embedding_key.clone().or_else(|| std::env::var("OPENAI_API_KEY").ok());
        EmbeddingConfig::new(
            self.byok_embedding_model.clone(),
            self.embedding_url.clone().unwrap_or_else(|| DEFAULT_OPENAI_EMBEDDINGS_URL.to_string()),
            key,
        )
    }
}

/// Payment channels (x402 `batch-settlement` on Solana): a buyer deposits once into a channel with
/// a provider, then pays after each answer by a voucher in its receipt; the provider claims on chain.
#[derive(Args, Clone)]
struct ChannelArgs {
    /// Take part in payment channels through this Solana JSON-RPC endpoint (with `--channel-wallet`
    /// and `--channel-state`). Off unless given. A comma-separated list is tried in turn when one
    /// fails (G3). Each must be on `--channel-network` (its genesis hash is checked before use: G1).
    /// The public mainnet endpoint is rate-limited: bring your own for real use.
    #[arg(long = "channel-rpc")]
    channel_rpc: Option<String>,
    /// `--channel-rpc` read from this file instead (the same list), so an endpoint's key isn't on
    /// the command line, where other users of this computer can read it. On Linux and macOS the
    /// file must be readable by its owner only (`chmod 600`). With `--channel-wallet` and neither,
    /// the list is read from the `OPENHYDRA_CHANNEL_RPC` environment variable.
    #[arg(long = "channel-rpc-file", conflicts_with = "channel_rpc")]
    channel_rpc_file: Option<PathBuf>,
    /// The Solana keypair file (as `solana-keygen` writes it) of this node's channel wallet. A
    /// buyer's holds the tokens it deposits and signs its deposits; a provider's pays the fees and
    /// rent of the channels it opens for buyers, and claims. Vouchers are signed by the node's
    /// identity key, not this one.
    #[arg(long = "channel-wallet")]
    channel_wallet: Option<PathBuf>,
    /// Where this node saves what it has counted on its channels (a JSON file, rewritten after every
    /// change). Losing it loses the count: keep it with the node's other state.
    #[arg(long = "channel-state")]
    channel_state: Option<PathBuf>,
    /// Which Solana network: `devnet` (default) or `mainnet` (real money).
    #[arg(long = "channel-network", default_value = "devnet", value_parser = ["devnet", "mainnet"])]
    channel_network: String,
    /// The token paid in (its mint address). Default: USDC on that network. On mainnet only USDC.
    #[arg(long = "channel-asset")]
    channel_asset: Option<String>,
}

/// A buyer's caps on its payment channels (B4, B6), in USDC; each unset keeps the network's
/// default.
#[derive(Args, Clone, Default)]
struct BuyerCapArgs {
    /// With payment channels: the most one channel may hold, its deposit and top-ups together (in
    /// USDC, e.g. "10.00"). Default, and the most on mainnet during the beta: 10.00; no limit on devnet.
    #[arg(long = "channel-max-deposit")]
    channel_max_deposit: Option<String>,
    /// With payment channels: the most all of this node's channels may hold together, opens still
    /// being confirmed included (in USDC). Default, and the most on mainnet during the beta: 25.00;
    /// no limit on devnet.
    #[arg(long = "channel-max-wallet-deposit")]
    channel_max_wallet_deposit: Option<String>,
    /// With payment channels: the most one answer may be charged (in USDC, e.g. "0.50"); a dearer
    /// answer is refused and not paid. Default, and the most on mainnet: 0.50; no limit on devnet.
    #[arg(long = "channel-max-answer")]
    channel_max_answer: Option<String>,
    /// With payment channels: the highest price paid, for input or output, in USDC per million
    /// tokens (e.g. "50"). Default, and the most on mainnet: 50; no limit on devnet.
    #[arg(long = "channel-max-price")]
    channel_max_price: Option<String>,
}

/// L1 (review 23 Dec): on mainnet, the refusal of a plain-http endpoint in `rpc` (a list) that isn't
/// on this machine: what such an endpoint answers anyone on the way can change.
fn plain_http_refusal(network: &str, rpc: &str) -> Option<String> {
    use openhydra_agent::paychan::rpc;
    if network != openhydra_agent::paychan::svm::NETWORK_MAINNET {
        return None;
    }
    let plain = rpc::endpoint_list(rpc).into_iter().find(|u| !u.to_ascii_lowercase().starts_with("https://") && !rpc::is_on_this_machine(u))?;
    Some(format!("on mainnet each endpoint must be https (or on this machine): {}", rpc::shown_url(&plain)))
}

/// The endpoint list in `path`, a file only its owner can read.
fn read_rpc_file(path: &std::path::Path) -> Result<String, String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path).map_err(|e| format!("--channel-rpc-file {}: {e}", path.display()))?.permissions().mode();
        if mode & 0o077 != 0 {
            return Err(format!("--channel-rpc-file {}: other users can read it; make it readable by its owner only (chmod 600)", path.display()));
        }
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("--channel-rpc-file {}: {e}", path.display()))?;
    Ok(text.trim().to_string())
}

/// The warning for an endpoint list that uses the public mainnet endpoint on mainnet (G3), if it does.
fn public_endpoint_warning(network: &str, rpc: &str) -> Option<String> {
    use openhydra_agent::paychan::{rpc, svm};
    (network == svm::NETWORK_MAINNET && rpc::endpoint_list(rpc).iter().any(|u| rpc::is_public_mainnet(u))).then(|| {
        format!(
            "openhydra-agent: WARNING: payment channels on mainnet through the public endpoint {}: it is rate-limited and shared, so transactions can fail or wait. Give --channel-rpc your own endpoint (a list is tried in turn).",
            rpc::PUBLIC_MAINNET_HOST
        )
    })
}

/// Payment-channel settings: (rpc, wallet, state, network id, asset).
type ChannelSettings = (
    openhydra_agent::paychan::rpc::Rpc<openhydra_agent::http::ReqwestClient>,
    openhydra_agent::paychan::wallet::Wallet,
    PathBuf,
    String,
    openhydra_agent::paychan::svm::Address,
);

/// The environment variable the app passes the RPC list in (M3).
const CHANNEL_RPC_ENV: &str = "OPENHYDRA_CHANNEL_RPC";

/// [`CHANNEL_RPC_ENV`]'s value, once taken from the environment ([`take_channel_rpc_env`]).
static CHANNEL_RPC_TAKEN: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Read [`CHANNEL_RPC_ENV`] and remove it from this process's environment (N12), keeping its value
/// for [`channel_rpc_env`]. Called first thing in `main`, while the process has one thread.
fn take_channel_rpc_env() {
    if let Ok(v) = std::env::var(CHANNEL_RPC_ENV) {
        std::env::remove_var(CHANNEL_RPC_ENV);
        *CHANNEL_RPC_TAKEN.lock().unwrap_or_else(|e| e.into_inner()) = Some(v);
    }
}

/// The RPC list from the environment, as taken at start.
fn channel_rpc_env() -> Option<String> {
    CHANNEL_RPC_TAKEN.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

impl ChannelArgs {
    /// (rpc, wallet, state, network id, asset), when payment channels are asked for. An error when
    /// they are asked for in part.
    fn settings(&self) -> Result<Option<ChannelSettings>, String> {
        use openhydra_agent::paychan::{rpc::Rpc, svm, wallet::Wallet};
        let rpc = match (&self.channel_rpc, &self.channel_rpc_file) {
            (Some(r), _) => Some(r.clone()),
            (None, Some(path)) => Some(read_rpc_file(path)?),
            // The environment counts only for a node asked to take part (its wallet given).
            (None, None) => self.channel_wallet.as_ref().and_then(|_| channel_rpc_env()).filter(|r| !r.trim().is_empty()),
        };
        let (rpc, wallet) = match (&rpc, &self.channel_wallet) {
            (None, None) => return Ok(None),
            (Some(r), Some(w)) => (r, w),
            _ => return Err("payment channels need both --channel-rpc (or --channel-rpc-file, or OPENHYDRA_CHANNEL_RPC) and --channel-wallet".into()),
        };
        let state = self.channel_state.clone().ok_or("payment channels need --channel-state: what was counted must survive a restart")?;
        let (network, usdc) = if self.channel_network == "mainnet" { (svm::NETWORK_MAINNET, svm::USDC_MAINNET) } else { (svm::NETWORK_DEVNET, svm::USDC_DEVNET) };
        let asset = svm::Address::parse(self.channel_asset.as_deref().unwrap_or(usdc)).map_err(|_| "--channel-asset isn't a Solana address")?;
        // G8: on mainnet, USDC only.
        if network == svm::NETWORK_MAINNET && asset.to_string() != svm::USDC_MAINNET {
            return Err(format!("--channel-asset: on mainnet only USDC ({}) is taken", svm::USDC_MAINNET));
        }
        // B3: a state file named for the other network is that network's.
        if let Some(why) = openhydra_agent::paychan::seller::state_path_refusal(&state, network) {
            return Err(format!("--channel-state: {why}"));
        }
        if openhydra_agent::paychan::rpc::endpoint_list(rpc).is_empty() {
            return Err("--channel-rpc names no endpoint".into());
        }
        if let Some(why) = plain_http_refusal(network, rpc) {
            return Err(format!("--channel-rpc: {why}"));
        }
        if let Some(warning) = public_endpoint_warning(network, rpc) {
            eprintln!("{warning}");
        }
        let wallet = Wallet::load(wallet)?;
        let http = openhydra_agent::http::ReqwestClient::new().map_err(|e| format!("payment channels: {e}"))?;
        let rpc = Rpc::new(rpc.clone(), http);
        // G1: every endpoint must be on the chosen network; one that can't be asked now is asked
        // before its first use.
        rpc.pin_network(network).map_err(|e| format!("--channel-rpc: {e}"))?;
        Ok(Some((rpc, wallet, state, network.to_string(), asset)))
    }
}

#[derive(Args)]
struct ProvideArgs {
    /// Which local engine to proxy to. Defaults to `auto` (detect + serve whatever's running).
    #[arg(long = "engine-kind", value_enum, default_value_t = EngineKind::Auto)]
    engine_kind: EngineKind,

    /// Base URL of the local engine. Defaults to the engine kind's standard port
    /// (Ollama 11434, vLLM/OpenAI 8000, LM Studio 1234, llama.cpp 8080).
    #[arg(long)]
    engine: Option<String>,

    /// Directory of ComfyUI API-format workflow templates (BYO-workflow; `--engine-kind
    /// comfyui` only). Each `*.json` with a `%prompt%` marker is advertised as a model by
    /// filename, and the prompt/seed are injected at serve time — so any ComfyUI-supported
    /// model (Flux, SDXL, video, upscale chains) works with no code change. Omit for the
    /// built-in SD txt2img graph.
    #[arg(long = "comfyui-workflow-dir")]
    comfyui_workflow_dir: Option<PathBuf>,

    /// The MLX model folder the built-in engine serves (`--engine-kind mlx-swift` only): a folder with
    /// `config.json`, `*.safetensors` and the tokenizer files, e.g. a Hugging Face cache snapshot.
    #[arg(long = "model-dir")]
    model_dir: Option<PathBuf>,

    /// The name consumers address the built-in engine's model by (`--engine-kind mlx-swift` only).
    /// Default: the Hugging Face id the folder came from (`org/name`), else the folder's name.
    #[arg(long = "model-name")]
    model_name: Option<String>,

    /// The most tokens (prompt plus reply) one request may use with the built-in engine (`--engine-kind
    /// mlx-swift` only). Default: what fits this Mac's GPU memory beside the model, at most the model's own.
    #[arg(long = "max-context")]
    max_context: Option<u64>,

    /// If the engine's server isn't already up, start it before announcing. Off by default.
    /// Only applies to engines OpenHydra can launch unattended — `ollama` (`ollama serve`)
    /// and `lm-studio` (`lms server start`, whose OpenAI server is a separate toggle from
    /// the app). vLLM / llama.cpp / Exo need a model or cluster argument, so those you still
    /// start yourself. Needs the `engine-autostart` build feature (on by default).
    #[arg(long)]
    engine_autostart: bool,

    /// Restrict which models to share, by engine handle (repeat, or comma-separate). Omit to
    /// share every model the engine exposes (the default). A model not in this list is neither
    /// announced nor served — a request for it is refused. E.g. `--share-models tinyllama:latest
    /// --share-models qwen3-vl:4b`.
    #[arg(long = "share-models", value_delimiter = ',')]
    share_models: Vec<String>,

    /// Path to a JSON share-policy file (see `openhydra_agent::SharePolicy`), **hot-reloaded** while
    /// running: the desktop rewrites it when the user toggles a model, and the node applies the
    /// change within one poll slice (no restart). Takes precedence over `--share-models`. Omit for
    /// the static `--share-models` behavior.
    #[arg(long = "share-policy-file")]
    share_policy_file: Option<std::path::PathBuf>,
    /// Start paused, as after `pause` (sharing scheduler): nothing is announced or served to
    /// others until `resume`, or until this unix time in milliseconds. 0 = until resumed; a time
    /// already past is ignored. The desktop app passes it so a pause outlives a restart.
    #[arg(long = "paused-until-ms")]
    paused_until_ms: Option<u64>,
    /// Share by a timetable and rules (sharing scheduler): a `schedule.json` with a week of hours in
    /// a named time zone (each hour F share, O off, L light sharing, P private only) and the rules
    /// "not on battery" and "not while this computer is in use". Re-read when it changes. A file
    /// that can't be used stops the agent at start; a bad edit later keeps the schedule that was
    /// running. Check one with `openhydra-agent schedule validate <file>`. Without this option
    /// there is no timetable, whatever files exist.
    #[arg(long = "schedule-file")]
    schedule_file: Option<std::path::PathBuf>,
    /// What this provider asks for its models: a `prices.json` giving, for each model it prices, USDC
    /// for a million input and a million output tokens (an old file's `pay_to` is ignored). Re-read
    /// when it changes. A buyer's node asks for the prices and is answered with an x402 version 2
    /// quote for each. Nothing is charged by this option: it states prices (payment is through
    /// payment channels, `--channel-pay-to`).
    #[arg(long = "prices-file")]
    prices_file: Option<std::path::PathBuf>,
    /// Serve holder cards (cards that work as a key) made on this computer: the list of cards made
    /// here (`~/.openhydra/made-cards.json`), read only, and re-read within a second of a change (a
    /// cancelled card stops working then). Without it no holder card is accepted.
    #[arg(long = "made-cards-file")]
    made_cards_file: Option<std::path::PathBuf>,
    /// With `--made-cards-file`: where this provider keeps how often each holder card is used
    /// (default `card-uses.json` beside the list). It is the file's only writer.
    #[arg(long = "card-uses-file", requires = "made_cards_file")]
    card_uses_file: Option<std::path::PathBuf>,
    /// State where each model's files were published (its source link) in this provider's records
    /// and group adverts: the links found on this computer are kept in this file
    /// (`model-sources.json`), found again at start and every 10 minutes. A link typed in the share
    /// policy wins; a guess is never stated. Without it, only typed links are stated.
    #[arg(long = "model-sources-file")]
    model_sources_file: Option<std::path::PathBuf>,

    #[command(flatten)]
    channels: ChannelArgs,
    /// With payment channels: where every payout goes (a Solana address). Default: the channel wallet.
    #[arg(long = "channel-pay-to")]
    channel_pay_to: Option<String>,
    /// With payment channels: how long a buyer that leaves without this provider waits for its
    /// refund, which is how long this provider has to claim (seconds, 900 to 2592000; on mainnet at
    /// most 172800, 48 hours, during the beta).
    #[arg(long = "channel-grace-secs", default_value_t = 86_400)]
    channel_grace_secs: u64,
    /// With payment channels: the smallest top-up taken (in the token, e.g. "1.00"). Each top-up's
    /// fee is paid by this provider.
    #[arg(long = "channel-min-top-up", default_value = "1.00")]
    channel_min_top_up: String,
    /// With payment channels: the most deposits (an open and its top-ups) one channel may make in
    /// an hour.
    #[arg(long = "channel-max-deposits-per-hour", default_value_t = 6)]
    channel_max_deposits_per_hour: u32,
    /// With payment channels: the most channels open with this provider at once (each locks about
    /// 0.0017 SOL of its wallet as rent until it closes).
    #[arg(long = "channel-max-open", default_value_t = 100)]
    channel_max_open: usize,
    /// With payment channels: the most channels one buyer may have open with this provider.
    #[arg(long = "channel-max-open-per-peer", default_value_t = 2)]
    channel_max_open_per_peer: usize,
    /// With payment channels: close a channel with no deposit and no paid answer for this long
    /// (seconds), claiming what it owes and refunding the rest, to take its rent back. 0: never.
    #[arg(long = "channel-idle-close-secs", default_value_t = 604_800)]
    channel_idle_close_secs: u64,
    /// With payment channels: the most priority fee this provider pays, in micro-lamports a
    /// compute unit: on the opens and top-ups buyers write (which it pays for) and on its own
    /// claims and closes. A buyer-written one may also ask at most 200000 compute units.
    #[arg(long = "channel-max-priority-fee", default_value_t = openhydra_agent::paychan::program::PRIORITY_FEE_CEILING_MICRO_LAMPORTS)]
    channel_max_priority_fee: u64,
    /// With payment channels: the most buyer deposits (opens and top-ups) that land this provider
    /// sponsors in an hour, in all (each costs it a fee; failed ones are limited per wallet apart).
    /// One payer wallet has at most one in flight.
    #[arg(long = "channel-max-sponsored-per-hour", default_value_t = openhydra_agent::paychan::seller::DEFAULT_MAX_SPONSORED_PER_HOUR)]
    channel_max_sponsored_per_hour: u32,
    /// With payment channels: the most a buyer's channel may owe this provider for priced answers
    /// (in the token, e.g. "1.00"): billed and not yet paid by a voucher, with its answers still
    /// running counted at their most, and the next request's worst case. Past it, that request is
    /// served with its output limit lowered to fit (its answer cut short), or refused when not even
    /// 256 output tokens fit, until the buyer pays. An honest buyer pays each answer within seconds;
    /// this is what one that never pays can take from one channel at most.
    #[arg(long = "channel-max-unpaid", default_value = "1.00")]
    channel_max_unpaid: String,
    /// With payment channels: what a buyer whose node key has paid this provider nothing may owe it
    /// (in the token, e.g. "0.10"), its answers still running counted at their most and the next
    /// request's worst case (a request past it is served with its output limit lowered to fit, at
    /// least 256 tokens, or refused); it grows by what the buyer pays for its answers, up to
    /// `--channel-max-unpaid`. While buyers have cost this provider `--channel-max-write-off-per-day`
    /// in a day beyond what they paid, a twentieth of this (plus what each paid). A wallet or key
    /// whose channels closed owing twice this beyond what it had paid in a day opens no channel here
    /// for a day. "0": the full allowance at once, for every buyer.
    #[arg(long = "channel-max-unpaid-new", default_value = "0.10")]
    channel_max_unpaid_new: String,
    /// With payment channels: close a channel that has never paid this provider (its payments covered
    /// less than 0.01 of what it was billed) this long after its last priced request (seconds; the
    /// open counts as one, top-ups and payments don't), refunding its deposit, to take its rent and
    /// its slot back; while `--channel-max-open-unpaid` such channels are open, after 10 minutes.
    /// 0: only `--channel-idle-close-secs` applies.
    #[arg(long = "channel-idle-close-unpaid-secs", default_value_t = 3_600)]
    channel_idle_close_unpaid_secs: u64,
    /// With payment channels: the most channels open at once that have never paid this provider;
    /// past it, only node keys that paid it 0.01 or more (beyond what they closed owing) may open
    /// one. 0: no such cap.
    #[arg(long = "channel-max-open-unpaid", default_value_t = openhydra_agent::paychan::seller::DEFAULT_MAX_OPEN_UNPAID)]
    channel_max_open_unpaid: usize,
    /// With payment channels: what buyers may cost this provider beyond what they had paid it, in a
    /// rolling 24 hours (in the token, e.g. "2.00"): what their channels closed owing past what they
    /// had paid, plus what they owe now past it; kept over a restart. Past it, a buyer may owe a
    /// twentieth of `--channel-max-unpaid-new` plus what it paid, until the sum comes down; no open
    /// is refused for it. "0": no budget.
    #[arg(long = "channel-max-write-off-per-day", default_value = "2.00")]
    channel_max_write_off_per_day: String,
    /// With payment channels: the SOL this provider's wallet keeps for closing its channels (e.g.
    /// "0.05"): below it, plus a new channel's rent, it opens no new channel (top-ups, claims and
    /// closes go on).
    #[arg(long = "channel-sol-reserve", default_value = "0.05")]
    channel_sol_reserve: String,
    /// With payment channels: the smallest deposit a channel opens with (in the token, e.g. "1.00").
    /// This provider pays each channel's rent (about 0.0017 SOL on devnet and mainnet; it is logged at
    /// start), which comes back when the channel closes.
    #[arg(long = "channel-min-deposit", default_value = "1.00")]
    channel_min_deposit: String,
    /// With payment channels: claim on chain once a channel owes this much (e.g. "0.10"); a channel
    /// its buyer is closing is claimed whatever it owes.
    #[arg(long = "channel-claim-at", default_value = "0.10")]
    channel_claim_at: String,

    /// This machine's own gateway (consumer) libp2p PeerId, when it runs one under its own identity
    /// (the desktop app does): its serves are self-serves it never settles, so a provider that charges
    /// exempts it from the payment gate, and it counts as this machine for Device and Private models
    /// (it may use them without a swarm credential). Only ever set it to a gateway on this machine.
    /// Get it from `openhydra-agent peer-id --identity <gateway-key>`.
    /// Set `--self-provider` on that gateway to this provider's id too: otherwise the gateway settles
    /// self-serves this provider never records, and a provider that charges sees nothing to settle.
    #[arg(long = "self-consumer")]
    self_consumer: Option<String>,

    /// M4-base: directory of owned/joined swarm records (`~/.openhydra/swarms/`). When set, a
    /// `Private`-scope model is served only to a swarm member presenting a valid credential for a
    /// swarm this node owns. Omit ⇒ no swarm auth (a private model is then refused for everyone).
    #[arg(long = "swarms-dir")]
    swarms_dir: Option<std::path::PathBuf>,

    /// Advisory host advertised in records (routing is by libp2p peer id regardless).
    #[arg(long, default_value = "")]
    host: String,

    /// Advisory port advertised in records.
    #[arg(long, default_value_t = 0)]
    port: u16,

    /// Path to the receipt ledger (redb). Omit for an ephemeral in-memory ledger that
    /// does not survive a restart.
    #[arg(long)]
    db: Option<PathBuf>,

    /// Seconds between DHT re-announcements. At most 140 (higher is lowered to it): records last
    /// 300 s, and nothing else refreshes them (#13).
    #[arg(long, default_value_t = 120)]
    reannounce_secs: u64,

    /// Before the first announce, send each shared text model on a local engine one 1-token
    /// request and wait up to this many seconds for the engine to answer, so the first request
    /// from the network doesn't meet a cold engine (a fresh GPU machine's first generation can take
    /// minutes). 0 turns it off. The node announces when the time is up, warm or not.
    #[arg(long = "warm-up-secs", default_value_t = 180)]
    warm_up_secs: u64,

    /// Maximum concurrent serves. The poll loop hands each request to a worker pool of this
    /// size instead of serving inline, so one long generation can't head-of-line-block the
    /// rest. The external engine has its own concurrency limit; this just caps how many we
    /// dispatch at once. Default 8.
    #[arg(long, default_value_t = 8)]
    max_concurrency: usize,

    /// Answer device-attestation challenges with a Secure Enclave key (Apple Silicon only; off by
    /// default). Consumers see a `self_signed` device badge — a live, nonce-bound key and this
    /// Mac's *claimed* profile (chip, OS, SIP, Secure Boot, binary hash). It does not raise the
    /// authenticity tier. Only publicly announced models are attested.
    #[arg(long)]
    attest: bool,

    /// Answer prompt-scoring challenges (the teacher-forced log-prob identity check behind the A2
    /// authenticity tier). `auto` identifies each engine's scoring API itself (vLLM, SGLang, or the
    /// OpenHydra scoring endpoint of patched mistral.rs / llama-server `--prompt-scoring`) — the only
    /// choice with `--engine-kind auto`; `vllm` / `sglang` / `openhydra` name it explicitly (needs
    /// `--engine-kind vllm`, `sglang`, `openai` or `llama-cpp`). Off by default; at most 2 challenges are scored
    /// at once. Only publicly announced models are scorable. Ollama can't score a prompt itself: its
    /// models are scored by the side-scorer (see `--side-scorer`) on their weights file; without
    /// one, and for LM Studio and stock llama-server, challenges are refused.
    #[arg(long = "prompt-scoring")]
    prompt_scoring: Option<openhydra_agent::adapters::scoring::ScoringChoice>,

    /// The quantisation to declare, for authenticity checks, for models whose engine doesn't report
    /// one — e.g. `bf16` or `fp8` for the checkpoint a vLLM / SGLang server loaded. Gateways test the
    /// model against the reference for exactly this quant, so declare what you actually serve.
    /// Ollama and llama.cpp report their own quant and ignore this.
    #[arg(long = "declare-quant")]
    declare_quant: Option<String>,

    /// The side-scorer for `--prompt-scoring` on engines that can't score a prompt themselves
    /// (Ollama): OpenHydra's patched llama-server, started on the model's own weights file when a
    /// challenge arrives and stopped when idle. Defaults to `openhydra-scorer` next to this binary.
    #[arg(long = "side-scorer")]
    side_scorer: Option<std::path::PathBuf>,

    /// The side-scorer for LM Studio's MLX models: `openhydra-mlx-scorer` (macOS). Defaults to the
    /// one next to this binary.
    #[arg(long = "mlx-scorer")]
    mlx_scorer: Option<std::path::PathBuf>,

    /// Don't use a side-scorer (models of engines that can't score are then refused, as before).
    #[arg(long = "no-side-scorer", conflicts_with_all = ["side_scorer", "mlx_scorer"])]
    no_side_scorer: bool,

    #[command(flatten)]
    aup: AupArgs,
}

#[derive(Args)]
struct ServeArgs {
    /// Address the HTTP/SSE gateway binds (loopback by default — no firewall prompt). #2:
    /// default off 8080 (llama.cpp's default) to avoid colliding with a locally-run engine.
    #[arg(long, default_value = "127.0.0.1:16527")]
    bind: String,

    /// Require this API key on `/v1/*` (`Authorization: Bearer <key>`). Omit — or set the
    /// `OPENHYDRA_API_KEY` env var — to leave the gateway open (fine on loopback).
    #[arg(long)]
    api_key: Option<String>,

    #[command(flatten)]
    channels: ChannelArgs,
    #[command(flatten)]
    buyer_caps: BuyerCapArgs,

    /// Persist earned provider reputation to this redb file (durable across restarts).
    /// Omit for an ephemeral, in-memory reputation.
    #[arg(long)]
    db: Option<PathBuf>,

    /// #7: this gateway's own co-located provider libp2p PeerId. When a request is served by
    /// this peer (the same machine provides *and* consumes), it's a self-serve — no receipt is
    /// settled and no give/take credit moves. Get it from `openhydra-agent peer-id --identity
    /// <provider-key>`. Omit on a consumer-only node. Set the provider's `--self-consumer` to this
    /// gateway's id as well (the desktop app sets both).
    #[arg(long = "self-provider")]
    self_provider: Option<String>,

    /// Where the `--self-provider` listens on this machine, e.g. `/ip4/127.0.0.1/tcp/4111` (repeat
    /// for QUIC: `/ip4/127.0.0.1/udp/4111/quic-v1`). The gateway then dials it there directly,
    /// with no LAN discovery, DHT entry or relay needed: without it, the own provider is found like
    /// any other peer, and with LAN discovery off or no network it may not be found at all. Loopback
    /// only (127.0.0.0/8 or ::1, TCP or QUIC); the address is never passed on to other peers. The
    /// desktop app sets it; set it yourself when you run `provide` and `serve` on one machine.
    #[arg(long = "self-provider-addr", value_name = "MULTIADDR", requires = "self_provider")]
    self_provider_addr: Vec<String>,

    /// M2: path to the imported-cards store — verified `.openhydra` cards routed by peer id without
    /// live discovery. Hot-reloaded on change. Omit to disable card routing.
    #[arg(long = "cards-file")]
    cards_file: Option<std::path::PathBuf>,

    /// M4-base: directory of joined swarm records (`~/.openhydra/swarms/`). When set, a held swarm
    /// membership credential is presented on serve requests, so a private (swarm-scoped) provider will
    /// serve us. Hot-reloaded. Omit to disable private routing.
    #[arg(long = "swarms-dir")]
    swarms_dir: Option<std::path::PathBuf>,

    /// The lowest authenticity tier a provider must have reached with this gateway to serve it:
    /// A0 (anyone, the default), A1 (reputation and audits agreeing), A2 (plus a log-prob identity
    /// check). (A3, hardware attestation, isn't reachable at a gateway yet.) With `--assurance verify`
    /// (the default) providers below it are still used, and the tier is reported; with `gate` they
    /// are not. A request can raise it (never lower it) with the `x-openhydra-min-authenticity`
    /// header, which is always enforced. Our own provider is never held to it. (A private swarm's
    /// providers aren't audited, so a floor turns them away.)
    #[arg(long = "min-authenticity", default_value = "A0", value_parser = ["A0", "A1", "A2"])]
    min_authenticity: String,

    /// `verify`: route to any provider and report its tier. `gate`: refuse providers below
    /// `--min-authenticity`; a request none qualifies for fails, naming the tier.
    #[arg(long = "assurance", default_value = "verify", value_parser = ["verify", "gate"])]
    assurance: String,

    /// How audits check providers. `on` (the default): a greedy (temperature 0) request
    /// to a public model may be sent again, as is, to other providers of it (usually one, at most
    /// four: more settle a disagreement, or are heard when some are of unknown network), and the
    /// answers compared, so the audited provider can't tell it was checked. Your prompt then also
    /// reaches those providers (never a private swarm's prompt; nothing is written to disk). The
    /// system prompt of such a request is kept in memory, and probes carry it. `off`: audits send
    /// generated test prompts shaped like your traffic instead; they can't carry your own system
    /// prompt, so they check each provider's model more than every request it serves.
    #[arg(long = "audit-replay", default_value = "on", value_parser = ["on", "off"])]
    audit_replay: String,

    /// Challenge providers for a device attestation after serving (in the background, at most every
    /// few minutes each) and show the verified level as a device badge in the status view. Off by
    /// default; informational only — it changes neither routing nor the authenticity tier.
    #[arg(long = "attest-providers")]
    attest_providers: bool,

    /// SHA-256 (hex) of a provider binary to trust when verifying attestations (repeatable). This
    /// gateway's own binary hash is always trusted, so providers on the same release build verify
    /// with no extra config. Without a hardware attestation chain this is release hygiene, not a
    /// security boundary.
    #[arg(long = "trusted-binary-hash")]
    trusted_binary_hash: Vec<String>,

    /// A private log-prob reference set (JSON) for the teacher-forced identity check (repeatable, one
    /// per model). After serving a model a set covers, the gateway challenges the provider in the
    /// background (every few hours) and a passing round lifts it toward the A2 authenticity tier; a
    /// failing one drops it to A0. Keep these files private: a provider that has seen a text can
    /// replay an honest answer. Providers must run `provide --prompt-scoring`.
    #[arg(long = "logprob-reference")]
    logprob_reference: Vec<std::path::PathBuf>,

    /// A reference registry (`openhydra-agent registry serve`) to get round packs from when no local
    /// reference covers a provider's model. HTTPS, or http:// to localhost only.
    #[arg(long = "logprob-registry", requires_all = ["logprob_registry_key_file", "logprob_registry_pubkey"])]
    logprob_registry: Option<String>,

    /// File holding this gateway's registry API key (from `registry keys add`).
    #[arg(long = "logprob-registry-key-file")]
    logprob_registry_key_file: Option<std::path::PathBuf>,

    /// The registry's public key (hex, from `registry pubkey`); packs signed by anything else are
    /// rejected.
    #[arg(long = "logprob-registry-pubkey")]
    logprob_registry_pubkey: Option<String>,

    /// Don't download tokenizers from Hugging Face. Billed token counts are then checked only for
    /// models whose tokenizer is already cached (`~/.openhydra/tokenizers`) or covered by a
    /// `--logprob-reference` vocabulary. With downloads on (the default), the first serve of a model
    /// the signed tokenizer index lists fetches its `tokenizer.json` from huggingface.co, which tells
    /// Hugging Face that this gateway uses that model.
    #[arg(long = "no-tokenizer-downloads")]
    no_tokenizer_downloads: bool,

    /// Where to fetch the signed tokenizer index from (checked daily; HTTPS, or http:// to
    /// localhost). `off` keeps the copy built into this binary (and the last one fetched). Default:
    /// OpenHydra's (dl.openhydra.co), or `off` on a private deployment (`--public-relays off`, or
    /// only bootstraps of its own), which fetches nothing from OpenHydra's servers.
    #[arg(long = "tokenizer-index-url")]
    tokenizer_index_url: Option<String>,

    /// Where to fetch the signed list of OpenHydra's own providers from (`openhydra/auto` can pick a
    /// model they serve for a user with no history yet; checked every 6 h; HTTPS, or http:// to
    /// localhost). `off` trusts no seed. Default: OpenHydra's (dl.openhydra.co), or `off` on a
    /// private deployment (as for `--tokenizer-index-url`).
    #[arg(long = "seed-list-url")]
    seed_list_url: Option<String>,

    /// Hugging Face base URL tokenizers are downloaded from (a mirror; HTTPS, or http:// to localhost).
    #[arg(long = "tokenizer-hf-base", default_value = openhydra_agent::hf_tokenizer::HF_BASE, hide = true)]
    tokenizer_hf_base: String,

    #[command(flatten)]
    aup: AupArgs,

    #[command(flatten)]
    rate_limit: RateLimitArgs,

    #[command(flatten)]
    byok: ByokArgs,
}

/// SL1: the signed list of OpenHydra's own providers (the last one fetched, refreshed every 6 h).
/// `off` → none: `openhydra/auto` trusts no seed.
fn seed_list(url: &str) -> Result<Option<std::sync::Arc<openhydra_agent::seed_list::SeedStore>>, String> {
    use openhydra_agent::{seed_list, tokenizer_index};
    if url == "off" {
        return Ok(None);
    }
    if !openhydra_agent::registry_client::registry_url_allowed(url) {
        return Err(format!("--seed-list-url {url}: HTTPS, or http:// to localhost"));
    }
    let store = std::sync::Arc::new(seed_list::SeedStore::new(
        tokenizer_index::PINNED_INDEX_KEY,
        url,
        Some(tokenizer_index::openhydra_dir().join("seed-providers.json")),
    ));
    store.spawn_refresher(openhydra_agent::hf_tokenizer::download_client()?);
    let list = store.current();
    eprintln!("openhydra-agent: {} OpenHydra seed provider(s) in seed list #{}", list.seeds.len(), list.sequence);
    Ok(Some(store))
}

/// `announce` / `refresh` / `pause` / `resume`: where the running agent's status endpoint is.
#[derive(clap::Args, Debug)]
struct ControlArgs {
    /// The agent's `--status-bind` address: host:port or an http:// URL, on loopback only
    /// (127.0.0.1, [::1] or localhost). Default 127.0.0.1:9465 for `refresh`, 127.0.0.1:9464 for
    /// the others.
    #[arg(long = "status-url")]
    status_url: Option<String>,
}

/// `pause`: until resumed, or until a time.
#[derive(clap::Args, Debug)]
struct PauseArgs {
    /// When the pause ends by itself: a time of day (`17:30`, the next time this computer's clock
    /// says so), a length of time (`45m`, `2h`, `1h30m`), or a date and time (`2026-12-06 08:00`).
    /// At most 31 days away. Without it the pause lasts until `resume`.
    #[arg(long)]
    until: Option<String>,
    #[command(flatten)]
    control: ControlArgs,
}

/// `schedule validate` / `schedule show`.
#[derive(clap::Args, Debug)]
struct ScheduleArgs {
    #[command(subcommand)]
    cmd: ScheduleCmd,
}

#[derive(Subcommand, Debug)]
enum ScheduleCmd {
    /// Check a schedule file and say what is wrong with it, or that it is fine. Exits 0 only for a
    /// file a provider would start on.
    Validate {
        /// The file. Default: the desktop app's, ~/.openhydra/schedule.json.
        file: Option<std::path::PathBuf>,
    },
    /// What a schedule file means now: whether its week is in force, the mode at this hour, when
    /// it next changes, and its rules. It reads the file, not a running provider: for that, read
    /// the provider's status (`/status/gate`).
    Show {
        /// The file. Default: the desktop app's, ~/.openhydra/schedule.json.
        file: Option<std::path::PathBuf>,
        /// Print JSON (the file, the mode now and the next change) instead of text.
        #[arg(long)]
        json: bool,
    },
}

/// `pause [--until <time>]`: as [`control`], with the time worked out on this computer's clock.
fn pause(args: PauseArgs) -> Result<(), String> {
    let token = control_token("pause", std::env::var("OPENHYDRA_STATUS_TOKEN").ok())?;
    let base = args.control.status_url.unwrap_or_else(|| "127.0.0.1:9464".to_string());
    let query = match args.until.as_deref() {
        Some(text) => {
            let tz = jiff::tz::TimeZone::system();
            let until = openhydra_agent::schedule::pause_until(text, openhydra_agent::swarms::now_unix_ms(), &tz).map_err(|e| format!("pause: {e}"))?;
            eprintln!("openhydra-agent: pausing until {}", openhydra_agent::schedule::clock_words(until, &tz));
            Some(format!("until_ms={until}"))
        }
        None => None,
    };
    println!("{}", send_control_query(&base, "pause", query.as_deref(), &token)?);
    Ok(())
}

/// `schedule validate|show [file]`.
fn schedule_cmd(args: ScheduleArgs) -> Result<(), String> {
    use openhydra_agent::schedule::{clock_words, mode_letter, Schedule};
    let default = || openhydra_agent::tokenizer_index::openhydra_dir().join("schedule.json");
    match args.cmd {
        ScheduleCmd::Validate { file } => {
            let path = file.unwrap_or_else(default);
            let s = Schedule::load(&path)?;
            println!(
                "{}: a valid schedule ({}, time zone {})",
                path.display(),
                if s.file.enabled { "its week is in force" } else { "its week is not in force: \"enabled\" is false" },
                s.file.timezone
            );
            Ok(())
        }
        ScheduleCmd::Show { file, json } => {
            let path = file.unwrap_or_else(default);
            let s = Schedule::load(&path)?;
            let now = openhydra_agent::swarms::now_unix_ms();
            let (mode, next) = (s.mode_at(now), s.next_change(now));
            if json {
                let v = serde_json::json!({
                    "file": path,
                    "schedule": s.file,
                    "now_ms": now,
                    "mode": mode,
                    "next_change_ms": next.map(|(at, _)| at),
                    "next_mode": next.map(|(_, m)| m),
                });
                println!("{}", serde_json::to_string_pretty(&v).map_err(|e| e.to_string())?);
                return Ok(());
            }
            let tz = openhydra_agent::schedule::time_zone(&s.file.timezone)?;
            let word = |m: openhydra_agent::gate::Mode| match m {
                openhydra_agent::gate::Mode::Full => "sharing",
                openhydra_agent::gate::Mode::Off => "off",
                openhydra_agent::gate::Mode::Limited => "light sharing",
                openhydra_agent::gate::Mode::PrivateOnly => "private only",
            };
            println!("{}", path.display());
            println!("  time zone   {}  (now {})", s.file.timezone, clock_words(now, &tz));
            println!("  week        {}", if s.file.enabled { "in force" } else { "not in force (\"enabled\": false): sharing follows the Share switch" });
            println!("  now         {}", word(mode));
            match next {
                Some((at, m)) => println!("  next        {} at {}", word(m), clock_words(at, &tz)),
                None => println!("  next        no change"),
            }
            for (day, letters) in ["mon", "tue", "wed", "thu", "fri", "sat", "sun"].iter().zip([&s.file.week.mon, &s.file.week.tue, &s.file.week.wed, &s.file.week.thu, &s.file.week.fri, &s.file.week.sat, &s.file.week.sun]) {
                println!("  {day}         {letters}");
            }
            println!("              ({} share, {} off, {} light sharing, {} private only; one letter an hour from midnight)", mode_letter(openhydra_agent::gate::Mode::Full), mode_letter(openhydra_agent::gate::Mode::Off), mode_letter(openhydra_agent::gate::Mode::Limited), mode_letter(openhydra_agent::gate::Mode::PrivateOnly));
            let r = &s.file.rules;
            let on = |b: bool| if b { "on" } else { "off" };
            println!("  rules       not on battery: {}; not while in use: {} (resume after {} quiet min); not when hot: {}; not in a call: {}", on(r.not_on_battery), on(r.not_while_in_use), r.quiet_minutes, on(r.not_when_hot), on(r.not_in_a_call));
            if s.file.light_requests != 1 || !s.file.always_share.is_empty() || s.file.memory_cap_gb.is_some() {
                println!("  light       {} request(s) at a time; always shared: {}; memory cap: {}", s.file.light_requests, if s.file.always_share.is_empty() { "none".to_string() } else { s.file.always_share.join(", ") }, s.file.memory_cap_gb.map_or("none".to_string(), |g| format!("{g} GB")));
            }
            Ok(())
        }
    }
}

/// The bearer token for `announce` / `refresh`, from OPENHYDRA_STATUS_TOKEN. An empty one is
/// refused here: the agent can't have been started with it for control (it refuses control
/// without a token), so sending it would only fail later with a less helpful 401 or 403.
fn control_token(action: &str, var: Option<String>) -> Result<String, String> {
    match var {
        Some(t) if !t.trim().is_empty() => Ok(t),
        Some(_) => Err(format!("{action}: OPENHYDRA_STATUS_TOKEN is empty; set it to the token the agent was started with")),
        None => Err(format!("{action}: set OPENHYDRA_STATUS_TOKEN to the token the agent was started with")),
    }
}

/// The `/control/<action>` URL on the agent at `base`, if `base` is plain http on loopback.
///
/// Parsed as a URL, not split on `/` and `:` as before: `127.0.0.1:9464@evil.example` passed the
/// old check (its text before the first `:` is 127.0.0.1) while the HTTP client read it as user
/// `127.0.0.1` at host `evil.example`, and sent the bearer token there; `[::1]:9464` was refused
/// (adversarial review 29 Nov). The token is the agent's secret, so it goes only over loopback,
/// in a URL with no user name or password to confuse a reader.
fn control_url(base: &str, action: &str) -> Result<reqwest::Url, String> {
    let refuse = || format!("{action}: --status-url must be http:// on loopback (127.0.0.1, [::1] or localhost), got {base}");
    let text = if base.contains("://") { base.to_string() } else { format!("http://{base}") };
    let mut url = reqwest::Url::parse(&text).map_err(|e| format!("{}: {e}", refuse()))?;
    if url.scheme() != "http" || !url.username().is_empty() || url.password().is_some() {
        return Err(refuse());
    }
    let loopback = match url.domain() {
        Some(name) => name.eq_ignore_ascii_case("localhost"),
        // An IP literal (`domain()` is None for one); IPv6 comes bracketed.
        None => url
            .host_str()
            .map(|h| h.trim_start_matches('[').trim_end_matches(']'))
            .and_then(|h| h.parse::<std::net::IpAddr>().ok())
            .is_some_and(|ip| ip.is_loopback()),
    };
    if !loopback {
        return Err(refuse());
    }
    // The status server routes on exact paths, so whatever path the caller gave is replaced.
    url.set_path(&format!("/control/{action}"));
    url.set_query(None);
    url.set_fragment(None);
    Ok(url)
}

/// Where to send a control request for `url` (from [`control_url`]): `localhost` becomes
/// 127.0.0.1, then [::1], here, never a name lookup. Resolved by the system resolver, a host whose
/// /etc/hosts lacks `localhost` would ask DNS, and could send the bearer token off the machine
/// (adversarial review 29 Nov). An IP literal is used as it is.
fn control_targets(url: &reqwest::Url) -> Vec<reqwest::Url> {
    if !url.domain().is_some_and(|d| d.eq_ignore_ascii_case("localhost")) {
        return vec![url.clone()];
    }
    ["127.0.0.1", "[::1]"]
        .into_iter()
        .filter_map(|ip| {
            let mut u = url.clone();
            u.set_host(Some(ip)).ok().map(|()| u)
        })
        .collect()
}

/// POST `/control/<action>` with `token` to the agent at `base`; its answer, or why there is none.
fn send_control(base: &str, action: &str, token: &str) -> Result<String, String> {
    send_control_query(base, action, None, token)
}

/// [`send_control`] with a query string (`until_ms=…`), which this program builds itself.
fn send_control_query(base: &str, action: &str, query: Option<&str>, token: &str) -> Result<String, String> {
    let mut url = control_url(base, action)?;
    url.set_query(query);
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        // No proxy: this reqwest doesn't exempt loopback from HTTP_PROXY / ALL_PROXY, so a proxy
        // set in the environment would receive the bearer token in clear (adversarial review 29 Nov).
        .no_proxy()
        // No redirects: the agent never sends one, and following one would carry the request
        // (and, to the same host, the token) wherever the answer pointed (adversarial review 29 Nov).
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| e.to_string())?;
    let mut last = None;
    for target in control_targets(&url) {
        match client.post(target).bearer_auth(token).send() {
            Ok(resp) => {
                let status = resp.status();
                let body = resp.text().unwrap_or_default();
                if !status.is_success() {
                    return Err(format!("{action}: the agent said {status}: {body}"));
                }
                return Ok(body);
            }
            // Nothing listening there (`localhost` tried on 127.0.0.1, the agent on [::1]): the next.
            Err(e) if e.is_connect() => last = Some(e),
            Err(e) => return Err(format!("{action}: the agent at {base} didn't answer ({e})")),
        }
    }
    Err(format!(
        "{action}: no agent answered at {base} ({}); is it running with --status-bind?",
        last.map_or_else(String::new, |e| e.to_string())
    ))
}

/// The models the provider at `base` (its `--status-bind`, loopback only) says it serves: the
/// `served_models` of its `/status/share`, read with `token` when given (12 Dec 2026, for `card
/// export --model-dir`). Why not, when it can't be read.
fn served_models_at(base: &str, token: Option<&str>) -> Result<Vec<String>, String> {
    let mut url = control_url(base, "card export")?;
    url.set_path("/status/share");
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        // As `send_control`: no proxy (the token would go to it in clear), no redirects.
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| e.to_string())?;
    for target in control_targets(&url) {
        let mut req = client.get(target);
        if let Some(t) = token.filter(|t| !t.trim().is_empty()) {
            req = req.bearer_auth(t);
        }
        match req.send() {
            Ok(resp) => {
                let status = resp.status();
                if status == reqwest::StatusCode::UNAUTHORIZED {
                    return Err(format!("the provider at {base} wants its status token: set OPENHYDRA_STATUS_TOKEN to it"));
                }
                if !status.is_success() {
                    return Err(format!("the provider at {base} said {status}"));
                }
                let body = resp.text().map_err(|e| format!("the provider at {base} didn't answer ({e})"))?;
                let v: serde_json::Value =
                    serde_json::from_str(&body).map_err(|e| format!("the provider at {base} answered oddly ({e})"))?;
                return match v.get("served_models").and_then(serde_json::Value::as_array) {
                    Some(list) => Ok(list.iter().filter_map(|s| s.as_str().map(str::to_string)).collect()),
                    None => Err(format!("the provider at {base} doesn't say which models it serves (it is older than this program): update it")),
                };
            }
            Err(e) if e.is_connect() => continue,
            Err(e) => return Err(format!("the provider at {base} didn't answer ({e})")),
        }
    }
    Err(format!("no provider answers at {base}"))
}

/// `announce` / `refresh`: POST `/control/<action>` to the running agent at `args.status_url` (or
/// `default`) with OPENHYDRA_STATUS_TOKEN, and print what it says.
fn control(args: ControlArgs, action: &str, default: &str) -> Result<(), String> {
    let token = control_token(action, std::env::var("OPENHYDRA_STATUS_TOKEN").ok())?;
    let base = args.status_url.unwrap_or_else(|| default.to_string());
    println!("{}", send_control(&base, action, &token)?);
    Ok(())
}

#[cfg(test)]
mod control_tests {
    use super::{control_targets, control_token, control_url, send_control, served_models_at};

    /// 12 Dec 2026: `card export --model-dir` reads what the provider serves from its status API,
    /// with the token when one is set, and tells an older provider (no list) or none apart.
    #[test]
    fn the_served_models_come_from_the_provider_status() {
        let ok = |body: &str| format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = l.local_addr().unwrap().to_string();
        let head = answer_once(l, ok(r#"{"share_mode":"list","shared_models":[],"announced_models":[],"served_models":["a","b"]}"#));
        assert_eq!(served_models_at(&base, Some("t0k")), Ok(vec!["a".to_string(), "b".to_string()]));
        let head = head.join().unwrap();
        assert!(head.starts_with("GET /status/share "), "{head}");
        assert!(head.to_ascii_lowercase().contains("authorization: bearer t0k"), "{head}");

        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = l.local_addr().unwrap().to_string();
        let h = answer_once(l, ok(r#"{"share_mode":"list","shared_models":[],"announced_models":[]}"#));
        assert!(served_models_at(&base, None).unwrap_err().contains("older than this program"));
        h.join().unwrap();

        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = l.local_addr().unwrap().to_string();
        let h = answer_once(l, "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".into());
        assert!(served_models_at(&base, None).unwrap_err().contains("OPENHYDRA_STATUS_TOKEN"));
        h.join().unwrap();

        // Nobody listening, and never off this machine.
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
        assert!(served_models_at(&free, None).unwrap_err().contains("no provider answers"));
        assert!(served_models_at("evil.example:9464", Some("t")).unwrap_err().contains("loopback"));
    }
    use std::io::{Read, Write};

    /// Adversarial review 29 Nov: `localhost` is never looked up (DNS could send the token off the
    /// machine): it is tried as 127.0.0.1, then [::1].
    #[test]
    fn localhost_is_mapped_to_loopback_not_resolved() {
        let targets = |s: &str| control_targets(&control_url(s, "announce").unwrap()).iter().map(|u| u.to_string()).collect::<Vec<_>>();
        assert_eq!(
            targets("localhost:9465"),
            ["http://127.0.0.1:9465/control/announce", "http://[::1]:9465/control/announce"]
        );
        assert_eq!(targets("http://LocalHost:1/"), ["http://127.0.0.1:1/control/announce", "http://[::1]:1/control/announce"]);
        assert_eq!(targets("127.0.0.1:9464"), ["http://127.0.0.1:9464/control/announce"]);
        assert_eq!(targets("[::1]:9464"), ["http://[::1]:9464/control/announce"]);
    }

    /// One HTTP exchange on `listener`: reads the request head, answers `reply`; the head read.
    fn answer_once(listener: std::net::TcpListener, reply: String) -> std::thread::JoinHandle<String> {
        std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") && s.read(&mut byte).unwrap() == 1 {
                head.push(byte[0]);
            }
            s.write_all(reply.as_bytes()).unwrap();
            String::from_utf8_lossy(&head).into_owned()
        })
    }

    /// Adversarial review 29 Nov: a redirect from whatever answers on the status port is not
    /// followed, so the request and its token go nowhere else.
    #[test]
    fn a_redirect_is_not_followed() {
        let elsewhere = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let elsewhere_port = elsewhere.local_addr().unwrap().port();
        elsewhere.set_nonblocking(true).unwrap();
        let first = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("localhost:{}", first.local_addr().unwrap().port());
        let served = answer_once(
            first,
            format!("HTTP/1.1 307 Temporary Redirect\r\nLocation: http://127.0.0.1:{elsewhere_port}/control/announce\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"),
        );
        let err = send_control(&base, "announce", "s3cret").unwrap_err();
        assert!(err.contains("307"), "{err}");
        // `localhost` reached the 127.0.0.1 listener, with the token.
        let head = served.join().unwrap();
        assert!(head.starts_with("POST /control/announce HTTP/1.1\r\n"), "{head}");
        assert!(head.to_ascii_lowercase().contains("authorization: bearer s3cret"), "{head}");
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(elsewhere.accept().is_err(), "the redirect was followed");
    }

    #[test]
    fn control_url_takes_loopback_only() {
        let ok = |s: &str| control_url(s, "announce").map(|u| u.to_string());
        assert_eq!(ok("127.0.0.1:9464").unwrap(), "http://127.0.0.1:9464/control/announce");
        assert_eq!(ok("http://127.0.0.1:9464/").unwrap(), "http://127.0.0.1:9464/control/announce");
        assert_eq!(ok("[::1]:9464").unwrap(), "http://[::1]:9464/control/announce", "IPv6 loopback was refused before");
        assert_eq!(ok("localhost:9465").unwrap(), "http://localhost:9465/control/announce");
        assert_eq!(ok("LOCALHOST:9465").unwrap(), "http://localhost:9465/control/announce");
        assert_eq!(ok("127.8.9.10:1").unwrap(), "http://127.8.9.10:1/control/announce");
        // Whatever path or query was given, the request goes to the control path.
        assert_eq!(ok("http://127.0.0.1:9464/status?x=1#f").unwrap(), "http://127.0.0.1:9464/control/announce");
    }

    #[test]
    fn control_url_refuses_bypasses_and_other_hosts() {
        for bad in [
            // The review's bypass: user `127.0.0.1`, password `9464`, host evil.example.
            "127.0.0.1:9464@evil.example",
            "http://127.0.0.1:9464@evil.example/",
            "http://127.0.0.1@evil.example:9464",
            // User info on a loopback host: refused too, so no reader can mistake the host.
            "http://user:pw@127.0.0.1:9464",
            "http://user@localhost:9464",
            // Not loopback.
            "evil.example:9464",
            "10.0.0.5:9464",
            "0.0.0.0:9464",
            "[::]:9464",
            "[2001:db8::1]:9464",
            "localhost.evil.example:9464",
            "127.0.0.1.evil.example:9464",
            // Other schemes: the token is meant for this plain-HTTP loopback endpoint only.
            "https://127.0.0.1:9464",
            "ftp://127.0.0.1:9464",
            "file:///etc/passwd",
            // Unparseable.
            "",
            "http://",
        ] {
            assert!(control_url(bad, "announce").is_err(), "{bad:?} must be refused");
        }
    }

    #[test]
    fn control_token_must_be_set_and_non_empty() {
        assert_eq!(control_token("announce", Some("s3cret".into())).unwrap(), "s3cret");
        let empty = control_token("announce", Some(String::new())).unwrap_err();
        assert!(empty.contains("empty"), "{empty}");
        assert!(control_token("announce", Some("  ".into())).unwrap_err().contains("empty"));
        assert!(control_token("refresh", None).unwrap_err().contains("set OPENHYDRA_STATUS_TOKEN"));
    }
}

/// `probe`: run [`openhydra_agent::probe`] on the started node, print its JSON report, and exit 1
/// when it found problems.
fn probe(net: NetworkHandle, args: ProbeArgs) -> Result<(), String> {
    use openhydra_agent::{probe, seed_list, tokenizer_index};
    if ALLOW_SWARM_PEERS.load(std::sync::atomic::Ordering::SeqCst) {
        eprintln!("openhydra-agent: --allow-swarm-peers names no peers for a probe: it reaches only the --bootstrap peers (and --allow-peers-file)");
    }
    if !openhydra_agent::registry_client::registry_url_allowed(&args.seed_list_url) {
        return Err(format!("--seed-list-url {}: HTTPS, or http:// to localhost", args.seed_list_url));
    }
    // No cache: each probe judges what the CDN serves now.
    let store = std::sync::Arc::new(seed_list::SeedStore::new(tokenizer_index::PINNED_INDEX_KEY, &args.seed_list_url, None));
    let client = openhydra_agent::hf_tokenizer::download_client()?;
    let opts = probe::ProbeOptions {
        settle: std::time::Duration::from_secs(args.settle_secs),
        observe: std::time::Duration::from_secs(args.observe_secs),
        expect_seeds: args.expect_seeds,
        test_request: !args.no_test_request,
        count_models: args.count_models,
    };
    let report = probe::run(net, store, &client, &opts)?;
    println!("{}", serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?);
    if report.problems.is_empty() {
        Ok(())
    } else {
        std::process::exit(1)
    }
}

/// W4: the signed tokenizer index (built-in copy, the last one fetched, refreshed daily) and the
/// Hugging Face tokenizers it names, downloaded on first use unless `--no-tokenizer-downloads`.
fn hf_tokenizers(index_url: &str, hf_base: &str, downloads: bool) -> Result<Option<std::sync::Arc<openhydra_agent::hf_tokenizer::HfTokenizers>>, String> {
    use openhydra_agent::{hf_tokenizer, tokenizer_index};
    let fetch_index = index_url != "off";
    if fetch_index && !openhydra_agent::registry_client::registry_url_allowed(index_url) {
        return Err(format!("--tokenizer-index-url {index_url}: HTTPS, or http:// to localhost"));
    }
    if !openhydra_agent::registry_client::registry_url_allowed(hf_base) {
        return Err(format!("--tokenizer-hf-base {hf_base}: HTTPS, or http:// to localhost"));
    }
    let dir = tokenizer_index::openhydra_dir();
    let store = std::sync::Arc::new(tokenizer_index::IndexStore::new(
        tokenizer_index::bundled(),
        tokenizer_index::PINNED_INDEX_KEY,
        index_url,
        Some(dir.join("tokenizer-index.json")),
    ));
    let client = hf_tokenizer::download_client()?;
    if fetch_index {
        store.spawn_refresher(client.clone());
    }
    let downloads = downloads.then_some(client);
    let index = store.current();
    eprintln!(
        "openhydra-agent: checking billed tokens with Hugging Face tokenizers ({} models in index #{}{})",
        index.models.len(),
        index.sequence,
        if downloads.is_some() { "; downloaded from huggingface.co on first use" } else { "; cached ones only" },
    );
    Ok(Some(std::sync::Arc::new(hf_tokenizer::HfTokenizers::new(
        store,
        hf_tokenizer::HfTokenizers::default_dir(),
        hf_base,
        downloads,
    ))))
}

fn main() {
    // N12 (review 24 Dec): the RPC list (it can hold an endpoint's key) is taken out of this
    // process's environment first thing, before any thread starts, so nothing it runs inherits it.
    take_channel_rpc_env();
    // PQC0.2: keep secret key material off disk (core dumps / swap) before anything
    // loads or generates the identity key. Best-effort; never fails startup.
    openhydra_agent::harden_process();
    if let Err(e) = run() {
        // An engine started for a provider that then failed (it never answered, say) isn't left behind.
        stop_engines_we_started();
        eprintln!("openhydra-agent: {e}");
        // Another program holds an address it needs: said in a way the app reads without the
        // system's wording (see `openhydra_agent::addr_in_use`).
        // Or its engine needs the person first (a stopped system service, Linux): said the same way
        // (see `openhydra_agent::engine_service::NotStarted`), so the app shows why on its Share screen.
        let (marker, code) = failure_exit(openhydra_agent::addr_in_use::noted().or_else(openhydra_network::transport::address_taken), openhydra_agent::engine_service::noted());
        if let Some(line) = marker {
            eprintln!("{line}");
        }
        std::process::exit(code);
    }
}

/// How a failed run ends: the marker line the app reads (if any) and the exit status. A taken
/// address comes first (it is what the run failed on: nothing else ran after it), then an engine
/// that needs the person, else 1.
fn failure_exit(addr_in_use: Option<&str>, not_started: Option<&openhydra_agent::engine_service::NotStarted>) -> (Option<String>, i32) {
    if let Some(addr) = addr_in_use {
        return (Some(format!("{}{addr}", openhydra_agent::addr_in_use::MARKER)), openhydra_agent::addr_in_use::EXIT_CODE);
    }
    if let Some(why) = not_started {
        return (Some(why.line()), openhydra_agent::engine_service::EXIT_CODE);
    }
    (None, 1)
}

/// If `OH_PROFILE_SECS` is set (and built with `--features profiling`), sample the whole
/// process for that many seconds and write an SVG flamegraph to `/tmp/oh_flame.svg`. The
/// guard samples all threads via SIGPROF (no kernel perf), so it works in containers.
#[cfg(feature = "profiling")]
fn start_profiler_if_requested() {
    let secs = match std::env::var("OH_PROFILE_SECS").ok().and_then(|s| s.parse::<u64>().ok()) {
        Some(s) => s,
        None => return,
    };
    let guard = match pprof::ProfilerGuardBuilder::default()
        .frequency(997)
        .blocklist(&["libc", "libgcc", "pthread", "vdso"])
        .build()
    {
        Ok(g) => g,
        Err(e) => {
            eprintln!("openhydra-agent: profiler failed to start: {e}");
            return;
        }
    };
    eprintln!("openhydra-agent: profiling {secs}s → /tmp/oh_flame.svg");
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(secs));
        match guard.report().build() {
            Ok(report) => match std::fs::File::create("/tmp/oh_flame.svg") {
                Ok(f) => {
                    let _ = report.flamegraph(f);
                    eprintln!("openhydra-agent: wrote /tmp/oh_flame.svg");
                }
                Err(e) => eprintln!("openhydra-agent: flamegraph file error: {e}"),
            },
            Err(e) => eprintln!("openhydra-agent: profiler report failed: {e}"),
        }
    });
}

#[cfg(not(feature = "profiling"))]
fn start_profiler_if_requested() {}

fn run() -> Result<(), String> {
    // Surface the network crate's `tracing` events under `RUST_LOG` (default: warnings) and,
    // with `--features otel` + `OTEL_EXPORTER_OTLP_ENDPOINT`, export request spans over OTLP.
    openhydra_agent::telemetry::init();
    start_profiler_if_requested();
    run_cli(Cli::parse())
}

/// [`run`] for parsed arguments (tests run command lines through it).
fn run_cli(cli: Cli) -> Result<(), String> {
    // Roles that need no swarm are handled (and returned) before starting the network:
    //  • `peer-id` (#7) resolves the identity's libp2p PeerId so the desktop can wire
    //    `serve --self-provider <id>` for the self-serve credit skip.
    //  • `launch` just execs a coding tool wired to the local gateway.
    //  • `connect` writes an OpenHydra block into a coding tool's config file and exits.
    let role = match cli.role {
        Role::Announce(args) => return control(args, "announce", "127.0.0.1:9464"),
        Role::Refresh(args) => return control(args, "refresh", "127.0.0.1:9465"),
        Role::Pause(args) => return pause(args),
        Role::Schedule(args) => return schedule_cmd(args),
        Role::Resume(args) => return control(args, "resume", "127.0.0.1:9464"),
        Role::PeerId => {
            let config = cli.node.into_config(false);
            let id = openhydra_network::identity::Identity::load_or_create(&config.identity_path)
                .map_err(|e| format!("load identity: {e}"))?;
            println!("{}", id.libp2p_peer_id);
            return Ok(());
        }
        Role::Launch(args) => return launch::run(args),
        Role::Connect(args) => return connect_cli::run(args),
        Role::Disconnect(args) => return connect_cli::run_disconnect(args),
        Role::Refbuild(args) => return refbuild::run(args),
        Role::Registry(args) => return registry_cli::run(args),
        Role::CheckBootstraps(args) => return check_bootstraps(args, cli.node.private_network_key_file.as_deref()),
        Role::NetworkKey(args) => {
            let fingerprint = write_network_key(&args.out)?;
            println!("private network key written to {} (fingerprint {fingerprint})", args.out.display());
            println!("Copy it to every node of the deployment and run each with --private-network-key-file.");
            return Ok(());
        }
        Role::Card(args) => {
            // `card export` / `card verify`. No swarm, no node.
            let config = cli.node.into_config(false);
            let now_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            match args.action {
                CardAction::Export(a) => {
                    let built_in = match &a.model_dir {
                        None => Vec::new(),
                        #[cfg(all(feature = "mlx-swift", target_os = "macos", target_arch = "aarch64"))]
                        Some(dir) => vec![openhydra_agent::adapters::mlx_swift::MlxSwiftAdapter::describe(
                            dir,
                            a.model_name.as_deref(),
                        )
                        .map_err(|e| format!("built-in engine model: {e}"))?],
                        #[cfg(not(all(feature = "mlx-swift", target_os = "macos", target_arch = "aarch64")))]
                        Some(_) => return Err("--model-dir is for the built-in Mac engine, which this build doesn't include".into()),
                    };
                    // The built-in engine runs inside its provider, where nothing can detect it: the
                    // card's name is checked against what that provider says it serves (12 Dec 2026).
                    if !built_in.is_empty() {
                        let base = a.status_url.clone().unwrap_or_else(|| "127.0.0.1:9464".to_string());
                        let served = served_models_at(&base, std::env::var("OPENHYDRA_STATUS_TOKEN").ok().as_deref());
                        for m in &built_in {
                            openhydra_agent::cards::check_built_in_served(m, &served)?;
                        }
                    }
                    let rate = match (&a.rate_in, &a.rate_out) {
                        (Some(i), Some(o)) => Some(openhydra_agent::prices::Price {
                            in_micros: openhydra_agent::prices::parse_usdc(i).map_err(|e| format!("--rate-in: {e}"))?,
                            out_micros: openhydra_agent::prices::parse_usdc(o).map_err(|e| format!("--rate-out: {e}"))?,
                        }),
                        _ => None,
                    };
                    let holder = a.holder.then(|| {
                        let made_cards = a.made_cards_file.clone().unwrap_or_else(default_made_cards_file);
                        let links_key = a.card_links_key.clone().unwrap_or_else(|| openhydra_agent::made_cards::links_key_path(&made_cards));
                        openhydra_agent::cards::HolderExport { made_cards, links_key }
                    });
                    let source = match (&a.source, a.no_source) {
                        (Some(l), _) => openhydra_agent::cards::SourceArg::Given(l.trim().to_string()),
                        (None, true) => openhydra_agent::cards::SourceArg::Omit,
                        // A typed link wins; else the one found on this computer (never a guess).
                        (None, false) => openhydra_agent::cards::SourceArg::PolicyOrFound(openhydra_agent::model_source::found_link(&a.model, a.engine_kind.as_deref())),
                    };
                    let out = openhydra_agent::cards::run_export_card(
                        &a.model,
                        a.share_policy_file,
                        a.ttl_secs,
                        a.pricing.into(),
                        a.region,
                        &config.identity_path,
                        now_ms,
                        a.swarm,
                        a.swarms_dir,
                        built_in,
                        rate,
                        holder,
                        source,
                    )?;
                    if let Some(path) = &a.out {
                        let link = openhydra_network::card::CardLink::from_magnet(&out.magnet).map_err(|e| e.to_string())?;
                        let written = openhydra_agent::cards::write_card_link_file(path, &link, a.force, now_ms)?;
                        eprintln!("openhydra-agent: card saved to {}", written.display());
                        println!("{}", out.magnet);
                        if let Some(s) = &out.summary {
                            println!("{s}");
                        }
                    } else {
                        println!(
                            "{}",
                            serde_json::to_string(&out).map_err(|e| format!("serialize card: {e}"))?
                        );
                    }
                }
                CardAction::Verify(a) => {
                    let input = match (a.magnet, a.file) {
                        (Some(m), _) => m,
                        (None, Some(f)) => std::fs::read_to_string(&f)
                            .map_err(|e| format!("read {}: {e}", f.display()))?,
                        (None, None) => {
                            use std::io::Read;
                            let mut s = String::new();
                            std::io::stdin()
                                .read_to_string(&mut s)
                                .map_err(|e| format!("read stdin: {e}"))?;
                            s
                        }
                    };
                    let (v, key) = openhydra_agent::cards::parse_link_and_verify(&input, now_ms)?;
                    println!(
                        "OK: model {:?} served by {} (openhydra id {}), expires {}{}{}",
                        v.card.model_id,
                        v.card.libp2p_peer_id,
                        v.card.openhydra_peer_id,
                        v.card.expires_at,
                        openhydra_agent::cards::stated_price_words(&v.card),
                        openhydra_agent::cards::card_reach_words(&v.card, key)
                    );
                }
                CardAction::Fallback(a) => {
                    let choice = match &a.set {
                        Some(v) => Some(openhydra_agent::cards::CardFallback::parse(v).ok_or_else(|| {
                            format!("--set {v:?}: expected ask, same-version or never")
                        })?),
                        None => None,
                    };
                    let path = a.cards_file.unwrap_or_else(default_cards_file);
                    let prefs = openhydra_agent::cards::set_card_fallback(&path, a.model.trim(), choice)?;
                    match choice {
                        Some(c) => println!("{}: fallback {}", a.model.trim(), c.as_str()),
                        None => println!("{}: fallback back to the default (same-version)", a.model.trim()),
                    }
                    eprintln!("openhydra-agent: {} saved choice(s) in {}", prefs.fallback.len(), openhydra_agent::cards::prefs_path(&path).display());
                }
                CardAction::Link(a) => {
                    let made_cards = a.made_cards_file.unwrap_or_else(default_made_cards_file);
                    let links_key = a.card_links_key.unwrap_or_else(|| openhydra_agent::made_cards::links_key_path(&made_cards));
                    let link = openhydra_agent::made_cards::holder_link(&made_cards, &links_key, &a.id, None, now_ms)?;
                    eprintln!("openhydra-agent: this link is a key: anyone who has it can use {:?} until the card expires or you cancel it", link.card.model_id);
                    println!("{}", link.to_magnet().map_err(|e| e.to_string())?);
                }
                CardAction::Summary(a) => {
                    let input = match (a.magnet, a.file) {
                        (Some(m), _) => m,
                        (None, Some(f)) => std::fs::read_to_string(&f).map_err(|e| format!("read {}: {e}", f.display()))?,
                        (None, None) => return Err("give the card with --file or --magnet".into()),
                    };
                    // Never trust a card for this: it must check out, whatever its expiry.
                    let link = openhydra_network::card::CardLink::parse(&input).map_err(|e| e.to_string())?;
                    openhydra_network::card::verify_card(&link.card, link.card.expires_at.saturating_sub(1)).map_err(|e| e.to_string())?;
                    let id = openhydra_network::identity::Identity::load_or_create(&config.identity_path).map_err(|e| format!("load identity: {e}"))?;
                    let summary = match a.maker {
                        Some(m) => {
                            if !openhydra_network::card_summary::maker_ok(m.trim()) {
                                return Err("--maker must be a Hugging Face organisation name (letters, digits, '.', '_', '-'; at most 64)".into());
                            }
                            if id.keypair.public().try_into_ed25519().map(|k| hex::encode(k.to_bytes())).ok().as_deref() != Some(link.card.public_key.as_str()) {
                                return Err("This card wasn't made with this computer's key, so it can't have a preview.".into());
                            }
                            openhydra_network::card_summary::sign_summary(&link.card, m.trim(), &id.keypair).map_err(|e| e.to_string())?
                        }
                        None => openhydra_agent::cards::make_summary(&link.card, &id)?,
                    };
                    println!("{summary}");
                }
                CardAction::Cancel(a) => {
                    let made_cards = a.made_cards_file.unwrap_or_else(default_made_cards_file);
                    let (_, model) = openhydra_agent::made_cards::cancel(&made_cards, &a.id, None, now_ms)?;
                    println!("Cancelled card {} for {model:?}. Anyone using it is refused from now on.", a.id.trim().chars().take(8).collect::<String>().to_ascii_lowercase());
                }
                CardAction::Import(a) => {
                    let input = match (a.magnet, a.file) {
                        (Some(m), _) => m,
                        (None, Some(f)) => std::fs::read_to_string(&f)
                            .map_err(|e| format!("read {}: {e}", f.display()))?,
                        (None, None) => {
                            use std::io::Read;
                            let mut s = String::new();
                            std::io::stdin()
                                .read_to_string(&mut s)
                                .map_err(|e| format!("read stdin: {e}"))?;
                            s
                        }
                    };
                    let link = openhydra_network::card::CardLink::parse(&input).map_err(|e| e.to_string())?;
                    let path = a.cards_file.unwrap_or_else(default_cards_file);
                    if let Some(parent) = path.parent() {
                        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
                    }
                    openhydra_agent::cards::add_card_link(&path, &link, now_ms)?;
                    let v = openhydra_network::card::VerifiedCard { card: link.card.clone() };
                    let private = if v.card.is_holder() {
                        " (works as a key: its key is kept beside the cards file, readable by you only)"
                    } else if v.card.swarm_public_key.is_empty() {
                        ""
                    } else {
                        " (private: needs a credential for its swarm)"
                    };
                    println!(
                        "imported model {:?} served by {} into {}{private}",
                        v.card.model_id,
                        v.card.libp2p_peer_id,
                        path.display()
                    );
                }
            }
            return Ok(());
        }
        Role::Swarm(args) => {
            let now_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            // Resolve `--swarms-dir`, defaulting to `~/.openhydra/swarms`.
            let resolve_dir = |d: Option<std::path::PathBuf>| -> std::path::PathBuf {
                d.unwrap_or_else(|| {
                    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
                    std::path::PathBuf::from(home).join(".openhydra").join("swarms")
                })
            };
            // Keep the whole config: most swarm actions are offline (identity only), but `remote-scope`
            // needs the bootstrap peers to start a live node and dial the rig (the only one that uses
            // the signed bootstrap list).
            let starts_node = matches!(args.action, SwarmAction::RemoteScope(_));
            let config = cli.node.into_config(starts_node);
            let identity_path = config.identity_path.clone();
            match args.action {
                SwarmAction::Create(a) => {
                    let v = openhydra_agent::swarms::create_swarm(
                        &resolve_dir(a.dir.swarms_dir),
                        a.label.trim(),
                        now_ms,
                    )?;
                    println!("{}", serde_json::to_string(&v).map_err(|e| format!("serialize: {e}"))?);
                }
                SwarmAction::Request(a) => {
                    let out = openhydra_agent::swarms::enroll_request_at(
                        &identity_path,
                        a.swarm.as_deref().unwrap_or("").trim(),
                        a.label.trim(),
                        now_ms,
                    )?;
                    // Print just the magnet on stdout (easy to capture over ssh); the request JSON is
                    // in the magnet.
                    println!("{}", out.magnet);
                }
                SwarmAction::RequestBundle(a) => {
                    let (bundle, code) = request_bundle_from(&a, now_ms)?;
                    eprintln!("openhydra-agent: device code {code} (read it out to the owner)");
                    println!("{bundle}");
                }
                SwarmAction::Approve(a) if openhydra_agent::swarms::is_request_bundle(&a.request) => {
                    // Fix plan H (H3): a bundled request code: each key within its role and the grant;
                    // one pass code printed back.
                    use openhydra_network::membership::{CAP_CONTROL, CAP_PROVIDE, CAP_SERVE};
                    let mask = match a.grant.trim().to_lowercase().as_str() {
                        "serve" | "consume" => CAP_SERVE,
                        "member" | "" => CAP_SERVE | CAP_PROVIDE,
                        "provide" => CAP_PROVIDE,
                        "control" => CAP_CONTROL,
                        "both" => CAP_SERVE | CAP_CONTROL,
                        "all" => CAP_SERVE | CAP_PROVIDE | CAP_CONTROL,
                        other => return Err(format!("invalid --grant '{other}' (expected member|consume|provide|control|both|all)")),
                    };
                    // Third review (L4): the code and roles shown first, checked against the one the
                    // member read out, or confirmed at a terminal.
                    let pv = openhydra_agent::swarms::preview_request_code(a.request.trim())?;
                    eprintln!("openhydra-agent: request code from {:?}: roles {}", pv.label, pv.roles.join(", "));
                    eprintln!("openhydra-agent: device code: {}", pv.code);
                    match a.expect_code.as_deref() {
                        Some(want) if !openhydra_agent::swarms::codes_match(want, &pv.code) => {
                            return Err(format!("the device code is {}, not {want}: not approved", pv.code));
                        }
                        Some(_) => {}
                        None if std::io::IsTerminal::is_terminal(&std::io::stdin()) => {
                            eprint!("Approve only if it matches the code they read to you. Approve? [y/N] ");
                            let mut answer = String::new();
                            std::io::stdin().read_line(&mut answer).map_err(|e| e.to_string())?;
                            if !matches!(answer.trim().to_lowercase().as_str(), "y" | "yes") {
                                return Err("not approved".into());
                            }
                        }
                        None => eprintln!("openhydra-agent: warning: approving without checking the device code (pass --expect-code \"<code>\")"),
                    }
                    let out = openhydra_agent::swarms::approve_request_bundle(&resolve_dir(a.dir.swarms_dir), a.swarm.trim(), a.request.trim(), a.label.trim(), a.ttl_secs, mask, None, now_ms)?;
                    let roles: Vec<&str> = out.passes.iter().map(|(r, _)| r.as_str()).collect();
                    eprintln!("openhydra-agent: issued passes for {}", roles.join(", "));
                    println!("{}", out.bundle);
                }
                SwarmAction::Approve(a) => {
                    use openhydra_network::membership::{CAP_CONTROL, CAP_SERVE};
                    // Map the grant to a single capability — control credentials are CONTROL-only (bound
                    // to the member's control key), serve credentials are SERVE-only. "Both" is two
                    // approvals, one per key (see --grant help), so it is not a single grant here.
                    let (caps, kind) = match a.grant.trim().to_lowercase().as_str() {
                        "serve" | "consume" => (CAP_SERVE, "consume"),
                        "member" | "" => (CAP_SERVE | openhydra_network::membership::CAP_PROVIDE, "member (consume + provide)"),
                        "provide" => (openhydra_network::membership::CAP_PROVIDE, "provide"),
                        "control" => (CAP_CONTROL, "control"),
                        "both" => {
                            return Err("--grant both is two approvals: run `swarm approve --grant \
                                        serve` on the member's consume request and `--grant control` \
                                        on their control request (each binds a different key)"
                                .to_string())
                        }
                        other => {
                            return Err(format!("invalid --grant '{other}' (expected member|consume|provide|control)"))
                        }
                    };
                    // Third review (L2): a bare code gets a bundle's checks (removed key, turned down,
                    // too old, dated ahead).
                    let out = openhydra_agent::swarms::approve_request_codes(
                        &resolve_dir(a.dir.swarms_dir),
                        a.swarm.trim(),
                        &[(a.request.trim().to_string(), caps)],
                        a.label.trim(),
                        a.ttl_secs,
                        None,
                        now_ms,
                    )?
                    .remove(0);
                    eprintln!("openhydra-agent: issued a {kind} credential");
                    println!("{}", out.magnet);
                }
                SwarmAction::Accept(a) if openhydra_agent::swarms::is_pass_bundle(&a.credential) => {
                    // Fix plan H (H3): a pass bundle: this node has one identity, so it takes the
                    // pass bound to it (each pass binds its own key; the others are for other keys).
                    let id = openhydra_network::identity::Identity::load_or_create(&identity_path).map_err(|e| format!("load identity: {e}"))?;
                    let mine = openhydra_network::membership::keypair_public_hex(&id.keypair).map_err(|e| e.to_string())?;
                    let b = openhydra_network::swarm_enroll::PassBundle::from_magnet(a.credential.trim()).map_err(|e| e.to_string())?;
                    let code = b
                        .single_codes()
                        .map_err(|e| e.to_string())?
                        .into_iter()
                        .zip(&b.passes)
                        .find(|(_, p)| p.credential.member_public_key.eq_ignore_ascii_case(&mine))
                        .map(|((_, c), _)| c)
                        .ok_or("no pass in this code is for this node's key")?;
                    let v = openhydra_agent::swarms::accept_credential_at(&resolve_dir(a.dir.swarms_dir), &identity_path, &code, a.label.trim(), now_ms)?;
                    println!("{}", serde_json::to_string(&v).map_err(|e| format!("serialize: {e}"))?);
                }
                SwarmAction::Accept(a) => {
                    let v = openhydra_agent::swarms::accept_credential_at(
                        &resolve_dir(a.dir.swarms_dir),
                        &identity_path,
                        a.credential.trim(),
                        a.label.trim(),
                        now_ms,
                    )?;
                    println!("{}", serde_json::to_string(&v).map_err(|e| format!("serialize: {e}"))?);
                }
                SwarmAction::List(a) => {
                    let v = openhydra_agent::swarms::list_swarms(&resolve_dir(a.swarms_dir))?;
                    println!("{}", serde_json::to_string(&v).map_err(|e| format!("serialize: {e}"))?);
                }
                SwarmAction::Revoke(a) => {
                    openhydra_agent::swarms::revoke_member(
                        &resolve_dir(a.dir.swarms_dir),
                        a.swarm.trim(),
                        a.member.trim(),
                    )?;
                    println!("revoked {}", a.member.trim());
                }
                SwarmAction::Leave(a) => {
                    let dir = resolve_dir(a.dir.swarms_dir);
                    let pk = a.swarm.trim();
                    match openhydra_agent::swarms::read_swarm(&dir, pk)? {
                        None => return Err(format!("no swarm {pk} in {}", dir.display())),
                        Some(rec) if rec.role == openhydra_agent::swarms::SwarmRole::Owner => {
                            return Err(format!(
                                "you own swarm {pk}, so you can't leave it: `swarm forget --swarm {pk} --yes` deletes \
                                 it (and ends every member's access)"
                            ))
                        }
                        Some(_) => {}
                    }
                    openhydra_agent::swarms::forget_swarm(&dir, pk)?;
                    println!("left swarm {pk}: this node's credential for it is deleted");
                }
                SwarmAction::Forget(a) => {
                    let dir = resolve_dir(a.dir.swarms_dir);
                    let pk = a.swarm.trim();
                    let owned = match openhydra_agent::swarms::read_swarm(&dir, pk)? {
                        None => return Err(format!("no swarm {pk} in {}", dir.display()).into()),
                        Some(rec) if rec.role == openhydra_agent::swarms::SwarmRole::Owner && !a.yes => {
                            return Err(format!(
                                "you own swarm {pk}: forgetting it deletes its group key and ends every member's \
                                 access; run again with --yes to do that"
                            )
                            .into())
                        }
                        Some(rec) => rec.role == openhydra_agent::swarms::SwarmRole::Owner,
                    };
                    openhydra_agent::swarms::forget_swarm(&dir, pk)?;
                    println!("forgot swarm {pk}");
                    if owned {
                        // A model bound to it stays bound (dropping the binding could open the model
                        // to every swarm): say which, so the user isn't left wondering why nobody can
                        // use them.
                        let key = pk.to_ascii_lowercase();
                        let bound: Vec<String> = a
                            .share_policy_file
                            .as_deref()
                            .and_then(|p| match openhydra_agent::share_policy::SharePolicy::load(p) {
                                Ok(policy) => Some(policy),
                                Err(e) => {
                                    eprintln!("openhydra-agent: --share-policy-file {}: {e}; can't say which models are still bound", p.display());
                                    None
                                }
                            })
                            .map(|p| p.swarms.iter().filter(|(_, s)| s.contains(&key)).map(|(m, _)| m.clone()).collect())
                            .unwrap_or_default();
                        if !bound.is_empty() {
                            eprintln!(
                                "openhydra-agent: still bound to the forgotten swarm (served to nobody through it until you change \
                                 their swarms): {}",
                                bound.join(", ")
                            );
                        } else if a.share_policy_file.is_none() {
                            eprintln!(
                                "openhydra-agent: a model bound to this swarm stays bound to it, and is served to nobody through it, \
                                 until you change its swarms (pass --share-policy-file to list them)"
                            );
                        }
                    }
                }
                SwarmAction::Invite(a) => {
                    let owner = match a.owner_peer {
                        Some(p) => p,
                        None => openhydra_network::identity::Identity::load_or_create(&identity_path).map_err(|e| format!("load identity: {e}"))?.libp2p_peer_id.to_string(),
                    };
                    let magnet = openhydra_agent::swarms::create_invite(
                        &resolve_dir(a.dir.swarms_dir),
                        a.swarm.trim(),
                        &owner,
                        &a.addrs,
                        a.ttl_hours.saturating_mul(3_600_000),
                        a.auto_approve,
                        grant_caps(&a.grant)?,
                        0,
                        if a.auto_approve { a.max_uses } else { 0 },
                        now_ms,
                    )?;
                    println!("{magnet}");
                }
                SwarmAction::Join(a) => {
                    let consumer = openhydra_network::identity::Identity::load_or_create(&identity_path).map_err(|e| format!("load identity: {e}"))?;
                    let provider = match a.provider_identity {
                        Some(p) => Some(openhydra_network::identity::Identity::load_or_create(&p).map_err(|e| format!("load provider identity: {e}"))?),
                        None => None,
                    };
                    let v = openhydra_agent::swarms::request_join(&resolve_dir(a.dir.swarms_dir), a.invite.trim(), &consumer, provider.as_ref(), None, a.label.trim(), now_ms)?;
                    eprintln!("openhydra-agent: join saved; this node's running agent sends it to the owner until they answer");
                    println!("{}", serde_json::to_string(&v).map_err(|e| format!("serialize: {e}"))?);
                }
                SwarmAction::Pending(a) => {
                    let rec = openhydra_agent::swarms::read_swarm(&resolve_dir(a.dir.swarms_dir), a.swarm.trim())?.ok_or("no such swarm here")?;
                    println!("{}", serde_json::to_string(&rec.to_view().pending).map_err(|e| format!("serialize: {e}"))?);
                }
                SwarmAction::ApprovePending(a) => {
                    let caps = a.grant.as_deref().map(grant_caps).transpose()?;
                    openhydra_agent::swarms::approve_pending(&resolve_dir(a.dir.swarms_dir), a.swarm.trim(), a.member.trim(), caps, a.ttl_secs, now_ms)?;
                    eprintln!("openhydra-agent: approved; the member's node collects it on its next ask");
                }
                SwarmAction::Deny(a) => {
                    openhydra_agent::swarms::deny_pending(&resolve_dir(a.dir.swarms_dir), a.swarm.trim(), a.member.trim())?;
                }
                SwarmAction::Keyset(a) => {
                    let v = openhydra_agent::swarms::change_keyset(
                        &resolve_dir(a.dir.swarms_dir),
                        a.swarm.trim(),
                        a.add_issuer_days,
                        a.retire_issuer.as_deref(),
                        a.revoke_issuer.as_deref(),
                        a.min_schema,
                        now_ms,
                    )?;
                    eprintln!("openhydra-agent: key set version {v} signed; members get it with the swarm's blobs");
                }
                SwarmAction::RotateRoot(a) => {
                    let root = openhydra_agent::swarms::rotate_root(&resolve_dir(a.dir.swarms_dir), a.swarm.trim(), now_ms)?;
                    eprintln!("openhydra-agent: the swarm's root is now {root}; members get the hand-over with the swarm's blobs and renew");
                }
                SwarmAction::Backup(a) => {
                    let pass = std::env::var(&a.passphrase_env).map_err(|_| format!("set the passphrase in the environment variable {}", a.passphrase_env))?;
                    let text = openhydra_agent::swarms::export_backup(&resolve_dir(a.dir.swarms_dir), a.swarm.trim(), &pass, now_ms)?;
                    openhydra_agent::swarms::write_backup_file(&a.out, &text)?;
                    eprintln!("openhydra-agent: backed up to {} (keep the passphrase: it can't be recovered)", a.out.display());
                }
                SwarmAction::Restore(a) => {
                    let pass = std::env::var(&a.passphrase_env).map_err(|_| format!("set the passphrase in the environment variable {}", a.passphrase_env))?;
                    let text = std::fs::read_to_string(&a.file).map_err(|e| format!("read {}: {e}", a.file.display()))?;
                    let v = openhydra_agent::swarms::import_backup(&resolve_dir(a.dir.swarms_dir), &text, &pass, a.lost_machine)?;
                    eprintln!("openhydra-agent: restored; this node's running agent catches it up with the swarm before it signs anything");
                    println!("{}", serde_json::to_string(&v).map_err(|e| format!("serialize: {e}"))?);
                }
                SwarmAction::RotateSecret(a) => {
                    let epoch = openhydra_agent::swarms::rotate_secret_now(&resolve_dir(a.dir.swarms_dir), a.swarm.trim(), now_ms)?;
                    eprintln!("openhydra-agent: the swarm's secret is now at epoch {epoch}; members renew for it on their own");
                }
                SwarmAction::Catalogue(a) => {
                    let dir = resolve_dir(a.dir.swarms_dir);
                    for n in &a.ignore {
                        openhydra_agent::swarms::ignore_proposed(&dir, a.swarm.trim(), n)?;
                    }
                    if !a.add.is_empty() || !a.remove.is_empty() {
                        let add = a.add.iter().map(|s| openhydra_agent::swarms::parse_catalogue_entry(s)).collect::<Result<Vec<_>, _>>()?;
                        let v = openhydra_agent::swarms::catalogue_change(&dir, a.swarm.trim(), add, &a.remove, now_ms)?;
                        eprintln!("openhydra-agent: catalogue version {v}; members get it with the swarm's blobs");
                    }
                    let v = openhydra_agent::swarms::read_swarm(&dir, a.swarm.trim())?.ok_or("no such swarm here")?.to_view();
                    println!("{}", serde_json::json!({"catalogue": v.catalogue, "version": v.catalogue_version, "proposed": v.proposed_models}));
                }
                SwarmAction::RotateLocator(a) => {
                    openhydra_agent::swarms::rotate_locator_key(&resolve_dir(a.dir.swarms_dir), a.swarm.trim())?;
                    eprintln!("openhydra-agent: new locator key; this node's running agent publishes it, and its nodes' locators under it, within seconds");
                }
                SwarmAction::RemoteScope(a) => {
                    use openhydra_network::identity::Identity;
                    use openhydra_network::membership::CAP_CONTROL;
                    use openhydra_network::remote_control::{RemoteScopeAck, RemoteScopeSet};
                    // Validate the scope before dialing anything.
                    let scope = a.scope.trim().to_lowercase();
                    if !matches!(scope.as_str(), "global" | "private" | "device") {
                        return Err(format!(
                            "invalid --scope '{}' (expected global|private|device)",
                            a.scope
                        ));
                    }
                    let dir = resolve_dir(a.dir.swarms_dir);
                    // Load the CONTROL credential (dedicated control identity, M5). `--identity` must be
                    // the control key this credential is bound to — the rig binds it to the dialing peer.
                    let cred = openhydra_agent::swarms::control_credential_for(&dir, a.swarm.trim())?;
                    if !cred.has_capability(CAP_CONTROL) {
                        return Err("this swarm credential does not grant CAP_CONTROL — ask the \
                                    owner to approve your control device with `swarm approve --grant \
                                    control`"
                            .to_string());
                    }
                    let identity = Identity::load_or_create(&identity_path)
                        .map_err(|e| format!("load identity: {e}"))?;
                    let cmd = RemoteScopeSet::signed(
                        a.model.trim(),
                        scope.clone(),
                        now_ms,
                        cred,
                        &identity.keypair,
                    )
                    .map_err(|e| format!("sign command: {e}"))?;
                    // With `--allow-swarm-peers` this one-shot node is fenced like the others: the rig
                    // it was told to command is a peer it means to reach.
                    if ALLOW_SWARM_PEERS.load(std::sync::atomic::Ordering::SeqCst) {
                        openhydra_network::fence::set_credential_peer_ids([a.provider.trim()]);
                    }
                    // Bring up a live node and dial the rig (via relay if needed).
                    let net = NetworkHandle::start(config)?;
                    eprintln!(
                        "openhydra-agent: node up — libp2p={}; dialing rig {} to set {} -> {}",
                        net.libp2p_peer_id(),
                        a.provider.trim(),
                        a.model.trim(),
                        scope,
                    );
                    // Give the node a moment to connect to the bootstrap relay so a relayed
                    // provider is reachable before the one-shot command.
                    std::thread::sleep(std::time::Duration::from_secs(5));
                    let mut data = vec![openhydra_agent::provider::REMOTE_SCOPE_SET];
                    data.extend_from_slice(&cmd.encode());
                    let resp = net.proxy_forward_timeout(
                        a.provider.trim().to_string(),
                        data,
                        std::time::Duration::from_secs(a.timeout_secs),
                    )?;
                    match RemoteScopeAck::decode(&resp) {
                        Ok(RemoteScopeAck::Applied { model_id, scope }) => {
                            println!("applied: {model_id} -> {scope}");
                        }
                        Ok(RemoteScopeAck::Refused(reason)) => {
                            return Err(format!("rig refused: {}", openhydra_agent::serve::clean_remote_text(&reason)));
                        }
                        Err(e) => return Err(format!("unexpected reply from rig: {e}")),
                    }
                }
            }
            return Ok(());
        }
        other => other, // Provide | Serve | Probe — need the swarm
    };
    let status_bind = cli.node.status_bind.clone();
    let exit_with_parent = exit_with_parent_from_env();
    let mut config = cli.node.into_config(true);
    // The probe checks that every relay grants a reservation.
    if matches!(role, Role::Probe(_)) {
        config.reserve_relays = openhydra_network::relay::ReservePolicy::AllRelays;
        config.consumer_connection = openhydra_network::on_demand::ConsumerConnection::Held;
    }
    // A provider must be reachable whatever it shares: it reserves from start-up rather than at its
    // first global announce (a provider sharing only private or device-scoped models never makes
    // one), and it holds its connections (adversarial review 29 Nov).
    if matches!(role, Role::Provide(_)) {
        config.provides = true;
        config.consumer_connection = openhydra_network::on_demand::ConsumerConnection::Held;
    }
    let private_deployment = !openhydra_network::node::joins_public_network(&config);
    // Start the swarm first; both roles need the live node.
    let _ = IDENTITY_PATH.set(config.identity_path.clone());
    let identity_file = config.identity_path.clone();
    let net = NetworkHandle::start(config)?;
    // Fix plan I (D10): the node's key, readable by this user only (on Windows, its access list).
    if let Err(e) = openhydra_agent::file_access::restrict_to_user(&identity_file) {
        eprintln!("openhydra-agent: WARNING: {e}");
    }
    eprintln!(
        "openhydra-agent: node up — libp2p={} openhydra={}",
        net.libp2p_peer_id(),
        net.openhydra_peer_id(),
    );
    // P0 introspection: shared transfer counters + the optional read-only status endpoint.
    // The provider role writes the counters; the gateway's transfers stay zero for now
    // (its request metrics live on the Prometheus surface, #33).
    let stats = std::sync::Arc::new(TransferStats::default());
    // #19: stopped with SIGTERM or SIGINT (Ctrl-C), it tells the network it is leaving first. A
    // provider finishes the answers it is giving before that (sharing scheduler, stage 1); the
    // status API's stop does the same, for a gateway too (11 Dec 2026, second change).
    let leaving = match role {
        Role::Provide(_) => Some(Leaving { stats: std::sync::Arc::clone(&stats), gateway: false }),
        Role::Serve(_) => Some(Leaving { stats: std::sync::Arc::clone(&stats), gateway: true }),
        _ => None,
    };
    if let Some(l) = &leaving {
        spawn_exit_when_stopped(l.clone(), net.departure_handle());
    }
    spawn_departure_on_signal(net.departure_handle(), leaving.clone());
    if let Some(app) = exit_with_parent {
        spawn_exit_with_parent(app, leaving);
    }

    // Give-to-get economy (M2.2 reputation + M2.3 credit): the running role publishes a
    // fresh snapshot into this on a short interval; the status server reads it under /status.
    let economy = std::sync::Arc::new(EconomyStats::default());
    let started_at_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    if let Some(bind) = status_bind {
        let role_str = match &role {
            Role::Provide(_) => "provider",
            Role::Serve(_) => "gateway",
            Role::Probe(_) => "probe",
            _ => unreachable!("no-swarm roles return before the status server"),
        };
        let local = StatusServer {
            role: role_str,
            agent_version: env!("CARGO_PKG_VERSION"),
            libp2p_peer_id: net.libp2p_peer_id().to_string(),
            openhydra_peer_id: net.openhydra_peer_id().to_string(),
            net: net.status_client(),
            stats: std::sync::Arc::clone(&stats),
            economy: std::sync::Arc::clone(&economy),
            started_at_ms,
            token: std::env::var("OPENHYDRA_STATUS_TOKEN").ok(),
            control: (!matches!(role, Role::Probe(_))).then(|| net.control_client()),
        }
        .spawn(&bind)?;
        eprintln!("openhydra-agent: status endpoint at http://{local}/status");
    }

    match role {
        Role::Provide(args) => provide(net, stats, economy, args),
        Role::Serve(mut args) => {
            // A private deployment fetches no index from OpenHydra unless told where to.
            if args.tokenizer_index_url.is_none() && private_deployment {
                args.tokenizer_index_url = Some("off".into());
            }
            if args.seed_list_url.is_none() && private_deployment {
                args.seed_list_url = Some("off".into());
            }
            serve(net, stats, economy, args)
        }
        Role::Probe(args) => probe(net, args),
        _ => unreachable!("no-swarm roles handled before the swarm starts"),
    }
}

/// Publish `snapshot()` into `economy` every 2s on a background thread. `snapshot` returns
/// the role's (reputation, credit) lists; `role` labels the perspective. Keeps the status
/// endpoint's economy view fresh without touching the blocking serve/gateway loops.
fn spawn_economy_publisher<F>(role: &'static str, economy: std::sync::Arc<EconomyStats>, snapshot: F)
where
    F: Fn() -> (Vec<openhydra_agent::RepEntry>, Vec<openhydra_agent::CreditEntry>) + Send + 'static,
{
    std::thread::spawn(move || loop {
        let (reputation, credit) = snapshot();
        economy.publish(openhydra_agent::EconomyView::new(role, reputation, credit));
        std::thread::sleep(Duration::from_secs(2));
    });
}

/// Provider role: pick the engine adapter from `--engine-kind`, then detect + announce +
/// serve. The post-adapter logic is generic over [`EngineAdapter`] (see [`run_provider`]),
/// so each kind monomorphises without boxing.
fn provide(
    net: NetworkHandle,
    stats: std::sync::Arc<TransferStats>,
    economy: std::sync::Arc<EconomyStats>,
    args: ProvideArgs,
) -> Result<(), String> {
    if args.engine_kind != EngineKind::MlxSwift
        && (args.model_dir.is_some() || args.model_name.is_some() || args.max_context.is_some())
    {
        return Err("--model-dir, --model-name and --max-context are for --engine-kind mlx-swift".into());
    }
    // Auto mode scans the standard ports and serves the union of whatever's running — the
    // zero-config default. It handles its own autostart, so it branches out before we resolve
    // a single engine URL.
    if args.engine_kind == EngineKind::Auto {
        if matches!(args.prompt_scoring, Some(ScoringChoice::Dialect(_))) {
            return Err("with --engine-kind auto, use --prompt-scoring auto (each engine is identified separately)".into());
        }
        return provide_auto(net, stats, economy, args);
    }
    // The built-in engine scores prompts itself and has no URL, side-scorer or autostart.
    if args.engine_kind == EngineKind::MlxSwift {
        return provide_built_in(net, stats, economy, args);
    }
    let scorer = side_scorer(&args)?;
    if args.prompt_scoring.is_some()
        && !matches!(args.engine_kind, EngineKind::Vllm | EngineKind::Sglang | EngineKind::Openai | EngineKind::LlamaCpp)
        && !(scorer.is_some() && matches!(args.engine_kind, EngineKind::Ollama | EngineKind::LmStudio))
    {
        return Err("--prompt-scoring needs --engine-kind vllm, sglang, openai or llama-cpp, or ollama / lm-studio with a \
                    side-scorer (openhydra-scorer / openhydra-mlx-scorer next to this binary, or --side-scorer / --mlx-scorer)"
            .into());
    }
    if matches!(args.prompt_scoring, Some(ScoringChoice::Dialect(_))) && matches!(args.engine_kind, EngineKind::Ollama | EngineKind::LmStudio) {
        return Err("Ollama and LM Studio are scored by the side-scorer: use --prompt-scoring auto".into());
    }

    let url = args
        .engine
        .clone()
        .unwrap_or_else(|| args.engine_kind.default_url().to_string());
    // Bind the adapter first so its construction borrow of `url` ends before `url` is
    // moved into `run_single_engine`.
    match args.engine_kind {
        EngineKind::Auto | EngineKind::MlxSwift => unreachable!("handled above"),
        EngineKind::Ollama => {
            let a = live_ollama(&url).map_err(|e| format!("engine {url}: {e}"))?;
            run_single_engine(SideScored::new(a, scorer.clone()), url, args, net, stats, economy)
        }
        EngineKind::Vllm | EngineKind::Sglang => {
            let name = if args.engine_kind == EngineKind::Sglang { "sglang" } else { "vllm" };
            let mut a = live_openai(&url, name).map_err(|e| format!("engine {url}: {e}"))?;
            a = match args.prompt_scoring {
                Some(ScoringChoice::Dialect(dialect)) => a.with_prompt_scoring(dialect),
                Some(ScoringChoice::Auto) => a.with_auto_prompt_scoring(),
                None => a,
            };
            run_single_engine(SideScored::new(a, scorer.clone()), url, args, net, stats, economy)
        }
        EngineKind::LmStudio => {
            let a = live_openai(&url, "lm-studio").map_err(|e| format!("engine {url}: {e}"))?;
            run_single_engine(SideScored::new(a, scorer.clone()), url, args, net, stats, economy)
        }
        EngineKind::LlamaCpp => {
            let mut a = live_llamacpp(&url).map_err(|e| format!("engine {url}: {e}"))?;
            a = match args.prompt_scoring {
                Some(ScoringChoice::Dialect(dialect)) => a.with_prompt_scoring(dialect),
                Some(ScoringChoice::Auto) => a.with_auto_prompt_scoring(),
                None => a,
            };
            run_single_engine(SideScored::new(a, scorer.clone()), url, args, net, stats, economy)
        }
        EngineKind::Exo => {
            let a = live_exo(&url).map_err(|e| format!("engine {url}: {e}"))?;
            run_single_engine(SideScored::new(a, scorer.clone()), url, args, net, stats, economy)
        }
        EngineKind::Comfyui => {
            // BYO-workflow when a template dir is given; else the built-in SD graph.
            let a = match args.comfyui_workflow_dir.clone() {
                Some(dir) => live_comfyui_with_workflows(&url, &dir)
                    .map_err(|e| format!("engine {url}: {e}"))?,
                None => live_comfyui(&url).map_err(|e| format!("engine {url}: {e}"))?,
            };
            run_single_engine(SideScored::new(a, scorer.clone()), url, args, net, stats, economy)
        }
        EngineKind::Openai => {
            let mut a = live_openai(&url, "openai").map_err(|e| format!("engine {url}: {e}"))?;
            a = match args.prompt_scoring {
                Some(ScoringChoice::Dialect(dialect)) => a.with_prompt_scoring(dialect),
                Some(ScoringChoice::Auto) => a.with_auto_prompt_scoring(),
                None => a,
            };
            run_single_engine(SideScored::new(a, scorer.clone()), url, args, net, stats, economy)
        }
    }
}

/// Provider over the built-in Mac engine (`--engine-kind mlx-swift`): load `--model-dir` in-process and
/// serve it one request at a time.
fn provide_built_in(
    net: NetworkHandle,
    stats: std::sync::Arc<TransferStats>,
    economy: std::sync::Arc<EconomyStats>,
    args: ProvideArgs,
) -> Result<(), String> {
    for (given, flag) in [
        (args.engine.is_some(), "--engine"),
        (args.engine_autostart, "--engine-autostart"),
        (args.side_scorer.is_some(), "--side-scorer"),
        (args.mlx_scorer.is_some(), "--mlx-scorer"),
        (args.declare_quant.is_some(), "--declare-quant"),
        (args.comfyui_workflow_dir.is_some(), "--comfyui-workflow-dir"),
    ] {
        if given {
            return Err(format!("{flag} doesn't apply to --engine-kind mlx-swift (the built-in engine)"));
        }
    }
    if matches!(args.prompt_scoring, Some(ScoringChoice::Dialect(_))) {
        return Err("the built-in engine scores prompts itself: use --prompt-scoring auto".into());
    }
    #[cfg(all(feature = "mlx-swift", target_os = "macos", target_arch = "aarch64"))]
    {
        let dir = args.model_dir.clone().ok_or("--engine-kind mlx-swift needs --model-dir <MLX model folder>")?;
        let started = std::time::Instant::now();
        let adapter = openhydra_agent::adapters::mlx_swift::MlxSwiftAdapter::load(&dir, args.model_name.as_deref(), args.max_context)
            .map_err(|e| format!("built-in engine: {e}"))?;
        let m = adapter.model();
        eprintln!(
            "openhydra-agent: built-in engine (Apple MLX, in-process) loaded {} in {:.1}s — weights {}, config {}",
            m.engine_ref,
            started.elapsed().as_secs_f64(),
            m.weight_digest,
            adapter.config_sha256
        );
        eprintln!(
            "openhydra-agent: built-in engine serves one request at a time (others are turned away so their \
             consumers fail over), with a {}-token context",
            adapter.context_length
        );
        if !adapter.ignored_weights.is_empty() {
            eprintln!(
                "openhydra-agent: built-in engine ignored weights files that aren't the model's own: {:?}",
                adapter.ignored_weights
            );
        }
        run_provider(adapter, "built-in".to_string(), args, net, stats, economy)
    }
    #[cfg(not(all(feature = "mlx-swift", target_os = "macos", target_arch = "aarch64")))]
    {
        let _ = (net, stats, economy, args);
        Err("--engine-kind mlx-swift needs a build with the built-in Mac engine (`--features mlx-swift` on Apple \
             Silicon, after engine-mlx/build.sh); this one has none"
            .into())
    }
}

/// Provider over a single explicitly-chosen engine: optionally autostart it, then run. The
/// autostart hook lives here (not in [`run_provider`]) so auto mode — which does its own
/// autostart across engines — doesn't double-handle it.
fn run_single_engine<A: EngineAdapter + Send + Sync + 'static>(
    adapter: A,
    url: String,
    args: ProvideArgs,
    net: NetworkHandle,
    stats: std::sync::Arc<TransferStats>,
    economy: std::sync::Arc<EconomyStats>,
) -> Result<(), String> {
    ensure_engine_if_requested(&args, &url, &adapter)?;
    // Not answering, and its system service is stopped: say so the way the app reads (exit 78), with
    // autostart on or off (with it on, `ensure_engine_if_requested` has said so already).
    let answers = || openhydra_agent::http::probing(|| adapter.detect_models().is_ok());
    if let Some(why) = chosen_engine_service_stopped(adapter.engine_name(), &url, answers, openhydra_agent::engine_service::probe) {
        // Returned, not printed here: `main` prints the error once (13 Dec: L10 saw it twice).
        let message = why.message();
        openhydra_agent::engine_service::note(why);
        return Err(message);
    }
    run_provider(adapter, url, args, net, stats, economy)
}

/// Auto-detect provider: probe the standard ports and serve the union of every engine found.
/// If none is up and `--engine-autostart` was given, try to start one, then re-detect. Fails
/// fast with an actionable message if nothing can be found or started.
fn provide_auto(
    net: NetworkHandle,
    stats: std::sync::Arc<TransferStats>,
    economy: std::sync::Arc<EconomyStats>,
    args: ProvideArgs,
) -> Result<(), String> {
    if args.engine.is_some() {
        eprintln!(
            "openhydra-agent: --engine is ignored in auto mode (auto scans the standard ports); \
             pass --engine-kind to target one engine at a custom URL",
        );
    }

    let mut engines = openhydra_agent::detect::detect_engines();
    let mut not_started = None;
    if engines.is_empty() && args.engine_autostart {
        eprintln!("openhydra-agent: no engine detected — --engine-autostart: attempting to start one");
        match autostart_when_none_detected() {
            Ok(()) => engines = openhydra_agent::detect::detect_engines(),
            Err(why) => not_started = why,
        }
    }
    if engines.is_empty() {
        let (why, message) = no_engine_failure(args.engine_autostart, not_started, ollama_service_stopped);
        // Only now, when it is why this run fails (not when LM Studio came up instead).
        if let Some(why) = why {
            openhydra_agent::engine_service::note(why);
        }
        return Err(message);
    }

    let summary = engines
        .iter()
        .map(|e| {
            let n = e.models.len();
            format!("{}({n} model{}) @ {}", e.label, if n == 1 { "" } else { "s" }, e.url)
        })
        .collect::<Vec<_>>()
        .join(", ");
    eprintln!("openhydra-agent: auto-detected {} engine(s): {summary}", engines.len());

    // The MultiAdapter re-probes on every re-announce tick, so engines/models started later
    // are absorbed with no restart. Drop the decision-scan's adapters; it rebuilds its own.
    let multi = openhydra_agent::detect::MultiAdapter::new();
    let multi = if args.prompt_scoring.is_some() { multi.with_auto_prompt_scoring() } else { multi };
    let scorer = side_scorer(&args)?;
    run_provider(SideScored::new(multi, scorer), "auto".to_string(), args, net, stats, economy)
}

/// The side-scorer `--prompt-scoring` uses for engines that can't score (see `--side-scorer`):
/// `None` when scoring is off, `--no-side-scorer` is given, or no scorer binary is found.
fn side_scorer(args: &ProvideArgs) -> Result<Option<std::sync::Arc<openhydra_agent::side_scorer::LiveSideScorer>>, String> {
    if args.prompt_scoring.is_none() || args.no_side_scorer {
        return Ok(None);
    }
    use openhydra_agent::side_scorer::{cpu_runs_gguf_scorer, live_side_scorer, locate_scorer, MLX_SCORER_BIN, SCORER_BIN};
    let mut gguf = locate_scorer(args.side_scorer.as_deref(), SCORER_BIN);
    let mlx = locate_scorer(args.mlx_scorer.as_deref(), MLX_SCORER_BIN);
    for (given, found, flag) in [(&args.side_scorer, &gguf, "--side-scorer"), (&args.mlx_scorer, &mlx, "--mlx-scorer")] {
        if let (Some(p), None) = (given, found) {
            return Err(format!("{flag}: no such file: {}", p.display()));
        }
    }
    if gguf.is_some() && !cpu_runs_gguf_scorer() {
        eprintln!("openhydra-agent: this CPU lacks AVX2/FMA/F16C, which the GGUF side-scorer needs");
        gguf = None;
    }
    for (found, what) in [(&gguf, "GGUF models (Ollama, LM Studio)"), (&mlx, "MLX models (LM Studio)")] {
        match found {
            Some(bin) => eprintln!("openhydra-agent: side-scorer for {what}: {}", bin.display()),
            None => eprintln!("openhydra-agent: no side-scorer for {what}: their authenticity checks are refused"),
        }
    }
    if gguf.is_none() && mlx.is_none() {
        return Ok(None);
    }
    live_side_scorer(gguf, mlx).map(Some)
}

/// Auto mode found no engine: why (for the app), and the message the run fails with. `from_autostart`:
/// the reason autostart gave, if it ran and left an engine alone; otherwise `service` is asked (the
/// default Ollama's system service stopped), whether or not autostart is on (12 Dec 2026: with
/// "Start engines automatically" off, a stopped service gave the app no reason).
fn no_engine_failure(
    autostart: bool,
    from_autostart: Option<openhydra_agent::engine_service::NotStarted>,
    service: impl FnOnce() -> Option<openhydra_agent::engine_service::NotStarted>,
) -> (Option<openhydra_agent::engine_service::NotStarted>, String) {
    let why = from_autostart.or_else(service);
    let message = no_engine_message(autostart, why.as_ref().map(openhydra_agent::engine_service::NotStarted::message).as_deref());
    (why, message)
}

/// The default Ollama (`127.0.0.1:11434`) doesn't answer and its system service is installed and
/// stopped (Linux; never elsewhere).
fn ollama_service_stopped() -> Option<openhydra_agent::engine_service::NotStarted> {
    let a = openhydra_agent::live_ollama(DEFAULT_OLLAMA_URL).ok()?;
    openhydra_agent::engine_service::stopped_service_blocks(
        openhydra_agent::engine_service::OLLAMA_UNIT,
        || openhydra_agent::http::probing(|| a.detect_models().is_ok()),
        openhydra_agent::engine_service::probe,
    )
}

/// A single chosen engine (Settings' engine, `--engine-kind ollama`) on this computer that doesn't
/// answer and whose system service is stopped: why, whether or not autostart is on (autostart says
/// it itself, before this is asked). `None` for an engine with no known service, or one at an
/// address off this computer (its service here isn't what serves it).
fn chosen_engine_service_stopped(
    engine_name: &str,
    engine_url: &str,
    answers: impl FnOnce() -> bool,
    service: impl FnOnce(&str) -> openhydra_agent::engine_service::SystemService,
) -> Option<openhydra_agent::engine_service::NotStarted> {
    let unit = openhydra_agent::engine_service::unit_of_engine(engine_name)?;
    if !on_this_computer(engine_url) {
        return None;
    }
    openhydra_agent::engine_service::stopped_service_blocks(unit, answers, service)
}

/// Whether `url`'s host is this computer (a loopback name or address).
fn on_this_computer(url: &str) -> bool {
    reqwest::Url::parse(url).ok().and_then(|u| u.host_str().map(str::to_ascii_lowercase)).is_some_and(|h| {
        h == "localhost" || h.trim_start_matches('[').trim_end_matches(']').parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
    })
}

/// The fail-fast message when auto mode finds no engine (§5 of the autostart plan). `service_note`:
/// an engine installed as a stopped system service, which autostart leaves alone (Linux, 12 Dec
/// 2026): that is said first, since it is the one thing to do.
fn no_engine_message(autostart_tried: bool, service_note: Option<&str>) -> String {
    let base = "no local engine detected on the standard ports (ollama :11434, llama.cpp :8080, \
        LM Studio :1234, vLLM :8000, Exo :52415). Start your engine's server, or pass \
        --engine-kind/--engine to target one";
    if let Some(note) = service_note {
        format!("{note}. ({base})")
    } else if autostart_tried {
        format!("{base}. (--engine-autostart could not start one — is Ollama or LM Studio installed?)")
    } else {
        format!("{base}. Tip: pass --engine-autostart to have OpenHydra start Ollama / LM Studio for you")
    }
}

/// Auto-mode autostart (real impl): with nothing detected, try to start a known headless-ish
/// engine — Ollama first (pure daemon), then LM Studio. `Ok` when one came up; otherwise why an
/// engine was left alone because its system service is stopped (Linux), if one was.
#[cfg(feature = "engine-autostart")]
fn autostart_when_none_detected() -> Result<(), Option<openhydra_agent::engine_service::NotStarted>> {
    use openhydra_agent::autostart::{ensure_running, LaunchSpec, StartError};
    let mut service_note = None;
    if let (Ok(a), Some(spec)) = (live_ollama(DEFAULT_OLLAMA_URL), LaunchSpec::for_engine("ollama")) {
        match ensure_running(DEFAULT_OLLAMA_URL, &spec, || a.detect_models().is_ok()) {
            Ok(()) => return Ok(()),
            Err(StartError::ServiceStopped(_)) => service_note = stopped_service(&spec),
            Err(StartError::Failed(_)) => {}
        }
    }
    if let (Ok(a), Some(spec)) =
        (live_openai(DEFAULT_LM_STUDIO_URL, "lm-studio"), LaunchSpec::for_engine("lm-studio"))
    {
        if ensure_running(DEFAULT_LM_STUDIO_URL, &spec, || a.detect_models().is_ok()).is_ok() {
            return Ok(());
        }
    }
    Err(service_note)
}

/// Auto-mode autostart (feature disabled): nothing to start.
#[cfg(not(feature = "engine-autostart"))]
fn autostart_when_none_detected() -> Result<(), Option<openhydra_agent::engine_service::NotStarted>> {
    Err(None)
}

/// Why `spec`'s engine wasn't started when its system service is stopped, for the app.
#[cfg(feature = "engine-autostart")]
fn stopped_service(spec: &openhydra_agent::autostart::LaunchSpec) -> Option<openhydra_agent::engine_service::NotStarted> {
    spec.service().map(|unit| openhydra_agent::engine_service::NotStarted::ServiceStopped { unit: unit.to_string() })
}

/// Sharing stops (this agent exits, however it was asked): on Linux, stop the engines it started
/// itself, never one it didn't ([`openhydra_agent::autostart::stop_engines_we_started`]). A no-op
/// on macOS and Windows, and in a build without autostart.
fn stop_engines_we_started() {
    #[cfg(feature = "engine-autostart")]
    openhydra_agent::autostart::stop_engines_we_started();
}

/// Autostart hook (real impl): when `--engine-autostart` is set, ensure the engine's server
/// is up — launching LM Studio / Ollama if we have a launcher for it — before we announce.
/// Readiness reuses the adapter's own detection, so "up" means exactly what announce checks.
#[cfg(feature = "engine-autostart")]
fn ensure_engine_if_requested<A: EngineAdapter>(
    args: &ProvideArgs,
    engine_url: &str,
    adapter: &A,
) -> Result<(), String> {
    use openhydra_agent::autostart::LaunchSpec;
    if !args.engine_autostart {
        return Ok(());
    }
    match LaunchSpec::for_engine(adapter.engine_name()) {
        Some(spec) => openhydra_agent::autostart::ensure_running(engine_url, &spec, || {
            adapter.detect_models().is_ok()
        })
        .map_err(|e| {
            // The engine chosen in Settings is a stopped system service: the run fails on it, and
            // the app is told why (`main`).
            if matches!(e, openhydra_agent::autostart::StartError::ServiceStopped(_)) {
                if let Some(why) = stopped_service(&spec) {
                    openhydra_agent::engine_service::note(why);
                }
            }
            String::from(e)
        }),
        None => {
            // vLLM / llama.cpp / Exo need a model or cluster arg we can't invent; leave them
            // to the operator. If it's down, the announce step below reports it.
            eprintln!(
                "openhydra-agent: --engine-autostart has no launcher for {} — start it yourself",
                adapter.engine_name(),
            );
            Ok(())
        }
    }
}

/// Autostart hook (feature disabled): the flag parses but does nothing except warn, so a lean
/// `--no-default-features` build never links a process-spawning path.
#[cfg(not(feature = "engine-autostart"))]
fn ensure_engine_if_requested<A: EngineAdapter>(
    args: &ProvideArgs,
    _engine_url: &str,
    _adapter: &A,
) -> Result<(), String> {
    if args.engine_autostart {
        eprintln!(
            "openhydra-agent: WARNING — --engine-autostart ignored (built without the \
             engine-autostart feature)",
        );
    }
    Ok(())
}

/// Run a provider over a chosen engine adapter: open the ledger, announce the engine's
/// models, then serve inbound requests forever. Generic so every [`EngineKind`] reuses it.
/// The Secure Enclave attestor for `provide --attest`.
#[cfg(target_os = "macos")]
fn secure_enclave_attestor() -> Result<openhydra_agent::attest::Attestor, String> {
    let attestor = openhydra_agent::attest::Attestor::secure_enclave()
        .map_err(|e| format!("--attest: {e} (needs an Apple Silicon Mac with a Secure Enclave)"))?;
    eprintln!("openhydra-agent: device attestation on (Secure Enclave, self_signed; per-process key)");
    Ok(attestor)
}

#[cfg(not(target_os = "macos"))]
fn secure_enclave_attestor() -> Result<openhydra_agent::attest::Attestor, String> {
    Err("--attest needs an Apple Silicon Mac (Secure Enclave); not available on this platform".into())
}

/// The settlement chain from the environment, checked against the peg (a chain settles only paying
/// receipts, so it needs one), and announced.
fn settlement_chain_for(
    peg: u64,
    consumer: bool,
) -> Result<Option<openhydra_agent::settlement_config::SettlementChain>, String> {
    let chain = openhydra_agent::settlement_config::from_env(consumer)?;
    if let Some(c) = &chain {
        if peg == 0 {
            return Err("OPENHYDRA_SETTLEMENT_CHAIN needs OPENHYDRA_USDC_MICROS_PER_CREDIT: only paying receipts settle on-chain".into());
        }
        eprintln!(
            "openhydra-agent: paying receipts settle on {} (deployment {})",
            c.domain.chain().label(),
            c.domain.fingerprint()
        );
    }
    Ok(chain)
}

fn run_provider<A: EngineAdapter + Send + Sync + 'static>(
    adapter: A,
    engine_url: String,
    args: ProvideArgs,
    net: NetworkHandle,
    stats: std::sync::Arc<TransferStats>,
    economy: std::sync::Arc<EconomyStats>,
) -> Result<(), String> {
    let mut args = args;
    let swarm_client = net.swarm_client();
    // Online enrollment: this node answers members joining or renewing in the swarms it owns.
    // Only with an identity to answer them (review 2 Dec: taken without a handler, they waited for ever).
    let mut enroll_inbox = if args.swarms_dir.is_some() && node_identity().is_some() { net.enable_enroll().ok() } else { None };
    let most = openhydra_network::swarm::ANNOUNCE_REFRESH_MAX.as_secs();
    if args.reannounce_secs > most {
        eprintln!("openhydra-agent: --reannounce-secs {} lowered to {most} (records last 300 s, and nothing else refreshes them)", args.reannounce_secs);
        args.reannounce_secs = most;
    }
    // Open the receipt ledger: file-backed if --db was given (durable across restarts),
    // else an ephemeral in-memory ledger.
    let store = match &args.db {
        Some(path) => {
            let s = Store::open(path).map_err(|e| format!("open ledger {}: {e}", path.display()))?;
            eprintln!("openhydra-agent: receipt ledger at {}", path.display());
            s
        }
        None => {
            eprintln!("openhydra-agent: receipt ledger in-memory (ephemeral; pass --db to persist)");
            Store::open_in_memory().map_err(|e| format!("open in-memory ledger: {e}"))?
        }
    };

    // Rehydrate the durable Ledger (recent rows + lifetime served/used totals) so the desktop
    // Ledger view and its counters survive a restart instead of resetting to zero. 250 = the
    // status ring cap. Read from the store before it's moved into the provider below.
    if let (Ok(rows), Ok((served, used, n))) = (store.recent_ledger_rows(250), store.ledger_totals()) {
        stats.rehydrate_ledger(&rows, served, used, n);
    }
    let aup = args.aup.clone().into_policy();
    // Review F2: the provider validates a receipt's crypto-rail cumulative against a token floor when
    // it knows the settlement peg — the same opt-in env var the gateway uses. Unset/zero → the
    // provider validates monotonicity only.
    let settlement_peg = std::env::var("OPENHYDRA_USDC_MICROS_PER_CREDIT")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    // The on-chain deployment paying receipts settle on (opt-in; needs the peg: only paying receipts
    // carry claims).
    let settlement_chain = settlement_chain_for(settlement_peg, false)?;
    let mut provider = Provider::new(adapter, net)
        .with_address(args.host, args.port)
        .with_store(store)
        .with_aup(aup)
        .with_stats(std::sync::Arc::clone(&stats))
        .with_settlement_peg(settlement_peg)
        .with_settlement_chain(settlement_chain.map(|c| c.domain))
        .with_self_consumer(args.self_consumer.clone());
    if let Some(path) = args.prices_file.clone() {
        provider = provider.with_prices(openhydra_agent::prices::Prices::start(path.clone())?);
        eprintln!("openhydra-agent: prices from {} (re-read on change; charged only through payment channels, when they are on)", path.display());
    }
    // Payment channels: this provider sells its priced answers for payment after each one.
    if let Some((rpc, wallet, state, network, asset)) = args.channels.settings()? {
        let usdc = |text: &str, flag: &str| openhydra_agent::prices::parse_usdc(text).map_err(|e| format!("{flag}: {e}"));
        let pay_to = match &args.channel_pay_to {
            Some(a) => Some(openhydra_agent::paychan::svm::Address::parse(a).map_err(|_| "--channel-pay-to isn't a Solana address")?),
            None => None,
        };
        let offer = openhydra_agent::paychan::seller::Offer {
            network: network.clone(),
            asset,
            pay_to,
            withdraw_delay: args.channel_grace_secs,
            min_deposit: usdc(&args.channel_min_deposit, "--channel-min-deposit")?,
            claim_at: usdc(&args.channel_claim_at, "--channel-claim-at")?,
        };
        let limits = openhydra_agent::paychan::seller::Limits {
            sponsoring: openhydra_agent::paychan::program::Sponsoring { max_compute_units: openhydra_agent::paychan::program::SPONSORED_MAX_COMPUTE_UNITS, max_micro_lamports: args.channel_max_priority_fee },
            min_top_up: usdc(&args.channel_min_top_up, "--channel-min-top-up")?,
            max_deposits_per_hour: args.channel_max_deposits_per_hour,
            max_open: args.channel_max_open,
            max_open_per_peer: args.channel_max_open_per_peer,
            idle_close_ms: args.channel_idle_close_secs.saturating_mul(1_000),
            max_sponsored_per_hour: args.channel_max_sponsored_per_hour,
            sol_reserve: openhydra_agent::paychan::seller::parse_sol(&args.channel_sol_reserve).map_err(|e| format!("--channel-sol-reserve: {e}"))?,
            idle_close_unpaid_ms: args.channel_idle_close_unpaid_secs.saturating_mul(1_000),
            max_open_unpaid: args.channel_max_open_unpaid,
            max_write_off_per_day: usdc(&args.channel_max_write_off_per_day, "--channel-max-write-off-per-day")?,
            max_write_off_per_buyer: 0,
        };
        let max_unpaid = usdc(&args.channel_max_unpaid, "--channel-max-unpaid")?;
        let max_unpaid_new = usdc(&args.channel_max_unpaid_new, "--channel-max-unpaid-new")?;
        // Fix round 5 (R5-3): a wallet or key may close owing twice what a new key may owe (beyond
        // what it had paid) in a day before it opens no channel here for the day.
        let limits = openhydra_agent::paychan::seller::Limits { max_write_off_per_buyer: 2 * if max_unpaid_new > 0 { max_unpaid_new } else { max_unpaid }, ..limits };
        // G4 and the stop switch, for an early word in the log (never fatal: each deposit a buyer
        // sends is checked again before this provider signs it).
        openhydra_agent::paychan::pin::at_start(&rpc, &network);
        let seller = openhydra_agent::paychan::seller::Seller::new(offer, wallet, rpc, Some(state.clone())).map_err(|e| format!("payment channels: {e}"))?.with_limits(limits);
        eprintln!(
            "openhydra-agent: payment channels on {network}: wallet {}, paid to {}, counts saved to {}",
            seller.wallet(),
            seller.requirements().pay_to,
            state.display()
        );
        eprintln!(
            "openhydra-agent: payment channels: top-ups from {}, {} deposits a channel an hour, {} channels open at most ({} a buyer), idle ones closed after {} s, priority fees at most {} micro-lamports a unit",
            args.channel_min_top_up, limits.max_deposits_per_hour, limits.max_open, limits.max_open_per_peer, args.channel_idle_close_secs, limits.sponsoring.max_micro_lamports
        );
        eprintln!(
            "openhydra-agent: payment channels: a buyer's channel may owe at most {} for priced answers not yet paid; {} deposits sponsored an hour at most; no new channel while the wallet has under {} SOL for its own closes",
            args.channel_max_unpaid, limits.max_sponsored_per_hour, args.channel_sol_reserve
        );
        eprintln!(
            "openhydra-agent: payment channels: a buyer may owe {} plus what it paid, at most {}, a request past it served with its output limit lowered to fit (at least {} tokens); channels that never paid are closed after {} s idle, {} open at most; a twentieth of it once buyers cost {} beyond what they paid in a day; no opens for a day for a wallet or key that closed owing {} beyond what it paid",
            if max_unpaid_new == 0 { "all of it".to_string() } else { args.channel_max_unpaid_new.clone() },
            args.channel_max_unpaid,
            openhydra_agent::provider::MIN_LOWERED_OUTPUT_TOKENS,
            args.channel_idle_close_unpaid_secs,
            limits.max_open_unpaid,
            args.channel_max_write_off_per_day,
            openhydra_agent::prices::format_usdc(limits.max_write_off_per_buyer)
        );
        // Fix round 6 (R6-3): prices at which a buyer that hasn't paid yet can't be served at all, or
        // (fix round 9, P4-1) is served answers cut short.
        if let Some(path) = &args.prices_file {
            for warning in openhydra_agent::provider::first_request_warnings(path, max_unpaid_new, max_unpaid, network == openhydra_agent::paychan::svm::NETWORK_MAINNET) {
                eprintln!("openhydra-agent: {warning}");
            }
        }
        let (rent, read) = seller.open_rent();
        eprintln!(
            "openhydra-agent: each channel opened with this provider locks {rent} lamports ({:.4} SOL) of its wallet as rent, {}; it comes back when the channel closes",
            rent as f64 / 1e9,
            if read { "as the chain charges it now" } else { "the usual figure (the chain couldn't be asked)" }
        );
        provider = provider.with_payment_channels(seller).with_channel_max_unpaid(max_unpaid).with_channel_max_unpaid_new(Some(max_unpaid_new));
    }
    // The timetable and rules, worked out before the first announce (a provider started in an Off
    // hour, on battery or while its computer is in use announces nothing).
    if let Some(path) = args.schedule_file.clone() {
        let scheduler = openhydra_agent::schedule::Scheduler::start(path.clone(), Box::new(openhydra_agent::power::System))?;
        provider = provider.with_scheduler(scheduler);
        eprintln!("openhydra-agent: schedule from {} (re-read on change)", path.display());
    }
    // Paused from the start: before the first announce, so nothing is announced and then withdrawn.
    if let Some(until) = start_paused(args.paused_until_ms, openhydra_agent::swarms::now_unix_ms()) {
        stats.gate.pause(until);
        eprintln!("openhydra-agent: starting paused ({})", if until.is_some() { "until the time given" } else { "until resumed" });
    }
    // A hot-reloadable policy file (the desktop path) takes precedence over the static
    // `--share-models` list. Only one governs sharing, so we never mix the two.
    if let Some(path) = args.share_policy_file.clone() {
        eprintln!(
            "openhydra-agent: share policy from {} (hot-reloaded on change)",
            path.display()
        );
        provider = provider.with_share_policy_file(path);
    } else {
        provider = provider.with_shared_models(args.share_models.clone());
        if !args.share_models.is_empty() {
            eprintln!(
                "openhydra-agent: sharing only {} selected model(s): {}",
                args.share_models.len(),
                args.share_models.join(", ")
            );
        }
    }
    // Holder cards made here (cards-access §2.5): the list read-only, the use counts ours.
    if let Some(path) = args.made_cards_file.clone() {
        let uses = args.card_uses_file.clone().unwrap_or_else(|| path.with_file_name("card-uses.json"));
        eprintln!("openhydra-agent: holder cards from {} (read only)", path.display());
        provider = provider.with_made_cards_file(path, uses);
    }
    // Source links found on this computer: found now and every 10 minutes, on their own thread (the
    // engines are asked where their files came from; nothing leaves this computer).
    if let Some(path) = args.model_sources_file.clone() {
        provider = provider.with_found_sources_file(path.clone());
        std::thread::Builder::new()
            .name("model-sources".into())
            .spawn(move || loop {
                if let Err(e) = openhydra_agent::model_source::refresh_file(&path) {
                    eprintln!("openhydra-agent: {e}");
                }
                std::thread::sleep(std::time::Duration::from_secs(600));
            })
            .map_err(|e| format!("start the source-link thread: {e}"))?;
    }
    // Phase 0 device attestation (opt-in). The operator asked for it explicitly, so a missing Secure
    // Enclave is a startup error rather than a silent downgrade.
    if args.attest {
        provider = provider.with_attestor(secure_enclave_attestor()?);
    }
    // Track A2-Logprob: answer prompt-scoring challenges (the adapter was given the dialect above).
    if let Some(choice) = args.prompt_scoring {
        let api = match choice {
            ScoringChoice::Auto => "identified per engine".to_string(),
            ScoringChoice::Dialect(d) => format!("{d:?} API"),
        };
        eprintln!("openhydra-agent: answering prompt-scoring challenges ({api}, ≤2 at once)");
        provider = provider.with_prompt_scoring().with_declared_quant(args.declare_quant.clone());
    }
    // M4-base: attach the owner-side swarm authorizer so `Private`-scope models can be served to
    // enrolled members. Without it, a private model is refused for everyone (fail-closed).
    if let Some(dir) = args.swarms_dir.clone() {
        eprintln!("openhydra-agent: swarm auth from {} (private models gated on membership)", dir.display());
        provider = provider
            .with_swarm_authorizer(openhydra_agent::swarms::SwarmAuthorizer::new(dir));
    }
    // The swarm loop's view of its swarms' providers (verified adverts): the allowlist takes them too.
    let swarm_directory = openhydra_agent::swarm_sync::SwarmDirectory::new();
    // --allow-swarm-peers: a fixed set of peer ids, checked when a connection is made, before any
    // credential is presented (fix plan A, Sam 2 Dec 2026): the members of the swarms this provider
    // owns, the owner nodes of the swarms it belongs to, the providers their verified adverts name,
    // and its own gateway. Members are never listed to anyone but the owner, so other members of a
    // swarm this provider only belongs to can't connect under it: there, membership is checked at
    // the inference layer (each request's credential), and this switch is better left off.
    if ALLOW_SWARM_PEERS.load(std::sync::atomic::Ordering::SeqCst) {
        let dir = args.swarms_dir.clone().ok_or("--allow-swarm-peers on a provider needs --swarms-dir (the swarms whose members may connect)")?;
        let member_of = openhydra_agent::swarms::read_all_swarms(&dir).iter().filter(|r| r.role == openhydra_agent::swarms::SwarmRole::Member).count();
        if member_of > 0 {
            eprintln!(
                "openhydra-agent: WARNING: --allow-swarm-peers on a provider that is a member (not the owner) of {member_of} swarm(s): \
                 their other members aren't listed to anyone but the owner, so they can't connect to serve requests. \
                 Membership is checked on every request regardless (the credential); drop --allow-swarm-peers to serve those swarms."
            );
        }
        let own_gateway = args.self_consumer.clone();
        let directory = std::sync::Arc::clone(&swarm_directory);
        keep_credential_peers("the members of the swarms this provider owns, its swarms' owner nodes and providers", move |now| {
            let mut peers = openhydra_agent::swarms::swarm_peer_ids(&dir, now);
            peers.extend(directory.provider_peer_ids(None, now));
            peers.extend(own_gateway.clone());
            peers
        });
    }

    let provider = std::sync::Arc::new(provider);
    // Holder cards' use counts: written at most once a minute while counting, and at a stop (D13).
    if args.made_cards_file.is_some() {
        let p = std::sync::Arc::clone(&provider);
        let gate_stats = std::sync::Arc::clone(&stats);
        std::thread::Builder::new()
            .name("card-uses".into())
            .spawn(move || {
                let mut last = std::time::Instant::now();
                loop {
                    std::thread::sleep(Duration::from_millis(200));
                    if gate_stats.gate.stopping() {
                        p.flush_card_uses();
                        return;
                    }
                    if last.elapsed() >= Duration::from_secs(60) {
                        p.flush_card_uses();
                        last = std::time::Instant::now();
                    }
                }
            })
            .map_err(|e| format!("start the card-uses thread: {e}"))?;
    }
    // Payment channels: claim what is owed, close what buyers close, take rent back, every minute;
    // save what billing changed every few seconds, and at exit (fix round 4, N7).
    if provider.takes_channel_payments() {
        let p = std::sync::Arc::clone(&provider);
        std::thread::spawn(move || {
            let mut last = std::time::Instant::now();
            loop {
                std::thread::sleep(std::time::Duration::from_millis(openhydra_agent::paychan::seller::BILL_SAVE_EVERY_MS));
                p.flush_channels();
                if last.elapsed() >= std::time::Duration::from_secs(60) {
                    p.look_after_channels();
                    last = std::time::Instant::now();
                }
            }
        });
        let p = std::sync::Arc::clone(&provider);
        openhydra_agent::paychan::at_exit(Box::new(move || p.flush_channels()));
    }
    // Private swarms v2: this provider's adverts to its swarms, their lists, its own credentials.
    if let (Some(dir), Some(id)) = (args.swarms_dir.clone(), node_identity()) {
        let p = std::sync::Arc::clone(&provider);
        let models: std::sync::Arc<dyn Fn(&str, bool) -> Vec<String> + Send + Sync> = std::sync::Arc::new(move |s, owned| p.swarm_models(s, owned));
        let p2 = std::sync::Arc::clone(&provider);
        let sources: openhydra_agent::swarm_sync::SourcesFn = std::sync::Arc::new(move |s, owned| p2.swarm_sources(s, owned));
        let p3 = std::sync::Arc::clone(&provider);
        let holder_reach: std::sync::Arc<dyn Fn() -> bool + Send + Sync> = std::sync::Arc::new(move || p3.has_active_holder_cards());
        if let Some(inbox) = enroll_inbox.take() {
            openhydra_agent::swarm_sync::spawn_enroll_handler(dir.clone(), id.libp2p_peer_id.to_string(), inbox);
        }
        openhydra_agent::swarm_sync::spawn(
            dir,
            swarm_client,
            swarm_directory,
            openhydra_agent::swarm_sync::SyncRole { consumer: None, provider: Some((id, models)), sources: Some(sources), holder_reach: Some(holder_reach) },
        );
    } else if args.made_cards_file.is_some() {
        // No swarms: this thread is then the only writer of reach (§2.5): a relay reservation while
        // a holder card is active, so its holders can reach this node behind NAT.
        let p = std::sync::Arc::clone(&provider);
        let net = swarm_client;
        std::thread::Builder::new()
            .name("holder-reach".into())
            .spawn(move || {
                let mut reach: Option<usize> = None;
                loop {
                    let want = usize::from(p.has_active_holder_cards());
                    if reach != Some(want) && net.set_swarm_reach(want).is_ok() {
                        reach = Some(want);
                    }
                    std::thread::sleep(std::time::Duration::from_secs(5));
                }
            })
            .map_err(|e| format!("start the holder-reach thread: {e}"))?;
    }
    // The timetable and the rules, before anything is warmed or announced. Opening within two
    // minutes: warmed now, announced on the hour.
    if provider.schedule_pass() {
        provider.warm_for_gate();
    }
    // Shut from the start (paused, an Off hour, held by a rule): the engine is left alone until
    // sharing opens, which warms it then.
    if args.warm_up_secs > 0 && !provider.gate().shut(openhydra_agent::swarms::now_unix_ms()) {
        // On its own thread so the wait is bounded: a cold engine can't be interrupted mid-request.
        let warm = std::sync::Arc::clone(&provider);
        let deadline = std::time::Instant::now() + Duration::from_secs(args.warm_up_secs);
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = done_tx.send(warm.warm_up_engine(deadline));
        });
        match done_rx.recv_timeout(Duration::from_secs(args.warm_up_secs)) {
            Ok(_) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => eprintln!(
                "openhydra-agent: engine still warming up after {}s — announcing anyway",
                args.warm_up_secs
            ),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                eprintln!("openhydra-agent: engine warm-up stopped unexpectedly — announcing anyway")
            }
        }
        // The policy may have changed while we waited (the watcher starts with the serve loop).
        provider.reload_share_policy();
    }
    // The first announcement asks the engine for its models. An engine that has just started (or
    // just finished warming up) can fail a request or two, which used to stop the provider at once
    // (live, 10 Nov: llama.cpp's /props, answered fine seconds later). Retry for ~30 s; a wrong
    // engine URL still stops it, just a little later.
    // Taken before the first announce, not after: a network bump (first relay reservation, first
    // gossip peer) or an "Announce now" while it runs is still owed a re-announce by the serve loop
    // (adversarial review 29 Nov).
    let announce_mark = provider.announce_mark();
    let mut tries = 0;
    let announced = loop {
        match provider.announce_models() {
            Ok(n) => break n,
            Err(e) if tries < FIRST_ANNOUNCE_RETRIES => {
                tries += 1;
                eprintln!("openhydra-agent: announce models from {engine_url}: {e} (retrying, {tries}/{FIRST_ANNOUNCE_RETRIES})");
                std::thread::sleep(FIRST_ANNOUNCE_RETRY_WAIT);
            }
            Err(e) => return Err(format!("announce models from {engine_url}: {e}").into()),
        }
    };
    let shared = provider.shared_model_count();
    let shut = provider.gate().shut(openhydra_agent::swarms::now_unix_ms());
    eprintln!("{}", first_announce_line(announced, shared, shut, &engine_url, args.reannounce_secs));

    eprintln!(
        "openhydra-agent: serving inbound requests, re-announcing every {}s (Ctrl-C to stop)",
        args.reannounce_secs,
    );
    // Blocks forever (returns `!`); poll in short slices to stay responsive and
    // re-announce within the relays' provider-record TTL. Serves concurrently via a bounded
    // worker pool so one slow generation can't block the others.
    // Publish the take-side credit view (per-consumer balance + serve-rate cap) to the status
    // endpoint every 2s.
    let pub_provider = std::sync::Arc::clone(&provider);
    spawn_economy_publisher("provider", economy, move || pub_provider.economy_snapshot());
    provider.run_inbound_since(
        announce_mark,
        Duration::from_millis(500),
        Duration::from_secs(args.reannounce_secs),
        args.max_concurrency,
    )
}

/// Wait for SIGTERM, SIGINT (Ctrl-C) or SIGHUP (its terminal closed), then publish this node's
/// departure, so its peers drop it at once instead of listing it until its records time out (#19:
/// none was ever sent, so a stopped provider stayed listed for up to 300 s), and exit. It exits
/// within [`DEPARTURE_WAIT`], and at once on a second signal, with the status the signal would have
/// given (128 + its number). A provider first stops taking requests and finishes the answers it is
/// giving, however long they take; a gateway leaves at once (its requests in flight are cut); either
/// way [`spawn_exit_when_stopped`] does the leaving. A second signal still exits at once. `_exit`, not
/// `exit`: like the signal's default action, it runs no destructors or exit handlers, which an
/// in-process engine's (MLX) could block or crash on while a generation runs (review 19 Nov).
fn spawn_departure_on_signal(depart: openhydra_network::handle::DepartureHandle, leaving: Option<Leaving>) {
    std::thread::spawn(move || {
        let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_io().enable_time().build() else { return };
        rt.block_on(async move {
            #[cfg(unix)]
            let (name, code, mut again) = {
                use tokio::signal::unix::{signal, SignalKind};
                // Each on its own, so one that can't be watched leaves the others watched.
                let mut term = signal(SignalKind::terminate()).ok();
                let mut int = signal(SignalKind::interrupt()).ok();
                let mut hup = signal(SignalKind::hangup()).ok();
                async fn next(s: &mut Option<tokio::signal::unix::Signal>) {
                    match s {
                        Some(s) => {
                            s.recv().await;
                        }
                        None => std::future::pending().await,
                    }
                }
                let (name, code) = tokio::select! {
                    _ = next(&mut term) => ("SIGTERM", 128 + libc::SIGTERM),
                    _ = next(&mut int) => ("SIGINT", 128 + libc::SIGINT),
                    _ = next(&mut hup) => ("SIGHUP", 128 + libc::SIGHUP),
                };
                let again = async move {
                    tokio::select! {
                        _ = next(&mut term) => {}
                        _ = next(&mut int) => {}
                        _ = next(&mut hup) => {}
                    }
                };
                (name, code, Box::pin(again))
            };
            #[cfg(not(unix))]
            let (name, code, mut again) = {
                if tokio::signal::ctrl_c().await.is_err() {
                    return;
                }
                ("Ctrl-C", 130, Box::pin(async {
                    let _ = tokio::signal::ctrl_c().await;
                }))
            };
            STOP_BEGUN.store(true, std::sync::atomic::Ordering::SeqCst);
            // A provider stops taking requests, a gateway leaves now; `spawn_exit_when_stopped`
            // waits for what it must, tells the network and exits with this signal's status. Here
            // only a second signal is waited for.
            if let Some(l) = leaving {
                l.begin(code);
                let (n, _) = l.stats.gate.in_flight();
                if n > 0 && !l.gateway {
                    say(&format!("openhydra-agent: {name}: finishing {n} answer(s) first; signal again to exit now"));
                } else {
                    say(&format!("openhydra-agent: {name}: stopping"));
                }
                again.await;
                say("openhydra-agent: signalled again: exiting at once");
                exit_now(code);
            }
            say(&format!("openhydra-agent: {name}: telling the network this node is leaving"));
            let leaving = tokio::task::spawn_blocking(move || depart.depart(DEPARTURE_WAIT));
            tokio::select! {
                r = leaving => {
                    if let Ok(Err(e)) = r {
                        say(&format!("openhydra-agent: departure not sent: {e}"));
                    }
                }
                _ = &mut again => say("openhydra-agent: signalled again: exiting at once"),
            }
            exit_now(code);
        });
    });
}

/// What the provider says after its first announcement.
///
/// While sharing is shut (paused, held by a rule, off at this hour, or warming up) the engine is
/// not asked for its models, so "the engine reported 0 models" would be untrue (live test, 7 Dec:
/// a first share held by "not while I'm using this computer" logged that warning beside
/// "auto-detected 1 engine(s): ollama(1 model)").
fn first_announce_line(announced: usize, shared: usize, shut: bool, engine_url: &str, reannounce_secs: u64) -> String {
    if announced > 0 {
        format!("openhydra-agent: announced {announced} model(s) from {engine_url}")
    } else if shut {
        "openhydra-agent: sharing is closed for now (paused, held by a rule, or off at this hour): \
         nothing is announced until it opens"
            .to_string()
    } else if shared > 0 {
        // Its models are all Private or Device: served, just never announced (review 11 Nov: the
        // warning below said "serving nothing" for such a provider).
        format!(
            "openhydra-agent: serving {shared} model(s) from {engine_url}, none announced to the network \
             (Private or Device models, and Global ones without a recorded consent, are not announced)"
        )
    } else {
        // Not fatal — the operator may load models later — but the node serves nothing
        // until something is advertised, so make the silence visible. No restart needed:
        // the serve loop re-detects and re-announces on every interval.
        format!(
            "openhydra-agent: WARNING — engine {engine_url} reported 0 models; serving nothing \
             until a model is loaded — the node re-detects automatically every {reannounce_secs}s (no restart needed)"
        )
    }
}

/// What `--paused-until-ms` asks for at `now_ms`: `None` = not paused (not given, or already past),
/// `Some(None)` = until resumed (0), `Some(Some(t))` = until `t`.
fn start_paused(flag: Option<u64>, now_ms: u64) -> Option<Option<u64>> {
    match flag? {
        0 => Some(None),
        t if t > now_ms => Some(Some(t)),
        _ => None,
    }
}

/// How a provider or a gateway leaves, however it was asked: a stop signal, the status API's
/// `POST /control/stop[?now=1]`, or finding its app gone.
#[derive(Clone)]
struct Leaving {
    stats: std::sync::Arc<TransferStats>,
    /// A gateway: its requests are counted as they start and end (the provider's serve loop reports
    /// its answers instead), and a signal makes it leave at once.
    gateway: bool,
}

impl Leaving {
    /// Begin the stop a first stop signal (or the app gone) asks for, exiting with `code`: a provider
    /// stops taking requests and finishes what it runs; a gateway leaves at once, as it always did on
    /// a signal (its requests in flight are cut).
    fn begin(&self, code: i32) {
        STOP_EXIT_CODE.store(code, std::sync::atomic::Ordering::SeqCst);
        if self.gateway {
            self.stats.gate.stop_now();
        } else {
            self.stats.gate.stop();
        }
    }
    /// One look of the wait for what runs (see [`openhydra_agent::gate::Gate::drained`]).
    fn drained(&self) -> bool {
        let now = openhydra_agent::swarms::now_unix_ms();
        if self.gateway { self.stats.gate.requests_drained(now) } else { self.stats.gate.drained(now) }
    }
}

/// A first stop signal has been taken. A probe's parent watch then sends none of its own: a second
/// signal means "exit at once", which cut the departure (and a provider's answers) short when an app
/// that had just signalled its helpers died (11 Dec 2026).
static STOP_BEGUN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What a stopping agent exits with: 0 for the status API's stop, a signal's status (128 + its
/// number) when a signal asked.
static STOP_EXIT_CODE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// A provider's or a gateway's stop, however it was asked (the status API's `POST /control/stop`,
/// which the desktop app uses so a stop never cuts an answer short and works where no signal can be
/// sent, a first SIGTERM / SIGINT, or its app gone): once the gate is stopping, wait for what it must
/// ([`Leaving::drained`]), tell the network this node is leaving, and exit.
fn spawn_exit_when_stopped(leaving: Leaving, depart: openhydra_network::handle::DepartureHandle) {
    std::thread::spawn(move || {
        while !leaving.stats.gate.stopping() {
            std::thread::sleep(Duration::from_millis(50));
        }
        while !leaving.drained() {
            std::thread::sleep(Duration::from_millis(50));
        }
        // A provider's withdrawals go out first: the departure closes the node to more commands
        // (12 Dec 2026, Linux run L6 finding 6). At most one serve-loop pass, bounded all the same.
        if !leaving.gateway {
            let until = std::time::Instant::now() + WITHDRAW_WAIT;
            while !leaving.stats.gate.withdrawn(openhydra_agent::swarms::now_unix_ms()) && std::time::Instant::now() < until {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        leaving.stats.gate.depart_begins();
        say("openhydra-agent: stopped: telling the network this node is leaving");
        if let Err(e) = depart.depart(DEPARTURE_WAIT) {
            say(&format!("openhydra-agent: departure not sent: {e}"));
        }
        exit_now(STOP_EXIT_CODE.load(std::sync::atomic::Ordering::SeqCst));
    });
}

/// Write one line to standard error, ignoring a failure. The exit paths use this, not `eprintln!`,
/// which panics when the write fails: the desktop app pipes its helpers' output to itself, and once
/// the app is gone that pipe has no reader, so a write fails with a broken pipe. In the signal thread
/// that panic ended the thread before it exited, and the helper then ignored every SIGTERM (live
/// run 11 Dec: a gateway lived on for 35 minutes, holding the next app's ports).
fn say(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

/// The variable the desktop app sets on the helpers it starts: its own process id. When the app is
/// no longer the helper's parent (it quit, crashed or was killed), the helper leaves the network and
/// exits by itself, so it never lives on holding the app's ports (live run 11 Dec). A variable, not
/// a flag: an agent from another build ignores it instead of refusing to start.
const EXIT_WITH_PARENT_ENV: &str = "OPENHYDRA_EXIT_WITH_PARENT";

fn exit_with_parent_from_env() -> Option<u32> {
    std::env::var(EXIT_WITH_PARENT_ENV).ok()?.trim().parse().ok().filter(|p| *p > 1)
}

/// How often a helper started with [`EXIT_WITH_PARENT_ENV`] checks that its app is still its parent.
#[cfg(unix)]
const PARENT_CHECK: Duration = Duration::from_secs(1);

/// The longest a helper whose app is gone gives its stop (a provider's answers in flight, a gateway's
/// requests when a stop that finishes them was under way) before it leaves now.
#[cfg(unix)]
const ORPHAN_GRACE: Duration = Duration::from_secs(10);

/// After [`ORPHAN_GRACE`], how long the stop thread has to leave now ([`spawn_exit_when_stopped`]
/// notices within 50 ms; a provider's withdrawal pass takes at most [`WITHDRAW_WAIT`], its departure
/// at most [`DEPARTURE_WAIT`]) before the helper exits anyway. So a helper whose app is gone exits at
/// most 13.5 s after it notices, which is at most [`PARENT_CHECK`] after the app's death (11 Dec
/// 2026, third change; 12 Dec: the withdrawal pass added).
#[cfg(unix)]
const ORPHAN_LEAVE_NOW: Duration = Duration::from_millis(WITHDRAW_WAIT.as_millis() as u64 + DEPARTURE_WAIT.as_millis() as u64 + 500);

/// [`EXIT_WITH_PARENT_ENV`]: whether this process's parent is no longer `app`. A pid is compared, not
/// probed, so a reused pid can't make a dead app look alive: once the app is gone the helper's
/// parent becomes init or a subreaper, never the app's pid again.
#[cfg(unix)]
fn parent_gone(app: u32) -> bool {
    (unsafe { libc::getppid() }) as u32 != app
}

/// [`EXIT_WITH_PARENT_ENV`]: when the app that started this helper is gone, stop the way a SIGTERM
/// stops it (tell the network, a provider finishes its answers). Unix only: on Windows the app's job
/// object ends its helpers with it.
///
/// A provider or a gateway begins that stop itself rather than by signalling itself (11 Dec 2026,
/// second change): a SIGTERM that comes later, from the next app's start-up sweep, is then its first
/// signal, not a second one that "exits at once" and cuts the departure.
///
/// If that stop (or one already under way that finishes what runs) hasn't ended after
/// [`ORPHAN_GRACE`], it leaves now: what runs is cut, the departure goes out and the helper exits,
/// with [`ORPHAN_LEAVE_NOW`] as the backstop (11 Dec 2026, third change: before, it exited at the
/// limit without a departure, so its peers kept it listed; Linux run L5, k8).
fn spawn_exit_with_parent(app: u32, leaving: Option<Leaving>) {
    #[cfg(unix)]
    std::thread::spawn(move || {
        while !parent_gone(app) {
            std::thread::sleep(PARENT_CHECK);
        }
        say("openhydra-agent: the app that started this helper is gone: stopping");
        match &leaving {
            // A stop already under way (a signal, the status API) goes on as it is.
            Some(l) => {
                if !l.stats.gate.stopping() {
                    l.begin(128 + libc::SIGTERM);
                }
            }
            // Not when a stop is already under way: that would be a second signal, "exit at once".
            None => {
                if !STOP_BEGUN.load(std::sync::atomic::Ordering::SeqCst) {
                    unsafe { libc::kill(libc::getpid(), libc::SIGTERM) };
                }
            }
        }
        std::thread::sleep(ORPHAN_GRACE);
        if let Some(l) = &leaving {
            say("openhydra-agent: the app that started this helper is gone and the stop is taking too long: leaving now");
            // `spawn_exit_when_stopped` sees "now" at its next look, departs and exits.
            l.stats.gate.stop_now();
            std::thread::sleep(ORPHAN_LEAVE_NOW);
        }
        exit_now(128 + libc::SIGTERM);
    });
    #[cfg(not(unix))]
    let _ = (app, leaving);
}

/// Exit with `code` at once: no destructors, no exit handlers (see [`spawn_departure_on_signal`]).
/// An engine this agent started itself is stopped first (Linux; [`stop_engines_we_started`]).
fn exit_now(code: i32) -> ! {
    // Payment channels: what billing changed since the last save (fix round 4, N7).
    openhydra_agent::paychan::run_exit_hooks();
    stop_engines_we_started();
    #[cfg(unix)]
    unsafe {
        libc::_exit(code)
    }
    #[cfg(not(unix))]
    std::process::exit(code)
}

/// The most a stopping agent waits for its departure to go out.
const DEPARTURE_WAIT: Duration = Duration::from_secs(2);

/// The most a stopping provider waits for its serve loop's withdrawal pass before it departs
/// ([`openhydra_agent::gate::Gate::withdrawn`]). The serve loop polls in 500 ms slices, so the pass
/// normally comes well within this.
const WITHDRAW_WAIT: Duration = Duration::from_millis(1000);

/// Consumer role: run the HTTP/SSE gateway until the process exits.
fn serve(
    net: NetworkHandle,
    stats: std::sync::Arc<TransferStats>,
    economy: std::sync::Arc<EconomyStats>,
    args: ServeArgs,
) -> Result<(), String> {
    // CLI flag wins; otherwise fall back to the env var (avoids depending on clap's `env`).
    let api_key = args.api_key.or_else(|| std::env::var("OPENHYDRA_API_KEY").ok()).filter(|k| !k.trim().is_empty());
    // M2.2(a): persist earned provider reputation across restarts if --db was given.
    let store = match &args.db {
        Some(path) => {
            let s = Store::open(path)
                .map_err(|e| format!("open reputation db {}: {e}", path.display()))?;
            eprintln!("openhydra-agent: reputation persisted at {}", path.display());
            Some(s)
        }
        None => None,
    };
    eprintln!(
        "openhydra-agent: gateway listening on http://{} (auth: {})",
        args.bind,
        if api_key.is_some() { "API key required on /v1/*" } else { "open" },
    );
    // H (Wave 2): warn loudly when the gateway is exposed without auth. We don't block
    // (loopback stays open by design), but a non-loopback bind with no API key is an OPEN
    // inference gateway — and with BYOK models mapped it's an open, operator-funded proxy to
    // paid frontier APIs. Mirrors the status endpoint's non-loopback warning.
    let exposed = args
        .bind
        .parse::<std::net::SocketAddr>()
        .map(|s| !s.ip().is_loopback())
        .unwrap_or(true); // unparseable → assume exposed
    if !exposed && api_key.is_none() {
        eprintln!(
            "openhydra-agent: note — no API key: any program on this machine can use this gateway \
             (web pages are refused). Set --api-key (or OPENHYDRA_API_KEY) to require one; the \
             desktop app does, with ~/.openhydra/gateway.key, which `openhydra connect`/`launch` use."
        );
    }
    if exposed && api_key.is_none() {
        eprintln!(
            "openhydra-agent: WARNING — gateway bound to a non-loopback address ({}) with NO API \
             key: /v1/* is OPEN to anyone who can reach it. Set --api-key (or OPENHYDRA_API_KEY).",
            args.bind
        );
        let byok_mapped = !args.byok.byok_anthropic_model.is_empty()
            || !args.byok.byok_gemini_model.is_empty()
            || !args.byok.byok_embedding_model.is_empty();
        if byok_mapped {
            eprintln!(
                "openhydra-agent: WARNING — BYOK models are mapped on this OPEN gateway: an \
                 unauthenticated caller who sends no X-Provider-Api-Key will spend YOUR operator \
                 key on paid APIs. Require auth before exposing BYOK."
            );
        }
    }
    let aup = args.aup.clone().into_policy();
    let rate_limit = args.rate_limit.into_config();
    let trusted_proxy = args.rate_limit.trusted_proxy;
    let embeddings = args.byok.embedding_config();
    let byok = args.byok.clone().into_config();
    // M2: imported-card routing (verified providers dialable by peer id without discovery).
    let mut cards = args.cards_file.clone().map(|p| {
        eprintln!("openhydra-agent: card imports at {}", p.display());
        openhydra_agent::cards::CardStore::new(p)
    });
    // Private swarms v2: the models this gateway's swarms advertise, routed as private cards; and
    // the gateway's own credentials when it owns a swarm.
    if let (Some(dir), Some(id)) = (args.swarms_dir.clone(), node_identity()) {
        let directory = openhydra_agent::swarm_sync::SwarmDirectory::new();
        let store = cards.get_or_insert_with(|| openhydra_agent::cards::CardStore::new(dir.join("no-imported-cards.json")));
        store.attach_swarm_directory(std::sync::Arc::clone(&directory));
        if let Ok(inbox) = net.enable_enroll() {
            openhydra_agent::swarm_sync::spawn_enroll_handler(dir.clone(), id.libp2p_peer_id.to_string(), inbox);
        }
        openhydra_agent::swarm_sync::spawn(
            dir,
            net.swarm_client(),
            directory,
            openhydra_agent::swarm_sync::SyncRole { consumer: Some(id), provider: None, sources: None, holder_reach: None },
        );
    }
    // M4-base: present a held swarm credential so a private provider serves us.
    let creds = args.swarms_dir.clone().map(|p| {
        eprintln!("openhydra-agent: swarm credentials from {}", p.display());
        openhydra_agent::swarms::CredentialStore::new(p)
    });
    // --allow-swarm-peers: the providers of this gateway's imported cards, and its own provider.
    if ALLOW_SWARM_PEERS.load(std::sync::atomic::Ordering::SeqCst) {
        if cards.is_none() && args.self_provider.is_none() && args.swarms_dir.is_none() {
            return Err("--allow-swarm-peers on a gateway needs --cards-file, --self-provider or --swarms-dir (the peers it may reach)".into());
        }
        let (cards, own, swarms) = (cards.clone(), args.self_provider.clone(), args.swarms_dir.clone());
        keep_credential_peers("this gateway's imported cards and swarms", move |now| {
            let mut peers = cards.as_ref().map(|c| c.provider_peer_ids(now)).unwrap_or_default();
            peers.extend(own.clone());
            // Fix plan A: its swarms' owner nodes, members (of swarms it owns) and waiting joiners.
            if let Some(dir) = swarms.as_ref() {
                peers.extend(openhydra_agent::swarms::swarm_peer_ids(dir, now));
            }
            peers
        });
    }
    // The own provider's address on this machine: checked (loopback only) and pinned before the
    // gateway takes a request, so the first one already finds it connected. After the fence above:
    // the pin dials at once, and a fenced gateway must already allow its own provider.
    if !args.self_provider_addr.is_empty() {
        let own = args.self_provider.as_deref().ok_or("--self-provider-addr needs --self-provider")?;
        net.pin_peer_addrs(own, &args.self_provider_addr).map_err(|e| format!("--self-provider-addr: {e}"))?;
        eprintln!("openhydra-agent: own provider dialled directly at {}", args.self_provider_addr.join(", "));
    }
    // Phase 0 device attestation of providers (opt-in).
    let provider_attest = if args.attest_providers {
        let mut trusted = vec![openhydra_agent::attest::binary_hash()
            .map_err(|e| format!("hash this binary for --attest-providers: {e}"))?];
        for h in &args.trusted_binary_hash {
            let bytes = hex::decode(h.trim()).map_err(|e| format!("--trusted-binary-hash {h}: {e}"))?;
            trusted.push(bytes.try_into().map_err(|_| format!("--trusted-binary-hash {h}: expected 32 bytes"))?);
        }
        eprintln!(
            "openhydra-agent: attesting providers (device badge only); trusting {} binary hash(es), incl. this build {}",
            trusted.len(),
            hex::encode(trusted[0]),
        );
        Some(trusted)
    } else {
        None
    };
    // The on-chain deployment paying receipts settle on: a bad configuration is a startup error (the
    // gateway reads it again from the same environment).
    let peg = std::env::var("OPENHYDRA_USDC_MICROS_PER_CREDIT").ok().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
    settlement_chain_for(peg, true)?;
    let index_url = args.tokenizer_index_url.as_deref().unwrap_or(openhydra_agent::tokenizer_index::DEFAULT_INDEX_URL);
    let hf_tokenizers = hf_tokenizers(index_url, &args.tokenizer_hf_base, !args.no_tokenizer_downloads)?;
    let seeds = seed_list(args.seed_list_url.as_deref().unwrap_or(openhydra_agent::seed_list::DEFAULT_SEED_URL))?;
    // Track A2-Logprob reference sets (opt-in). A bad file is a startup error, not a silent skip.
    let mut logprob_refs = Vec::new();
    for path in &args.logprob_reference {
        let r = openhydra_agent::prompt_score::load_reference(path)?;
        let matches = match (&r.set.identity, r.handles.is_empty()) {
            (Some(id), true) => format!("model {}", id.key()),
            (Some(id), false) => format!("model {}, names {}", id.key(), r.handles.join(", ")),
            (None, _) => format!("names {}", r.handles.join(", ")),
        };
        eprintln!(
            "openhydra-agent: log-prob checks for {} ({} texts, cut-off {:.2}x, {matches})",
            r.set.model_key,
            r.set.texts.len(),
            r.set.cutoff,
        );
        logprob_refs.push(r);
    }
    let logprob_registry = match &args.logprob_registry {
        Some(url) => {
            let key_file = args.logprob_registry_key_file.as_ref().expect("clap requires it");
            let key = std::fs::read_to_string(key_file).map_err(|e| format!("{}: {e}", key_file.display()))?;
            let pubkey = args.logprob_registry_pubkey.as_deref().expect("clap requires it");
            let client = openhydra_agent::registry_client::RegistryClient::new(url, &key, pubkey)?;
            eprintln!("openhydra-agent: log-prob round packs from registry {url}");
            Some(client)
        }
        None => None,
    };
    let assurance = openhydra_protocol::trust::AssurancePolicy {
        min_authenticity: openhydra_agent::gateway::parse_authenticity_tier(&args.min_authenticity)
            .expect("clap restricts --min-authenticity to A0..A2"),
        mode: if args.assurance == "gate" {
            openhydra_protocol::trust::PolicyMode::HardGate
        } else {
            openhydra_protocol::trust::PolicyMode::VerifyButRoute
        },
        ..openhydra_protocol::trust::AssurancePolicy::OPEN
    };
    if assurance != openhydra_protocol::trust::AssurancePolicy::OPEN {
        eprintln!(
            "openhydra-agent: provider floor {} ({})",
            assurance.min_authenticity.label(),
            if args.assurance == "gate" { "enforced" } else { "reported, not enforced" }
        );
    }
    // Payment channels: this node pays providers from channels opened from its wallet.
    let buyer = match args.channels.settings()? {
        Some((rpc, wallet, state, network, asset)) => {
            let limits = buyer_limits(&args.buyer_caps, &network)?;
            let me: [u8; 32] = net.public_key_bytes()?.try_into().map_err(|_| "the node key isn't an Ed25519 key")?;
            // G4 and the stop switch, for an early word in the log (never fatal: each deposit is
            // checked again before anything is signed).
            openhydra_agent::paychan::pin::at_start(&rpc, &network);
            let buyer = openhydra_agent::paychan::buyer::Buyer::new(wallet, openhydra_agent::paychan::svm::Address(me), rpc, Some(state.clone()), network.clone(), asset)?.with_limits(limits);
            eprintln!("openhydra-agent: payment channels on {network}: wallet {}, counts saved to {}", buyer.wallet(), state.display());
            // N10 (review 24 Dec): the limits in force, after the mainnet beta's clamp of the flags.
            eprintln!("openhydra-agent: payment channels: {}", limits_line(&buyer.limits()));
            Some(buyer)
        }
        None => None,
    };
    serve_http(net, economy, stats, &args.bind, api_key, store, aup, rate_limit, trusted_proxy, byok, embeddings, args.self_provider.clone(), cards, seeds, creds, provider_attest, logprob_refs, logprob_registry, hf_tokenizers, args.audit_replay == "on", assurance, buyer)
        .map_err(|e| format!("gateway on {}: {e}", args.bind))
}

/// The buyer's limits on `network` (a CAIP-2 id): the network's defaults
/// ([`openhydra_agent::paychan::buyer::Limits::for_network`]: the Mainnet Beta's caps on mainnet,
/// none on devnet), each replaced by its `--channel-max-…` flag when given (USDC, above 0).
fn buyer_limits(args: &BuyerCapArgs, network: &str) -> Result<openhydra_agent::paychan::buyer::Limits, String> {
    let usdc = |text: &Option<String>, flag: &str| -> Result<Option<u64>, String> {
        match text {
            None => Ok(None),
            Some(t) => match openhydra_agent::prices::parse_usdc(t).map_err(|e| format!("{flag}: {e}"))? {
                0 => Err(format!("{flag}: give an amount above 0")),
                micros => Ok(Some(micros)),
            },
        }
    };
    let mut limits = openhydra_agent::paychan::buyer::Limits::for_network(network);
    let set = |slot: &mut Option<u64>, value: Option<u64>| {
        if value.is_some() {
            *slot = value;
        }
    };
    set(&mut limits.max_channel_deposit, usdc(&args.channel_max_deposit, "--channel-max-deposit")?);
    set(&mut limits.max_wallet_deposit, usdc(&args.channel_max_wallet_deposit, "--channel-max-wallet-deposit")?);
    set(&mut limits.max_answer_charge, usdc(&args.channel_max_answer, "--channel-max-answer")?);
    set(&mut limits.max_price_per_mtok, usdc(&args.channel_max_price, "--channel-max-price")?);
    Ok(limits)
}

/// The buyer's limits, for the start log.
fn limits_line(l: &openhydra_agent::paychan::buyer::Limits) -> String {
    let usdc = |v: Option<u64>| v.map_or("no limit".to_string(), |m| format!("{} USDC", openhydra_agent::prices::format_usdc(m)));
    format!(
        "a channel holds at most {}, all channels together {}, an answer costs at most {}, a price is at most {} per million tokens",
        usdc(l.max_channel_deposit),
        usdc(l.max_wallet_deposit),
        usdc(l.max_answer_charge),
        usdc(l.max_price_per_mtok)
    )
}

/// Phase 3 (7 Dec 2026): whether a node fetches the signed bootstrap list.
#[cfg(test)]
mod first_announce_line_tests {
    use super::first_announce_line;

    #[test]
    fn a_paused_start_does_not_blame_the_engine() {
        // Shut: the engine was never asked, so nothing may say it "reported 0 models".
        let shut = first_announce_line(0, 0, true, "auto", 120);
        assert!(shut.contains("sharing is closed for now"), "{shut}");
        assert!(!shut.contains("reported 0 models") && !shut.contains("WARNING"), "{shut}");
        // Open with nothing to share: the warning stays.
        let empty = first_announce_line(0, 0, false, "auto", 120);
        assert!(empty.contains("WARNING") && empty.contains("reported 0 models") && empty.contains("every 120s"), "{empty}");
        // Open with only private models, and the usual case.
        assert!(first_announce_line(0, 2, false, "auto", 120).contains("serving 2 model(s) from auto, none announced"));
        assert_eq!(first_announce_line(3, 3, false, "auto", 120), "openhydra-agent: announced 3 model(s) from auto");
    }

    /// 12 Dec 2026, after the Linux run: a run that failed because the engine's system service is
    /// stopped ends with its own status and a marker line the app reads; a taken address still
    /// comes first; anything else is status 1 with no marker.
    #[test]
    fn a_stopped_service_failure_exits_with_its_own_status_and_marker() {
        use super::failure_exit;
        use openhydra_agent::engine_service::{NotStarted, EXIT_CODE};
        let why = NotStarted::ServiceStopped { unit: "ollama".into() };
        let (line, code) = failure_exit(None, Some(&why));
        assert_eq!(code, EXIT_CODE);
        let line = line.expect("a marker line");
        assert_eq!(NotStarted::in_lines([line.as_str()]), Some(why.clone()));
        let (line, code) = failure_exit(Some("127.0.0.1:16527"), Some(&why));
        assert_eq!(code, openhydra_agent::addr_in_use::EXIT_CODE);
        assert_eq!(line.as_deref(), Some("openhydra-agent: address in use: 127.0.0.1:16527"));
        assert_eq!(failure_exit(None, None), (None, 1));
    }

    /// 12 Dec 2026 (Linux): when the only engine is a stopped system service, the helper's failure
    /// says that first, with the command, instead of "is Ollama installed?".
    #[test]
    fn no_engine_says_a_stopped_service_first() {
        use super::no_engine_message;
        let note = openhydra_agent::engine_service::stopped_message("Ollama", "ollama");
        let m = no_engine_message(true, Some(&note));
        assert!(m.starts_with(&note), "{m}");
        assert!(!m.contains("is Ollama or LM Studio installed"), "{m}");
        assert!(no_engine_message(true, None).contains("is Ollama or LM Studio installed"));
        assert!(no_engine_message(false, None).contains("Tip: pass --engine-autostart"));
    }

    /// 12 Dec 2026 (after the Linux runs): with "Start engines automatically" off, auto mode that
    /// finds no engine still asks whether Ollama's system service is stopped, and if so that is why
    /// the run fails (the app shows it: exit 78 + marker). Without a service, unchanged. With
    /// autostart's own reason, that one, and the service isn't asked again.
    #[test]
    fn with_autostart_off_a_stopped_service_is_still_why_auto_mode_found_nothing() {
        use super::no_engine_failure;
        use openhydra_agent::engine_service::NotStarted;
        let stopped = || Some(NotStarted::ServiceStopped { unit: "ollama".into() });
        let (why, m) = no_engine_failure(false, None, stopped);
        assert_eq!(why, stopped());
        assert!(m.starts_with(&stopped().unwrap().message()), "{m}");
        // No service (macOS, Windows, a Linux without the unit): as before.
        let (why, m) = no_engine_failure(false, None, || None);
        assert_eq!(why, None);
        assert_eq!(m, super::no_engine_message(false, None));
        // Autostart left the engine alone itself: its reason, the service not asked again.
        let (why, _) = no_engine_failure(true, stopped(), || panic!("asked again"));
        assert_eq!(why, stopped());
        // Autostart ran and found no such reason (no service, or it couldn't start one): asked.
        assert_eq!(no_engine_failure(true, None, stopped).0, stopped());
    }

    /// The same for an engine chosen in Settings (`--engine-kind ollama`), on this computer: not
    /// answering + its service stopped → why; answering, no service, a running service, another
    /// engine, or an address off this computer → nothing (as before).
    #[test]
    fn with_autostart_off_a_chosen_engines_stopped_service_is_why() {
        use super::chosen_engine_service_stopped as why;
        use openhydra_agent::engine_service::{NotStarted, SystemService::*};
        let local = "http://127.0.0.1:11434";
        let stopped = Some(NotStarted::ServiceStopped { unit: "ollama".into() });
        assert_eq!(why("ollama", local, || false, |_| Stopped), stopped);
        assert_eq!(why("ollama", "http://localhost:11434", || false, |_| Stopped), stopped);
        assert_eq!(why("ollama", "http://[::1]:11434", || false, |_| Stopped), stopped);
        assert_eq!(why("ollama", local, || false, |_| Running), None);
        assert_eq!(why("ollama", local, || false, |_| Absent), None);
        assert_eq!(why("ollama", local, || true, |_| panic!("an engine that answers isn't asked about")), None);
        assert_eq!(why("ollama", "http://192.168.1.20:11434", || false, |_| Stopped), None, "another computer's Ollama");
        assert_eq!(why("ollama", "http://gpu-box:11434", || false, |_| Stopped), None);
        assert_eq!(why("llama.cpp", "http://127.0.0.1:8080", || false, |_| Stopped), None, "no service known");
    }
}

/// Live run 10 Dec, defect 4: commands that start no node make no network request (here: they never
/// start fetching OpenHydra's signed bootstrap list). Each runs as typed, on the public network (no
/// `--bootstrap-list-url off`), with fetching made to panic on this thread.
/// Live run 10 Dec, defect 6: the `--no-openhydra-relays` line says what is true: with a bootstrap
/// of your own listed, its relay can still reach this node.
/// Live run 10 Dec, A7: the group commands' help says what they do.
#[cfg(test)]
mod swarm_help_tests {
    use super::*;
    use clap::CommandFactory;

    fn help(path: &[&str]) -> String {
        let mut c = Cli::command();
        for p in path {
            c = c.find_subcommand(p).unwrap_or_else(|| panic!("{p}")).clone();
        }
        c.render_long_help().to_string()
    }

    #[test]
    fn group_command_help_matches_what_they_do() {
        // `deny` takes no grant and no validity: they mean nothing there.
        let deny = help(&["swarm", "deny"]);
        assert!(!deny.contains("--grant") && !deny.contains("--ttl-secs"), "{deny}");
        assert!(Cli::try_parse_from(["openhydra-agent", "swarm", "deny", "--swarm", "a", "--member", "b", "--grant", "member"]).is_err());
        // `approve` says a removed key can't come back, where a bundled request code comes from, and
        // what each key of a bundle gets under the default grant.
        let approve = help(&["swarm", "approve"]);
        assert!(approve.contains("can never be approved again"), "{approve}");
        assert!(approve.contains("swarm request-bundle"), "{approve}");
        assert!(approve.contains("each key gets at most what its role allows"), "{approve}");
        // And the command that makes the bundle exists.
        assert!(help(&["swarm", "request-bundle"]).contains("openhydra:enroll-bundle:"));
    }

    /// The bundle the CLI makes is approved by `approve --request` (and its roles keep their caps).
    #[test]
    fn a_cli_request_bundle_is_approved_from_the_cli() {
        let dir = tempfile::tempdir().unwrap();
        let p = |n: &str| dir.path().join(n).to_str().unwrap().to_string();
        let swarms = p("swarms");
        let owner = openhydra_agent::swarms::create_swarm(std::path::Path::new(&swarms), "team", now_ms()).unwrap();
        let (bundle, code) = request_bundle_from(&SwarmRequestBundleArgs {
            label: "laptop".into(),
            swarm: Some(owner.swarm_public_key.clone()),
            consume_key: Some(p("consumer.key").into()),
            provide_key: Some(p("provider.key").into()),
            control_key: None,
        }, now_ms())
        .unwrap();
        assert!(bundle.starts_with("openhydra:enroll-bundle:") && !code.is_empty());
        run_cli(Cli::try_parse_from(["openhydra-agent", "--identity", &p("owner.key"), "swarm", "approve", "--swarm", &owner.swarm_public_key, "--request", &bundle, "--expect-code", &code, "--swarms-dir", &swarms]).unwrap()).unwrap();
    }

    fn now_ms() -> u64 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64
    }
}

#[cfg(test)]
mod no_relays_line_tests {
    #[test]
    fn the_line_says_whether_a_relay_of_your_own_can_reach_this_node() {
        let none = super::no_openhydra_relays_line(&[]);
        assert!(none.ends_with("reachable from outside only directly, or from the same network"), "{none}");
        let ours = openhydra_network::relay::bootstrap_relay_peer_ids().into_iter().next().map(|p| format!("/ip4/45.79.190.172/tcp/4001/p2p/{p}")).unwrap();
        assert_eq!(super::no_openhydra_relays_line(&[ours]), none, "OpenHydra's own bootstrap isn't a relay of yours");
        let own = "/ip4/203.0.113.7/tcp/4001/p2p/12D3KooWNBoxWMQhqXeqYhDFNg5JbdUB6kUcbGRu3jZ4vZ2Qn5bA".to_string();
        let with = super::no_openhydra_relays_line(&[own]);
        assert!(with.contains("directly, or through a relay of your own (1 bootstrap you gave"), "{with}");
        assert!(!with.contains("only directly"), "{with}");
    }
}

#[cfg(test)]
mod offline_commands_tests {
    use super::*;

    fn run(args: &[&str]) -> Result<(), String> {
        openhydra_agent::bootstrap_list::forbid_network_on_this_thread();
        run_cli(Cli::try_parse_from(args).unwrap_or_else(|e| panic!("{args:?}: {e}")))
    }

    #[test]
    fn offline_commands_never_fetch_the_bootstrap_list() {
        let dir = tempfile::tempdir().unwrap();
        let id = dir.path().join("id.key");
        let id = id.to_str().unwrap();
        let swarms = dir.path().join("swarms");
        let swarms = swarms.to_str().unwrap();
        let cards = dir.path().join("cards.json");
        let cards = cards.to_str().unwrap();
        // Each may succeed or fail on its own terms; none may reach for the network.
        let _ = run(&["openhydra-agent", "--identity", id, "peer-id"]);
        let _ = run(&["openhydra-agent", "--identity", id, "card", "verify", "--magnet", "openhydra:card:AAAA"]);
        let _ = run(&["openhydra-agent", "--identity", id, "card", "summary", "--magnet", "openhydra:card:AAAA"]);
        let _ = run(&["openhydra-agent", "--identity", id, "card", "import", "--magnet", "openhydra:card:AAAA", "--cards-file", cards]);
        run(&["openhydra-agent", "--identity", id, "swarm", "create", "--label", "team", "--swarms-dir", swarms]).unwrap();
        run(&["openhydra-agent", "--identity", id, "swarm", "list", "--swarms-dir", swarms]).unwrap();
        let _ = run(&["openhydra-agent", "--identity", id, "swarm", "request", "--label", "me", "--swarms-dir", swarms]);
        let _ = run(&["openhydra-agent", "--identity", id, "check-bootstraps", "not-an-address"]);
    }
}

#[cfg(test)]
mod bootstrap_list_url_tests {
    use super::Cli;
    use clap::Parser;

    use openhydra_network::bootstrap_list::{Bootstrap, BootstrapList, FORMAT};

    fn node(args: &[&str]) -> super::NodeArgs {
        let mut argv = vec!["openhydra-agent"];
        argv.extend_from_slice(args);
        argv.push("peer-id");
        Cli::try_parse_from(argv).unwrap().node
    }

    fn url(args: &[&str]) -> Option<String> {
        node(args).bootstrap_list_url(None)
    }

    /// The hole-punch switches (hole-punch plan, 20 Dec 2026): one flag per work item, on by default,
    /// and the kill switch; parsed into the network's process-wide setting.
    #[test]
    fn punch_switches_are_flags_on_by_default_with_one_kill_switch() {
        let c = node(&[]).punch_config();
        assert_eq!(c, openhydra_network::punch::PunchConfig::default());
        assert!(!c.legacy && c.address_book && c.fresh_quic && c.retry && c.tcp_repair && c.router_probe && c.ipv6);
        let c = node(&["--punch-retry", "off", "--punch-ipv6", "off"]).punch_config();
        assert!(!c.retry && !c.ipv6 && c.address_book && c.fresh_quic && c.tcp_repair && c.router_probe);
        let c = node(&["--punch-address-book", "off", "--punch-fresh-quic", "off", "--punch-tcp-repair", "off", "--punch-router-probe", "off"]).punch_config();
        assert!(!c.address_book && !c.fresh_quic && !c.tcp_repair && !c.router_probe && c.retry);
        assert!(node(&["--punch-legacy"]).punch_config().legacy);
        let s = openhydra_network::punch::PunchSwitches::from_config(&node(&["--punch-legacy"]).punch_config());
        assert!(s.legacy && !s.address_book && !s.retry, "the kill switch turns every item off");
        assert!(Cli::try_parse_from(["openhydra-agent", "--punch-retry", "maybe", "peer-id"]).is_err(), "only on or off");
        // Work item F's rule (decision 12, amended): global by default, temporary only by the flag.
        assert!(!node(&[]).ipv6_temporary_only);
        assert!(node(&["--ipv6-temporary-only"]).ipv6_temporary_only);
        // Work item C's consumer-side extras: off by default (owner's decision 9), each by its flag.
        assert!(!c_default_extra(&node(&[]).punch_config()));
        let c = node(&["--punch-hold-relay-dial", "on", "--punch-retry-circuit", "on"]).punch_config();
        assert!(c.hold_relay_dial && c.retry_circuit);
        let s = openhydra_network::punch::PunchSwitches::from_config(&node(&["--punch-retry-circuit", "on", "--punch-retry", "off"]).punch_config());
        assert!(!s.retry_circuit, "part of the retried punch: off with it");
    }

    fn c_default_extra(c: &openhydra_network::punch::PunchConfig) -> bool {
        c.hold_relay_dial || c.retry_circuit
    }

    /// `--no-openhydra-relays` is its own switch: off by default, and it keeps the node on the public
    /// network (it still starts from the signed bootstrap list), unlike `--public-relays off`.
    #[test]
    fn no_openhydra_relays_keeps_the_public_network() {
        assert!(!node(&[]).no_openhydra_relays);
        assert!(node(&["--no-openhydra-relays"]).no_openhydra_relays);
        assert_eq!(url(&["--no-openhydra-relays"]), url(&[]));
        assert!(url(&["--no-openhydra-relays"]).is_some());
        assert!(url(&["--public-relays", "off"]).is_none());
    }

    /// A list naming one bootstrap that isn't built into this release (a test peer id per test: the
    /// lists set here are process-wide).
    fn list_with(peer: &str, ip: &str) -> BootstrapList {
        BootstrapList {
            format: FORMAT,
            sequence: 7,
            issued_ms: 1,
            bootstraps: vec![Bootstrap { peer_id: peer.into(), addrs: vec![format!("/ip4/{ip}/tcp/4001/p2p/{peer}")], region: "eu".into(), label: String::new() }],
        }
    }

    fn test_key() -> ed25519_dalek::SigningKey {
        ed25519_dalek::SigningKey::from_bytes(&[11; 32])
    }

    fn test_pinned() -> String {
        hex::encode(test_key().verifying_key().to_bytes())
    }

    #[test]
    fn only_the_public_network_fetches_the_bootstrap_list() {
        let default = Some(openhydra_agent::bootstrap_list::DEFAULT_URL.to_string());
        let us = "/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb";
        let own = "/ip4/203.0.113.7/tcp/4001/p2p/12D3KooWRBhwfeP2Y4TCx1SM6s9rUoHhR5STiGwxBhgFRcw3UERE";
        assert_eq!(url(&[]), default, "no --bootstrap: OpenHydra's public network");
        assert_eq!(url(&["--bootstrap", us]), default, "one of OpenHydra's bootstraps");
        assert_eq!(url(&["--bootstrap", own]), None, "a private deployment's own bootstraps only");
        assert_eq!(url(&["--bootstrap", own, "--public-relays", "on"]), default);
        assert_eq!(url(&["--public-relays", "off"]), None);
        assert_eq!(url(&["--bootstrap-list-url", "off"]), None);
        assert_eq!(url(&["--bootstrap-list-url", "http://127.0.0.1:8080/b.json"]).as_deref(), Some("http://127.0.0.1:8080/b.json"));
        assert_eq!(url(&["--allow-swarm-peers"]), None, "a fenced node");
        // Review 7 Dec (A2): the other fences, with OpenHydra's own bootstrap too.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("f").display().to_string();
        assert_eq!(url(&["--allow-peers-file", &file]), None, "a peer allowlist");
        assert_eq!(url(&["--allow-peers-file", &file, "--bootstrap", us]), None);
        assert_eq!(url(&["--private-network-key-file", &file]), None, "a private network key");
        assert_eq!(url(&["--private-network-key-file", &file, "--bootstrap", us, "--public-relays", "on"]), None);
        // Review 7 Dec (A2): a --bootstrap naming only a bootstrap the kept list added since this
        // release: the public network once the kept list is counted, not a private deployment.
        let added = "12D3KooWCexakn992Rk1Gh1jx9SvzZVsjzt6KMuvRjMapx34GwGd";
        let kept = list_with(added, "81.2.69.144");
        let only_added = format!("/ip4/81.2.69.144/tcp/4001/p2p/{added}");
        assert_eq!(url(&["--bootstrap", &only_added]), None, "no list kept: it is nobody we know");
        assert_eq!(node(&["--bootstrap", &only_added]).bootstrap_list_url(Some(&kept)), default, "in the kept list: OpenHydra's");
        assert_eq!(node(&["--bootstrap", own]).bootstrap_list_url(Some(&kept)), None, "the kept list doesn't make others' public");
        assert_eq!(node(&["--bootstrap", &only_added, "--allow-swarm-peers"]).bootstrap_list_url(Some(&kept)), None, "fenced all the same");
        assert_eq!(node(&["--bootstrap", &only_added, "--public-relays", "off"]).bootstrap_list_url(Some(&kept)), None);
    }

    /// Review 7 Dec (A2): a node given only a bootstrap that the kept list added starts from that
    /// list, so the network layer then counts it as OpenHydra's too: public network id, the
    /// production relays, and its bootstraps replaced by the list's. Nothing fetched at start (a
    /// list is kept; the refresher's first check is a minute away, at a local URL).
    #[test]
    fn a_node_given_a_bootstrap_only_the_kept_list_names_is_on_the_public_network_throughout() {
        let added = "12D3KooWCX7zUBD7qq9YzWWj5Yo6QoxMFgTgyEYHJv2GiBwrnGdD";
        let list = list_with(added, "81.2.69.142");
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("bootstrap-list.json");
        std::fs::write(&cache, openhydra_network::bootstrap_list::sign(&list, &test_key()).unwrap()).unwrap();
        let addr = format!("/ip4/81.2.69.142/tcp/4001/p2p/{added}");
        let local = "http://127.0.0.1:9/bootstrap-list.json";
        let n = node(&["--bootstrap", &addr, "--bootstrap-list-url", local]);
        assert_eq!(n.apply_bootstrap_list(cache, &test_pinned()).as_deref(), Some(local));
        assert_eq!(openhydra_network::bootstrap_list::signed(), Some(&list));
        let pid = openhydra_network::fence::peer_id_in(&addr).unwrap();
        let peers = vec![(pid, addr.parse().unwrap())];
        let auto = openhydra_network::relay::PublicRelays::Auto;
        assert!(openhydra_network::relay::uses_public_network(&peers, auto));
        assert_eq!(openhydra_network::relay::network_id(&peers, true), "public");
        assert!(openhydra_network::relay::bootstrap_relay_peer_ids().contains(&pid), "what node.rs replaces with the list's");
        assert!(openhydra_network::relay::relay_addrs(&peers, auto).iter().any(|a| a.to_string() == addr));
    }

    /// Review 7 Dec (A3): a private deployment never starts from the signed list or fetches it, but
    /// keeps away from every bootstrap the kept list names, built in or not.
    #[test]
    fn a_private_node_fences_off_the_kept_lists_bootstraps_without_using_them() {
        let added = "12D3KooWCb3HcUg8S8Sn8bmEWr81hgj7VqfteJE6sKgvmZzTXbwv";
        let list = list_with(added, "81.2.69.143");
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("bootstrap-list.json");
        std::fs::write(&cache, openhydra_network::bootstrap_list::sign(&list, &test_key()).unwrap()).unwrap();
        let addr = format!("/ip4/81.2.69.143/tcp/4001/p2p/{added}");
        assert!(!openhydra_agent::is_openhydra_bootstrap(&addr), "not built in");
        let own = "/ip4/203.0.113.7/tcp/4001/p2p/12D3KooWRBhwfeP2Y4TCx1SM6s9rUoHhR5STiGwxBhgFRcw3UERE";
        let n = node(&["--bootstrap", own, "--bootstrap", &addr, "--public-relays", "off", "--bootstrap-list-url", "http://127.0.0.1:9/b.json"]);
        assert_eq!(n.apply_bootstrap_list(cache, &test_pinned()), None, "not fetched, not started from");
        assert_eq!(openhydra_network::bootstrap_list::fence_only(), Some(&list));
        assert!(openhydra_network::bootstrap_list::signed().is_none_or(|s| !s.peer_ids().contains(&added.parse().unwrap())), "never set_signed");
        assert!(openhydra_agent::is_openhydra_bootstrap(&addr), "now kept away from");
        let pid = openhydra_network::fence::peer_id_in(&addr).unwrap();
        let (kept, dropped) = openhydra_network::relay::without_public_bootstraps(vec![(pid, addr.parse().unwrap())]);
        assert!(kept.is_empty() && dropped.len() == 1, "dropped from a private deployment's bootstraps");
        assert!(!openhydra_network::relay::uses_public_network(&[(pid, addr.parse().unwrap())], openhydra_network::relay::PublicRelays::Auto), "still not the public network");
    }
}

#[cfg(test)]
mod channel_args_tests {
    use super::{public_endpoint_warning, Cli, Role};
    use clap::Parser;
    use openhydra_agent::paychan::svm;

    fn provide(extra: &[&str]) -> super::ProvideArgs {
        let mut argv = vec!["openhydra-agent", "provide"];
        argv.extend_from_slice(extra);
        match Cli::try_parse_from(argv).unwrap().role {
            Role::Provide(a) => a,
            _ => panic!("provide"),
        }
    }

    fn wallet(dir: &std::path::Path) -> String {
        let p = dir.join("w.json");
        std::fs::write(&p, serde_json::to_string(&ed25519_dalek::SigningKey::from_bytes(&[7; 32]).to_keypair_bytes().to_vec()).unwrap()).unwrap();
        p.to_string_lossy().into_owned()
    }

    /// G8: on mainnet only USDC, refused at start with a message; USDC (the default) taken.
    #[test]
    fn a_mainnet_asset_other_than_usdc_is_refused_at_start() {
        let dir = tempfile::tempdir().unwrap();
        let (w, state) = (wallet(dir.path()), dir.path().join("channels.json").to_string_lossy().into_owned());
        let base = ["--channel-rpc", "http://127.0.0.1:9", "--channel-wallet", &w, "--channel-state", &state, "--channel-network", "mainnet"];
        let mut other = base.to_vec();
        other.extend(["--channel-asset", svm::USDC_DEVNET]);
        let err = provide(&other).channels.settings().err().unwrap();
        assert!(err.contains("only USDC") && err.contains(svm::USDC_MAINNET), "{err}");
        let (_, _, _, network, asset) = provide(&base).channels.settings().unwrap().unwrap();
        assert_eq!((network.as_str(), asset.to_string().as_str()), (svm::NETWORK_MAINNET, svm::USDC_MAINNET));
        let mut usdc = base.to_vec();
        usdc.extend(["--channel-asset", svm::USDC_MAINNET]);
        assert!(provide(&usdc).channels.settings().is_ok());
        // Devnet takes any token (test tokens).
        let devnet = ["--channel-rpc", "http://127.0.0.1:9", "--channel-wallet", &w, "--channel-state", &state, "--channel-asset", svm::USDC_MAINNET];
        assert!(provide(&devnet).channels.settings().is_ok());
    }

    /// B3: a state file named for the other network is refused at start.
    #[test]
    fn a_state_file_of_the_other_network_is_refused_at_start() {
        let dir = tempfile::tempdir().unwrap();
        let w = wallet(dir.path());
        let devnet_file = dir.path().join("channels-provider-devnet.json").to_string_lossy().into_owned();
        let err = provide(&["--channel-rpc", "http://127.0.0.1:9", "--channel-wallet", &w, "--channel-state", &devnet_file, "--channel-network", "mainnet"]).channels.settings().err().unwrap();
        assert!(err.contains("named for devnet"), "{err}");
        assert!(provide(&["--channel-rpc", "http://127.0.0.1:9", "--channel-wallet", &w, "--channel-state", &devnet_file]).channels.settings().is_ok());
    }

    /// G3: a list in the flag; the public mainnet endpoint is warned about on mainnet only.
    #[test]
    fn the_rpc_flag_takes_a_list_and_the_public_endpoint_is_warned_about() {
        let dir = tempfile::tempdir().unwrap();
        let (w, state) = (wallet(dir.path()), dir.path().join("c.json").to_string_lossy().into_owned());
        let (rpc, ..) = provide(&["--channel-rpc", "http://127.0.0.1:9,http://127.0.0.1:10", "--channel-wallet", &w, "--channel-state", &state]).channels.settings().unwrap().unwrap();
        assert_eq!(rpc.shown_endpoints(), vec!["http://127.0.0.1:9", "http://127.0.0.1:10"]);
        assert!(public_endpoint_warning(svm::NETWORK_MAINNET, "https://mainnet.helius-rpc.com/?api-key=x, https://api.mainnet-beta.solana.com").unwrap().contains("rate-limited"));
        assert!(public_endpoint_warning(svm::NETWORK_MAINNET, "https://mainnet.helius-rpc.com/?api-key=x").is_none());
        assert!(public_endpoint_warning(svm::NETWORK_DEVNET, "https://api.devnet.solana.com").is_none());
        assert!(provide(&["--channel-rpc", " , ", "--channel-wallet", &w, "--channel-state", &state]).channels.settings().err().unwrap().contains("no endpoint"));
    }

    /// B5 and G2: the seller's limits, by flag, with their defaults.
    #[test]
    fn the_sellers_limits_have_flags_and_defaults() {
        let a = provide(&[]);
        assert_eq!((a.channel_min_top_up.as_str(), a.channel_max_deposits_per_hour, a.channel_max_open, a.channel_max_open_per_peer, a.channel_idle_close_secs, a.channel_max_priority_fee), ("1.00", 6, 100, 2, 604_800, 100_000));
        let a = provide(&["--channel-min-top-up", "2.5", "--channel-max-open", "3", "--channel-max-open-per-peer", "1", "--channel-idle-close-secs", "0", "--channel-max-priority-fee", "5000", "--channel-max-deposits-per-hour", "2"]);
        assert_eq!((a.channel_min_top_up.as_str(), a.channel_max_deposits_per_hour, a.channel_max_open, a.channel_max_open_per_peer, a.channel_idle_close_secs, a.channel_max_priority_fee), ("2.5", 2, 3, 1, 0, 5_000));
        assert_eq!(openhydra_agent::paychan::seller::Limits::agent().min_top_up, 1_000_000, "the flag's default is the agent's");
        // Fix round 4: the loss bound's flags and their defaults (the same as the desk's own).
        let a = provide(&[]);
        assert_eq!(
            (a.channel_max_unpaid_new.as_str(), a.channel_idle_close_unpaid_secs, a.channel_max_open_unpaid, a.channel_max_write_off_per_day.as_str()),
            ("0.10", 3_600, 20, "2.00")
        );
        let l = openhydra_agent::paychan::seller::Limits::agent();
        assert_eq!((l.idle_close_unpaid_ms, l.max_open_unpaid, l.max_write_off_per_day, l.max_write_off_per_buyer), (3_600_000, 20, 2_000_000, 200_000));
        assert_eq!(openhydra_agent::paychan::seller::DEFAULT_MAX_UNPAID_NEW, 100_000, "fix round 5");
        let a = provide(&["--channel-max-unpaid-new", "0", "--channel-idle-close-unpaid-secs", "0", "--channel-max-open-unpaid", "0", "--channel-max-write-off-per-day", "0"]);
        assert_eq!((a.channel_max_unpaid_new.as_str(), a.channel_idle_close_unpaid_secs, a.channel_max_open_unpaid, a.channel_max_write_off_per_day.as_str()), ("0", 0, 0, "0"));
    }

    /// L1 (review 23 Dec): on mainnet every RPC endpoint is https, except one on this machine; a
    /// plain http one (whose answers anyone on the path could change) is refused at start.
    #[test]
    fn a_plain_http_rpc_is_refused_on_mainnet_except_on_this_machine() {
        let dir = tempfile::tempdir().unwrap();
        let (w, state) = (wallet(dir.path()), dir.path().join("channels-mainnet.json").to_string_lossy().into_owned());
        let with = |rpc: &str, network: &str| provide(&["--channel-rpc", rpc, "--channel-wallet", &w, "--channel-state", &state, "--channel-network", network]).channels.settings().map(|_| ());
        let err = with("https://rpc.example.com,http://rpc.example.com", "mainnet").unwrap_err();
        assert!(err.contains("https") && err.contains("http://rpc.example.com"), "{err}");
        for local in ["http://127.0.0.1:9", "http://localhost:9", "http://[::1]:9"] {
            assert!(with(local, "mainnet").is_ok(), "{local}");
        }
        assert_eq!(super::plain_http_refusal(svm::NETWORK_DEVNET, "http://rpc.example.com"), None, "devnet: test money");
        assert!(super::plain_http_refusal(svm::NETWORK_MAINNET, "https://a.example.com, http://localhost.example.com").is_some(), "a name that only starts like localhost");
    }

    /// M3 (review 23 Dec): the endpoint list (which can hold a key) can come from a file only its
    /// owner can read, instead of the command line.
    #[test]
    fn the_rpc_list_can_come_from_a_file_only_its_owner_reads() {
        let dir = tempfile::tempdir().unwrap();
        let (w, state) = (wallet(dir.path()), dir.path().join("channels.json").to_string_lossy().into_owned());
        let file = dir.path().join("rpc.txt");
        std::fs::write(&file, "http://127.0.0.1:9/?api-key=SECRET\n").unwrap();
        let f = file.to_string_lossy().into_owned();
        let with = || provide(&["--channel-rpc-file", &f, "--channel-wallet", &w, "--channel-state", &state]).channels.settings();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
            let err = with().err().unwrap();
            assert!(err.contains("chmod 600") && !err.contains("SECRET"), "{err}");
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let (rpc, ..) = with().unwrap().unwrap();
        assert_eq!(rpc.endpoint_urls(), vec!["http://127.0.0.1:9/?api-key=SECRET".to_string()]);
        assert!(Cli::try_parse_from(["openhydra-agent", "provide", "--channel-rpc", "x", "--channel-rpc-file", "y"]).is_err(), "one or the other");
    }

    /// The app passes the endpoint list in `OPENHYDRA_CHANNEL_RPC`, not on the command line (where
    /// `ps` shows it): read when `--channel-rpc` (and `--channel-rpc-file`) isn't given, with the
    /// wallet; the flag wins when both are set. (The only test that sets the variable: every other
    /// test reading the settings gives the flag or the file.)
    #[test]
    fn the_rpc_list_can_come_from_the_environment_and_the_flag_wins() {
        let dir = tempfile::tempdir().unwrap();
        let (w, state) = (wallet(dir.path()), dir.path().join("channels.json").to_string_lossy().into_owned());
        std::env::set_var("OPENHYDRA_CHANNEL_RPC", "http://127.0.0.1:9/?api-key=FROM-ENV");
        // As `main` does first: taken, and gone from the environment (N12), so nothing this agent
        // starts (`ps`, `pmset`, `systemctl`, an engine) inherits the key.
        super::take_channel_rpc_env();
        assert!(std::env::var("OPENHYDRA_CHANNEL_RPC").is_err(), "removed from the environment");
        let from_env = provide(&["--channel-wallet", &w, "--channel-state", &state]).channels.settings();
        let flag = provide(&["--channel-rpc", "http://127.0.0.1:8/", "--channel-wallet", &w, "--channel-state", &state]).channels.settings();
        let no_wallet = provide(&[]).channels.settings();
        *super::CHANNEL_RPC_TAKEN.lock().unwrap() = None;
        let (rpc, ..) = from_env.unwrap().unwrap();
        assert_eq!(rpc.endpoint_urls(), vec!["http://127.0.0.1:9/?api-key=FROM-ENV".to_string()]);
        let (rpc, ..) = flag.unwrap().unwrap();
        assert_eq!(rpc.endpoint_urls(), vec!["http://127.0.0.1:8/".to_string()], "the flag wins");
        assert!(no_wallet.unwrap().is_none(), "without a wallet the variable alone starts nothing");
    }

    fn serve(extra: &[&str]) -> super::ServeArgs {
        let mut argv = vec!["openhydra-agent", "serve"];
        argv.extend_from_slice(extra);
        match Cli::try_parse_from(argv).unwrap().role {
            Role::Serve(a) => a,
            _ => panic!("serve"),
        }
    }

    /// B4 and B6: the buyer's caps, by flag in decimal USDC; unset keeps the network's defaults
    /// (mainnet 10 / 25 / 0.50 / 50 per million tokens, devnet none).
    #[test]
    fn the_buyers_limits_have_flags_and_the_networks_defaults() {
        use openhydra_agent::paychan::buyer::Limits;
        let main = super::buyer_limits(&serve(&[]).buyer_caps, svm::NETWORK_MAINNET).unwrap();
        assert_eq!(main, Limits::for_network(svm::NETWORK_MAINNET));
        assert_eq!((main.max_channel_deposit, main.max_wallet_deposit, main.max_answer_charge, main.max_price_per_mtok), (Some(10_000_000), Some(25_000_000), Some(500_000), Some(50_000_000)));
        assert_eq!(super::buyer_limits(&serve(&[]).buyer_caps, svm::NETWORK_DEVNET).unwrap(), Limits::default(), "devnet: no limit unless set");
        let set = serve(&["--channel-max-deposit", "2.5", "--channel-max-wallet-deposit", "4", "--channel-max-answer", "0.05", "--channel-max-price", "12.345678"]);
        for network in [svm::NETWORK_MAINNET, svm::NETWORK_DEVNET] {
            let l = super::buyer_limits(&set.buyer_caps, network).unwrap();
            assert_eq!((l.max_channel_deposit, l.max_wallet_deposit, l.max_answer_charge, l.max_price_per_mtok), (Some(2_500_000), Some(4_000_000), Some(50_000), Some(12_345_678)), "{network}");
            assert_eq!(l.max_grace_secs, Limits::for_network(network).max_grace_secs, "the grace cap isn't a flag");
        }
        let one = super::buyer_limits(&serve(&["--channel-max-answer", "1"]).buyer_caps, svm::NETWORK_MAINNET).unwrap();
        assert_eq!((one.max_channel_deposit, one.max_answer_charge), (Some(10_000_000), Some(1_000_000)), "one flag leaves the others' defaults");
        for bad in [["--channel-max-deposit", "0"], ["--channel-max-wallet-deposit", "lots"], ["--channel-max-answer", "0.0000001"], ["--channel-max-price", "1,5"]] {
            let err = super::buyer_limits(&serve(&bad).buyer_caps, svm::NETWORK_MAINNET).unwrap_err();
            assert!(err.starts_with(bad[0]), "{err}");
        }
        assert!(super::limits_line(&main).contains("at most 10.00 USDC") && super::limits_line(&Limits::default()).contains("no limit"));
    }
}
