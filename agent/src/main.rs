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
fn default_cards_file() -> std::path::PathBuf {
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).unwrap_or_else(|| ".".into());
    std::path::PathBuf::from(home).join(".openhydra").join("cards.json")
}

impl NodeArgs {
    /// Build a [`NodeConfig`], overriding defaults only where a flag was given.
    fn into_config(self) -> NodeConfig {
        if self.no_mdns {
            // A process-wide setting (see `disable_mdns`), applied before any node starts.
            openhydra_network::node::disable_mdns();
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
    /// isn't 127.0.0.1:9464. The desktop app's agents use a random token it never writes down: use
    /// its Announce now button instead. No swarm.
    Announce(ControlArgs),
    /// Read a running gateway's model list from a bootstrap now, instead of at its next pull (up to
    /// 5 minutes away while it is idle). For a gateway you started yourself with `--status-bind`
    /// and OPENHYDRA_STATUS_TOKEN set, as for `announce`; run this with the same token, and
    /// `--status-url` set to that address if it isn't 127.0.0.1:9465. In the desktop app, use the
    /// Refresh button on the Models view. No swarm.
    Refresh(ControlArgs),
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
    /// (Owner) Approve an enrollment request into a signed credential. Prints the `openhydra:cred:...`
    /// magnet to send back to the member.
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
    Deny(SwarmDecideArgs),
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
struct SwarmApproveArgs {
    /// The swarm (group public key) to approve into — must be one you own.
    #[arg(long)]
    swarm: String,
    /// The enrollment request (magnet or JSON) the member sent.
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
    /// serve access. Granting "both" is two approvals — run this once per request (the member sends a
    /// consume request from their consumer key and a control request from their control key).
    #[arg(long, default_value = "member")]
    grant: String,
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

/// `announce` / `refresh`: where the running agent's status endpoint is.
#[derive(clap::Args, Debug)]
struct ControlArgs {
    /// The agent's `--status-bind` address: host:port or an http:// URL, on loopback only
    /// (127.0.0.1, [::1] or localhost). Default 127.0.0.1:9464 for `announce`, 127.0.0.1:9465 for
    /// `refresh`.
    #[arg(long = "status-url")]
    status_url: Option<String>,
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
    let url = control_url(base, action)?;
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
    use super::{control_targets, control_token, control_url, send_control};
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
    // PQC0.2: keep secret key material off disk (core dumps / swap) before anything
    // loads or generates the identity key. Best-effort; never fails startup.
    openhydra_agent::harden_process();
    if let Err(e) = run() {
        eprintln!("openhydra-agent: {e}");
        std::process::exit(1);
    }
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
    let cli = Cli::parse();
    // Roles that need no swarm are handled (and returned) before starting the network:
    //  • `peer-id` (#7) resolves the identity's libp2p PeerId so the desktop can wire
    //    `serve --self-provider <id>` for the self-serve credit skip.
    //  • `launch` just execs a coding tool wired to the local gateway.
    //  • `connect` writes an OpenHydra block into a coding tool's config file and exits.
    let role = match cli.role {
        Role::Announce(args) => return control(args, "announce", "127.0.0.1:9464"),
        Role::Refresh(args) => return control(args, "refresh", "127.0.0.1:9465"),
        Role::PeerId => {
            let config = cli.node.into_config();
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
        Role::NetworkKey(args) => {
            let fingerprint = write_network_key(&args.out)?;
            println!("private network key written to {} (fingerprint {fingerprint})", args.out.display());
            println!("Copy it to every node of the deployment and run each with --private-network-key-file.");
            return Ok(());
        }
        Role::Card(args) => {
            // `card export` / `card verify`. No swarm.
            let config = cli.node.into_config();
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
                    let out = openhydra_agent::cards::run_export(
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
                    )?;
                    if let Some(path) = &a.out {
                        let written = openhydra_agent::cards::write_card_file(path, &out.card, a.force, now_ms)?;
                        eprintln!("openhydra-agent: card saved to {}", written.display());
                        println!("{}", out.magnet);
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
                    let v = openhydra_agent::cards::parse_and_verify(&input, now_ms)?;
                    println!(
                        "OK: model {:?} served by {} (openhydra id {}), expires {}",
                        v.card.model_id, v.card.libp2p_peer_id, v.card.openhydra_peer_id, v.card.expires_at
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
                    let v = openhydra_agent::cards::parse_and_verify(&input, now_ms)?;
                    let path = a.cards_file.unwrap_or_else(default_cards_file);
                    if let Some(parent) = path.parent() {
                        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
                    }
                    openhydra_agent::cards::add_card(&path, &v.card)?;
                    let private = if v.card.swarm_public_key.is_empty() { "" } else { " (private: needs a credential for its swarm)" };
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
            // needs the bootstrap peers to start a live node and dial the rig.
            let config = cli.node.into_config();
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
                    let out = openhydra_agent::swarms::approve_member_with_caps(
                        &resolve_dir(a.dir.swarms_dir),
                        a.swarm.trim(),
                        a.request.trim(),
                        a.label.trim(),
                        a.ttl_secs,
                        caps,
                        now_ms,
                    )?;
                    eprintln!("openhydra-agent: issued a {kind} credential");
                    println!("{}", out.magnet);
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
    let mut config = cli.node.into_config();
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
    // #19: stopped with SIGTERM or SIGINT (Ctrl-C), it tells the network it is leaving first.
    spawn_departure_on_signal(net.departure_handle());

    // P0 introspection: shared transfer counters + the optional read-only status endpoint.
    // The provider role writes the counters; the gateway's transfers stay zero for now
    // (its request metrics live on the Prometheus surface, #33).
    let stats = std::sync::Arc::new(TransferStats::default());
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
    if engines.is_empty() && args.engine_autostart {
        eprintln!("openhydra-agent: no engine detected — --engine-autostart: attempting to start one");
        if autostart_when_none_detected() {
            engines = openhydra_agent::detect::detect_engines();
        }
    }
    if engines.is_empty() {
        return Err(no_engine_message(args.engine_autostart));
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

/// The fail-fast message when auto mode finds no engine (§5 of the autostart plan).
fn no_engine_message(autostart_tried: bool) -> String {
    let base = "no local engine detected on the standard ports (ollama :11434, llama.cpp :8080, \
        LM Studio :1234, vLLM :8000, Exo :52415). Start your engine's server, or pass \
        --engine-kind/--engine to target one";
    if autostart_tried {
        format!("{base}. (--engine-autostart could not start one — is Ollama or LM Studio installed?)")
    } else {
        format!("{base}. Tip: pass --engine-autostart to have OpenHydra start Ollama / LM Studio for you")
    }
}

/// Auto-mode autostart (real impl): with nothing detected, try to start a known headless-ish
/// engine — Ollama first (pure daemon), then LM Studio. Returns whether one came up.
#[cfg(feature = "engine-autostart")]
fn autostart_when_none_detected() -> bool {
    use openhydra_agent::autostart::{ensure_running, LaunchSpec};
    if let (Ok(a), Some(spec)) = (live_ollama(DEFAULT_OLLAMA_URL), LaunchSpec::for_engine("ollama")) {
        if ensure_running(DEFAULT_OLLAMA_URL, &spec, || a.detect_models().is_ok()).is_ok() {
            return true;
        }
    }
    if let (Ok(a), Some(spec)) =
        (live_openai(DEFAULT_LM_STUDIO_URL, "lm-studio"), LaunchSpec::for_engine("lm-studio"))
    {
        if ensure_running(DEFAULT_LM_STUDIO_URL, &spec, || a.detect_models().is_ok()).is_ok() {
            return true;
        }
    }
    false
}

/// Auto-mode autostart (feature disabled): nothing to start.
#[cfg(not(feature = "engine-autostart"))]
fn autostart_when_none_detected() -> bool {
    false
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
        .with_stats(stats)
        .with_settlement_peg(settlement_peg)
        .with_settlement_chain(settlement_chain.map(|c| c.domain))
        .with_self_consumer(args.self_consumer.clone());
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
    // Private swarms v2: this provider's adverts to its swarms, their lists, its own credentials.
    if let (Some(dir), Some(id)) = (args.swarms_dir.clone(), node_identity()) {
        let p = std::sync::Arc::clone(&provider);
        let models: std::sync::Arc<dyn Fn(&str, bool) -> Vec<String> + Send + Sync> = std::sync::Arc::new(move |s, owned| p.swarm_models(s, owned));
        if let Some(inbox) = enroll_inbox.take() {
            openhydra_agent::swarm_sync::spawn_enroll_handler(dir.clone(), id.libp2p_peer_id.to_string(), inbox);
        }
        openhydra_agent::swarm_sync::spawn(
            dir,
            swarm_client,
            swarm_directory,
            openhydra_agent::swarm_sync::SyncRole { consumer: None, provider: Some((id, models)) },
        );
    }
    if args.warm_up_secs > 0 {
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
    if announced == 0 && shared > 0 {
        // Its models are all Private or Device: served, just never announced (review 11 Nov: the
        // warning below said "serving nothing" for such a provider).
        eprintln!(
            "openhydra-agent: serving {shared} model(s) from {engine_url}, none announced to the network \
             (Private or Device models, and Global ones without a recorded consent, are not announced)"
        );
    } else if announced == 0 {
        // Not fatal — the operator may load models later — but the node serves nothing
        // until something is advertised, so make the silence visible. No restart needed:
        // the serve loop re-detects and re-announces on every interval below.
        eprintln!(
            "openhydra-agent: WARNING — engine {engine_url} reported 0 models; serving nothing \
             until a model is loaded — the node re-detects automatically every {}s (no restart needed)",
            args.reannounce_secs,
        );
    } else {
        eprintln!("openhydra-agent: announced {announced} model(s) from {engine_url}");
    }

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
/// given (128 + its number). `_exit`, not `exit`: like the signal's default action, it runs no
/// destructors or exit handlers, which an in-process engine's (MLX) could block or crash on while a
/// generation runs (review 19 Nov).
fn spawn_departure_on_signal(depart: openhydra_network::handle::DepartureHandle) {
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
            eprintln!("openhydra-agent: {name}: telling the network this node is leaving");
            let leaving = tokio::task::spawn_blocking(move || depart.depart(DEPARTURE_WAIT));
            tokio::select! {
                r = leaving => {
                    if let Ok(Err(e)) = r {
                        eprintln!("openhydra-agent: departure not sent: {e}");
                    }
                }
                _ = &mut again => eprintln!("openhydra-agent: signalled again: exiting at once"),
            }
            exit_now(code);
        });
    });
}

/// Exit with `code` at once: no destructors, no exit handlers (see [`spawn_departure_on_signal`]).
fn exit_now(code: i32) -> ! {
    #[cfg(unix)]
    unsafe {
        libc::_exit(code)
    }
    #[cfg(not(unix))]
    std::process::exit(code)
}

/// The most a stopping agent waits for its departure to go out.
const DEPARTURE_WAIT: Duration = Duration::from_secs(2);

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
            openhydra_agent::swarm_sync::SyncRole { consumer: Some(id), provider: None },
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
    serve_http(net, economy, stats, &args.bind, api_key, store, aup, rate_limit, trusted_proxy, byok, embeddings, args.self_provider.clone(), cards, seeds, creds, provider_attest, logprob_refs, logprob_registry, hf_tokenizers, args.audit_replay == "on", assurance)
        .map_err(|e| format!("gateway on {}: {e}", args.bind))
}
