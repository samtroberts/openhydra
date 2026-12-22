//! Standalone bootstrap node binary for OpenHydra Linode servers.
//!
//! Runs:
//! - Kademlia DHT (bootstrap node mode)
//! - Circuit Relay v2 server (accepts relay reservations)
//! - AutoNAT server (responds to NAT probes)
//! - Identify (peer metadata exchange)
//!
//! Usage:
//! ```bash
//! openhydra-bootstrap \
//!     --identity /opt/openhydra/.libp2p_identity.key \
//!     --listen /ip4/0.0.0.0/tcp/4001
//! ```
//!
//! A bootstrap of a private deployment (on a private network, e.g. `10.0.0.5`) declares the address
//! its peers reach it at with `--external /ip4/10.0.0.5/tcp/4001` (repeatable): its relay hands that
//! out in reservations. Globally routable listen addresses are confirmed on their own.
//!
//! A private deployment's bootstrap can hold its network key and peer allowlist, with the same
//! meaning as the agent's flags of the same names:
//! * `--private-network-key-file <path>`: join the private network keyed by this file (libp2p
//!   `pnet`: `/key/swarm/psk/1.0.0/`, `/base16/`, 64 hex digits; make one with
//!   `openhydra-agent network-key --out <file>`). Every TCP connection, and every circuit through
//!   its relay, is keyed, so a node without the key can't connect to it or relay through it. QUIC is
//!   off. Only the key's fingerprint is ever printed. A keyed bootstrap refuses to run under one of
//!   OpenHydra's own public bootstrap identities, and never connects to OpenHydra's public network.
//!   The file's permissions: if other users (not its owner or group) can read it, the bootstrap
//!   won't start (`chmod 600`, or `640` with a group), unless `--allow-readable-key-file` says that
//!   is intended (a Docker or Kubernetes secret, mounted `0444`/`0644` where only this container
//!   sees it); if other users can write it, it never starts (they could swap the key). A file its
//!   group can read starts with a warning: everyone in the group can join the network.
//! * `--allow-peers-file <path>`: connections only with the peers listed (one peer id per line, `#`
//!   comments), on every transport; the `--peer` bootstraps are always allowed. The file is re-read
//!   every few seconds, so an operator approves or revokes a member by editing it, with no restart:
//!   a peer taken off it has its connections closed (and with them its relay reservation, gossip
//!   and DHT access). A change takes effect once two reads in a row agree, so a file caught
//!   half-written isn't applied; a file that can't be read or doesn't parse keeps the peers it last
//!   listed (with a warning), never none.
//! * `--private-network-quic`: keep QUIC on with the key. QUIC can't carry the key, so it is guarded
//!   by the allowlist instead; needs both of the above.
//!
//! Every flag: `--identity <path>`, `--listen <multiaddr>` (repeatable), `--peer <multiaddr>`
//! (repeatable), `--external <multiaddr>` (repeatable), `--gossip-mesh-max <n>`, `--metrics-bind
//! <loopback addr:port>`, `--allow-readable-key-file`, `--state-dir <path>`,
//! `--catalogue-warm-up-secs <n>` (tests; default 150), `--circuit-idle-secs <n>` and
//! `--circuit-idle-min-bytes <n>` (when the relay ends an idle circuit; 0 seconds turns it off; see
//! `CIRCUIT_IDLE`), and the three above. A value can follow its
//! flag (`--identity <path>`) or be joined to it (`--identity=<path>`). Anything else is an error
//! (exit 2): a misspelt flag used to be ignored, so `--private-netwrok-key-file` would have started
//! an open bootstrap; and so is giving a flag that isn't repeatable twice (only the first was used).

// The metrics JSON (`serde_json::json!`) has more fields than the macro's default recursion limit.
#![recursion_limit = "256"]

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

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use libp2p::swarm::Config as SwarmConfig;
use libp2p::{autonat, gossipsub, identify, kad, ping, relay, request_response, Multiaddr, Swarm};
use tracing::{debug, info, warn};

use openhydra_network::registry_proto::{RegistryCodec, RegistryReply};
use openhydra_network::swarm_proto::{SwarmCodec, SwarmReply, SwarmRequest};

// Re-use crate modules for identity and transport.
// Note: since this is a [[bin]], we import the library crate.
use openhydra_network::identity::Identity;
// WS-F F-6: shared leech-lockout policy (per-circuit byte budget + lockout).
use openhydra_network::relay::{
    LeechRateLimiter, LeechTable, MAX_CIRCUIT_BYTES_ERROR, PER_CIRCUIT_BUDGET_BYTES,
    unix_secs_now, wallclock_jitter_frac,
};

/// Bootstrap-specific behaviour — includes relay::Behaviour (server mode)
/// and DCUtR for advertising hole-punch support in Identify.
#[derive(libp2p::swarm::NetworkBehaviour)]
struct BootstrapBehaviour {
    /// Bounds on the incoming connections one network address can make the bootstrap hold.
    ip_limits: openhydra_network::ip_limits::Behaviour,
    /// Refuses connections with peers off the allowlist (`--allow-peers-file`), and on a private
    /// network with OpenHydra's own bootstraps and relays ([`openhydra_network::fence`]).
    fence: openhydra_network::fence::Behaviour,
    /// The caps on incoming connections in all, its peer bootstraps exempt (`incoming_cap`).
    incoming_cap: openhydra_network::incoming_cap::Behaviour,
    /// Bounds on the connections other nodes can make the bootstrap hold.
    connection_limits: libp2p::connection_limits::Behaviour,
    kademlia: kad::Behaviour<kad::store::MemoryStore>,
    /// The relay (none with `--no-relay`: a directory-only bootstrap).
    relay_server: libp2p::swarm::behaviour::toggle::Toggle<relay::Behaviour>,
    /// R-DHT-11: AutoNAT **v2 server** (the only AutoNAT — v1 retired). Answers a
    /// peer's request to dial-back a *specific* address and report whether it's
    /// reachable — the reliable, per-address signal that drives the peer-side
    /// R-DHT-2 promotion.
    autonat_v2_server: autonat::v2::server::Behaviour,
    identify: identify::Behaviour,
    dcutr: libp2p::dcutr::Behaviour,
    /// Gossipsub (B1 rendezvous support).
    ///
    /// Bootstrap nodes subscribe to the same ``openhydra/swarm/v1/events``
    /// topic as peers so they can **forward** ``REQUEST_HOLE_PUNCH`` /
    /// ``PEER_DEAD`` messages between peers that don't have a direct
    /// libp2p connection to each other — the common case for two
    /// NATted peers whose only shared connection point is a Linode
    /// relay. Without this, peer A's publish never reaches peer B
    /// because neither is connected to anyone who'll forward the
    /// topic message.
    gossipsub: openhydra_network::swarm::GossipBehaviour,
    /// Phase 5.6: Ping detects stale connections — without it, dead
    /// connections persist for the full idle_connection_timeout (600s).
    ping: ping::Behaviour,
    /// C7: `/openhydra/registry/1.0.0`. Answers a consumer's "who serves model X?" query from the
    /// `ProviderRegistry` this bootstrap has retained; asks only the other bootstraps it is
    /// configured with, for pages of their registries (`RegistrySync`).
    registry_query: request_response::Behaviour<RegistryCodec>,
    /// `/openhydra/swarm/1.0.0` (private swarms, fix plan D7): keeps and answers sealed blobs, and
    /// shares them with the other bootstraps it is configured with (`SwarmSync`).
    swarm_req: libp2p::swarm::behaviour::toggle::Toggle<request_response::Behaviour<SwarmCodec>>,
}

/// C7: registry entry TTL — a provider that stops re-announcing ages out. Matches the DHT
/// record TTL (~300 s); healthy providers re-announce well within this.
const REGISTRY_TTL_MS: u64 = 300_000;

/// OpenHydra's Kademlia protocol (the peers' is the same, `swarm.rs`).
const KAD_PROTOCOL: &str = "/openhydra/kad/1.0.0";
/// How often to sweep expired registry entries.
const REGISTRY_REAP_SECS: u64 = 60;
/// How often this bootstrap copies the registries of the other bootstraps it is configured with
/// (`--peer`), so it lists the providers connected to any of them (1 Dec 2026, for Phase 3, where a
/// provider connects to one bootstrap). Well inside [`REGISTRY_TTL_MS`]: a copy is refreshed several
/// times before it could expire. `--registry-sync-secs` changes it (0 turns it off).
const REGISTRY_SYNC_EVERY: Duration = Duration::from_secs(60);
/// Phase 3: above this many incoming connections a new one must reserve on our relay or open a
/// circuit through it within [`SHED_GRACE`], or it is closed: new users go to their next-nearest
/// bootstrap instead of this one running out of CPU, and providers (who reserve) and consumers
/// reaching a provider through us (a circuit) still get in, up to the hard cap
/// (`behaviour::BOOTSTRAP_MAX_ESTABLISHED_INCOMING`). 70 % of the hard cap, to keep room for a failed
/// neighbour's users. `--soft-max-incoming` sets it.
const SOFT_MAX_INCOMING: usize = openhydra_network::behaviour::BOOTSTRAP_MAX_ESTABLISHED_INCOMING as usize * 7 / 10;
/// How long a connection over the soft limit has to reserve or open a circuit. A reservation is one
/// round trip after the connection is up; over a lossy 600 ms link that can take over 3 s.
/// `--shed-grace-secs` sets it.
const SHED_GRACE: Duration = Duration::from_secs(5);
/// Phase 3: a configured peer bootstrap not connected is dialled again after this, doubling to
/// [`PEER_REDIAL_MAX`] while it stays unreachable.
const PEER_REDIAL_MIN: Duration = Duration::from_secs(5);
const PEER_REDIAL_MAX: Duration = Duration::from_secs(300);
/// Phase 3: how long a "provider gone" check waits for the peer bootstraps' answers before reporting
/// the provider gone anyway.
const GONE_CHECK_WAIT: Duration = Duration::from_secs(5);
/// How long a provider in the registry may have no connection to us before we report it gone
/// (`PROVIDER_GONE`): longer than a network change takes to reconnect, far shorter than the
/// registry TTL. GPU test 2026-10-30: a dead provider stayed listed for ~10 min on consumers that
/// had never connected to it.
const PROVIDER_GONE_GRACE: Duration = Duration::from_secs(30);
/// Disconnected providers watched at most, and `PROVIDER_GONE` notices published per check at most
/// (an outage of ours mustn't become a gossip flood; the rest age out on the TTL).
const MAX_GONE_WATCH: usize = 8192;
const MAX_GONE_PER_TICK: usize = 64;
/// Phase 2b: how long a built catalogue answers catalogue queries before it is built again.
const CATALOGUE_REUSE: Duration = Duration::from_secs(5);
/// Catalogue pages one peer may ask for at once, then one per [`CATALOGUE_QUERY_EVERY`]: about 20 a
/// minute. A pull is a page per 1,000 models every 2–5 minutes, so an honest consumer never comes
/// near it; past it a query is answered with no `catalogue` and `retry_after_s`, the seconds until
/// its next token (adversarial review 29 Nov: nothing bounded how often one peer could make us page
/// and serialize the list; second review: the refusal looked exactly like "no catalogue here").
const CATALOGUE_QUERY_BURST: f64 = 20.0;
const CATALOGUE_QUERY_EVERY: Duration = Duration::from_secs(3);
/// For this long after a start, catalogue queries are answered `retry_after_s` (the time left)
/// rather than with a page: a restarted bootstrap's registry is empty until its providers
/// re-announce, every 2 minutes, so until then its catalogue is partial, and a consumer's full list
/// would be replaced by it (second adversarial review, 29 Nov). One re-announce interval (120 s)
/// plus a margin for gossip and a slow provider. Per-model queries are answered from the start.
/// `--catalogue-warm-up-secs` sets it (tests).
const CATALOGUE_WARM_UP: Duration = Duration::from_secs(150);
/// When the relay ends a circuit as idle (30 Nov 2026): fewer than `min_bytes` through it, both ways,
/// in `window`. An open relayed connection always carries a little (pings every 15 s, identify every
/// 5 min on agents before 0.3.26); agents from the 30 Nov fixes close an idle relayed connection
/// themselves after 300 s, but older ones never did, and their circuits held this relay's slots for
/// up to an hour. Set from a measurement of an idle relayed connection (see the value's comment).
/// `--circuit-idle-secs` / `--circuit-idle-min-bytes` change it (0 s turns it off).
const CIRCUIT_IDLE: libp2p::relay::CircuitIdle = libp2p::relay::CircuitIdle {
    window: Duration::from_secs(CIRCUIT_IDLE_WINDOW_SECS),
    min_bytes: CIRCUIT_IDLE_MIN_BYTES,
};
/// 15 min: a request silent for longer (a long generation with nothing streamed) is cut, as the
/// 60-minute circuit limit already cuts longer ones.
const CIRCUIT_IDLE_WINDOW_SECS: u64 = 15 * 60;
/// 64 KiB per window, about twice what an idle relayed connection carries: 15,359 bytes in 390 s
/// (pings, identify every 5 min as before 0.3.26, re-announcements; connection setup and one
/// request included), so ~2.4 KB a minute, ~35 KB in 15 min (local measurement, 30 Nov). A
/// connection with more traffic stays: one in its peers' gossip mesh may carry far more than this in
/// a large network, and is not freed this way.
const CIRCUIT_IDLE_MIN_BYTES: u64 = 64 * 1024;
/// Peers whose catalogue rate is tracked at most (past it, those with a full bucket go first).
const MAX_CATALOGUE_PEERS: usize = 8_192;

/// The most peers a bootstrap keeps in its gossip mesh. It was 6, which hid about 41% of models at
/// 240 users (load run 2, 30–31 Oct: users outside the bootstraps' meshes missed announcements);
/// 4,096 gave about 100% for about 10 MB more (bootstrap scaling plan, phase 0).
const BOOTSTRAP_GOSSIP_MESH_MAX: usize = 4_096;

/// The ingress caps' first-seen memory, in the state directory (`--state-dir`, else systemd's
/// `$STATE_DIRECTORY`): which gossip authors this bootstrap has seen, and since when, so a restart
/// doesn't put every provider back on probation (adversarial review 29 Nov).
const FIRST_SEEN_FILE: &str = "ingress_first_seen.bin";
/// How often the first-seen memory is saved (when it changed), and on shutdown.
const FIRST_SEEN_SAVE_EVERY: Duration = Duration::from_secs(60);

/// Relay reservations a bootstrap holds at once: about the users one 1 GB, 1-CPU server holds with
/// today's clients (load runs 27 Nov: 1,500 passed at 662 MB with 0.3.25 clients, 505 MB with clients
/// that dial each bootstrap once). 256 bound at 256 users; 1,100 at 1,100 (phase 0).
const BOOTSTRAP_MAX_RESERVATIONS: usize = 1_500;
/// Fix plan O5: of those, what peers announcing no models (swarm owners that don't share) may hold
/// together.
const MAX_UNANNOUNCED_RESERVATIONS: usize = BOOTSTRAP_MAX_RESERVATIONS / 4;
/// Relay circuits open at once. Raised with the reservations: 512 at about 1,100 users with 10% of
/// them active through relay-only providers would bind (phase 0), and 2,048 bound at 1,000 users when
/// three-quarters of providers were relay-only (27 Nov: 319 refused, at 440 MB). The per-network caps
/// and the per-circuit byte budget still bound what one network takes.
const BOOTSTRAP_MAX_CIRCUITS: usize = 4_096;
/// Circuits one peer may have open through us. 4 refused 7–12% of requests to relay-only providers in
/// the October load runs (a gateway talks to many of them, and idle relayed connections live 300 s);
/// 16 refused none there, but 1,121 when three-quarters of providers were relay-only (27 Nov: a
/// consumer averaged 17 open). The per-network caps still bound one network (phase 0).
const BOOTSTRAP_MAX_CIRCUITS_PER_PEER: usize = 32;
/// Circuits one IPv6 /48 (one site's many /64s) may have open through us at once, as source:
/// [`openhydra_network::ip_limits::SITE_SHARE`] /64s' worth, as `ip_limits` gives a /48 for
/// connections. The relay's holdings are counted per /64 only, so one /48 (whose 128 connections
/// `ip_limits` allows) at 32 circuits each could hold all [`BOOTSTRAP_MAX_CIRCUITS`] (adversarial
/// review 29 Nov). See [`SiteCircuits`].
const MAX_CIRCUITS_PER_SITE: usize =
    openhydra_network::ip_limits::SITE_SHARE as usize * openhydra_network::relay::MAX_CIRCUITS_PER_NETWORK;

/// Current Unix time in milliseconds (0 if the clock is before the epoch — never in practice).
fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// The flags that take a value.
const VALUE_FLAGS: &[&str] = &[
    "--identity",
    "--listen",
    "--peer",
    "--external",
    "--gossip-mesh-max",
    "--metrics-bind",
    "--private-network-key-file",
    "--allow-peers-file",
    "--state-dir",
    "--catalogue-warm-up-secs",
    "--circuit-idle-secs",
    "--circuit-idle-min-bytes",
    "--registry-sync-secs",
    "--soft-max-incoming",
    "--shed-grace-secs",
    "--test-clock-offset-ms",
    "--test-max-incoming",
    "--test-reservation-secs",
    "--test-swarm-withhold-kind",
];
/// The value flags that may be given more than once (each adds a value); every other flag once.
const REPEATABLE_FLAGS: &[&str] = &["--listen", "--peer", "--external"];
/// The flags that take none.
const SWITCH_FLAGS: &[&str] = &["--private-network-quic", "--allow-readable-key-file", "--no-relay", "--openhydra-public", "--test-no-swarm-protocol"];

const USAGE: &str = "usage: openhydra-bootstrap [--identity <path>] [--listen <multiaddr>]... [--peer <multiaddr>]... \
[--external <multiaddr>]... [--gossip-mesh-max <n>] [--metrics-bind <127.0.0.1:port>] \
[--private-network-key-file <path>] [--allow-readable-key-file] [--allow-peers-file <path>] [--private-network-quic] \
[--state-dir <path>] [--catalogue-warm-up-secs <n>] [--circuit-idle-secs <n>] [--circuit-idle-min-bytes <n>] \
[--registry-sync-secs <n>] [--soft-max-incoming <n>] [--shed-grace-secs <n>] [--no-relay] [--openhydra-public]\n\
(a value may also be joined to its flag: --identity=<path>)";

/// Check the command line, and return it with every `--flag=value` split into `--flag value`, the
/// one form the rest of the parsing reads (so what is checked here is what is used). Every argument
/// must be a known flag, or the value right after one that takes a value. A misspelt flag is an
/// error rather than ignored: ignoring it started a bootstrap without what the flag asked for, say
/// an open one where a keyed one was meant. A flag that isn't repeatable given twice is an error
/// too: only the first value was used, so a second `--private-network-key-file` (or an edited unit
/// file's override) was silently ignored.
fn check_args(args: &[String]) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = args.iter().take(1).cloned().collect(); // args[0] is the program
    let mut seen: HashSet<&str> = HashSet::new();
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        // `--flag=value`: split on the first `=` (a value may itself contain one).
        let (flag, joined) = match a.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v)),
            _ => (a, None),
        };
        if SWITCH_FLAGS.contains(&flag) {
            if joined.is_some() {
                return Err(format!("{flag} takes no value"));
            }
            if !seen.insert(flag) {
                return Err(format!("{flag} is given twice"));
            }
            out.push(flag.to_string());
            i += 1;
        } else if VALUE_FLAGS.contains(&flag) {
            let value = match joined {
                Some(v) => {
                    i += 1;
                    v
                }
                None => match args.get(i + 1) {
                    Some(v) if !v.starts_with("--") => {
                        i += 2;
                        v.as_str()
                    }
                    _ => return Err(format!("{flag} needs a value")),
                },
            };
            if value.is_empty() || value.starts_with("--") {
                return Err(format!("{flag} needs a value"));
            }
            if !REPEATABLE_FLAGS.contains(&flag) && !seen.insert(flag) {
                return Err(format!("{flag} is given twice; it takes one value"));
            }
            out.push(flag.to_string());
            out.push(value.to_string());
        } else if a.starts_with('-') {
            return Err(format!("unknown flag {flag}"));
        } else {
            return Err(format!("unexpected argument {a:?} (not the value of a flag)"));
        }
    }
    Ok(out)
}

/// What `--private-network-key-file` / `--allow-peers-file` / `--private-network-quic` set up.
struct PrivateNetwork {
    /// The key's fingerprint, when keyed (never the key).
    fingerprint: Option<String>,
    /// The allowlist file, when one is set, for the event loop to re-read.
    allowlist: Option<AllowlistFile>,
}

/// The `--allow-peers-file`, re-read while the bootstrap runs so an operator can approve or revoke a
/// member by editing it. The fixed allowlist (`fence::set_allowed_peers`, which can't change once
/// the transport is built) holds only the `--peer` bootstraps; the file's peers go in the fence's
/// changeable set (`fence::set_credential_peers`), whose dropped peers have their connections closed.
struct AllowlistFile {
    path: String,
    /// The `--peer` bootstraps: always allowed, whatever the file says.
    fixed: HashSet<libp2p::PeerId>,
    /// What the fence allows now: the file's peers as last applied, and `fixed`.
    current: HashSet<libp2p::PeerId>,
    /// A changed set read once; applied when the next read agrees, so a file caught half-written
    /// (an editor that truncates before writing) doesn't briefly shut everyone out.
    pending: Option<HashSet<libp2p::PeerId>>,
    /// The last read error warned about, so one that lasts is warned about once, not every read.
    last_error: Option<String>,
}

/// What one re-read of the allowlist file found.
#[derive(Debug, PartialEq)]
enum AllowlistCheck {
    /// The same peers as applied (or a failure already warned about).
    Unchanged,
    /// Different peers, read once: applied if the next read agrees.
    Settling,
    /// Different peers, now in `current`.
    Changed { added: usize, removed: usize },
    /// The file couldn't be read or parsed (a new error); the peers last applied stay.
    Failed(String),
}

impl AllowlistFile {
    /// Read the file at startup; failing to is an error, as before (there is no last good set yet).
    fn open(path: String, fixed: HashSet<libp2p::PeerId>) -> Result<Self, String> {
        let mut current = Self::read(&path).map_err(|e| format!("--allow-peers-file {path}: {e}"))?;
        current.extend(fixed.iter().copied());
        Ok(Self { path, fixed, current, pending: None, last_error: None })
    }

    fn read(path: &str) -> Result<HashSet<libp2p::PeerId>, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        openhydra_network::fence::parse_allowlist(&text)
    }

    /// Re-read the file; on a settled change, `current` is the new set (the caller hands it to the
    /// fence). A read that fails changes nothing: never an empty set because of a bad edit.
    fn check(&mut self) -> AllowlistCheck {
        let mut next = match Self::read(&self.path) {
            Ok(peers) => peers,
            Err(e) => {
                self.pending = None;
                if self.last_error.as_ref() == Some(&e) {
                    return AllowlistCheck::Unchanged;
                }
                self.last_error = Some(e.clone());
                return AllowlistCheck::Failed(e);
            }
        };
        self.last_error = None;
        next.extend(self.fixed.iter().copied());
        if next == self.current {
            self.pending = None;
            return AllowlistCheck::Unchanged;
        }
        if self.pending.as_ref() != Some(&next) {
            self.pending = Some(next);
            return AllowlistCheck::Settling;
        }
        self.pending = None;
        let added = next.difference(&self.current).count();
        let removed = self.current.difference(&next).count();
        self.current = next;
        AllowlistCheck::Changed { added, removed }
    }
}

/// How often the allowlist file is re-read; a change applies within two of these.
const ALLOWLIST_REREAD: Duration = Duration::from_secs(5);

/// Read the network key and the peer allowlist and set them for this process, before any transport
/// is built (the key and the fixed allowlist can't change once one is:
/// `transport::freeze_network_settings`; the allowlist file's peers can, see [`AllowlistFile`]).
/// `peers`: the `--peer` bootstraps, always allowed (a bootstrap cut off from the rest of its mesh
/// is no use).
fn set_up_private_network(args: &[String], peers: &[Multiaddr]) -> Result<PrivateNetwork, String> {
    let mut allowlist = None;
    if let Some(path) = parse_flag(args, "--allow-peers-file") {
        let fixed: HashSet<libp2p::PeerId> =
            peers.iter().filter_map(|a| openhydra_network::fence::peer_id_in(&a.to_string())).collect();
        let file = AllowlistFile::open(path, fixed.clone())?;
        openhydra_network::fence::set_allowed_peers(fixed)?;
        openhydra_network::fence::set_credential_peers(file.current.clone());
        allowlist = Some(file);
    }
    let mut fingerprint = None;
    if let Some(path) = parse_flag(args, "--private-network-key-file") {
        // Refused rather than warned about (the agent warns) when other users can read it: a
        // bootstrap is a long-running server, usually on a shared machine, and anyone who can read
        // the file can join the network. Its group only warns: a `root:openhydra 0640` file is a
        // normal way to hand a service its secret. A read-only secret mount (Docker, Kubernetes:
        // 0444/0644, but only this container sees it) is let through by `--allow-readable-key-file`.
        // Other users able to write it is refused always: they could swap the key.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).map_err(|e| format!("--private-network-key-file {path}: {e}"))?.permissions().mode();
            if mode & 0o002 != 0 {
                return Err(format!(
                    "--private-network-key-file {path}: can be written by other users (mode {:o}); anyone could replace the key. chmod o-w it (600 is best)",
                    mode & 0o777
                ));
            }
            if mode & 0o007 != 0 && !args.iter().any(|a| a == "--allow-readable-key-file") {
                return Err(format!(
                    "--private-network-key-file {path}: can be read by other users (mode {:o}); anyone with it can join the network. \
chmod 600 it (or 640 for a group), or pass --allow-readable-key-file if it is a secret mount only this container sees",
                    mode & 0o777
                ));
            }
            if mode & 0o077 != 0 {
                warn!(
                    mode = format!("{:o}", mode & 0o777),
                    "--private-network-key-file {path}: readable beyond its owner; anyone who can read it can join the network"
                );
            }
        }
        // Errors never quote the file: it is the key.
        let text = std::fs::read_to_string(&path).map_err(|e| format!("--private-network-key-file {path}: {e}"))?;
        let key = openhydra_network::transport::parse_private_network_key(&text)
            .map_err(|e| format!("--private-network-key-file {path}: {e}"))?;
        openhydra_network::transport::set_private_network_key(key)?;
        fingerprint = Some(openhydra_network::transport::private_network_fingerprint(&key));
    }
    if args.iter().any(|a| a == "--private-network-quic") {
        if fingerprint.is_none() || allowlist.is_none() {
            return Err("--private-network-quic needs --private-network-key-file and --allow-peers-file".into());
        }
        openhydra_network::transport::allow_quic_on_private_network().map_err(|e| format!("--private-network-quic: {e}"))?;
    }
    Ok(PrivateNetwork { fingerprint, allowlist })
}

/// The bootstrap's allocator on Linux: jemalloc (30 Nov 2026 profile at 2,500 peers: glibc kept
/// 880 MB after the join surge, jemalloc went back to 466 MB and kept the CPU off its ceiling).
/// Only this binary; the agent keeps the system allocator (see network/Cargo.toml).
#[cfg(all(target_os = "linux", feature = "bootstrap-jemalloc"))]
#[global_allocator]
static ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Checked, and with `--flag=value` split, before anything reads it.
    let args: Vec<String> = match check_args(&std::env::args().collect::<Vec<_>>()) {
        Ok(args) => args,
        Err(e) => {
            eprintln!("openhydra-bootstrap: {e}\n{USAGE}");
            std::process::exit(2);
        }
    };

    // Init tracing.
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        // Colour only on a terminal: under systemd the escape codes ended up in the journal.
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stdout()))
        // A log line that can't be written is dropped: with this on (the builder's default),
        // tracing reports the failed write with `eprintln!`, which panics in the thread that logged
        // when standard error can't be written either (see `openhydra_protocol::quiet_out`).
        .log_internal_errors(false)
        .init();

    // Parse CLI args (minimal, no clap dependency; checked above).
    if args.iter().any(|a| a == "--openhydra-public") {
        OPENHYDRA_PUBLIC.store(true, std::sync::atomic::Ordering::SeqCst);
    }
    let identity_path = parse_flag(&args, "--identity")
        .unwrap_or_else(|| "/opt/openhydra/.libp2p_identity.key".to_string());
    let listen_addrs: Vec<Multiaddr> = parse_flag_multi(&args, "--listen")?
        .unwrap_or_else(|| vec![
            "/ip4/0.0.0.0/tcp/4001".parse().unwrap(),
            // QUIC (UDP) — enables UDP-based AutoNAT probing and DCUtR
            // hole punching. Without this, peers can only attempt TCP
            // hole punching which has ~5-10% success rate.
            "/ip4/0.0.0.0/udp/4001/quic-v1".parse().unwrap(),
            // IPv6 dual-stack — required for cross-ISP direct connections
            // where IPv6 may be the only routable path (e.g. Jio CGNAT).
            "/ip6/::/tcp/4001".parse().unwrap(),
            "/ip6/::/udp/4001/quic-v1".parse().unwrap(),
        ]);

    info!("loading identity from {identity_path}");
    let identity = Identity::load_or_create(&PathBuf::from(&identity_path))?;
    info!(
        peer_id = %identity.libp2p_peer_id,
        openhydra_id = %identity.openhydra_peer_id,
        "bootstrap node starting"
    );

    let peer_id = identity.libp2p_peer_id;
    let keypair = identity.keypair.clone();

    // A private deployment's network key and peer allowlist, set before the transport is built.
    let bootstrap_peers: Vec<Multiaddr> = parse_flag_multi(&args, "--peer")?.unwrap_or_default();
    let mut private = set_up_private_network(&args, &bootstrap_peers).unwrap_or_else(|e| {
        eprintln!("openhydra-bootstrap: {e}");
        std::process::exit(2);
    });
    let keyed = private.fingerprint.is_some();
    if keyed && public_bootstrap(&peer_id) {
        // One of OpenHydra's own identities: the public network's peers would be told to use it and
        // couldn't (they don't have the key), and its peer id would vouch for a private network.
        eprintln!("openhydra-bootstrap: --private-network-key-file: {peer_id} is one of OpenHydra's public bootstraps; a private network's bootstrap needs its own identity (--identity)");
        std::process::exit(2);
    }
    // Read once, here: from now on none of them can change.
    openhydra_network::transport::freeze_network_settings();
    let quic = openhydra_network::transport::quic_enabled();
    if let Some(fingerprint) = &private.fingerprint {
        info!(%fingerprint, quic, "private network: TCP and relay circuits keyed; no OpenHydra public bootstraps or relays");
    }
    // Re-read in the event loop below (`AllowlistFile`).
    let mut allowlist_file = private.allowlist.take();
    if let Some(file) = &allowlist_file {
        info!(
            peers = file.current.len(),
            file = %file.path,
            "peer allowlist: only these peers (and the --peer bootstraps) may connect; the file is re-read every few seconds, edit it to add or remove one"
        );
    }

    // The gossip mesh's upper bound (load tests A/B it; production keeps BOOTSTRAP_GOSSIP_MESH_MAX).
    let gossip_mesh_max: usize = match parse_flag(&args, "--gossip-mesh-max") {
        Some(v) => v.parse().map_err(|e| format!("--gossip-mesh-max: {e}"))?,
        None => BOOTSTRAP_GOSSIP_MESH_MAX,
    };
    // How long after this start catalogue queries are told to come back (CATALOGUE_WARM_UP; tests
    // shorten it).
    let catalogue_warm_up = match parse_flag(&args, "--catalogue-warm-up-secs") {
        Some(v) => Duration::from_secs(v.parse().map_err(|e| format!("--catalogue-warm-up-secs: {e}"))?),
        None => CATALOGUE_WARM_UP,
    };
    // How often to copy the peer bootstraps' registries (REGISTRY_SYNC_EVERY; 0 turns it off).
    let registry_sync_every: Option<Duration> = match parse_flag(&args, "--registry-sync-secs") {
        Some(v) => Some(Duration::from_secs(v.parse().map_err(|e| format!("--registry-sync-secs: {e}"))?)),
        None => Some(REGISTRY_SYNC_EVERY),
    }
    .filter(|d| !d.is_zero());
    // Phase 3: when new connections must reserve or open a circuit, and how fast.
    let soft_max_incoming: usize = match parse_flag(&args, "--soft-max-incoming") {
        Some(v) => v.parse().map_err(|e| format!("--soft-max-incoming: {e}"))?,
        None => SOFT_MAX_INCOMING,
    };
    // Phase 4 (1 Dec 2026): a directory-only bootstrap: discovery, the registry, gossip and DHT
    // routing, but no relay. Running one then costs a volunteer no strangers' traffic (a relay
    // carries other people's requests and their bandwidth). Nodes that ask it for a reservation are
    // refused (the protocol isn't offered) and reserve on another relay.
    let no_relay = args.iter().any(|a| a == "--no-relay");
    if no_relay {
        info!("--no-relay: directory only, no relay for other nodes");
    }
    // Tests only: the cap on incoming connections in all (a test fills it with a handful).
    let max_incoming: u32 = match parse_flag(&args, "--test-max-incoming") {
        Some(v) => v.parse().map_err(|e| format!("--test-max-incoming: {e}"))?,
        None => openhydra_network::behaviour::BOOTSTRAP_MAX_ESTABLISHED_INCOMING,
    };
    // Tests only: how long a relay reservation lasts unrenewed (1 h otherwise), so a test can see one
    // time out in seconds.
    let reservation_duration = match parse_flag(&args, "--test-reservation-secs") {
        Some(v) => Duration::from_secs(v.parse().map_err(|e| format!("--test-reservation-secs: {e}"))?),
        None => Duration::from_secs(3600),
    };
    // Tests only: the time put in registry replies is shifted by this (a node's clock check is tested
    // against a bootstrap that seems to be minutes off). Nothing else uses it.
    let test_clock_offset_ms: i64 = match parse_flag(&args, "--test-clock-offset-ms") {
        Some(v) => v.parse().map_err(|e| format!("--test-clock-offset-ms: {e}"))?,
        None => 0,
    };
    let shed_grace = match parse_flag(&args, "--shed-grace-secs") {
        Some(v) => Duration::from_secs(v.parse().map_err(|e| format!("--shed-grace-secs: {e}"))?),
        None => SHED_GRACE,
    };
    let circuit_idle = {
        let secs = match parse_flag(&args, "--circuit-idle-secs") {
            Some(v) => v.parse::<u64>().map_err(|e| format!("--circuit-idle-secs: {e}"))?,
            None => CIRCUIT_IDLE.window.as_secs(),
        };
        let min_bytes = match parse_flag(&args, "--circuit-idle-min-bytes") {
            Some(v) => v.parse::<u64>().map_err(|e| format!("--circuit-idle-min-bytes: {e}"))?,
            None => CIRCUIT_IDLE.min_bytes,
        };
        (secs > 0).then(|| libp2p::relay::CircuitIdle { window: Duration::from_secs(secs), min_bytes })
    };
    let metrics_bind: Option<std::net::SocketAddr> = match parse_flag(&args, "--metrics-bind") {
        Some(v) => Some(v.parse().map_err(|e| format!("--metrics-bind: {e}"))?),
        None => None,
    };

    // Transport: QUIC + TCP (bootstrap is public, no relay needed). On a private network the TCP
    // transport is keyed (`transport::build_tcp_transport` reads the key set above), and QUIC, which
    // can't carry the key, is left out unless the allowlist guards it (`--private-network-quic`).
    let tcp_transport = openhydra_network::transport::build_tcp_transport(&keypair)?;
    // Errors unwrapped, so the dial-failure check can read them (`transport::dial_means_unreachable`).
    let transport = if quic {
        let quic_transport = openhydra_network::transport::build_quic_transport(&keypair, None)?;
        openhydra_network::transport::either_transport(quic_transport, tcp_transport)
    } else {
        tcp_transport
    };
    // A keyed bootstrap never dials OpenHydra's public network, however it hears of it (as a keyed
    // agent node doesn't: `fence`). They don't have the key, so nothing would come of it but a
    // packet to them saying where a private network's bootstrap is.
    let transport = if keyed {
        libp2p::Transport::boxed(openhydra_network::fence::FenceTransport::new(transport, openhydra_network::fence::Fenced::openhydra()))
    } else {
        transport
    };
    // One of OpenHydra's own bootstraps never dials a private address (see `public_dials_only`); a
    // private deployment's does (its peers are private).
    let transport = if public_bootstrap(&keypair.public().to_peer_id()) {
        openhydra_network::transport::public_dials_only(transport)
    } else {
        transport
    };

    // Kademlia in server mode (bootstrap node).
    let mut kad_config = kad::Config::new(
        libp2p::StreamProtocol::new(KAD_PROTOCOL),
    );
    kad_config.set_query_timeout(Duration::from_secs(30));
    // Phase 4 (1 Dec 2026): no model records are kept. Every PUT_RECORD / ADD_PROVIDER comes to us
    // to decide (below) instead of being stored as sent, and is refused; nothing is published.
    kad_config.set_publication_interval(None);
    kad_config.set_provider_publication_interval(None);
    kad_config.set_record_filtering(kad::StoreInserts::FilterBoth);
    // One of OpenHydra's production bootstraps answers the whole public network: its routing table
    // takes no private address, so none goes into a DHT answer (review 2026-10-29). A bootstrap of a
    // private deployment, or a local test one, takes every address (their peers are private).
    if public_bootstrap(&peer_id) {
        kad_config.set_address_filter(kad::AddressFilter::new(|_peer, addr| {
            openhydra_network::swarm::routable_on_public_network(addr)
        }));
        info!("production bootstrap: private addresses are kept out of the routing table");
    }

    let store = kad::store::MemoryStore::new(peer_id);
    let mut kademlia = kad::Behaviour::with_config(peer_id, store, kad_config);
    // Bootstrap nodes MUST be in server mode to accept GET_RECORD/PUT_RECORD
    // queries from peers. Without this, they may stay in client mode and
    // silently refuse DHT operations.
    kademlia.set_mode(Some(kad::Mode::Server));

    // Add other bootstrap peers to the routing table (`bootstrap_peers`, read above).
    let mut configured_peers = std::collections::HashSet::new();
    let mut dial_failures: HashMap<libp2p::PeerId, (u32, std::time::Instant)> = HashMap::new();
    let mut dial_back = DialBack::default();
    let filter_addrs = public_bootstrap(&peer_id);
    for peer_addr in &bootstrap_peers {
        // Extract PeerId from /p2p/ component.
        let remote_peer = peer_addr
            .iter()
            .find_map(|p| match p {
                libp2p::multiaddr::Protocol::P2p(id) => Some(id),
                _ => None,
            });
        if let Some(remote_id) = remote_peer {
            let base_addr: Multiaddr = peer_addr
                .iter()
                .filter(|p| !matches!(p, libp2p::multiaddr::Protocol::P2p(_)))
                .collect();
            kademlia.add_address(&remote_id, base_addr);
            configured_peers.insert(remote_id);
            info!(%remote_id, "added bootstrap peer");
        }
    }

    // WS-F F-6: shared leech-lockout table. Updated below on a byte-cap
    // CircuitClosed; read by the LeechRateLimiter plugged into the relay config
    // so a peer that blows its per-circuit budget is denied new
    // reservations/circuits for a jittered 15-30 min window.
    let leech_table = Arc::new(Mutex::new(LeechTable::new()));

    // Ops knob: allow overriding the per-circuit byte budget at runtime via
    // OPENHYDRA_PER_CIRCUIT_BUDGET_BYTES (decimal bytes) without a rebuild.
    // Defaults to the compiled PER_CIRCUIT_BUDGET_BYTES (200 MB). Lowering it
    // is how the F-6 leech-lockout is validated against a live relay; unset
    // (or set to 0) to restore the production cap. Values <= 0 / unparseable
    // fall back to the default.
    let per_circuit_budget_bytes: u64 = std::env::var("OPENHYDRA_PER_CIRCUIT_BUDGET_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(PER_CIRCUIT_BUDGET_BYTES);
    if per_circuit_budget_bytes != PER_CIRCUIT_BUDGET_BYTES {
        info!(
            budget_bytes = per_circuit_budget_bytes,
            default_bytes = PER_CIRCUIT_BUDGET_BYTES,
            "per-circuit byte budget OVERRIDDEN via OPENHYDRA_PER_CIRCUIT_BUDGET_BYTES",
        );
    }

    // What each network holds on our relay right now (kept from `relay_ledger`; read by the caps).
    let net_holdings = std::sync::Arc::new(std::sync::Mutex::new(openhydra_network::relay::NetHoldings::default()));
    // Fix plan O5: the peers announcing models to us directly (kept from the registry), for the cap
    // on reservations held by peers that announce nothing.
    let announced_peers: std::sync::Arc<std::sync::Mutex<HashSet<libp2p::PeerId>>> = Default::default();
    // And what each IPv6 /48 holds (`SiteCircuits`), from the same ledger.
    let site_circuits: Arc<Mutex<SiteCircuits>> = Default::default();
    // Relay server — accepts reservations from NATted peers.
    let relay_server = relay::Behaviour::new(peer_id, {
        let mut cfg = relay::Config {
            max_reservations: BOOTSTRAP_MAX_RESERVATIONS,
            max_circuits: BOOTSTRAP_MAX_CIRCUITS,
            // Audit 4.1 lowered this 8 → 4 so free identities couldn't squat the circuit slots; the
            // per-network holdings caps added since (review 2026-10-30) bound that instead, and 4 was
            // too few for real gateways (see the constant).
            max_circuits_per_peer: BOOTSTRAP_MAX_CIRCUITS_PER_PEER,
            // Durations stay at 1h until F-6 client-side circuit MIGRATION
            // lands (lowering them without migration would cut long relayed
            // inferences mid-session — F-5 renewal alone isn't enough; the
            // active circuit itself must migrate). See SESSION_STATE F-6 #2/#3.
            reservation_duration,
            // F-6: per-circuit token budget (WS-F decision, ~25k tokens at
            // 8 KB/token). Generous for any real session; long sessions span
            // circuits via migration. Abuse beyond this triggers the leech
            // lockout below, so the higher ceiling no longer amplifies DoS.
            max_circuit_bytes: per_circuit_budget_bytes,
            max_circuit_duration: Duration::from_secs(3600),
            openhydra_circuit_idle: circuit_idle,
            ..Default::default()
        };
        // Our limits replace libp2p's defaults, which `..Default::default()` would keep: one circuit
        // token per 2 minutes per peer and one a minute per IP left busy gateways (and everyone
        // behind one carrier-NAT address) with almost no circuits (GPU test 2026-10-29/30).
        cfg.reservation_rate_limiters.clear();
        cfg.circuit_src_rate_limiters.clear();
        // F-6: deny reservations AND circuits from leech-locked peers. Two
        // limiters share one table (built-in max_* still bound congestion).
        cfg.reservation_rate_limiters
            .push(Box::new(LeechRateLimiter::new(leech_table.clone())));
        cfg.circuit_src_rate_limiters
            .push(Box::new(LeechRateLimiter::new(leech_table.clone())));
        use openhydra_network::relay::{Held, HoldingsLimiter, PrefixRateLimiter as L};
        // Caps on what one network holds at once (they take no tokens), then the rates —
        // narrowest first: libp2p asks them in order and stops at the first "no", and every one
        // asked before has spent a token, so a peer over its own limit must not drain the bucket
        // its whole carrier-NAT address or /48 shares (review 2026-10-30).
        cfg.reservation_rate_limiters.push(Box::new(openhydra_network::relay::UnannouncedLimiter::new(
            net_holdings.clone(),
            announced_peers.clone(),
            MAX_UNANNOUNCED_RESERVATIONS,
        )));
        cfg.reservation_rate_limiters.push(Box::new(L::reservations_per_peer()));
        cfg.circuit_src_rate_limiters.push(Box::new(L::circuits_per_peer()));
        cfg.reservation_rate_limiters.insert(0, Box::new(HoldingsLimiter::new(
            net_holdings.clone(), Held::Reservations, openhydra_network::relay::MAX_RESERVATIONS_PER_NETWORK)
            .with_v4_max(openhydra_network::relay::MAX_RESERVATIONS_PER_V4)));
        cfg.reservation_rate_limiters.push(Box::new(L::reservations_per_v4()));
        cfg.reservation_rate_limiters.push(Box::new(L::reservations_per_64()));
        cfg.reservation_rate_limiters.push(Box::new(L::reservations_per_48()));
        cfg.circuit_src_rate_limiters.insert(0, Box::new(HoldingsLimiter::new(
            net_holdings.clone(), Held::Circuits, openhydra_network::relay::MAX_CIRCUITS_PER_NETWORK)
            .with_v4_max(openhydra_network::relay::MAX_CIRCUITS_PER_V4)));
        // And per IPv6 /48 (a cap too, no tokens): the holdings above count a /64 only.
        cfg.circuit_src_rate_limiters.insert(0, Box::new(SiteCircuitsLimiter { table: site_circuits.clone(), max: MAX_CIRCUITS_PER_SITE }));
        cfg.circuit_src_rate_limiters.push(Box::new(L::circuits_per_v4()));
        cfg.circuit_src_rate_limiters.push(Box::new(L::circuits_per_64()));
        cfg.circuit_src_rate_limiters.push(Box::new(L::circuits_per_48()));
        cfg
    });

    // AutoNAT reporter — responds to NAT probes from peers.
    //
    // Identify.
    let identify = identify::Behaviour::new(bootstrap_identify_config(keypair.public()));

    // DCUtR — advertises hole-punch support in Identify protocol list.
    let dcutr = libp2p::dcutr::Behaviour::new(peer_id);

    // Gossipsub forwarder — bootstraps subscribe to the swarm-wide topic so
    // peers that can only reach each other through a bootstrap still see
    // each other's events. The message-authenticity signing guarantees the
    // bootstrap can't forge events; it just propagates signed messages.
    //
    // Mesh size: 6 looked harmless with 10 consumers (30 Oct: 50 of 50 announces arrived; the gaps
    // then were gossipsub not re-sending subscriptions to a peer that restarted under the same
    // identity, fixed in the vendored crate), but at 240 users it hid about 41% of models (load run 2);
    // see BOOTSTRAP_GOSSIP_MESH_MAX.
    //
    // Gossipsub checks message signatures (Strict mode); payloads are checked by `check_gossip` and
    // the ingress caps before anything is forwarded (`validate_messages`). Peer scoring is off (no
    // `with_peer_score`): a rejected message is dropped, and its sender is not penalised (see
    // `gossip_check::GossipVerdict`).
    let gossipsub_config = gossipsub::ConfigBuilder::default()
        .heartbeat_interval(Duration::from_secs(1))
        .validation_mode(gossipsub::ValidationMode::Strict)
        .max_transmit_size(openhydra_network::swarm::GOSSIP_MAX_TRANSMIT)
        // Every message received is kept this many heartbeats (1 s) for peers' IWANTs: what a
        // flood costs us is about this many seconds of its bytes (review 2026-10-29: 5 by default).
        .history_length(openhydra_network::swarm::GOSSIP_HISTORY)
        .history_gossip(1)
        .duplicate_cache_time(openhydra_network::swarm::GOSSIP_DUPLICATE_CACHE)
        .flood_publish(true)
        // Forward only what `check_gossip` accepts (see there); every message is reported on.
        .validate_messages()
        .mesh_outbound_min(1)
        .mesh_n_low(1)
        .mesh_n(3)
        .mesh_n_high(gossip_mesh_max)
        // Phase 3: the other bootstraps are explicit peers (every message goes to them, outside the
        // mesh); check the connection to each every 10 heartbeats, not every 300 (5 minutes).
        .check_explicit_peers_ticks(10)
        .build()
        .map_err(|e| format!("gossipsub config: {e}"))?;
    // Only our topic: a peer's other subscriptions aren't kept (review 2026-10-29).
    let mut gossipsub = openhydra_network::swarm::GossipBehaviour::new_with_subscription_filter(
        gossipsub::MessageAuthenticity::Signed(keypair.clone()),
        gossipsub_config,
        None,
        openhydra_network::swarm::gossip_topic_filter(),
    )
    .map_err(|e| format!("gossipsub behaviour: {e}"))?;
    let gossip_topic =
        gossipsub::IdentTopic::new(openhydra_network::swarm::GOSSIPSUB_TOPIC);
    gossipsub
        .subscribe(&gossip_topic)
        .map_err(|e| format!("gossipsub subscribe: {e:?}"))?;

    // Phase 5.6: Ping with 15s interval detects stale connections faster
    // than the idle_connection_timeout alone.
    let ping = ping::Behaviour::new(
        ping::Config::new().with_interval(Duration::from_secs(15)),
    );

    // R-DHT-11: AutoNAT v2 server (the only AutoNAT — v1 retired) — dials back
    // specific addresses on request so peers get reliable per-address
    // reachability verdicts.
    let autonat_v2_server = autonat::v2::server::Behaviour::default();

    // C7: registry protocol. This bootstrap answers "who serves model X?" queries from the registry
    // it retains, and (1 Dec) asks the other bootstraps it is configured with for pages of theirs.
    let registry_query = openhydra_network::registry_proto::registry_behaviour(
        request_response::ProtocolSupport::Full,
    );

    // Phase 3 (review 2 Dec): the caps on incoming connections in all, the peer bootstraps exempt.
    let incoming_cap = openhydra_network::incoming_cap::Behaviour::new(
        max_incoming,
        openhydra_network::behaviour::BOOTSTRAP_MAX_PENDING_INCOMING,
        configured_peers.clone(),
        openhydra_network::incoming_cap::ips_of(&bootstrap_peers),
    );
    let handshake_cap = incoming_cap.pending_limit();
    let behaviour = BootstrapBehaviour {
        ip_limits: openhydra_network::ip_limits::Behaviour::new(openhydra_network::ip_limits::IpLimitsConfig::BOOTSTRAP),
        // The peer allowlist, when one is set (set above, so `new` picks it up), and on a private
        // network OpenHydra's own peers too. Neither: refuses nothing.
        fence: openhydra_network::fence::Behaviour::new(keyed.then(openhydra_network::fence::Fenced::openhydra)),
        incoming_cap,
        connection_limits: libp2p::connection_limits::Behaviour::new(openhydra_network::behaviour::bootstrap_connection_limits()),
        kademlia,
        relay_server: libp2p::swarm::behaviour::toggle::Toggle::from((!no_relay).then_some(relay_server)),
        autonat_v2_server,
        identify,
        dcutr,
        gossipsub,
        ping,
        registry_query,
        // Off only for a test standing in for a bootstrap from before the protocol (hidden flag).
        swarm_req: libp2p::swarm::behaviour::toggle::Toggle::from(
            (!args.iter().any(|a| a == "--test-no-swarm-protocol"))
                .then(|| openhydra_network::swarm_proto::swarm_behaviour(request_response::ProtocolSupport::Full)),
        ),
    };

    // Phase 5.6: Reduced from 600s to 300s to match peer nodes and
    // reclaim dead connections faster.
    let swarm_config = SwarmConfig::with_tokio_executor()
        .with_idle_connection_timeout(Duration::from_secs(300));

    let transport = openhydra_network::transport::with_setup_timeouts(
        transport,
        openhydra_network::transport::OUTBOUND_SETUP_TIMEOUT,
        openhydra_network::transport::INBOUND_SETUP_TIMEOUT,
    );
    let mut swarm = Swarm::new(transport, behaviour, peer_id, swarm_config);
    // Phase 3: gossip goes between the bootstraps directly, not only when they happen to be in each
    // other's mesh: with each user on one bootstrap, that is the only way an announcement made on
    // one reaches the users of another. Explicit status is one-sided: each bootstrap must list the
    // others (`PeerLinks::not_listing_us` warns when one doesn't).
    for p in &configured_peers {
        swarm.behaviour_mut().gossipsub.add_explicit_peer(p);
    }
    // Addresses the operator says peers reach this bootstrap at (a private deployment's bootstrap is
    // on a private network, which isn't confirmed on its own): its relay puts these in reservations.
    let is_quic = |a: &Multiaddr| a.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::QuicV1 | libp2p::multiaddr::Protocol::Quic));
    for addr in parse_flag_multi(&args, "--external")?.unwrap_or_default() {
        if !quic && is_quic(&addr) {
            // Handed out in reservations, it would send peers to a QUIC port nobody answers on.
            info!(%addr, "private network: not using a QUIC --external address (no QUIC; see --private-network-quic)");
            continue;
        }
        info!(%addr, "external address (from --external)");
        swarm.add_external_address(addr);
    }

    for addr in &listen_addrs {
        if !quic && is_quic(addr) {
            info!(%addr, "private network: not listening on QUIC (it can't carry the network key; see --private-network-quic)");
            continue;
        }
        swarm.listen_on(addr.clone())?;
        info!(%addr, "listening");
    }

    info!("bootstrap node running — press Ctrl+C to stop");

    // Relay metrics counters — updated by event handlers, logged by ticker.
    let mut relay_ledger = RelayLedger { sites: site_circuits.clone(), ..Default::default() };
    let mut moved_conns = MovedConns::default();
    let mut total_circuits: u64 = 0;
    // Load tests (`--metrics-bind`): DHT writes received, and provider announces by key, so the load
    // on the nodes nearest a popular model's key can be measured.
    let mut put_record_in: u64 = 0;
    let mut add_provider_in: u64 = 0;
    let mut adds_by_key: std::collections::HashMap<Vec<u8>, u64> = Default::default();
    let mut denied_circuits: u64 = 0;
    // Connections closed for failed pings (MovedConns: a peer that moved, or went silent).
    let mut ping_closed: u64 = 0;
    // Phase 2b: registry queries, and the catalogue last built for them (see `RegistryAnswers`).
    let mut catalogue = RegistryAnswers::new(std::time::Instant::now(), catalogue_warm_up);
    // Private swarms: the store, as saved at the last stop (fix plan D8), and its sync with the peer
    // bootstraps.
    let swarm_store_file = state_dir(&args).map(|d| d.join(SWARM_STORE_FILE));
    let mut swarm_blobs = SwarmAnswers::new();
    swarm_blobs.withhold = parse_flag(&args, "--test-swarm-withhold-kind")
        .map(|v| v.split(',').filter_map(|k| k.trim().parse().ok()).collect())
        .unwrap_or_default();
    if let Some(bytes) = swarm_store_file.as_ref().and_then(|f| std::fs::read(f).ok()) {
        swarm_blobs.store = openhydra_network::swarm_store::SwarmStore::load(&bytes, now_ms());
        info!(blobs = swarm_blobs.store.len(), bytes = swarm_blobs.store.bytes(), "swarm blobs loaded from the last stop");
    }
    let mut swarm_sync = SwarmSync::default();
    // F53: redials from a new port to a peer bootstrap, backing off.
    let mut in_use_redials = RedialBackoff::default();
    let mut swarm_save_ticker = tokio::time::interval(SWARM_STORE_SAVE_EVERY);
    swarm_save_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    swarm_save_ticker.tick().await;
    let mut swarm_save_task: Option<tokio::task::JoinHandle<()>> = None;
    // Each open connection's kind (transport, direction), for the metrics endpoint.
    let mut conn_kinds: std::collections::HashMap<libp2p::swarm::ConnectionId, &'static str> = Default::default();

    // Load tests read this every second (`--metrics-bind`, loopback only; off by default).
    let metrics_json = std::sync::Arc::new(std::sync::Mutex::new(String::from("{}")));
    if let Some(addr) = metrics_bind {
        if !addr.ip().is_loopback() {
            return Err("--metrics-bind must be a loopback address".into());
        }
        let shared = metrics_json.clone();
        let listener = std::net::TcpListener::bind(addr)?;
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let body = shared.lock().map(|b| b.clone()).unwrap_or_default();
                let _ = write!(stream, "HTTP/1.0 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{}", body.len(), body);
            }
        });
        info!(%addr, "metrics endpoint");
    }
    let mut metrics_tick = tokio::time::interval(Duration::from_secs(1));
    metrics_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut gossip_ticker = tokio::time::interval(Duration::from_secs(60));
    gossip_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut metrics_ticker = tokio::time::interval(Duration::from_secs(300));
    metrics_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    // C7: retain the verified PROVIDER_ANNOUNCE records we see (this bootstrap subscribes to the
    // swarm topic, so it receives every announce from its connected providers) so we can answer
    // "who serves model X?" authoritatively — instead of relying on the D-sized gossip mesh to
    // forward the advert to the right consumer, which it does not do reliably across NATs.
    let mut registry = openhydra_network::registry::ProviderRegistry::new(REGISTRY_TTL_MS);
    // Peers whose adverts were refused for their content (an odd model name, an oversized record):
    // warned about once each, so an attempt to push such names through the registry is visible
    // without flooding the log. Bounded; past the cap only the running count is kept.
    let mut content_rejected: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut content_rejected_total: u64 = 0;
    // Copies of the peer bootstraps' registries: one pass per peer at a time, every
    // `registry_sync_every` (the ticker is still made when it is off, and never polled then).
    let mut registry_sync = RegistrySync::default();
    // Phase 3: the links to the peer bootstraps, shedding over the soft limit, and gone checks.
    let mut peer_links = PeerLinks::default();
    let mut shedder = Shedder::new(soft_max_incoming, shed_grace);
    let mut gone_checks = GoneChecks::default();
    let mut gone_suppressed: u64 = 0;
    let mut gone_reported: u64 = 0;
    let mut phase3_tick = tokio::time::interval(Duration::from_secs(1));
    phase3_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut registry_sync_ticker = tokio::time::interval(registry_sync_every.unwrap_or(REGISTRY_SYNC_EVERY));
    registry_sync_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut registry_reaper = tokio::time::interval(Duration::from_secs(REGISTRY_REAP_SECS));
    registry_reaper.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    // Gossip validation (`check_gossip`): a per-author rate, and counts for the metrics line.
    let mut author_rate = AuthorRate::default();
    // Bootstrap scaling plan #8: models per author (new ones on probation for an hour), per network
    // for authors connected directly, and a rate for new authors handed on by peers that aren't our
    // bootstraps. Who is new comes from the first-seen memory, kept on disk across restarts.
    let mut ingress = openhydra_network::ingress_caps::IngressCaps::with_probation();
    let mut ingress_refused: u64 = 0;
    let first_seen_file = state_dir(&args).map(|d| openhydra_network::ingress_caps::FirstSeenFile::new(d.join(FIRST_SEEN_FILE)));
    log_first_seen_start(&ingress.start_from_file(first_seen_file.as_ref().map(|f| f.path()), now_ms()), first_seen_file.as_ref().map(|f| f.path()));
    let mut first_seen_ticker = tokio::time::interval(FIRST_SEEN_SAVE_EVERY);
    first_seen_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    first_seen_ticker.tick().await; // the first tick is now: nothing to save yet
    // A save in progress (on a blocking thread): the next tick waits for it, and a stop for it too.
    let mut first_seen_task: Option<tokio::task::JoinHandle<()>> = None;
    let mut terminate = Terminate::new();
    let mut gossip_rejected: u64 = 0;
    let mut gossip_ignored: u64 = 0;
    // Providers in the registry whose last connection to us closed, and when.
    let mut gone_watch: std::collections::HashMap<libp2p::PeerId, std::time::Instant> = Default::default();
    let mut gone_ticker = tokio::time::interval(Duration::from_secs(5));
    gone_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut allowlist_ticker = tokio::time::interval(ALLOWLIST_REREAD);
    allowlist_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    // Event loop — Phase 4.4: graceful shutdown via signal handling.
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                info!("received SIGINT, shutting down gracefully");
                break;
            }
            // systemd stops the service with SIGTERM: without a handler it killed the process at
            // once, so nothing could be saved on the way out.
            _ = terminate.recv() => {
                info!("received SIGTERM, shutting down gracefully");
                break;
            }
            _ = swarm_save_ticker.tick(), if swarm_store_file.is_some() => {
                // A save at most every 45 s, only when something changed, written off the loop.
                if swarm_save_task.as_ref().is_none_or(|t| t.is_finished()) && swarm_blobs.store.take_changed() {
                    let bytes = swarm_blobs.store.save();
                    let path = swarm_store_file.clone().expect("checked");
                    swarm_save_task = Some(tokio::task::spawn_blocking(move || {
                        if let Err(e) = openhydra_network::ingress_caps::write_first_seen(&path, &bytes) {
                            warn!(%e, path = %path.display(), "swarm blobs: couldn't save");
                        }
                    }));
                }
            }
            _ = first_seen_ticker.tick(), if first_seen_file.is_some() => {
                if let Some(file) = &first_seen_file {
                    save_first_seen_in_background(file, &mut ingress, &mut first_seen_task);
                }
            }
            _ = allowlist_ticker.tick(), if allowlist_file.is_some() => {
                let Some(file) = allowlist_file.as_mut() else { continue };
                match file.check() {
                    AllowlistCheck::Changed { added, removed } => {
                        // The fence closes the connections of every peer no longer on it (and with
                        // them its relay reservation and circuits, gossip and DHT access).
                        openhydra_network::fence::set_credential_peers(file.current.clone());
                        info!(added, removed, peers = file.current.len(), file = %file.path, "peer allowlist changed");
                    }
                    AllowlistCheck::Failed(error) => {
                        warn!(%error, file = %file.path, peers = file.current.len(), "--allow-peers-file can't be read or parsed; keeping the peers it last listed");
                    }
                    AllowlistCheck::Settling | AllowlistCheck::Unchanged => {}
                }
            }
            _ = metrics_tick.tick(), if metrics_bind.is_some() => {
                let topic = gossipsub::IdentTopic::new(openhydra_network::swarm::GOSSIPSUB_TOPIC).hash();
                let provider_keys: Vec<serde_json::Value> = {
                    use libp2p::kad::store::RecordStore;
                    let mut top: Vec<(Vec<u8>, u64)> = adds_by_key.iter().map(|(k, n)| (k.clone(), *n)).collect();
                    top.sort_by(|a, b| b.1.cmp(&a.1));
                    top.into_iter().take(5).map(|(k, n)| {
                        let stored = swarm.behaviour_mut().kademlia.store_mut().providers(&kad::RecordKey::new(&k)).len();
                        serde_json::json!({"key": String::from_utf8_lossy(&k[..k.len().min(120)]), "adds": n, "stored": stored})
                    }).collect()
                };
                // Memory attribution (22 Nov): what each part holds, beside the process's RSS.
                let (kad_records, kad_provider_records, kad_store_bytes) = swarm.behaviour_mut().kademlia.store_mut().oh_sizes();
                let kad_routing_peers: usize = swarm.behaviour_mut().kademlia.kbuckets().map(|b| b.num_entries()).sum();
                let g = &swarm.behaviour().gossipsub;
                let counters = swarm.network_info().connection_counters().clone();
                let json = serde_json::json!({
                    "kad_records": kad_records,
                    "kad_provider_records": kad_provider_records,
                    "kad_store_bytes": kad_store_bytes,
                    "kad_routing_peers": kad_routing_peers,
                    "gossip_queued_bytes": libp2p::gossipsub::openhydra_counters::QUEUED_BYTES.load(std::sync::atomic::Ordering::Relaxed),
                    "gossip_handlers_alive": libp2p::gossipsub::openhydra_counters::HANDLERS_ALIVE.load(std::sync::atomic::Ordering::Relaxed),
                    "gossip_handlers_disabled": libp2p::gossipsub::openhydra_counters::HANDLERS_DISABLED.load(std::sync::atomic::Ordering::Relaxed),
                    "gossip_dropped_over_budget": libp2p::gossipsub::openhydra_counters::DROPPED_OVER_BUDGET.load(std::sync::atomic::Ordering::Relaxed),
                    "pending_out": counters.num_pending_outgoing(),
                    "t_ms": now_ms(),
                    "connected_peers": swarm.connected_peers().count(),
                    "connections": counters.num_established(),
                    "connections_in": counters.num_established_incoming(),
                    "pending_in": counters.num_pending_incoming(),
                    "reservations": relay_ledger.reservations(),
                    "circuits": relay_ledger.circuits(),
                    "total_circuits": total_circuits,
                    "denied_circuits": denied_circuits,
                    "circuits_closed_idle": libp2p::relay::OPENHYDRA_CIRCUITS_CLOSED_IDLE.load(std::sync::atomic::Ordering::Relaxed),
                    "ping_closed": ping_closed,
                    "catalogue_queries": catalogue.queries,
                    "catalogue_refused": catalogue.refused,
                    "catalogue_warming": catalogue.warming,
                    "lookups": catalogue.lookups,
                    "lookups_refused": catalogue.lookups_refused,
                    "swarm_blobs": swarm_blobs.store.len(),
                    "swarm_blob_bytes": swarm_blobs.store.bytes(),
                    "swarm_puts": swarm_blobs.puts,
                    "swarm_gets": swarm_blobs.gets,
                    "swarm_refused": swarm_blobs.refused,
                    "ingress_refused": ingress_refused,
                    "ingress_authors": ingress.authors(),
                    "ingress_remembered": ingress.remembered(),
                    "registry_models": registry.model_count(),
                    "registry_providers": registry.len(),
                    "registry_synced": registry.synced_len(),
                    "registry_sync_passes": registry_sync.passes,
                    "registry_sync_failures": registry_sync.failures,
                    "shed": shedder.shed,
                    "on_probation": shedder.on_probation.len(),
                    "gone_suppressed": gone_suppressed,
                    "gone_reported": gone_reported,
                    "peer_bootstraps_connected": configured_peers.iter().filter(|p| swarm.is_connected(p)).count(),
                    "gossip_topic_peers": g.all_peers().filter(|(_, t)| t.contains(&&topic)).count(),
                    "gossip_mesh_peers": g.mesh_peers(&topic).count(),
                    "gossip_rejected": gossip_rejected,
                    "gossip_ignored": gossip_ignored,
                    "put_record_in": put_record_in,
                    "gossip_bytes_in": libp2p::gossipsub::openhydra_counters::RPC_BYTES_IN.load(std::sync::atomic::Ordering::Relaxed),
                    "gossip_copies_checked": libp2p::gossipsub::openhydra_counters::COPIES_CHECKED.load(std::sync::atomic::Ordering::Relaxed),
                    "gossip_unique": libp2p::gossipsub::openhydra_counters::UNIQUE_MESSAGES.load(std::sync::atomic::Ordering::Relaxed),
                    "gossip_duplicates": libp2p::gossipsub::openhydra_counters::DUPLICATES.load(std::sync::atomic::Ordering::Relaxed),
                    "add_provider_in": add_provider_in,
                    "provider_keys": provider_keys,
                    "conn_kinds": conn_kinds.values().fold(std::collections::BTreeMap::<&str, u64>::new(), |mut m, k| { *m.entry(k).or_default() += 1; m }),
                });
                if let Ok(mut b) = metrics_json.lock() {
                    *b = json.to_string();
                }
            }
            _ = gossip_ticker.tick() => {
                // Mesh vs topic peers: we forward only to mesh peers (30 Oct mesh verification).
                let topic = gossipsub::IdentTopic::new(openhydra_network::swarm::GOSSIPSUB_TOPIC).hash();
                let g = &swarm.behaviour().gossipsub;
                let topic_peers = g.all_peers().filter(|(_, t)| t.contains(&&topic)).count();
                let mesh: Vec<String> = g.mesh_peers(&topic).map(|p| p.to_base58()).collect();
                info!(topic_peers, mesh_peers = mesh.len(), "gossip_mesh");
                debug!(?mesh, "gossip_mesh members");
            }
            _ = phase3_tick.tick() => {
                // Phase 3: shed the connections over the soft limit that neither reserved nor opened a
                // circuit in their grace, and dial the peer bootstraps we've lost.
                let now_i = std::time::Instant::now();
                for id in shedder.due(now_i) {
                    swarm.close_connection(id);
                }
                let inbound = swarm.network_info().connection_counters().num_established_incoming() as usize;
                if let Some(pending) = shedder.pending_cap(inbound) {
                    handshake_cap.store(pending, std::sync::atomic::Ordering::Relaxed);
                    if pending < openhydra_network::behaviour::BOOTSTRAP_MAX_PENDING_INCOMING {
                        info!(inbound, pending, "phase 3: over the soft limit; incoming handshakes in progress capped");
                    } else {
                        info!(inbound, pending, "phase 3: back under the soft limit; incoming handshakes uncapped");
                    }
                }
                for p in peer_links.due_dials(&configured_peers, |p| swarm.is_connected(p), now_i) {
                    let addrs: Vec<Multiaddr> = bootstrap_peers
                        .iter()
                        .filter(|a| a.iter().any(|x| x == libp2p::multiaddr::Protocol::P2p(p)))
                        .map(|a| a.iter().filter(|x| !matches!(x, libp2p::multiaddr::Protocol::P2p(_))).collect())
                        .collect();
                    let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(p)
                        .addresses(addrs)
                        .condition(libp2p::swarm::dial_opts::PeerCondition::DisconnectedAndNotDialing)
                        .build();
                    match swarm.dial(opts) {
                        Ok(()) => debug!(%p, "phase 3: dialling a peer bootstrap"),
                        Err(e) => debug!(%p, %e, "phase 3: peer bootstrap not dialled"),
                    }
                }
            }
            _ = metrics_ticker.tick() => {
                if let Some(every) = registry_sync_every {
                    for p in peer_links.not_listing_us(&configured_peers, std::time::Instant::now(), every) {
                        warn!(%p, "phase 3: this peer bootstrap hasn't asked for our registry: it may not list us as --peer (each bootstrap must list every other), or it runs with sync off or an older build");
                    }
                }
                let peers = swarm.connected_peers().count();
                info!(
                    active_reservations = relay_ledger.reservations(),
                    active_circuits = relay_ledger.circuits(),
                    total_circuits,
                    denied_circuits,
                    ping_closed,
                    ingress_refused,
                    connected_peers = peers,
                    registry_models = registry.model_count(),
                    registry_providers = registry.len(),
                    registry_synced = registry.synced_len(),
                    registry_sync_passes = registry_sync.passes,
                    registry_sync_failures = registry_sync.failures,
                    gossip_rejected,
                    gossip_ignored,
                    "relay_metrics"
                );
            }
            _ = gone_ticker.tick() => {
                let now = std::time::Instant::now();
                let due: Vec<libp2p::PeerId> = gone_watch
                    .iter()
                    .filter(|(p, at)| now.duration_since(**at) >= PROVIDER_GONE_GRACE && !swarm.is_connected(p))
                    .map(|(p, _)| *p)
                    .take(MAX_GONE_PER_TICK)
                    .collect();
                gone_watch.retain(|p, _| !swarm.is_connected(p));
                for p in due {
                    gone_watch.remove(&p);
                    let Some(last_record_ms) = registry.remove_peer(&p.to_base58()) else { continue };
                    // Phase 3: a provider that moved to a peer bootstrap isn't gone. Ask the peers
                    // connected now whether it is connected to them directly (their copies of our
                    // own entry don't count: review 1 Dec); report it gone only if none says so.
                    let peers: Vec<libp2p::PeerId> = configured_peers.iter().copied().filter(|b| swarm.is_connected(b)).collect();
                    if peers.is_empty() {
                        gone_reported += publish_gone(&mut swarm, p, last_record_ms) as u64;
                        continue;
                    }
                    let ids: Vec<request_response::OutboundRequestId> = peers
                        .iter()
                        .map(|b| {
                            let q = openhydra_network::registry_proto::RegistryQuery { direct_of: Some(p.to_base58()), ..Default::default() };
                            swarm.behaviour_mut().registry_query.send_request(b, q)
                        })
                        .collect();
                    gone_checks.start(p, last_record_ms, ids, now + GONE_CHECK_WAIT);
                }
                for (p, last_record_ms) in gone_checks.expired(now) {
                    gone_reported += publish_gone(&mut swarm, p, last_record_ms) as u64;
                }
            }
            _ = registry_sync_ticker.tick(), if registry_sync_every.is_some() => {
                for peer in configured_peers.iter().copied().collect::<Vec<_>>() {
                    registry_sync.start(&mut swarm.behaviour_mut().registry_query, peer, now_ms());
                    // Only over a link that is up (the phase-3 dialler makes it): a request to a peer
                    // we aren't connected to dials it, and that dial is refused while another is in
                    // flight (at every start, phase 3 dials the peers in the same moment), which
                    // fails the request as a dial failure and backed the blob sync off for 30 s.
                    let connected = swarm.is_connected(&peer);
                    if let Some(rr) = swarm.behaviour_mut().swarm_req.as_mut() {
                        swarm_sync.start(rr, peer, connected, std::time::Instant::now());
                    }
                }
            }
            _ = registry_reaper.tick() => {
                swarm_blobs.store.expire(now_ms());
                // Warn again (once each) for authors refused since the last reap.
                content_rejected.clear();
                let removed = registry.reap(now_ms());
                if let Ok(mut a) = announced_peers.lock() {
                    a.retain(|p| registry.serves(&p.to_base58()));
                }
                if removed > 0 {
                    debug!(removed, remaining = registry.len(), "C7 registry: reaped stale providers");
                }
            }
            event = swarm.select_next_some() => {
                match event {
                    libp2p::swarm::SwarmEvent::NewListenAddr { address, .. } => {
                        info!(%address, "new listen address");
                        // A bootstrap is unambiguously public (its public IP sits directly
                        // on the interface), so confirm each globally-routable listen addr
                        // as an EXTERNAL address. Without this the relay server has no
                        // external addresses to put in reservations and hands clients an
                        // empty reservation (`NoAddressesInReservation`), breaking all
                        // cross-NAT circuit routing. This restores what AutoNAT v1 used to
                        // do here (it emitted ExternalAddrConfirmed on its Public verdict);
                        // retiring v1 left only the v2 *server*, which confirms other peers,
                        // never the bootstrap itself. Safe for a bootstrap (unlike a peer,
                        // which may be firewalled — see event_loop's R-DHT-2 reasoning).
                        if openhydra_network::event_loop::is_globally_reachable_addr(&address) {
                            info!(%address, "confirming public listen addr as external (relay reservations)");
                            swarm.add_external_address(address.clone());
                        }
                    }
                    libp2p::swarm::SwarmEvent::Behaviour(event) => {
                        match event {
                            BootstrapBehaviourEvent::Kademlia(kad::Event::RoutingUpdated {
                                peer, ..
                            }) => {
                                info!(%peer, "kademlia routing table updated");
                            }
                            BootstrapBehaviourEvent::RelayServer(
                                relay::Event::ReservationReqAccepted { src_peer_id, renewed },
                            ) => {
                                relay_ledger.reservation_accepted(src_peer_id, renewed); relay_ledger.sync(&net_holdings);
                                shedder.vouched(&src_peer_id);
                                let active_reservations = relay_ledger.reservations();
                                if renewed {
                                    debug!(%src_peer_id, active_reservations, "relay reservation renewed");
                                } else {
                                    info!(%src_peer_id, active_reservations, "relay reservation accepted");
                                }
                            }
                            BootstrapBehaviourEvent::RelayServer(
                                relay::Event::CircuitClosed { src_peer_id, dst_peer_id, error },
                            ) => {
                                relay_ledger.circuit_closed(src_peer_id, dst_peer_id); relay_ledger.sync(&net_holdings);
                                info!(%src_peer_id, %dst_peer_id, ?error, active_circuits = relay_ledger.circuits(), "relay circuit closed");
                                if !relay_ledger.in_use(&src_peer_id) {
                                    let inbound = swarm.network_info().connection_counters().num_established_incoming() as usize;
                                    shedder.unused(&src_peer_id, inbound, std::time::Instant::now());
                                }
                                // F-6 leech lockout: a circuit closed because it
                                // blew the per-circuit byte budget = sustained
                                // abuse → lock the source peer out (jittered
                                // 15-30 min) so the LeechRateLimiter denies its
                                // next reservations/circuits. Only this specific
                                // error counts; normal closes don't penalize.
                                if error
                                    .as_ref()
                                    .map(|e| e.to_string().contains(MAX_CIRCUIT_BYTES_ERROR))
                                    .unwrap_or(false)
                                {
                                    let now = unix_secs_now();
                                    if let Ok(mut t) = leech_table.lock() {
                                        let until = t.record_cap_out(src_peer_id, now, wallclock_jitter_frac());
                                        t.prune(now); // bound memory (cap-outs are rare)
                                        warn!(
                                            %src_peer_id, lockout_until = until,
                                            "leech: circuit exceeded byte budget — locked out (F-6)"
                                        );
                                    }
                                }
                            }
                            // Task 7.1: Relay server — circuit/reservation lifecycle
                            BootstrapBehaviourEvent::RelayServer(
                                relay::Event::CircuitReqAccepted { src_peer_id, dst_peer_id },
                            ) => {
                                relay_ledger.circuit_accepted(src_peer_id, dst_peer_id); relay_ledger.sync(&net_holdings);
                                shedder.vouched(&src_peer_id);
                                total_circuits += 1;
                                info!(%src_peer_id, %dst_peer_id, active_circuits = relay_ledger.circuits(), total_circuits, "relay circuit request accepted");
                            }
                            BootstrapBehaviourEvent::RelayServer(
                                relay::Event::CircuitReqDenied { src_peer_id, dst_peer_id },
                            ) => {
                                denied_circuits += 1;
                                warn!(%src_peer_id, %dst_peer_id, denied_circuits, "relay circuit request denied (capacity limit)");
                            }
                            #[allow(deprecated)]
                            BootstrapBehaviourEvent::RelayServer(
                                relay::Event::ReservationReqAcceptFailed { src_peer_id, error },
                            ) => {
                                relay_ledger.reservation_accept_failed(src_peer_id); relay_ledger.sync(&net_holdings);
                                warn!(%src_peer_id, %error, active_reservations = relay_ledger.reservations(), "relay reservation accept failed (its slot stays taken until the connection closes)");
                            }
                            BootstrapBehaviourEvent::RelayServer(
                                relay::Event::ReservationReqDenied { src_peer_id },
                            ) => {
                                // (Debug: any peer can make these by the thousand.)
                                debug!(%src_peer_id, "relay reservation request denied");
                            }
                            BootstrapBehaviourEvent::RelayServer(
                                relay::Event::ReservationTimedOut { src_peer_id },
                            ) => {
                                relay_ledger.reservation_timed_out(src_peer_id); relay_ledger.sync(&net_holdings);
                                info!(%src_peer_id, active_reservations = relay_ledger.reservations(), "relay reservation timed out");
                                if !relay_ledger.in_use(&src_peer_id) {
                                    let inbound = swarm.network_info().connection_counters().num_established_incoming() as usize;
                                    shedder.unused(&src_peer_id, inbound, std::time::Instant::now());
                                }
                            }
                            #[allow(deprecated)]
                            BootstrapBehaviourEvent::RelayServer(other) => {
                                debug!(?other, "relay server event");
                            }

                            // Task 7.1: Kademlia — routing & query diagnostics
                            BootstrapBehaviourEvent::Kademlia(kad::Event::UnroutablePeer { peer }) => {
                                debug!(%peer, "kademlia: unroutable peer (no known listen address)");
                                dial_back.unroutable(peer);
                                maybe_dial_back(&mut swarm, &mut dial_back, peer);
                            }
                            BootstrapBehaviourEvent::Kademlia(kad::Event::OutboundQueryProgressed {
                                result, step, ..
                            }) => {
                                debug!(?result, last = step.last, "kademlia: outbound query progressed");
                            }
                            BootstrapBehaviourEvent::Kademlia(kad::Event::RoutablePeer { peer, address }) => {
                                debug!(%peer, %address, "kademlia: routable peer");
                            }
                            BootstrapBehaviourEvent::Kademlia(kad::Event::PendingRoutablePeer { peer, address }) => {
                                debug!(%peer, %address, "kademlia: pending routable peer");
                            }
                            BootstrapBehaviourEvent::Kademlia(kad::Event::InboundRequest { request }) => {
                                match request {
                                    // Phase 4 (1 Dec 2026): Kademlia holds no model records. Writes are
                                    // counted (for the metrics) and not stored.
                                    kad::InboundRequest::PutRecord { source, record: Some(_), .. } => {
                                        put_record_in += 1;
                                        debug!(%source, "kademlia: PUT_RECORD refused (no records are kept)");
                                    }
                                    kad::InboundRequest::AddProvider { record: Some(provider) } => {
                                        add_provider_in += 1;
                                        if adds_by_key.len() < 4096 || adds_by_key.contains_key(provider.key.as_ref()) {
                                            *adds_by_key.entry(provider.key.to_vec()).or_default() += 1;
                                        }
                                        debug!(provider = %provider.provider, "kademlia: ADD_PROVIDER refused (no records are kept)");
                                    }
                                    other => debug!(?other, "kademlia: inbound request"),
                                }
                            }
                            BootstrapBehaviourEvent::Kademlia(kad::Event::ModeChanged { new_mode }) => {
                                info!(?new_mode, "kademlia: mode changed");
                            }

                            // R-DHT-11: AutoNAT v2 server — answered a peer's
                            // per-address dial-back request.
                            BootstrapBehaviourEvent::AutonatV2Server(ev) => {
                                debug!(?ev, "autonat v2 server: dial-back handled");
                            }

                            // Task 7.1: Gossipsub — message forwarding & topic membership
                            BootstrapBehaviourEvent::Gossipsub(gossipsub::Event::Message {
                                propagation_source, message_id, message,
                            }) => {
                                debug!(
                                    %propagation_source,
                                    %message_id,
                                    topic = %message.topic,
                                    len = message.data.len(),
                                    "gossipsub: message received/forwarded"
                                );
                                // Check it before it goes any further: gossipsub forwards it only on Accept.
                                let parsed_msg = serde_json::from_slice::<serde_json::Value>(&message.data).ok();
                                // The cheap structural check first, so junk goes before anything else
                                // (load test L9). Then the rate and the ingress caps: they cost little,
                                // and the author is already verified, so one over them spends only its
                                // own allowance and a flood costs no signature checks (load test L3,
                                // 27 Nov). A Reject and an Ignore both drop the message here; neither
                                // lowers its sender's standing (gossipsub scoring is off, see
                                // `GossipVerdict`).
                                let mut verdict = openhydra_network::gossip_check::check_gossip_structure(&message.data, message.source, &configured_peers, now_ms());
                                let sound = matches!(verdict, GossipVerdict::Accept | GossipVerdict::Keep(_));
                                if sound && !message.source.is_some_and(|a| author_rate.allow(a, std::time::Instant::now())) {
                                    verdict = GossipVerdict::Ignore("author over its rate");
                                }
                                if let (true, Some(author)) = (matches!(verdict, GossipVerdict::Accept | GossipVerdict::Keep(_)), message.source) {
                                    // #8: the author's network (connected directly, else unknown), its
                                    // gossip rate, and for an announcement the model caps. Handed on by
                                    // another of our bootstraps, it passed their caps already; by anyone
                                    // else, with its network unknown, a new author takes a token from a
                                    // bucket all such share (adversarial review 29 Nov: one connection
                                    // could bring announces signed by thousands of fresh keys).
                                    let capped = gossip_ingress(&mut ingress, &moved_conns, &author, &propagation_source, &configured_peers, parsed_msg.as_ref(), now_ms());
                                    if let Err(why) = capped {
                                        ingress_refused += 1;
                                        verdict = GossipVerdict::Ignore(why.as_str());
                                    }
                                }
                                if matches!(verdict, GossipVerdict::Accept | GossipVerdict::Keep(_)) {
                                    verdict = check_gossip(&message.data, message.source, &configured_peers, now_ms());
                                }
                                let acceptance = match verdict {
                                    GossipVerdict::Accept => gossipsub::MessageAcceptance::Accept,
                                    GossipVerdict::Keep(why) => {
                                        debug!(%propagation_source, source = ?message.source, why, "gossip: kept, not forwarded");
                                        gossipsub::MessageAcceptance::Ignore
                                    }
                                    GossipVerdict::Reject(why) => {
                                        gossip_rejected += 1;
                                        debug!(%propagation_source, source = ?message.source, why, "gossip: rejected");
                                        gossipsub::MessageAcceptance::Reject
                                    }
                                    GossipVerdict::Ignore(why) => {
                                        gossip_ignored += 1;
                                        debug!(%propagation_source, source = ?message.source, why, "gossip: ignored");
                                        gossipsub::MessageAcceptance::Ignore
                                    }
                                };
                                let _ = swarm.behaviour_mut().gossipsub.report_message_validation_result(&message_id, &propagation_source, acceptance);
                                if !matches!(verdict, GossipVerdict::Accept | GossipVerdict::Keep(_)) {
                                    continue;
                                }
                                // C7: retain verified PROVIDER_ANNOUNCE records into the registry.
                                // `message.source` is the strict-signed ORIGINAL author (not the
                                // relay hop `propagation_source`), so it is the right trust anchor
                                // for `pex_record_is_authentic` — which checks the embedded signed
                                // record AND that this author owns it. Forged/unsigned adverts are
                                // rejected; the store only ever conveys self-signed records.
                                if let (Some(author), Some(parsed)) = (message.source, parsed_msg) {
                                    // A provider withdrawing one of its own models (author = subject,
                                    // fresh signed time, as consumers check): drop it here too, or the
                                    // registry would hand it out until its TTL.
                                    if parsed.get("type").and_then(|v| v.as_str())
                                        == Some(openhydra_network::event_loop::MODEL_WITHDRAWN_TYPE)
                                    {
                                        let subject = parsed.get("libp2p_peer_id").and_then(|v| v.as_str());
                                        let model = parsed.get("model_id").and_then(|v| v.as_str());
                                        let fresh = parsed.get("timestamp").and_then(|v| v.as_u64()).is_some_and(|ts| {
                                            (now_ms() / 1000).abs_diff(ts) <= openhydra_network::event_loop::MODEL_WITHDRAWN_MAX_AGE_SECS
                                        });
                                        if let (Some(subject), Some(model), true) = (subject, model, fresh) {
                                            let at_ms = parsed.get("timestamp").and_then(|v| v.as_u64()).unwrap_or(0).saturating_mul(1000);
                                            if subject == author.to_base58() && registry.withdraw(subject, model, at_ms, now_ms()) {
                                                debug!(%subject, %model, "C7 registry: model withdrawn");
                                            }
                                        }
                                    }
                                    if parsed.get("type").and_then(|v| v.as_str())
                                        == Some(openhydra_network::event_loop::PROVIDER_ANNOUNCE_TYPE)
                                    {
                                        if let Some(rec) = parsed
                                            .get("record")
                                            .and_then(|v| serde_json::from_value::<openhydra_network::types::PeerRecord>(v.clone()).ok())
                                        {
                                            let author_str = author.to_base58();
                                            match openhydra_network::dht::pex_record_is_authentic(&rec, &author_str) {
                                                // Only from an author connected to us directly, and
                                                // counted against the network it connects from: identities
                                                // are free, connections from many networks aren't (review
                                                // 2026-10-29). A provider connects to every bootstrap itself.
                                                // (Load tests: one generator's many peers share an address; count each peer as its own network.)
                                                Ok(()) => match moved_conns.origin_of(&author) {
                                                    Some(origin) => {
                                                        if let Err(e) = openhydra_network::dht::check_record_age(&rec, now_ms()) {
                                                            debug!(%author_str, %e, "C7 registry: refused advert (time)");
                                                        } else if !registry.insert_from(rec, now_ms(), &origin) {
                                                            debug!(%author_str, %origin, "C7 registry: full, or older than the advert held");
                                                        } else if let Ok(mut a) = announced_peers.lock() {
                                                            a.insert(author);
                                                        }
                                                        // A provider announcing to us directly stays over the soft
                                                        // limit, as one that reserves does: a directory-only
                                                        // bootstrap (`--no-relay`) has no reservation to offer, and
                                                        // turned every provider away (review 1 Dec).
                                                        shedder.announced(&author);
                                                    }
                                                    None => debug!(%author_str, "C7 registry: advert from a peer not connected directly; not kept"),
                                                },
                                                Err(e) if openhydra_network::dht::check_record_content(&rec).is_err() => {
                                                    content_rejected_total += 1;
                                                    if content_rejected.len() < 4096 && content_rejected.insert(author_str.clone()) {
                                                        warn!(%author_str, %e, total = content_rejected_total, "C7 registry: refused advert with invalid content");
                                                    }
                                                }
                                                Err(e) => debug!(%author_str, %e, "C7 registry: rejected unauthentic advert"),
                                            }
                                        }
                                    }
                                }
                            }
                            BootstrapBehaviourEvent::Gossipsub(gossipsub::Event::Subscribed {
                                peer_id, topic,
                            }) => {
                                debug!(%peer_id, %topic, "gossipsub: peer subscribed");
                            }
                            BootstrapBehaviourEvent::Gossipsub(gossipsub::Event::Unsubscribed {
                                peer_id, topic,
                            }) => {
                                debug!(%peer_id, %topic, "gossipsub: peer unsubscribed");
                            }
                            BootstrapBehaviourEvent::Gossipsub(gossipsub::Event::GossipsubNotSupported {
                                peer_id,
                            }) => {
                                debug!(%peer_id, "gossipsub: protocol not supported by peer");
                            }

                            // Task 7.1: Identify — peer metadata exchange
                            BootstrapBehaviourEvent::Identify(identify::Event::Received {
                                peer_id, info, ..
                            }) => {
                                debug!(
                                    %peer_id,
                                    protocol_version = %info.protocol_version,
                                    agent_version = %info.agent_version,
                                    listen_addrs = info.listen_addrs.len(),
                                    "identify: received peer info"
                                );
                                dial_back.identified(peer_id, &info.listen_addrs, |a| {
                                    !filter_addrs || openhydra_network::swarm::routable_on_public_network(a)
                                });
                                maybe_dial_back(&mut swarm, &mut dial_back, peer_id);
                            }
                            BootstrapBehaviourEvent::Identify(identify::Event::Sent { peer_id, .. }) => {
                                debug!(%peer_id, "identify: sent local info");
                            }
                            BootstrapBehaviourEvent::Identify(identify::Event::Pushed { peer_id, .. }) => {
                                debug!(%peer_id, "identify: pushed local info");
                            }
                            BootstrapBehaviourEvent::Identify(identify::Event::Error {
                                peer_id, error, ..
                            }) => {
                                debug!(%peer_id, %error, "identify: error");
                            }

                            // Task 7.1: DCUtR — hole-punch results
                            BootstrapBehaviourEvent::Dcutr(dcutr_event) => {
                                match &dcutr_event.result {
                                    Ok(connection_id) => {
                                        info!(
                                            peer_id = %dcutr_event.remote_peer_id,
                                            %connection_id,
                                            "dcutr: direct connection upgrade succeeded"
                                        );
                                    }
                                    Err(error) => {
                                        warn!(
                                            peer_id = %dcutr_event.remote_peer_id,
                                            %error,
                                            "dcutr: direct connection upgrade failed"
                                        );
                                    }
                                }
                            }

                            // Task 7.1: Ping — connection health
                            BootstrapBehaviourEvent::Ping(ping::Event { peer, connection, result }) => {
                                match result {
                                    Ok(rtt) => {
                                        debug!(%peer, ?rtt, "ping: success");
                                        moved_conns.ping_ok(connection, std::time::Instant::now());
                                    }
                                    Err(error) => {
                                        // (Debug: every connection of every peer can produce one every
                                        // 15–35 s, so a remote could fill the journal with them.)
                                        debug!(%peer, %error, "ping: failure");
                                        if matches!(error, ping::Failure::Unsupported) {
                                            continue;
                                        }
                                        match moved_conns.ping_failed(connection, std::time::Instant::now(), relay_ledger.in_circuit(&peer)) {
                                            PingClose::Keep => {}
                                            PingClose::Moved => {
                                                let (old, newer) = moved_conns.ips_for_close(connection);
                                                info!(%peer, ?connection, old = ?old, answering = ?newer, "closing a connection left behind on a network the peer moved off");
                                                ping_closed += 1;
                                                swarm.close_connection(connection);
                                            }
                                            PingClose::Silent => {
                                                debug!(%peer, ?connection, "closing a connection whose pings have failed: its peer went silent");
                                                ping_closed += 1;
                                                swarm.close_connection(connection);
                                            }
                                        }
                                    }
                                }
                            }

                            // C7: answer a consumer's registry query from the retained store. The
                            // records are the providers' own self-signed PeerRecords (verified on
                            // ingest); the consumer re-verifies before dialing. Inbound-only, so
                            // only Request/InboundFailure ever occur — other variants are ignored.
                            BootstrapBehaviourEvent::RegistryQuery(request_response::Event::Message {
                                peer, message: request_response::Message::Request { request, channel, .. },
                            }) => {
                                let from_peer_bootstrap = configured_peers.contains(&peer);
                                if from_peer_bootstrap && request.sync.is_some() {
                                    peer_links.sync_from(peer, std::time::Instant::now());
                                }
                                let mut reply = catalogue.answer(&registry, peer, from_peer_bootstrap, &request, std::time::Instant::now(), now_ms());
                                // Our clock, on every reply: nodes compare it with theirs (clock_skew).
                                reply.server_time_ms = Some(now_ms().saturating_add_signed(test_clock_offset_ms));
                                if swarm
                                    .behaviour_mut()
                                    .registry_query
                                    .send_response(channel, reply)
                                    .is_err()
                                {
                                    debug!(%peer, "C7 registry: response channel closed before send");
                                }
                            }
                            // 1 Dec: a page of a peer bootstrap's registry, for the pass we asked for.
                            BootstrapBehaviourEvent::RegistryQuery(request_response::Event::Message {
                                peer, message: request_response::Message::Response { request_id, response },
                            }) => {
                                match gone_checks.answered(request_id, &response) {
                                    Some(GoneVerdict::Elsewhere(p)) => {
                                        gone_suppressed += 1;
                                        info!(%p, at = %peer, "provider gone from here, listed by a peer bootstrap: not reported gone");
                                    }
                                    Some(GoneVerdict::Gone(p, last_record_ms)) => gone_reported += publish_gone(&mut swarm, p, last_record_ms) as u64,
                                    Some(GoneVerdict::Waiting) => {}
                                    None => registry_sync.page_arrived(&mut swarm.behaviour_mut().registry_query, &mut registry, peer, request_id, response, now_ms()),
                                }
                            }
                            BootstrapBehaviourEvent::RegistryQuery(request_response::Event::OutboundFailure { peer, request_id, error, .. }) => {
                                match gone_checks.failed(request_id) {
                                    Some(GoneVerdict::Gone(p, last_record_ms)) => gone_reported += publish_gone(&mut swarm, p, last_record_ms) as u64,
                                    Some(_) => {}
                                    None => registry_sync.failed(peer, request_id, &error),
                                }
                            }
                            BootstrapBehaviourEvent::RegistryQuery(other) => {
                                debug!(?other, "C7 registry: other event");
                            }
                            // Private swarms: a member's upload or lookup, or a peer bootstrap's sync.
                            BootstrapBehaviourEvent::SwarmReq(request_response::Event::Message {
                                peer, message: request_response::Message::Request { request, channel, .. },
                            }) => {
                                let from_peer_bootstrap = configured_peers.contains(&peer);
                                // Relayed is the connection's, never the addresses a peer advertises
                                // (fix plan 3.2): every relayed peer shares one network's share.
                                let network = moved_conns.origin_of(&peer).unwrap_or_else(|| openhydra_network::swarm_store::RELAYED_NETWORK.to_string());
                                let reply = swarm_blobs.answer(peer, from_peer_bootstrap, &network, request, std::time::Instant::now(), now_ms());
                                if let Some(rr) = swarm.behaviour_mut().swarm_req.as_mut() {
                                    let _ = rr.send_response(channel, reply);
                                }
                            }
                            BootstrapBehaviourEvent::SwarmReq(request_response::Event::Message {
                                peer, message: request_response::Message::Response { request_id, response },
                            }) => {
                                if let Some(rr) = swarm.behaviour_mut().swarm_req.as_mut() {
                                    swarm_sync.page_arrived(rr, &mut swarm_blobs.store, peer, request_id, response, std::time::Instant::now(), now_ms());
                                }
                            }
                            BootstrapBehaviourEvent::SwarmReq(request_response::Event::OutboundFailure { peer, request_id, error, .. }) => {
                                swarm_sync.failed(peer, request_id, &error, std::time::Instant::now());
                            }
                            BootstrapBehaviourEvent::SwarmReq(_) => {}
                        }
                    }
                    libp2p::swarm::SwarmEvent::ConnectionEstablished { peer_id: p, connection_id, endpoint, .. } => {
                        // At info (with the address) only for the other bootstraps; anyone can open and
                        // close connections at will, and users' addresses don't belong in the journal.
                        if configured_peers.contains(&p) {
                            in_use_redials.connected(&p);
                            info!(%p, remote = %endpoint.get_remote_address(), "connection established");
                        } else {
                            debug!(%p, "connection established");
                        }
                        relay_ledger.connection_established(p, endpoint.is_relayed()); relay_ledger.sync(&net_holdings);
                        if metrics_bind.is_some() {
                            let quic = endpoint.get_remote_address().iter().any(|x| matches!(x, libp2p::multiaddr::Protocol::QuicV1));
                            conn_kinds.insert(connection_id, match (endpoint.is_relayed(), quic, endpoint.is_dialer()) {
                                (true, _, _) => "relayed",
                                (false, true, false) => "quic_in",
                                (false, true, true) => "quic_out",
                                (false, false, false) => "tcp_in",
                                (false, false, true) => "tcp_out",
                            });
                        }
                        gone_watch.remove(&p);
                        // Back before its gone check finished: not gone (review 1 Dec).
                        gone_checks.end(&p);
                        if configured_peers.contains(&p) {
                            peer_links.connected(p, std::time::Instant::now());
                        }
                        // Phase 3: over the soft limit, a new incoming connection is on probation.
                        if !endpoint.is_dialer() && !endpoint.is_relayed() {
                            let inbound = swarm.network_info().connection_counters().num_established_incoming() as usize;
                            if shedder.established(connection_id, p, inbound, configured_peers.contains(&p), std::time::Instant::now()) {
                                debug!(%p, inbound, "phase 3: over the soft limit; it must reserve or open a circuit");
                            }
                        }
                        if !endpoint.is_relayed() {
                            if let Some(ip) = multiaddr_ip(endpoint.get_remote_address()) {
                                moved_conns.established(connection_id, p, ip, std::time::Instant::now());
                            }
                        }
                        dial_failures.remove(&p);
                        if dial_back.finished(&connection_id) {
                            info!(%p, "dial-back connected: the routing table can list it now");
                        }
                        if let libp2p::core::ConnectedPoint::Listener { send_back_addr, .. } = &endpoint {
                            dial_back.inbound(p, send_back_addr);
                        }
                    }
                    libp2p::swarm::SwarmEvent::ConnectionClosed { peer_id: p, connection_id, endpoint, cause, .. } => {
                        if configured_peers.contains(&p) {
                            info!(%p, remote = %endpoint.get_remote_address(), ?cause, "connection closed");
                        } else {
                            debug!(%p, ?cause, "connection closed");
                        }
                        moved_conns.closed(connection_id);
                        conn_kinds.remove(&connection_id);
                        shedder.closed(connection_id, &p);
                        if configured_peers.contains(&p) && !swarm.is_connected(&p) {
                            peer_links.closed(p, std::time::Instant::now());
                        }
                        relay_ledger.connection_closed(p, endpoint.is_relayed()); relay_ledger.sync(&net_holdings);
                        // Only a connection that broke (an I/O error: a reset, a QUIC idle timeout —
                        // what every killed provider's last connection showed, e2e test 30 Oct) can
                        // mean the provider died; one that went idle (keep-alive) or that we closed
                        // ourselves (no cause) is a live provider (review 2026-10-30).
                        let broke = matches!(cause, Some(libp2p::swarm::ConnectionError::IO(_)));
                        if broke && !swarm.is_connected(&p) && gone_watch.len() < MAX_GONE_WATCH && registry.serves(&p.to_base58()) {
                            // Mesh verification 30 Oct: how a provider's last connection ends (a
                            // crash vs an idle close vs a clean exit) decides whether "gone" is right.
                            info!(%p, ?cause, relayed = endpoint.is_relayed(), "provider's last connection closed: watching it");
                            gone_watch.entry(p).or_insert_with(std::time::Instant::now);
                        }
                    }
                    // Task 7.1: Swarm-level events — no more catch-all
                    libp2p::swarm::SwarmEvent::OutgoingConnectionError { peer_id, connection_id, error } => {
                        if dial_back.finished(&connection_id) {
                            // A peer behind NAT can't be dialled: expected, and tried once an hour.
                            info!(?peer_id, %error, "dial-back failed");
                            continue;
                        }
                        // A failed dial to one of the other bootstraps matters; others (AutoNAT dial-backs a
                        // peer asks for, Kademlia's own dials) are routine and a remote can cause them at will.
                        if let Some(p) = peer_id.filter(|p| configured_peers.contains(p)) {
                            warn!(?peer_id, %error, "outgoing connection error");
                            // Refused because our port's earlier connection to it is still in TIME_WAIT
                            // (a restart), or because the peer bootstrap dialled us from its listening
                            // port at the same moment (2 Dec 2026: two bootstraps on one machine did so in
                            // step every time and never linked): dial again from a new port, as nodes do.
                            let addrs: Vec<Multiaddr> = openhydra_network::transport::addrs_refused_as_in_use(&error)
                                .into_iter()
                                .map(|a: Multiaddr| a.into_iter().filter(|x| !matches!(x, libp2p::multiaddr::Protocol::P2p(_))).collect())
                                .collect();
                            if !addrs.is_empty() && !swarm.is_connected(&p) && in_use_redials.allow(p, std::time::Instant::now()) {
                                let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(p)
                                    .addresses(addrs)
                                    .condition(libp2p::swarm::dial_opts::PeerCondition::Always)
                                    .allocate_new_port()
                                    .build();
                                match swarm.dial(opts) {
                                    Ok(()) => info!(%p, "peer bootstrap: address in use; dialling from a new port"),
                                    Err(e) => debug!(%p, %e, "peer bootstrap: redial from a new port not started"),
                                }
                            }
                        } else {
                            debug!(?peer_id, %error, "outgoing connection error");
                        }
                        // A routing-table peer we've failed to reach for a while leaves the table, so we
                        // stop dialling it and stop handing it to every agent that asks us for peers
                        // (2026-10-27: two retired seeds were still dialled by all four bootstraps and
                        // every agent, and agents' DHT writes kept timing out on them). Only table
                        // members are counted (peers a query merely learned can't flood the counts),
                        // never the configured bootstrap peers, and the failures must span
                        // DIAL_FAILURE_SPAN so a peer restarting through a burst of dials stays. Nothing
                        // is counted while we reach none of the other bootstraps: our own outage would
                        // otherwise empty the table. Kademlia doesn't re-add a peer that later dials
                        // in; one of our own lookups must dial it.
                        if let Some(p) = peer_id {
                            if dial_failure_means_unreachable(&error)
                                && configured_peers.iter().any(|b| swarm.is_connected(b))
                                && !swarm.is_connected(&p)
                                && !configured_peers.contains(&p)
                                && swarm.behaviour_mut().kademlia.kbucket(p).is_some_and(|b| b.iter().any(|e| *e.node.key.preimage() == p))
                                && count_dial_failure(&mut dial_failures, p, std::time::Instant::now())
                                && swarm.behaviour_mut().kademlia.remove_peer(&p).is_some()
                            {
                                info!(%p, "dropped unreachable peer from the routing table");
                            }
                        }
                    }
                    // A connection a limit turned away is routine (and can come by the thousand).
                    libp2p::swarm::SwarmEvent::IncomingConnectionError {
                        error: error @ libp2p::swarm::ListenError::Denied { .. }, send_back_addr, ..
                    } => {
                        debug!(%error, %send_back_addr, "incoming connection denied");
                    }
                    libp2p::swarm::SwarmEvent::IncomingConnectionError { error, local_addr, send_back_addr, .. } => {
                        debug!(%error, %local_addr, %send_back_addr, "incoming connection error");
                    }
                    libp2p::swarm::SwarmEvent::ExternalAddrConfirmed { address } => {
                        info!(%address, "external address confirmed");
                    }
                    libp2p::swarm::SwarmEvent::ExternalAddrExpired { address } => {
                        info!(%address, "external address expired");
                    }
                    libp2p::swarm::SwarmEvent::NewExternalAddrCandidate { address } => {
                        debug!(%address, "new external address candidate");
                    }
                    libp2p::swarm::SwarmEvent::NewExternalAddrOfPeer { peer_id, address } => {
                        debug!(%peer_id, %address, "discovered new address of peer");
                    }
                    libp2p::swarm::SwarmEvent::ExpiredListenAddr { address, .. } => {
                        info!(%address, "listen address expired");
                    }
                    libp2p::swarm::SwarmEvent::ListenerClosed { addresses, reason, .. } => {
                        warn!(?addresses, ?reason, "listener closed");
                    }
                    libp2p::swarm::SwarmEvent::ListenerError { error, .. } => {
                        warn!(%error, "listener error");
                    }
                    libp2p::swarm::SwarmEvent::Dialing { peer_id, .. } => {
                        debug!(?peer_id, "dialing peer");
                    }
                    libp2p::swarm::SwarmEvent::IncomingConnection { local_addr, send_back_addr, .. } => {
                        debug!(%local_addr, %send_back_addr, "incoming connection");
                    }
                    // #[non_exhaustive] requires a catch-all for future SwarmEvent variants.
                    other => {
                        debug!(?other, "unhandled swarm event");
                    }
                }
            }
        }
    }

    // Keep the swarm blobs for the next start (fix plan D8).
    if let Some(path) = &swarm_store_file {
        if let Some(t) = swarm_save_task.take() {
            let _ = tokio::time::timeout(FIRST_SEEN_STOP_WAIT, t).await;
        }
        if let Err(e) = openhydra_network::ingress_caps::write_first_seen(path, &swarm_blobs.store.save()) {
            warn!(%e, path = %path.display(), "swarm blobs: couldn't save on stop");
        }
    }
    // Keep who was seen for the next start.
    if let Some(file) = &first_seen_file {
        save_first_seen_on_stop(file, &mut ingress, first_seen_task.take()).await;
    }
    Ok(())
}

/// How long a stop waits for a periodic save still being written. Past it the stop's own save goes
/// ahead anyway: it is the newer snapshot, and the older can no longer be renamed over it (each has
/// a generation, `FirstSeenFile`).
const FIRST_SEEN_STOP_WAIT: Duration = Duration::from_secs(10);

/// What the start of the first-seen memory found, in the log. No state directory is a warning: the
/// memory is then lost on every restart and each start opens a fresh grace hour (second adversarial
/// review, 29 Nov: it was an info line, easy to miss on a unit missing `StateDirectory=`).
fn log_first_seen_start(start: &openhydra_network::ingress_caps::FirstSeenStart, path: Option<&std::path::Path>) {
    use openhydra_network::ingress_caps::FirstSeenStart as S;
    let path = path.map(|p| p.display().to_string()).unwrap_or_default();
    match start {
        S::NoStateDir => warn!("ingress caps: no state directory (--state-dir or $STATE_DIRECTORY): the first-seen memory isn't kept across restarts, and every start opens a fresh grace hour in which new authors count as established; run it from the repository's unit (StateDirectory=)"),
        S::Empty => info!(%path, "ingress caps: no first-seen memory yet; authors seen in the first hour count as established"),
        S::Unreadable(e) => warn!(%e, %path, "ingress caps: first-seen memory unreadable; starting with none (authors seen in the first hour count as established)"),
        S::Loaded { authors } => info!(authors, %path, "ingress caps: first-seen memory loaded"),
        S::GraceResumed { authors, until_ms } => info!(authors, %path, grace_left_s = until_ms.saturating_sub(now_ms()) / 1000, "ingress caps: first-seen memory loaded; the grace hour a previous start began goes on"),
    }
}

/// The periodic save: a snapshot, if the memory changed, written on a blocking thread, unless the
/// previous one is still being written. A write that failed marks the memory unsaved, so this saves
/// it again (second adversarial review, 29 Nov: it stayed marked saved, and was lost).
fn save_first_seen_in_background(
    file: &Arc<openhydra_network::ingress_caps::FirstSeenFile>,
    ingress: &mut openhydra_network::ingress_caps::IngressCaps,
    task: &mut Option<tokio::task::JoinHandle<()>>,
) {
    if task.as_ref().is_some_and(|t| !t.is_finished()) {
        return;
    }
    file.restore_unsaved(ingress);
    let Some(snap) = file.snapshot(ingress, false) else { return };
    let file = file.clone();
    *task = Some(tokio::task::spawn_blocking(move || {
        if let Err(e) = file.write(snap) {
            warn!(%e, path = %file.path().display(), "ingress caps: first-seen memory not saved; trying again at the next save");
        }
    }));
}

/// The save on a stop (SIGTERM, SIGINT): after the periodic save in flight, if any, finishes (at
/// most [`FIRST_SEEN_STOP_WAIT`]); whichever finishes last, the newer snapshot is what stays.
async fn save_first_seen_on_stop(
    file: &Arc<openhydra_network::ingress_caps::FirstSeenFile>,
    ingress: &mut openhydra_network::ingress_caps::IngressCaps,
    in_flight: Option<tokio::task::JoinHandle<()>>,
) {
    if let Some(t) = in_flight {
        if tokio::time::timeout(FIRST_SEEN_STOP_WAIT, t).await.is_err() {
            warn!("ingress caps: a periodic save is still being written; saving the newer memory anyway");
        }
    }
    let Some(snap) = file.snapshot(ingress, true) else { return };
    let path = file.path().display().to_string();
    let writer = file.clone();
    match tokio::task::spawn_blocking(move || writer.write(snap)).await {
        Ok(Ok(_)) => info!(authors = ingress.remembered(), %path, "ingress caps: first-seen memory saved"),
        Ok(Err(e)) => warn!(%e, %path, "ingress caps: first-seen memory not saved"),
        Err(e) => warn!(%e, %path, "ingress caps: first-seen memory not saved"),
    }
}

/// #8: the ingress caps for a sound gossip message by `author`, handed on by `propagation_source`:
/// its network's gossip rate when the author is connected directly, and for an announcement the
/// model caps, by where it came from ([`openhydra_network::ingress_caps::gossip_origin`]: handed on
/// by one of our bootstraps (`configured_peers`), it passed their caps already; by anyone else, a
/// new author is charged to, and counted under, that forwarder's network). The gossip handler's own
/// path.
fn gossip_ingress(
    ingress: &mut openhydra_network::ingress_caps::IngressCaps,
    moved_conns: &MovedConns,
    author: &libp2p::PeerId,
    propagation_source: &libp2p::PeerId,
    configured_peers: &std::collections::HashSet<libp2p::PeerId>,
    parsed: Option<&serde_json::Value>,
    now: u64,
) -> Result<(), openhydra_network::ingress_caps::Refused> {
    let net = moved_conns.origin_of(author);
    if let Some(n) = net.as_deref() {
        ingress.network_message(n, now)?;
    }
    let Some(model) = parsed
        .filter(|v| v.get("type").and_then(|t| t.as_str()) == Some(openhydra_network::event_loop::PROVIDER_ANNOUNCE_TYPE))
        .and_then(|v| v.pointer("/record/model_id"))
        .and_then(|m| m.as_str())
    else {
        return Ok(());
    };
    let mut forwarder_net = None;
    let origin = openhydra_network::ingress_caps::gossip_origin(net.as_deref(), propagation_source, configured_peers, &mut forwarder_net, |p| {
        moved_conns.origin_of(p).unwrap_or_else(|| format!("relayed:{p}"))
    });
    ingress.announce(author, model, origin, now)
}

/// Where the bootstrap keeps its state: `--state-dir`, else the first of systemd's
/// `$STATE_DIRECTORY` (set by the unit's `StateDirectory=`), else none.
fn state_dir(args: &[String]) -> Option<PathBuf> {
    parse_flag(args, "--state-dir")
        .or_else(|| std::env::var("STATE_DIRECTORY").ok().and_then(|v| v.split(':').next().map(str::to_owned)))
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
}

/// SIGTERM, where there is one (a future that never resolves elsewhere, or if it can't be watched).
struct Terminate {
    #[cfg(unix)]
    signal: Option<tokio::signal::unix::Signal>,
}

impl Terminate {
    fn new() -> Self {
        Self {
            #[cfg(unix)]
            signal: tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .map_err(|e| warn!(%e, "SIGTERM can't be watched; a stop won't save state"))
                .ok(),
        }
    }

    async fn recv(&mut self) {
        #[cfg(unix)]
        if let Some(s) = self.signal.as_mut() {
            s.recv().await;
            return;
        }
        std::future::pending::<()>().await
    }
}

/// The catalogue as last built for catalogue queries: when (a monotonic clock, so a wall-clock step
/// back can't freeze it), the entries, and their tag.
struct CatalogueCache {
    at: std::time::Instant,
    entries: Vec<openhydra_network::registry_proto::CatalogueEntry>,
    tag: String,
}

impl CatalogueCache {
    /// The cached catalogue, built again by `build` when there is none or it is [`CATALOGUE_REUSE`] old.
    fn current<'a>(
        cache: &'a mut Option<CatalogueCache>,
        now: std::time::Instant,
        build: impl FnOnce() -> Vec<openhydra_network::registry_proto::CatalogueEntry>,
    ) -> &'a CatalogueCache {
        if cache.as_ref().map_or(true, |c| now.saturating_duration_since(c.at) >= CATALOGUE_REUSE) {
            let entries = build();
            let tag = openhydra_network::registry_proto::catalogue_tag(&entries);
            *cache = Some(CatalogueCache { at: now, entries, tag });
        }
        cache.as_ref().expect("just set")
    }
}

/// Catalogue queries per peer: [`CATALOGUE_QUERY_BURST`] at once, then one per
/// [`CATALOGUE_QUERY_EVERY`]. Bounded: past [`MAX_CATALOGUE_PEERS`] peers, those whose bucket has
/// refilled go (they would start full anyway), then, if none has, the one heard from longest ago.
struct CatalogueRate {
    buckets: HashMap<libp2p::PeerId, (f64, std::time::Instant)>,
    /// Queries at once, and one more per `every`.
    burst: f64,
    every: Duration,
}

impl Default for CatalogueRate {
    fn default() -> Self {
        Self::new(CATALOGUE_QUERY_BURST, CATALOGUE_QUERY_EVERY)
    }
}

impl CatalogueRate {
    fn new(burst: f64, every: Duration) -> Self {
        Self { buckets: HashMap::new(), burst, every }
    }

    #[cfg(test)]
    fn allow(&mut self, peer: libp2p::PeerId, now: std::time::Instant) -> bool {
        self.take(peer, now).is_ok()
    }

    /// A token for `peer`'s query, or how long until it has one.
    fn take(&mut self, peer: libp2p::PeerId, now: std::time::Instant) -> Result<(), Duration> {
        let (burst, every) = (self.burst, self.every);
        let refill = |tokens: f64, at: std::time::Instant| (tokens + now.saturating_duration_since(at).as_secs_f64() / every.as_secs_f64()).min(burst);
        if !self.buckets.contains_key(&peer) && self.buckets.len() >= MAX_CATALOGUE_PEERS {
            self.buckets.retain(|_, (tokens, at)| refill(*tokens, *at) < burst);
            if self.buckets.len() >= MAX_CATALOGUE_PEERS {
                // An eighth at once, those heard from longest ago: a stream of new peer ids then
                // costs one scan per thousand, not one each.
                let n = MAX_CATALOGUE_PEERS / 8;
                let mut order: Vec<(std::time::Instant, libp2p::PeerId)> = self.buckets.iter().map(|(p, (_, at))| (*at, *p)).collect();
                order.select_nth_unstable_by_key(n - 1, |(at, _)| *at);
                for (_, p) in &order[..n] {
                    self.buckets.remove(p);
                }
            }
        }
        let (tokens, at) = self.buckets.entry(peer).or_insert((burst, now));
        *tokens = refill(*tokens, *at);
        *at = now.max(*at);
        if *tokens >= 1.0 {
            *tokens -= 1.0;
            Ok(())
        } else {
            Err(every.mul_f64(1.0 - *tokens))
        }
    }
}

/// Model lookups per peer (review 1 Dec: they had no limit, and a gateway asked for a mistyped model
/// in a loop sent its home bootstrap ~4 lookups per request): [`LOOKUP_BURST`] at once, then one per
/// [`LOOKUP_EVERY`] (10 a second), far above what a node with a discover cache asks.
const LOOKUP_BURST: f64 = 50.0;
const LOOKUP_EVERY: Duration = Duration::from_millis(100);

/// Whole seconds to wait for `d`, at least one (a consumer sleeping 0 s would ask again at once).
fn retry_secs(d: Duration) -> u32 {
    (d.as_millis().div_ceil(1000) as u64).clamp(1, u32::MAX as u64) as u32
}

/// C7: how a bootstrap answers registry queries, with its counts for the metrics line.
/// Private swarms (2 Dec 2026): the sealed blobs members leave here, and the answers to them. The
/// bootstrap can't read a blob; it keeps them per uploader slot within bounds
/// ([`openhydra_network::swarm_store`]), answers lookups by tag, and shares what was uploaded to it
/// directly with its peer bootstraps.
struct SwarmAnswers {
    store: openhydra_network::swarm_store::SwarmStore,
    /// Tests only (`--test-swarm-withhold-kind 2,4`): a hostile bootstrap that leaves these kinds out
    /// of its answers.
    withhold: Vec<u8>,
    put_rate: CatalogueRate,
    get_rate: CatalogueRate,
    puts: u64,
    gets: u64,
    refused: u64,
}

/// Uploads one peer may make at once, then one per [`SWARM_PUT_EVERY`] (a provider sends its advert
/// every 2 minutes for each of its swarms).
const SWARM_PUT_BURST: f64 = 16.0;
const SWARM_PUT_EVERY: Duration = Duration::from_secs(5);
const SWARM_GET_BURST: f64 = 30.0;
const SWARM_GET_EVERY: Duration = Duration::from_secs(1);

impl SwarmAnswers {
    fn new() -> Self {
        Self {
            store: Default::default(),
            withhold: Vec::new(),
            put_rate: CatalogueRate::new(SWARM_PUT_BURST, SWARM_PUT_EVERY),
            get_rate: CatalogueRate::new(SWARM_GET_BURST, SWARM_GET_EVERY),
            puts: 0,
            gets: 0,
            refused: 0,
        }
    }

    /// The answer to a swarm request. `network`: the asker's (its newest direct connection's; all
    /// relayed peers share [`openhydra_network::swarm_store::RELAYED_NETWORK`]).
    fn answer(
        &mut self,
        peer: libp2p::PeerId,
        from_peer_bootstrap: bool,
        network: &str,
        request: SwarmRequest,
        now: std::time::Instant,
        now_ms: u64,
    ) -> SwarmReply {
        use openhydra_network::swarm_proto::{SyncItem, SyncPage};
        match request {
            SwarmRequest::Sync { after } => {
                if !from_peer_bootstrap {
                    return SwarmReply::not_here("a sync goes only to this bootstrap's peers");
                }
                let (items, cursor) = self.store.sync_page(after.as_ref(), now_ms);
                let items = items.into_iter().map(|(blob, network)| SyncItem { blob, network }).collect();
                SwarmReply { sync: Some(SyncPage { items, cursor }), ..SwarmReply::ok() }
            }
            SwarmRequest::Put { blob } => {
                if let Err(wait) = self.put_rate.take(peer, now) {
                    self.refused += 1;
                    return SwarmReply::later("rate", retry_secs(wait));
                }
                match self.store.put(blob, &peer.to_base58(), network, true, now_ms) {
                    Ok(()) => {
                        self.puts += 1;
                        SwarmReply::ok()
                    }
                    Err(e) => {
                        self.refused += 1;
                        debug!(%peer, %e, "swarm blob not kept");
                        SwarmReply::refused(e.to_string())
                    }
                }
            }
            SwarmRequest::Get { tags, uploaders, after } => {
                if !from_peer_bootstrap {
                    if let Err(wait) = self.get_rate.take(peer, now) {
                        self.refused += 1;
                        return SwarmReply::later("rate", retry_secs(wait));
                    }
                }
                self.gets += 1;
                let (mut blobs, next) = self.store.get(&tags, &uploaders, after.as_ref(), now_ms);
                blobs.retain(|b| !self.withhold.contains(&b.kind));
                SwarmReply { blobs, next, ..SwarmReply::ok() }
            }
            SwarmRequest::Enroll { .. } => SwarmReply::not_here("bootstraps take no enrollments"),
        }
    }
}

/// Review F53: a peer bootstrap refused as "address in use" is dialled again from a new port, but
/// not in a tight loop: 1 s after the first refusal, doubling to a minute, until it connects.
#[derive(Default)]
struct RedialBackoff {
    peers: HashMap<libp2p::PeerId, (std::time::Instant, u32)>,
}

impl RedialBackoff {
    fn allow(&mut self, peer: libp2p::PeerId, now: std::time::Instant) -> bool {
        match self.peers.get(&peer).copied() {
            Some((last, n)) if now < last + Duration::from_secs(1).saturating_mul(1u32 << n.min(6)).min(Duration::from_secs(60)) => false,
            prev => {
                self.peers.insert(peer, (now, prev.map_or(0, |(_, n)| n.saturating_add(1))));
                true
            }
        }
    }

    fn connected(&mut self, peer: &libp2p::PeerId) {
        self.peers.remove(peer);
    }
}

/// Where the swarm blobs are kept across restarts, in the state directory (fix plan D8), and how
/// often they are saved when changed.
const SWARM_STORE_FILE: &str = "swarm_blobs.json";
const SWARM_STORE_SAVE_EVERY: Duration = Duration::from_secs(45);

/// Private swarms: this bootstrap's copies of the blobs uploaded to its peer bootstraps. Each pass
/// reads only what changed since the last (review F18: the whole store was re-sent every 60 s); a
/// peer that fails is asked again after a back-off (F53).
#[derive(Default)]
struct SwarmSync {
    open: HashMap<libp2p::PeerId, request_response::OutboundRequestId>,
    cursors: HashMap<libp2p::PeerId, openhydra_network::swarm_store::SyncCursor>,
    backoff: HashMap<libp2p::PeerId, (std::time::Instant, u32)>,
    passes: u64,
}

impl SwarmSync {
    /// Ask `peer` for the next page, if it is `connected`, no pass from it is under way and its
    /// back-off is over.
    fn start(&mut self, rr: &mut request_response::Behaviour<SwarmCodec>, peer: libp2p::PeerId, connected: bool, now: std::time::Instant) {
        if !connected || self.open.contains_key(&peer) || self.backoff.get(&peer).is_some_and(|(until, _)| *until > now) {
            return;
        }
        let after = self.cursors.get(&peer).copied();
        self.open.insert(peer, rr.send_request(&peer, SwarmRequest::Sync { after }));
    }

    fn page_arrived(
        &mut self,
        rr: &mut request_response::Behaviour<SwarmCodec>,
        store: &mut openhydra_network::swarm_store::SwarmStore,
        peer: libp2p::PeerId,
        request_id: request_response::OutboundRequestId,
        reply: SwarmReply,
        now: std::time::Instant,
        now_ms: u64,
    ) {
        if self.open.get(&peer) != Some(&request_id) {
            return;
        }
        self.open.remove(&peer);
        let Some(page) = reply.sync else {
            // A bootstrap that refuses (not configured with us yet): back off.
            self.failed_at(peer, now);
            return;
        };
        self.backoff.remove(&peer);
        let via = peer.to_base58();
        for item in page.items {
            let _ = store.put(item.blob, &via, &item.network, false, now_ms);
        }
        self.cursors.insert(peer, page.cursor);
        if page.cursor.more {
            self.open.insert(peer, rr.send_request(&peer, SwarmRequest::Sync { after: Some(page.cursor) }));
        } else {
            self.passes += 1;
            debug!(%peer, blobs = store.len(), "swarm sync: pass complete");
        }
    }

    fn failed(&mut self, peer: libp2p::PeerId, request_id: request_response::OutboundRequestId, error: &request_response::OutboundFailure, now: std::time::Instant) {
        if self.open.get(&peer) == Some(&request_id) {
            self.open.remove(&peer);
            debug!(%peer, %error, "swarm sync: request failed");
            self.failed_at(peer, now);
        }
    }

    fn failed_at(&mut self, peer: libp2p::PeerId, now: std::time::Instant) {
        let n = self.backoff.get(&peer).map_or(0, |(_, n)| *n).saturating_add(1);
        let wait = Duration::from_secs(30).saturating_mul(1u32 << (n - 1).min(4)).min(Duration::from_secs(600));
        self.backoff.insert(peer, (now + wait, n));
    }
}

struct RegistryAnswers {
    /// The catalogue last built for a catalogue query, when, and its tag (kept with it: a page used
    /// to hash the whole list again).
    cache: Option<CatalogueCache>,
    rate: CatalogueRate,
    /// Catalogue queries are answered `retry_after_s` until then ([`CATALOGUE_WARM_UP`]).
    warm_until: std::time::Instant,
    /// Catalogue pages sent; queries refused for their rate; told to come back after the warm-up.
    queries: u64,
    refused: u64,
    warming: u64,
    /// Sync pages sent to peer bootstraps.
    sync_pages: u64,
    /// Model lookups per peer, and those refused for it.
    lookup_rate: CatalogueRate,
    lookups: u64,
    lookups_refused: u64,
}

impl RegistryAnswers {
    fn new(started: std::time::Instant, warm_up: Duration) -> Self {
        Self {
            cache: None,
            rate: CatalogueRate::default(),
            warm_until: started + warm_up,
            queries: 0,
            refused: 0,
            warming: 0,
            sync_pages: 0,
            lookup_rate: CatalogueRate::new(LOOKUP_BURST, LOOKUP_EVERY),
            lookups: 0,
            lookups_refused: 0,
        }
    }

    /// The reply to `peer`'s `request`. A model lookup: the providers held for it, from the start.
    /// A catalogue query: within the warm-up, or over the peer's rate, no `catalogue` and
    /// `retry_after_s` (a 0.3.25 consumer reads that as a bootstrap without the catalogue);
    /// otherwise a page (phase 2b), the catalogue built at most every [`CATALOGUE_REUSE`].
    ///
    /// A sync query (1 Dec) is answered only to `from_peer_bootstrap` (a `--peer` bootstrap): a page
    /// of the providers connected to us directly, after the same warm-up as the catalogue (a
    /// restarted registry is partial, and the asker drops the copies a complete pass doesn't hold).
    /// Anyone else gets a reply with no `sync`, as from a bootstrap that doesn't know the query.
    #[allow(clippy::too_many_arguments)]
    fn answer(
        &mut self,
        registry: &openhydra_network::registry::ProviderRegistry,
        peer: libp2p::PeerId,
        from_peer_bootstrap: bool,
        request: &openhydra_network::registry_proto::RegistryQuery,
        now: std::time::Instant,
        now_ms: u64,
    ) -> RegistryReply {
        if let Some(q) = &request.sync {
            if !from_peer_bootstrap {
                debug!(%peer, "C7 registry: sync query from a peer that isn't a configured bootstrap");
                return RegistryReply::default();
            }
            if now < self.warm_until {
                let wait = retry_secs(self.warm_until.saturating_duration_since(now));
                return RegistryReply { retry_after_s: Some(wait), ..Default::default() };
            }
            self.sync_pages += 1;
            let page = registry.sync_page(q.after.as_ref(), now_ms);
            debug!(%peer, n = page.items.len(), more = page.next.is_some(), "C7 registry: answering a sync query");
            return RegistryReply { sync: Some(page), ..Default::default() };
        }
        // A peer bootstrap's "provider gone" check: the provider's direct entries here, no copies.
        if let Some(provider) = &request.direct_of {
            if !from_peer_bootstrap {
                return RegistryReply::default();
            }
            return RegistryReply { records: registry.direct_records_of(provider, now_ms), ..Default::default() };
        }
        let Some(q) = &request.catalogue else {
            if !from_peer_bootstrap {
                if let Err(wait) = self.lookup_rate.take(peer, now) {
                    self.lookups_refused += 1;
                    debug!(%peer, "C7 registry: model lookup over its rate");
                    return RegistryReply { retry_after_s: Some(retry_secs(wait)), ..Default::default() };
                }
            }
            self.lookups += 1;
            let records = registry.providers_for(&request.model_id, now_ms);
            debug!(%peer, model = %request.model_id, n = records.len(), "C7 registry: answering query");
            return RegistryReply { records, catalogue: None, retry_after_s: None, sync: None, server_time_ms: None, ..Default::default() };
        };
        // The warm-up first: it costs the peer no token.
        if now < self.warm_until {
            self.warming += 1;
            let wait = retry_secs(self.warm_until.saturating_duration_since(now));
            debug!(%peer, wait, "C7 registry: catalogue query during the warm-up");
            return RegistryReply { records: Vec::new(), catalogue: None, retry_after_s: Some(wait), sync: None, server_time_ms: None, ..Default::default() };
        }
        if let Err(wait) = self.rate.take(peer, now) {
            self.refused += 1;
            debug!(%peer, "C7 registry: catalogue query over its rate");
            return RegistryReply { records: Vec::new(), catalogue: None, retry_after_s: Some(retry_secs(wait)), sync: None, server_time_ms: None, ..Default::default() };
        }
        let cache = CatalogueCache::current(&mut self.cache, now, || registry.catalogue(now_ms));
        self.queries += 1;
        let page = openhydra_network::registry_proto::catalogue_page_tagged(&cache.entries, &cache.tag, q);
        debug!(%peer, n = page.entries.len(), unchanged = page.unchanged, "C7 registry: answering a catalogue query");
        RegistryReply { records: Vec::new(), catalogue: Some(page), retry_after_s: None, sync: None, server_time_ms: None, ..Default::default() }
    }
}

/// 1 Dec 2026: this bootstrap's copies of the other bootstraps' registries. A bootstrap's registry
/// holds only the providers connected to it directly (an advert handed on by anyone else could come
/// from an identity made up for it), so with providers each on one bootstrap (Phase 3) a consumer
/// would see only the models of its own bootstrap's providers. Every [`REGISTRY_SYNC_EVERY`] each
/// configured peer bootstrap is asked for its registry, a page at a time; each record is verified as
/// a direct advert is, and held as a copy (`ProviderRegistry::insert_synced`) that expires with
/// the original and isn't passed on. A complete pass drops the copies from that peer it no longer
/// lists.
#[derive(Default)]
struct RegistrySync {
    /// The pass under way from each peer: its request and when it started (unix ms).
    passes_open: HashMap<libp2p::PeerId, (request_response::OutboundRequestId, u64)>,
    /// Complete passes; passes cut short (a failed request, a refusal, a peer without the query).
    passes: u64,
    failures: u64,
}

impl RegistrySync {
    /// Ask `peer` for the first page of a pass, unless one from it is under way.
    fn start(&mut self, rr: &mut request_response::Behaviour<RegistryCodec>, peer: libp2p::PeerId, now_ms: u64) {
        if self.passes_open.contains_key(&peer) {
            return;
        }
        let id = rr.send_request(&peer, Self::query(None));
        self.passes_open.insert(peer, (id, now_ms));
    }

    fn query(after: Option<openhydra_network::registry_proto::SyncCursor>) -> openhydra_network::registry_proto::RegistryQuery {
        openhydra_network::registry_proto::RegistryQuery {
            sync: Some(openhydra_network::registry_proto::SyncQuery { after }),
            ..Default::default()
        }
    }

    /// A reply to one of our sync requests: hold its records, then ask for the next page, or end
    /// the pass (dropping what it didn't hold when it is complete).
    fn page_arrived(
        &mut self,
        rr: &mut request_response::Behaviour<RegistryCodec>,
        registry: &mut openhydra_network::registry::ProviderRegistry,
        peer: libp2p::PeerId,
        request_id: request_response::OutboundRequestId,
        reply: RegistryReply,
        now_ms: u64,
    ) {
        let Some(&(open, pass_ms)) = self.passes_open.get(&peer) else { return };
        if open != request_id {
            return;
        }
        let Some(page) = reply.sync else {
            // Warming up after a start, or a bootstrap that doesn't know the query: next tick.
            self.passes_open.remove(&peer);
            self.failures += 1;
            debug!(%peer, retry_after_s = ?reply.retry_after_s, "C7 registry sync: no page; trying again next time");
            return;
        };
        let via = peer.to_base58();
        let (mut held, mut refused) = (0usize, 0usize);
        for item in page.items {
            let author = item.record.libp2p_peer_id.clone();
            let ok = openhydra_network::dht::pex_record_is_authentic(&item.record, &author).is_ok()
                && openhydra_network::dht::check_record_content(&item.record).is_ok()
                && registry.insert_synced(item.record, &item.origin, &via, now_ms.saturating_sub(item.age_ms), pass_ms);
            if ok {
                held += 1;
            } else {
                refused += 1;
            }
        }
        if refused > 0 {
            debug!(%peer, refused, "C7 registry sync: records refused (unauthentic, invalid, or no room)");
        }
        match page.next {
            Some(after) => {
                let id = rr.send_request(&peer, Self::query(Some(after)));
                self.passes_open.insert(peer, (id, pass_ms));
            }
            None => {
                self.passes_open.remove(&peer);
                self.passes += 1;
                let dropped = registry.drop_unsynced(&via, pass_ms);
                debug!(%peer, held, dropped, copies = registry.synced_len(), "C7 registry sync: pass complete");
            }
        }
    }

    /// A sync request failed (the peer is down, or too slow): the pass ends, its copies stay until
    /// they expire or a later pass completes.
    fn failed(&mut self, peer: libp2p::PeerId, request_id: request_response::OutboundRequestId, error: &request_response::OutboundFailure) {
        if self.passes_open.get(&peer).is_some_and(|(open, _)| *open == request_id) {
            self.passes_open.remove(&peer);
            self.failures += 1;
            debug!(%peer, %error, "C7 registry sync: request failed");
        }
    }
}

/// Report provider `p` gone: the `PROVIDER_GONE` notice consumers drop it on.
///
/// Not when it is connected to us again (review 1 Dec: a provider whose network changed came back
/// within the check's seconds, and was reported gone anyway). Returns whether it was published.
fn publish_gone(swarm: &mut Swarm<BootstrapBehaviour>, p: libp2p::PeerId, last_record_ms: u64) -> bool {
    if swarm.is_connected(&p) {
        debug!(%p, "provider gone: connected again; not reported");
        return false;
    }
    let notice = serde_json::json!({
        "type": openhydra_network::event_loop::PROVIDER_GONE_TYPE,
        "libp2p_peer_id": p.to_base58(),
        "last_record_ms": last_record_ms,
        "timestamp": now_ms() / 1000,
    });
    let topic = gossipsub::IdentTopic::new(openhydra_network::swarm::GOSSIPSUB_TOPIC);
    match swarm.behaviour_mut().gossipsub.publish(topic, notice.to_string().into_bytes()) {
        Ok(_) => {
            info!(%p, "provider gone: removed from the registry and reported");
            true
        }
        Err(e) => {
            debug!(%p, %e, "provider gone: removed from the registry; report not sent");
            false
        }
    }
}

/// Phase 3: over the soft limit, new incoming connections on probation until they reserve on our
/// relay or open a circuit through it ([`SOFT_MAX_INCOMING`], [`SHED_GRACE`]).
struct Shedder {
    soft: usize,
    grace: Duration,
    on_probation: HashMap<libp2p::swarm::ConnectionId, (libp2p::PeerId, std::time::Instant)>,
    /// Each node's open incoming connections: put back on probation together when what kept it off
    /// ends (review 2 Dec: one reservation or circuit, once, kept a node off for good).
    inbound: HashMap<libp2p::PeerId, Vec<libp2p::swarm::ConnectionId>>,
    /// Nodes that announced to us directly (providers): kept for as long as they are connected.
    announced: HashSet<libp2p::PeerId>,
    /// Whether the handshake cap is lowered now.
    capped: bool,
    /// Connections closed for not reserving or opening a circuit in time.
    shed: u64,
}

impl Shedder {
    fn new(soft: usize, grace: Duration) -> Self {
        Self { soft, grace, on_probation: HashMap::new(), inbound: HashMap::new(), announced: HashSet::new(), capped: false, shed: 0 }
    }

    /// An incoming connection came up, `inbound` held now (it included). Returns whether it is on
    /// probation: over the soft limit, and not a configured bootstrap (`exempt`).
    fn established(&mut self, id: libp2p::swarm::ConnectionId, peer: libp2p::PeerId, inbound: usize, exempt: bool, now: std::time::Instant) -> bool {
        if !exempt {
            self.inbound.entry(peer).or_default().push(id);
        }
        if exempt || inbound <= self.soft {
            return false;
        }
        self.on_probation.insert(id, (peer, now));
        true
    }

    /// `peer` reserved or opened a circuit: its connections stay, while that lasts ([`Self::unused`]).
    fn vouched(&mut self, peer: &libp2p::PeerId) {
        self.on_probation.retain(|_, (p, _)| p != peer);
    }

    /// `peer` announced to us directly: a provider, kept for as long as it is connected.
    fn announced(&mut self, peer: &libp2p::PeerId) {
        self.vouched(peer);
        if self.inbound.contains_key(peer) {
            self.announced.insert(*peer);
        }
    }

    /// `peer`'s last reservation ended, or its last circuit closed, with `inbound` held now: over the
    /// soft limit, its connections are on probation again, with a fresh grace (a provider that
    /// announced isn't). Returns how many.
    fn unused(&mut self, peer: &libp2p::PeerId, inbound: usize, now: std::time::Instant) -> usize {
        if inbound <= self.soft || self.announced.contains(peer) {
            return 0;
        }
        let ids = self.inbound.get(peer).cloned().unwrap_or_default();
        for id in &ids {
            self.on_probation.entry(*id).or_insert((*peer, now));
        }
        ids.len()
    }

    fn closed(&mut self, id: libp2p::swarm::ConnectionId, peer: &libp2p::PeerId) {
        self.on_probation.remove(&id);
        if let Some(ids) = self.inbound.get_mut(peer) {
            ids.retain(|c| *c != id);
            if ids.is_empty() {
                self.inbound.remove(peer);
                self.announced.remove(peer);
            }
        }
    }

    /// The connections whose grace is over, to close now.
    fn due(&mut self, now: std::time::Instant) -> Vec<libp2p::swarm::ConnectionId> {
        let grace = self.grace;
        let mut due: Vec<libp2p::swarm::ConnectionId> = self
            .on_probation
            .iter()
            .filter(|(_, (_, at))| now.saturating_duration_since(*at) >= grace)
            .map(|(id, _)| *id)
            .collect();
        due.sort();
        for id in &due {
            self.on_probation.remove(id);
        }
        self.shed += due.len() as u64;
        due
    }

    /// The handshake cap to set when it should change with `inbound` held: lowered over the soft
    /// limit, back to normal once under 90 % of it (review 1 Dec: with no margin it flipped back and
    /// forth at the limit).
    fn pending_cap(&mut self, inbound: usize) -> Option<u32> {
        let over = if self.capped { inbound >= self.soft * 9 / 10 } else { inbound > self.soft };
        if over == self.capped {
            return None;
        }
        self.capped = over;
        Some(if over {
            openhydra_network::behaviour::BOOTSTRAP_SHED_PENDING_INCOMING
        } else {
            openhydra_network::behaviour::BOOTSTRAP_MAX_PENDING_INCOMING
        })
    }
}

/// Phase 3: the links to the configured peer bootstraps: each one not connected is dialled again
/// (backing off while it stays down), and one that never asks for our registry, though connected,
/// is reported: it probably doesn't list us as `--peer`, and gossip would then go one way only.
#[derive(Default)]
struct PeerLinks {
    redial: HashMap<libp2p::PeerId, (std::time::Instant, Duration)>,
    connected_since: HashMap<libp2p::PeerId, std::time::Instant>,
    last_sync_from: HashMap<libp2p::PeerId, std::time::Instant>,
}

/// A link to a peer bootstrap that held this long resets its redial back-off when it ends; one that
/// ended sooner (accepted, then closed: the peer at its limit) keeps doubling it (review 1 Dec: it
/// was redialled every 5 s for good).
const PEER_LINK_HELD: Duration = Duration::from_secs(60);

impl PeerLinks {
    fn connected(&mut self, p: libp2p::PeerId, now: std::time::Instant) {
        self.connected_since.entry(p).or_insert(now);
    }

    fn closed(&mut self, p: libp2p::PeerId, now: std::time::Instant) {
        if let Some(since) = self.connected_since.remove(&p) {
            if now.saturating_duration_since(since) >= PEER_LINK_HELD {
                self.redial.remove(&p);
            }
        }
    }

    fn sync_from(&mut self, p: libp2p::PeerId, now: std::time::Instant) {
        self.last_sync_from.insert(p, now);
    }

    /// The configured peers to dial now: not connected, and their back-off over (the first at once;
    /// then [`PEER_REDIAL_MIN`], doubling to [`PEER_REDIAL_MAX`]).
    fn due_dials(&mut self, peers: &HashSet<libp2p::PeerId>, connected: impl Fn(&libp2p::PeerId) -> bool, now: std::time::Instant) -> Vec<libp2p::PeerId> {
        let mut out = Vec::new();
        for p in peers {
            if connected(p) {
                continue;
            }
            match self.redial.get(p).copied() {
                Some((at, _)) if now < at => {}
                prev => {
                    let wait = prev.map_or(PEER_REDIAL_MIN, |(_, w)| (w * 2).min(PEER_REDIAL_MAX));
                    self.redial.insert(*p, (now + wait, wait));
                    out.push(*p);
                }
            }
        }
        out.sort();
        out
    }

    /// The configured peers connected for three sync periods that haven't asked for our registry in
    /// that time.
    fn not_listing_us(&self, peers: &HashSet<libp2p::PeerId>, now: std::time::Instant, sync_every: Duration) -> Vec<libp2p::PeerId> {
        let window = sync_every * 3;
        let mut out: Vec<libp2p::PeerId> = peers
            .iter()
            .filter(|p| self.connected_since.get(p).is_some_and(|t| now.saturating_duration_since(*t) >= window))
            .filter(|p| self.last_sync_from.get(p).is_none_or(|t| now.saturating_duration_since(*t) >= window))
            .copied()
            .collect();
        out.sort();
        out
    }
}

/// Phase 3: what the peer bootstraps said about a provider that left us.
#[derive(Debug, PartialEq, Eq)]
enum GoneVerdict {
    /// A peer bootstrap lists it: it moved, it isn't gone.
    Elsewhere(libp2p::PeerId),
    /// None does (or the last answer failed): report it gone, with its newest record time.
    Gone(libp2p::PeerId, u64),
    /// Answers still to come.
    Waiting,
}

/// Phase 3: providers that left this bootstrap, while the peer bootstraps are asked whether they
/// list them ([`GONE_CHECK_WAIT`] at most).
struct GoneChecks<I = request_response::OutboundRequestId> {
    checks: HashMap<libp2p::PeerId, (u64, std::time::Instant, HashSet<I>)>,
    by_request: HashMap<I, libp2p::PeerId>,
}

impl<I> Default for GoneChecks<I> {
    fn default() -> Self {
        Self { checks: HashMap::new(), by_request: HashMap::new() }
    }
}

impl<I: Copy + Eq + std::hash::Hash> GoneChecks<I> {
    fn start(&mut self, p: libp2p::PeerId, last_record_ms: u64, ids: Vec<I>, deadline: std::time::Instant) {
        if let Some(old) = self.checks.remove(&p) {
            for id in old.2 {
                self.by_request.remove(&id);
            }
        }
        for id in &ids {
            self.by_request.insert(*id, p);
        }
        self.checks.insert(p, (last_record_ms, deadline, ids.into_iter().collect()));
    }

    fn end(&mut self, p: &libp2p::PeerId) -> Option<u64> {
        let (last, _, ids) = self.checks.remove(p)?;
        for id in ids {
            self.by_request.remove(&id);
        }
        Some(last)
    }

    /// A peer bootstrap's answer to request `id`. `None`: not one of ours.
    fn answered(&mut self, id: I, reply: &RegistryReply) -> Option<GoneVerdict> {
        let p = self.by_request.remove(&id)?;
        if reply.records.iter().any(|r| r.libp2p_peer_id == p.to_base58()) {
            self.end(&p);
            return Some(GoneVerdict::Elsewhere(p));
        }
        self.one_less(p, id)
    }

    /// Request `id` failed: counted as "not listed there".
    fn failed(&mut self, id: I) -> Option<GoneVerdict> {
        let p = self.by_request.remove(&id)?;
        self.one_less(p, id)
    }

    fn one_less(&mut self, p: libp2p::PeerId, id: I) -> Option<GoneVerdict> {
        let (_, _, ids) = self.checks.get_mut(&p)?;
        ids.remove(&id);
        if ids.is_empty() {
            let last = self.end(&p)?;
            return Some(GoneVerdict::Gone(p, last));
        }
        Some(GoneVerdict::Waiting)
    }

    /// The checks past their deadline, to report gone now.
    fn expired(&mut self, now: std::time::Instant) -> Vec<(libp2p::PeerId, u64)> {
        let due: Vec<libp2p::PeerId> = self.checks.iter().filter(|(_, (_, at, _))| now >= *at).map(|(p, _)| *p).collect();
        due.into_iter().filter_map(|p| self.end(&p).map(|last| (p, last))).collect()
    }
}

// Minimal CLI flag parsing (no clap dependency to keep binary small).

fn parse_flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

/// Every value of a repeatable multiaddr flag (`None` when it isn't given). A value that doesn't
/// parse is an error, not skipped: a typo in `--external` used to start the bootstrap without the
/// address its relay needs, silently (review 2026-10-14, L12).
fn parse_flag_multi(args: &[String], name: &str) -> Result<Option<Vec<Multiaddr>>, String> {
    let mut result = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            let val = args.get(i + 1).ok_or_else(|| format!("{name} needs a value"))?;
            result.push(val.parse().map_err(|e| format!("{name} {val}: not a multiaddr ({e})"))?);
            i += 2;
        } else {
            i += 1;
        }
    }
    Ok((!result.is_empty()).then_some(result))
}

/// Whether a failed dial says the peer can't be reached at what we know of it: no address answered,
/// or none is known. Not `WrongPeerId`: someone else answering at an address another peer reported
/// for it says nothing about the peer itself, and would let a liar evict an honest peer.
fn dial_failure_means_unreachable(error: &libp2p::swarm::DialError) -> bool {
    // Nothing answered at any address (review 2026-10-29: any transport error counted, so a peer
    // that closed the connection mid-handshake because it was full counted as dead).
    openhydra_network::transport::dial_means_unreachable(error)
}

/// Failed dials (with no connection in between) before a peer leaves the routing table, and the time
/// they must span from the first: one blip, or a restart caught by a burst of dials (the hourly
/// record re-replication), shouldn't drop a good peer.
const DIAL_FAILURES_BEFORE_DROP: u32 = 3;
const DIAL_FAILURE_SPAN: std::time::Duration = std::time::Duration::from_secs(600);
/// Bound on the failure-count map (only routing-table members are counted, so it stays small).
const DIAL_FAILURES_TRACKED: usize = 10_000;

/// A dial-back to a peer that connected to us but isn't in the routing table (review 2026-10-29: in
/// 24 h on the netcup bootstrap, 36 peers connected, 29 were "unroutable" and the table gained none).
/// Kademlia only lists a peer it dialled, so a public node that only ever dials out was never listed,
/// never handed out, and never held records. We dial it back once, at the listen addresses its
/// identify gives on the IP its connection really comes from (no third-party address can be put in
/// that way); if it answers, Kademlia lists it the normal way (through the routing-table filter).
#[derive(Debug, Default)]
struct DialBack {
    /// The IP each peer's direct inbound connection comes from.
    inbound_ip: HashMap<libp2p::PeerId, std::net::IpAddr>,
    /// The addresses to dial each peer back at.
    addrs: HashMap<libp2p::PeerId, Vec<Multiaddr>>,
    /// Peers Kademlia reported unroutable and we haven't dialled back yet.
    unroutable: std::collections::HashSet<libp2p::PeerId>,
    /// When each peer was last dialled back.
    last_try: HashMap<libp2p::PeerId, std::time::Instant>,
    /// Dial-backs still in flight.
    in_flight: std::collections::HashSet<libp2p::swarm::ConnectionId>,
    /// Dial-backs per IP in the current hour: one machine can present any number of peer ids, so
    /// it gets [`DIAL_BACKS_PER_IP`] of them listed an hour, not one per id (review 2026-10-29).
    per_ip: HashMap<std::net::IpAddr, (u32, std::time::Instant)>,
}

/// Dial-backs per IP per [`DIAL_BACK_EVERY`], at most.
const DIAL_BACKS_PER_IP: u32 = 2;

/// One dial-back per peer per this long, at most.
const DIAL_BACK_EVERY: std::time::Duration = std::time::Duration::from_secs(3600);
/// Dial-backs in flight, at most.
const DIAL_BACKS_IN_FLIGHT: usize = 16;
/// Listen addresses dialled back per peer, at most.
const DIAL_BACK_ADDRS: usize = 4;
/// Peers tracked, at most (past it the tables start over).
const DIAL_BACK_TRACKED: usize = 10_000;

impl DialBack {
    fn bound(&mut self) {
        if self.inbound_ip.len() >= DIAL_BACK_TRACKED {
            self.inbound_ip.clear();
            self.addrs.clear();
            self.unroutable.clear();
        }
        if self.last_try.len() >= DIAL_BACK_TRACKED {
            self.last_try.clear();
        }
        if self.per_ip.len() >= DIAL_BACK_TRACKED {
            self.per_ip.clear();
        }
    }

    /// A direct inbound connection from `peer` at `remote` (relayed ones say nothing about it).
    fn inbound(&mut self, peer: libp2p::PeerId, remote: &Multiaddr) {
        if remote.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::P2pCircuit)) {
            return;
        }
        if let Some(ip) = remote.iter().find_map(|p| match p {
            libp2p::multiaddr::Protocol::Ip4(ip) => Some(std::net::IpAddr::V4(ip)),
            libp2p::multiaddr::Protocol::Ip6(ip) => Some(std::net::IpAddr::V6(ip)),
            _ => None,
        }) {
            self.bound();
            self.inbound_ip.insert(peer, ip);
        }
    }

    /// `peer`'s identify: keep its listen addresses on its connection's IP that `allowed` passes.
    fn identified(&mut self, peer: libp2p::PeerId, listen: &[Multiaddr], allowed: impl Fn(&Multiaddr) -> bool) {
        let Some(ip) = self.inbound_ip.get(&peer) else { return };
        let ip_part = match ip {
            std::net::IpAddr::V4(v4) => libp2p::multiaddr::Protocol::Ip4(*v4),
            std::net::IpAddr::V6(v6) => libp2p::multiaddr::Protocol::Ip6(*v6),
        };
        let addrs: Vec<Multiaddr> = listen
            .iter()
            .filter(|a| a.iter().next() == Some(ip_part.clone()))
            .filter(|a| !a.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::P2pCircuit)))
            .filter(|a| allowed(a))
            .take(DIAL_BACK_ADDRS)
            .cloned()
            .collect();
        if !addrs.is_empty() {
            self.addrs.insert(peer, addrs);
        }
    }

    /// Kademlia reported `peer` unroutable.
    fn unroutable(&mut self, peer: libp2p::PeerId) {
        self.bound();
        self.unroutable.insert(peer);
    }

    /// If `peer` is due a dial-back now, the addresses to dial (and it's counted as tried).
    fn due(&mut self, peer: &libp2p::PeerId, now: std::time::Instant) -> Option<Vec<Multiaddr>> {
        if !self.unroutable.contains(peer) || self.in_flight.len() >= DIAL_BACKS_IN_FLIGHT {
            return None;
        }
        if self.last_try.get(peer).is_some_and(|t| now.duration_since(*t) < DIAL_BACK_EVERY) {
            return None;
        }
        let addrs = self.addrs.get(peer)?.clone();
        let ip = *self.inbound_ip.get(peer)?;
        let (n, since) = self.per_ip.entry(ip).or_insert((0, now));
        if now.duration_since(*since) >= DIAL_BACK_EVERY {
            (*n, *since) = (0, now);
        }
        if *n >= DIAL_BACKS_PER_IP {
            return None;
        }
        *n += 1;
        self.unroutable.remove(peer);
        self.last_try.insert(*peer, now);
        Some(addrs)
    }

    fn dialled(&mut self, id: libp2p::swarm::ConnectionId) {
        self.in_flight.insert(id);
    }

    fn finished(&mut self, id: &libp2p::swarm::ConnectionId) -> bool {
        self.in_flight.remove(id)
    }
}

/// Dial `peer` back if it's due ([`DialBack`]). `Always`: it's connected already, inbound. From a
/// new port, not our listening socket: a QUIC dial from :4001 is the exact reverse of the flow the peer
/// opened to us, so its own firewall lets it in, and "reachable" would then mean reachable by us alone
/// (review 2026-10-29). From a fresh port it reaches the peer only if anyone could.
fn maybe_dial_back(swarm: &mut Swarm<BootstrapBehaviour>, dial_back: &mut DialBack, peer: libp2p::PeerId) {
    let Some(addrs) = dial_back.due(&peer, std::time::Instant::now()) else { return };
    let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(peer)
        .condition(libp2p::swarm::dial_opts::PeerCondition::Always)
        .addresses(addrs)
        .allocate_new_port()
        .build();
    let id = opts.connection_id();
    match swarm.dial(opts) {
        Ok(()) => {
            dial_back.dialled(id);
            info!(%peer, "dialling back a peer that isn't in the routing table");
        }
        Err(e) => debug!(%peer, %e, "dial-back not started"),
    }
}

/// Failures older than this are forgotten (review 2026-10-29: the count only reset on a connection,
/// so three blips weeks apart dropped a healthy peer).
const DIAL_FAILURE_WINDOW: std::time::Duration = std::time::Duration::from_secs(3600);

/// `--openhydra-public`: this bootstrap is one of OpenHydra's own though this release doesn't have
/// its peer id built in (one added through the signed bootstrap list, 7 Dec 2026).
static OPENHYDRA_PUBLIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether this bootstrap is one of OpenHydra's own (its peer id is a production relay's, or it was
/// started with `--openhydra-public`): only then is it on the public network, whatever addresses it
/// listens on.
fn public_bootstrap(peer_id: &libp2p::PeerId) -> bool {
    OPENHYDRA_PUBLIC.load(std::sync::atomic::Ordering::SeqCst) || openhydra_network::relay::bootstrap_relay_peer_ids().contains(peer_id)
}

/// Count a failed dial at `now`; true when it's the one that should drop the peer (its count then
/// resets): at least DIAL_FAILURES_BEFORE_DROP failures within DIAL_FAILURE_WINDOW, spanning
/// DIAL_FAILURE_SPAN.
fn count_dial_failure(
    failures: &mut HashMap<libp2p::PeerId, (u32, std::time::Instant)>,
    peer: libp2p::PeerId,
    now: std::time::Instant,
) -> bool {
    if failures.len() >= DIAL_FAILURES_TRACKED && !failures.contains_key(&peer) {
        failures.clear();
    }
    let (n, first) = failures.entry(peer).or_insert((0, now));
    if now.duration_since(*first) > DIAL_FAILURE_WINDOW {
        (*n, *first) = (0, now);
    }
    *n += 1;
    if *n >= DIAL_FAILURES_BEFORE_DROP && now.duration_since(*first) >= DIAL_FAILURE_SPAN {
        failures.remove(&peer);
        true
    } else {
        false
    }
}

/// The relay's live reservations and circuits, for `relay_metrics`.
///
/// libp2p-relay 0.18 keeps the true counts private and its events don't carry what's needed to
/// mirror them: a reservation freed by its connection closing emits no event (only one that runs
/// out unrenewed does), and a circuit whose destination's connection closes first is reported
/// closed twice (`ConnectionAborted` from the close, then again from the source's handler).
/// Counting events alone, netcup's `active_reservations` passed 1,000 within three days with 4–8
/// peers connected, and 22 of its 165 circuit closes in that time were such repeats, each taking
/// one off whatever other circuits were open.
///
/// The events don't say which connection a reservation is on, so the count per peer is held to
/// what's possible: no more reservations than direct connections open (a reservation lives on one;
/// relayed connections can't hold one). That covers a reservation freed with its connection, the
/// usual case. A peer whose reserved connection closes while another direct one stays open is
/// counted one too many until that one closes too or it reserves again (which a client does).
/// Circuits are counted per source → destination pair, so a duplicate close can only undercount
/// that pair, and a pair's circuits end when either end's last direct connection does.
#[derive(Default)]
struct RelayLedger {
    /// Direct (not relayed) connections open, per peer.
    direct: HashMap<libp2p::PeerId, usize>,
    /// Reservations held, per peer.
    reservations: HashMap<libp2p::PeerId, usize>,
    /// Circuits open, per (source, destination).
    circuits: HashMap<(libp2p::PeerId, libp2p::PeerId), usize>,
    /// What each IPv6 /48 holds, for [`SiteCircuitsLimiter`] (kept by [`Self::sync`]).
    sites: Arc<Mutex<SiteCircuits>>,
}

impl RelayLedger {
    fn connection_established(&mut self, peer: libp2p::PeerId, relayed: bool) {
        if !relayed {
            *self.direct.entry(peer).or_default() += 1;
        }
    }

    fn connection_closed(&mut self, peer: libp2p::PeerId, relayed: bool) {
        if relayed {
            return;
        }
        let open = match self.direct.get_mut(&peer) {
            Some(n) => {
                *n = n.saturating_sub(1);
                *n
            }
            None => 0,
        };
        if open == 0 {
            self.direct.remove(&peer);
            self.circuits.retain(|(src, dst), _| *src != peer && *dst != peer);
        }
        self.hold_to_connections(peer);
    }

    fn reservation_accepted(&mut self, peer: libp2p::PeerId, renewed: bool) {
        let held = self.reservations.entry(peer).or_default();
        if !renewed || *held == 0 {
            *held += 1;
        }
        // An acceptance reported after its connection closed is already gone.
        self.hold_to_connections(peer);
    }

    /// The accept couldn't be sent. libp2p-relay took the slot when it decided to accept and
    /// keeps it until the connection closes (no timeout comes for it: the handler never started
    /// one), so it counts as held — once: a failed renewal of a held one takes nothing more.
    fn reservation_accept_failed(&mut self, peer: libp2p::PeerId) {
        let held = self.reservations.entry(peer).or_default();
        if *held == 0 {
            *held = 1;
        }
        self.hold_to_connections(peer);
    }

    fn reservation_timed_out(&mut self, peer: libp2p::PeerId) {
        if let Some(held) = self.reservations.get_mut(&peer) {
            *held = held.saturating_sub(1);
            if *held == 0 {
                self.reservations.remove(&peer);
            }
        }
    }

    fn circuit_accepted(&mut self, src: libp2p::PeerId, dst: libp2p::PeerId) {
        *self.circuits.entry((src, dst)).or_default() += 1;
    }

    /// Whether `peer` holds a reservation or a circuit it opened (what keeps it off probation).
    fn in_use(&self, peer: &libp2p::PeerId) -> bool {
        self.reservations.contains_key(peer) || self.circuits.keys().any(|(src, _)| src == peer)
    }

    fn circuit_closed(&mut self, src: libp2p::PeerId, dst: libp2p::PeerId) {
        if let Some(n) = self.circuits.get_mut(&(src, dst)) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                self.circuits.remove(&(src, dst));
            }
        }
    }

    fn hold_to_connections(&mut self, peer: libp2p::PeerId) {
        let open = self.direct.get(&peer).copied().unwrap_or(0);
        if let Some(held) = self.reservations.get_mut(&peer) {
            *held = (*held).min(open);
            if *held == 0 {
                self.reservations.remove(&peer);
            }
        }
    }

    /// Recount what each network holds (see `relay::NetHoldings`) after any change here.
    fn sync(&self, holdings: &std::sync::Mutex<openhydra_network::relay::NetHoldings>) {
        let mut by_src: HashMap<libp2p::PeerId, usize> = HashMap::new();
        for ((src, _), n) in &self.circuits {
            *by_src.entry(*src).or_default() += n;
        }
        if let Ok(mut sites) = self.sites.lock() {
            sites.recompute(by_src.iter().map(|(p, n)| (*p, *n)));
        }
        if let Ok(mut h) = holdings.lock() {
            h.recompute(self.reservations.iter().map(|(p, n)| (*p, *n)), by_src.into_iter());
        }
    }

    fn reservations(&self) -> usize {
        self.reservations.values().sum()
    }

    fn circuits(&self) -> usize {
        self.circuits.values().sum()
    }

    /// Whether `peer` is either end of a circuit through us now.
    fn in_circuit(&self, peer: &libp2p::PeerId) -> bool {
        self.circuits.keys().any(|(src, dst)| src == peer || dst == peer)
    }
}

/// Circuits open through us per IPv6 /48 (one site), as source: the relay's own holdings
/// (`relay::NetHoldings`) count a /64 only, so a site's many /64s together could hold every circuit
/// (adversarial review 29 Nov; [`MAX_CIRCUITS_PER_SITE`]). Kept from [`RelayLedger`] like those.
#[derive(Debug, Default)]
struct SiteCircuits {
    /// The /48 each peer last asked for a circuit from (bounded: [`MAX_SITE_PEERS`]).
    peer_site: HashMap<libp2p::PeerId, u128>,
    /// Circuits open per /48.
    held: HashMap<u128, usize>,
    /// Peers with a circuit open now (kept when `peer_site` is trimmed).
    holders: HashSet<libp2p::PeerId>,
}

/// Peers whose circuit-request /48 is remembered at most (past it, those holding none go).
const MAX_SITE_PEERS: usize = 16_384;

impl SiteCircuits {
    /// The /48 of an IPv6 address in `addr` (not an IPv4-mapped one): `None` for IPv4.
    fn site_of(addr: &Multiaddr) -> Option<u128> {
        addr.iter().find_map(|p| match p {
            libp2p::multiaddr::Protocol::Ip6(ip) if ip.to_ipv4_mapped().is_none() => Some(u128::from(ip) & (u128::MAX << 80)),
            _ => None,
        })
    }

    fn note_request(&mut self, peer: libp2p::PeerId, site: u128) {
        if self.peer_site.len() >= MAX_SITE_PEERS && !self.peer_site.contains_key(&peer) {
            let holders = &self.holders;
            self.peer_site.retain(|p, _| holders.contains(p));
            if self.peer_site.len() >= MAX_SITE_PEERS {
                return; // full of holders: counted from its next request
            }
        }
        self.peer_site.insert(peer, site);
    }

    fn recompute(&mut self, circuits_by_source: impl Iterator<Item = (libp2p::PeerId, usize)>) {
        self.held.clear();
        self.holders.clear();
        for (peer, n) in circuits_by_source {
            if n == 0 {
                continue;
            }
            self.holders.insert(peer);
            if let Some(site) = self.peer_site.get(&peer) {
                *self.held.entry(*site).or_default() += n;
            }
        }
    }
}

/// A relay "rate limiter" that is a cap, like `relay::HoldingsLimiter`: refuses a circuit while the
/// source's IPv6 /48 already holds `max`. It takes no tokens, so it can sit first in the chain.
struct SiteCircuitsLimiter {
    table: Arc<Mutex<SiteCircuits>>,
    max: usize,
}

impl libp2p::relay::RateLimiter for SiteCircuitsLimiter {
    fn try_next(&mut self, peer: libp2p::PeerId, addr: &Multiaddr, _now: web_time::Instant) -> bool {
        let Some(site) = SiteCircuits::site_of(addr) else { return true };
        let Ok(mut t) = self.table.lock() else { return true }; // fail open, like the other caps
        t.note_request(peer, site);
        t.held.get(&site).copied().unwrap_or(0) < self.max
    }
}

/// Failed pings, as libp2p reports them, after which a peer's connection can count as left behind
/// ([`MovedConns`]). libp2p keeps the first failure on a connection silent, so 2 reported means 3
/// in a row: with 15 s pings and the 20 s timeout, about a minute.
const MOVED_PING_FAILURES: u32 = 2;

/// How long a connection's pings must have been failing, from the first reported failure, before it
/// can count as left behind ([`MovedConns`]): about three reported failures. A host with two ways out
/// (a dual-ISP router, a cloud NAT with several addresses) can have connections from two /16s at
/// once; this asks its old connection to have answered nothing for over a minute and a half in all
/// (review 2026-10-29), which a connection that still works doesn't do.
const MOVED_MIN_FAILING: std::time::Duration = std::time::Duration::from_secs(60);

/// One direct connection of a peer's, for [`MovedConns`].
struct PeerConn {
    peer: libp2p::PeerId,
    ip: std::net::IpAddr,
    since: std::time::Instant,
    /// Reported ping failures in a row, and when the first of them came.
    failing: Option<(u32, std::time::Instant)>,
    last_ok: Option<std::time::Instant>,
}

/// Connections whose peer is gone without a word. Nothing else closes them: TCP has no keepalive
/// here and ping never closes a connection, so a node that changed Wi-Fi left them for ~15 min on all
/// four bootstraps (2026-10-29), where the relay could route circuits for it onto one of them; and
/// peers that went silent without closing kept theirs for over 7 minutes (load test L7, 31 Oct).
///
/// A connection is closed once its pings have failed [`MOVED_PING_FAILURES`] times in a row
/// ([`PingClose::Silent`]: about 70 s, which reclaimed L7's connections and cut no live peer; bootstrap
/// scaling plan #7) — unless its peer is an end of a circuit through us: a connection carrying a big
/// relayed stream can queue its pings behind the data (one TCP byte stream). Such a peer's connection
/// still goes once it is left behind ([`PingClose::Moved`]): failing for [`MOVED_MIN_FAILING`] while
/// the same peer has a newer connection from another network — another IPv4 /16 or IPv6 /64 — that
/// has answered a ping since those failures began (the host's other connections come from the same
/// addresses, so they never count).
#[derive(Default)]
struct MovedConns {
    conns: HashMap<libp2p::swarm::ConnectionId, PeerConn>,
    /// Each peer's tracked connections, so a check looks at its own (≤ the per-peer limit), not all.
    by_peer: HashMap<libp2p::PeerId, Vec<libp2p::swarm::ConnectionId>>,
}

/// Whether two of a peer's IPs are on different networks: another IPv4 /16 (a NAT pool hands out
/// addresses within one), or another IPv6 /64.
fn other_network(a: std::net::IpAddr, b: std::net::IpAddr) -> bool {
    use std::net::IpAddr;
    match (a, b) {
        (IpAddr::V4(a), IpAddr::V4(b)) => a.octets()[..2] != b.octets()[..2],
        (IpAddr::V6(a), IpAddr::V6(b)) => a.segments()[..4] != b.segments()[..4],
        _ => false,
    }
}

impl MovedConns {
    fn established(&mut self, id: libp2p::swarm::ConnectionId, peer: libp2p::PeerId, ip: std::net::IpAddr, now: std::time::Instant) {
        self.conns.insert(id, PeerConn { peer, ip, since: now, failing: None, last_ok: None });
        self.by_peer.entry(peer).or_default().push(id);
    }

    fn closed(&mut self, id: libp2p::swarm::ConnectionId) {
        if let Some(c) = self.conns.remove(&id) {
            if let Some(ids) = self.by_peer.get_mut(&c.peer) {
                ids.retain(|i| *i != id);
                if ids.is_empty() {
                    self.by_peer.remove(&c.peer);
                }
            }
        }
    }

    fn ping_ok(&mut self, id: libp2p::swarm::ConnectionId, now: std::time::Instant) {
        if let Some(c) = self.conns.get_mut(&id) {
            c.failing = None;
            c.last_ok = Some(now);
        }
    }

    /// For the log of a close: `id`'s IP, and the IPs of its peer's newer connections that answered.
    fn ips_for_close(&self, id: libp2p::swarm::ConnectionId) -> (Option<std::net::IpAddr>, Vec<std::net::IpAddr>) {
        let Some(c) = self.conns.get(&id) else { return (None, Vec::new()) };
        let newer = self
            .by_peer
            .get(&c.peer)
            .into_iter()
            .flatten()
            .filter_map(|i| self.conns.get(i))
            .filter(|o| o.since > c.since && o.last_ok.is_some())
            .map(|o| o.ip)
            .collect();
        (Some(c.ip), newer)
    }

    /// The network (see `ip_limits::origin_key`) of `peer`'s newest direct connection, if it has one.
    fn origin_of(&self, peer: &libp2p::PeerId) -> Option<String> {
        self.by_peer
            .get(peer)?
            .iter()
            .filter_map(|i| self.conns.get(i))
            .max_by_key(|c| c.since)
            .map(|c| openhydra_network::ip_limits::origin_key(c.ip))
    }

    /// Count a failed ping on `id`, and say whether to close it (see [`MovedConns`]); `in_circuit`:
    /// whether its peer is an end of a circuit through us now.
    fn ping_failed(&mut self, id: libp2p::swarm::ConnectionId, now: std::time::Instant, in_circuit: bool) -> PingClose {
        let Some(c) = self.conns.get_mut(&id) else { return PingClose::Keep };
        let (n, from) = c.failing.get_or_insert((0, now));
        *n += 1;
        if *n < MOVED_PING_FAILURES {
            return PingClose::Keep;
        }
        if !in_circuit {
            return PingClose::Silent;
        }
        if now.duration_since(*from) < MOVED_MIN_FAILING {
            return PingClose::Keep;
        }
        let (peer, ip, since, from) = (c.peer, c.ip, c.since, *from);
        let moved = self.by_peer.get(&peer).into_iter().flatten().filter_map(|i| self.conns.get(i)).any(|o| {
            o.since > since && other_network(o.ip, ip) && o.last_ok.is_some_and(|t| t >= from)
        });
        if moved { PingClose::Moved } else { PingClose::Keep }
    }
}

/// What [`MovedConns::ping_failed`] says to do with a connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PingClose {
    Keep,
    /// Left behind on a network its peer moved off.
    Moved,
    /// Its pings have failed and it carries no circuit: its peer went silent.
    Silent,
}

/// The IP in a multiaddr, if it has one.
fn multiaddr_ip(addr: &Multiaddr) -> Option<std::net::IpAddr> {
    addr.iter().find_map(|p| match p {
        libp2p::multiaddr::Protocol::Ip4(ip) => Some(ip.into()),
        libp2p::multiaddr::Protocol::Ip6(ip) => Some(ip.into()),
        _ => None,
    })
}

use openhydra_network::gossip_check::GossipVerdict;

/// [`openhydra_network::gossip_check::check_gossip`], as a bootstrap uses it (it caches no records).
fn check_gossip(
    data: &[u8],
    author: Option<libp2p::PeerId>,
    bootstraps: &std::collections::HashSet<libp2p::PeerId>,
    now_ms: u64,
) -> GossipVerdict {
    openhydra_network::gossip_check::check_gossip(data, author, bootstraps, now_ms, &|_| false)
}


/// Gossip messages per author a bootstrap forwards: a burst (a provider re-announces each of its up
/// to 128 models at once, every 2 minutes) then a few a second. Per author, not per sender: a
/// message reaches us from many neighbours, but gossipsub hands each to us once.
#[derive(Default)]
struct AuthorRate {
    buckets: HashMap<libp2p::PeerId, (f64, std::time::Instant)>,
}

const AUTHOR_BURST: f64 = 300.0;
const AUTHOR_PER_SEC: f64 = 3.0;
const MAX_AUTHORS: usize = 16_384;

impl AuthorRate {
    fn allow(&mut self, author: libp2p::PeerId, now: std::time::Instant) -> bool {
        if self.buckets.len() >= MAX_AUTHORS && !self.buckets.contains_key(&author) {
            self.buckets.retain(|_, (t, at)| *t + now.saturating_duration_since(*at).as_secs_f64() * AUTHOR_PER_SEC < AUTHOR_BURST);
            if self.buckets.len() >= MAX_AUTHORS {
                if let Some(k) = self.buckets.iter().min_by_key(|(_, (_, at))| *at).map(|(k, _)| *k) {
                    self.buckets.remove(&k);
                }
            }
        }
        let (tokens, at) = self.buckets.entry(author).or_insert((AUTHOR_BURST, now));
        *tokens = (*tokens + now.saturating_duration_since(*at).as_secs_f64() * AUTHOR_PER_SEC).min(AUTHOR_BURST);
        *at = now;
        if *tokens >= 1.0 {
            *tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod phase3_tests {
    use super::*;
    use libp2p::swarm::ConnectionId;
    use libp2p::PeerId;

    fn cid(n: usize) -> ConnectionId {
        ConnectionId::new_unchecked(n)
    }

    /// Over the soft limit a new connection must reserve or open a circuit within the grace; a peer
    /// bootstrap, and anything under the limit, never waits; the handshake cap follows the limit.
    #[test]
    fn over_the_soft_limit_new_connections_must_reserve_or_open_a_circuit() {
        let t0 = std::time::Instant::now();
        let mut s = Shedder::new(10, Duration::from_secs(5));
        let (user, provider, consumer, peer_bootstrap) = (PeerId::random(), PeerId::random(), PeerId::random(), PeerId::random());
        assert!(!s.established(cid(1), user, 10, false, t0), "at the limit: in");
        assert!(s.established(cid(2), user, 11, false, t0));
        assert!(s.established(cid(3), provider, 12, false, t0));
        assert!(s.established(cid(4), consumer, 13, false, t0));
        assert!(!s.established(cid(5), peer_bootstrap, 14, true, t0), "a configured bootstrap is exempt");
        s.vouched(&provider); // reserved
        s.vouched(&consumer); // opened a circuit
        assert!(s.due(t0 + Duration::from_secs(4)).is_empty(), "within the grace");
        assert_eq!(s.due(t0 + Duration::from_secs(5)), vec![cid(2)]);
        assert_eq!(s.shed, 1);
        // A closed one is forgotten.
        assert!(s.established(cid(6), user, 11, false, t0));
        s.closed(cid(6), &user);
        assert!(s.due(t0 + Duration::from_secs(60)).is_empty());
        // The handshake cap: lowered once over the limit, restored once under it, unchanged between.
        assert_eq!(s.pending_cap(11), Some(openhydra_network::behaviour::BOOTSTRAP_SHED_PENDING_INCOMING));
        assert_eq!(s.pending_cap(12), None);
        assert_eq!(s.pending_cap(10), None, "at the limit: still capped (margin)");
        assert_eq!(s.pending_cap(9), None, "90 %: still capped");
        assert_eq!(s.pending_cap(8), Some(openhydra_network::behaviour::BOOTSTRAP_MAX_PENDING_INCOMING));
        assert_eq!(s.pending_cap(10), None, "back at the limit: not yet capped again");
    }

    /// The test-only clock shift is accepted but not offered: not in the usage text `-h` prints, and
    /// 0 unless given.
    #[test]
    fn the_test_clock_shift_is_hidden() {
        for flag in ["--test-clock-offset-ms", "--test-max-incoming", "--test-reservation-secs", "--test-swarm-withhold-kind"] {
            assert!(VALUE_FLAGS.contains(&flag), "{flag}");
            assert!(!USAGE.contains(flag), "{USAGE}");
        }
        assert!(SWITCH_FLAGS.contains(&"--test-no-swarm-protocol") && !USAGE.contains("--test-no-swarm-protocol"));
        assert!(USAGE.contains("--no-relay"));
    }

    /// Review 2 Dec: a reservation or a circuit keeps a node off probation only while it lasts; when
    /// the last ends (over the soft limit) its connections are on probation again, with a fresh grace.
    /// A provider that announced stays; a node that closed is forgotten.
    #[test]
    fn what_keeps_a_node_off_probation_has_to_last() {
        let t0 = std::time::Instant::now();
        let mut s = Shedder::new(10, Duration::from_secs(5));
        let (relayer, provider) = (PeerId::random(), PeerId::random());
        assert!(s.established(cid(1), relayer, 11, false, t0));
        assert!(s.established(cid(2), provider, 12, false, t0));
        s.vouched(&relayer); // a reservation, say
        s.announced(&provider);
        assert!(s.due(t0 + Duration::from_secs(10)).is_empty(), "both kept");
        // Its reservation ends: on probation again from then.
        let later = t0 + Duration::from_secs(60);
        assert_eq!(s.unused(&relayer, 12, later), 1);
        assert!(s.due(later + Duration::from_secs(4)).is_empty(), "a fresh grace");
        assert_eq!(s.due(later + Duration::from_secs(5)), vec![cid(1)]);
        // The provider isn't, and nobody is under the soft limit.
        assert_eq!(s.unused(&provider, 12, later), 0);
        let other = PeerId::random();
        assert!(!s.established(cid(3), other, 5, false, t0));
        assert_eq!(s.unused(&other, 5, later), 0, "under the soft limit");
        // A node whose connections closed is forgotten.
        s.closed(cid(2), &provider);
        assert!(!s.announced.contains(&provider));
        assert_eq!(s.unused(&provider, 12, later), 0, "nothing of it left");
    }

    #[test]
    fn the_default_soft_limit_keeps_room_below_the_hard_cap() {
        let hard = openhydra_network::behaviour::BOOTSTRAP_MAX_ESTABLISHED_INCOMING as usize;
        assert_eq!(SOFT_MAX_INCOMING, hard * 7 / 10);
        assert!(openhydra_network::behaviour::BOOTSTRAP_SHED_PENDING_INCOMING < openhydra_network::behaviour::BOOTSTRAP_MAX_PENDING_INCOMING);
    }

    /// A lost peer bootstrap is dialled at once, then after 5 s, 10 s, ... up to 5 minutes; a
    /// connected one never; reconnecting resets the back-off.
    #[test]
    fn lost_peer_bootstraps_are_redialled_with_back_off() {
        let t0 = std::time::Instant::now();
        let (a, b) = (PeerId::random(), PeerId::random());
        let peers: HashSet<PeerId> = [a, b].into_iter().collect();
        let mut l = PeerLinks::default();
        let down = |p: &PeerId| *p == b; // "connected?": a down, b up
        assert_eq!(l.due_dials(&peers, down, t0), vec![a]);
        assert!(l.due_dials(&peers, down, t0 + Duration::from_secs(4)).is_empty());
        assert_eq!(l.due_dials(&peers, down, t0 + Duration::from_secs(5)), vec![a]);
        assert!(l.due_dials(&peers, down, t0 + Duration::from_secs(14)).is_empty(), "10 s after the second");
        assert_eq!(l.due_dials(&peers, down, t0 + Duration::from_secs(15)), vec![a]);
        let mut t = t0 + Duration::from_secs(15);
        for _ in 0..20 {
            t += PEER_REDIAL_MAX;
            assert_eq!(l.due_dials(&peers, down, t), vec![a], "never longer than the max");
        }
        // A link that held, then lost: dialled at once, and the back-off starts over.
        l.connected(a, t);
        l.closed(a, t + PEER_LINK_HELD);
        let t = t + PEER_LINK_HELD;
        assert_eq!(l.due_dials(&peers, down, t), vec![a]);
        assert_eq!(l.redial.get(&a).map(|(_, w)| *w), Some(PEER_REDIAL_MIN), "back to the start after a link that held");
        // A link closed at once (the peer at its limit): the back-off goes on doubling.
        l.connected(a, t);
        l.closed(a, t + Duration::from_secs(1));
        assert!(l.due_dials(&peers, down, t + Duration::from_secs(1)).is_empty(), "not redialled at once");
    }

    /// A peer bootstrap connected for three sync periods without asking for our registry probably
    /// doesn't list us; one that asks, or hasn't been connected that long, isn't reported.
    #[test]
    fn a_peer_bootstrap_that_never_syncs_with_us_is_reported() {
        let t0 = std::time::Instant::now();
        let every = Duration::from_secs(60);
        let (quiet, syncing, new) = (PeerId::random(), PeerId::random(), PeerId::random());
        let peers: HashSet<PeerId> = [quiet, syncing, new].into_iter().collect();
        let mut l = PeerLinks::default();
        l.connected(quiet, t0);
        l.connected(syncing, t0);
        let now = t0 + every * 3;
        l.connected(new, now - Duration::from_secs(10));
        l.sync_from(syncing, now - every);
        assert_eq!(l.not_listing_us(&peers, now, every), vec![quiet]);
        l.closed(quiet, now);
        assert!(l.not_listing_us(&peers, now, every).is_empty(), "not connected: nothing to say");
    }

    /// A provider that left us is reported gone only when no peer bootstrap lists it: the first
    /// answer that does settles it; every answer saying no (or failing), or the deadline, reports it.
    #[test]
    fn a_provider_listed_by_a_peer_bootstrap_is_not_reported_gone() {
        let t0 = std::time::Instant::now();
        let p = PeerId::random();
        let listing = RegistryReply {
            records: vec![openhydra_network::types::PeerRecord { libp2p_peer_id: p.to_base58(), ..Default::default() }],
            ..Default::default()
        };
        let empty = RegistryReply::default();
        // Moved: the second peer lists it.
        let mut g: GoneChecks<u32> = GoneChecks::default();
        g.start(p, 7, vec![1, 2, 3], t0 + GONE_CHECK_WAIT);
        assert_eq!(g.answered(1, &empty), Some(GoneVerdict::Waiting));
        assert_eq!(g.answered(2, &listing), Some(GoneVerdict::Elsewhere(p)));
        assert_eq!(g.answered(3, &empty), None, "settled; the late answer is nobody's");
        assert!(g.expired(t0 + GONE_CHECK_WAIT).is_empty());
        // Gone: every answer says no, or failed.
        let mut g: GoneChecks<u32> = GoneChecks::default();
        g.start(p, 7, vec![1, 2], t0 + GONE_CHECK_WAIT);
        assert_eq!(g.failed(1), Some(GoneVerdict::Waiting));
        assert_eq!(g.answered(2, &empty), Some(GoneVerdict::Gone(p, 7)));
        // No answer in time: gone at the deadline.
        let mut g: GoneChecks<u32> = GoneChecks::default();
        g.start(p, 9, vec![1], t0 + GONE_CHECK_WAIT);
        assert!(g.expired(t0).is_empty());
        assert_eq!(g.expired(t0 + GONE_CHECK_WAIT), vec![(p, 9)]);
        assert_eq!(g.answered(1, &listing), None);
        // Another provider's record in the answer doesn't count.
        let mut g: GoneChecks<u32> = GoneChecks::default();
        let other = RegistryReply {
            records: vec![openhydra_network::types::PeerRecord { libp2p_peer_id: PeerId::random().to_base58(), ..Default::default() }],
            ..Default::default()
        };
        g.start(p, 1, vec![5], t0 + GONE_CHECK_WAIT);
        assert_eq!(g.answered(5, &other), Some(GoneVerdict::Gone(p, 1)));
    }
}

#[cfg(test)]
mod tests {
    /// Review 2026-10-30: bootstraps forwarded any payload up to 64 KB unread; now only what
    /// OpenHydra nodes publish, checked as consumers check it.
    #[test]
    fn gossip_validation_forwards_only_real_messages() {
        use openhydra_network::types::PeerRecord;
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let author = libp2p::PeerId::from(kp.public());
        let other = libp2p::PeerId::random();
        let boot = libp2p::PeerId::random();
        let boots: std::collections::HashSet<_> = [boot].into_iter().collect();
        let now = 2_000_000_000_000u64;
        let rec = |t: u64| openhydra_network::dht::sign_peer_record(
            &PeerRecord { model_id: "qwen2.5:0.5b".into(), host: "1.2.3.4".into(), port: 1, updated_unix_ms: t, ..Default::default() }, &kp).unwrap();
        let announce = |r: &PeerRecord| serde_json::to_vec(&serde_json::json!({ "type": "PROVIDER_ANNOUNCE", "record": r })).unwrap();
        let c = |d: &[u8], a: libp2p::PeerId| check_gossip(d, Some(a), &boots, now);
        // Announces: signed by the author, fresh. Undated ones (nodes older than 29 Oct) are passed
        // over since phase 4 (1 Dec 2026).
        assert_eq!(c(&announce(&rec(now - 1_000)), author), GossipVerdict::Accept);
        assert!(matches!(c(&announce(&rec(0)), author), GossipVerdict::Ignore(_)), "undated");
        assert!(matches!(c(&announce(&rec(now - 1_000)), other), GossipVerdict::Reject(_)), "someone else's record");
        let mut tampered = rec(now - 1_000); tampered.port = 2;
        assert!(matches!(c(&announce(&tampered), author), GossipVerdict::Reject(_)));
        assert!(matches!(c(&announce(&rec(now - 4_000_000)), author), GossipVerdict::Ignore(_)), "over an hour old");
        // Withdrawals and departures: about the author itself; withdrawals fresh.
        let notice = |v: serde_json::Value| serde_json::to_vec(&v).unwrap();
        let w = |p: &libp2p::PeerId, ts: u64| notice(serde_json::json!({ "type": "MODEL_WITHDRAWN", "libp2p_peer_id": p.to_base58(), "model_id": "m", "timestamp": ts }));
        assert_eq!(c(&w(&author, now / 1000), author), GossipVerdict::Accept);
        assert!(matches!(c(&w(&other, now / 1000), author), GossipVerdict::Reject(_)));
        assert!(matches!(c(&w(&author, now / 1000 - 1_000), author), GossipVerdict::Ignore(_)));
        let d = |p: &libp2p::PeerId| notice(serde_json::json!({ "type": "PEER_DEPARTED", "libp2p_peer_id": p.to_base58(), "timestamp": now / 1000 }));
        assert_eq!(c(&d(&author), author), GossipVerdict::Accept);
        assert!(matches!(c(&d(&other), author), GossipVerdict::Reject(_)));
        // Gone notices: from another bootstrap of ours only, fresh.
        let g = |ts: u64| notice(serde_json::json!({ "type": "PROVIDER_GONE", "libp2p_peer_id": other.to_base58(), "last_record_ms": 5, "timestamp": ts }));
        assert_eq!(c(&g(now / 1000), boot), GossipVerdict::Accept);
        assert!(matches!(c(&g(now / 1000), author), GossipVerdict::Reject(_)), "a node can't report others gone");
        assert!(matches!(c(&g(now / 1000 - 1_000), boot), GossipVerdict::Ignore(_)));
        // Anything else.
        assert!(matches!(c(br#"{"type":"SOMETHING_NEW"}"#, author), GossipVerdict::Ignore(_)));
        assert!(matches!(c(b"not json", author), GossipVerdict::Reject(_)));
        assert!(matches!(c(&vec![b' '; MAX_ANNOUNCE_BYTES + 1], author), GossipVerdict::Reject(_)), "too big");
        let padded = notice(serde_json::json!({ "type": "PEER_DEPARTED", "libp2p_peer_id": author.to_base58(), "pad": "x".repeat(MAX_NOTICE_BYTES) }));
        assert!(matches!(c(&padded, author), GossipVerdict::Reject(_)), "a notice padded past its size");
        assert!(matches!(check_gossip(&d(&author), None, &boots, now), GossipVerdict::Reject(_)), "unsigned");
    }

    #[test]
    fn an_author_gets_a_burst_then_a_few_a_second() {
        let mut r = AuthorRate::default();
        let (a, b) = (libp2p::PeerId::random(), libp2p::PeerId::random());
        let t0 = std::time::Instant::now();
        for _ in 0..AUTHOR_BURST as usize {
            assert!(r.allow(a, t0));
        }
        assert!(!r.allow(a, t0), "burst used up");
        assert!(r.allow(b, t0), "another author has its own");
        assert!(r.allow(a, t0 + std::time::Duration::from_millis(400)), "refills at a few a second");
    }

    use super::*;
    use openhydra_network::gossip_check::{MAX_ANNOUNCE_BYTES, MAX_NOTICE_BYTES};

    #[test]
    fn a_connection_carrying_a_circuit_is_closed_for_failed_pings_only_when_its_peer_answers_from_another_network() {
        let p = libp2p::PeerId::random();
        let conn = libp2p::swarm::ConnectionId::new_unchecked;
        let ip = |s: &str| -> std::net::IpAddr { s.parse().unwrap() };
        let t0 = std::time::Instant::now();
        let at = |s: u64| t0 + std::time::Duration::from_secs(s);
        let mut m = MovedConns::default();
        // On ACT: v4 and v6 connections; the v4 one carries a big relayed stream and its pings fail.
        m.established(conn(1), p, ip("49.207.231.148"), at(0));
        m.established(conn(2), p, ip("2406:7400:56:9e97::4"), at(1));
        m.ping_ok(conn(2), at(30));
        for s in [40, 55, 70, 85] {
            assert!(m.ping_failed(conn(1), at(s), true) == PingClose::Keep, "no newer connection from elsewhere");
        }
        // Another connection from the same host (same /16, same /64): still never.
        m.established(conn(3), p, ip("49.207.9.9"), at(90));
        m.established(conn(4), p, ip("2406:7400:56:9e97::99"), at(90));
        m.ping_ok(conn(3), at(100));
        m.ping_ok(conn(4), at(100));
        assert!(m.ping_failed(conn(1), at(100), true) == PingClose::Keep);
        // It moves to Airtel: new connections from there. One that hasn't answered yet proves nothing.
        m.ping_ok(conn(1), at(110));
        m.established(conn(5), p, ip("106.192.224.140"), at(120));
        m.established(conn(6), p, ip("2401:4900:c907:8361::4"), at(120));
        assert!(m.ping_failed(conn(1), at(130), true) == PingClose::Keep);
        assert!(m.ping_failed(conn(1), at(145), true) == PingClose::Keep, "the new ones haven't answered a ping");
        // Once one of the same family has (after the failures began), the old one goes at its next
        // failure; the other family's answer says nothing (a busy v4 and the same host's idle v6).
        m.ping_ok(conn(6), at(150));
        assert!(m.ping_failed(conn(1), at(160), true) == PingClose::Keep, "v6 answering says nothing about v4");
        assert!(m.ping_failed(conn(2), at(160), true) == PingClose::Keep);
        assert!(m.ping_failed(conn(2), at(175), true) == PingClose::Keep, "its answer came before these failures began");
        // v4: the Airtel v4 connection answers; the old one has failed since 130 s, but not yet for
        // MOVED_MIN_FAILING (a two-line host's busy connection): kept, then closed.
        m.ping_ok(conn(5), at(178));
        assert!(m.ping_failed(conn(1), at(179), true) == PingClose::Keep, "failing 49 s: not yet");
        assert!(m.ping_failed(conn(1), at(195), true) == PingClose::Moved, "v4 left behind: the peer answers from another /16");
        // v6 likewise, once the new v6 connection has answered since its failures began (160 s).
        m.ping_ok(conn(6), at(200));
        assert!(m.ping_failed(conn(2), at(210), true) == PingClose::Keep, "failing 50 s: not yet");
        assert!(m.ping_failed(conn(2), at(225), true) == PingClose::Moved, "v6 left behind: the peer answers from another /64");
        // A success resets the count; the newest connections are never judged by older ones.
        m.ping_ok(conn(2), at(230));
        assert!(m.ping_failed(conn(2), at(240), true) == PingClose::Keep);
        for s in [250, 265, 280, 295, 310] {
            assert!(m.ping_failed(conn(6), at(s), true) == PingClose::Keep);
        }
        // Another peer's connections don't count, and closed ones are forgotten.
        let q = libp2p::PeerId::random();
        m.established(conn(7), q, ip("49.207.231.148"), at(0));
        assert!(m.ping_failed(conn(7), at(300), true) == PingClose::Keep && m.ping_failed(conn(7), at(315), true) == PingClose::Keep && m.ping_failed(conn(7), at(400), true) == PingClose::Keep);
        for c in 1..=7 {
            m.closed(conn(c));
        }
        assert!(m.conns.is_empty() && m.by_peer.is_empty());
        assert!(m.ping_failed(conn(1), at(400), true) == PingClose::Keep);
    }

    #[test]
    fn a_silent_connection_is_closed_after_two_failed_pings() {
        let p = libp2p::PeerId::random();
        let conn = libp2p::swarm::ConnectionId::new_unchecked;
        let t0 = std::time::Instant::now();
        let at = |s: u64| t0 + std::time::Duration::from_secs(s);
        let mut m = MovedConns::default();
        m.established(conn(1), p, "49.207.231.148".parse().unwrap(), at(0));
        // One reported failure (two in a row: libp2p keeps the first quiet) isn't enough.
        assert_eq!(m.ping_failed(conn(1), at(35), false), PingClose::Keep);
        // An answer resets the count.
        m.ping_ok(conn(1), at(50));
        assert_eq!(m.ping_failed(conn(1), at(85), false), PingClose::Keep);
        assert_eq!(m.ping_failed(conn(1), at(120), false), PingClose::Silent, "its peer went silent");
        // The same failures on a connection whose peer carries a circuit keep it (pings can queue
        // behind relayed data), until it is left behind elsewhere (the test above).
        m.established(conn(2), p, "49.207.231.148".parse().unwrap(), at(0));
        for s in [35, 70, 105, 140] {
            assert_eq!(m.ping_failed(conn(2), at(s), true), PingClose::Keep);
        }
        // An unknown connection is never closed.
        assert_eq!(m.ping_failed(conn(9), at(200), false), PingClose::Keep);
    }

    #[test]
    fn a_peer_is_in_a_circuit_while_either_end_of_one() {
        let (a, b, c) = (libp2p::PeerId::random(), libp2p::PeerId::random(), libp2p::PeerId::random());
        let mut l = RelayLedger::default();
        l.connection_established(a, false);
        l.connection_established(b, false);
        assert!(!l.in_circuit(&a));
        l.circuit_accepted(a, b);
        assert!(l.in_circuit(&a) && l.in_circuit(&b) && !l.in_circuit(&c));
        l.circuit_closed(a, b);
        assert!(!l.in_circuit(&a) && !l.in_circuit(&b));
    }

    #[test]
    fn an_advert_counts_against_the_network_its_author_connects_from() {
        let p = libp2p::PeerId::random();
        let conn = libp2p::swarm::ConnectionId::new_unchecked;
        let t0 = std::time::Instant::now();
        let mut m = MovedConns::default();
        assert_eq!(m.origin_of(&p), None, "not connected directly: no origin");
        m.established(conn(1), p, "49.207.231.148".parse().unwrap(), t0);
        assert_eq!(m.origin_of(&p).as_deref(), Some("49.207.231.148"));
        m.established(conn(2), p, "2406:7400:56:9e97:c168:b2b7:3a1e:a913".parse().unwrap(), t0 + std::time::Duration::from_secs(1));
        assert_eq!(m.origin_of(&p).as_deref(), Some("2406:7400:56::/48"), "the newest connection's /48");
        m.closed(conn(1));
        m.closed(conn(2));
        assert_eq!(m.origin_of(&p), None);
    }

    #[test]
    fn a_reservation_whose_accept_failed_holds_its_slot_until_the_connection_closes() {
        let a = libp2p::PeerId::random();
        let mut l = RelayLedger::default();
        l.connection_established(a, false);
        l.reservation_accept_failed(a);
        assert_eq!(l.reservations(), 1, "libp2p-relay keeps the slot");
        l.reservation_accepted(a, true);
        l.reservation_accept_failed(a);
        assert_eq!(l.reservations(), 1, "a failed renewal takes nothing more");
        l.connection_closed(a, false);
        assert_eq!(l.reservations(), 0);
        // With no direct connection (it closed first), nothing is held.
        l.reservation_accept_failed(a);
        assert_eq!(l.reservations(), 0);
    }

    #[test]
    fn a_reservation_freed_with_its_connection_leaves_the_count() {
        let (a, b) = (libp2p::PeerId::random(), libp2p::PeerId::random());
        let mut l = RelayLedger::default();
        l.connection_established(a, false);
        l.connection_established(b, false);
        l.reservation_accepted(a, false);
        l.reservation_accepted(b, false);
        assert_eq!(l.reservations(), 2);
        l.reservation_accepted(a, true);
        l.reservation_accepted(a, true);
        assert_eq!(l.reservations(), 2, "renewals aren't new reservations");
        l.connection_closed(a, false);
        assert_eq!(l.reservations(), 1, "freed silently with its connection");
        l.reservation_timed_out(b);
        assert_eq!(l.reservations(), 0);
        l.connection_closed(b, false);
        assert!(l.direct.is_empty() && l.reservations.is_empty(), "nothing left behind");
    }

    #[test]
    fn a_peer_that_reconnects_holds_one_reservation() {
        let a = libp2p::PeerId::random();
        let mut l = RelayLedger::default();
        l.connection_established(a, false);
        l.reservation_accepted(a, false);
        // It reconnects and reserves on the new connection before the old one has closed.
        l.connection_established(a, false);
        l.reservation_accepted(a, false);
        assert_eq!(l.reservations(), 2, "two connections, two reservations, for now");
        l.connection_closed(a, false);
        assert_eq!(l.reservations(), 1);
        // Hours of reconnects don't add up.
        for _ in 0..100 {
            l.connection_established(a, false);
            l.reservation_accepted(a, false);
            l.connection_closed(a, false);
        }
        assert_eq!(l.reservations(), 1);
    }

    #[test]
    fn relayed_connections_hold_no_reservation() {
        let a = libp2p::PeerId::random();
        let mut l = RelayLedger::default();
        l.connection_established(a, false);
        l.connection_established(a, true);
        l.reservation_accepted(a, false);
        l.connection_closed(a, false);
        assert_eq!(l.reservations(), 0, "a relayed connection left open can't be holding it");
        l.connection_closed(a, true);
        assert!(l.direct.is_empty());
    }

    #[test]
    fn an_acceptance_reported_after_its_connection_closed_counts_nothing() {
        let a = libp2p::PeerId::random();
        let mut l = RelayLedger::default();
        l.connection_established(a, false);
        l.connection_closed(a, false);
        l.reservation_accepted(a, false);
        assert_eq!(l.reservations(), 0);
        l.reservation_timed_out(a);
        assert_eq!(l.reservations(), 0);
    }

    #[test]
    fn a_circuit_reported_closed_twice_counts_once() {
        let (a, b, c) = (libp2p::PeerId::random(), libp2p::PeerId::random(), libp2p::PeerId::random());
        let mut l = RelayLedger::default();
        for p in [a, b, c] {
            l.connection_established(p, false);
        }
        l.circuit_accepted(a, b);
        l.circuit_accepted(c, b);
        assert_eq!(l.circuits(), 2);
        // B's connection closes: the relay reports A → B closed, then A's handler does again.
        l.circuit_closed(a, b);
        l.circuit_closed(a, b);
        assert_eq!(l.circuits(), 1, "C → B is still open");
        // B's last connection closing ends whatever the relay didn't report.
        l.connection_closed(b, false);
        assert_eq!(l.circuits(), 0);
    }

    /// netcup, 28 Oct 21:49–21:50 UTC, as its log has it: K connected twice; G → K had one circuit
    /// left and L → K one; K's first connection closed and each was reported closed twice.
    #[test]
    fn netcups_repeated_closes_count_once() {
        let (g, l, k) = (libp2p::PeerId::random(), libp2p::PeerId::random(), libp2p::PeerId::random());
        let mut ledger = RelayLedger::default();
        for p in [g, l, k, k] {
            ledger.connection_established(p, false);
        }
        ledger.circuit_accepted(g, k);
        ledger.circuit_accepted(g, k);
        ledger.circuit_closed(g, k);
        for _ in 0..3 {
            ledger.circuit_accepted(l, k);
        }
        ledger.circuit_closed(l, k);
        ledger.circuit_closed(l, k);
        assert_eq!(ledger.circuits(), 2);
        ledger.connection_closed(k, false); // K's first connection
        ledger.circuit_closed(l, k); // ConnectionAborted
        ledger.circuit_closed(g, k); // ConnectionAborted
        ledger.circuit_closed(g, k); // again, from G's handler
        ledger.circuit_closed(l, k); // again, from L's handler
        assert_eq!(ledger.circuits(), 0);
        ledger.circuit_accepted(g, l);
        ledger.connection_closed(k, false);
        assert_eq!(ledger.circuits(), 1, "a circuit not through K is untouched");
    }

    #[test]
    fn a_circuit_outlives_one_of_two_connections() {
        let (a, b) = (libp2p::PeerId::random(), libp2p::PeerId::random());
        let mut l = RelayLedger::default();
        l.connection_established(a, false);
        l.connection_established(a, false);
        l.connection_established(b, false);
        l.circuit_accepted(a, b);
        l.connection_closed(a, false);
        assert_eq!(l.circuits(), 1, "A still has a connection; the relay reports the close if it was this one");
        l.connection_closed(a, false);
        assert_eq!(l.circuits(), 0);
    }

    #[test]
    fn only_a_production_bootstrap_filters_its_routing_table() {
        let production = openhydra_network::relay::bootstrap_relay_peer_ids();
        assert!(!production.is_empty());
        assert!(production.iter().all(public_bootstrap));
        assert!(!public_bootstrap(&libp2p::PeerId::random()), "a private or test bootstrap");
    }

    #[test]
    fn a_peer_is_dropped_only_after_three_failed_dials_over_ten_minutes() {
        let (a, b) = (libp2p::PeerId::random(), libp2p::PeerId::random());
        let t0 = std::time::Instant::now();
        let at = |s| t0 + std::time::Duration::from_secs(s);
        let mut failures = HashMap::new();
        assert!(!count_dial_failure(&mut failures, a, at(0)));
        assert!(!count_dial_failure(&mut failures, a, at(1)));
        assert!(!count_dial_failure(&mut failures, a, at(2)), "a burst of three within seconds keeps it");
        assert!(!count_dial_failure(&mut failures, b, at(3)), "counted per peer");
        assert!(count_dial_failure(&mut failures, a, at(600)), "still failing ten minutes on drops it");
        assert!(!failures.contains_key(&a), "and resets its count");
        failures.remove(&b); // a connection in between resets the count
        assert!(!count_dial_failure(&mut failures, b, at(601)));
    }

    #[test]
    fn a_peer_is_dialled_back_once_an_hour_at_its_own_ip_only() {
        let mut d = DialBack::default();
        let p = libp2p::PeerId::random();
        let now = std::time::Instant::now();
        let ma = |s: &str| -> Multiaddr { s.parse().unwrap() };
        d.inbound(p, &ma("/ip4/54.116.38.169/tcp/51868"));
        d.identified(
            p,
            &[
                ma("/ip4/54.116.38.169/tcp/4001"),
                ma("/ip4/54.116.38.169/udp/4001/quic-v1"),
                ma("/ip4/1.2.3.4/tcp/22"),     // someone else's machine
                ma("/ip4/10.0.0.5/tcp/4001"), // private, and not its connection's IP
            ],
            |_| true,
        );
        assert!(d.due(&p, now).is_none(), "not reported unroutable yet");
        d.unroutable(p);
        let addrs = d.due(&p, now).expect("due");
        assert_eq!(addrs, vec![ma("/ip4/54.116.38.169/tcp/4001"), ma("/ip4/54.116.38.169/udp/4001/quic-v1")]);
        d.unroutable(p);
        assert!(d.due(&p, now + std::time::Duration::from_secs(60)).is_none(), "once an hour");
        assert!(d.due(&p, now + DIAL_BACK_EVERY).is_some());
    }

    #[test]
    fn one_ip_gets_two_dial_backs_an_hour_however_many_peer_ids_it_shows() {
        let mut d = DialBack::default();
        let now = std::time::Instant::now();
        let ma = |s: &str| -> Multiaddr { s.parse().unwrap() };
        let mut dialled = 0;
        for i in 0..10u16 {
            let p = libp2p::PeerId::random();
            d.inbound(p, &ma(&format!("/ip4/203.0.113.9/tcp/{}", 50_000 + i)));
            d.identified(p, &[ma(&format!("/ip4/203.0.113.9/tcp/{}", 4001 + i))], |_| true);
            d.unroutable(p);
            dialled += d.due(&p, now).is_some() as u32;
        }
        assert_eq!(dialled, DIAL_BACKS_PER_IP);
        // The next hour, two more.
        let p = libp2p::PeerId::random();
        d.inbound(p, &ma("/ip4/203.0.113.9/tcp/60000"));
        d.identified(p, &[ma("/ip4/203.0.113.9/tcp/4500")], |_| true);
        d.unroutable(p);
        assert!(d.due(&p, now + DIAL_BACK_EVERY).is_some());
    }

    #[test]
    fn a_relayed_peer_or_one_with_no_usable_address_isnt_dialled_back() {
        let mut d = DialBack::default();
        let now = std::time::Instant::now();
        let ma = |s: &str| -> Multiaddr { s.parse().unwrap() };
        let relayed = libp2p::PeerId::random();
        d.inbound(relayed, &ma(&format!("/ip4/45.79.190.172/tcp/4001/p2p/{}/p2p-circuit", libp2p::PeerId::random())));
        d.identified(relayed, &[ma("/ip4/45.79.190.172/tcp/4001")], |_| true);
        d.unroutable(relayed);
        assert!(d.due(&relayed, now).is_none());
        let private = libp2p::PeerId::random();
        d.inbound(private, &ma("/ip4/10.0.0.5/tcp/50000"));
        d.identified(private, &[ma("/ip4/10.0.0.5/tcp/4001")], openhydra_network::swarm::routable_on_public_network);
        d.unroutable(private);
        assert!(d.due(&private, now).is_none(), "a production bootstrap doesn't dial private addresses");
    }

    #[test]
    fn failures_more_than_an_hour_apart_are_forgotten() {
        let a = libp2p::PeerId::random();
        let t0 = std::time::Instant::now();
        let at = |s| t0 + std::time::Duration::from_secs(s);
        let mut failures = HashMap::new();
        // One blip a day, for days: never three within the hour, so never dropped.
        for day in 0..10u64 {
            assert!(!count_dial_failure(&mut failures, a, at(day * 86_400)), "day {day}");
        }
        // Three within the hour, ten minutes apart from first to last: dropped.
        let t = 20 * 86_400;
        assert!(!count_dial_failure(&mut failures, a, at(t)));
        assert!(!count_dial_failure(&mut failures, a, at(t + 300)));
        assert!(count_dial_failure(&mut failures, a, at(t + 600)));
    }

    #[test]
    fn only_a_dial_that_reached_nobody_drops_the_peer() {
        use libp2p::swarm::{dial_opts::PeerCondition, DialError};
        assert!(!dial_failure_means_unreachable(&DialError::Transport(Vec::new())), "nothing tried says nothing");
        assert!(dial_failure_means_unreachable(&DialError::NoAddresses));
        assert!(!dial_failure_means_unreachable(&DialError::WrongPeerId {
            obtained: libp2p::PeerId::random(),
            endpoint: libp2p::core::ConnectedPoint::Dialer {
                address: "/ip4/1.2.3.4/tcp/4001".parse().unwrap(),
                role_override: libp2p::core::Endpoint::Dialer,
                port_use: libp2p::core::transport::PortUse::New,
            },
        }));
        assert!(!dial_failure_means_unreachable(&DialError::Aborted));
        assert!(!dial_failure_means_unreachable(&DialError::DialPeerConditionFalse(PeerCondition::Disconnected)));
    }

    #[test]
    fn a_multiaddr_flag_that_doesnt_parse_is_an_error() {
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(parse_flag_multi(&args(&["x"]), "--external"), Ok(None));
        let two = parse_flag_multi(&args(&["--external", "/ip4/10.0.0.5/tcp/4001", "--external", "/ip4/10.0.0.6/tcp/4001"]), "--external");
        assert_eq!(two.unwrap().unwrap().len(), 2);
        let typo = parse_flag_multi(&args(&["--external", "/ip4/10.0.0.5/tpc/4001"]), "--external").unwrap_err();
        assert!(typo.contains("--external") && typo.contains("tpc"), "{typo}");
        assert!(parse_flag_multi(&args(&["--external"]), "--external").is_err(), "a missing value");
    }

    #[test]
    fn unknown_flags_and_stray_arguments_are_errors() {
        let args = |v: &[&str]| std::iter::once("openhydra-bootstrap").chain(v.iter().copied()).map(String::from).collect::<Vec<_>>();
        // Everything the bootstrap takes (the production unit's flags among them).
        let all = args(&[
            "--identity", "/opt/openhydra/.libp2p_identity.key",
            "--listen", "/ip4/0.0.0.0/tcp/4001", "--listen", "/ip4/0.0.0.0/udp/4001/quic-v1",
            "--peer", "/ip4/10.0.0.6/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb",
            "--external", "/ip4/10.0.0.5/tcp/4001", "--gossip-mesh-max", "6", "--metrics-bind", "127.0.0.1:9100",
            "--private-network-key-file", "swarm.key", "--allow-peers-file", "peers.txt", "--private-network-quic",
        ]);
        assert_eq!(check_args(&all).as_ref(), Ok(&all), "nothing to split: unchanged");
        assert_eq!(check_args(&args(&[])), Ok(args(&[])));
        // A misspelt key flag must not start an open bootstrap.
        let typo = check_args(&args(&["--private-netwrok-key-file", "swarm.key"])).unwrap_err();
        assert!(typo.contains("--private-netwrok-key-file"), "{typo}");
        assert!(check_args(&args(&["-h"])).is_err());
        assert!(check_args(&args(&["stray"])).is_err(), "a value with no flag");
        assert!(check_args(&args(&["--identity"])).is_err(), "a missing value");
        assert!(check_args(&args(&["--identity", "--private-network-quic"])).is_err(), "a flag isn't a value");
    }

    #[test]
    fn joined_values_are_split_and_single_value_flags_given_twice_are_errors() {
        let args = |v: &[&str]| std::iter::once("openhydra-bootstrap").chain(v.iter().copied()).map(String::from).collect::<Vec<_>>();
        // `--flag=value` is the same as `--flag value`, split on the first `=` only.
        let joined = check_args(&args(&["--identity=/k/id.key", "--listen=/ip4/0.0.0.0/tcp/4001", "--allow-peers-file=/etc/a=b.txt"])).unwrap();
        assert_eq!(joined, args(&["--identity", "/k/id.key", "--listen", "/ip4/0.0.0.0/tcp/4001", "--allow-peers-file", "/etc/a=b.txt"]));
        assert_eq!(parse_flag(&joined, "--allow-peers-file").as_deref(), Some("/etc/a=b.txt"), "parsing reads what was checked");
        assert!(check_args(&args(&["--identity="])).is_err(), "an empty joined value");
        assert!(check_args(&args(&["--private-network-quic=yes"])).unwrap_err().contains("takes no value"));
        assert!(check_args(&args(&["--private-netwrok-key-file=swarm.key"])).unwrap_err().contains("--private-netwrok-key-file"));
        // A second value of a one-value flag was silently ignored; now it is refused, in either form.
        for twice in [
            &["--private-network-key-file", "a.key", "--private-network-key-file", "b.key"][..],
            &["--identity", "a", "--identity=b"][..],
            &["--private-network-quic", "--private-network-quic"][..],
        ] {
            assert!(check_args(&args(twice)).unwrap_err().contains("twice"), "{twice:?}");
        }
        // The repeatable ones stay repeatable.
        let many = args(&["--listen", "/ip4/0.0.0.0/tcp/4001", "--listen=/ip6/::/tcp/4001", "--peer", "/ip4/10.0.0.6/tcp/4001",
            "--peer", "/ip4/10.0.0.7/tcp/4001", "--external", "/ip4/10.0.0.5/tcp/4001", "--external", "/ip4/10.0.0.8/tcp/4001"]);
        let checked = check_args(&many).unwrap();
        assert_eq!(parse_flag_multi(&checked, "--listen").unwrap().unwrap().len(), 2);
    }

    #[test]
    fn the_allowlist_file_is_reread_and_a_bad_read_keeps_the_last_good_set() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("peers.txt");
        let (bootstrap, a, b) = (libp2p::PeerId::random(), libp2p::PeerId::random(), libp2p::PeerId::random());
        std::fs::write(&path, format!("{a}\n")).unwrap();
        let mut file = AllowlistFile::open(path.to_string_lossy().into_owned(), HashSet::from([bootstrap])).unwrap();
        assert_eq!(file.current, HashSet::from([a, bootstrap]), "the --peer bootstraps are always on it");
        assert_eq!(file.check(), AllowlistCheck::Unchanged);
        // Approve b, revoke a: applied once two reads agree.
        std::fs::write(&path, format!("# members\n{b}\n")).unwrap();
        assert_eq!(file.check(), AllowlistCheck::Settling);
        assert_eq!(file.current, HashSet::from([a, bootstrap]), "not yet");
        assert_eq!(file.check(), AllowlistCheck::Changed { added: 1, removed: 1 });
        assert_eq!(file.current, HashSet::from([b, bootstrap]));
        // A file caught half-written (here: truncated) and then completed changes nothing.
        std::fs::write(&path, "").unwrap();
        assert_eq!(file.check(), AllowlistCheck::Settling);
        std::fs::write(&path, format!("{b}\n")).unwrap();
        assert_eq!(file.check(), AllowlistCheck::Unchanged);
        assert_eq!(file.current, HashSet::from([b, bootstrap]));
        // A typo, then a missing file: warned about once each, the last good set kept.
        std::fs::write(&path, "12D3KooWnotapeer\n").unwrap();
        let typo = file.check();
        assert!(matches!(&typo, AllowlistCheck::Failed(e) if e.contains("not a peer id")), "{typo:?}");
        assert_eq!(file.check(), AllowlistCheck::Unchanged, "the same error isn't repeated");
        std::fs::remove_file(&path).unwrap();
        assert!(matches!(file.check(), AllowlistCheck::Failed(_)));
        assert_eq!(file.current, HashSet::from([b, bootstrap]), "never emptied by a bad read");
        // At startup there is no last good set: a file that can't be read is an error.
        assert!(AllowlistFile::open(path.to_string_lossy().into_owned(), HashSet::new()).is_err());
    }

    #[test]
    fn a_key_file_others_can_read_is_refused_and_quic_needs_key_and_allowlist() {
        // Both refused before anything is set, so this process's settings stay untouched.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("swarm.key");
        std::fs::write(&path, openhydra_network::transport::new_private_network_key_file()).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
            let args = vec!["x".to_string(), "--private-network-key-file".into(), path.to_string_lossy().into_owned()];
            let e = set_up_private_network(&args, &[]).err().expect("a 0644 key file is refused");
            assert!(e.contains("chmod 600") && e.contains("--allow-readable-key-file"), "{e}");
            assert!(!e.contains(&std::fs::read_to_string(&path).unwrap().lines().nth(2).unwrap().to_string()), "never the key");
            // Writable by others: refused even with the flag (they could swap the key).
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o646)).unwrap();
            let mut with_flag = args.clone();
            with_flag.push("--allow-readable-key-file".into());
            let e = set_up_private_network(&with_flag, &[]).err().expect("a key file others can write is refused");
            assert!(e.contains("written"), "{e}");
            assert!(openhydra_network::transport::private_network_key().is_none());
        }
        let e = set_up_private_network(&["x".into(), "--private-network-quic".into()], &[]).err().expect("QUIC alone is refused");
        assert!(e.contains("--private-network-key-file") && e.contains("--allow-peers-file"), "{e}");
    }

    /// Adversarial review 29 Nov: circuits were counted per /64 only, so one IPv6 /48 (128
    /// connections allowed by `ip_limits`, 32 circuits each) could hold every circuit of the relay.
    /// A /48 holds MAX_CIRCUITS_PER_SITE now; another site, and IPv4, aren't affected.
    #[test]
    fn one_ipv6_site_holds_at_most_its_share_of_circuits() {
        use super::*;
        use libp2p::relay::RateLimiter;
        let mut ledger = RelayLedger::default();
        let holdings = std::sync::Mutex::new(openhydra_network::relay::NetHoldings::default());
        let mut lim = SiteCircuitsLimiter { table: ledger.sites.clone(), max: MAX_CIRCUITS_PER_SITE };
        let now = web_time::Instant::now();
        let dst = libp2p::PeerId::random();
        // Peers in many /64s of one /48, each opening circuits up to its own /64's cap and the
        // per-peer cap: the site's total stops at its share.
        let mut open = 0;
        'fill: for net in 0..64u16 {
            let addr: Multiaddr = format!("/ip6/2001:db8:7:{net:x}::1/tcp/4001").parse().unwrap();
            let peer = libp2p::PeerId::random();
            ledger.connection_established(peer, false);
            ledger.connection_established(dst, false);
            for _ in 0..BOOTSTRAP_MAX_CIRCUITS_PER_PEER {
                if !lim.try_next(peer, &addr, now) {
                    break 'fill;
                }
                ledger.circuit_accepted(peer, dst);
                ledger.sync(&holdings);
                open += 1;
            }
        }
        assert_eq!(open, MAX_CIRCUITS_PER_SITE);
        assert!(MAX_CIRCUITS_PER_SITE < BOOTSTRAP_MAX_CIRCUITS / 8, "one site can't fill the relay");
        let other: Multiaddr = "/ip6/2001:db8:8::1/tcp/4001".parse().unwrap();
        assert!(lim.try_next(libp2p::PeerId::random(), &other, now), "another /48 has its own");
        let v4: Multiaddr = "/ip4/100.64.0.1/tcp/4001".parse().unwrap();
        assert!(lim.try_next(libp2p::PeerId::random(), &v4, now), "IPv4 isn't counted here");
        // Circuits closing give the site room again.
        let first = ledger.circuits.keys().next().copied().unwrap();
        ledger.circuit_closed(first.0, first.1);
        ledger.sync(&holdings);
        let site_addr: Multiaddr = "/ip6/2001:db8:7:ffff::1/tcp/4001".parse().unwrap();
        assert!(lim.try_next(libp2p::PeerId::random(), &site_addr, now));
    }

    /// The catalogue is built at most every CATALOGUE_REUSE however many ask, its tag kept with it
    /// (a page used to hash the whole list again), on a monotonic clock.
    #[test]
    fn the_catalogue_and_its_tag_are_reused_between_builds() {
        use super::*;
        use openhydra_network::registry_proto::{catalogue_tag, CatalogueEntry};
        let mut cache = None;
        let builds = std::cell::Cell::new(0);
        let list = |n: u32| (0..n).map(|i| CatalogueEntry { model_id: format!("m{i}"), providers: 1 }).collect::<Vec<_>>();
        let t0 = std::time::Instant::now();
        let c = CatalogueCache::current(&mut cache, t0, || { builds.set(builds.get() + 1); list(3) });
        assert_eq!(c.tag, catalogue_tag(&list(3)));
        for i in 0..100 {
            let c = CatalogueCache::current(&mut cache, t0 + Duration::from_millis(i * 40), || { builds.set(builds.get() + 1); list(4) });
            assert_eq!(c.entries.len(), 3);
        }
        assert_eq!(builds.get(), 1, "one build, one tag, for every page in the window");
        let c = CatalogueCache::current(&mut cache, t0 + CATALOGUE_REUSE, || { builds.set(builds.get() + 1); list(4) });
        assert_eq!((c.entries.len(), builds.get()), (4, 2));
        assert_eq!(c.tag, catalogue_tag(&list(4)));
    }

    /// Catalogue queries are rate-limited per peer (nothing bounded them), the table of peers stays
    /// bounded, and a refused query is answered as a bootstrap without the catalogue answers.
    #[test]
    fn catalogue_queries_are_rate_limited_per_peer() {
        use super::*;
        let mut rate = CatalogueRate::default();
        let t0 = std::time::Instant::now();
        let p = libp2p::PeerId::random();
        for _ in 0..CATALOGUE_QUERY_BURST as usize {
            assert!(rate.allow(p, t0));
        }
        assert!(!rate.allow(p, t0), "over its burst");
        assert!(rate.allow(libp2p::PeerId::random(), t0), "another peer has its own");
        assert!(rate.allow(p, t0 + CATALOGUE_QUERY_EVERY), "one per 3 s after");
        assert!(!rate.allow(p, t0 + CATALOGUE_QUERY_EVERY));
        for i in 0..(MAX_CATALOGUE_PEERS + 100) {
            rate.allow(libp2p::PeerId::random(), t0 + Duration::from_millis(i as u64));
        }
        assert!(rate.buckets.len() <= MAX_CATALOGUE_PEERS);
    }

    fn served(registry: &mut openhydra_network::registry::ProviderRegistry, model: &str, now_ms: u64) {
        let p = libp2p::PeerId::random();
        let rec = openhydra_network::types::PeerRecord {
            peer_id: format!("oh-{p}"),
            model_id: model.into(),
            libp2p_peer_id: p.to_base58(),
            updated_unix_ms: now_ms,
            ..Default::default()
        };
        assert!(registry.insert_from(rec, now_ms, "198.51.100.1"));
    }

    /// The reply as a consumer reads it: through the codec, as the loop sends it.
    fn over_the_wire(reply: RegistryReply) -> RegistryReply {
        use libp2p::request_response::Codec;
        use openhydra_network::registry_proto::{RegistryCodec, REGISTRY_PROTOCOL};
        futures::executor::block_on(async {
            let mut buf = Vec::new();
            RegistryCodec.write_response(&REGISTRY_PROTOCOL, &mut buf, reply).await.unwrap();
            let mut io: &[u8] = &buf;
            RegistryCodec.read_response(&REGISTRY_PROTOCOL, &mut io).await.unwrap()
        })
    }

    /// Review F53: in-use redials to a peer bootstrap back off (1 s, 2 s, 4 s ... a minute), and start
    /// over once it connects.
    #[test]
    fn in_use_redials_back_off() {
        use super::*;
        let mut r = RedialBackoff::default();
        let p = libp2p::PeerId::random();
        let t = std::time::Instant::now();
        assert!(r.allow(p, t));
        assert!(!r.allow(p, t + Duration::from_millis(500)));
        assert!(r.allow(p, t + Duration::from_millis(1100)));
        assert!(!r.allow(p, t + Duration::from_millis(2500)), "2 s after the second");
        assert!(r.allow(p, t + Duration::from_millis(3200)));
        let mut last = t + Duration::from_millis(3200);
        for _ in 0..10 {
            last += Duration::from_secs(61);
            assert!(r.allow(p, last), "never longer than a minute");
        }
        r.connected(&p);
        assert!(r.allow(p, last + Duration::from_millis(1)));
        assert!(r.allow(libp2p::PeerId::random(), t), "per peer");
    }

    /// Private swarms (2 Dec 2026, on its own protocol since the fix plan): the bootstrap keeps a
    /// sealed blob only from its own uploader, answers it by tag, limits uploads per peer (telling
    /// when to come back), pages what was uploaded to it only to a peer bootstrap, and takes no
    /// enrollments; every answer says what it did.
    #[test]
    fn swarm_blobs_are_kept_answered_and_shared_only_as_they_should_be() {
        use super::*;
        use openhydra_network::swarm_blob::{generate_swarm_secret, seal_blob, swarm_keys, KIND_ADVERT};
        use openhydra_network::swarm_proto::SwarmStatus;
        let wire = |r: SwarmReply| -> SwarmReply { serde_json::from_slice(&serde_json::to_vec(&r).unwrap()).unwrap() };
        let now_ms = super::now_ms();
        let now = std::time::Instant::now();
        let keys = swarm_keys(&generate_swarm_secret(), 1, &"ab".repeat(32));
        let (member, stranger, peer_boot) = (libp2p::PeerId::random(), libp2p::PeerId::random(), libp2p::PeerId::random());
        let blob = seal_blob(&keys, KIND_ADVERT, &member, now_ms, b"advert").unwrap();
        let put = || SwarmRequest::Put { blob: blob.clone() };
        let mut a = SwarmAnswers::new();
        // Someone else uploading the member's blob: not kept.
        let r = wire(a.answer(stranger, false, "n2", put(), now, now_ms));
        assert_eq!((r.status, r.message.as_str()), (SwarmStatus::Refused, "not the uploader"));
        let r = wire(a.answer(member, false, "n1", put(), now, now_ms));
        assert_eq!(r.status, SwarmStatus::Ok);
        let get = SwarmRequest::Get { tags: vec![keys.tag.clone()], uploaders: vec![], after: None };
        let r = wire(a.answer(stranger, false, "n2", get, now, now_ms));
        assert_eq!((r.status, r.blobs), (SwarmStatus::Ok, vec![blob.clone()]));
        // Uploads past the burst: told when to come back.
        let mut last = None;
        for i in 0..(SWARM_PUT_BURST as u64 + 1) {
            let b = seal_blob(&keys, KIND_ADVERT, &member, now_ms + 1 + i, b"advert").unwrap();
            last = Some(a.answer(member, false, "n1", SwarmRequest::Put { blob: b }, now, now_ms));
        }
        let last = last.unwrap();
        assert_eq!((last.status, last.message.as_str()), (SwarmStatus::Refused, "rate"));
        assert!(last.retry_after_s.is_some());
        // The sync: only to a peer bootstrap, and it carries the uploader's network.
        let sync = || SwarmRequest::Sync { after: None };
        assert_eq!(a.answer(stranger, false, "n2", sync(), now, now_ms).status, SwarmStatus::NotHere);
        let page = wire(a.answer(peer_boot, true, "n3", sync(), now, now_ms)).sync.unwrap();
        assert_eq!(page.items.len(), 1);
        assert_eq!(page.items[0].network, "n1");
        assert!(!page.cursor.more);
        // Asked again from where it got to: nothing new.
        assert!(a.answer(peer_boot, true, "n3", SwarmRequest::Sync { after: Some(page.cursor) }, now, now_ms).sync.unwrap().items.is_empty());
    }

    /// 1 Dec 2026: a page of the registry goes only to a configured peer bootstrap, after the
    /// warm-up (a restarted registry is partial, and the asker drops copies a complete pass doesn't
    /// hold); anyone else is answered as a bootstrap without the query answers.
    #[test]
    fn sync_pages_go_only_to_peer_bootstraps_and_wait_for_the_warm_up() {
        use super::*;
        use openhydra_network::registry_proto::{RegistryQuery, SyncQuery};
        let mut registry = openhydra_network::registry::ProviderRegistry::new(REGISTRY_TTL_MS);
        let now_ms = super::now_ms();
        served(&mut registry, "llama3", now_ms);
        let t0 = std::time::Instant::now();
        let mut answers = RegistryAnswers::new(t0, CATALOGUE_WARM_UP);
        let sync = RegistryQuery { sync: Some(SyncQuery::default()), ..Default::default() };
        let anyone = libp2p::PeerId::random();
        let warm = t0 + CATALOGUE_WARM_UP;
        let r = over_the_wire(answers.answer(&registry, anyone, false, &sync, warm, now_ms));
        assert!(r.sync.is_none() && r.records.is_empty() && r.catalogue.is_none() && r.retry_after_s.is_none(), "{r:?}");
        let peer = libp2p::PeerId::random();
        let r = over_the_wire(answers.answer(&registry, peer, true, &sync, t0 + Duration::from_secs(10), now_ms));
        assert!(r.sync.is_none());
        assert_eq!(r.retry_after_s, Some((CATALOGUE_WARM_UP - Duration::from_secs(10)).as_secs() as u32));
        let r = over_the_wire(answers.answer(&registry, peer, true, &sync, warm, now_ms));
        let page = r.sync.expect("a page for a peer bootstrap");
        assert_eq!(page.items.len(), 1);
        assert_eq!(page.items[0].record.model_id, "llama3");
        assert_eq!(answers.sync_pages, 1);
    }

    /// Second adversarial review, 29 Nov: a catalogue query over its rate was answered exactly as a
    /// bootstrap without a catalogue answers, and a just-restarted bootstrap served its partial
    /// catalogue. The handler the loop calls answers both with `retry_after_s` and no catalogue;
    /// a model lookup is answered throughout.
    #[test]
    fn the_registry_handler_says_when_to_come_back() {
        use super::*;
        use openhydra_network::registry_proto::{CatalogueQuery, RegistryQuery};
        let mut registry = openhydra_network::registry::ProviderRegistry::new(REGISTRY_TTL_MS);
        let now_ms = super::now_ms();
        served(&mut registry, "llama3", now_ms);
        let t0 = std::time::Instant::now();
        let mut answers = RegistryAnswers::new(t0, CATALOGUE_WARM_UP);
        let consumer = libp2p::PeerId::random();
        let cat = RegistryQuery { model_id: String::new(), catalogue: Some(CatalogueQuery::default()), ..Default::default() };
        let lookup = RegistryQuery { model_id: "llama3".into(), catalogue: None, ..Default::default() };
        // Just started: come back when the warm-up is over; the model lookup is answered.
        let r = over_the_wire(answers.answer(&registry, consumer, false, &cat, t0 + Duration::from_secs(10), now_ms));
        assert!(r.catalogue.is_none() && r.records.is_empty());
        assert_eq!(r.retry_after_s, Some((CATALOGUE_WARM_UP - Duration::from_secs(10)).as_secs() as u32));
        let r = over_the_wire(answers.answer(&registry, consumer, false, &lookup, t0 + Duration::from_secs(10), now_ms));
        assert_eq!(r.records.len(), 1);
        assert_eq!(r.retry_after_s, None);
        assert_eq!(answers.warming, 1);
        // Warm: pages, up to the burst (the warm-up took no token)...
        let warm = t0 + CATALOGUE_WARM_UP;
        for _ in 0..CATALOGUE_QUERY_BURST as usize {
            let r = over_the_wire(answers.answer(&registry, consumer, false, &cat, warm, now_ms));
            assert_eq!(r.catalogue.expect("a page").entries.len(), 1);
            assert_eq!(r.retry_after_s, None);
        }
        // ...then the time to its next token, not "no catalogue here".
        let r = over_the_wire(answers.answer(&registry, consumer, false, &cat, warm, now_ms));
        assert!(r.catalogue.is_none());
        assert_eq!(r.retry_after_s, Some(CATALOGUE_QUERY_EVERY.as_secs() as u32));
        let r = over_the_wire(answers.answer(&registry, consumer, false, &cat, warm + Duration::from_millis(2_500), now_ms));
        assert_eq!(r.retry_after_s, Some(1), "half a second left: rounded up, never 0");
        assert_eq!((answers.queries, answers.refused), (CATALOGUE_QUERY_BURST as u64, 2));
        assert!(over_the_wire(answers.answer(&registry, consumer, false, &cat, warm + CATALOGUE_QUERY_EVERY, now_ms)).catalogue.is_some());
    }

    /// The gossip handler's ingress-caps path (`gossip_ingress`): handed on by one of our
    /// bootstraps (`configured_peers`), a new author is charged nothing; by any other peer, it is
    /// charged to that forwarder's network (two forwarders from one address share it).
    #[test]
    fn gossip_ingress_trusts_our_bootstraps_and_charges_other_forwarders_by_network() {
        use super::*;
        let now = super::now_ms();
        let mut ingress = openhydra_network::ingress_caps::IngressCaps::with_probation();
        let mut moved = MovedConns::default();
        let boot = libp2p::PeerId::random();
        let configured: std::collections::HashSet<libp2p::PeerId> = [boot].into();
        let conn = libp2p::swarm::ConnectionId::new_unchecked;
        let t = std::time::Instant::now();
        moved.established(conn(1), boot, "198.51.100.1".parse().unwrap(), t);
        let (f1, f2) = (libp2p::PeerId::random(), libp2p::PeerId::random());
        moved.established(conn(2), f1, "203.0.113.5".parse().unwrap(), t);
        moved.established(conn(3), f2, "203.0.113.5".parse().unwrap(), t);
        let announce = |a: &libp2p::PeerId| serde_json::json!({
            "type": openhydra_network::event_loop::PROVIDER_ANNOUNCE_TYPE,
            "record": { "libp2p_peer_id": a.to_base58(), "model_id": "m" },
        });
        for _ in 0..200 {
            let a = libp2p::PeerId::random();
            assert_eq!(gossip_ingress(&mut ingress, &moved, &a, &boot, &configured, Some(&announce(&a)), now), Ok(()), "from a bootstrap");
        }
        let per_forwarder = openhydra_network::ingress_caps::UNTRUSTED_NEW_PER_FORWARDER_BURST as usize;
        let mut passed = 0;
        for i in 0..2 * per_forwarder {
            let a = libp2p::PeerId::random();
            let via = if i % 2 == 0 { &f1 } else { &f2 };
            passed += gossip_ingress(&mut ingress, &moved, &a, via, &configured, Some(&announce(&a)), now).is_ok() as usize;
        }
        assert_eq!(passed, per_forwarder, "two forwarders on one address share its bucket");
        // A forwarder reached only through a relay has a bucket of its own (keyed by its peer id).
        let relayed = libp2p::PeerId::random();
        let a = libp2p::PeerId::random();
        assert_eq!(gossip_ingress(&mut ingress, &moved, &a, &relayed, &configured, Some(&announce(&a)), now), Ok(()));
    }

    #[test]
    fn the_state_directory_comes_from_the_flag_or_systemd() {
        use super::*;
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(state_dir(&args(&["x", "--state-dir", "/srv/oh"])), Some(PathBuf::from("/srv/oh")));
        // ($STATE_DIRECTORY is read when the flag is absent; not set in tests, so nothing.)
        if std::env::var_os("STATE_DIRECTORY").is_none() {
            assert_eq!(state_dir(&args(&["x"])), None);
        }
        assert!(check_args(&args(&["x", "--state-dir=/srv/oh"])).is_ok());
    }
}

/// The bootstrap's identify configuration. Its interval is the agent's, longer than the bootstrap's
/// 300 s idle timeout (adversarial review 30 Nov: at identify's default 5 min, its stream restarted
/// the idle timer before it ran out, so a peer that connected and then did nothing was held for
/// good).
fn bootstrap_identify_config(public: libp2p::identity::PublicKey) -> identify::Config {
    identify::Config::new("openhydra/0.1.0".to_string(), public)
        .with_push_listen_addr_updates(true)
        .with_interval(openhydra_network::swarm::IDENTIFY_INTERVAL)
        // No address cache: dials use only what Kademlia admitted (see the peer node's).
        .with_cache_size(0)
}

#[cfg(test)]
mod identify_interval_tests {
    #[test]
    fn the_bootstrap_identifies_less_often_than_its_connections_may_stay_idle() {
        let cfg = super::bootstrap_identify_config(libp2p::identity::Keypair::generate_ed25519().public());
        assert_eq!(cfg.interval, openhydra_network::swarm::IDENTIFY_INTERVAL);
        assert!(cfg.interval > std::time::Duration::from_secs(300));
    }
}
