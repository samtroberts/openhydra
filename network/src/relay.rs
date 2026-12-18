//! Circuit Relay v2 helpers.
//!
//! libp2p's Circuit Relay v2 is fundamentally different from OpenHydra's
//! broken Python relay: the NATted peer opens an *outbound* connection to
//! the relay and holds it open (a "reservation"). Other peers reach the
//! NATted peer by connecting *through* the relay on that same connection.
//!
//! This module provides helpers for building relay multiaddrs and managing
//! relay reservations.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use libp2p::{Multiaddr, PeerId};

/// Build a relay circuit multiaddr for reaching a peer through a relay.
///
/// Format: `<relay_addr>/p2p/<relay_peer_id>/p2p-circuit/p2p/<target_peer_id>`
///
/// This is the address a coordinator would use to connect to a NATted peer.
pub fn relay_circuit_addr(
    relay_addr: &Multiaddr,
    relay_peer_id: &PeerId,
    target_peer_id: &PeerId,
) -> Multiaddr {
    relay_addr.clone()
        .with(libp2p::multiaddr::Protocol::P2p(*relay_peer_id))
        .with(libp2p::multiaddr::Protocol::P2pCircuit)
        .with(libp2p::multiaddr::Protocol::P2p(*target_peer_id))
}

/// Build a relay reservation address (what the NATted peer listens on).
///
/// Format: `<relay_addr>/p2p/<relay_peer_id>/p2p-circuit`
pub fn relay_reservation_addr(
    relay_addr: &Multiaddr,
    relay_peer_id: &PeerId,
) -> Multiaddr {
    relay_addr.clone()
        .with(libp2p::multiaddr::Protocol::P2p(*relay_peer_id))
        .with(libp2p::multiaddr::Protocol::P2pCircuit)
}

/// Known bootstrap relay servers (production nodes: 3 Linodes + netcup DE).
pub const BOOTSTRAP_RELAYS: &[&str] = &[
    // US (Dallas) — IPv4 (keep for legacy nodes)
    "/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb",
    // EU (London) — IPv4 (keep for legacy nodes)
    "/ip4/172.105.69.49/tcp/4001/p2p/12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT",
    // AP (Singapore) — IPv4 (keep for legacy nodes)
    "/ip4/172.104.164.98/tcp/4001/p2p/12D3KooWPgqZBgLZ1f94AQ7sbeyEz5UJ4jiT4d3zuQp2t61VLPZo",
    // DE (netcup) — IPv4. 4th bootstrap since 2026-06-15; added to the relay pool
    // 2026-08-28 so peers actually reserve/relay through it (was mesh-only before).
    "/ip4/85.209.48.209/tcp/4001/p2p/12D3KooWHNQ9nMedT3ZaMjj4xX7Mf4dxmTZ3cAX3tnJfyERV9Bua",
    // US (Dallas) — IPv6
    "/ip6/2600:3c03::2000:68ff:fe81:55b0/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb",
    // EU (London) — IPv6
    "/ip6/2a01:7e01::2000:84ff:fec5:4520/tcp/4001/p2p/12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT",
    // AP (Singapore) — IPv6
    "/ip6/2400:8901::2000:86ff:fe58:6d39/tcp/4001/p2p/12D3KooWPgqZBgLZ1f94AQ7sbeyEz5UJ4jiT4d3zuQp2t61VLPZo",
    // DE (netcup) — IPv6
    "/ip6/2a03:4000:41:ed1:384a:c3ff:fef1:2c58/tcp/4001/p2p/12D3KooWHNQ9nMedT3ZaMjj4xX7Mf4dxmTZ3cAX3tnJfyERV9Bua",
];

/// The bootstraps a node starts from when it was given none (SL5): OpenHydra's own, the production
/// relays above, on the public network; none for a private deployment (`--public-relays off`). Without
/// one, a fresh CLI install's Kademlia never bootstraps ("No known peers") and it only finds the
/// network once a relay connection brings it in (measured: ~30 s, against ~9 s with a bootstrap).
pub fn default_bootstraps(public: PublicRelays) -> Vec<String> {
    if public == PublicRelays::Off {
        Vec::new()
    } else {
        openhydra_bootstrap_addrs()
    }
}

/// OpenHydra's bootstraps now, each `/…/p2p/<id>`: the signed list's when this process has one
/// ([`crate::bootstrap_list::set_signed`]: added and removed ones take effect without a release),
/// else the ones built into this release ([`BOOTSTRAP_RELAYS`]).
pub fn openhydra_bootstrap_addrs() -> Vec<String> {
    match crate::bootstrap_list::signed() {
        Some(list) => list.addrs(),
        None => BOOTSTRAP_RELAYS.iter().map(|s| s.to_string()).collect(),
    }
}

/// The IP addresses of OpenHydra's bootstraps: the built-in ones ([`BOOTSTRAP_RELAY_IPS`]), those
/// of the signed list in use, and those of a list known only to keep away from
/// ([`crate::bootstrap_list::set_fence_only`]). A bootstrap the list dropped still counts as
/// OpenHydra's here: what this decides (a private deployment never contacts one; a connection
/// through one isn't direct) should err that way.
pub fn openhydra_bootstrap_ips() -> Vec<std::net::IpAddr> {
    bootstrap_ips_from(&[crate::bootstrap_list::signed_ips(), crate::bootstrap_list::fence_only_ips()])
}

/// [`openhydra_bootstrap_ips`] with the lists' IP sets given (tests give their own).
pub(crate) fn bootstrap_ips_from(lists: &[Option<&std::collections::HashSet<std::net::IpAddr>>]) -> Vec<std::net::IpAddr> {
    let mut out: Vec<std::net::IpAddr> = BOOTSTRAP_RELAY_IPS.iter().filter_map(|ip| ip.parse().ok()).collect();
    let mut extra: Vec<std::net::IpAddr> = lists.iter().flatten().flat_map(|set| set.iter().copied()).filter(|ip| !out.contains(ip)).collect();
    extra.sort();
    extra.dedup();
    out.extend(extra);
    out
}

/// IP addresses of the production bootstrap relay servers.
/// Used by the event loop to detect when a ConnectionEstablished endpoint
/// routes through a relay's IP — such connections should NOT be classified
/// as "direct" even if the multiaddr doesn't contain `/p2p-circuit/`.
pub const BOOTSTRAP_RELAY_IPS: &[&str] = &[
    "45.79.190.172",   // US (Dallas) IPv4
    "172.105.69.49",   // EU (London) IPv4
    "172.104.164.98",  // AP (Singapore) IPv4
    "85.209.48.209",   // DE (netcup) IPv4
    "2600:3c03::2000:68ff:fe81:55b0",   // US (Dallas) IPv6
    "2a01:7e01::2000:84ff:fec5:4520",   // EU (London) IPv6
    "2400:8901::2000:86ff:fe58:6d39",   // AP (Singapore) IPv6
    "2a03:4000:41:ed1:384a:c3ff:fef1:2c58",   // DE (netcup) IPv6
];

/// Whether a node relays through the production relays ([`BOOTSTRAP_RELAYS`]) as well as its own
/// bootstraps (every OpenHydra bootstrap runs a relay server).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PublicRelays {
    /// Decide from the bootstraps: none configured, or any of them a production relay, means the
    /// public network (production relays too); bootstraps that are all its own mean a private
    /// deployment (only those, so it never contacts production).
    #[default]
    Auto,
    /// Always add the production relays.
    On,
    /// Never: relay only through the configured bootstraps.
    Off,
}

impl PublicRelays {
    /// `auto`, `on` or `off`.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "on" => Some(Self::On),
            "off" => Some(Self::Off),
            _ => None,
        }
    }
}

static NO_OPENHYDRA_RELAYS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Never use OpenHydra's own relays as a circuit relay hop, for every node this process starts from
/// now on (`--no-openhydra-relays`): no reservation on them, no dial through them. Unlike
/// `--public-relays off` the node stays on the public network: it still dials OpenHydra's bootstraps
/// directly, finds peers and announces through them. Process-wide, like [`crate::node::disable_mdns`].
pub fn disable_openhydra_relays() {
    NO_OPENHYDRA_RELAYS.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Whether [`disable_openhydra_relays`] was called.
pub fn openhydra_relays_disabled() -> bool {
    NO_OPENHYDRA_RELAYS.load(std::sync::atomic::Ordering::SeqCst)
}

/// Whether `addr` goes through one of `relays` as its circuit relay hop (`…/p2p/<relay>/p2p-circuit…`).
/// A direct address of the relay itself (no `/p2p-circuit` after its id) doesn't.
pub fn relay_hop_in(addr: &Multiaddr, relays: &[PeerId]) -> bool {
    let mut last: Option<PeerId> = None;
    for p in addr.iter() {
        match p {
            libp2p::multiaddr::Protocol::P2p(id) => last = Some(id),
            libp2p::multiaddr::Protocol::P2pCircuit if last.is_some_and(|id| relays.contains(&id)) => return true,
            _ => {}
        }
    }
    false
}

/// Which relays a node holds a reservation on (bootstrap scaling plan, phase 2: "policy B").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReservePolicy {
    /// Only once it shares models (its first announce), and on two relays: a reservation is how
    /// others reach a node behind NAT, and a node that only uses the network never needs to be
    /// reached (it opens every connection and stream itself). Measured with a prototype (612
    /// users): 47–73 reservations per bootstrap instead of 612, 36% less memory, and no lost
    /// requests when a bootstrap stopped or the network was cut.
    #[default]
    WhenSharing,
    /// On every relay, from the start: 0.3.25 and before, and the probe, which checks each relay.
    AllRelays,
}

impl ReservePolicy {
    /// `sharing` or `all`.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sharing" => Some(Self::WhenSharing),
            "all" => Some(Self::AllRelays),
            _ => None,
        }
    }
}

/// The relays a node reserves on and dials others through, each `/…/p2p/<relay id>`: its
/// bootstraps, plus the production relays when `public` says so (see [`PublicRelays`]).
pub fn relay_addrs(bootstraps: &[(PeerId, Multiaddr)], public: PublicRelays) -> Vec<Multiaddr> {
    let mut out: Vec<Multiaddr> = Vec::new();
    if uses_public_network(bootstraps, public) {
        out.extend(openhydra_bootstrap_addrs().iter().filter_map(|s| s.parse::<Multiaddr>().ok()));
    }
    for (pid, addr) in bootstraps {
        let with_id = if addr.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::P2p(_))) {
            addr.clone()
        } else {
            addr.clone().with(libp2p::multiaddr::Protocol::P2p(*pid))
        };
        if !out.contains(&with_id) {
            out.push(with_id);
        }
    }
    out
}

/// Whether a node with these bootstraps, in this mode, joins through OpenHydra's public network (its
/// production relays): `On`; never `Off`; `Auto` when it has no bootstraps or one of them is
/// OpenHydra's.
pub fn uses_public_network(bootstraps: &[(PeerId, Multiaddr)], public: PublicRelays) -> bool {
    match public {
        PublicRelays::On => true,
        PublicRelays::Off => false,
        PublicRelays::Auto => {
            let production = bootstrap_relay_peer_ids();
            bootstraps.is_empty() || bootstraps.iter().any(|(pid, _)| production.contains(pid))
        }
    }
}

/// A private deployment's bootstraps (`--public-relays off`): `bootstraps` without OpenHydra's own
/// (by peer id), which it must not contact (review 2026-10-14, M1: a user who once added
/// bootstrap-us by hand kept joining through it). Returns those kept and those dropped.
pub fn without_public_bootstraps(bootstraps: Vec<(PeerId, Multiaddr)>) -> (Vec<(PeerId, Multiaddr)>, Vec<(PeerId, Multiaddr)>) {
    without_bootstraps_in(bootstraps, &openhydra_bootstrap_peer_ids_to_avoid())
}

/// Bootstrap peers with their addresses.
type PeerAddrs = Vec<(PeerId, Multiaddr)>;

/// [`without_public_bootstraps`] against a given set of OpenHydra's peer ids (tests give their own).
pub(crate) fn without_bootstraps_in(bootstraps: PeerAddrs, production: &[PeerId]) -> (PeerAddrs, PeerAddrs) {
    bootstraps.into_iter().partition(|(pid, _)| !production.contains(pid))
}

/// The relay peer ids in a relay list (each address's `/p2p/` component).
pub fn relay_peer_ids(relays: &[Multiaddr]) -> Vec<PeerId> {
    relays
        .iter()
        .filter_map(|ma| ma.iter().find_map(|p| match p {
            libp2p::multiaddr::Protocol::P2p(pid) => Some(pid),
            _ => None,
        }))
        .collect()
}

/// Check if an IP string matches a known bootstrap relay server.
/// The built-in ones, the signed list's and a fence-only list's
/// ([`crate::bootstrap_list::set_fence_only`]); the lists' IPs are worked out once, when each is set.
pub fn is_bootstrap_relay_ip(ip: &str) -> bool {
    ip_in_lists(ip, &[crate::bootstrap_list::signed_ips(), crate::bootstrap_list::fence_only_ips()])
}

/// [`is_bootstrap_relay_ip`] with the lists' IP sets given (tests give their own).
pub(crate) fn ip_in_lists(ip: &str, lists: &[Option<&std::collections::HashSet<std::net::IpAddr>>]) -> bool {
    BOOTSTRAP_RELAY_IPS.contains(&ip)
        || (lists.iter().any(Option::is_some) && ip.parse::<std::net::IpAddr>().is_ok_and(|ip| lists.iter().flatten().any(|set| set.contains(&ip))))
}

/// The relay peer ids embedded in `BOOTSTRAP_RELAYS` — the always-trusted relay
/// hops, regardless of runtime `--bootstrap` config (D-S5) — and those of the signed bootstrap
/// list in use ([`crate::bootstrap_list`]). A built-in one the list dropped still counts as
/// OpenHydra's here (fenced out of a private deployment, never a private network's identity).
pub fn bootstrap_relay_peer_ids() -> Vec<PeerId> {
    bootstrap_peer_ids_from(&[crate::bootstrap_list::signed()])
}

/// [`bootstrap_relay_peer_ids`] and the peer ids of a list known only to keep away from
/// ([`crate::bootstrap_list::set_fence_only`]): what the fence, and the bootstraps a private
/// deployment drops, go by. Not what decides whether a node is on the public network or which relays
/// are production ones ([`uses_public_network`] and the like keep [`bootstrap_relay_peer_ids`]): a
/// private deployment only knows these to keep away from them.
pub fn openhydra_bootstrap_peer_ids_to_avoid() -> Vec<PeerId> {
    bootstrap_peer_ids_from(&[crate::bootstrap_list::signed(), crate::bootstrap_list::fence_only()])
}

/// The built-in bootstraps' peer ids and those of `lists` (tests give their own).
pub(crate) fn bootstrap_peer_ids_from(lists: &[Option<&crate::bootstrap_list::BootstrapList>]) -> Vec<PeerId> {
    use libp2p::multiaddr::Protocol;
    let mut out: Vec<PeerId> = BOOTSTRAP_RELAYS
        .iter()
        .filter_map(|s| s.parse::<Multiaddr>().ok())
        .filter_map(|ma| {
            ma.iter().find_map(|p| match p {
                Protocol::P2p(pid) => Some(pid),
                _ => None,
            })
        })
        .collect();
    for list in lists.iter().flatten() {
        for pid in list.peer_ids() {
            if !out.contains(&pid) {
                out.push(pid);
            }
        }
    }
    out
}

/// Which network a node is on, as it tells its peers in identify (`net=…` in its agent version):
/// `public` for OpenHydra's public network; for a private deployment, `private-` and a hash of its
/// bootstraps' peer ids, so two deployments, or a deployment and the public network, on one LAN can
/// tell each other apart (review 2026-10-29: a LAN dial joined them, and their gossip with them).
pub fn network_id(bootstraps: &[(PeerId, Multiaddr)], public_network: bool) -> String {
    network_id_named(bootstraps, public_network, NETWORK_NAME.get().map(String::as_str))
}

/// [`network_id`], with the deployment's own name for its network if it gave one.
fn network_id_named(bootstraps: &[(PeerId, Multiaddr)], public_network: bool, name: Option<&str>) -> String {
    use sha2::{Digest, Sha256};
    if public_network {
        return "public".into();
    }
    if let Some(name) = name {
        // Its own prefix, so a name can't equal another deployment's hash id.
        return format!("private-name-{name}");
    }
    let mut ids: Vec<String> = bootstraps.iter().map(|(p, _)| p.to_base58()).collect();
    ids.sort();
    ids.dedup();
    let digest = Sha256::digest(ids.join(",").as_bytes());
    format!("private-{}", &hex::encode(digest)[..16])
}

/// A private deployment's own name for its network (see [`set_network_name`]).
static NETWORK_NAME: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Name this process's private network, instead of identifying it by its bootstraps (the default,
/// [`network_id`]): nodes of one deployment given different subsets of its bootstraps otherwise
/// count as different networks and won't join up on a LAN. Process-wide and set once, before any
/// node starts; has no effect on OpenHydra's public network. A name is 1–64 letters, digits, `.`,
/// `_` or `-`.
pub fn set_network_name(name: &str) -> Result<(), String> {
    if !valid_network_name(name) {
        return Err(format!("network name {name:?}: use 1–64 letters, digits, '.', '_' or '-'"));
    }
    match NETWORK_NAME.set(name.to_string()) {
        Ok(()) => Ok(()),
        Err(_) if NETWORK_NAME.get().map(String::as_str) == Some(name) => Ok(()),
        Err(_) => Err("the network name is already set".into()),
    }
}

/// A private network's name as [`set_network_name`] accepts it: 1–64 letters, digits, `.`, `_`, `-`.
pub fn valid_network_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 64 && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// The network id in a peer's identify agent version (see [`network_id`]); a node that doesn't say
/// (older versions) is on the public network as far as we can tell.
pub fn remote_network_id(agent_version: &str) -> &str {
    agent_version.split_whitespace().find_map(|w| w.strip_prefix("net=")).unwrap_or("public")
}

/// The relays this node trusts as a circuit's relay hop, each with the transport addresses it is
/// known at (review 2026-10-29: trusting the relay's peer id alone let anyone advertise
/// `/ip4/<victim>/tcp/<port>/p2p/<trusted relay>/p2p-circuit`, so every querier dialled the victim).
/// Known addresses come from the configured bootstraps and relays, and from the relay's own
/// identify (its claims about itself are trusted, as the relay is; global ones only on the public
/// network, as identify also sends loopback and private ones).
#[derive(Debug, Clone, Default)]
pub struct TrustedRelays {
    addrs: std::collections::HashMap<PeerId, std::collections::HashSet<Multiaddr>>,
}

/// An address's host (an IP, or a DNS name compared as written) and its TCP or UDP port.
fn host_port(addr: &Multiaddr) -> Option<(String, u16)> {
    use libp2p::multiaddr::Protocol;
    let mut it = addr.iter();
    let host = match it.next()? {
        Protocol::Ip4(ip) => ip.to_string(),
        Protocol::Ip6(ip) => ip.to_string(),
        Protocol::Dns(n) | Protocol::Dns4(n) | Protocol::Dns6(n) => n.trim_end_matches('.').to_ascii_lowercase(),
        _ => return None,
    };
    let port = match it.next()? {
        Protocol::Tcp(p) | Protocol::Udp(p) => p,
        _ => return None,
    };
    Some((host, port))
}

/// `addr` split at its first `/p2p/<id>`: the transport part before it, and the id.
fn split_at_peer_id(addr: &Multiaddr) -> Option<(Multiaddr, PeerId)> {
    use libp2p::multiaddr::Protocol;
    let mut transport = Multiaddr::empty();
    for p in addr.iter() {
        match p {
            Protocol::P2p(pid) => return Some((transport, pid)),
            Protocol::P2pCircuit => return None,
            other => transport.push(other),
        }
    }
    None
}

impl TrustedRelays {
    /// Trust the relay named by `addr`'s `/p2p/<id>`, at the address before it.
    pub fn add(&mut self, addr: &Multiaddr) {
        if let Some((transport, pid)) = split_at_peer_id(addr) {
            self.add_for(pid, transport);
        }
    }

    /// Trust relay `pid`, at `transport` (an address without `/p2p`; a trailing one is dropped).
    pub fn add_for(&mut self, pid: PeerId, transport: Multiaddr) {
        let transport = match split_at_peer_id(&transport) {
            Some((t, p)) if p == pid => t,
            Some(_) => return,
            None => transport,
        };
        let known = self.addrs.entry(pid).or_default();
        if !transport.is_empty() {
            known.insert(transport);
        }
    }

    /// Whether `pid` is a trusted relay at all.
    pub fn contains_peer(&self, pid: &PeerId) -> bool {
        self.addrs.contains_key(pid)
    }

    /// Whether relay `pid` is known at `transport`: that address exactly, or the same host and port
    /// over another transport (a relay known at `/ip4/X/tcp/4001` is the same machine at
    /// `/ip4/X/udp/4001/quic-v1`; pointing a querier there points it at the relay itself).
    fn knows(&self, pid: &PeerId, transport: &Multiaddr) -> bool {
        let Some(known) = self.addrs.get(pid) else { return false };
        known.contains(transport)
            || host_port(transport).is_some_and(|hp| known.iter().any(|k| host_port(k).as_ref() == Some(&hp)))
    }

    /// The trusted relays' peer ids.
    pub fn peer_ids(&self) -> impl Iterator<Item = &PeerId> {
        self.addrs.keys()
    }
}

/// D-S5: decide whether a record's self-declared `relay_address` is safe to
/// inject into the Kademlia routing table for `expected_pid`.
///
/// A signed record proves *authorship*, not that the declared address is honest.
/// If we blindly `add_address(pid, declared)` then we — and, via replication,
/// every peer that caches the record — would dial whatever host the record
/// names, turning the DHT into a reflection/amplification vector aimed at an
/// arbitrary victim `ip:port`. We therefore accept ONLY a relay-**circuit**
/// address whose relay hop is a relay this node **actually uses** — identified by
/// its peer id against `trusted_relay_pids` (the runtime `--bootstrap` set ∪ the
/// hardcoded `BOOTSTRAP_RELAYS`) — and whose circuit target (when named) matches
/// the record's peer id. Keying on the relay's *peer id* rather than a static IP
/// list is what lets a runtime-configured relay like netcup work (it's in
/// `--bootstrap` but not the hardcoded IPs) while still rejecting a circuit whose
/// hop is an unknown/attacker relay. A legitimate NAT'd provider always
/// advertises exactly this (it reserved on a relay we also use).
///
/// And the address in front of the relay hop must be one that relay is known at
/// ([`TrustedRelays`]): a trusted relay's peer id in front of someone else's address would have
/// every querier connect to that address (review 2026-10-29). A circuit with no address in front
/// (`/p2p/<relay>/p2p-circuit`) is dialled through the relay's own known addresses, so it's fine.
pub fn safe_injectable_circuit_addr(
    relay_address: &str,
    expected_pid: &PeerId,
    trusted: &TrustedRelays,
) -> Option<Multiaddr> {
    use libp2p::multiaddr::Protocol;
    let ma: Multiaddr = relay_address.parse().ok()?;

    let mut seen_circuit = false;
    let mut relay_hop_pid: Option<PeerId> = None;
    let mut target_after_circuit: Option<PeerId> = None;
    for p in ma.iter() {
        match p {
            // The relay hop peer id is the /p2p/ *before* /p2p-circuit.
            Protocol::P2p(pid) if !seen_circuit => relay_hop_pid = Some(pid),
            Protocol::P2pCircuit => seen_circuit = true,
            // The target peer id is the /p2p/ *after* /p2p-circuit.
            Protocol::P2p(pid) if seen_circuit => target_after_circuit = Some(pid),
            _ => {}
        }
    }

    // Must be circuit-scoped through a relay whose peer id we trust at runtime, at an address that
    // relay is known at.
    if !seen_circuit {
        return None;
    }
    match relay_hop_pid {
        Some(pid) if trusted.contains_peer(&pid) => {
            let (transport, _) = split_at_peer_id(&ma)?;
            if !transport.is_empty() && !trusted.knows(&pid, &transport) {
                return None;
            }
        }
        _ => return None,
    }
    // If the circuit names a target, it must be this peer — no seeding an
    // address that dials on behalf of a different identity.
    if let Some(t) = target_after_circuit {
        if &t != expected_pid {
            return None;
        }
    }
    Some(ma)
}

// ─── WS-F F-6: relay cap + circuit migration + leech policy ──────────────────
//
// These are the SHARED policy primitives used by both the Linode bootstrap
// relays (`bootstrap_bin.rs`) and opt-in peer-relays (F-4) so abuse limits are
// identical everywhere. They are pure functions/constants — the wiring (byte
// accounting, the reservation handler, the client-side migration trigger) lives
// in the event loops; keeping the *policy* here makes it unit-testable and
// guarantees one source of truth.

/// F-6: per-circuit token budget. ~25k tokens at ~8 KB/token — generous for any
/// real session, bites only sustained abuse. Long sessions span multiple
/// circuits via seamless migration (see migration thresholds below).
pub const PER_CIRCUIT_BUDGET_BYTES: u64 = 200 * 1024 * 1024;

/// F-6 seamless migration: at this %% of the per-circuit budget, the NATted peer
/// pre-establishes a FRESH circuit in the background (no traffic moved yet).
pub const MIGRATION_PREESTABLISH_PCT: u8 = 85;
/// F-6 seamless migration: at this %% the in-flight inference is moved onto the
/// pre-established circuit, then the old circuit is closed + destroyed.
pub const MIGRATION_CUTOVER_PCT: u8 = 95;

/// F-6 leech lockout window (random within [MIN,MAX] — jitter avoids a
/// synchronized retry storm after a mass cap-out).
pub const LEECH_LOCKOUT_MIN_SECS: u64 = 15 * 60;
pub const LEECH_LOCKOUT_MAX_SECS: u64 = 30 * 60;

/// F-6: a relay at or above this many concurrent circuits is "congested" — a
/// peer that has served its lockout is then queued (admitted only as capacity
/// frees) instead of immediately re-admitted.
pub const RELAY_CONGESTION_CIRCUITS: usize = 25;

/// F-6: map a jitter fraction in `[0.0, 1.0]` to a lockout duration in
/// `[LEECH_LOCKOUT_MIN_SECS, LEECH_LOCKOUT_MAX_SECS]`. The caller supplies the
/// randomness (so this stays pure/testable); the relay binary feeds a real RNG.
pub fn leech_lockout_secs(jitter_frac: f64) -> u64 {
    let span = LEECH_LOCKOUT_MAX_SECS - LEECH_LOCKOUT_MIN_SECS;
    LEECH_LOCKOUT_MIN_SECS + (span as f64 * jitter_frac.clamp(0.0, 1.0)) as u64
}

/// F-6 admission verdict for a peer requesting a reservation/circuit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LeechVerdict {
    /// Admit the request now.
    Admit,
    /// Still serving a lockout; reject and retry after this many seconds.
    Locked { retry_after_secs: u64 },
    /// Lockout served but the relay is congested — hold in the queue.
    Queued,
}

/// F-6 "longest-lockout-wins" admission. A capped-out peer is ALWAYS at minimum
/// timed out (even when the relay is not congested); once the timeout is served,
/// a still-congested relay queues it. `lockout_until_secs == 0` means the peer
/// has no active lockout.
pub fn leech_admit(now_secs: u64, lockout_until_secs: u64, current_circuits: usize) -> LeechVerdict {
    if now_secs < lockout_until_secs {
        return LeechVerdict::Locked { retry_after_secs: lockout_until_secs - now_secs };
    }
    if current_circuits >= RELAY_CONGESTION_CIRCUITS {
        return LeechVerdict::Queued;
    }
    LeechVerdict::Admit
}

/// F-6 circuit-migration action for a NATted peer, given bytes pushed through
/// the current circuit vs the per-circuit budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MigrationAction {
    /// Under 85% — keep using the current circuit.
    Continue,
    /// 85–95% — pre-establish a fresh circuit in the background.
    PreEstablish,
    /// ≥95% — cut the in-flight inference over to the fresh circuit, close old.
    Cutover,
}

/// F-6: decide the migration action from current circuit usage. `budget` is
/// normally [`PER_CIRCUIT_BUDGET_BYTES`]; passed in so peer-relays with smaller
/// budgets reuse the same thresholds.
pub fn circuit_migration_action(bytes_used: u64, budget: u64) -> MigrationAction {
    if budget == 0 {
        return MigrationAction::Continue;
    }
    let pct = (bytes_used.saturating_mul(100) / budget) as u8;
    if pct >= MIGRATION_CUTOVER_PCT {
        MigrationAction::Cutover
    } else if pct >= MIGRATION_PREESTABLISH_PCT {
        MigrationAction::PreEstablish
    } else {
        MigrationAction::Continue
    }
}

/// F-4: whether this node should offer itself as a temporary peer-relay for
/// NATted peers. Only publicly-reachable nodes (static IPv4 or AutoNAT-confirmed
/// global IPv6) with spare capacity qualify; bootstrap nodes never "opt in"
/// (they are always-on relays). Circuit Relay v2 is transport-only — Noise keeps
/// payloads end-to-end encrypted, so a peer-relay only ever sees metadata.
pub fn should_offer_peer_relay(
    is_publicly_reachable: bool,
    has_spare_capacity: bool,
    is_bootstrap: bool,
) -> bool {
    !is_bootstrap && is_publicly_reachable && has_spare_capacity
}

/// F-6 wall-clock unix seconds. Used as the leech clock so the relay event loop
/// (which sets lockouts) and the [`LeechRateLimiter`] (which reads them) share
/// one comparable timebase, decoupled from the `web_time::Instant` the libp2p
/// `RateLimiter` trait passes in.
pub fn unix_secs_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// F-6: a 0.0–1.0 jitter fraction from the wall clock's sub-second nanos, for
/// [`leech_lockout_secs`]. Spreads lockout expiries so a mass cap-out doesn't
/// produce a synchronized retry storm — without pulling in an RNG dep on the
/// relay binary. (`io::Error` close + cap-out are rare, so clock entropy is
/// plenty here.)
pub fn wallclock_jitter_frac() -> f64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    (nanos % 1_000_000) as f64 / 1_000_000.0
}

/// Substring of the `io::Error` libp2p's relay raises when a circuit blows its
/// `max_circuit_bytes` budget (copy_future.rs). Used by the relay event loop to
/// distinguish a cap-out (= leech) from a normal circuit close.
pub const MAX_CIRCUIT_BYTES_ERROR: &str = "Max circuit bytes reached";

/// F-6 shared leech-lockout state: `peer -> lockout-expiry` (unix secs). The
/// relay event loop calls [`LeechTable::record_cap_out`] on a byte-cap
/// `CircuitClosed` (a peer that blew its per-circuit budget = sustained abuse);
/// [`LeechRateLimiter`] reads it to deny that peer's reservations/circuits until
/// the lockout expires. Wrap in `Arc<Mutex<_>>` to share both sides.
#[derive(Default)]
pub struct LeechTable {
    locked_until: HashMap<PeerId, u64>,
}

impl LeechTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that `peer` capped out at `now_secs`; lock it for a jittered
    /// 15-30 min window. **Longest-lockout-wins** — never shortens an existing
    /// lockout. Returns the (possibly unchanged) lockout expiry.
    pub fn record_cap_out(&mut self, peer: PeerId, now_secs: u64, jitter_frac: f64) -> u64 {
        let until = now_secs.saturating_add(leech_lockout_secs(jitter_frac));
        let e = self.locked_until.entry(peer).or_insert(0);
        if until > *e {
            *e = until;
        }
        *e
    }

    /// True while `peer` is locked out (reservation/circuit should be denied).
    pub fn is_locked(&self, peer: &PeerId, now_secs: u64) -> bool {
        self.locked_until.get(peer).map_or(false, |&u| now_secs < u)
    }

    /// Seconds until `peer`'s lockout expires (0 if not locked).
    pub fn retry_after(&self, peer: &PeerId, now_secs: u64) -> u64 {
        self.locked_until
            .get(peer)
            .map_or(0, |&u| u.saturating_sub(now_secs))
    }

    /// Drop expired entries (call periodically to bound memory). Returns the
    /// number removed.
    pub fn prune(&mut self, now_secs: u64) -> usize {
        let before = self.locked_until.len();
        self.locked_until.retain(|_, &mut u| now_secs < u);
        before - self.locked_until.len()
    }

    pub fn locked_count(&self) -> usize {
        self.locked_until.len()
    }
}

/// F-6 libp2p relay [`RateLimiter`](libp2p::relay::RateLimiter) that denies
/// reservations/circuits from leech-locked peers. Plug into
/// `relay::Config.reservation_rate_limiters` AND `circuit_src_rate_limiters`
/// (two instances sharing one `Arc<Mutex<LeechTable>>`) on the Linode bootstraps
/// and opt-in peer-relays (F-4). The trait's `now: web_time::Instant` is ignored
/// — we read wall-clock unix secs so the table is updatable from the event loop.
/// Total/congestion caps stay with the relay's built-in
/// `max_circuits`/`max_reservations`; this limiter only adds the time-based
/// leech lockout on top.
pub struct LeechRateLimiter {
    table: Arc<Mutex<LeechTable>>,
}

impl LeechRateLimiter {
    pub fn new(table: Arc<Mutex<LeechTable>>) -> Self {
        Self { table }
    }
}

impl libp2p::relay::RateLimiter for LeechRateLimiter {
    fn try_next(&mut self, peer: PeerId, _addr: &Multiaddr, _now: web_time::Instant) -> bool {
        let now_secs = unix_secs_now();
        match self.table.lock() {
            Ok(t) => !t.is_locked(&peer, now_secs),
            // Poisoned lock: fail OPEN — never block legitimate peers because a
            // panic poisoned the mutex; abuse is still bounded by the built-in caps.
            Err(_) => true,
        }
    }
}

/// A relay [`RateLimiter`](libp2p::relay::RateLimiter): a token bucket per [`Scope`] — `burst`
/// requests at once, then one per `every`. At most [`MAX_BUCKETS`] keys are tracked; past that,
/// full buckets are dropped first, so the map stays bounded.
///
/// Why our own and not libp2p's: its per-IP limiter keys on the whole address, so one host rotating
/// addresses inside its /64 (or its site's /48) passed it (review 2026-10-29); and its defaults —
/// which a `relay::Config { ..Default::default() }` silently keeps — add ONE token every 2 minutes
/// per peer for circuits (30 at most) and one a minute per IP. A gateway uses up its 30 circuits per
/// relay in a busy hour, and from then on the relays refused nearly all of its circuits (GPU test
/// 2026-10-29/30: a restarted provider was unreachable for 65 s; 2 circuits accepted in 4 min), and
/// every node behind one carrier-NAT IPv4 address shared one bucket.
pub struct PrefixRateLimiter {
    scope: Scope,
    burst: u32,
    every: std::time::Duration,
    buckets: std::collections::HashMap<u128, (f64, web_time::Instant)>,
}

/// The network a relay request comes from, for counting holdings: its IPv4 address, or its IPv6
/// /64 (one host's or home's). `None` for an address with neither.
pub fn holding_network(addr: &Multiaddr) -> Option<u128> {
    addr.iter().find_map(|p| match p {
        libp2p::multiaddr::Protocol::Ip4(ip) => Some(u128::from(ip.to_ipv6_mapped())),
        libp2p::multiaddr::Protocol::Ip6(ip) => Some(match ip.to_ipv4_mapped() {
            Some(v4) => u128::from(v4.to_ipv6_mapped()),
            None => u128::from(ip) & (u128::MAX << 64),
        }),
        _ => None,
    })
}

/// Reservations and circuits held right now, per network ([`holding_network`]). The rate limiters
/// only say how fast requests may come; this says how much one network may hold at once (review
/// 2026-10-30: with rates that refill in seconds, one VPS address with a few hundred free
/// identities could fill a relay's 256 reservations or 512 circuits and keep them). Kept up to date
/// by the relay's owner from its own ledger ([`NetHoldings::recompute`]); read by [`HoldingsLimiter`].
#[derive(Debug, Default)]
pub struct NetHoldings {
    /// The network each peer last made a relay request from.
    peer_network: std::collections::HashMap<PeerId, u128>,
    reservations: std::collections::HashMap<u128, usize>,
    circuits: std::collections::HashMap<u128, usize>,
    /// Peers holding a reservation now (a renewal must not count against its own slot).
    holders: std::collections::HashSet<PeerId>,
}

/// Peers whose request network is remembered at most (past it, those holding nothing go).
pub const MAX_HOLDING_PEERS: usize = 16_384;

impl NetHoldings {
    fn note_request(&mut self, peer: PeerId, network: u128) {
        if self.peer_network.len() >= MAX_HOLDING_PEERS && !self.peer_network.contains_key(&peer) {
            let holders = &self.holders;
            self.peer_network.retain(|p, _| holders.contains(p));
            if self.peer_network.len() >= MAX_HOLDING_PEERS {
                return; // full of holders: the new one is counted from its next request
            }
        }
        self.peer_network.insert(peer, network);
    }

    /// Recount from the relay's ledger: reservations held per peer, circuits per source peer.
    pub fn recompute(
        &mut self,
        reservations: impl Iterator<Item = (PeerId, usize)>,
        circuits_by_source: impl Iterator<Item = (PeerId, usize)>,
    ) {
        self.reservations.clear();
        self.circuits.clear();
        self.holders.clear();
        for (peer, n) in reservations {
            if n > 0 {
                self.holders.insert(peer);
                if let Some(net) = self.peer_network.get(&peer) {
                    *self.reservations.entry(*net).or_default() += n;
                }
            }
        }
        for (peer, n) in circuits_by_source {
            if let Some(net) = self.peer_network.get(&peer) {
                *self.circuits.entry(*net).or_default() += n;
            }
        }
    }
}

/// What a [`HoldingsLimiter`] caps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Held {
    Reservations,
    Circuits,
}

/// A relay "rate limiter" that is really a cap: refuses a request while the requester's network
/// ([`holding_network`]) already holds `max` reservations (or circuits). It takes no tokens, so it
/// can sit anywhere in the chain; a peer renewing its own reservation is never refused.
pub struct HoldingsLimiter {
    table: Arc<Mutex<NetHoldings>>,
    kind: Held,
    max: usize,
    /// What one IPv4 address may hold, when not `max` (carrier-grade NAT puts many homes behind one).
    v4_max: usize,
}

impl HoldingsLimiter {
    pub fn new(table: Arc<Mutex<NetHoldings>>, kind: Held, max: usize) -> Self {
        Self { table, kind, max, v4_max: max }
    }

    /// Let one IPv4 address hold `v4_max` instead (an IPv6 /64 keeps `max`).
    pub fn with_v4_max(mut self, v4_max: usize) -> Self {
        self.v4_max = v4_max;
        self
    }
}

impl libp2p::relay::RateLimiter for HoldingsLimiter {
    fn try_next(&mut self, peer: PeerId, addr: &Multiaddr, _now: web_time::Instant) -> bool {
        let Some(net) = holding_network(addr) else { return true };
        let Ok(mut t) = self.table.lock() else { return true }; // fail open, like the leech table
        t.note_request(peer, net);
        let max = if std::net::Ipv6Addr::from(net).to_ipv4_mapped().is_some() { self.v4_max } else { self.max };
        match self.kind {
            Held::Reservations => t.holders.contains(&peer) || t.reservations.get(&net).copied().unwrap_or(0) < max,
            Held::Circuits => t.circuits.get(&net).copied().unwrap_or(0) < max,
        }
    }
}

/// Fix plan O5 (2 Dec 2026): reservations held by peers that announce no models. A swarm owner that
/// doesn't share keeps one so members can reach it; a bootstrap can't tell an owner from anyone
/// else, so it caps them all together at a share of its reservations. A peer that holds one keeps
/// renewing it; one that starts announcing leaves the count at once; when the share is full only
/// new reservations from peers that announce nothing are refused, never one held.
pub struct UnannouncedLimiter {
    table: Arc<Mutex<NetHoldings>>,
    announced: Arc<Mutex<std::collections::HashSet<PeerId>>>,
    max: usize,
}

impl UnannouncedLimiter {
    pub fn new(table: Arc<Mutex<NetHoldings>>, announced: Arc<Mutex<std::collections::HashSet<PeerId>>>, max: usize) -> Self {
        Self { table, announced, max }
    }
}

impl libp2p::relay::RateLimiter for UnannouncedLimiter {
    fn try_next(&mut self, peer: PeerId, _addr: &Multiaddr, _now: web_time::Instant) -> bool {
        // Fail open, like the other tables.
        let Ok(announced) = self.announced.lock() else { return true };
        if announced.contains(&peer) {
            return true;
        }
        let Ok(t) = self.table.lock() else { return true };
        t.holders.contains(&peer) || t.holders.iter().filter(|p| !announced.contains(p)).count() < self.max
    }
}

/// Reservations one network may hold on a relay at once: an IPv6 /64 (one home or host).
pub const MAX_RESERVATIONS_PER_NETWORK: usize = 32;
/// Reservations one IPv4 address may hold at once. Carrier-grade NAT puts many homes behind one: of
/// 300 normal users behind one address, 32 let 11% reserve (load test L3, 31 Oct). A starting value
/// (bootstrap scaling plan #6), to set from the carrier-NAT rerun; 9 addresses could still fill a
/// bootstrap's 1,100 where 35 could before.
pub const MAX_RESERVATIONS_PER_V4: usize = 128;
/// Circuits one network may have open through a relay at once (as source): an IPv6 /64.
pub const MAX_CIRCUITS_PER_NETWORK: usize = 64;
/// Circuits one IPv4 address may have open at once (as source). Carrier-grade NAT puts many homes
/// behind one: 64 refused 430 circuits of 300 users behind one address (load test L3, 27 Nov) and
/// 160 at 69 users an address. A starting value with [`MAX_RESERVATIONS_PER_V4`] (bootstrap scaling
/// plan #6).
pub const MAX_CIRCUITS_PER_V4: usize = 256;

/// What a [`PrefixRateLimiter`] counts by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// An IPv6 network of this prefix length (IPv4 and IPv4-mapped addresses aren't counted).
    V6Prefix(u8),
    /// An IPv4 address (IPv6 addresses aren't counted).
    V4Addr,
    /// The requesting peer.
    Peer,
}

/// The most prefixes a [`PrefixRateLimiter`] tracks.
pub const MAX_BUCKETS: usize = 16_384;

impl PrefixRateLimiter {
    pub fn new(prefix_len: u8, burst: u32, every: std::time::Duration) -> Self {
        Self::scoped(Scope::V6Prefix(prefix_len.min(128)), burst, every)
    }

    pub fn scoped(scope: Scope, burst: u32, every: std::time::Duration) -> Self {
        Self { scope, burst: burst.max(1), every, buckets: Default::default() }
    }

    /// Reservation requests per peer: a node re-reserves when it restarts or its network changes
    /// (and renews hourly). Replaces libp2p's default (30, then one per 2 minutes).
    pub fn reservations_per_peer() -> Self {
        Self::scoped(Scope::Peer, 30, std::time::Duration::from_secs(60))
    }

    /// Reservation requests per IPv4 address: behind a carrier NAT, many homes share one.
    /// Replaces libp2p's default (60, then one a minute). The relay's reservation cap still holds.
    pub fn reservations_per_v4() -> Self {
        Self::scoped(Scope::V4Addr, 120, std::time::Duration::from_secs(5))
    }

    /// Circuit requests per source peer: a gateway opens one for each provider it reaches through
    /// a relay, and again after every drop, restart or retry. The concurrent cap
    /// (`max_circuits_per_peer`) and the per-circuit byte budget bound the load; this only stops a
    /// setup flood.
    pub fn circuits_per_peer() -> Self {
        Self::scoped(Scope::Peer, 60, std::time::Duration::from_secs(2))
    }

    /// Circuit requests per source IPv4 address (a carrier NAT's many users share one).
    pub fn circuits_per_v4() -> Self {
        Self::scoped(Scope::V4Addr, 240, std::time::Duration::from_millis(500))
    }

    /// Circuit requests per source IPv6 /64.
    pub fn circuits_per_64() -> Self {
        Self::new(64, 120, std::time::Duration::from_secs(1))
    }

    /// Circuit requests per source IPv6 /48.
    pub fn circuits_per_48() -> Self {
        Self::new(48, 480, std::time::Duration::from_millis(250))
    }

    /// Reservation requests per IPv6 /64: a home's or a host's few nodes, renewing hourly and
    /// re-reserving after a network change.
    pub fn reservations_per_64() -> Self {
        Self::new(64, 16, std::time::Duration::from_secs(120))
    }

    /// Reservation requests per IPv6 /48 (one site's many /64s).
    pub fn reservations_per_48() -> Self {
        Self::new(48, 64, std::time::Duration::from_secs(30))
    }

    fn key(&self, peer: &PeerId, addr: &Multiaddr) -> Option<u128> {
        match self.scope {
            Scope::V6Prefix(len) => {
                let ip = addr.iter().find_map(|p| match p {
                    libp2p::multiaddr::Protocol::Ip6(ip) if ip.to_ipv4_mapped().is_none() => Some(ip),
                    _ => None,
                })?;
                let bits = u128::from(ip);
                Some(if len == 0 { 0 } else { bits & (u128::MAX << (128 - len as u32)) })
            }
            Scope::V4Addr => addr.iter().find_map(|p| match p {
                libp2p::multiaddr::Protocol::Ip4(ip) => Some(u128::from(ip.to_ipv6_mapped())),
                libp2p::multiaddr::Protocol::Ip6(ip) => ip.to_ipv4_mapped().map(|v4| u128::from(v4.to_ipv6_mapped())),
                _ => None,
            }),
            // The id's last 16 bytes: for an Ed25519 id, part of its public key (a peer can't pick
            // another's, and sharing one only limits itself).
            Scope::Peer => {
                let b = peer.to_bytes();
                let tail: [u8; 16] = b[b.len().saturating_sub(16)..].try_into().ok()?;
                Some(u128::from_be_bytes(tail))
            }
        }
    }
}

impl libp2p::relay::RateLimiter for PrefixRateLimiter {
    fn try_next(&mut self, peer: PeerId, addr: &Multiaddr, now: web_time::Instant) -> bool {
        let Some(key) = self.key(&peer, addr) else { return true };
        let (burst, every) = (self.burst as f64, self.every.as_secs_f64().max(1e-3));
        if self.buckets.len() >= MAX_BUCKETS && !self.buckets.contains_key(&key) {
            // Full and idle buckets carry nothing worth keeping.
            self.buckets.retain(|_, (tokens, at)| {
                let t = (*tokens + now.saturating_duration_since(*at).as_secs_f64() / every).min(burst);
                t < burst
            });
            if self.buckets.len() >= MAX_BUCKETS {
                // Still full of buckets in use: drop the least recently used rather than deny every
                // new network (which a host rotating /64s could otherwise keep up).
                if let Some(oldest) = self.buckets.iter().min_by_key(|(_, (_, at))| *at).map(|(k, _)| *k) {
                    self.buckets.remove(&oldest);
                }
            }
        }
        let (tokens, at) = self.buckets.entry(key).or_insert((burst, now));
        *tokens = (*tokens + now.saturating_duration_since(*at).as_secs_f64() / every).min(burst);
        *at = now;
        if *tokens >= 1.0 {
            *tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

/// F-6 client-side circuit-migration monitor (the DECISION core; the hot-path
/// byte-attribution + the transparent `tensor_stream` cutover are wired in the
/// event loop). A NATted peer keeps one monitor per active relay circuit,
/// feeds it the bytes it pushes through that circuit, and acts on the returned
/// [`MigrationAction`]: **pre-establish** a fresh circuit at 85 % of the budget
/// (once), then **cut over** the in-flight inference onto it at 95 % and close
/// the old one. The ring session (KV + ring state) is logically independent of
/// the circuit, so it survives the transport swap once the stream re-opens.
#[derive(Debug, Clone)]
pub struct CircuitMonitor {
    bytes_used: u64,
    budget: u64,
    /// Latched so `PreEstablish` is emitted exactly once per circuit (the
    /// caller should reserve the fresh circuit a single time, not every chunk).
    preestablished: bool,
}

impl CircuitMonitor {
    pub fn new(budget: u64) -> Self {
        Self { bytes_used: 0, budget: budget.max(1), preestablished: false }
    }

    /// A monitor sized to the standard [`PER_CIRCUIT_BUDGET_BYTES`].
    pub fn with_default_budget() -> Self {
        Self::new(PER_CIRCUIT_BUDGET_BYTES)
    }

    /// Account `n` bytes pushed through the circuit and return the action to
    /// take. `PreEstablish` is returned at most once (latched); `Cutover` fires
    /// on every call once ≥95 % so a missed cutover retries on the next chunk.
    pub fn record_bytes(&mut self, n: u64) -> MigrationAction {
        self.bytes_used = self.bytes_used.saturating_add(n);
        match circuit_migration_action(self.bytes_used, self.budget) {
            MigrationAction::Cutover => MigrationAction::Cutover,
            MigrationAction::PreEstablish if !self.preestablished => {
                self.preestablished = true;
                MigrationAction::PreEstablish
            }
            _ => MigrationAction::Continue,
        }
    }

    pub fn bytes_used(&self) -> u64 {
        self.bytes_used
    }

    /// Reset after a successful cutover onto a fresh circuit (re-arms the
    /// pre-establish latch for the next migration).
    pub fn reset(&mut self) {
        self.bytes_used = 0;
        self.preestablished = false;
    }
}

#[cfg(test)]
mod tests {

    /// Fix plan O5: peers that announce nothing hold at most `max` reservations together; a holder
    /// renews; a peer that announces is never counted.
    #[test]
    fn reservations_from_peers_that_announce_nothing_are_capped_together() {
        use libp2p::relay::RateLimiter;
        let table = Arc::new(Mutex::new(NetHoldings::default()));
        let announced = Arc::new(Mutex::new(std::collections::HashSet::new()));
        let mut lim = UnannouncedLimiter::new(table.clone(), announced.clone(), 2);
        let a: Multiaddr = "/ip4/203.0.113.1/tcp/1".parse().unwrap();
        let now = web_time::Instant::now();
        let (h1, h2, new, provider) = (PeerId::random(), PeerId::random(), PeerId::random(), PeerId::random());
        table.lock().unwrap().recompute([(h1, 1), (h2, 1)].into_iter(), std::iter::empty());
        assert!(!lim.try_next(new, &a, now), "the share is full");
        assert!(lim.try_next(h1, &a, now), "a holder renews");
        announced.lock().unwrap().insert(provider);
        assert!(lim.try_next(provider, &a, now), "a provider isn't counted");
        // A holder starts announcing: it leaves the count, and there is room again.
        announced.lock().unwrap().insert(h2);
        assert!(lim.try_next(new, &a, now));
    }
    #[test]
    fn a_node_given_no_bootstrap_starts_from_openhydras_unless_private() {
        use super::{default_bootstraps, PublicRelays};
        assert!(default_bootstraps(PublicRelays::Off).is_empty(), "a private deployment contacts nothing of OpenHydra's");
        for mode in [PublicRelays::Auto, PublicRelays::On] {
            let b = default_bootstraps(mode);
            assert_eq!(b.len(), super::BOOTSTRAP_RELAYS.len());
            assert!(b.iter().all(|a| a.parse::<libp2p::Multiaddr>().is_ok() && a.contains("/p2p/12D3KooW")), "{b:?}");
        }
    }

    use super::*;

    /// A list naming one built-in bootstrap and one only it knows, at 1.2.3.4.
    fn extra_list() -> (crate::bootstrap_list::BootstrapList, PeerId) {
        let us = "12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb";
        let extra = PeerId::random();
        let b = |pid: String, a: String| crate::bootstrap_list::Bootstrap { peer_id: pid, addrs: vec![a], region: "eu".into(), label: String::new() };
        let list = crate::bootstrap_list::BootstrapList {
            format: crate::bootstrap_list::FORMAT,
            sequence: 1,
            issued_ms: 1,
            bootstraps: vec![
                b(us.to_string(), format!("/ip4/45.79.190.172/tcp/4001/p2p/{us}")),
                b(extra.to_string(), format!("/ip4/1.2.3.4/tcp/4001/p2p/{extra}")),
            ],
        };
        (list, extra)
    }

    /// Review 7 Dec (B2): the unions with a signed list, and with a list known only to keep away
    /// from, each counting the list's peers and IPs (the process-wide lists aren't set in tests).
    #[test]
    fn a_lists_bootstraps_count_as_openhydras() {
        let (list, extra) = extra_list();
        let ips = crate::bootstrap_list::list_ips(&list);
        let extra_ip: std::net::IpAddr = "1.2.3.4".parse().unwrap();
        // Peer ids.
        let builtin = bootstrap_peer_ids_from(&[None]);
        assert_eq!(builtin, bootstrap_relay_peer_ids());
        assert!(!builtin.contains(&extra));
        let with = bootstrap_peer_ids_from(&[Some(&list)]);
        assert!(with.contains(&extra) && with.len() == builtin.len() + 1, "a signed list's, once");
        assert!(bootstrap_peer_ids_from(&[None, Some(&list)]).contains(&extra), "a fence-only list's");
        // IPs.
        let builtin_ips = bootstrap_ips_from(&[None, None]);
        assert_eq!(builtin_ips, openhydra_bootstrap_ips());
        assert!(!builtin_ips.contains(&extra_ip));
        let with_ips = bootstrap_ips_from(&[Some(&ips), None]);
        assert!(with_ips.contains(&extra_ip) && with_ips.len() == builtin_ips.len() + 1);
        assert!(bootstrap_ips_from(&[None, Some(&ips)]).contains(&extra_ip));
        // Is this a relay's IP.
        assert!(ip_in_lists("45.79.190.172", &[None, None]));
        assert!(!ip_in_lists("1.2.3.4", &[None, None]));
        assert!(ip_in_lists("1.2.3.4", &[Some(&ips), None]));
        assert!(ip_in_lists("1.2.3.4", &[None, Some(&ips)]));
        assert!(!ip_in_lists("1.2.3.5", &[Some(&ips), Some(&ips)]));
        assert!(!ip_in_lists("not an ip", &[Some(&ips), None]));
        // A private deployment drops a fence-only list's bootstrap, and keeps its own.
        let own = (PeerId::random(), "/ip4/10.0.0.2/tcp/4001".parse::<Multiaddr>().unwrap());
        let theirs = (extra, "/ip4/1.2.3.4/tcp/4001".parse::<Multiaddr>().unwrap());
        let (kept, dropped) = without_bootstraps_in(vec![own.clone(), theirs.clone()], &bootstrap_peer_ids_from(&[None, Some(&list)]));
        assert_eq!((kept, dropped), (vec![own.clone()], vec![theirs.clone()]));
        let (kept, _) = without_bootstraps_in(vec![own.clone(), theirs.clone()], &bootstrap_peer_ids_from(&[None, None]));
        assert_eq!(kept.len(), 2, "without the list it isn't known");
        assert_eq!(openhydra_bootstrap_peer_ids_to_avoid(), bootstrap_relay_peer_ids(), "no list set: the built-in ones");
    }

    #[test]
    fn relays_follow_the_bootstraps_and_production_only_on_the_public_network() {
        let production = bootstrap_relay_peer_ids();
        let us: (PeerId, Multiaddr) = (production[0], "/ip4/45.79.190.172/tcp/4001".parse().unwrap());
        let own_id = PeerId::random();
        let own: (PeerId, Multiaddr) = (own_id, "/ip4/10.0.0.5/tcp/4001".parse().unwrap());
        let ids = |v: &[Multiaddr]| relay_peer_ids(v);
        // No bootstraps: the public network as before (every production relay).
        let none = relay_addrs(&[], PublicRelays::Auto);
        assert_eq!(none.len(), BOOTSTRAP_RELAYS.len());
        // A production bootstrap among them: still the public network — all production relays (a
        // provider reserved on another production relay stays reachable), plus our own.
        let public = relay_addrs(&[us.clone(), own.clone()], PublicRelays::Auto);
        assert!(production.iter().all(|p| ids(&public).contains(p)));
        assert!(ids(&public).contains(&own_id));
        // Only our own bootstraps: a private deployment — never a production relay.
        let private = relay_addrs(&[own.clone()], PublicRelays::Auto);
        assert_eq!(ids(&private), vec![own_id]);
        assert_eq!(private[0].to_string(), format!("/ip4/10.0.0.5/tcp/4001/p2p/{own_id}"));
        // Overrides: on adds production to a private list; off drops it from a public one.
        let on = relay_addrs(&[own.clone()], PublicRelays::On);
        assert!(production.iter().all(|p| ids(&on).contains(p)) && ids(&on).contains(&own_id));
        let off = relay_addrs(&[us.clone(), own.clone()], PublicRelays::Off);
        assert_eq!(ids(&off), vec![us.0, own_id]);
        assert!(relay_addrs(&[], PublicRelays::Off).is_empty());
        // Parsing the flag.
        assert_eq!(PublicRelays::parse(" ON "), Some(PublicRelays::On));
        assert_eq!(PublicRelays::parse("auto"), Some(PublicRelays::Auto));
        assert_eq!(PublicRelays::parse("maybe"), None);
    }

    #[test]
    fn a_private_deployment_drops_openhydras_own_bootstraps() {
        let production = bootstrap_relay_peer_ids();
        let us: (PeerId, Multiaddr) = (production[0], "/dns4/bootstrap-us.openhydra.co/tcp/4001".parse().unwrap());
        let own: (PeerId, Multiaddr) = (PeerId::random(), "/ip4/10.0.0.5/tcp/4001".parse().unwrap());
        let (kept, dropped) = without_public_bootstraps(vec![us.clone(), own.clone()]);
        assert_eq!(kept, vec![own.clone()]);
        assert_eq!(dropped, vec![us.clone()]);
        // Which mode is the public network.
        assert!(!uses_public_network(&[us.clone()], PublicRelays::Off));
        assert!(uses_public_network(&[own.clone()], PublicRelays::On));
        assert!(uses_public_network(&[], PublicRelays::Auto));
        assert!(uses_public_network(&[us, own.clone()], PublicRelays::Auto));
        assert!(!uses_public_network(&[own], PublicRelays::Auto));
    }

    #[test]
    fn test_relay_circuit_addr_format() {
        let relay_addr: Multiaddr = "/ip4/45.79.190.172/tcp/4001".parse().unwrap();
        let relay_peer = PeerId::random();
        let target_peer = PeerId::random();

        let circuit = relay_circuit_addr(&relay_addr, &relay_peer, &target_peer);
        let s = circuit.to_string();

        assert!(s.contains("/p2p-circuit/p2p/"));
        assert!(s.starts_with("/ip4/45.79.190.172/tcp/4001/p2p/"));
    }

    #[test]
    fn test_relay_reservation_addr_format() {
        let relay_addr: Multiaddr = "/ip4/172.105.69.49/tcp/4001".parse().unwrap();
        let relay_peer = PeerId::random();

        let reservation = relay_reservation_addr(&relay_addr, &relay_peer);
        let s = reservation.to_string();

        assert!(s.ends_with("/p2p-circuit"));
        assert!(s.starts_with("/ip4/172.105.69.49/tcp/4001/p2p/"));
    }

    // ── WS-F F-6 / F-4 policy ────────────────────────────────────────────

    #[test]
    fn test_leech_lockout_secs_jitter_range() {
        // Endpoints + midpoint, and out-of-range fractions clamp.
        assert_eq!(leech_lockout_secs(0.0), LEECH_LOCKOUT_MIN_SECS);
        assert_eq!(leech_lockout_secs(1.0), LEECH_LOCKOUT_MAX_SECS);
        let mid = leech_lockout_secs(0.5);
        assert!(mid > LEECH_LOCKOUT_MIN_SECS && mid < LEECH_LOCKOUT_MAX_SECS);
        assert_eq!(leech_lockout_secs(-1.0), LEECH_LOCKOUT_MIN_SECS);
        assert_eq!(leech_lockout_secs(2.0), LEECH_LOCKOUT_MAX_SECS);
        // Always within the 15–30 min window.
        for i in 0..=10 {
            let s = leech_lockout_secs(i as f64 / 10.0);
            assert!((LEECH_LOCKOUT_MIN_SECS..=LEECH_LOCKOUT_MAX_SECS).contains(&s));
        }
    }

    #[test]
    fn test_leech_admit_longest_lockout_wins() {
        // Still locked out → Locked with remaining time, regardless of congestion.
        assert_eq!(
            leech_admit(100, 250, 0),
            LeechVerdict::Locked { retry_after_secs: 150 },
        );
        assert_eq!(
            leech_admit(100, 250, 999),
            LeechVerdict::Locked { retry_after_secs: 150 },
        );
        // Lockout served, relay NOT congested → admit.
        assert_eq!(leech_admit(300, 250, 10), LeechVerdict::Admit);
        // Lockout served, relay congested (≥25) → queued (longer lockout wins).
        assert_eq!(leech_admit(300, 250, RELAY_CONGESTION_CIRCUITS), LeechVerdict::Queued);
        assert_eq!(leech_admit(300, 250, 100), LeechVerdict::Queued);
        // No prior lockout (until=0), uncongested → admit immediately.
        assert_eq!(leech_admit(300, 0, 0), LeechVerdict::Admit);
    }

    #[test]
    fn test_circuit_migration_thresholds() {
        let b = PER_CIRCUIT_BUDGET_BYTES;
        assert_eq!(circuit_migration_action(0, b), MigrationAction::Continue);
        assert_eq!(circuit_migration_action(b / 2, b), MigrationAction::Continue);
        // 85% → pre-establish; 95% → cutover.
        assert_eq!(circuit_migration_action(b * 85 / 100, b), MigrationAction::PreEstablish);
        assert_eq!(circuit_migration_action(b * 90 / 100, b), MigrationAction::PreEstablish);
        assert_eq!(circuit_migration_action(b * 95 / 100, b), MigrationAction::Cutover);
        assert_eq!(circuit_migration_action(b, b), MigrationAction::Cutover);
        assert_eq!(circuit_migration_action(b * 2, b), MigrationAction::Cutover);
        // Degenerate budget never triggers migration.
        assert_eq!(circuit_migration_action(1_000, 0), MigrationAction::Continue);
    }

    #[test]
    fn test_leech_table_lockout_lifecycle() {
        let peer = PeerId::random();
        let mut t = LeechTable::new();
        assert!(!t.is_locked(&peer, 1000));
        // Cap out at t=1000 with min jitter → locked for 15 min (900s).
        let until = t.record_cap_out(peer, 1000, 0.0);
        assert_eq!(until, 1000 + LEECH_LOCKOUT_MIN_SECS);
        assert!(t.is_locked(&peer, 1000));
        assert!(t.is_locked(&peer, until - 1));
        assert!(!t.is_locked(&peer, until)); // expired exactly at `until`
        assert_eq!(t.retry_after(&peer, 1000), LEECH_LOCKOUT_MIN_SECS);
        assert_eq!(t.retry_after(&peer, until + 50), 0);
    }

    #[test]
    fn test_leech_table_longest_lockout_wins() {
        let peer = PeerId::random();
        let mut t = LeechTable::new();
        let long = t.record_cap_out(peer, 1000, 1.0);  // +30 min
        // A later cap-out with a SHORTER window must not shorten the lockout.
        let after = t.record_cap_out(peer, 1100, 0.0);  // would be 1100+900 < long
        assert_eq!(after, long, "shorter re-lock must not win");
        assert!(after > 1100 + LEECH_LOCKOUT_MIN_SECS);
    }

    #[test]
    fn test_leech_table_prune() {
        let (p1, p2) = (PeerId::random(), PeerId::random());
        let mut t = LeechTable::new();
        t.record_cap_out(p1, 1000, 0.0);  // expires 1900
        t.record_cap_out(p2, 1000, 1.0);  // expires 2800
        assert_eq!(t.locked_count(), 2);
        assert_eq!(t.prune(2000), 1);     // p1 expired, p2 still locked
        assert_eq!(t.locked_count(), 1);
        assert!(t.is_locked(&p2, 2000) && !t.is_locked(&p1, 2000));
    }

    #[test]
    fn test_circuit_monitor_preestablish_then_cutover() {
        let budget = PER_CIRCUIT_BUDGET_BYTES;
        let mut m = CircuitMonitor::new(budget);
        // Push to ~50% — keep going.
        assert_eq!(m.record_bytes(budget / 2), MigrationAction::Continue);
        // Cross 85% — pre-establish ONCE.
        assert_eq!(m.record_bytes(budget * 36 / 100), MigrationAction::PreEstablish);
        // Still in the 85–95% band — latched, so Continue (don't re-reserve).
        assert_eq!(m.record_bytes(1), MigrationAction::Continue);
        // Cross 95% — cut over (fires every call while ≥95% so a missed cutover retries).
        assert_eq!(m.record_bytes(budget * 10 / 100), MigrationAction::Cutover);
        assert_eq!(m.record_bytes(0), MigrationAction::Cutover);
        assert!(m.bytes_used() >= budget * 95 / 100);
    }

    #[test]
    fn test_circuit_monitor_reset_rearms() {
        let budget = PER_CIRCUIT_BUDGET_BYTES;
        let mut m = CircuitMonitor::new(budget);
        assert_eq!(m.record_bytes(budget * 90 / 100), MigrationAction::PreEstablish);
        // After cutover onto a fresh circuit, reset re-arms the latch + counter.
        m.reset();
        assert_eq!(m.bytes_used(), 0);
        assert_eq!(m.record_bytes(budget / 2), MigrationAction::Continue);
        assert_eq!(m.record_bytes(budget * 40 / 100), MigrationAction::PreEstablish);
    }

    #[test]
    fn test_should_offer_peer_relay() {
        // Publicly reachable + spare capacity + not bootstrap → offer.
        assert!(should_offer_peer_relay(true, true, false));
        // Any disqualifier blocks it.
        assert!(!should_offer_peer_relay(false, true, false));  // NAT'd
        assert!(!should_offer_peer_relay(true, false, false));  // no capacity
        assert!(!should_offer_peer_relay(true, true, true));    // bootstrap (always-on, not opt-in)
    }

    #[test]
    fn one_ipv6_network_gets_its_burst_then_one_request_per_interval() {
        use libp2p::relay::RateLimiter;
        let mut l = PrefixRateLimiter::new(64, 3, std::time::Duration::from_secs(60));
        let t0 = web_time::Instant::now();
        let p = PeerId::random();
        let a = |s: &str| -> Multiaddr { format!("/ip6/{s}/tcp/4001").parse().unwrap() };
        // Addresses rotated inside one /64 share its bucket.
        assert!(l.try_next(p, &a("2001:db8:1:1::1"), t0));
        assert!(l.try_next(PeerId::random(), &a("2001:db8:1:1::2"), t0));
        assert!(l.try_next(PeerId::random(), &a("2001:db8:1:1:ffff::9"), t0));
        assert!(!l.try_next(PeerId::random(), &a("2001:db8:1:1::4"), t0), "burst used up");
        // Another /64 has its own.
        assert!(l.try_next(p, &a("2001:db8:1:2::1"), t0));
        // One more per interval.
        assert!(l.try_next(p, &a("2001:db8:1:1::5"), t0 + std::time::Duration::from_secs(61)));
        assert!(!l.try_next(p, &a("2001:db8:1:1::5"), t0 + std::time::Duration::from_secs(62)));
        // IPv4 and IPv4-mapped addresses are left to libp2p's per-IP limiter.
        for _ in 0..10 {
            assert!(l.try_next(p, &"/ip4/203.0.113.9/tcp/4001".parse().unwrap(), t0));
            assert!(l.try_next(p, &a("::ffff:203.0.113.9"), t0));
        }
        // The /48 one counts a whole site together.
        let mut site = PrefixRateLimiter::new(48, 2, std::time::Duration::from_secs(60));
        assert!(site.try_next(p, &a("2001:db8:1:1::1"), t0));
        assert!(site.try_next(p, &a("2001:db8:1:ffff::1"), t0));
        assert!(!site.try_next(p, &a("2001:db8:1:7::1"), t0));
    }

    /// GPU test 2026-10-29/30: libp2p's default circuit limiter (one token per 2 min after 30) left a
    /// busy gateway with almost no circuits. Ours refill in seconds, per peer, per IPv4 address and
    /// per IPv6 network.
    #[test]
    fn circuit_and_reservation_limits_refill_in_seconds_and_count_the_right_thing() {
        use libp2p::relay::RateLimiter;
        let t0 = web_time::Instant::now();
        let s = std::time::Duration::from_secs;
        let v4: Multiaddr = "/ip4/203.0.113.9/tcp/4001".parse().unwrap();
        let v6: Multiaddr = "/ip6/2001:db8:1:1::1/udp/4001/quic-v1".parse().unwrap();
        // Per peer: 60 at once, then one per 2 s — not one per 2 minutes.
        let mut per_peer = PrefixRateLimiter::circuits_per_peer();
        let (gw, other) = (PeerId::random(), PeerId::random());
        for _ in 0..60 {
            assert!(per_peer.try_next(gw, &v4, t0));
        }
        assert!(!per_peer.try_next(gw, &v4, t0), "burst used up");
        assert!(per_peer.try_next(other, &v4, t0), "another peer (same address) has its own bucket");
        assert!(per_peer.try_next(gw, &v6, t0 + s(2)), "one more 2 s later, from any address");
        assert!(!per_peer.try_next(gw, &v6, t0 + s(2)));
        // Per IPv4 address: counts IPv4 (and mapped) only, many peers together.
        let mut per_v4 = PrefixRateLimiter::scoped(Scope::V4Addr, 2, s(5));
        let mapped: Multiaddr = "/ip6/::ffff:203.0.113.9/tcp/4001".parse().unwrap();
        assert!(per_v4.try_next(PeerId::random(), &v4, t0));
        assert!(per_v4.try_next(PeerId::random(), &mapped, t0), "the mapped form is the same address");
        assert!(!per_v4.try_next(PeerId::random(), &v4, t0));
        for _ in 0..10 {
            assert!(per_v4.try_next(PeerId::random(), &v6, t0), "IPv6 isn't counted here");
        }
        assert!(per_v4.try_next(PeerId::random(), &v4, t0 + s(5)));
        // The stock limits we replace would have refused the 31st circuit for 2 minutes.
        let mut res = PrefixRateLimiter::reservations_per_peer();
        for _ in 0..30 {
            assert!(res.try_next(gw, &v4, t0));
        }
        assert!(!res.try_next(gw, &v4, t0));
        assert!(res.try_next(gw, &v4, t0 + s(60)));
    }

    /// Review 2026-10-30: one network's identities can't fill the relay; renewals always pass.
    #[test]
    fn one_network_can_hold_only_so_much() {
        use libp2p::relay::RateLimiter;
        let t0 = web_time::Instant::now();
        let table = Arc::new(Mutex::new(NetHoldings::default()));
        let mut res = HoldingsLimiter::new(table.clone(), Held::Reservations, 2);
        let mut circ = HoldingsLimiter::new(table.clone(), Held::Circuits, 1);
        let vps: Multiaddr = "/ip4/198.51.100.7/tcp/4001".parse().unwrap();
        let home: Multiaddr = "/ip6/2001:db8:5:5::9/udp/4001/quic-v1".parse().unwrap();
        let home2: Multiaddr = "/ip6/2001:db8:5:5:ffff::1/udp/4001/quic-v1".parse().unwrap();
        let (a, b, c, d) = (PeerId::random(), PeerId::random(), PeerId::random(), PeerId::random());
        assert!(res.try_next(a, &vps, t0) && res.try_next(b, &vps, t0));
        table.lock().unwrap().recompute([(a, 1), (b, 1)].into_iter(), std::iter::empty());
        assert!(!res.try_next(c, &vps, t0), "the address holds its 2");
        assert!(res.try_next(a, &vps, t0), "a renewal passes");
        assert!(res.try_next(d, &home, t0), "another network has its own");
        // One /64 is one network, whatever the address.
        table.lock().unwrap().recompute([(a, 1), (b, 1), (d, 1)].into_iter(), std::iter::empty());
        assert!(res.try_next(c, &home2, t0));
        table.lock().unwrap().recompute([(a, 1), (b, 1), (d, 1), (c, 1)].into_iter(), std::iter::empty());
        assert!(!res.try_next(PeerId::random(), &home2, t0));
        // Circuits count by source network; closing them frees the cap.
        assert!(circ.try_next(a, &vps, t0));
        table.lock().unwrap().recompute(std::iter::empty(), [(a, 1)].into_iter());
        assert!(!circ.try_next(b, &vps, t0));
        table.lock().unwrap().recompute(std::iter::empty(), std::iter::empty());
        assert!(circ.try_next(b, &vps, t0));
    }

    /// Bootstrap scaling plan #6: an IPv4 address (carrier-grade NAT) may hold more than a /64.
    #[test]
    fn an_ipv4_address_may_hold_more_reservations_than_an_ipv6_network() {
        use libp2p::relay::RateLimiter;
        let t0 = web_time::Instant::now();
        let table = Arc::new(Mutex::new(NetHoldings::default()));
        let mut res = HoldingsLimiter::new(table.clone(), Held::Reservations, 1).with_v4_max(3);
        let cgnat: Multiaddr = "/ip4/100.64.0.1/tcp/4001".parse().unwrap();
        let mapped: Multiaddr = "/ip6/::ffff:100.64.0.1/tcp/4001".parse().unwrap();
        let home: Multiaddr = "/ip6/2001:db8:5:5::9/tcp/4001".parse().unwrap();
        let peers: Vec<PeerId> = (0..5).map(|_| PeerId::random()).collect();
        for p in &peers[..3] {
            assert!(res.try_next(*p, &cgnat, t0));
        }
        table.lock().unwrap().recompute(peers[..3].iter().map(|p| (*p, 1)), std::iter::empty());
        assert!(!res.try_next(peers[3], &cgnat, t0), "the address holds its 3");
        assert!(!res.try_next(peers[3], &mapped, t0), "the same address, IPv4-mapped");
        assert!(res.try_next(peers[3], &home, t0));
        table.lock().unwrap().recompute(peers[..4].iter().map(|p| (*p, 1)), std::iter::empty());
        assert!(!res.try_next(peers[4], &home, t0), "a /64 holds 1");
    }

    #[test]
    fn the_prefix_limiter_stays_bounded() {
        use libp2p::relay::RateLimiter;
        let mut l = PrefixRateLimiter::new(64, 1, std::time::Duration::from_secs(3600));
        let t0 = web_time::Instant::now();
        let p = PeerId::random();
        for i in 0..(MAX_BUCKETS as u64 + 100) {
            let ip = std::net::Ipv6Addr::from(((0x2001_0db8u128) << 96) | ((i as u128) << 64));
            l.try_next(p, &format!("/ip6/{ip}/tcp/1").parse().unwrap(), t0);
        }
        assert!(l.buckets.len() <= MAX_BUCKETS);
        // Full of buckets in use, a new network is still served (the least recently used goes).
        let ip = std::net::Ipv6Addr::from((0x2001_0db9u128) << 96);
        assert!(l.try_next(p, &format!("/ip6/{ip}/tcp/1").parse().unwrap(), t0));
    }

    // ── WS-F F-6 leech-lockout END-TO-END through the libp2p RateLimiter ──────
    // The unit tests above cover the LeechTable state machine in isolation.
    // These drive the *production integration point* — `LeechRateLimiter`'s impl
    // of `libp2p::relay::RateLimiter`, which the relay calls to admit/deny every
    // reservation and circuit — so the wiring the live hardware soak couldn't
    // exercise (the relay never carried 200MB cross-NAT) is validated here
    // deterministically.

    #[test]
    fn test_leech_rate_limiter_denies_capped_peer_end_to_end() {
        use libp2p::relay::RateLimiter;
        // The bootstrap relay shares ONE LeechTable across two LeechRateLimiters
        // (reservation_rate_limiters + circuit_src_rate_limiters), so a peer whose
        // circuit blew the byte budget is denied BOTH new reservations AND new
        // circuits for the lockout window. Mirror that exact two-limiter wiring.
        let table = Arc::new(Mutex::new(LeechTable::new()));
        let mut reservation_limiter = LeechRateLimiter::new(table.clone());
        let mut circuit_limiter = LeechRateLimiter::new(table.clone());

        let leech = PeerId::random();
        let innocent = PeerId::random();
        let addr = Multiaddr::empty();
        let now = web_time::Instant::now(); // `try_next` ignores it (uses wall clock)

        // 1. Fresh peers are admitted by both limiters (fail-open default).
        assert!(reservation_limiter.try_next(leech, &addr, now));
        assert!(circuit_limiter.try_next(leech, &addr, now));

        // 2. The leech's circuit caps out — the bootstrap CircuitClosed handler
        //    records it against the shared table (jitter 0.0 → min 15-min lockout).
        let until = table
            .lock()
            .unwrap()
            .record_cap_out(leech, unix_secs_now(), 0.0);
        assert!(until > unix_secs_now(), "lockout extends into the future");

        // 3. The capped peer is now DENIED on BOTH limiters.
        assert!(!reservation_limiter.try_next(leech, &addr, now), "denied new reservation");
        assert!(!circuit_limiter.try_next(leech, &addr, now), "denied new circuit");

        // 4. An innocent peer is unaffected — only the abuser is locked out.
        assert!(reservation_limiter.try_next(innocent, &addr, now));
        assert!(circuit_limiter.try_next(innocent, &addr, now));
    }

    #[test]
    fn test_leech_lockout_admits_again_after_expiry() {
        // `try_next` reads wall-clock `unix_secs_now()`, so expiry can't be
        // fast-forwarded through it; assert the `is_locked` predicate it
        // delegates to flips back to admit once the lockout window elapses.
        let mut t = LeechTable::new();
        let leech = PeerId::random();
        let until = t.record_cap_out(leech, 1_000, 0.0);
        assert!(t.is_locked(&leech, 1_000), "locked at cap-out");
        assert!(t.is_locked(&leech, until - 1), "still locked just before expiry");
        assert!(!t.is_locked(&leech, until + 1), "admitted once lockout expires");
    }

    #[test]
    fn test_cap_out_predicate_matches_only_byte_cap() {
        // The bootstrap handler records a lockout ONLY for the byte-budget
        // breach — benign closes (EOF, duration, disconnect) must NOT penalize,
        // else normal long sessions would get peers locked out.
        let byte_cap = format!("io error: {MAX_CIRCUIT_BYTES_ERROR}");
        assert!(byte_cap.contains(MAX_CIRCUIT_BYTES_ERROR), "byte-cap close penalizes");
        for benign in [
            "connection reset by peer",
            "Reservation(Io(Kind(UnexpectedEof)))",
            "reservation expired",
            "max circuit duration exceeded",
        ] {
            assert!(
                !benign.contains(MAX_CIRCUIT_BYTES_ERROR),
                "benign close `{benign}` must not trigger lockout",
            );
        }
    }

    // ── D-S5: only inject circuit addresses through a trusted relay ────────

    #[test]
    fn ds5_hardcoded_bootstrap_relay_pids_parse() {
        // The BOOTSTRAP_RELAYS list must yield one relay peer id per entry.
        assert_eq!(bootstrap_relay_peer_ids().len(), BOOTSTRAP_RELAYS.len());
    }

    #[test]
    fn netcup_is_in_the_bootstrap_relay_pool() {
        // R1 (2026-08-28): netcup (the DE 4th bootstrap, live since 2026-06-15) was
        // part of the bootstrap gossip mesh but absent from BOOTSTRAP_RELAYS, so peers
        // never reserved/relayed through it. It must now be a trusted relay peer id
        // (v4 + v6 entries) and classified as a relay IP. Guards against a regression
        // that drops it back to mesh-only.
        let netcup: PeerId = "12D3KooWHNQ9nMedT3ZaMjj4xX7Mf4dxmTZ3cAX3tnJfyERV9Bua"
            .parse()
            .unwrap();
        assert!(
            bootstrap_relay_peer_ids().contains(&netcup),
            "netcup peer id must be a trusted relay hop",
        );
        assert!(is_bootstrap_relay_ip("85.209.48.209"), "netcup v4 must classify as a relay IP");
        assert!(
            is_bootstrap_relay_ip("2a03:4000:41:ed1:384a:c3ff:fef1:2c58"),
            "netcup v6 must classify as a relay IP",
        );
    }

    #[test]
    fn ds5_accepts_circuit_through_a_trusted_relay_for_matching_target() {
        let relay = PeerId::random();
        let target = PeerId::random();
        let mut trusted = TrustedRelays::default();
        trusted.add(&format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}").parse().unwrap());
        let good = format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}/p2p-circuit/p2p/{target}");
        assert!(safe_injectable_circuit_addr(&good, &target, &trusted).is_some());
        // Reservation-form (no explicit target) through a trusted relay is fine too.
        let reservation = format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}/p2p-circuit");
        assert!(safe_injectable_circuit_addr(&reservation, &target, &trusted).is_some());
    }

    #[test]
    fn ds5_accepts_runtime_configured_relay_not_in_hardcoded_ip_list() {
        // A relay we use only at runtime (in the trusted set via --bootstrap) is
        // accepted even though its IP is nowhere in BOOTSTRAP_RELAYS — the whole
        // point of keying trust on peer id, not IP. (netcup used to be this case;
        // it's now in BOOTSTRAP_RELAYS, so use a documentation IP that never is.)
        let runtime_relay = PeerId::random();
        let target = PeerId::random();
        let mut trusted = TrustedRelays::default();
        trusted.add(&format!("/ip4/203.0.113.7/tcp/4001/p2p/{runtime_relay}").parse().unwrap());
        let addr =
            format!("/ip4/203.0.113.7/tcp/4001/p2p/{runtime_relay}/p2p-circuit/p2p/{target}");
        assert!(safe_injectable_circuit_addr(&addr, &target, &trusted).is_some());
    }

    #[test]
    fn ds5_rejects_circuit_through_untrusted_relay() {
        // The reflection vector: a circuit whose relay hop is a relay we don't use.
        let unknown_relay = PeerId::random();
        let target = PeerId::random();
        let mut trusted = TrustedRelays::default();
        trusted.add(&format!("/ip4/45.79.190.172/tcp/4001/p2p/{}", PeerId::random()).parse().unwrap());
        let addr =
            format!("/ip4/45.79.190.172/tcp/4001/p2p/{unknown_relay}/p2p-circuit/p2p/{target}");
        assert!(safe_injectable_circuit_addr(&addr, &target, &trusted).is_none());
    }

    #[test]
    fn ds5_rejects_a_trusted_relay_id_in_front_of_another_address() {
        // The reflection vector of review 2026-10-29: the relay's real peer id, someone else's IP.
        let relay = PeerId::random();
        let target = PeerId::random();
        let mut trusted = TrustedRelays::default();
        trusted.add(&format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}").parse().unwrap());
        trusted.add_for(relay, "/ip6/2600:3c03::1/udp/4001/quic-v1".parse().unwrap());
        for victim in [
            format!("/ip4/198.51.100.9/tcp/80/p2p/{relay}/p2p-circuit/p2p/{target}"),
            format!("/ip4/45.79.190.172/tcp/22/p2p/{relay}/p2p-circuit"),
            format!("/ip4/127.0.0.1/tcp/4001/p2p/{relay}/p2p-circuit"),
            format!("/ip4/45.79.190.172/udp/4002/quic-v1/p2p/{relay}/p2p-circuit"),
        ] {
            assert!(safe_injectable_circuit_addr(&victim, &target, &trusted).is_none(), "{victim}");
        }
        for ok in [
            format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}/p2p-circuit/p2p/{target}"),
            format!("/ip6/2600:3c03::1/udp/4001/quic-v1/p2p/{relay}/p2p-circuit"),
            format!("/p2p/{relay}/p2p-circuit/p2p/{target}"),
            // The relay's own host and port over QUIC, known only by its TCP form: the same machine.
            format!("/ip4/45.79.190.172/udp/4001/quic-v1/p2p/{relay}/p2p-circuit"),
        ] {
            assert!(safe_injectable_circuit_addr(&ok, &target, &trusted).is_some(), "{ok}");
        }
    }

    #[test]
    fn network_ids_tell_deployments_apart() {
        let a = PeerId::random();
        let b = PeerId::random();
        let ma: Multiaddr = "/ip4/10.0.0.1/tcp/4001".parse().unwrap();
        assert_eq!(network_id(&[(a, ma.clone())], true), "public");
        let one = network_id(&[(a, ma.clone()), (b, ma.clone())], false);
        assert!(one.starts_with("private-"));
        assert_eq!(one, network_id(&[(b, ma.clone()), (a, ma.clone())], false), "order doesn't matter");
        assert_ne!(one, network_id(&[(a, ma.clone())], false), "another deployment");
        // A named network: the name, whatever bootstraps a node was given; never the public one.
        // (The process-wide name itself isn't set here: other tests in this process build networks.)
        assert!(!valid_network_name("acme lab") && !valid_network_name("") && !valid_network_name(&"x".repeat(65)));
        assert!(valid_network_name("acme-lab.1") && valid_network_name("A_b"));
        assert_eq!(network_id_named(&[(a, ma.clone())], false, Some("acme-lab.1")), "private-name-acme-lab.1");
        assert_eq!(network_id_named(&[(b, ma.clone())], false, Some("acme-lab.1")), "private-name-acme-lab.1");
        assert_eq!(network_id_named(&[(a, ma)], true, Some("acme-lab.1")), "public");
        assert_eq!(remote_network_id("openhydra-agent/0.3.25 net=private-0123456789abcdef"), "private-0123456789abcdef");
        assert_eq!(remote_network_id("rust-libp2p/0.45.0"), "public", "an older node: the public network");
    }

    #[test]
    fn ds5_rejects_circuit_naming_a_different_target() {
        let relay = PeerId::random();
        let target = PeerId::random();
        let other = PeerId::random();
        let mut trusted = TrustedRelays::default();
        trusted.add(&format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}").parse().unwrap());
        let addr = format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}/p2p-circuit/p2p/{target}");
        // A record for `other` must not seed an address that dials `target`.
        assert!(safe_injectable_circuit_addr(&addr, &other, &trusted).is_none());
    }

    #[test]
    fn ds5_rejects_direct_address() {
        // A signed record advertising a direct (non-circuit) victim address is
        // dropped — this is exactly the DHT-amplification vector D-S5 closes.
        let relay = PeerId::random();
        let target = PeerId::random();
        let mut trusted = TrustedRelays::default();
        trusted.add(&format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}").parse().unwrap());
        let direct = format!("/ip4/9.9.9.9/udp/443/quic-v1/p2p/{target}");
        assert!(safe_injectable_circuit_addr(&direct, &target, &trusted).is_none());
        assert!(safe_injectable_circuit_addr("not-a-multiaddr", &target, &trusted).is_none());
    }
}
